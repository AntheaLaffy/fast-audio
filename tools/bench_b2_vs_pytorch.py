#!/usr/bin/env python3
"""Ticket B2 paired PyTorch 2.14+ Indexing (Embedding, IndexSelect, Gather, deterministic
ScatterAdd, and RVQ+STE TypedTape) benchmark & numerical parity harness (CPU & CUDA).

Runs:
1. Exact numerical parity gate vs PyTorch 2.14+:
   - 10-step RVQ (2 codebooks, padding_idx=0) + STE + Gather + ScatterAdd(base) training
   - High-collision BF16 EmbeddingBackward (V=1024, D=128, N=4096)
   - High-collision 1D ScatterAdd (65536 -> 1024, F32)
2. Measured host/device copy ceiling on the exact same session.
3. Counterbalanced 3-block (FA-PT, PT-FA, FA-PT) paired comparison across all 11 B2 cases
   against PyTorch Eager, torch.compile(inductor), CUDA Graph and compiled CUDA Graph (GPU).
"""
from pathlib import Path
import argparse
from benchmark_receipt import write_receipt
import json
import math
import statistics
import subprocess
import time
import torch
import torch.nn.functional as F


def det_f32(shape, seed: int, scale: float, device: str, dtype=torch.float32) -> torch.Tensor:
    n = 1
    for d in shape:
        n *= d
    idx = torch.arange(n, dtype=torch.int64)
    vals = (((idx * 173 + seed * 37 + 13) % 127) - 63).to(torch.float32) * (scale / 63.0)
    return vals.reshape(shape).to(device=device, dtype=dtype)


def det_indices_i64(shape, limit: int, seed: int, hot_mod, device: str) -> torch.Tensor:
    n = 1
    for d in shape:
        n *= d
    idx = torch.arange(n, dtype=torch.int64)
    # Match Rust wrapping_mul u64 arithmetic faithfully in Python/NumPy or unsigned-like mask.
    # For parity and identical collision distribution, compute via uint64 mask:
    mask64 = (1 << 64) - 1
    out = [0] * n
    s_mix = (seed * 1013904223) & mask64
    for i in range(n):
        x = (((i * 2654435761) & mask64) ^ s_mix) >> 8
        if hot_mod is not None and (i % 4 == 0):
            out[i] = x % hot_mod
        else:
            out[i] = x % limit
    return torch.tensor(out, dtype=torch.int64, device=device).reshape(shape)


def percentile(vals, p: float) -> float:
    idx = int(round((len(vals) - 1) * p))
    return vals[min(max(idx, 0), len(vals) - 1)]


def geomean(vals):
    valid = [v for v in vals if v is not None and math.isfinite(v) and v > 0.0]
    return math.exp(sum(math.log(v) for v in valid) / len(valid)) if valid else None


def time_fn(fn, warmup: int, iters: int, is_cuda: bool):
    for _ in range(warmup):
        fn()
    if is_cuda:
        torch.cuda.synchronize()
    times = []
    if is_cuda:
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e) * 1e3)
    else:
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1e6)
    times.sort()
    return {
        "median_us": percentile(times, 0.50),
        "p95_us": percentile(times, 0.95),
        "p99_us": percentile(times, 0.99),
    }


def try_compile_fn(fn, example_args=()):
    try:
        torch._dynamo.reset()
        compiled = torch.compile(fn, backend="inductor")
        compiled(*example_args)
        return compiled, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {str(exc).splitlines()[0][:140]}"


def try_cuda_graph(fn, warmup: int = 3):
    try:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        return g.replay, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {str(exc).splitlines()[0][:140]}"


def verify_parity(fa_bin: str, device: str):
    raw = subprocess.check_output([fa_bin, "--verify"], text=True)
    fa = json.loads(raw)
    bsz, t_len, d, v, g_k = fa["shape"]
    lr = fa["lr"]

    z_e = det_f32((bsz, t_len, d), 1, 0.5, device).clone().requires_grad_(True)
    cb0 = det_f32((v, d), 2, 0.5, device).clone().requires_grad_(True)
    cb1 = det_f32((v, d), 3, 0.5, device).clone().requires_grad_(True)
    idx0 = det_indices_i64((bsz, t_len), v, 4, 8, device)
    idx1 = det_indices_i64((bsz, t_len), v, 5, 8, device)
    g_idx = det_indices_i64((bsz, t_len, g_k), d, 6, None, device)
    base = det_f32((bsz, t_len, d), 7, 0.4, device).clone().requires_grad_(True)
    target = det_f32((bsz, t_len, d), 8, 0.4, device)

    pt_losses = []
    pt_g_cb0 = []
    pt_g_ze = []
    for step in range(10):
        for p in (z_e, cb0, cb1, base):
            p.grad = None
        q0 = F.embedding(idx0, cb0, padding_idx=0)
        q1 = F.embedding(idx1, cb1)
        z_q = q0 + q1
        z_ste = z_e + (z_q - z_e).detach()
        commit_loss = (z_q - z_e.detach()).square().mean()
        gathered = torch.gather(z_ste, 2, g_idx)
        scattered = base.scatter_add(2, g_idx, gathered)
        recon_loss = (scattered - target).square().mean()
        loss = recon_loss + commit_loss
        loss.backward()
        pt_losses.append(float(loss.item()))
        if step == 0:
            pt_g_cb0 = cb0.grad.detach().flatten()[:64].cpu().tolist()
            pt_g_ze = z_e.grad.detach().flatten()[:32].cpu().tolist()
        with torch.no_grad():
            for p in (z_e, cb0, cb1, base):
                p.add_(p.grad, alpha=-lr)

    # High-collision BF16 embedding backward (FP32 reference accumulation)
    cv, cd, cn = 1024, 128, 4096
    c_idx = det_indices_i64((cn,), cv, 11, 16, device)
    c_up = det_f32((cn, cd), 12, 0.25, device, dtype=torch.bfloat16)
    c_w = torch.zeros((cv, cd), dtype=torch.float32, device=device, requires_grad=True)
    c_out = F.embedding(c_idx, c_w, padding_idx=0)
    c_out.backward(c_up.to(torch.float32))
    pt_bf16_gw_head = c_w.grad.to(torch.bfloat16).to(torch.float32).flatten()[:256].cpu().tolist()

    # High-collision 1D scatter_add (65536 -> 1024, F32)
    s_idx = det_indices_i64((65536,), 1024, 15, 16, device)
    s_src = det_f32((65536,), 16, 0.25, device)
    s_out = torch.zeros((1024,), dtype=torch.float32, device=device)
    s_out.scatter_add_(0, s_idx, s_src)
    pt_scatter_head = s_out[:64].cpu().tolist()

    max_loss_diff = max(abs(a - b) for a, b in zip(fa["losses"], pt_losses))
    max_cb0_diff = max(abs(a - b) for a, b in zip(fa["step0_g_cb0"], pt_g_cb0))
    max_ze_diff = max(abs(a - b) for a, b in zip(fa["step0_g_ze"], pt_g_ze))
    max_bf16_diff = max(abs(a - b) for a, b in zip(fa["bf16_coll_gw_head"], pt_bf16_gw_head))
    max_scatter_diff = max(abs(a - b) for a, b in zip(fa["scatter_1d_head"], pt_scatter_head))

    passed = (
        max_loss_diff <= 2e-5
        and max_cb0_diff <= 2e-5
        and max_ze_diff <= 2e-5
        and max_bf16_diff <= 2e-2
        and max_scatter_diff <= 1e-4
    )
    res = {
        "passed": passed,
        "max_loss_diff": max_loss_diff,
        "max_cb0_diff": max_cb0_diff,
        "max_ze_diff": max_ze_diff,
        "max_bf16_coll_gw_diff": max_bf16_diff,
        "max_scatter_1d_diff": max_scatter_diff,
        "fa_losses": fa["losses"],
        "pt_losses": pt_losses,
    }
    if not passed:
        raise RuntimeError(f"B2 parity FAILED: {json.dumps(res, indent=2)}")
    return res


def bench_pt(device: str, warmup: int, iters: int):
    is_cuda = device == "cuda"
    if not is_cuda:
        torch.set_num_threads(1)

    results = {}

    def record_graph(entry, prefix, fn, w, n):
        replay, err = try_cuda_graph(fn)
        if replay is None:
            entry[f"{prefix}_status"] = err
            return
        stats = time_fn(replay, w, n, True)
        entry[f"{prefix}_us"] = stats["median_us"]
        entry[f"{prefix}_p95_us"] = stats["p95_us"]
        entry[f"{prefix}_p99_us"] = stats["p99_us"]

    def record(name, eager_fn, bytes_moved, compile_fn=None, compile_args=()):
        e_st = time_fn(eager_fn, warmup, iters, is_cuda)
        entry = {
            "pt_eager_us": e_st["median_us"],
            "pt_eager_p95_us": e_st["p95_us"],
            "pt_eager_p99_us": e_st["p99_us"],
            "pt_eager_gbps": bytes_moved / (1e3 * e_st["median_us"]),
        }
        if is_cuda:
            record_graph(entry, "pt_cg", eager_fn, warmup, iters)
        if compile_fn is not None:
            c_fn, err = try_compile_fn(compile_fn, compile_args)
            if c_fn is not None:
                def compiled():
                    return c_fn(*compile_args)

                c_st = time_fn(compiled, warmup, iters, is_cuda)
                entry["pt_compile_us"] = c_st["median_us"]
                entry["pt_compile_p95_us"] = c_st["p95_us"]
                entry["pt_compile_p99_us"] = c_st["p99_us"]
                entry["pt_compile_gbps"] = bytes_moved / (1e3 * c_st["median_us"])
                if is_cuda:
                    record_graph(entry, "pt_compile_cg", compiled, warmup, iters)
            else:
                entry["pt_compile_status"] = err
        results[name] = entry

    # 0. 8 MB memcpy ceiling
    src_c = det_f32((2 * 1024 * 1024,), 1, 1.0, device)
    dst_c = torch.empty_like(src_c)
    record("ceiling_memcpy_8m", lambda: dst_c.copy_(src_c), 2 * 1024 * 1024 * 8)

    # 1-2. RVQ Embedding V=1024, D=128, N=8192, BF16 (high collision)
    v, d, n = 1024, 128, 8192
    w1 = det_f32((v, d), 1, 0.5, device, dtype=torch.bfloat16)
    i1 = det_indices_i64((n,), v, 2, 16, device)
    up1 = det_f32((n, d), 3, 0.5, device, dtype=torch.bfloat16)
    record(
        "embed_fwd_v1024_d128_n8192_bf16",
        lambda: F.embedding(i1, w1),
        n * d * 4 + n * 8,
        compile_fn=lambda idx, w: F.embedding(idx, w),
        compile_args=(i1, w1),
    )
    record(
        "embed_bwd_v1024_d128_n8192_bf16_coll",
        lambda: torch.ops.aten.embedding_dense_backward(up1, i1, v, -1, False),
        (n * d + v * d) * 2 + n * 8,
        compile_fn=lambda g, idx: torch.ops.aten.embedding_dense_backward(g, idx, v, -1, False),
        compile_args=(up1, i1),
    )

    # 3-4. Large-vocab Embedding V=65536, D=512, N=8192, BF16
    v2, d2, n2 = 65536, 512, 8192
    w2 = det_f32((v2, d2), 4, 0.5, device, dtype=torch.bfloat16)
    i2 = det_indices_i64((n2,), v2, 5, None, device)
    up2 = det_f32((n2, d2), 6, 0.5, device, dtype=torch.bfloat16)
    record(
        "embed_fwd_v65536_d512_n8192_bf16",
        lambda: F.embedding(i2, w2),
        n2 * d2 * 4 + n2 * 8,
        compile_fn=lambda idx, w: F.embedding(idx, w),
        compile_args=(i2, w2),
    )
    record(
        "embed_bwd_v65536_d512_n8192_bf16",
        lambda: torch.ops.aten.embedding_dense_backward(up2, i2, v2, -1, False),
        (n2 * d2 + v2 * d2) * 2 + n2 * 8,
        compile_fn=lambda g, idx: torch.ops.aten.embedding_dense_backward(g, idx, v2, -1, False),
        compile_args=(up2, i2),
    )

    # 5. Large-vocab FP32 Embedding Backward V=16384, D=256, N=8192
    v3, d3, n3 = 16384, 256, 8192
    i3 = det_indices_i64((n3,), v3, 7, 64, device)
    up3 = det_f32((n3, d3), 8, 0.5, device, dtype=torch.float32)
    record(
        "embed_bwd_v16384_d256_n8192_f32",
        lambda: torch.ops.aten.embedding_dense_backward(up3, i3, v3, -1, False),
        (n3 * d3 + v3 * d3) * 4 + n3 * 8,
        compile_fn=lambda g, idx: torch.ops.aten.embedding_dense_backward(g, idx, v3, -1, False),
        compile_args=(up3, i3),
    )

    # 6-7. IndexSelect [64, 512, 128] axis=1, K=256, F32
    x_is = det_f32((64, 512, 128), 9, 0.5, device)
    i_is = det_indices_i64((256,), 512, 10, 32, device)
    dy_is = det_f32((64, 256, 128), 11, 0.5, device)
    out_is = torch.empty((64, 256, 128), dtype=torch.float32, device=device)
    dx_is = torch.zeros((64, 512, 128), dtype=torch.float32, device=device)

    def is_bwd_eager():
        dx_is.zero_()
        dx_is.index_add_(1, i_is, dy_is)
        return dx_is

    record(
        "index_select_fwd_64x512x128_k256_f32",
        lambda: torch.index_select(x_is, 1, i_is, out=out_is),
        64 * 256 * 128 * 8,
        compile_fn=lambda x, idx: torch.index_select(x, 1, idx),
        compile_args=(x_is, i_is),
    )
    record(
        "index_select_bwd_64x512x128_k256_f32",
        is_bwd_eager,
        (64 * 256 * 128 + 64 * 512 * 128) * 4,
        compile_fn=lambda dy, idx: torch.zeros((64, 512, 128), dtype=torch.float32, device=device).index_add(1, idx, dy),
        compile_args=(dy_is, i_is),
    )

    # 8. Gather [64, 128, 512] axis=2, K=32, F32
    x_g = det_f32((64, 128, 512), 12, 0.5, device)
    i_g = det_indices_i64((64, 128, 32), 512, 13, None, device)
    out_g = torch.empty((64, 128, 32), dtype=torch.float32, device=device)
    record(
        "gather_fwd_64x128x512_k32_f32",
        lambda: torch.gather(x_g, 2, i_g, out=out_g),
        64 * 128 * 32 * 16,
        compile_fn=lambda x, idx: torch.gather(x, 2, idx),
        compile_args=(x_g, i_g),
    )

    # 9. ScatterAdd fiber-regime [64, 128, 64] axis=1, K=16, F32
    i_sf = det_indices_i64((64, 16, 64), 128, 14, 8, device)
    s_sf = det_f32((64, 16, 64), 15, 0.5, device)
    o_sf = torch.zeros((64, 128, 64), dtype=torch.float32, device=device)

    def sf_eager():
        o_sf.zero_()
        o_sf.scatter_add_(1, i_sf, s_sf)
        return o_sf

    record(
        "scatter_add_fiber_64x128x64_k16_f32",
        sf_eager,
        64 * 16 * 64 * 12 + 64 * 128 * 64 * 4,
        compile_fn=lambda idx, src: torch.zeros((64, 128, 64), dtype=torch.float32, device=device).scatter_add(1, idx, src),
        compile_args=(i_sf, s_sf),
    )

    # 10. ScatterAdd high-collision 1D 65536 -> 1024, F32
    i_sc = det_indices_i64((65536,), 1024, 16, 16, device)
    s_sc = det_f32((65536,), 17, 0.5, device)
    o_sc = torch.zeros((1024,), dtype=torch.float32, device=device)

    def sc_eager():
        o_sc.zero_()
        o_sc.scatter_add_(0, i_sc, s_sc)
        return o_sc

    record(
        "scatter_add_coll_1d_n65536_to_1024_f32",
        sc_eager,
        65536 * 12 + 1024 * 4,
        compile_fn=lambda idx, src: torch.zeros((1024,), dtype=torch.float32, device=device).scatter_add(0, idx, src),
        compile_args=(i_sc, s_sc),
    )

    # 11. End-to-end RVQ+STE training step (B=32, T=128, D=128, V=1024, K=16, BF16)
    bsz, t_len, d_t, v_t, g_k = 32, 128, 128, 1024, 16
    ze = det_f32((bsz, t_len, d_t), 1, 0.5, device, dtype=torch.bfloat16).clone().requires_grad_(True)
    c0 = det_f32((v_t, d_t), 2, 0.5, device, dtype=torch.bfloat16).clone().requires_grad_(True)
    c1 = det_f32((v_t, d_t), 3, 0.5, device, dtype=torch.bfloat16).clone().requires_grad_(True)
    idx0 = det_indices_i64((bsz, t_len), v_t, 4, 16, device)
    idx1 = det_indices_i64((bsz, t_len), v_t, 5, 16, device)
    g_idx = det_indices_i64((bsz, t_len, g_k), d_t, 6, None, device)
    base = det_f32((bsz, t_len, d_t), 7, 0.4, device, dtype=torch.bfloat16).clone().requires_grad_(True)
    tgt = det_f32((bsz, t_len, d_t), 8, 0.4, device, dtype=torch.bfloat16)
    params = (ze, c0, c1, base)

    def rvq_step_eager():
        for p in params:
            p.grad = None
        q0 = F.embedding(idx0, c0, padding_idx=0)
        q1 = F.embedding(idx1, c1)
        z_q = q0 + q1
        z_ste = ze + (z_q - ze).detach()
        commit_loss = (z_q - ze.detach()).square().to(torch.float32).mean()
        gathered = torch.gather(z_ste, 2, g_idx)
        scattered = base.scatter_add(2, g_idx, gathered)
        recon_loss = (scattered - tgt).square().to(torch.float32).mean()
        loss = recon_loss + commit_loss
        loss.backward()
        with torch.no_grad():
            for p in params:
                p.add_(p.grad, alpha=-1e-4)

    tape_w = min(warmup, 3) if not is_cuda else warmup
    tape_i = min(iters, 10) if not is_cuda else iters
    e_st = time_fn(rvq_step_eager, tape_w, tape_i, is_cuda)
    t_entry = {
        "pt_eager_us": e_st["median_us"],
        "pt_eager_p95_us": e_st["p95_us"],
        "pt_eager_p99_us": e_st["p99_us"],
    }

    def rvq_fwd(ze_, c0_, c1_, base_):
        q0 = F.embedding(idx0, c0_, padding_idx=0)
        q1 = F.embedding(idx1, c1_)
        z_q = q0 + q1
        z_ste = ze_ + (z_q - ze_).detach()
        commit_loss = (z_q - ze_.detach()).square().to(torch.float32).mean()
        gathered = torch.gather(z_ste, 2, g_idx)
        scattered = base_.scatter_add(2, g_idx, gathered)
        recon_loss = (scattered - tgt).square().to(torch.float32).mean()
        return recon_loss + commit_loss

    c_fwd, err = try_compile_fn(rvq_fwd, params)
    if c_fwd is not None:
        def rvq_step_compiled():
            for p in params:
                p.grad = None
            loss = c_fwd(*params)
            loss.backward()
            with torch.no_grad():
                for p in params:
                    p.add_(p.grad, alpha=-1e-4)

        c_st = time_fn(rvq_step_compiled, tape_w, tape_i, is_cuda)
        t_entry["pt_compile_us"] = c_st["median_us"]
        t_entry["pt_compile_p95_us"] = c_st["p95_us"]
        t_entry["pt_compile_p99_us"] = c_st["p99_us"]
        if is_cuda:
            record_graph(t_entry, "pt_compile_cg", rvq_step_compiled, tape_w, tape_i)
    else:
        t_entry["pt_compile_status"] = err

    if is_cuda:
        # Capture with grad=None so backward writes fresh gradients on every replay.
        record_graph(t_entry, "pt_cg", rvq_step_eager, tape_w, tape_i)

    results["rvq_ste_tape_step_b32_t128_d128_v1024_bf16"] = t_entry
    return results


def run_fa(fa_bin: str, warmup: int, iters: int):
    out = subprocess.check_output(
        [fa_bin, "--warmup", str(warmup), "--iters", str(iters)], text=True
    )
    data = json.loads(out)
    return data, {c["name"]: c for c in data["cases"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "cuda"], required=True)
    ap.add_argument("--fa-bin", required=True)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    parity = verify_parity(args.fa_bin, args.device)

    order_seq = ["PT-FA" if i % 2 else "FA-PT" for i in range(args.blocks)]
    fa_blocks = []
    pt_blocks = []
    fa_meta = None
    for order in order_seq:
        if order == "FA-PT":
            meta, fa_res = run_fa(args.fa_bin, args.warmup, args.iters)
            fa_meta = meta
            pt_res = bench_pt(args.device, args.warmup, args.iters)
        else:
            pt_res = bench_pt(args.device, args.warmup, args.iters)
            meta, fa_res = run_fa(args.fa_bin, args.warmup, args.iters)
            fa_meta = meta
        fa_blocks.append(fa_res)
        pt_blocks.append(pt_res)

    case_names = [c["name"] for c in fa_meta["cases"]]
    summary = []
    ratios_eager = []
    ratios_best = []
    wins_eager = 0
    wins_best = 0
    total_non_ceiling = 0

    for name in case_names:
        fa_med = statistics.median(b[name]["median_us"] for b in fa_blocks)
        fa_p95 = statistics.median(b[name]["p95_us"] for b in fa_blocks)
        fa_p99 = statistics.median(b[name]["p99_us"] for b in fa_blocks)
        fa_gbps = statistics.median(b[name]["gbps"] for b in fa_blocks)
        pt_e = statistics.median(b[name]["pt_eager_us"] for b in pt_blocks)
        pt_c_vals = [b[name]["pt_compile_us"] for b in pt_blocks if "pt_compile_us" in b[name]]
        pt_c = statistics.median(pt_c_vals) if pt_c_vals else None
        pt_g_vals = [b[name]["pt_cg_us"] for b in pt_blocks if "pt_cg_us" in b[name]]
        pt_g = statistics.median(pt_g_vals) if pt_g_vals else None
        pt_cc_vals = [b[name]["pt_compile_cg_us"] for b in pt_blocks if "pt_compile_cg_us" in b[name]]
        pt_cc = statistics.median(pt_cc_vals) if pt_cc_vals else None
        pt_best = min(v for v in (pt_e, pt_c, pt_g, pt_cc) if v is not None)

        spd_eager = pt_e / fa_med if fa_med > 0 else 0.0
        spd_best = pt_best / fa_med if fa_med > 0 else 0.0
        kind = fa_blocks[0][name]["kind"]
        if kind != "ceiling":
            total_non_ceiling += 1
            ratios_eager.append(spd_eager)
            ratios_best.append(spd_best)
            if spd_eager >= 1.0:
                wins_eager += 1
            if spd_best >= 1.0:
                wins_best += 1
        row = {
            "name": name,
            "kind": kind,
            "fa_median_us": fa_med,
            "fa_p95_us": fa_p95,
            "fa_p99_us": fa_p99,
            "fa_gbps": fa_gbps,
            "pt_eager_us": pt_e,
            "pt_compile_us": pt_c,
            "pt_cg_us": pt_g,
            "pt_compile_cg_us": pt_cc,
            "pt_best_us": pt_best,
            "speedup_vs_eager": spd_eager,
            "speedup_vs_best": spd_best,
            "workspace_bytes": fa_blocks[0][name].get("workspace_bytes", fa_blocks[0][name].get("extra_bytes", 0)),
        }
        if "captured" in fa_blocks[0][name]:
            row["captured"] = fa_blocks[0][name]["captured"]
        summary.append(row)

    payload = {
        "device": args.device,
        "gpu": fa_meta.get("gpu"),
        "torch_version": torch.__version__,
        "blocks": order_seq,
        "warmup": args.warmup,
        "iters": args.iters,
        "fa_blocks": fa_blocks,
        "pt_blocks": pt_blocks,
        "parity": parity,
        "geomean_vs_eager": geomean(ratios_eager),
        "geomean_vs_best": geomean(ratios_best),
        "wins_vs_eager": f"{wins_eager}/{total_non_ceiling}",
        "wins_vs_best": f"{wins_best}/{total_non_ceiling}",
        "summary": summary,
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n")
    write_receipt("b2", args, args.out_json, payload)

    lines = [
        f"# Ticket B2 Paired Benchmark Receipt ({args.device.upper()})",
        "",
        f"- **PyTorch:** `{torch.__version__}`",
        f"- **Device:** `{fa_meta.get('gpu', 'CPU (1-thread)')}`",
        f"- **Blocks:** `{', '.join(order_seq)}`",
        f"- **Parity:** `PASS` (10-step RVQ+STE max loss diff `{parity['max_loss_diff']:.2e}`, cb0 grad `{parity['max_cb0_diff']:.2e}`, z_e STE grad `{parity['max_ze_diff']:.2e}`, BF16 coll gw `{parity['max_bf16_coll_gw_diff']:.2e}`, 1D scatter `{parity['max_scatter_1d_diff']:.2e}`)",
        f"- **Geomean Speedup (non-ceiling):** **`{payload['geomean_vs_eager']:.3f}x`** vs PyTorch Eager ({payload['wins_vs_eager']} wins) | **`{payload['geomean_vs_best']:.3f}x`** vs Best PyTorch ({payload['wins_vs_best']} wins)",
        "",
        "| Case | FA med (us) | FA p99 (us) | FA GB/s | PT Eager (us) | PT Compile (us) | PT CG (us) | PT Compile+CG (us) | vs Eager | vs Best |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        pc = f"{r['pt_compile_us']:.2f}" if r["pt_compile_us"] is not None else "n/a"
        pg = f"{r['pt_cg_us']:.2f}" if r["pt_cg_us"] is not None else "n/a"
        pcc = f"{r['pt_compile_cg_us']:.2f}" if r["pt_compile_cg_us"] is not None else "n/a"
        gbps = f"{r['fa_gbps']:.1f}" if r["fa_gbps"] > 0 else "—"
        lines.append(
            f"| `{r['name']}` | {r['fa_median_us']:.2f} | {r['fa_p99_us']:.2f} | {gbps} | "
            f"{r['pt_eager_us']:.2f} | {pc} | {pg} | {pcc} | **{r['speedup_vs_eager']:.2f}x** | **{r['speedup_vs_best']:.3f}x** |"
        )
    Path(args.out_md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
