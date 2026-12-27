#!/usr/bin/env python3
"""Ticket B1 paired PyTorch 2.14+ Complex64 benchmark & parity harness (CPU & CUDA).

Runs:
1. 10-step complex spectral training parity check against PyTorch complex autograd.
2. Measured device/host copy ceiling on the exact same session.
3. Counterbalanced 3-block (FA-PT, PT-FA, FA-PT) paired comparison across all B1
   Complex64 operators and end-to-end complex spectral training step against
   PyTorch Eager, torch.compile(inductor) (where supported), and CUDA Graph (GPU).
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


def det_complex(shape, seed: int, scale: float, device: str) -> torch.Tensor:
    n = 1
    for d in shape:
        n *= d
    idx = torch.arange(n, dtype=torch.int64)
    re = (((idx * 173 + seed * 31 + 7) % 127) - 63).to(torch.float32) * (scale / 63.0)
    im = (((idx * 251 + seed * 53 + 19) % 127) - 63).to(torch.float32) * (scale / 63.0)
    return torch.complex(re, im).reshape(shape).to(device=device)


def det_f32(shape, seed: int, scale: float, device: str) -> torch.Tensor:
    n = 1
    for d in shape:
        n *= d
    idx = torch.arange(n, dtype=torch.int64)
    vals = (((idx * 197 + seed * 41 + 11) % 127) - 63).to(torch.float32) * (scale / 63.0)
    return vals.reshape(shape).to(device=device)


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
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g.replay


def verify_parity(fa_bin: str, device: str):
    raw = subprocess.check_output([fa_bin, "--verify"], text=True)
    fa = json.loads(raw)
    b_dim, f_dim, t_dim = fa["shape"]
    eps = fa["eps"]
    lr = fa["lr"]
    x = det_complex((b_dim, f_dim, t_dim), 1, 0.5, device)
    w = det_complex((b_dim, f_dim, t_dim), 2, 0.5, device).clone().requires_grad_(True)
    bias = det_complex((1, f_dim, 1), 3, 0.25, device).clone().requires_grad_(True)

    pt_losses = []
    pt_dw_head = []
    pt_db_head = []
    for step in range(10):
        w.grad = None
        bias.grad = None
        z = x.conj() * w - bias
        mag = torch.sqrt(z.real.square() + z.imag.square() + eps * eps)
        loss = mag.mean()
        loss.backward()
        pt_losses.append(float(loss.item()))
        if step == 0:
            pt_dw_head = torch.view_as_real(w.grad.detach().flatten()[:8]).flatten().cpu().tolist()
            pt_db_head = torch.view_as_real(bias.grad.detach().flatten()[:8]).flatten().cpu().tolist()
        with torch.no_grad():
            w.add_(w.grad, alpha=-lr)
            bias.add_(bias.grad, alpha=-lr)

    max_loss_diff = max(abs(a - b) for a, b in zip(fa["losses"], pt_losses))
    max_dw_diff = max(abs(a - b) for a, b in zip(fa["step0_dw_head"], pt_dw_head))
    max_db_diff = max(abs(a - b) for a, b in zip(fa["step0_db_head"], pt_db_head))
    passed = max_loss_diff <= 2e-5 and max_dw_diff <= 2e-5 and max_db_diff <= 2e-5
    result = {
        "passed": passed,
        "max_loss_diff": max_loss_diff,
        "max_dw_head_diff": max_dw_diff,
        "max_db_head_diff": max_db_diff,
        "fa_losses": fa["losses"],
        "pt_losses": pt_losses,
    }
    if not passed:
        raise RuntimeError(f"B1 parity FAILED: {json.dumps(result, indent=2)}")
    return result


def bench_pt_cpu(warmup: int, iters: int):
    torch.set_num_threads(1)
    device = "cpu"
    n_dense = 2 * 1024 * 1024
    a = det_complex((n_dense,), 1, 0.5, device)
    b = det_complex((n_dense,), 2, 0.5, device)
    dy_c = det_complex((n_dense,), 3, 0.5, device)
    dy_r = det_f32((n_dense,), 4, 0.5, device)
    out_c = torch.empty_like(a)
    out_r = torch.empty(n_dense, dtype=torch.float32, device=device)

    results = {}

    def record_op(name, eager_fn, bytes_moved, compile_fn=None, compile_args=()):
        e_st = time_fn(eager_fn, warmup, iters, False)
        entry = {
            "pt_eager_us": e_st["median_us"],
            "pt_eager_p95_us": e_st["p95_us"],
            "pt_eager_p99_us": e_st["p99_us"],
            "pt_eager_gbps": (bytes_moved / 1e9) / (e_st["median_us"] / 1e6),
        }
        if compile_fn is not None:
            c_fn, err = try_compile_fn(compile_fn, compile_args)
            if c_fn is not None:
                c_st = time_fn(lambda: c_fn(*compile_args), warmup, iters, False)
                entry["pt_compile_us"] = c_st["median_us"]
                entry["pt_compile_p95_us"] = c_st["p95_us"]
                entry["pt_compile_p99_us"] = c_st["p99_us"]
                entry["pt_compile_gbps"] = (bytes_moved / 1e9) / (c_st["median_us"] / 1e6)
            else:
                entry["pt_compile_status"] = err
        results[name] = entry

    record_op("ceiling_memcpy_2m", lambda: out_c.copy_(a), n_dense * 16)
    record_op(
        "complex_conj_fwd_2m",
        lambda: torch.conj_physical(a, out=out_c),
        n_dense * 16,
        compile_fn=lambda x: torch.conj_physical(x),
        compile_args=(a,),
    )
    record_op(
        "complex_conj_bwd_2m",
        lambda: torch.conj_physical(dy_c, out=out_c),
        n_dense * 16,
        compile_fn=lambda x: torch.conj_physical(x),
        compile_args=(dy_c,),
    )
    record_op(
        "complex_add_fwd_2m",
        lambda: torch.add(a, b, out=out_c),
        n_dense * 24,
        compile_fn=lambda x, y: x + y,
        compile_args=(a, b),
    )
    record_op(
        "complex_mul_fwd_2m",
        lambda: torch.mul(a, b, out=out_c),
        n_dense * 24,
        compile_fn=lambda x, y: x * y,
        compile_args=(a, b),
    )
    record_op(
        "complex_mul_bwd_2m",
        lambda: torch.mul(dy_c, b.conj(), out=out_c),
        n_dense * 24,
        compile_fn=lambda dy, y: dy * y.conj(),
        compile_args=(dy_c, b),
    )
    eps2 = 1e-12
    record_op(
        "complex_abs_fwd_2m",
        lambda: torch.sqrt(a.real.square() + a.imag.square() + eps2, out=out_r),
        n_dense * 12,
        compile_fn=lambda x: torch.sqrt(x.real.square() + x.imag.square() + eps2),
        compile_args=(a,),
    )
    def abs_bwd_eager():
        y = torch.sqrt(a.real.square() + a.imag.square() + eps2)
        s = dy_r / y
        return torch.complex(a.real * s, a.imag * s)
    record_op(
        "complex_abs_bwd_2m",
        abs_bwd_eager,
        n_dense * 20,
        compile_fn=lambda x, dy: torch.complex(
            x.real * (dy / torch.sqrt(x.real.square() + x.imag.square() + eps2)),
            x.imag * (dy / torch.sqrt(x.real.square() + x.imag.square() + eps2)),
        ),
        compile_args=(a, dy_r),
    )

    # Broadcast spectral filter [8, 257, 256] * [1, 257, 1]
    sb, sf, st_dim = 8, 257, 256
    sn = sb * sf * st_dim
    sx = det_complex((sb, sf, st_dim), 10, 0.5, device)
    sfilt = det_complex((1, sf, 1), 11, 0.5, device)
    sdy = det_complex((sb, sf, st_dim), 12, 0.5, device)
    sout = torch.empty_like(sx)
    record_op(
        "complex_bcast_mul_fwd_spec",
        lambda: torch.mul(sx, sfilt, out=sout),
        sn * 16 + sf * 8,
        compile_fn=lambda x, f: x * f,
        compile_args=(sx, sfilt),
    )
    record_op(
        "complex_bcast_mul_bwd_filter",
        lambda: (sdy * sx.conj()).sum(dim=(0, 2), keepdim=True),
        sn * 16 + sf * 8,
        compile_fn=lambda dy, x: (dy * x.conj()).sum(dim=(0, 2), keepdim=True),
        compile_args=(sdy, sx),
    )

    # End-to-end complex spectral training step [4, 257, 256]
    tb, tf, tt = 4, 257, 256
    tn = tb * tf * tt
    tx = det_complex((tb, tf, tt), 21, 0.5, device)
    tw = det_complex((tb, tf, tt), 22, 0.5, device).clone().requires_grad_(True)
    tbias = det_complex((1, tf, 1), 23, 0.25, device).clone().requires_grad_(True)
    bytes_step = tn * (16 + 24 + 16 + 12 + 4 + 20 + 24 + 16 + 24)

    def loss_fn(x_, w_, b_):
        z = x_.conj() * w_ - b_
        return torch.sqrt(z.real.square() + z.imag.square() + eps2).mean()

    def eager_step():
        tw.grad = None
        tbias.grad = None
        l = loss_fn(tx, tw, tbias)
        l.backward()
        with torch.no_grad():
            tw.add_(tw.grad, alpha=-1e-4)
            tbias.add_(tbias.grad, alpha=-1e-4)

    e_st = time_fn(eager_step, warmup, iters, False)
    step_entry = {
        "pt_eager_us": e_st["median_us"],
        "pt_eager_p95_us": e_st["p95_us"],
        "pt_eager_p99_us": e_st["p99_us"],
        "pt_eager_gbps": (bytes_step / 1e9) / (e_st["median_us"] / 1e6),
    }
    tw_c = det_complex((tb, tf, tt), 22, 0.5, device).clone().requires_grad_(True)
    tb_c = det_complex((1, tf, 1), 23, 0.25, device).clone().requires_grad_(True)
    c_loss, err = try_compile_fn(loss_fn, (tx, tw_c, tb_c))
    if c_loss is not None:
        try:
            def comp_step():
                tw_c.grad = None
                tb_c.grad = None
                l = c_loss(tx, tw_c, tb_c)
                l.backward()
                with torch.no_grad():
                    tw_c.add_(tw_c.grad, alpha=-1e-4)
                    tb_c.add_(tb_c.grad, alpha=-1e-4)
            c_st = time_fn(comp_step, warmup, iters, False)
            step_entry["pt_compile_us"] = c_st["median_us"]
            step_entry["pt_compile_p95_us"] = c_st["p95_us"]
            step_entry["pt_compile_p99_us"] = c_st["p99_us"]
            step_entry["pt_compile_gbps"] = (bytes_step / 1e9) / (c_st["median_us"] / 1e6)
        except Exception as exc:
            step_entry["pt_compile_status"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:140]}"
    else:
        step_entry["pt_compile_status"] = err
    results["complex_tape_spec_step"] = step_entry
    return results


def bench_pt_gpu(warmup: int, iters: int):
    device = "cuda"
    n_dense = 8 * 1024 * 1024
    a = det_complex((n_dense,), 1, 0.5, device)
    b = det_complex((n_dense,), 2, 0.5, device)
    dy_c = det_complex((n_dense,), 3, 0.5, device)
    dy_r = det_f32((n_dense,), 4, 0.5, device)
    out_c = torch.empty_like(a)
    out_r = torch.empty(n_dense, dtype=torch.float32, device=device)

    results = {}

    # Measured device D2D copy ceiling (128 MB = 64 MB read + 64 MB write)
    copy_st = time_fn(lambda: out_c.copy_(a), warmup, iters, True)
    results["_ceiling_d2d_copy_8m"] = {
        "median_us": copy_st["median_us"],
        "p95_us": copy_st["p95_us"],
        "p99_us": copy_st["p99_us"],
        "gbps": (n_dense * 16 / 1e9) / (copy_st["median_us"] / 1e6),
    }

    def record_compiled_graph(entry, fn):
        try:
            stats = time_fn(try_cuda_graph(fn), warmup, iters, True)
            entry["pt_compile_cg_us"] = stats["median_us"]
            entry["pt_compile_cg_p95_us"] = stats["p95_us"]
            entry["pt_compile_cg_p99_us"] = stats["p99_us"]
        except Exception as exc:
            entry["pt_compile_cg_status"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:140]}"

    def record_op(name, eager_fn, bytes_moved, compile_fn=None, compile_args=()):
        e_st = time_fn(eager_fn, warmup, iters, True)
        cg_replay = try_cuda_graph(eager_fn)
        cg_st = time_fn(cg_replay, warmup, iters, True)
        entry = {
            "pt_eager_us": e_st["median_us"],
            "pt_eager_p95_us": e_st["p95_us"],
            "pt_eager_p99_us": e_st["p99_us"],
            "pt_eager_gbps": (bytes_moved / 1e9) / (e_st["median_us"] / 1e6),
            "pt_cg_us": cg_st["median_us"],
            "pt_cg_p95_us": cg_st["p95_us"],
            "pt_cg_p99_us": cg_st["p99_us"],
            "pt_cg_gbps": (bytes_moved / 1e9) / (cg_st["median_us"] / 1e6),
        }
        if compile_fn is not None:
            c_fn, err = try_compile_fn(compile_fn, compile_args)
            if c_fn is not None:
                c_st = time_fn(lambda: c_fn(*compile_args), warmup, iters, True)
                record_compiled_graph(entry, lambda: c_fn(*compile_args))
                entry["pt_compile_us"] = c_st["median_us"]
                entry["pt_compile_p95_us"] = c_st["p95_us"]
                entry["pt_compile_p99_us"] = c_st["p99_us"]
                entry["pt_compile_gbps"] = (bytes_moved / 1e9) / (c_st["median_us"] / 1e6)
            else:
                entry["pt_compile_status"] = err
        results[name] = entry

    record_op(
        "complex_conj_fwd_8m",
        lambda: torch.conj_physical(a, out=out_c),
        n_dense * 16,
        compile_fn=lambda x: torch.conj_physical(x),
        compile_args=(a,),
    )
    record_op(
        "complex_conj_bwd_8m",
        lambda: torch.conj_physical(dy_c, out=out_c),
        n_dense * 16,
        compile_fn=lambda x: torch.conj_physical(x),
        compile_args=(dy_c,),
    )
    record_op(
        "complex_add_fwd_8m",
        lambda: torch.add(a, b, out=out_c),
        n_dense * 24,
        compile_fn=lambda x, y: x + y,
        compile_args=(a, b),
    )
    record_op(
        "complex_mul_fwd_8m",
        lambda: torch.mul(a, b, out=out_c),
        n_dense * 24,
        compile_fn=lambda x, y: x * y,
        compile_args=(a, b),
    )
    record_op(
        "complex_mul_bwd_8m",
        lambda: torch.mul(dy_c, b.conj(), out=out_c),
        n_dense * 24,
        compile_fn=lambda dy, y: dy * y.conj(),
        compile_args=(dy_c, b),
    )
    eps2 = 1e-12
    record_op(
        "complex_abs_fwd_8m",
        lambda: torch.sqrt(a.real.square() + a.imag.square() + eps2, out=out_r),
        n_dense * 12,
        compile_fn=lambda x: torch.sqrt(x.real.square() + x.imag.square() + eps2),
        compile_args=(a,),
    )
    def abs_bwd_eager():
        y = torch.sqrt(a.real.square() + a.imag.square() + eps2)
        s = dy_r / y
        return torch.complex(a.real * s, a.imag * s)
    record_op(
        "complex_abs_bwd_8m",
        abs_bwd_eager,
        n_dense * 20,
        compile_fn=lambda x, dy: torch.complex(
            x.real * (dy / torch.sqrt(x.real.square() + x.imag.square() + eps2)),
            x.imag * (dy / torch.sqrt(x.real.square() + x.imag.square() + eps2)),
        ),
        compile_args=(a, dy_r),
    )

    del a, b, dy_c, dy_r, out_c, out_r
    torch.cuda.empty_cache()

    # Broadcast spectral filter [32, 513, 512] * [1, 513, 1]
    sb, sf, st_dim = 32, 513, 512
    sn = sb * sf * st_dim
    sx = det_complex((sb, sf, st_dim), 10, 0.5, device)
    sfilt = det_complex((1, sf, 1), 11, 0.5, device)
    sdy = det_complex((sb, sf, st_dim), 12, 0.5, device)
    sout = torch.empty_like(sx)
    record_op(
        "complex_bcast_mul_fwd_spec",
        lambda: torch.mul(sx, sfilt, out=sout),
        sn * 16 + sf * 8,
        compile_fn=lambda x, f: x * f,
        compile_args=(sx, sfilt),
    )
    record_op(
        "complex_bcast_mul_bwd_filter",
        lambda: (sdy * sx.conj()).sum(dim=(0, 2), keepdim=True),
        sn * 16 + sf * 8,
        compile_fn=lambda dy, x: (dy * x.conj()).sum(dim=(0, 2), keepdim=True),
        compile_args=(sdy, sx),
    )

    del sx, sfilt, sdy, sout
    torch.cuda.empty_cache()

    # End-to-end complex spectral training step [16, 257, 256]
    tb, tf, tt = 16, 257, 256
    tn = tb * tf * tt
    tx = det_complex((tb, tf, tt), 21, 0.5, device)
    tw = det_complex((tb, tf, tt), 22, 0.5, device).clone().requires_grad_(True)
    tbias = det_complex((1, tf, 1), 23, 0.25, device).clone().requires_grad_(True)
    bytes_step = tn * (16 + 24 + 16 + 12 + 4 + 20 + 24 + 16 + 24)

    def loss_fn(x_, w_, b_):
        z = x_.conj() * w_ - b_
        return torch.sqrt(z.real.square() + z.imag.square() + eps2).mean()

    def eager_step():
        tw.grad = None
        tbias.grad = None
        l = loss_fn(tx, tw, tbias)
        l.backward()
        with torch.no_grad():
            tw.add_(tw.grad, alpha=-1e-4)
            tbias.add_(tbias.grad, alpha=-1e-4)

    torch.cuda.reset_peak_memory_stats()
    e_st = time_fn(eager_step, warmup, iters, True)
    e_mem = torch.cuda.max_memory_reserved()

    # Capture the same gradient replacement policy as eager and compiled steps.
    tw_g = det_complex((tb, tf, tt), 22, 0.5, device).clone().requires_grad_(True)
    tb_g = det_complex((1, tf, 1), 23, 0.25, device).clone().requires_grad_(True)

    def graph_step():
        tw_g.grad = None
        tb_g.grad = None
        l = loss_fn(tx, tw_g, tb_g)
        l.backward()
        with torch.no_grad():
            tw_g.add_(tw_g.grad, alpha=-1e-4)
            tb_g.add_(tb_g.grad, alpha=-1e-4)

    torch.cuda.reset_peak_memory_stats()
    cg_replay = try_cuda_graph(graph_step)
    cg_st = time_fn(cg_replay, warmup, iters, True)
    cg_mem = torch.cuda.max_memory_reserved()

    step_entry = {
        "pt_eager_us": e_st["median_us"],
        "pt_eager_p95_us": e_st["p95_us"],
        "pt_eager_p99_us": e_st["p99_us"],
        "pt_eager_gbps": (bytes_step / 1e9) / (e_st["median_us"] / 1e6),
        "pt_eager_reserved_bytes": e_mem,
        "pt_cg_us": cg_st["median_us"],
        "pt_cg_p95_us": cg_st["p95_us"],
        "pt_cg_p99_us": cg_st["p99_us"],
        "pt_cg_gbps": (bytes_step / 1e9) / (cg_st["median_us"] / 1e6),
        "pt_cg_reserved_bytes": cg_mem,
    }
    tw_c = det_complex((tb, tf, tt), 22, 0.5, device).clone().requires_grad_(True)
    tb_c = det_complex((1, tf, 1), 23, 0.25, device).clone().requires_grad_(True)
    c_loss, err = try_compile_fn(loss_fn, (tx, tw_c, tb_c))
    if c_loss is not None:
        try:
            def comp_step():
                tw_c.grad = None
                tb_c.grad = None
                l = c_loss(tx, tw_c, tb_c)
                l.backward()
                with torch.no_grad():
                    tw_c.add_(tw_c.grad, alpha=-1e-4)
                    tb_c.add_(tb_c.grad, alpha=-1e-4)
            torch.cuda.reset_peak_memory_stats()
            c_st = time_fn(comp_step, warmup, iters, True)
            c_mem = torch.cuda.max_memory_reserved()
            step_entry["pt_compile_us"] = c_st["median_us"]
            step_entry["pt_compile_p95_us"] = c_st["p95_us"]
            step_entry["pt_compile_p99_us"] = c_st["p99_us"]
            step_entry["pt_compile_gbps"] = (bytes_step / 1e9) / (c_st["median_us"] / 1e6)
            step_entry["pt_compile_reserved_bytes"] = c_mem
            record_compiled_graph(step_entry, comp_step)
        except Exception as exc:
            step_entry["pt_compile_status"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:140]}"
    else:
        step_entry["pt_compile_status"] = err
    results["complex_tape_spec_step"] = step_entry
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", required=True, choices=("cpu", "cuda"))
    p.add_argument("--fa-bin", required=True)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--out", default="")
    args = p.parse_args()

    parity = verify_parity(args.fa_bin, args.device)
    bench_pt = bench_pt_gpu if args.device == "cuda" else bench_pt_cpu

    fa_runs = []
    pt_runs = []
    for blk in range(args.blocks):
        if blk % 2 == 0:
            out = subprocess.check_output(
                [args.fa_bin, "--warmup", str(args.warmup), "--iters", str(args.iters)],
                text=True,
            )
            fa_runs.append(json.loads(out))
            pt_runs.append(bench_pt(args.warmup, args.iters))
        else:
            pt_runs.append(bench_pt(args.warmup, args.iters))
            out = subprocess.check_output(
                [args.fa_bin, "--warmup", str(args.warmup), "--iters", str(args.iters)],
                text=True,
            )
            fa_runs.append(json.loads(out))

    measured_ceiling_gbps = None
    if args.device == "cuda":
        measured_ceiling_gbps = statistics.median(r["_ceiling_d2d_copy_8m"]["gbps"] for r in pt_runs)
    else:
        ceil_entries = [
            next(c for c in r["cases"] if c["name"] == "ceiling_memcpy_2m")
            for r in fa_runs
        ]
        measured_ceiling_gbps = statistics.median(e["gbps"] for e in ceil_entries)

    cases_out = []
    vs_eager_ops = []
    vs_best_ops = []
    for base in fa_runs[0]["cases"]:
        name = base["name"]
        fa_entries = [next(c for c in r["cases"] if c["name"] == name) for r in fa_runs]
        row = dict(base)
        row["fa_median_us"] = statistics.median(e["median_us"] for e in fa_entries)
        row["fa_p95_us"] = statistics.median(e["p95_us"] for e in fa_entries)
        row["fa_p99_us"] = statistics.median(e["p99_us"] for e in fa_entries)
        row["fa_gbps"] = statistics.median(e["gbps"] for e in fa_entries)
        if measured_ceiling_gbps and row["fa_gbps"] > 0:
            row["pct_measured_ceiling"] = 100.0 * row["fa_gbps"] / measured_ceiling_gbps

        pt_entries = [r[name] for r in pt_runs if name in r]
        if pt_entries:
            pt_e = statistics.median(e["pt_eager_us"] for e in pt_entries)
            row["pt_eager_us"] = pt_e
            row["pt_eager_p95_us"] = statistics.median(e["pt_eager_p95_us"] for e in pt_entries)
            row["pt_eager_p99_us"] = statistics.median(e["pt_eager_p99_us"] for e in pt_entries)
            row["pt_eager_gbps"] = statistics.median(e["pt_eager_gbps"] for e in pt_entries)
            best_pt = pt_e
            best_mode = "eager"
            for prefix, mode in (("pt_cg", "cudagraph"), ("pt_compile", "inductor"),
                                 ("pt_compile_cg", "compiled_cudagraph")):
                key = f"{prefix}_us"
                scored = [e for e in pt_entries if key in e]
                if len(scored) < len(pt_entries):
                    errors = [e[f"{prefix}_status"] for e in pt_entries if f"{prefix}_status" in e]
                    if scored or errors:
                        row[f"{prefix}_blocks"] = len(scored)
                        row[f"{prefix}_status"] = errors or ["incomplete"]
                if not scored:
                    continue
                row[key] = statistics.median(e[key] for e in scored)
                bw = f"{prefix}_gbps"
                if bw in scored[0]:
                    row[bw] = statistics.median(e[bw] for e in scored)
                if row[key] < best_pt:
                    best_pt, best_mode = row[key], mode
            for mem_key in ("pt_eager_reserved_bytes", "pt_cg_reserved_bytes", "pt_compile_reserved_bytes"):
                if mem_key in pt_entries[0]:
                    row[mem_key] = pt_entries[0][mem_key]
            row["pt_best_mode"] = best_mode
            row["pt_best_us"] = best_pt
            row["speedup_vs_eager"] = pt_e / row["fa_median_us"]
            row["speedup_vs_best"] = best_pt / row["fa_median_us"]
            if row["kind"] != "ceiling":
                vs_eager_ops.append(row["speedup_vs_eager"])
                vs_best_ops.append(row["speedup_vs_best"])
        cases_out.append(row)

    summary = {
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda if args.device == "cuda" else None,
        "blocks": args.blocks,
        "warmup": args.warmup,
        "iters": args.iters,
        "measured_ceiling_gbps": measured_ceiling_gbps,
        "geomean_vs_eager": geomean(vs_eager_ops),
        "geomean_vs_best": geomean(vs_best_ops),
        "parity": parity,
        "fa_blocks": fa_runs,
        "pt_blocks": pt_runs,
        "cases": cases_out,
    }
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
        write_receipt("b1", args, args.out, summary)


if __name__ == "__main__":
    main()
