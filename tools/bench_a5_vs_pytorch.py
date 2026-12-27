#!/usr/bin/env python3
"""Ticket A5 paired PyTorch 2.14+ BF16 mixed-precision training & CPU benchmark harness."""
from pathlib import Path
import argparse
from benchmark_receipt import write_receipt
import json
import math
import subprocess
import time
import torch
import torch.nn.functional as F


def det_tensor(shape, seed: int, scale: float, device: str, dtype=torch.bfloat16) -> torch.Tensor:
    n = 1
    for d in shape:
        n *= d
    idx = torch.arange(n, dtype=torch.int64)
    vals = (((idx * 173 + seed * 31 + 7) % 127) - 63).to(torch.float32) * (scale / 63.0)
    return vals.reshape(shape).to(device=device, dtype=dtype)


def percentile(vals, p: float) -> float:
    idx = int(round((len(vals) - 1) * p))
    return vals[min(max(idx, 0), len(vals) - 1)]


def time_fn(fn, warmup: int, iters: int, sync_cuda: bool):
    for _ in range(warmup):
        fn()
    if sync_cuda:
        torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if sync_cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e6)
    times.sort()
    return {
        "median_us": percentile(times, 0.50),
        "p95_us": percentile(times, 0.95),
        "p99_us": percentile(times, 0.99),
    }


def run_step_with_opt(loss_fn, params, opt):
    opt.zero_grad(set_to_none=True)
    loss = loss_fn()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
    opt.step()
    return loss


def build_gpu_workload(name: str, device: str, param_dtype=torch.bfloat16):
    def make_param(shape, seed: int, scale: float):
        # Match fast-audio BF16 initialization bit-for-bit, then upcast if master FP32.
        t = det_tensor(shape, seed, scale, device, dtype=torch.bfloat16)
        return torch.nn.Parameter(t if param_dtype == torch.bfloat16 else t.float())

    if name == "bf16_mlp":
        x = det_tensor((64, 512), 1, 0.25, device)
        tgt = det_tensor((64, 512), 2, 0.25, device)
        w1 = make_param((512, 1024), 3, 0.04)
        b1 = make_param((1024,), 4, 0.01)
        w2 = make_param((1024, 512), 5, 0.04)
        b2 = make_param((512,), 6, 0.01)
        params = [w1, b1, w2, b2]

        def loss_fn():
            h = F.silu(x @ w1 + b1)
            out = h @ w2 + b2
            return F.mse_loss(out.float(), tgt.float())

        return params, loss_fn

    if name == "bf16_swiglu":
        x = det_tensor((4096, 512), 11, 0.2, device)
        tgt = det_tensor((4096, 512), 12, 0.2, device)
        wg = make_param((512, 1536), 13, 0.03)
        wu = make_param((512, 1536), 14, 0.03)
        wd = make_param((1536, 512), 15, 0.03)
        params = [wg, wu, wd]

        def loss_fn():
            n = F.rms_norm(x, (512,), eps=1e-5)
            out = (F.silu(n @ wg) * (n @ wu)) @ wd + x
            return F.mse_loss(out.float(), tgt.float())

        return params, loss_fn

    if name == "bf16_transformer":
        bs, heads, t, d_head = 4, 8, 512, 64
        d = heads * d_head
        bt = bs * t
        h_ff = 1536
        x = det_tensor((bt, d), 21, 0.2, device)
        tgt = det_tensor((bt, d), 22, 0.2, device)
        wq = make_param((d, d), 23, 0.03)
        wk = make_param((d, d), 24, 0.03)
        wv = make_param((d, d), 25, 0.03)
        wo = make_param((d, d), 26, 0.03)
        wg = make_param((d, h_ff), 27, 0.03)
        wu = make_param((d, h_ff), 28, 0.03)
        wd = make_param((h_ff, d), 29, 0.03)
        params = [wq, wk, wv, wo, wg, wu, wd]

        def loss_fn():
            n1 = F.rms_norm(x, (d,), eps=1e-5)
            q = (n1 @ wq).view(bs, t, heads, d_head).transpose(1, 2)
            k = (n1 @ wk).view(bs, t, heads, d_head).transpose(1, 2)
            v = (n1 @ wv).view(bs, t, heads, d_head).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            af = attn.transpose(1, 2).reshape(bt, d)
            h1 = af @ wo + x
            n2 = F.rms_norm(h1, (d,), eps=1e-5)
            h2 = (F.silu(n2 @ wg) * (n2 @ wu)) @ wd + h1
            return F.mse_loss(h2.float(), tgt.float())

        return params, loss_fn

    if name == "bf16_conv1d":
        x = det_tensor((8, 256, 1024), 31, 0.2, device)
        tgt = det_tensor((8, 256, 1024), 32, 0.2, device)
        w1 = make_param((256, 256, 3), 33, 0.02)
        b1 = make_param((256,), 34, 0.01)
        w2 = make_param((256, 256, 3), 35, 0.02)
        b2 = make_param((256,), 36, 0.01)
        params = [w1, b1, w2, b2]

        def loss_fn():
            h1 = F.silu(F.conv1d(x, w1, bias=b1, padding=1))
            out = F.conv1d(h1, w2, bias=b2, padding=1) + x
            return F.mse_loss(out.float(), tgt.float())

        return params, loss_fn

    raise ValueError(f"unknown workload: {name}")


def _run_bench_a5_gpu(extra_args):
    prebuilt = Path("target/release/examples/bench_a5_gpu")
    if prebuilt.exists():
        cmd = [str(prebuilt), *extra_args]
    else:
        cmd = [
            "cargo",
            "run",
            "--offline",
            "--release",
            "--features",
            "cuda,cudnn",
            "--example",
            "bench_a5_gpu",
            "--",
            *extra_args,
        ]
    return subprocess.check_output(cmd, text=True)


def _build_pt_eager_step(params, loss_fn, lr: float, use_amp: bool):
    opt = torch.optim.AdamW(
        params,
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        fused=True,
        capturable=True,
    )

    def eager_step():
        opt.zero_grad(set_to_none=False)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn()
        else:
            loss = loss_fn()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        opt.step()

    return eager_step


def _capture_or_compile_pt_step(params, loss_fn, lr: float, use_amp: bool):
    opt = torch.optim.AdamW(
        params,
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        fused=True,
        capturable=True,
    )
    compiled_loss = torch.compile(loss_fn)

    def fwd_bwd_step():
        opt.zero_grad(set_to_none=False)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = compiled_loss()
        else:
            loss = compiled_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        opt.step()

    # Warmup on side stream before capturing full-step CUDA Graph.
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            fwd_bwd_step()
    torch.cuda.current_stream().wait_stream(stream)

    try:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fwd_bwd_step()
        torch.cuda.synchronize()
        return g.replay, "compile+cg"
    except Exception as exc:
        print(f"[WARN] PyTorch CUDAGraph capture fallback ({exc})")
        compiled_ro = torch.compile(loss_fn, mode="reduce-overhead")

        def ro_step():
            opt.zero_grad(set_to_none=False)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = compiled_ro()
            else:
                loss = compiled_ro()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            opt.step()

        return ro_step, "compile(ro)"


def run_gpu(args):
    fa_verify_raw = _run_bench_a5_gpu(["--verify"])
    fa_verify = {row["name"]: row for row in json.loads(fa_verify_raw)}

    lrs = {
        "bf16_mlp": 1e-3,
        "bf16_swiglu": 1e-3,
        "bf16_transformer": 1e-4,
        "bf16_conv1d": 1e-3,
    }
    workloads = ["bf16_mlp", "bf16_swiglu", "bf16_transformer", "bf16_conv1d"]

    # 1. Verify 50-step trajectory parity against PyTorch FP32-master + BF16 forward/backward
    max_rel = 0.0
    parity_report = {}
    for name in workloads:
        lr = lrs[name]
        params_bf, loss_fn = build_gpu_workload(name, "cuda", param_dtype=torch.bfloat16)
        masters = [torch.nn.Parameter(p.detach().float().clone()) for p in params_bf]
        opt = torch.optim.AdamW(
            masters, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, fused=True
        )
        pt_losses = []
        for _ in range(50):
            opt.zero_grad(set_to_none=True)
            for p, m in zip(params_bf, masters):
                p.data.copy_(m.data.bfloat16())
                p.grad = None
            loss = loss_fn()
            loss.backward()
            pt_losses.append(float(loss.detach().cpu()))
            for p, m in zip(params_bf, masters):
                m.grad = p.grad.float()
            torch.nn.utils.clip_grad_norm_(masters, max_norm=1.0)
            opt.step()

        fa_losses = fa_verify[name]["losses"]
        assert len(fa_losses) == 50
        case_rel = max(abs(a - b) / max(abs(b), 1e-6) for a, b in zip(fa_losses, pt_losses))
        max_rel = max(max_rel, case_rel)
        parity_report[name] = {
            "step0_fa": fa_losses[0],
            "step0_pt": pt_losses[0],
            "step49_fa": fa_losses[-1],
            "step49_pt": pt_losses[-1],
            "max_rel_err": case_rel,
        }
        print(
            f"[PARITY] {name}: step0 fa={fa_losses[0]:.6f} pt={pt_losses[0]:.6f}, "
            f"step49 fa={fa_losses[-1]:.6f} pt={pt_losses[-1]:.6f}, max_rel_err={case_rel:.5f}"
        )
        assert case_rel <= 2e-2, f"{name} exceeded 2e-2 rel_err: {case_rel}"

    # 2. Counterbalanced multi-block benchmark (run PT_AMP and PT_BF16 in separate phases so
    # PyTorch inductor + CUDAGraph buffer pools never collide on SDPA/Conv workloads)
    gpu_name = torch.cuda.get_device_name(0)
    amp_speedups = []
    bf16_speedups = []
    eager_speedups = []
    case_reports = []

    for name in workloads:
        lr = lrs[name]
        blk_data = {"FA": [], "PT_AMP": [], "PT_BF16": [], "PT_EAGER": []}

        # Phase A: PT_AMP (compile+cg) vs FA (3 counterbalanced blocks)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        amp_params, amp_loss = build_gpu_workload(name, "cuda", param_dtype=torch.float32)
        amp_step, amp_mode = _capture_or_compile_pt_step(amp_params, amp_loss, lr, use_amp=True)
        amp_step()
        torch.cuda.synchronize()
        amp_peak_bytes = torch.cuda.max_memory_allocated()

        for blk in range(args.blocks):
            order = ("FA", "PT_AMP") if blk % 2 == 0 else ("PT_AMP", "FA")
            for runner in order:
                time.sleep(0.25)
                if runner == "FA":
                    raw = _run_bench_a5_gpu([
                        "--case",
                        name,
                        "--warmup",
                        str(args.warmup),
                        "--iters",
                        str(args.iters),
                    ])
                    rows = json.loads(raw)
                    assert len(rows) == 1 and rows[0]["name"] == name
                    blk_data["FA"].append(rows[0])
                else:
                    blk_data["PT_AMP"].append(
                        time_fn(amp_step, args.warmup, args.iters, sync_cuda=True)
                    )

        del amp_step, amp_params, amp_loss
        torch._dynamo.reset()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        # Phase B: PT_BF16 (compile+cg) & PT_EAGER (3 counterbalanced blocks)
        bf_params, bf_loss = build_gpu_workload(name, "cuda", param_dtype=torch.bfloat16)
        bf_step, bf_mode = _capture_or_compile_pt_step(bf_params, bf_loss, lr, use_amp=False)
        bf_step()
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        eager_params, eager_loss = build_gpu_workload(name, "cuda", param_dtype=torch.float32)
        eager_step = _build_pt_eager_step(eager_params, eager_loss, lr, use_amp=True)
        eager_step()
        torch.cuda.synchronize()
        eager_peak_bytes = torch.cuda.max_memory_allocated()

        for blk in range(args.blocks):
            order = ("PT_BF16", "PT_EAGER") if blk % 2 == 0 else ("PT_EAGER", "PT_BF16")
            for runner in order:
                if runner == "PT_BF16":
                    blk_data["PT_BF16"].append(
                        time_fn(bf_step, args.warmup, args.iters, sync_cuda=True)
                    )
                else:
                    blk_data["PT_EAGER"].append(
                        time_fn(
                            eager_step,
                            max(5, args.warmup // 2),
                            max(20, args.iters // 3),
                            sync_cuda=True,
                        )
                    )

        del bf_step, bf_params, bf_loss, eager_step, eager_params, eager_loss
        torch._dynamo.reset()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        fa_runs = sorted(blk_data["FA"], key=lambda r: r["median_us"])
        fa_mid = fa_runs[len(fa_runs) // 2]
        fa_us = fa_mid["median_us"]

        pt_amp_runs = sorted(blk_data["PT_AMP"], key=lambda r: r["median_us"])
        pt_amp_mid = pt_amp_runs[len(pt_amp_runs) // 2]
        pt_amp_us = pt_amp_mid["median_us"]

        pt_bf_runs = sorted(blk_data["PT_BF16"], key=lambda r: r["median_us"])
        pt_bf_mid = pt_bf_runs[len(pt_bf_runs) // 2]
        pt_bf16_us = pt_bf_mid["median_us"]

        pt_eager_runs = sorted(blk_data["PT_EAGER"], key=lambda r: r["median_us"])
        pt_eager_mid = pt_eager_runs[len(pt_eager_runs) // 2]
        pt_eager_us = pt_eager_mid["median_us"]

        sp_amp = pt_amp_us / fa_us
        sp_bf = pt_bf16_us / fa_us
        sp_eager = pt_eager_us / fa_us
        amp_speedups.append(sp_amp)
        bf16_speedups.append(sp_bf)
        eager_speedups.append(sp_eager)

        fa_total_bytes = (
            fa_mid["weights_bytes"]
            + fa_mid["optimizer_state_bytes"]
            + fa_mid["activation_bytes"]
            + fa_mid["gradient_bytes"]
            + fa_mid["operator_workspace_bytes"]
        )
        print(
            f"[GPU {gpu_name}] {name:16s} fa={fa_us:8.1f} us (p95={fa_mid['p95_us']:7.1f}, p99={fa_mid['p99_us']:7.1f}, uncap={fa_mid['uncaptured_median_us']:7.1f}) | "
            f"pt_amp({amp_mode})={pt_amp_us:8.1f} us ({sp_amp:.3f}x) | "
            f"pt_bf16({bf_mode})={pt_bf16_us:8.1f} us ({sp_bf:.3f}x) | "
            f"pt_eager={pt_eager_us:8.1f} us ({sp_eager:.3f}x) | "
            f"fused={fa_mid['fused']} captured={fa_mid['captured']}"
        )
        case_reports.append({
            "name": name,
            "fa": fa_mid,
            "fa_block_medians_us": [r["median_us"] for r in blk_data["FA"]],
            "pt_amp": {**pt_amp_mid, "mode": amp_mode, "peak_vram_bytes": amp_peak_bytes, "block_medians_us": [r["median_us"] for r in blk_data["PT_AMP"]]},
            "pt_bf16": {**pt_bf_mid, "mode": bf_mode, "block_medians_us": [r["median_us"] for r in blk_data["PT_BF16"]]},
            "pt_eager": {**pt_eager_mid, "peak_vram_bytes": eager_peak_bytes, "block_medians_us": [r["median_us"] for r in blk_data["PT_EAGER"]]},
            "speedup_vs_pt_amp": sp_amp,
            "speedup_vs_pt_bf16": sp_bf,
            "speedup_vs_pt_eager": sp_eager,
            "fa_tracked_bytes": fa_total_bytes,
            "uncap_to_cap_speedup": fa_mid["uncaptured_median_us"] / fa_us if fa_us > 0 else 0.0,
        })

    geomean_amp = math.exp(sum(math.log(s) for s in amp_speedups) / len(amp_speedups))
    geomean_bf16 = math.exp(sum(math.log(s) for s in bf16_speedups) / len(bf16_speedups))
    geomean_eager = math.exp(sum(math.log(s) for s in eager_speedups) / len(eager_speedups))
    print(
        f"[GPU {gpu_name} GEOMEAN ({args.blocks} blocks)] vs_pt_amp={geomean_amp:.3f}x | "
        f"vs_pt_bf16={geomean_bf16:.3f}x | vs_pt_eager={geomean_eager:.3f}x | "
        f"(max_50step_rel_err={max_rel:.5f})"
    )
    if args.json_out:
        out_doc = {
            "gpu": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "blocks": args.blocks,
            "warmup": args.warmup,
            "iters": args.iters,
            "max_50step_rel_err": max_rel,
            "parity": parity_report,
            "geomean_vs_pt_amp": geomean_amp,
            "geomean_vs_pt_bf16": geomean_bf16,
            "geomean_vs_pt_eager": geomean_eager,
            "cases": case_reports,
        }
        Path(args.json_out).write_text(json.dumps(out_doc, indent=2))
        write_receipt("a5", args, args.json_out, out_doc)


def run_cpu(args):
    torch.set_num_threads(args.threads)
    prebuilt = Path("target/release/examples/bench_a5_cpu")
    if prebuilt.exists():
        cmd = [
            str(prebuilt),
            "--threads",
            str(args.threads),
            "--warmup",
            str(args.warmup),
            "--iters",
            str(args.iters),
        ]
    else:
        cmd = [
            "cargo",
            "run",
            "--offline",
            "--release",
            "--features",
            "mkl,onednn",
            "--example",
            "bench_a5_cpu",
            "--",
            "--threads",
            str(args.threads),
            "--warmup",
            str(args.warmup),
            "--iters",
            str(args.iters),
        ]
    fa_raw = subprocess.check_output(cmd, text=True)
    fa_json = json.loads(fa_raw)
    print(f"[CPU ISA] {fa_json['isa']} bf16_support={fa_json['bf16_support']} threads={fa_json['threads']}")
    fa_map = {b["name"]: b for b in fa_json["benchmarks"]}

    # Compare matching PyTorch CPU Eager & Inductor workloads
    cpu_cases = {}

    a = det_tensor((512, 512), 1, 0.2, "cpu")
    b = det_tensor((512, 512), 2, 0.04, "cpu")
    cpu_cases["bf16_matmul_512"] = lambda: a @ b

    x1 = det_tensor((8, 128, 512), 3, 0.2, "cpu")
    w1 = det_tensor((128, 128, 3), 4, 0.03, "cpu")
    cpu_cases["bf16_conv1d_fwd"] = lambda: F.conv1d(x1, w1, padding=1)

    xn = det_tensor((32, 512), 5, 0.2, "cpu", dtype=torch.bfloat16).requires_grad_(True)
    dy = det_tensor((32, 512), 6, 0.1, "cpu", dtype=torch.bfloat16)

    def norm_fb():
        if xn.grad is not None:
            xn.grad = None
        y = F.rms_norm(xn, (512,), eps=1e-5)
        y.backward(dy)

    cpu_cases["bf16_rmsnorm_fwd_bwd"] = norm_fb

    xm = det_tensor((32, 256), 7, 0.2, "cpu")
    tm = det_tensor((32, 256), 8, 0.2, "cpu")
    wm1 = torch.nn.Parameter(det_tensor((256, 512), 9, 0.04, "cpu"))
    bm1 = torch.nn.Parameter(det_tensor((512,), 10, 0.01, "cpu"))
    wm2 = torch.nn.Parameter(det_tensor((512, 256), 11, 0.04, "cpu"))
    bm2 = torch.nn.Parameter(det_tensor((256,), 12, 0.01, "cpu"))
    opt_m = torch.optim.AdamW([wm1, bm1, wm2, bm2], lr=1e-3, weight_decay=0.01)

    def mlp_step():
        run_step_with_opt(
            lambda: F.mse_loss((F.silu(xm @ wm1 + bm1) @ wm2 + bm2).float(), tm.float()),
            [wm1, bm1, wm2, bm2],
            opt_m,
        )

    cpu_cases["bf16_mlp_adamw_step"] = mlp_step

    cpu_reports = []
    for name, fn in cpu_cases.items():
        if name not in fa_map:
            continue
        fa_entry = fa_map[name]
        fa_us = fa_entry["median_us"]
        pt_eager = time_fn(fn, args.warmup, args.iters, sync_cuda=False)
        try:
            comp = torch.compile(fn)
            pt_inductor = time_fn(comp, args.warmup, args.iters, sync_cuda=False)
        except Exception as exc:
            print(f"[CPU] {name} compile skipped: {exc}")
            pt_inductor = {"median_us": float("nan"), "p95_us": float("nan"), "p99_us": float("nan")}
        sp_eager = pt_eager["median_us"] / fa_us
        sp_ind = pt_inductor["median_us"] / fa_us if not math.isnan(pt_inductor["median_us"]) else float("nan")
        print(
            f"[CPU] {name:20s} fa={fa_us:8.1f} us (p95={fa_entry['p95_us']:7.1f}, p99={fa_entry['p99_us']:7.1f}) | "
            f"pt_eager={pt_eager['median_us']:8.1f} us ({sp_eager:.2f}x) | "
            f"pt_compile={pt_inductor['median_us']:8.1f} us ({sp_ind:.2f}x)"
        )
        cpu_reports.append({
            "name": name,
            "fa": fa_entry,
            "pt_eager": pt_eager,
            "pt_inductor": None if math.isnan(pt_inductor["median_us"]) else pt_inductor,
            "speedup_vs_pt_eager": sp_eager,
            "speedup_vs_pt_inductor": None if math.isnan(sp_ind) else sp_ind,
        })
    if args.json_out:
        out_doc = {
            "isa": fa_json["isa"],
            "bf16_support": fa_json["bf16_support"],
            "threads": args.threads,
            "torch_version": torch.__version__,
            "warmup": args.warmup,
            "iters": args.iters,
            "cases": cpu_reports,
        }
        Path(args.json_out).write_text(json.dumps(out_doc, indent=2))
        write_receipt("a5", args, args.json_out, out_doc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gpu", "cpu"], required=True)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()
    if args.mode == "gpu":
        run_gpu(args)
    else:
        run_cpu(args)


if __name__ == "__main__":
    main()
