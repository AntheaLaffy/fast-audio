#!/usr/bin/env python3
"""Ticket A6 paired PyTorch 2.14+ IEEE FP16 mixed-precision (autocast + GradScaler) & operator benchmark harness."""
from pathlib import Path
import argparse
from benchmark_receipt import write_receipt
import json
import math
import subprocess
import time
import torch
import torch.nn.functional as F

GEMV_OP_BATCH = 16


def det_tensor(shape, seed: int, scale: float, device: str, dtype=torch.float16) -> torch.Tensor:
    n = 1
    for d in shape:
        n *= d
    idx = torch.arange(n, dtype=torch.int64)
    vals = (((idx * 173 + seed * 31 + 7) % 127) - 63).to(torch.float32) * (scale / 63.0)
    return vals.reshape(shape).to(device=device, dtype=dtype)


def percentile(vals, p: float) -> float:
    idx = int(round((len(vals) - 1) * p))
    return vals[min(max(idx, 0), len(vals) - 1)]


def geomean(vals):
    valid = [v for v in vals if v is not None and math.isfinite(v) and v > 0.0]
    if not valid:
        return None
    return math.exp(sum(math.log(v) for v in valid) / len(valid))


def time_fn(fn, warmup: int, iters: int, batch: int = 1):
    for _ in range(warmup):
        for _ in range(batch):
            fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        for _ in range(batch):
            fn()
        torch.cuda.synchronize()
        times.append(((time.perf_counter() - t0) * 1e6) / batch)
    times.sort()
    return {
        "median_us": percentile(times, 0.50),
        "p95_us": percentile(times, 0.95),
        "p99_us": percentile(times, 0.99),
    }


def build_train_workload(name: str, device: str):
    def make_master_param(shape, seed: int, scale: float):
        # Match fast-audio FP16 initialization bit-for-bit, then upcast to FP32 master weight.
        t = det_tensor(shape, seed, scale, device, dtype=torch.float16)
        return torch.nn.Parameter(t.float())

    if name == "f16_mlp":
        x = det_tensor((64, 512), 1, 0.25, device, dtype=torch.float16)
        tgt = det_tensor((64, 512), 2, 0.25, device, dtype=torch.float16)
        w1 = make_master_param((512, 1024), 3, 0.04)
        b1 = make_master_param((1024,), 4, 0.01)
        w2 = make_master_param((1024, 512), 5, 0.04)
        b2 = make_master_param((512,), 6, 0.01)
        params = [w1, b1, w2, b2]

        def loss_fn():
            h = F.silu(x @ w1 + b1)
            out = h @ w2 + b2
            return F.mse_loss(out.float(), tgt.float())

        flops = 6.0 * 64 * (512 * 1024 + 1024 * 512)
        return params, loss_fn, 1e-3, flops

    if name == "f16_swiglu":
        x = det_tensor((4096, 512), 11, 0.2, device, dtype=torch.float16)
        tgt = det_tensor((4096, 512), 12, 0.2, device, dtype=torch.float16)
        wg = make_master_param((512, 1536), 13, 0.03)
        wu = make_master_param((512, 1536), 14, 0.03)
        wd = make_master_param((1536, 512), 15, 0.03)
        params = [wg, wu, wd]

        def loss_fn():
            n = F.rms_norm(x, (512,), eps=1e-5)
            out = (F.silu(n @ wg) * (n @ wu)) @ wd + x
            return F.mse_loss(out.float(), tgt.float())

        flops = 6.0 * 4096 * (3 * 512 * 1536)
        return params, loss_fn, 1e-3, flops

    if name == "f16_transformer":
        bs, heads, t, d_head = 4, 8, 512, 64
        d = heads * d_head
        bt = bs * t
        h_ff = 1536
        x = det_tensor((bt, d), 21, 0.2, device, dtype=torch.float16)
        tgt = det_tensor((bt, d), 22, 0.2, device, dtype=torch.float16)
        wq = make_master_param((d, d), 23, 0.03)
        wk = make_master_param((d, d), 24, 0.03)
        wv = make_master_param((d, d), 25, 0.03)
        wo = make_master_param((d, d), 26, 0.03)
        wg = make_master_param((d, h_ff), 27, 0.03)
        wu = make_master_param((d, h_ff), 28, 0.03)
        wd = make_master_param((h_ff, d), 29, 0.03)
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

        dense_flops = 6.0 * bt * (4 * d * d + 3 * d * h_ff)
        sdpa_flops = 7.0 * bs * heads * t * t * d_head
        return params, loss_fn, 1e-4, dense_flops + sdpa_flops

    if name == "f16_conv1d":
        x = det_tensor((8, 256, 1024), 31, 0.2, device, dtype=torch.float16)
        tgt = det_tensor((8, 256, 1024), 32, 0.2, device, dtype=torch.float16)
        w1 = make_master_param((256, 256, 3), 33, 0.02)
        b1 = make_master_param((256,), 34, 0.01)
        w2 = make_master_param((256, 256, 3), 35, 0.02)
        b2 = make_master_param((256,), 36, 0.01)
        params = [w1, b1, w2, b2]

        def loss_fn():
            h1 = F.silu(F.conv1d(x, w1, bias=b1, padding=1))
            out = F.conv1d(h1, w2, bias=b2, padding=1) + x
            return F.mse_loss(out.float(), tgt.float())

        flops = 2.0 * 6.0 * 8 * 1024 * (256 * 256 * 3)
        return params, loss_fn, 1e-3, flops

    raise ValueError(f"unknown training workload: {name}")


def _run_bench_a6_gpu(extra_args, no_cudnn: bool = False):
    prebuilt = Path("target/release/examples/bench_a6_gpu")
    if prebuilt.exists():
        cmd = [str(prebuilt), *extra_args]
    else:
        features = "cuda" if no_cudnn else "cuda,cudnn"
        cmd = [
            "cargo",
            "run",
            "--offline",
            "--release",
            "--features",
            features,
            "--example",
            "bench_a6_gpu",
            "--",
            *extra_args,
        ]
    return subprocess.check_output(cmd, text=True)


def _make_scaler():
    return torch.amp.GradScaler(
        "cuda",
        init_scale=65536.0,
        growth_factor=2.0,
        backoff_factor=0.5,
        growth_interval=2000,
    )


def _build_pt_fp16_eager_step(params, loss_fn, lr: float):
    opt = torch.optim.AdamW(
        params,
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        fused=True,
        capturable=True,
    )
    scaler = _make_scaler()

    def eager_step():
        opt.zero_grad(set_to_none=False)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = loss_fn()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        scaler.step(opt)
        scaler.update()

    return eager_step


def _capture_or_compile_pt_fp16_step(params, loss_fn, lr: float):
    opt = torch.optim.AdamW(
        params,
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        fused=True,
        capturable=True,
    )
    scaler = _make_scaler()
    compiled_loss = torch.compile(loss_fn)

    def fwd_bwd_step():
        opt.zero_grad(set_to_none=False)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = compiled_loss()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        scaler.step(opt)
        scaler.update()

    # Warmup on side stream before attempting full-step CUDAGraph capture.
    try:
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                fwd_bwd_step()
        torch.cuda.current_stream().wait_stream(stream)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fwd_bwd_step()
        g.replay()
        torch.cuda.synchronize()
        return g.replay, "compile+cg"
    except Exception as exc:
        print(f"[WARN] PyTorch FP16+GradScaler CUDAGraph capture fallback ({exc})")
        torch.cuda.synchronize()
        try:
            compiled_ro = torch.compile(loss_fn, mode="reduce-overhead")
            scaler_ro = _make_scaler()

            def ro_step():
                opt.zero_grad(set_to_none=False)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = compiled_ro()
                scaler_ro.scale(loss).backward()
                scaler_ro.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                scaler_ro.step(opt)
                scaler_ro.update()

            ro_step()
            torch.cuda.synchronize()
            return ro_step, "compile(ro)"
        except Exception as exc2:
            print(f"[WARN] PyTorch reduce-overhead fallback ({exc2})")
            scaler_def = _make_scaler()

            def def_step():
                opt.zero_grad(set_to_none=False)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = compiled_loss()
                scaler_def.scale(loss).backward()
                scaler_def.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                scaler_def.step(opt)
                scaler_def.update()

            def_step()
            torch.cuda.synchronize()
            return def_step, "compile(default)"


def build_op_workload(name: str, device: str):
    if name in ("f16_gemv_m1", "f16_gemv_m4"):
        m = 1 if name == "f16_gemv_m1" else 4
        k, n = 2048, 2048
        x = det_tensor((m, k), 41, 0.25, device, dtype=torch.float16)
        w = det_tensor((n, k), 42, 0.04, device, dtype=torch.float16)
        bytes_per_call = (m * k + n * k + m * n) * 2
        flops = 2.0 * m * n * k

        def eager_op():
            with torch.no_grad():
                return F.linear(x, w)

        return eager_op, GEMV_OP_BATCH, flops, bytes_per_call, [x, w]

    sdpa_specs = {
        "f16_sdpa_d64_t1024_infer": (4, 8, 1024, 64, False),
        "f16_sdpa_d64_t1024_train": (4, 8, 1024, 64, True),
        "f16_sdpa_d128_t1024_infer": (4, 8, 1024, 128, False),
        "f16_sdpa_d128_t1024_train": (4, 8, 1024, 128, True),
    }
    if name in sdpa_specs:
        b, h, t, d, is_train = sdpa_specs[name]
        q = det_tensor((b, h, t, d), 51, 0.35, device, dtype=torch.float16)
        k = det_tensor((b, h, t, d), 52, 0.35, device, dtype=torch.float16)
        v = det_tensor((b, h, t, d), 53, 0.35, device, dtype=torch.float16)
        if not is_train:
            flops = 2.0 * b * h * t * t * d

            def infer_op():
                with torch.no_grad():
                    return F.scaled_dot_product_attention(q, k, v, is_causal=True)

            return infer_op, 1, flops, 0, [q, k, v]
        else:
            q.requires_grad_(True)
            k.requires_grad_(True)
            v.requires_grad_(True)
            do = det_tensor((b, h, t, d), 54, 0.35, device, dtype=torch.float16)
            flops = 7.0 * b * h * t * t * d

            def train_op():
                if q.grad is not None:
                    q.grad.zero_()
                if k.grad is not None:
                    k.grad.zero_()
                if v.grad is not None:
                    v.grad.zero_()
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                o.backward(do)

            return train_op, 1, flops, 0, [q, k, v, do]

    raise ValueError(f"unknown operator workload: {name}")


def _capture_pt_op(op_fn, batch: int):
    try:
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                op_fn()
        torch.cuda.current_stream().wait_stream(stream)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(batch):
                op_fn()
        g.replay()
        torch.cuda.synchronize()
        return g.replay, "cudagraph", 1
    except Exception as exc:
        print(f"[WARN] PyTorch op CUDAGraph fallback ({exc})")
        return op_fn, "eager", batch


def filter_cases(all_names, kind, only_arg):
    if not only_arg:
        return list(all_names)
    if only_arg == "train":
        return list(all_names) if kind == "train" else []
    if only_arg == "ops":
        return list(all_names) if kind == "op" else []
    wanted = {p.strip() for p in only_arg.split(",") if p.strip()}
    return [n for n in all_names if n in wanted]


def run_benchmark(args):
    gpu_name = torch.cuda.get_device_name(0)
    cc_maj, cc_min = torch.cuda.get_device_capability(0)
    cc_str = f"sm_{cc_maj}{cc_min}"

    all_train = ["f16_mlp", "f16_swiglu", "f16_transformer"]
    if not args.no_cudnn:
        all_train.append("f16_conv1d")
    all_ops = [
        "f16_gemv_m1",
        "f16_gemv_m4",
        "f16_sdpa_d64_t1024_infer",
        "f16_sdpa_d64_t1024_train",
        "f16_sdpa_d128_t1024_infer",
        "f16_sdpa_d128_t1024_train",
    ]

    train_workloads = filter_cases(all_train, "train", args.only)
    op_workloads = filter_cases(all_ops, "op", args.only)

    # 1. 50-step FP16 + GradScaler(init_scale=65536.0) trajectory parity verification
    max_rel = 0.0
    parity_report = {}
    if not args.skip_verify and train_workloads:
        verify_args = ["--verify"]
        if args.only:
            verify_args += ["--only", ",".join(train_workloads)]
        fa_verify_raw = _run_bench_a6_gpu(verify_args, no_cudnn=args.no_cudnn)
        fa_verify = {row["name"]: row for row in json.loads(fa_verify_raw)}
        # Intersect in case bench_a6_gpu was built without cudnn feature
        train_workloads = [n for n in train_workloads if n in fa_verify]

        for name in train_workloads:
            params, loss_fn, lr, _flops = build_train_workload(name, "cuda")
            opt = torch.optim.AdamW(
                params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, fused=True
            )
            scaler = _make_scaler()
            pt_losses = []
            for _ in range(50):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = loss_fn()
                pt_losses.append(float(loss.detach().cpu()))
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                scaler.step(opt)
                scaler.update()

            fa_row = fa_verify[name]
            fa_losses = fa_row["losses"]
            assert len(fa_losses) == 50, f"{name}: expected 50 losses, got {len(fa_losses)}"
            case_rel = max(abs(a - b) / max(abs(b), 1e-6) for a, b in zip(fa_losses, pt_losses))
            max_rel = max(max_rel, case_rel)
            pt_final_scale = float(scaler.get_scale())
            parity_report[name] = {
                "step0_fa": fa_losses[0],
                "step0_pt": pt_losses[0],
                "step49_fa": fa_losses[-1],
                "step49_pt": pt_losses[-1],
                "max_rel_err": case_rel,
                "fa_final_scale": fa_row["final_scale"],
                "pt_final_scale": pt_final_scale,
                "fa_overflow_count": fa_row["overflow_count"],
                "fa_step_count": fa_row["step_count"],
            }
            print(
                f"[PARITY {cc_str}] {name}: step0 fa={fa_losses[0]:.6f} pt={pt_losses[0]:.6f}, "
                f"step49 fa={fa_losses[-1]:.6f} pt={pt_losses[-1]:.6f}, max_rel_err={case_rel:.5f}, "
                f"scale fa={fa_row['final_scale']:.0f} pt={pt_final_scale:.0f}, "
                f"overflows={fa_row['overflow_count']}, steps={fa_row['step_count']}"
            )
            assert case_rel <= 2e-2, f"{name} exceeded 2e-2 rel_err: {case_rel}"

    # 2. Counterbalanced multi-block training benchmarks
    train_amp_speedups = []
    train_eager_speedups = []
    train_reports = []

    for name in train_workloads:
        blk_data = {"FA": [], "PT_AMP": [], "PT_EAGER": []}

        # Phase A: PT_AMP (autocast float16 + GradScaler + compile/CUDAGraph) vs FA
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        amp_params, amp_loss, lr, flops = build_train_workload(name, "cuda")
        amp_step, amp_mode = _capture_or_compile_pt_fp16_step(amp_params, amp_loss, lr)
        amp_step()
        torch.cuda.synchronize()
        amp_peak_bytes = torch.cuda.max_memory_allocated()

        for blk in range(args.blocks):
            order = ("FA", "PT_AMP") if blk % 2 == 0 else ("PT_AMP", "FA")
            for runner in order:
                time.sleep(0.2)
                if runner == "FA":
                    raw = _run_bench_a6_gpu(
                        [
                            "--only",
                            name,
                            "--warmup",
                            str(args.warmup),
                            "--iters",
                            str(args.iters),
                        ],
                        no_cudnn=args.no_cudnn,
                    )
                    rows = json.loads(raw)
                    assert len(rows) == 1 and rows[0]["name"] == name
                    blk_data["FA"].append(rows[0])
                else:
                    blk_data["PT_AMP"].append(time_fn(amp_step, args.warmup, args.iters))

        del amp_step, amp_params, amp_loss
        torch._dynamo.reset()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        # Phase B: PT_FP16_EAGER (autocast float16 + GradScaler)
        torch.cuda.reset_peak_memory_stats()
        eager_params, eager_loss, lr, _ = build_train_workload(name, "cuda")
        eager_step = _build_pt_fp16_eager_step(eager_params, eager_loss, lr)
        eager_step()
        torch.cuda.synchronize()
        eager_peak_bytes = torch.cuda.max_memory_allocated()

        for _ in range(args.blocks):
            blk_data["PT_EAGER"].append(
                time_fn(eager_step, max(5, args.warmup // 2), max(20, args.iters // 3))
            )

        del eager_step, eager_params, eager_loss
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        fa_mid = sorted(blk_data["FA"], key=lambda r: r["median_us"])[args.blocks // 2]
        pt_amp_mid = sorted(blk_data["PT_AMP"], key=lambda r: r["median_us"])[args.blocks // 2]
        pt_eager_mid = sorted(blk_data["PT_EAGER"], key=lambda r: r["median_us"])[args.blocks // 2]

        fa_us = fa_mid["median_us"]
        pt_amp_us = pt_amp_mid["median_us"]
        pt_eager_us = pt_eager_mid["median_us"]

        sp_amp = pt_amp_us / fa_us
        sp_eager = pt_eager_us / fa_us
        train_amp_speedups.append(sp_amp)
        train_eager_speedups.append(sp_eager)

        fa_tflops = flops / (fa_us * 1e6)
        pt_amp_tflops = flops / (pt_amp_us * 1e6)
        fa_tracked_bytes = (
            fa_mid["weights_bytes"]
            + fa_mid["optimizer_state_bytes"]
            + fa_mid["activation_bytes"]
            + fa_mid["gradient_bytes"]
            + fa_mid["operator_workspace_bytes"]
        )

        print(
            f"[TRAIN {gpu_name} ({cc_str})] {name:16s} fa={fa_us:8.1f} us ({fa_tflops:5.2f} TF, "
            f"p95={fa_mid['p95_us']:7.1f}, uncap={fa_mid['uncaptured_median_us']:7.1f}) | "
            f"pt_amp_fp16({amp_mode})={pt_amp_us:8.1f} us ({sp_amp:.3f}x) | "
            f"pt_fp16_eager={pt_eager_us:8.1f} us ({sp_eager:.3f}x) | "
            f"vram fa={fa_tracked_bytes / 1e6:.1f}MB pt={amp_peak_bytes / 1e6:.1f}MB | "
            f"fused={fa_mid['fused']} captured={fa_mid['captured']}"
        )
        train_reports.append({
            "name": name,
            "fa": fa_mid,
            "fa_tflops": fa_tflops,
            "fa_tracked_bytes": fa_tracked_bytes,
            "fa_block_medians_us": [r["median_us"] for r in blk_data["FA"]],
            "pt_amp_fp16": {
                **pt_amp_mid,
                "mode": amp_mode,
                "tflops": pt_amp_tflops,
                "peak_vram_bytes": amp_peak_bytes,
                "block_medians_us": [r["median_us"] for r in blk_data["PT_AMP"]],
            },
            "pt_fp16_eager": {
                **pt_eager_mid,
                "tflops": flops / (pt_eager_us * 1e6),
                "peak_vram_bytes": eager_peak_bytes,
                "block_medians_us": [r["median_us"] for r in blk_data["PT_EAGER"]],
            },
            "speedup_vs_pt_amp_fp16": sp_amp,
            "speedup_vs_pt_fp16_eager": sp_eager,
            "uncap_to_cap_speedup": fa_mid["uncaptured_median_us"] / fa_us if fa_us > 0 else 0.0,
        })

    # 3. Counterbalanced multi-block standalone operator benchmarks (FP16 GEMV & SDPA)
    op_cg_speedups = []
    op_eager_speedups = []
    op_reports = []

    for name in op_workloads:
        blk_data = {"FA": [], "PT_CG": [], "PT_EAGER": []}

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        op_fn, op_batch, flops, bytes_per_call, _keepalive = build_op_workload(name, "cuda")
        pt_cg_fn, pt_cg_mode, cg_inner_batch = _capture_pt_op(op_fn, op_batch)
        pt_cg_fn()
        torch.cuda.synchronize()
        pt_peak_bytes = torch.cuda.max_memory_allocated()

        for blk in range(args.blocks):
            order = ("FA", "PT_CG", "PT_EAGER") if blk % 2 == 0 else ("PT_CG", "PT_EAGER", "FA")
            for runner in order:
                time.sleep(0.15)
                if runner == "FA":
                    raw = _run_bench_a6_gpu(
                        [
                            "--only",
                            name,
                            "--warmup",
                            str(args.warmup),
                            "--iters",
                            str(args.iters),
                        ],
                        no_cudnn=args.no_cudnn,
                    )
                    rows = json.loads(raw)
                    assert len(rows) == 1 and rows[0]["name"] == name
                    blk_data["FA"].append(rows[0])
                elif runner == "PT_CG":
                    if pt_cg_mode == "cudagraph":
                        # Graph already contains `op_batch` calls; divide elapsed by `op_batch`.
                        raw_t = time_fn(pt_cg_fn, args.warmup, args.iters, batch=1)
                        blk_data["PT_CG"].append({
                            "median_us": raw_t["median_us"] / op_batch,
                            "p95_us": raw_t["p95_us"] / op_batch,
                            "p99_us": raw_t["p99_us"] / op_batch,
                        })
                    else:
                        blk_data["PT_CG"].append(
                            time_fn(pt_cg_fn, args.warmup, args.iters, batch=cg_inner_batch)
                        )
                else:
                    blk_data["PT_EAGER"].append(
                        time_fn(op_fn, max(5, args.warmup // 2), max(20, args.iters // 2), batch=op_batch)
                    )

        del op_fn, pt_cg_fn, _keepalive
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        fa_mid = sorted(blk_data["FA"], key=lambda r: r["median_us"])[args.blocks // 2]
        pt_cg_mid = sorted(blk_data["PT_CG"], key=lambda r: r["median_us"])[args.blocks // 2]
        pt_eager_mid = sorted(blk_data["PT_EAGER"], key=lambda r: r["median_us"])[args.blocks // 2]

        fa_us = fa_mid["median_us"]
        pt_cg_us = pt_cg_mid["median_us"]
        pt_eager_us = pt_eager_mid["median_us"]

        sp_cg = pt_cg_us / fa_us
        sp_eager = pt_eager_us / fa_us
        op_cg_speedups.append(sp_cg)
        op_eager_speedups.append(sp_eager)

        fa_tflops = flops / (fa_us * 1e6)
        pt_cg_tflops = flops / (pt_cg_us * 1e6)
        fa_gb_s = (bytes_per_call / (fa_us * 1e3)) if bytes_per_call > 0 else 0.0
        pt_cg_gb_s = (bytes_per_call / (pt_cg_us * 1e3)) if bytes_per_call > 0 else 0.0
        pt_eager_gb_s = (bytes_per_call / (pt_eager_us * 1e3)) if bytes_per_call > 0 else 0.0
        fa_tracked_bytes = (
            fa_mid["weights_bytes"]
            + fa_mid["activation_bytes"]
            + fa_mid["gradient_bytes"]
            + fa_mid["operator_workspace_bytes"]
        )

        metric_str = (
            f"{fa_gb_s:6.1f} GB/s vs pt={pt_cg_gb_s:6.1f} GB/s"
            if bytes_per_call > 0
            else f"{fa_tflops:5.2f} TF vs pt={pt_cg_tflops:5.2f} TF"
        )
        print(
            f"[OP    {gpu_name} ({cc_str})] {name:25s} fa={fa_us:8.1f} us ({metric_str}) | "
            f"pt({pt_cg_mode})={pt_cg_us:8.1f} us ({sp_cg:.3f}x) | "
            f"pt_eager={pt_eager_us:8.1f} us ({sp_eager:.3f}x) | route={fa_mid['route']}"
        )
        op_reports.append({
            "name": name,
            "fa": fa_mid,
            "fa_tflops": fa_tflops,
            "fa_gb_per_s": fa_gb_s,
            "fa_tracked_bytes": fa_tracked_bytes,
            "fa_block_medians_us": [r["median_us"] for r in blk_data["FA"]],
            "pt_fp16": {
                **pt_cg_mid,
                "mode": pt_cg_mode,
                "tflops": pt_cg_tflops,
                "gb_per_s": pt_cg_gb_s,
                "peak_vram_bytes": pt_peak_bytes,
                "block_medians_us": [r["median_us"] for r in blk_data["PT_CG"]],
            },
            "pt_fp16_eager": {
                **pt_eager_mid,
                "tflops": flops / (pt_eager_us * 1e6),
                "gb_per_s": pt_eager_gb_s,
                "block_medians_us": [r["median_us"] for r in blk_data["PT_EAGER"]],
            },
            "speedup_vs_pt_fp16": sp_cg,
            "speedup_vs_pt_fp16_eager": sp_eager,
        })

    gm_train_amp = geomean(train_amp_speedups)
    gm_train_eager = geomean(train_eager_speedups)
    gm_ops_cg = geomean(op_cg_speedups)
    gm_ops_eager = geomean(op_eager_speedups)
    gm_all = geomean(train_amp_speedups + op_cg_speedups)

    def fmt_gm(v):
        return f"{v:.3f}x" if v is not None else "n/a"

    print(
        f"[A6 {gpu_name} ({cc_str}) GEOMEAN ({args.blocks} blocks)] "
        f"train_vs_pt_amp_fp16={fmt_gm(gm_train_amp)} | "
        f"train_vs_pt_fp16_eager={fmt_gm(gm_train_eager)} | "
        f"ops_vs_pt_fp16={fmt_gm(gm_ops_cg)} | "
        f"ops_vs_pt_fp16_eager={fmt_gm(gm_ops_eager)} | "
        f"all_vs_pt={fmt_gm(gm_all)} | max_50step_rel_err={max_rel:.5f}"
    )

    out_path = args.out or args.json_out
    if out_path:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        out_doc = {
            "gpu": gpu_name,
            "compute_capability": cc_str,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "blocks": args.blocks,
            "warmup": args.warmup,
            "iters": args.iters,
            "max_50step_rel_err": max_rel,
            "parity": parity_report,
            "geomean_train_vs_pt_amp_fp16": gm_train_amp,
            "geomean_train_vs_pt_fp16_eager": gm_train_eager,
            "geomean_ops_vs_pt_fp16": gm_ops_cg,
            "geomean_ops_vs_pt_fp16_eager": gm_ops_eager,
            "geomean_all_vs_pt_fp16": gm_all,
            "train_cases": train_reports,
            "op_cases": op_reports,
        }
        dest.write_text(json.dumps(out_doc, indent=2))
        write_receipt("a6", args, dest, out_doc)
        print(f"[RECEIPT] wrote {dest}")


def main():
    ap = argparse.ArgumentParser(
        description="Ticket A6 FP16 Tensor Core & zero-sync GradScaler vs PyTorch benchmark harness"
    )
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--only", type=str, default=None, help="Case name(s), 'train', or 'ops'")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--no-cudnn", action="store_true")
    ap.add_argument("--out", type=str, default=None, help="Path to write JSON receipt")
    ap.add_argument("--json-out", type=str, default=None, help="Alias for --out")
    args = ap.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
