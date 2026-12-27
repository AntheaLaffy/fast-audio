#!/usr/bin/env python3
"""Ticket A1 paired PyTorch 2.14+ benchmark & numerical parity harness.

1. Parity Gate: verifies 10-step mixed-precision BF16 cuda::TypedTape trajectory
   (losses + step-0 dW1/dW2) against PyTorch 2.14+ autocast(bfloat16) on the same GPU.
2. Counterbalanced Benchmark (fa-pt, pt-fa, fa-pt) on the exact same GPU session:
   - Cast HBM bandwidth (16M elements): F32->BF16, BF16->F32, F32->F16, F16->F32, BF16->F16
   - 2-layer Audio FFN [2048, 1024] -> [2048, 2048] -> [2048, 1024]:
     * Strict FP32 Eager & torch.compile
     * Mixed-precision BF16 (autocast + explicit casts) Eager & torch.compile
"""
import argparse
import json
import statistics
import subprocess
import time
import torch
import torch.nn.functional as F
from benchmark_receipt import write_receipt


def percentile(sorted_vals, p: float) -> float:
    idx = int(round((len(sorted_vals) - 1) * p))
    return sorted_vals[min(max(idx, 0), len(sorted_vals) - 1)]


def time_cuda(fn, warmup: int, iters: int):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return {
        "median_ms": percentile(times, 0.50),
        "p95_ms": percentile(times, 0.95),
        "p99_ms": percentile(times, 0.99),
    }


def make_tensor_host(rows: int, cols: int, scale: float, seed: int) -> torch.Tensor:
    n = rows * cols
    idx = torch.arange(n, dtype=torch.int64)
    val = (((idx * 2654435761 + seed * 1013904223) & 1023).to(torch.float32) / 1024.0 - 0.5) * scale
    return val.view(rows, cols)


def verify_parity(fa_bin: str):
    raw = subprocess.check_output([fa_bin, "--verify"], text=True)
    fa = json.loads(raw)
    m, d, h, lr = fa["m"], fa["d"], fa["h"], fa["lr"]
    device = torch.device("cuda")
    x = make_tensor_host(m, d, 0.5, 1).to(device=device, dtype=torch.bfloat16)
    w1 = make_tensor_host(d, h, 0.2, 2).to(device=device, dtype=torch.float32).requires_grad_(True)
    w2 = make_tensor_host(h, d, 0.2, 3).to(device=device, dtype=torch.float32).requires_grad_(True)

    pt_losses = []
    pt_dw1_head = []
    pt_dw2_head = []
    for step in range(10):
        w1.grad = None
        w2.grad = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            w1_b = w1.to(torch.bfloat16)
            w2_b = w2.to(torch.bfloat16)
            xf = x.float()
            n1 = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
            h1 = n1 @ w1_b
            a1 = F.silu(h1)
            out = a1 @ w2_b
            res = out + x
        loss = res.float().pow(2).mean()
        loss.backward()
        pt_losses.append(float(loss.item()))
        if step == 0:
            pt_dw1_head = w1.grad.detach().flatten()[:16].cpu().tolist()
            pt_dw2_head = w2.grad.detach().flatten()[:16].cpu().tolist()
        with torch.no_grad():
            w1.add_(w1.grad, alpha=-lr)
            w2.add_(w2.grad, alpha=-lr)

    max_loss_diff = max(abs(a - b) for a, b in zip(fa["losses"], pt_losses))
    max_dw1_diff = max(abs(a - b) for a, b in zip(fa["step0_dw1_head"], pt_dw1_head))
    max_dw2_diff = max(abs(a - b) for a, b in zip(fa["step0_dw2_head"], pt_dw2_head))
    passed = max_loss_diff <= 2e-3 and max_dw1_diff <= 3e-3 and max_dw2_diff <= 3e-3
    result = {
        "passed": passed,
        "max_loss_diff": max_loss_diff,
        "max_dw1_head_diff": max_dw1_diff,
        "max_dw2_head_diff": max_dw2_diff,
        "fa_losses": fa["losses"],
        "pt_losses": pt_losses,
    }
    if not passed:
        raise RuntimeError(f"A1 BF16 TypedTape vs PyTorch autocast parity FAILED: {json.dumps(result, indent=2)}")
    return result


def bench_pytorch(warmup: int, iters: int):
    device = torch.device("cuda")
    results = {}

    # 1. Cast bandwidth at 16M elements
    n_cast = 16 * 1024 * 1024
    cast_cases = [
        ("cast_f32_to_bf16_16m", torch.float32, torch.bfloat16, 4 + 2),
        ("cast_bf16_to_f32_16m", torch.bfloat16, torch.float32, 2 + 4),
        ("cast_f32_to_f16_16m", torch.float32, torch.float16, 4 + 2),
        ("cast_f16_to_f32_16m", torch.float16, torch.float32, 2 + 4),
        ("cast_bf16_to_f16_16m", torch.bfloat16, torch.float16, 2 + 2),
    ]
    for name, src_dt, dst_dt, bytes_per_el in cast_cases:
        src = torch.zeros(n_cast, device=device, dtype=src_dt)
        dst = torch.empty(n_cast, device=device, dtype=dst_dt)
        st = time_cuda(lambda: dst.copy_(src), warmup, iters)
        gbps = (n_cast * bytes_per_el / 1e9) / (st["median_ms"] / 1e3)
        results[name] = {
            "pt_median_ms": st["median_ms"],
            "pt_p95_ms": st["p95_ms"],
            "pt_p99_ms": st["p99_ms"],
            "pt_gbps": gbps,
        }

    # 2. 2-layer Audio FFN [2048, 1024] -> [2048, 2048] -> [2048, 1024]
    m, d, h = 2048, 1024, 2048
    x_f32 = torch.randn(m, d, device=device, dtype=torch.float32) * 0.25
    x_bf16 = x_f32.to(torch.bfloat16)

    def make_step_fp32(compiled: bool):
        torch.backends.cuda.matmul.allow_tf32 = False
        w1 = (torch.randn(d, h, device=device) * 0.02).requires_grad_(True)
        w2 = (torch.randn(h, d, device=device) * 0.02).requires_grad_(True)

        def forward_loss(x, w1_, w2_):
            inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
            n1 = x * inv_rms
            h1 = n1 @ w1_
            a1 = F.silu(h1)
            out = a1 @ w2_
            res = out + x
            return res.pow(2).mean()

        fn = torch.compile(forward_loss) if compiled else forward_loss

        def step():
            w1.grad = None
            w2.grad = None
            loss = fn(x_f32, w1, w2)
            loss.backward()
            with torch.no_grad():
                w1.add_(w1.grad, alpha=-1e-4)
                w2.add_(w2.grad, alpha=-1e-4)

        return step

    def make_step_bf16(compiled: bool):
        w1 = (torch.randn(d, h, device=device, dtype=torch.float32) * 0.02).requires_grad_(True)
        w2 = (torch.randn(h, d, device=device, dtype=torch.float32) * 0.02).requires_grad_(True)

        def forward_loss(x, w1_, w2_):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                w1_b = w1_.to(torch.bfloat16)
                w2_b = w2_.to(torch.bfloat16)
                xf = x.float()
                n1 = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
                h1 = n1 @ w1_b
                a1 = F.silu(h1)
                out = a1 @ w2_b
                res = out + x
            return res.float().pow(2).mean()

        fn = torch.compile(forward_loss) if compiled else forward_loss

        def step():
            w1.grad = None
            w2.grad = None
            loss = fn(x_bf16, w1, w2)
            loss.backward()
            with torch.no_grad():
                w1.add_(w1.grad, alpha=-1e-4)
                w2.add_(w2.grad, alpha=-1e-4)

        return step

    torch.cuda.reset_peak_memory_stats()
    fp32_eager = time_cuda(make_step_fp32(False), warmup, iters)
    fp32_eager_mem = torch.cuda.max_memory_reserved()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    fp32_c_fn = make_step_fp32(True)
    fp32_c_fn()
    torch.cuda.synchronize()
    fp32_compile_first_ms = (time.perf_counter() - t0) * 1e3
    fp32_compile = time_cuda(fp32_c_fn, warmup, iters)
    fp32_compile_mem = torch.cuda.max_memory_reserved()

    torch.cuda.reset_peak_memory_stats()
    bf16_eager = time_cuda(make_step_bf16(False), warmup, iters)
    bf16_eager_mem = torch.cuda.max_memory_reserved()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    bf16_c_fn = make_step_bf16(True)
    bf16_c_fn()
    torch.cuda.synchronize()
    bf16_compile_first_ms = (time.perf_counter() - t0) * 1e3
    bf16_compile = time_cuda(bf16_c_fn, warmup, iters)
    bf16_compile_mem = torch.cuda.max_memory_reserved()

    results["ffn_2048x1024x2048_fp32_tape_captured"] = {
        "pt_eager_ms": fp32_eager["median_ms"],
        "pt_eager_p95_ms": fp32_eager["p95_ms"],
        "pt_eager_p99_ms": fp32_eager["p99_ms"],
        "pt_eager_reserved_bytes": fp32_eager_mem,
        "pt_compile_first_ms": fp32_compile_first_ms,
        "pt_compile_ms": fp32_compile["median_ms"],
        "pt_compile_p95_ms": fp32_compile["p95_ms"],
        "pt_compile_p99_ms": fp32_compile["p99_ms"],
        "pt_compile_reserved_bytes": fp32_compile_mem,
    }
    results["ffn_2048x1024x2048_bf16_typed_tape_captured"] = {
        "pt_eager_ms": bf16_eager["median_ms"],
        "pt_eager_p95_ms": bf16_eager["p95_ms"],
        "pt_eager_p99_ms": bf16_eager["p99_ms"],
        "pt_eager_reserved_bytes": bf16_eager_mem,
        "pt_compile_first_ms": bf16_compile_first_ms,
        "pt_compile_ms": bf16_compile["median_ms"],
        "pt_compile_p95_ms": bf16_compile["p95_ms"],
        "pt_compile_p99_ms": bf16_compile["p99_ms"],
        "pt_compile_reserved_bytes": bf16_compile_mem,
    }
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fa-bin", required=True)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--out", default="")
    args = p.parse_args()

    parity = verify_parity(args.fa_bin)

    fa_runs = []
    pt_runs = []
    for blk in range(args.blocks):
        if blk % 2 == 0:
            out = subprocess.check_output(
                [args.fa_bin, "--warmup", str(args.warmup), "--iters", str(args.iters)],
                text=True,
            )
            fa_runs.append(json.loads(out))
            pt_runs.append(bench_pytorch(args.warmup, args.iters))
        else:
            pt_runs.append(bench_pytorch(args.warmup, args.iters))
            out = subprocess.check_output(
                [args.fa_bin, "--warmup", str(args.warmup), "--iters", str(args.iters)],
                text=True,
            )
            fa_runs.append(json.loads(out))

    # Aggregate median across counterbalanced blocks
    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "blocks": args.blocks,
        "warmup": args.warmup,
        "iters": args.iters,
        "parity": parity,
        "cases": [],
    }
    names = [b["name"] for b in fa_runs[0]["benchmarks"]]
    for name in names:
        fa_entries = [next(b for b in r["benchmarks"] if b["name"] == name) for r in fa_runs]
        fa_ms = statistics.median(e["median_ms"] for e in fa_entries)
        row = dict(fa_entries[0])
        row["fa_median_ms"] = fa_ms
        row["fa_p95_ms"] = statistics.median(e["p95_ms"] for e in fa_entries)
        row["fa_p99_ms"] = statistics.median(e["p99_ms"] for e in fa_entries)
        if "gbps" in row:
            row["fa_gbps"] = statistics.median(e["gbps"] for e in fa_entries)
        pt_entries = [r[name] for r in pt_runs]
        if "pt_median_ms" in pt_entries[0]:
            pt_ms = statistics.median(e["pt_median_ms"] for e in pt_entries)
            pt_gbps = statistics.median(e["pt_gbps"] for e in pt_entries)
            row["pt_median_ms"] = pt_ms
            row["pt_p95_ms"] = statistics.median(e["pt_p95_ms"] for e in pt_entries)
            row["pt_p99_ms"] = statistics.median(e["pt_p99_ms"] for e in pt_entries)
            row["pt_gbps"] = pt_gbps
            row["speedup_vs_pt"] = pt_ms / fa_ms
        else:
            pt_e = statistics.median(e["pt_eager_ms"] for e in pt_entries)
            pt_c = statistics.median(e["pt_compile_ms"] for e in pt_entries)
            row["pt_eager_ms"] = pt_e
            row["pt_eager_p95_ms"] = statistics.median(e["pt_eager_p95_ms"] for e in pt_entries)
            row["pt_eager_p99_ms"] = statistics.median(e["pt_eager_p99_ms"] for e in pt_entries)
            row["pt_compile_ms"] = pt_c
            row["pt_compile_p95_ms"] = statistics.median(e["pt_compile_p95_ms"] for e in pt_entries)
            row["pt_compile_p99_ms"] = statistics.median(e["pt_compile_p99_ms"] for e in pt_entries)
            row["pt_compile_first_ms"] = statistics.median(e["pt_compile_first_ms"] for e in pt_entries)
            row["pt_eager_reserved_bytes"] = pt_entries[0]["pt_eager_reserved_bytes"]
            row["pt_compile_reserved_bytes"] = pt_entries[0]["pt_compile_reserved_bytes"]
            row["speedup_vs_pt_eager"] = pt_e / fa_ms
            row["speedup_vs_pt_compile"] = pt_c / fa_ms
        summary["cases"].append(row)

    text = json.dumps(summary, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
        write_receipt("a1", args, args.out, summary)


if __name__ == "__main__":
    main()
