#!/usr/bin/env python3
"""Ticket A2 paired PyTorch 2.14+ benchmark & numerical parity harness.

Covers:
1. Parity Gate: GEMV (M=1,4) & GEMM (M=128) with fused GeluBias (approximate='tanh') and SiluBias vs PyTorch.
2. Counterbalanced 3-block comparison against PyTorch 2.14+ (Eager, torch.compile, and CUDA Graph):
   - Low-batch inference GEMV (M=1..4) under torch.inference_mode()
   - Dense Tensor Core GEMM (M=512..4096) with & without fused Bias+GELU/SiLU
   - Strided Batched BMM ([16, 512, 64] @ [16, 64, 512])
   - 2-layer Audio FFN TypedTape training step (forward+backward+SGD)
"""
import argparse
import json
import statistics
import subprocess
import torch
import torch.nn.functional as F
from benchmark_receipt import write_receipt


def percentile(vals, p: float) -> float:
    idx = int(round((len(vals) - 1) * p))
    return vals[min(max(idx, 0), len(vals) - 1)]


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


def capture_graph_fn(fn):
    # Warmup on side stream before CUDA Graph capture (PyTorch requirement)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g.replay


def make_tensor_host(shape, scale: float, seed: int) -> torch.Tensor:
    n = 1
    for d in shape:
        n *= d
    idx = torch.arange(n, dtype=torch.int64)
    val = (((idx * 2654435761 + seed * 1013904223) & 1023).to(torch.float32) / 1024.0 - 0.5) * scale
    return val.view(*shape)


def verify_parity(fa_bin: str, dtype_arg: str):
    raw = subprocess.check_output([fa_bin, "--dtype", dtype_arg, "--verify"], text=True)
    fa = json.loads(raw)
    dt = torch.bfloat16 if fa["dtype"] == "bf16" else torch.float16
    tol = 5e-2 if dt == torch.bfloat16 else 2e-2
    device = torch.device("cuda")
    report = {"dtype": fa["dtype"], "passed": True, "cases": []}
    for c in fa["checks"]:
        m, n, k = c["m"], c["n"], c["k"]
        a = make_tensor_host((m, k), 0.4, 11).to(device=device, dtype=dt)
        b = make_tensor_host((n, k), 0.2, 22).to(device=device, dtype=dt)
        bias = make_tensor_host((n,), 0.2, 33).to(device=device, dtype=dt)
        y = F.linear(a, b, bias)
        if "gelu" in c["name"]:
            y = F.gelu(y, approximate="tanh")
        elif "silu" in c["name"]:
            y = F.silu(y)
        pt_head = y.float().flatten()[:16].cpu().tolist()
        max_diff = max(abs(x - y_) for x, y_ in zip(c["head"], pt_head))
        ok = max_diff <= tol
        report["passed"] = report["passed"] and ok
        report["cases"].append({"name": c["name"], "route": c["route"], "max_diff": max_diff, "passed": ok})
    if not report["passed"]:
        raise RuntimeError(f"A2 parity FAILED: {json.dumps(report, indent=2)}")
    return report


def bench_pytorch(dt_str: str, warmup: int, iters: int):
    device = torch.device("cuda")
    dt = torch.bfloat16 if dt_str == "bf16" else torch.float16
    results = {}

    def run_linear_case(name, m, n, k, act, use_bias, is_infer):
        x = torch.randn(m, k, device=device, dtype=dt) * 0.2
        w = torch.randn(n, k, device=device, dtype=dt) * 0.05
        b = (torch.randn(n, device=device, dtype=dt) * 0.05) if use_bias else None

        def op():
            y = F.linear(x, w, b)
            if act == "gelu":
                return F.gelu(y, approximate="tanh")
            if act == "silu":
                return F.silu(y)
            return y

        ctx = torch.inference_mode() if is_infer else torch.no_grad()
        with ctx:
            st_eager = time_cuda(op, warmup, iters)
            compiled = torch.compile(op)
            st_compile = time_cuda(compiled, warmup, iters)
            graph_fn = capture_graph_fn(op)
            st_graph = time_cuda(graph_fn, warmup, iters)
            st_cc = time_cuda(capture_graph_fn(compiled), warmup, iters)
        best_ms = min(st_eager["median_ms"], st_compile["median_ms"], st_graph["median_ms"], st_cc["median_ms"])
        results[name] = {
            "pt_eager_ms": st_eager["median_ms"],
            "pt_compile_ms": st_compile["median_ms"],
            "pt_graph_ms": st_graph["median_ms"],
            "pt_compile_graph_ms": st_cc["median_ms"],
            "pt_best_ms": best_ms,
        }

    # 1. GEMV inference cases
    run_linear_case("gemv_m1_4096x4096", 1, 4096, 4096, None, False, True)
    run_linear_case("gemv_m1_4096x4096_gelu_bias", 1, 4096, 4096, "gelu", True, True)
    run_linear_case("gemv_m1_4096x4096_silu_bias", 1, 4096, 4096, "silu", True, True)
    run_linear_case("gemv_m4_4096x4096", 4, 4096, 4096, None, False, True)
    run_linear_case("gemv_m4_4096x4096_silu_bias", 4, 4096, 4096, "silu", True, True)
    run_linear_case("gemv_m1_2048x1024_silu_bias", 1, 2048, 1024, "silu", True, True)
    run_linear_case("gemv_m4_2048x1024_silu_bias", 4, 2048, 1024, "silu", True, True)

    # 2. Dense GEMM cases
    run_linear_case("gemm_m512_2048x1024", 512, 2048, 1024, None, False, True)
    run_linear_case("gemm_m2048_2048x1024", 2048, 2048, 1024, None, False, True)
    run_linear_case("gemm_m2048_2048x1024_gelu_bias", 2048, 2048, 1024, "gelu", True, True)
    run_linear_case("gemm_m2048_2048x1024_silu_bias", 2048, 2048, 1024, "silu", True, True)
    run_linear_case("gemm_m4096_1024x1024", 4096, 1024, 1024, None, False, True)

    # 3. Strided Batched BMM
    with torch.inference_mode():
        ba = torch.randn(16, 512, 64, device=device, dtype=dt) * 0.2
        bb = torch.randn(16, 64, 512, device=device, dtype=dt) * 0.2
        op_bmm = lambda: torch.bmm(ba, bb)
        st_e = time_cuda(op_bmm, warmup, iters)
        st_g = time_cuda(capture_graph_fn(op_bmm), warmup, iters)
        compiled_bmm = torch.compile(op_bmm)
        st_c = time_cuda(compiled_bmm, warmup, iters)
        st_cc = time_cuda(capture_graph_fn(compiled_bmm), warmup, iters)
        results["bmm_16x512x64x512"] = {
            "pt_eager_ms": st_e["median_ms"],
            "pt_compile_ms": st_c["median_ms"],
            "pt_compile_graph_ms": st_cc["median_ms"],
            "pt_graph_ms": st_g["median_ms"],
            "pt_best_ms": min(st_e["median_ms"], st_g["median_ms"], st_c["median_ms"], st_cc["median_ms"]),
        }

    # 4. 2-layer FFN mixed-precision training step
    m, d, h = 2048, 1024, 2048
    x = (torch.randn(m, d, device=device, dtype=torch.float32) * 0.25).to(dt)

    def make_step(compiled: bool):
        w1 = (torch.randn(d, h, device=device, dtype=torch.float32) * 0.02).requires_grad_(True)
        w2 = (torch.randn(h, d, device=device, dtype=torch.float32) * 0.02).requires_grad_(True)

        def fwd_loss(x_, w1_, w2_):
            with torch.autocast("cuda", dtype=dt):
                w1_l = w1_.to(dt)
                w2_l = w2_.to(dt)
                xf = x_.float()
                n1 = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)).to(dt)
                h1 = n1 @ w1_l
                a1 = F.silu(h1)
                out = a1 @ w2_l
                res = out + x_
            return res.float().pow(2).mean()

        fn = torch.compile(fwd_loss) if compiled else fwd_loss

        def step():
            w1.grad = None
            w2.grad = None
            loss = fn(x, w1, w2)
            loss.backward()
            with torch.no_grad():
                w1.add_(w1.grad, alpha=-1e-4)
                w2.add_(w2.grad, alpha=-1e-4)

        return step

    torch.cuda.reset_peak_memory_stats()
    st_fe = time_cuda(make_step(False), warmup, iters)
    fe_mem = torch.cuda.max_memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    st_fc = time_cuda(make_step(True), warmup, iters)
    fc_mem = torch.cuda.max_memory_reserved()
    st_fg = time_cuda(capture_graph_fn(make_step(False)), warmup, iters)
    st_fcg = time_cuda(capture_graph_fn(make_step(True)), warmup, iters)
    results["ffn_2048x1024x2048_tc_typed_tape_captured"] = {
        "pt_eager_ms": st_fe["median_ms"],
        "pt_compile_ms": st_fc["median_ms"],
        "pt_graph_ms": st_fg["median_ms"],
        "pt_compile_graph_ms": st_fcg["median_ms"],
        "pt_best_ms": min(st_fe["median_ms"], st_fc["median_ms"], st_fg["median_ms"], st_fcg["median_ms"]),
        "pt_eager_reserved_bytes": fe_mem,
        "pt_compile_reserved_bytes": fc_mem,
    }
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fa-bin", required=True)
    p.add_argument("--dtype", default="auto")
    p.add_argument("--warmup", type=int, default=15)
    p.add_argument("--iters", type=int, default=60)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--out", default="")
    args = p.parse_args()

    parity = verify_parity(args.fa_bin, args.dtype)
    dt_str = parity["dtype"]

    fa_runs = []
    pt_runs = []
    for blk in range(args.blocks):
        if blk % 2 == 0:
            out = subprocess.check_output(
                [args.fa_bin, "--dtype", dt_str, "--warmup", str(args.warmup), "--iters", str(args.iters)],
                text=True,
            )
            fa_runs.append(json.loads(out))
            pt_runs.append(bench_pytorch(dt_str, args.warmup, args.iters))
        else:
            pt_runs.append(bench_pytorch(dt_str, args.warmup, args.iters))
            out = subprocess.check_output(
                [args.fa_bin, "--dtype", dt_str, "--warmup", str(args.warmup), "--iters", str(args.iters)],
                text=True,
            )
            fa_runs.append(json.loads(out))

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "dtype": dt_str,
        "blocks": args.blocks,
        "parity": parity,
        "fa_blocks": fa_runs,
        "pt_blocks": pt_runs,
        "cases": [],
    }
    for b in fa_runs[0]["benchmarks"]:
        name = b["name"]
        fa_entries = [next(x for x in r["benchmarks"] if x["name"] == name) for r in fa_runs]
        pt_entries = [r[name] for r in pt_runs]
        fa_ms = statistics.median(e["median_ms"] for e in fa_entries)
        pt_e = statistics.median(e["pt_eager_ms"] for e in pt_entries)
        pt_c = statistics.median(e["pt_compile_ms"] for e in pt_entries)
        pt_g = statistics.median(e["pt_graph_ms"] for e in pt_entries)
        pt_cc = statistics.median(e["pt_compile_graph_ms"] for e in pt_entries)
        pt_best = min(pt_e, pt_c, pt_g, pt_cc)
        row = dict(fa_entries[0])
        row["fa_median_ms"] = fa_ms
        row["fa_p95_ms"] = statistics.median(e["p95_ms"] for e in fa_entries)
        row["fa_p99_ms"] = statistics.median(e["p99_ms"] for e in fa_entries)
        if "gbps" in row:
            row["fa_gbps"] = statistics.median(e["gbps"] for e in fa_entries)
        if "tflops" in row:
            row["fa_tflops"] = statistics.median(e["tflops"] for e in fa_entries)
        row["pt_eager_ms"] = pt_e
        row["pt_compile_ms"] = pt_c
        row["pt_graph_ms"] = pt_g
        row["pt_compile_graph_ms"] = pt_cc
        row["pt_best_ms"] = pt_best
        row["speedup_vs_eager"] = pt_e / fa_ms
        row["speedup_vs_best"] = pt_best / fa_ms
        if "pt_compile_reserved_bytes" in pt_entries[0]:
            row["pt_eager_reserved_bytes"] = pt_entries[0]["pt_eager_reserved_bytes"]
            row["pt_compile_reserved_bytes"] = pt_entries[0]["pt_compile_reserved_bytes"]
        summary["cases"].append(row)

    text = json.dumps(summary, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
        write_receipt("a2", args, args.out, summary)


if __name__ == "__main__":
    main()
