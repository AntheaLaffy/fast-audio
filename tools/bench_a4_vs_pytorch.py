#!/usr/bin/env python3
"""Ticket A4 paired PyTorch 2.14+ BF16 FlashAttention-2 / cuDNN SDPA benchmark & parity harness."""
import argparse
from benchmark_receipt import write_receipt
import json
import statistics
import subprocess
import time
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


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


def det_tensor(shape, seed: int, scale: float) -> torch.Tensor:
    n = 1
    for d in shape:
        n *= d
    idx = torch.arange(n, dtype=torch.int64)
    val = (((idx * 2654435761 + seed * 1013904223) & 1023).to(torch.float32) / 1024.0 - 0.5) * scale
    return val.view(*shape)


def verify_parity(fa_bin: str):
    raw = subprocess.check_output([fa_bin, "--verify"], text=True)
    fa = json.loads(raw)
    device = torch.device("cuda")
    report = {"dtype": "bf16", "passed": True, "cases": []}

    for c in fa["checks"]:
        b, hq, hkv, tq, tk, d, causal = c["b"], c["hq"], c["hkv"], c["tq"], c["tk"], c["d"], c["causal"]
        q = det_tensor((b, hq, tq, d), 1, 0.7).to(device=device, dtype=torch.bfloat16).requires_grad_(True)
        k = det_tensor((b, hkv, tk, d), 2, 0.7).to(device=device, dtype=torch.bfloat16).requires_grad_(True)
        v = det_tensor((b, hkv, tk, d), 3, 0.7).to(device=device, dtype=torch.bfloat16).requires_grad_(True)
        do = det_tensor((b, hq, tq, d), 4, 0.7).to(device=device, dtype=torch.bfloat16)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=(hq != hkv))
        y.backward(do)

        diffs = {
            "o": max(abs(a - b_) for a, b_ in zip(c["o_head"], y.detach().float().flatten()[:16].cpu().tolist())),
            "o_inf": max(abs(a - b_) for a, b_ in zip(c["o_inf_head"], y.detach().float().flatten()[:16].cpu().tolist())),
            "dq": max(abs(a - b_) for a, b_ in zip(c["dq_head"], q.grad.float().flatten()[:16].cpu().tolist())),
            "dk": max(abs(a - b_) for a, b_ in zip(c["dk_head"], k.grad.float().flatten()[:16].cpu().tolist())),
            "dv": max(abs(a - b_) for a, b_ in zip(c["dv_head"], v.grad.float().flatten()[:16].cpu().tolist())),
        }
        ok = diffs["o"] <= 3e-2 and diffs["o_inf"] <= 3e-2 and diffs["dq"] <= 5e-2 and diffs["dk"] <= 5e-2 and diffs["dv"] <= 5e-2
        report["passed"] = report["passed"] and ok
        report["cases"].append({"name": c["name"], "diffs": diffs, "passed": ok})

    tc = fa["typed_tape_check"]
    b, hq, hkv, t, d, causal = tc["b"], tc["hq"], tc["hkv"], tc["t"], tc["d"], tc["causal"]
    q = det_tensor((b, hq, t, d), 1, 0.7).to(device=device, dtype=torch.bfloat16).requires_grad_(True)
    k = det_tensor((b, hkv, t, d), 2, 0.7).to(device=device, dtype=torch.bfloat16).requires_grad_(True)
    v = det_tensor((b, hkv, t, d), 3, 0.7).to(device=device, dtype=torch.bfloat16).requires_grad_(True)
    w = det_tensor((b, hq, t, d), 4, 0.7).to(device=device, dtype=torch.bfloat16)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=(hq != hkv))
    loss = (y * w).float().sum()
    loss.backward()
    tdiffs = {
        "dq": max(abs(a - b_) for a, b_ in zip(tc["dq_head"], q.grad.float().flatten()[:16].cpu().tolist())),
        "dk": max(abs(a - b_) for a, b_ in zip(tc["dk_head"], k.grad.float().flatten()[:16].cpu().tolist())),
        "dv": max(abs(a - b_) for a, b_ in zip(tc["dv_head"], v.grad.float().flatten()[:16].cpu().tolist())),
    }
    tok = all(val <= 5e-2 for val in tdiffs.values())
    report["passed"] = report["passed"] and tok
    report["typed_tape_check"] = {"diffs": tdiffs, "passed": tok}

    if not report["passed"]:
        raise RuntimeError(f"A4 parity FAILED: {json.dumps(report, indent=2)}")
    return report


def try_time_sdpa(backend, q, k, v, do, causal, enable_gqa, warmup, iters):
    try:
        def fwd_only():
            with torch.inference_mode(), sdpa_kernel(backend):
                return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=enable_gqa)

        st_fwd = time_cuda(fwd_only, warmup, iters)

        q_t = q.detach().clone().requires_grad_(True)
        k_t = k.detach().clone().requires_grad_(True)
        v_t = v.detach().clone().requires_grad_(True)

        def train_step():
            q_t.grad = None
            k_t.grad = None
            v_t.grad = None
            with sdpa_kernel(backend):
                y = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=causal, enable_gqa=enable_gqa)
            y.backward(do)

        st_train = time_cuda(train_step, warmup, iters)
        return st_fwd["median_ms"], st_train["median_ms"]
    except Exception:
        return None, None


def bench_pytorch(case_specs, warmup: int, iters: int):
    device = torch.device("cuda")
    results = {}
    for c in case_specs:
        name = c["name"]
        b, hq, hkv, t, d, causal = c["b"], c["hq"], c["hkv"], c["t"], c["d"], c["causal"]
        enable_gqa = (hq != hkv)
        q = det_tensor((b, hq, t, d), 11, 0.5).to(device=device, dtype=torch.bfloat16)
        k = det_tensor((b, hkv, t, d), 12, 0.5).to(device=device, dtype=torch.bfloat16)
        v = det_tensor((b, hkv, t, d), 13, 0.5).to(device=device, dtype=torch.bfloat16)
        do = det_tensor((b, hq, t, d), 14, 0.5).to(device=device, dtype=torch.bfloat16)

        flash_fwd, flash_tr = try_time_sdpa(SDPBackend.FLASH_ATTENTION, q, k, v, do, causal, enable_gqa, warmup, iters)
        cudnn_fwd, cudnn_tr = try_time_sdpa(SDPBackend.CUDNN_ATTENTION, q, k, v, do, causal, enable_gqa, warmup, iters)
        auto_fwd, auto_tr = try_time_sdpa(
            [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION],
            q, k, v, do, causal, enable_gqa, warmup, iters
        )
        fwd_cands = [x for x in (flash_fwd, cudnn_fwd, auto_fwd) if x is not None]
        tr_cands = [x for x in (flash_tr, cudnn_tr, auto_tr) if x is not None]
        results[name] = {
            "flash_fwd_ms": flash_fwd,
            "cudnn_fwd_ms": cudnn_fwd,
            "best_fwd_ms": min(fwd_cands) if fwd_cands else None,
            "flash_train_ms": flash_tr,
            "cudnn_train_ms": cudnn_tr,
            "best_train_ms": min(tr_cands) if tr_cands else None,
        }
        time.sleep(0.05)

    # PyTorch CUDA Graph equivalent of TypedTape step (GQA T=1024 D=64)
    b, hq, hkv, t, d = 4, 8, 2, 1024, 64
    q_g = det_tensor((b, hq, t, d), 21, 0.4).to(device=device, dtype=torch.bfloat16).requires_grad_(True)
    k_g = det_tensor((b, hkv, t, d), 22, 0.4).to(device=device, dtype=torch.bfloat16).requires_grad_(True)
    v_g = det_tensor((b, hkv, t, d), 23, 0.4).to(device=device, dtype=torch.bfloat16).requires_grad_(True)
    do_g = det_tensor((b, hq, t, d), 24, 0.4).to(device=device, dtype=torch.bfloat16)
    opt = torch.optim.SGD([q_g, k_g, v_g], lr=1e-4)

    def tape_step_pt():
        opt.zero_grad(set_to_none=False)
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            y = F.scaled_dot_product_attention(q_g, k_g, v_g, is_causal=True, enable_gqa=True)
        y.backward(do_g)
        opt.step()

    replay_fn = capture_graph_fn(tape_step_pt)
    st_tape = time_cuda(replay_fn, warmup, iters)
    results["typed_tape_gqa_t1024_d64_causal_captured"] = {
        "pt_graph_ms": st_tape["median_ms"],
        "pt_graph_p99_ms": st_tape["p99_ms"],
    }
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fa-bin", required=True)
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--iters", type=int, default=25)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--out", default="")
    args = p.parse_args()

    parity = verify_parity(args.fa_bin)
    print(f"Parity PASSED ({len(parity['cases'])} kernel cases + TypedTape)")

    fa_runs, pt_runs = [], []
    probe = json.loads(subprocess.check_output(
        [args.fa_bin, "--warmup", "2", "--iters", "5"], text=True
    ))
    case_specs = probe["cases"]

    for blk in range(args.blocks):
        if blk % 2 == 0:
            fa_runs.append(json.loads(subprocess.check_output(
                [args.fa_bin, "--warmup", str(args.warmup), "--iters", str(args.iters)], text=True
            )))
            pt_runs.append(bench_pytorch(case_specs, args.warmup, args.iters))
        else:
            pt_runs.append(bench_pytorch(case_specs, args.warmup, args.iters))
            fa_runs.append(json.loads(subprocess.check_output(
                [args.fa_bin, "--warmup", str(args.warmup), "--iters", str(args.iters)], text=True
            )))

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "dtype": "bf16",
        "parity": parity,
        "cases": [],
    }

    print("\n| Case | FA Infer ms | PT Best Infer ms | Infer Speedup | FA Train ms | PT Best Train ms | Train Speedup | FA TFLOPS (Inf / Tr) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for idx, c in enumerate(case_specs):
        name = c["name"]
        fa_inf = statistics.median(r["cases"][idx]["infer_median_ms"] for r in fa_runs)
        fa_tr = statistics.median(r["cases"][idx]["train_median_ms"] for r in fa_runs)
        fa_inf_tf = statistics.median(r["cases"][idx]["infer_tflops"] for r in fa_runs)
        fa_tr_tf = statistics.median(r["cases"][idx]["train_tflops"] for r in fa_runs)

        pt_inf = statistics.median(p_[name]["best_fwd_ms"] for p_ in pt_runs)
        pt_tr = statistics.median(p_[name]["best_train_ms"] for p_ in pt_runs)
        pt_flash_inf = statistics.median(p_[name]["flash_fwd_ms"] for p_ in pt_runs) if pt_runs[0][name]["flash_fwd_ms"] is not None else None
        pt_cudnn_inf = statistics.median(p_[name]["cudnn_fwd_ms"] for p_ in pt_runs) if pt_runs[0][name]["cudnn_fwd_ms"] is not None else None
        pt_flash_tr = statistics.median(p_[name]["flash_train_ms"] for p_ in pt_runs) if pt_runs[0][name]["flash_train_ms"] is not None else None
        pt_cudnn_tr = statistics.median(p_[name]["cudnn_train_ms"] for p_ in pt_runs) if pt_runs[0][name]["cudnn_train_ms"] is not None else None

        inf_sp = pt_inf / fa_inf
        tr_sp = pt_tr / fa_tr
        print(f"| `{name}` | {fa_inf:.3f} | {pt_inf:.3f} | **{inf_sp:.2f}x** | {fa_tr:.3f} | {pt_tr:.3f} | **{tr_sp:.2f}x** | {fa_inf_tf:.1f} / {fa_tr_tf:.1f} |")

        summary["cases"].append({
            "name": name,
            "b": c["b"], "hq": c["hq"], "hkv": c["hkv"], "t": c["t"], "d": c["d"], "causal": c["causal"],
            "fa_infer_ms": fa_inf,
            "fa_infer_p95_ms": statistics.median(r["cases"][idx]["infer_p95_ms"] for r in fa_runs),
            "fa_infer_p99_ms": statistics.median(r["cases"][idx]["infer_p99_ms"] for r in fa_runs),
            "fa_infer_tflops": fa_inf_tf,
            "pt_best_infer_ms": pt_inf,
            "pt_flash_infer_ms": pt_flash_inf,
            "pt_cudnn_infer_ms": pt_cudnn_inf,
            "infer_speedup_vs_best": inf_sp,
            "fa_train_ms": fa_tr,
            "fa_train_p95_ms": statistics.median(r["cases"][idx]["train_p95_ms"] for r in fa_runs),
            "fa_train_p99_ms": statistics.median(r["cases"][idx]["train_p99_ms"] for r in fa_runs),
            "fa_train_tflops": fa_tr_tf,
            "pt_best_train_ms": pt_tr,
            "pt_flash_train_ms": pt_flash_tr,
            "pt_cudnn_train_ms": pt_cudnn_tr,
            "train_speedup_vs_best": tr_sp,
            "infer_ws_bytes": c["infer_ws_bytes"],
            "train_ws_bytes": c["train_ws_bytes"],
        })

    fa_tape_ms = statistics.median(r["typed_tape"]["median_ms"] for r in fa_runs)
    pt_tape_ms = statistics.median(p_["typed_tape_gqa_t1024_d64_causal_captured"]["pt_graph_ms"] for p_ in pt_runs)
    tape_sp = pt_tape_ms / fa_tape_ms
    print(f"\nTypedTape CUDA Graph (`gqa_t1024_d64_causal`): FA={fa_tape_ms:.3f} ms vs PT CUDA Graph={pt_tape_ms:.3f} ms (**{tape_sp:.2f}x**)")
    summary["typed_tape"] = {
        "fa_captured_ms": fa_tape_ms,
        "fa_captured_p99_ms": statistics.median(r["typed_tape"]["p99_ms"] for r in fa_runs),
        "pt_cudagraph_ms": pt_tape_ms,
        "speedup": tape_sp,
        "operator_ws_bytes": probe["typed_tape"]["operator_ws_bytes"],
    }

    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
        write_receipt("a4", args, args.out, summary)


if __name__ == "__main__":
    main()
