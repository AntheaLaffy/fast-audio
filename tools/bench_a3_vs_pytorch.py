#!/usr/bin/env python3
"""Ticket A3 paired PyTorch 2.14+ cuDNN BF16/FP16 Convolution benchmark & parity harness."""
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


def det_tensor(shape, seed: int, scale: float) -> torch.Tensor:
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
    tol = 6e-2 if dt == torch.bfloat16 else 2e-2
    device = torch.device("cuda")
    report = {"dtype": fa["dtype"], "passed": True, "cases": []}

    for c in fa["checks"]:
        name = c["name"]
        if name == "conv1d_grouped_dilated":
            x = det_tensor((2, 16, 64), 1, 0.3).to(device=device, dtype=dt).requires_grad_(True)
            w = det_tensor((32, 8, 7), 2, 0.2).to(device=device, dtype=dt).requires_grad_(True)
            y = F.conv1d(x, w, stride=2, padding=3, dilation=2, groups=2)
            dy = det_tensor(tuple(y.shape), 3, 0.3).to(device=device, dtype=dt)
            y.backward(dy)
            diffs = {
                "y": max(abs(a - b) for a, b in zip(c["y_head"], y.detach().float().flatten()[:16].cpu().tolist())),
                "dx": max(abs(a - b) for a, b in zip(c["dx_head"], x.grad.float().flatten()[:16].cpu().tolist())),
                "dw": max(abs(a - b) for a, b in zip(c["dw_head"], w.grad.float().flatten()[:16].cpu().tolist())),
            }
        elif name == "convt1d_output_padding":
            x = det_tensor((2, 16, 32), 4, 0.3).to(device=device, dtype=dt).requires_grad_(True)
            w = det_tensor((16, 8, 8), 5, 0.2).to(device=device, dtype=dt).requires_grad_(True)
            y = F.conv_transpose1d(x, w, stride=4, padding=2, output_padding=3, dilation=1, groups=1)
            dy = det_tensor(tuple(y.shape), 6, 0.3).to(device=device, dtype=dt)
            y.backward(dy)
            diffs = {
                "y": max(abs(a - b) for a, b in zip(c["y_head"], y.detach().float().flatten()[:16].cpu().tolist())),
                "dx": max(abs(a - b) for a, b in zip(c["dx_head"], x.grad.float().flatten()[:16].cpu().tolist())),
                "dw": max(abs(a - b) for a, b in zip(c["dw_head"], w.grad.float().flatten()[:16].cpu().tolist())),
            }
        else:
            x = det_tensor((2, 16, 16, 20), 7, 0.3).to(device=device, dtype=dt)
            w = det_tensor((24, 16, 3, 3), 8, 0.2).to(device=device, dtype=dt)
            b = det_tensor((24,), 9, 0.2).to(device=device, dtype=dt)
            y = F.silu(F.conv2d(x, w, b, stride=2, padding=1))
            diffs = {
                "y": max(abs(a - b) for a, b in zip(c["y_head"], y.float().flatten()[:16].cpu().tolist())),
            }
        ok = all(v <= tol for v in diffs.values())
        report["passed"] = report["passed"] and ok
        report["cases"].append({"name": name, "diffs": diffs, "passed": ok})

    if not report["passed"]:
        raise RuntimeError(f"A3 parity FAILED: {json.dumps(report, indent=2)}")
    return report


def bench_pytorch(dt_str: str, warmup: int, iters: int):
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    dt = torch.bfloat16 if dt_str == "bf16" else torch.float16
    results = {}

    def bench_case(name, fn_fwd, x, w, bias=None, use_silu=False, is_nhwc=False):
        if is_nhwc and x.ndim == 4:
            x = x.contiguous(memory_format=torch.channels_last)
            w = w.contiguous(memory_format=torch.channels_last)

        def fwd_only():
            with torch.inference_mode():
                y = fn_fwd(x, w, bias)
                if use_silu:
                    y = F.silu(y)
                return y

        st_fwd = time_cuda(fwd_only, warmup, iters)

        x_t = x.detach().clone().requires_grad_(True)
        w_t = w.detach().clone().requires_grad_(True)
        with torch.no_grad():
            y0 = fn_fwd(x_t, w_t, bias)
        dy = torch.randn_like(y0)

        def train_step():
            x_t.grad = None
            w_t.grad = None
            y = fn_fwd(x_t, w_t, bias)
            if use_silu:
                y = F.silu(y)
            y.backward(dy)

        st_train = time_cuda(train_step, warmup, iters)
        results[name] = {
            "pt_fwd_ms": st_fwd["median_ms"],
            "pt_train_ms": st_train["median_ms"],
        }

    # 1. DAC 1D Encoder (NCL and NLC via 4D H=1 channels_last)
    x1 = torch.randn(8, 64, 4096, device=device, dtype=dt) * 0.2
    w1 = torch.randn(128, 64, 7, device=device, dtype=dt) * 0.05
    bench_case("conv1d_dac_enc_ncl", lambda a, b, _: F.conv1d(a, b, stride=2, padding=3), x1, w1)
    x1_4 = x1.unsqueeze(2)
    w1_4 = w1.unsqueeze(2)
    bench_case("conv1d_dac_enc_nlc", lambda a, b, _: F.conv2d(a, b, stride=(1, 2), padding=(0, 3)), x1_4, w1_4, is_nhwc=True)

    # 2. DAC 1D Dilated ResBlock (NLC via 4D H=1 channels_last)
    x2 = torch.randn(8, 256, 1, 2048, device=device, dtype=dt) * 0.2
    w2 = torch.randn(256, 256, 1, 7, device=device, dtype=dt) * 0.05
    bench_case("conv1d_dac_dilated_nlc", lambda a, b, _: F.conv2d(a, b, padding=(0, 9), dilation=(1, 3)), x2, w2, is_nhwc=True)

    # 3. DAC ConvTranspose1d Decoder (NLC via 4D H=1 channels_last)
    x3 = torch.randn(8, 256, 1, 1024, device=device, dtype=dt) * 0.2
    w3 = torch.randn(256, 128, 1, 16, device=device, dtype=dt) * 0.05
    bench_case("convt1d_dac_dec_nlc", lambda a, b, _: F.conv_transpose2d(a, b, stride=(1, 8), padding=(0, 4)), x3, w3, is_nhwc=True)

    # 4. 2D Spectral U-Net Conv2d
    x4 = torch.randn(8, 64, 64, 128, device=device, dtype=dt) * 0.2
    w4 = torch.randn(128, 64, 3, 3, device=device, dtype=dt) * 0.05
    b4 = torch.randn(128, device=device, dtype=dt) * 0.05
    bench_case("conv2d_unet_64x128_nchw", lambda a, b, _: F.conv2d(a, b, padding=1), x4, w4, is_nhwc=False)
    bench_case("conv2d_unet_64x128_nhwc", lambda a, b, _: F.conv2d(a, b, padding=1), x4, w4, is_nhwc=True)
    bench_case("conv2d_unet_64x128_nhwc_silu_bias", lambda a, b, bi: F.conv2d(a, b, bi, padding=1), x4, w4, bias=b4, use_silu=True, is_nhwc=True)

    # 5. 2D Spectral U-Net ConvTranspose2d Decoder
    x5 = torch.randn(8, 128, 32, 64, device=device, dtype=dt) * 0.2
    w5 = torch.randn(128, 64, 4, 4, device=device, dtype=dt) * 0.05
    bench_case("convt2d_unet_dec_nhwc", lambda a, b, _: F.conv_transpose2d(a, b, stride=2, padding=1), x5, w5, is_nhwc=True)

    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fa-bin", required=True)
    p.add_argument("--dtype", default="auto")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--out", default="")
    args = p.parse_args()

    parity = verify_parity(args.fa_bin, args.dtype)
    dt_str = parity["dtype"]

    fa_runs, pt_runs = [], []
    for blk in range(args.blocks):
        if blk % 2 == 0:
            fa_runs.append(json.loads(subprocess.check_output(
                [args.fa_bin, "--dtype", dt_str, "--warmup", str(args.warmup), "--iters", str(args.iters)], text=True
            )))
            pt_runs.append(bench_pytorch(dt_str, args.warmup, args.iters))
        else:
            pt_runs.append(bench_pytorch(dt_str, args.warmup, args.iters))
            fa_runs.append(json.loads(subprocess.check_output(
                [args.fa_bin, "--dtype", dt_str, "--warmup", str(args.warmup), "--iters", str(args.iters)], text=True
            )))

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "dtype": dt_str,
        "blocks": args.blocks,
        "parity": parity,
        "cases": [],
    }
    for b in fa_runs[0]["benchmarks"]:
        name = b["name"]
        fa_e = [next(x for x in r["benchmarks"] if x["name"] == name) for r in fa_runs]
        pt_e = [r[name] for r in pt_runs]
        fa_fwd = statistics.median(x["fwd_median_ms"] for x in fa_e)
        fa_tr = statistics.median(x["train_median_ms"] for x in fa_e)
        pt_fwd = statistics.median(x["pt_fwd_ms"] for x in pt_e)
        pt_tr = statistics.median(x["pt_train_ms"] for x in pt_e)
        row = dict(fa_e[0])
        row["fa_fwd_ms"] = fa_fwd
        row["fa_train_ms"] = fa_tr
        row["pt_fwd_ms"] = pt_fwd
        row["pt_train_ms"] = pt_tr
        row["speedup_fwd_vs_pt"] = pt_fwd / fa_fwd
        row["speedup_train_vs_pt"] = pt_tr / fa_tr
        summary["cases"].append(row)

    text = json.dumps(summary, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
        write_receipt("a3", args, args.out, summary)


if __name__ == "__main__":
    main()
