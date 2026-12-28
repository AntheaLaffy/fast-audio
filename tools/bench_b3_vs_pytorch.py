#!/usr/bin/env python3
"""Ticket B3 paired PyTorch 2.14.1 RoPE, Masked/Block-Sparse/Packed SDPA, and
E2E Packed RoPE+SDPA TypedTape verification & benchmark harness (CPU & CUDA).

CLI protocol shared with `bench_b3_cpu` and `bench_b3_gpu`:
  - Verify: `<fa_bin> --verify <json_path>`
  - Bench:  `<fa_bin> --bench --warmup <W> --iters <N> [--threads <T>] [--case <name>]...`

Capabilities:
  1. `--verify`: Compares every fast-audio output and gradient (`out`, `dX`, `dQ`, `dK`,
     `dV`, `dBias`, `loss`) against PyTorch 2.14.1 `F.scaled_dot_product_attention` AND
     `torch.nn.attention.flex_attention` (`create_block_mask`), checking `max_abs_err`,
     `rel_l2`, padded-tail / all-false-row exact zeros, and `0 NaNs`.
  2. `--bench`: Counterbalanced 3-block (`FA-PT`, `PT-FA`, `FA-PT`) paired benchmark across
     all compatible PyTorch modes in matched precision (`f32`, `bf16`, `fp16`):
     - CPU:  `pytorch_eager`, `pytorch_compile`
     - CUDA: `pytorch_eager`, `pytorch_compile`, `pytorch_cuda_graph`,
             `pytorch_compile_cuda_graph`, `pytorch_flex_attention`,
             `pytorch_flex_attention_cuda_graph`
  3. Checks both exit gates:
     - Packed vs padded-dense speedup `>= 1.8x`
     - Every individual case `>= 0.95x` vs the strongest compatible PyTorch mode
  4. Emits canonical receipt-v1 JSON via `tools/benchmark_receipt.py` (`make_case` +
     `store_receipt`) with ONLY real measured modes (no `"best"` pseudo-mode).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_receipt as br


DTYPE_MAP = {
    "f32": torch.float32,
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "f16": torch.float16,
    "fp16": torch.float16,
}

# Real PyTorch mode keys (raw report key -> canonical receipt mode). Never emit "best".
MODE_SPECS: list[tuple[str, str]] = [
    ("pytorch_eager", "eager"),
    ("pytorch_compile", "compile"),
    ("pytorch_cuda_graph", "cudagraph"),
    ("pytorch_compile_cuda_graph", "compile+cudagraph"),
    ("pytorch_flex_attention", "flex_attention"),
    ("pytorch_flex_attention_cuda_graph", "flex_attention+cudagraph"),
]


def det_f32(shape: tuple[int, ...], seed: int, scale: float, device: str, dtype=torch.float32) -> torch.Tensor:
    n = math.prod(shape)
    idx = torch.arange(n, dtype=torch.int64)
    step = torch.tensor(scale, dtype=torch.float32) / 63.0
    vals = (((idx * 173 + seed * 37 + 13) % 127) - 63).to(torch.float32) * step
    return vals.reshape(shape).to(device=device, dtype=dtype)


def build_bool_mask(b_len: int, h_len: int, t_len: int, device: str) -> torch.Tensor:
    n_kblk = max(t_len // 64, 1)
    tail_start = max(t_len - 32, 0)
    b = torch.arange(b_len, dtype=torch.int64)[:, None, None, None]
    h = torch.arange(h_len, dtype=torch.int64)[None, :, None, None]
    i = torch.arange(t_len, dtype=torch.int64)[None, None, :, None]
    j = torch.arange(t_len, dtype=torch.int64)[None, None, None, :]
    diag_blk = i // 64
    alt_blk = (diag_blk + 1 + ((b + h) % 2)) % n_kblk
    bj = j // 64
    keep = ((bj == diag_blk) & (j <= i)) | ((bj == alt_blk) & ((j % 64) < 32))
    row_false = (i >= tail_start) | ((b == 0) & (i == 31))
    return (keep & ~row_false).to(device=device, dtype=torch.bool)


def build_alibi_bias(h_len: int, t_len: int, device: str, dtype=torch.float32) -> torch.Tensor:
    slopes = torch.tensor(
        [2.0 ** (-8.0 * (h + 1) / h_len) for h in range(h_len)],
        dtype=torch.float32,
    ).view(1, h_len, 1, 1)
    i = torch.arange(t_len, dtype=torch.float32).view(1, 1, t_len, 1)
    j = torch.arange(t_len, dtype=torch.float32).view(1, 1, 1, t_len)
    bias = -slopes * (i - j).abs() * torch.tensor(0.05, dtype=torch.float32)
    return bias.to(device=device, dtype=dtype)


def yarn_inv_freq_mscale(
    head_dim: int,
    base: float,
    factor: float,
    orig_max: int,
    beta_fast: float,
    beta_slow: float,
) -> tuple[torch.Tensor, float]:
    half = head_dim // 2
    idx = torch.arange(half, dtype=torch.float64)
    theta = float(base) ** (-(2.0 * idx) / float(head_dim))
    r = float(orig_max) * theta / (2.0 * math.pi)
    gamma = ((r - float(beta_slow)) / (float(beta_fast) - float(beta_slow))).clamp(0.0, 1.0)
    inv_freq = (theta / float(factor)) * (1.0 - gamma) + theta * gamma
    mscale = 1.0 if factor <= 1.0 else (0.1 * math.log(float(factor)) + 1.0)
    return inv_freq, float(torch.tensor(mscale, dtype=torch.float32).item())


def packed_pos_and_mask(t_len: int, seg_lens: list[int], device: str):
    local_pos = torch.zeros(t_len, dtype=torch.int64)
    doc_id = torch.full((t_len,), -1, dtype=torch.int32)
    valid = torch.zeros(t_len, dtype=torch.bool)
    offset = 0
    for seg_idx, length in enumerate(seg_lens):
        end = min(offset + length, t_len)
        if end > offset:
            local_pos[offset:end] = torch.arange(end - offset, dtype=torch.int64)
            doc_id[offset:end] = seg_idx
            valid[offset:end] = True
        offset = end
    return local_pos.to(device), doc_id.to(device), valid.to(device)


def build_sliding_window_bool_mask(t_len: int, left: int, right: int | None, device: str) -> torch.Tensor:
    i = torch.arange(t_len, dtype=torch.int64)[:, None]
    j = torch.arange(t_len, dtype=torch.int64)[None, :]
    m = (i - j) <= left
    if right is not None:
        m = m & ((j - i) <= right)
    return m.to(device=device, dtype=torch.bool)


def build_streaming_chunk_bool_mask(
    t_len: int, chunk_size: int, left_chunks: int, causal_in_chunk: bool, device: str
) -> torch.Tensor:
    i = torch.arange(t_len, dtype=torch.int64)[:, None]
    j = torch.arange(t_len, dtype=torch.int64)[None, :]
    cq = i // chunk_size
    ck = j // chunk_size
    m = (ck <= cq) & ((cq - ck) <= left_chunks)
    if causal_in_chunk:
        m = m & (j <= i)
    return m.to(device=device, dtype=torch.bool)


def build_packed_bool_mask(
    t_len: int, seg_lens: list[int], is_causal: bool, window_left: int | None, device: str
) -> torch.Tensor:
    _, doc_id, _ = packed_pos_and_mask(t_len, seg_lens, "cpu")
    i = torch.arange(t_len, dtype=torch.int64)[:, None]
    j = torch.arange(t_len, dtype=torch.int64)[None, :]
    dq = doc_id[:, None]
    dk = doc_id[None, :]
    m = (dq >= 0) & (dq == dk)
    if is_causal:
        m = m & (j <= i)
    if window_left is not None:
        m = m & ((i - j) <= window_left)
    return m.to(device=device, dtype=torch.bool)


def rope_halfsplit_apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x_f = x.to(torch.float32) if x.dtype != torch.float32 else x
    x0, x1 = x_f.chunk(2, dim=-1)
    y = torch.cat((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1)
    return y.to(x.dtype) if y.dtype != x.dtype else y


def rope_interleaved_apply(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, valid_mask: torch.Tensor | None = None
) -> torch.Tensor:
    x_f = x.to(torch.float32) if x.dtype != torch.float32 else x
    xr = x_f.view(*x.shape[:-1], x.shape[-1] // 2, 2)
    x0 = xr[..., 0]
    x1 = xr[..., 1]
    y = torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).reshape_as(x_f)
    if valid_mask is not None:
        y = y * valid_mask
    return y.to(x.dtype) if y.dtype != x.dtype else y


def build_flex_block_mask(op: str, params: dict[str, Any], device: str):
    b = int(params["B"])
    h = int(params["H"])
    t = int(params["T"])

    if op == "sdpa_sliding_window":
        left = int(params["left"])
        right = params.get("right")

        def mask_mod(bi, hi, q_idx, kv_idx):
            cond = (q_idx - kv_idx) <= left
            if right is not None:
                cond = cond & ((kv_idx - q_idx) <= int(right))
            return cond

        return create_block_mask(mask_mod, B=None, H=None, Q_LEN=t, KV_LEN=t, device=device)

    if op == "sdpa_streaming_chunk":
        chunk_size = int(params["chunk_size"])
        left_chunks = int(params["left_chunks"])
        causal_in_chunk = bool(params.get("causal_in_chunk", False))

        def mask_mod(bi, hi, q_idx, kv_idx):
            cq = q_idx // chunk_size
            ck = kv_idx // chunk_size
            cond = (ck <= cq) & ((cq - ck) <= left_chunks)
            if causal_in_chunk:
                cond = cond & (kv_idx <= q_idx)
            return cond

        return create_block_mask(mask_mod, B=None, H=None, Q_LEN=t, KV_LEN=t, device=device)

    if op in ("sdpa_packed_cu_seqlens", "e2e_packed_rope_sdpa_step"):
        _, doc_id, _ = packed_pos_and_mask(t, [int(x) for x in params["seg_lens"]], device)
        is_causal = bool(params.get("is_causal", True))
        window_left = params.get("window_left")

        def mask_mod(bi, hi, q_idx, kv_idx):
            dq = doc_id[q_idx]
            dk = doc_id[kv_idx]
            cond = (dq >= 0) & (dq == dk)
            if is_causal:
                cond = cond & (kv_idx <= q_idx)
            if window_left is not None:
                cond = cond & ((q_idx - kv_idx) <= int(window_left))
            return cond

        return create_block_mask(mask_mod, B=None, H=None, Q_LEN=t, KV_LEN=t, device=device)

    if op == "sdpa_bool_mask":
        bm = build_bool_mask(b, h, t, device)

        def mask_mod(bi, hi, q_idx, kv_idx):
            return bm[bi, hi, q_idx, kv_idx]

        return create_block_mask(mask_mod, B=b, H=h, Q_LEN=t, KV_LEN=t, device=device)

    return None


def compare_tensor(fa_vals: list[float | None], fa_nan_count: int, pt_tensor: torch.Tensor) -> dict[str, Any]:
    pt_flat = pt_tensor.detach().to(torch.float32).cpu().reshape(-1)
    pt_nans = int((~torch.isfinite(pt_flat)).sum().item())
    if len(fa_vals) != pt_flat.numel():
        raise RuntimeError(f"tensor length mismatch: fa={len(fa_vals)} vs pt={pt_flat.numel()}")
    if fa_nan_count > 0 or pt_nans > 0 or any(v is None for v in fa_vals):
        return {
            "fa_nans": fa_nan_count + sum(1 for v in fa_vals if v is None),
            "pt_nans": pt_nans,
            "max_abs_err": float("inf"),
            "rel_l2": float("inf"),
        }
    fa_t = torch.tensor(fa_vals, dtype=torch.float32)
    diff = fa_t - pt_flat
    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    denom = max(float(torch.linalg.vector_norm(pt_flat).item()), 1e-12)
    rel_l2 = float(torch.linalg.vector_norm(diff).item()) / denom
    return {
        "fa_nans": 0,
        "pt_nans": 0,
        "max_abs_err": max_abs,
        "rel_l2": rel_l2,
    }


def tolerances_for_dtype(dtype_str: str, op: str) -> tuple[float, float]:
    dt = dtype_str.lower()
    if dt == "bf16":
        return (2.5e-2, 1.5e-2)
    if dt in ("f16", "fp16"):
        return (6e-3, 5e-3)
    if op == "e2e_packed_rope_sdpa_step":
        return (2e-4, 2e-4)
    return (2e-4, 1.5e-4)


def run_verify(fa_bin: str, device: str, verify_json_path: str | None) -> dict[str, Any]:
    is_cuda = device == "cuda"
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = verify_json_path or str(Path(tmpdir) / "b3_verify.json")
        subprocess.check_call([fa_bin, "--verify", out_path])
        fa_data = json.loads(Path(out_path).read_text(encoding="utf-8"))

    case_reports = []
    all_passed = True

    for entry in fa_data["cases"]:
        name = entry["name"]
        op = entry["op"]
        dtype_str = entry["dtype"]
        dtype = DTYPE_MAP[dtype_str]
        p = entry["params"]
        fa_tensors = entry["tensors"]
        fa_nans = entry.get("nan_counts", {})
        max_abs_tol, rel_l2_tol = tolerances_for_dtype(dtype_str, op)

        sdpa_ref: dict[str, torch.Tensor] = {}
        flex_ref: dict[str, torch.Tensor] = {}
        extra_checks: dict[str, Any] = {}

        if op == "rope_halfsplit_yarn":
            b, t, h, d = int(p["B"]), int(p["T"]), int(p["H"]), int(p["D"])
            inv_freq, mscale = yarn_inv_freq_mscale(
                d,
                float(p["base"]),
                float(p["factor"]),
                int(p["original_max_position_embeddings"]),
                float(p["beta_fast"]),
                float(p["beta_slow"]),
            )
            pos = torch.arange(t, dtype=torch.float64) + float(p["pos_offset"])
            angles = pos[:, None] * inv_freq[None, :]
            cos = (torch.cos(angles) * mscale).to(torch.float32).to(device).view(1, t, 1, d // 2)
            sin = (torch.sin(angles) * mscale).to(torch.float32).to(device).view(1, t, 1, d // 2)
            x = det_f32((b, t, h, d), 1, 0.5, device, dtype).clone().requires_grad_(True)
            dy = det_f32((b, t, h, d), 2, 0.5, device, dtype)
            out = rope_halfsplit_apply(x, cos, sin)
            out.backward(dy)
            sdpa_ref = {"out": out, "dx": x.grad}

        elif op == "rope_interleaved_packed":
            b, t, h, d = int(p["B"]), int(p["T"]), int(p["H"]), int(p["D"])
            segs = [int(s) for s in p["seg_lens"]]
            local_pos, _, valid = packed_pos_and_mask(t, segs, device)
            half = d // 2
            inv_freq = float(p["base"]) ** (-(2.0 * torch.arange(half, dtype=torch.float64)) / float(d))
            angles = torch.arange(t, dtype=torch.float64)[:, None] * inv_freq[None, :]
            cos_tbl = torch.cos(angles).to(torch.float32).to(device)
            sin_tbl = torch.sin(angles).to(torch.float32).to(device)
            cos = cos_tbl[local_pos].view(1, t, 1, half)
            sin = sin_tbl[local_pos].view(1, t, 1, half)
            vmask = valid.to(torch.float32).view(1, t, 1, 1)
            x = det_f32((b, t, h, d), 1, 0.5, device, dtype).clone().requires_grad_(True)
            dy = det_f32((b, t, h, d), 2, 0.5, device, dtype)
            out = rope_interleaved_apply(x, cos, sin, vmask)
            out.backward(dy)
            sdpa_ref = {"out": out, "dx": x.grad}
            active_tokens = sum(segs)
            if active_tokens < t:
                fa_out_t = torch.tensor(fa_tensors["out"], dtype=torch.float32).view(b, t, h, d)
                fa_dx_t = torch.tensor(fa_tensors["dx"], dtype=torch.float32).view(b, t, h, d)
                tail_out_max = float(fa_out_t[:, active_tokens:, :, :].abs().max().item())
                tail_dx_max = float(fa_dx_t[:, active_tokens:, :, :].abs().max().item())
                extra_checks["padded_tail_zero"] = tail_out_max == 0.0 and tail_dx_max == 0.0
                extra_checks["padded_tail_max_abs"] = max(tail_out_max, tail_dx_max)

        elif op in (
            "sdpa_sliding_window",
            "sdpa_streaming_chunk",
            "sdpa_packed_cu_seqlens",
            "sdpa_packed_padded_dense_baseline",
            "sdpa_bool_mask",
            "sdpa_additive_bias",
        ):
            b, h, t, d = int(p["B"]), int(p["H"]), int(p["T"]), int(p["D"])
            q = det_f32((b, h, t, d), 1, 0.5, device, dtype).clone().requires_grad_(True)
            k = det_f32((b, h, t, d), 2, 0.5, device, dtype).clone().requires_grad_(True)
            v = det_f32((b, h, t, d), 3, 0.5, device, dtype).clone().requires_grad_(True)
            dy = det_f32((b, h, t, d), 4, 0.5, device, dtype)

            if op == "sdpa_sliding_window":
                mask = build_sliding_window_bool_mask(t, int(p["left"]), p.get("right"), device)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            elif op == "sdpa_streaming_chunk":
                mask = build_streaming_chunk_bool_mask(
                    t, int(p["chunk_size"]), int(p["left_chunks"]), bool(p.get("causal_in_chunk", False)), device
                )
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            elif op == "sdpa_packed_cu_seqlens":
                segs = [int(s) for s in p["seg_lens"]]
                mask = build_packed_bool_mask(t, segs, bool(p.get("is_causal", True)), p.get("window_left"), device)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            elif op == "sdpa_packed_padded_dense_baseline":
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            elif op == "sdpa_bool_mask":
                mask = build_bool_mask(b, h, t, device)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            else:
                bias = build_alibi_bias(h, t, device, dtype).clone().requires_grad_(True)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)

            out.backward(dy)
            sdpa_ref = {"out": out, "dq": q.grad, "dk": k.grad, "dv": v.grad}
            if op == "sdpa_additive_bias":
                sdpa_ref["dbias"] = bias.grad

            # Verify exact padded-tail / all-false-row zeros.
            if op == "sdpa_packed_cu_seqlens":
                active_tokens = sum(int(s) for s in p["seg_lens"])
                if active_tokens < t:
                    fa_out_t = torch.tensor(fa_tensors["out"], dtype=torch.float32).view(b, h, t, d)
                    fa_dq_t = torch.tensor(fa_tensors["dq"], dtype=torch.float32).view(b, h, t, d)
                    tail_max = max(
                        float(fa_out_t[:, :, active_tokens:, :].abs().max().item()),
                        float(fa_dq_t[:, :, active_tokens:, :].abs().max().item()),
                    )
                    extra_checks["padded_tail_zero"] = tail_max == 0.0
                    extra_checks["padded_tail_max_abs"] = tail_max
            if op == "sdpa_bool_mask":
                tail_start = max(t - 32, 0)
                fa_out_t = torch.tensor(fa_tensors["out"], dtype=torch.float32).view(b, h, t, d)
                fa_dq_t = torch.tensor(fa_tensors["dq"], dtype=torch.float32).view(b, h, t, d)
                af_max = max(
                    float(fa_out_t[:, :, tail_start:, :].abs().max().item()),
                    float(fa_dq_t[:, :, tail_start:, :].abs().max().item()),
                    float(fa_out_t[0, :, 31, :].abs().max().item()),
                    float(fa_dq_t[0, :, 31, :].abs().max().item()),
                )
                extra_checks["all_false_rows_zero"] = af_max == 0.0
                extra_checks["all_false_rows_max_abs"] = af_max

            # Also verify against PyTorch 2.14.1 flex_attention (fwd on CPU; fwd+bwd on CUDA).
            if op in ("sdpa_sliding_window", "sdpa_streaming_chunk", "sdpa_packed_cu_seqlens", "sdpa_bool_mask"):
                bm = build_flex_block_mask(op, p, device)
                if bm is not None:
                    qf = det_f32((b, h, t, d), 1, 0.5, device, dtype).clone().requires_grad_(is_cuda)
                    kf = det_f32((b, h, t, d), 2, 0.5, device, dtype).clone().requires_grad_(is_cuda)
                    vf = det_f32((b, h, t, d), 3, 0.5, device, dtype).clone().requires_grad_(is_cuda)
                    if is_cuda:
                        torch._dynamo.reset()
                        compiled_flex = torch.compile(flex_attention)
                        out_f = compiled_flex(qf, kf, vf, block_mask=bm)
                        out_f.backward(dy)
                        flex_ref = {"out": out_f, "dq": qf.grad, "dk": kf.grad, "dv": vf.grad}
                    else:
                        with torch.no_grad():
                            out_f = flex_attention(qf, kf, vf, block_mask=bm)
                        flex_ref = {"out": out_f}
                        extra_checks["flex_bwd_note"] = "PyTorch 2.14.1 CPU flex_attention is forward-only"

        elif op == "e2e_packed_rope_sdpa_step":
            b, h, t, d = int(p["B"]), int(p["H"]), int(p["T"]), int(p["D"])
            segs = [int(s) for s in p["seg_lens"]]
            local_pos, _, valid = packed_pos_and_mask(t, segs, device)
            half = d // 2
            inv_freq = float(p["base"]) ** (-(2.0 * torch.arange(half, dtype=torch.float64)) / float(d))
            angles = torch.arange(t, dtype=torch.float64)[:, None] * inv_freq[None, :]
            cos = torch.cos(angles).to(torch.float32).to(device)[local_pos].view(1, 1, t, half)
            sin = torch.sin(angles).to(torch.float32).to(device)[local_pos].view(1, 1, t, half)
            vmask = valid.to(torch.float32).view(1, 1, t, 1)
            mask = build_packed_bool_mask(t, segs, bool(p.get("is_causal", True)), p.get("window_left"), device)

            q_in = det_f32((b, h, t, d), 1, 0.5, device, dtype).clone().requires_grad_(True)
            k_in = det_f32((b, h, t, d), 2, 0.5, device, dtype).clone().requires_grad_(True)
            v_in = det_f32((b, h, t, d), 3, 0.5, device, dtype).clone().requires_grad_(True)
            target = det_f32((b, h, t, d), 4, 0.4, device, dtype)

            q_rot = rope_halfsplit_apply(q_in, cos, sin) * vmask.to(dtype)
            k_rot = rope_halfsplit_apply(k_in, cos, sin) * vmask.to(dtype)
            attn = F.scaled_dot_product_attention(q_rot, k_rot, v_in, attn_mask=mask)
            loss = (attn - target).square().to(torch.float32).mean()
            loss.backward()
            sdpa_ref = {"loss": loss.reshape(1), "dq": q_in.grad, "dk": k_in.grad, "dv": v_in.grad}

            # Cross-check with flex_attention as well.
            bm = build_flex_block_mask(op, p, device)
            if bm is not None:
                qf = det_f32((b, h, t, d), 1, 0.5, device, dtype).clone().requires_grad_(is_cuda)
                kf = det_f32((b, h, t, d), 2, 0.5, device, dtype).clone().requires_grad_(is_cuda)
                vf = det_f32((b, h, t, d), 3, 0.5, device, dtype).clone().requires_grad_(is_cuda)
                qr = rope_halfsplit_apply(qf, cos, sin) * vmask.to(dtype)
                kr = rope_halfsplit_apply(kf, cos, sin) * vmask.to(dtype)
                if is_cuda:
                    torch._dynamo.reset()
                    compiled_flex = torch.compile(flex_attention)
                    attn_f = compiled_flex(qr, kr, vf, block_mask=bm)
                    loss_f = (attn_f - target).square().to(torch.float32).mean()
                    loss_f.backward()
                    flex_ref = {"loss": loss_f.reshape(1), "dq": qf.grad, "dk": kf.grad, "dv": vf.grad}
                else:
                    with torch.no_grad():
                        attn_f = flex_attention(qr, kr, vf, block_mask=bm)
                        loss_f = (attn_f - target).square().to(torch.float32).mean()
                    flex_ref = {"loss": loss_f.reshape(1)}
                    extra_checks["flex_bwd_note"] = "PyTorch 2.14.1 CPU flex_attention is forward-only"

            active_tokens = sum(segs)
            if active_tokens < t:
                fa_dq_t = torch.tensor(fa_tensors["dq"], dtype=torch.float32).view(b, h, t, d)
                fa_dk_t = torch.tensor(fa_tensors["dk"], dtype=torch.float32).view(b, h, t, d)
                fa_dv_t = torch.tensor(fa_tensors["dv"], dtype=torch.float32).view(b, h, t, d)
                tail_max = max(
                    float(fa_dq_t[:, :, active_tokens:, :].abs().max().item()),
                    float(fa_dk_t[:, :, active_tokens:, :].abs().max().item()),
                    float(fa_dv_t[:, :, active_tokens:, :].abs().max().item()),
                )
                extra_checks["padded_tail_zero"] = tail_max == 0.0
                extra_checks["padded_tail_max_abs"] = tail_max
        else:
            raise ValueError(f"unsupported verify op: {op}")

        sdpa_metrics = {}
        flex_metrics = {}
        case_passed = True

        for key, pt_t in sdpa_ref.items():
            m = compare_tensor(fa_tensors[key], int(fa_nans.get(key, 0)), pt_t)
            sdpa_metrics[key] = m
            if (
                m["fa_nans"] > 0
                or m["pt_nans"] > 0
                or m["max_abs_err"] > max_abs_tol
                or m["rel_l2"] > rel_l2_tol
            ):
                case_passed = False

        for key, pt_t in flex_ref.items():
            m = compare_tensor(fa_tensors[key], int(fa_nans.get(key, 0)), pt_t)
            flex_metrics[key] = m
            if (
                m["fa_nans"] > 0
                or m["pt_nans"] > 0
                or m["max_abs_err"] > max_abs_tol
                or m["rel_l2"] > rel_l2_tol
            ):
                case_passed = False

        for check_key in ("padded_tail_zero", "all_false_rows_zero"):
            if check_key in extra_checks and not extra_checks[check_key]:
                case_passed = False

        if not case_passed:
            all_passed = False

        case_reports.append(
            {
                "name": name,
                "op": op,
                "dtype": dtype_str,
                "passed": case_passed,
                "tolerances": {"max_abs_err": max_abs_tol, "rel_l2": rel_l2_tol},
                "vs_sdpa": sdpa_metrics,
                "vs_flex_attention": flex_metrics,
                "extra_checks": extra_checks,
            }
        )

    report = {
        "device": device,
        "gpu": fa_data.get("gpu"),
        "torch_version": torch.__version__,
        "passed": all_passed,
        "cases": case_reports,
    }
    if not all_passed:
        raise RuntimeError(f"B3 parity verification FAILED:\n{json.dumps(report, indent=2)}")
    return report


def percentile(vals: list[float], p: float) -> float:
    idx = int(round((len(vals) - 1) * p))
    return vals[min(max(idx, 0), len(vals) - 1)]


def geomean(vals: list[float]) -> float | None:
    valid = [v for v in vals if v is not None and math.isfinite(v) and v > 0.0]
    return math.exp(sum(math.log(v) for v in valid) / len(valid)) if valid else None


def time_fn(fn, warmup: int, iters: int, is_cuda: bool) -> dict[str, float]:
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


def try_compile_step(fwd_fn, args: tuple[torch.Tensor, ...], dy: torch.Tensor | None, grad_params: tuple[torch.Tensor, ...]):
    try:
        torch._dynamo.reset()
        compiled = torch.compile(fwd_fn, backend="inductor")

        def step():
            for p in grad_params:
                p.grad = None
            out = compiled(*args)
            if dy is None:
                out.backward()
            else:
                out.backward(dy)

        # Warm both forward and AOTAutograd backward compilation before timing.
        step()
        return step, None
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


def bench_pt_case(
    case_meta: dict[str, Any], device: str, warmup: int, iters: int
) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    is_cuda = device == "cuda"
    op = case_meta["op"]
    dtype = DTYPE_MAP[case_meta["dtype"]]
    p = case_meta["params"]

    baselines: dict[str, dict[str, float]] = {}
    status: dict[str, str] = {}

    def record_cuda_graph(mode_key: str, fn):
        if not is_cuda:
            return
        replay, err = try_cuda_graph(fn)
        if replay is None:
            status[mode_key] = err or "capture failed"
            return
        baselines[mode_key] = time_fn(replay, warmup, iters, True)

    def run_all_modes(
        fwd_fn,
        args: tuple[torch.Tensor, ...],
        dy: torch.Tensor | None,
        grad_params: tuple[torch.Tensor, ...],
        flex_fwd_fn=None,
    ):
        def eager_step():
            for gp in grad_params:
                gp.grad = None
            out = fwd_fn(*args)
            if dy is None:
                out.backward()
            else:
                out.backward(dy)

        baselines["pytorch_eager"] = time_fn(eager_step, warmup, iters, is_cuda)
        record_cuda_graph("pytorch_cuda_graph", eager_step)

        comp_step, err = try_compile_step(fwd_fn, args, dy, grad_params)
        if comp_step is not None:
            baselines["pytorch_compile"] = time_fn(comp_step, warmup, iters, is_cuda)
            record_cuda_graph("pytorch_compile_cuda_graph", comp_step)
        else:
            status["pytorch_compile"] = err or "compile failed"

        if is_cuda and flex_fwd_fn is not None:
            flex_step, ferr = try_compile_step(flex_fwd_fn, args, dy, grad_params)
            if flex_step is not None:
                baselines["pytorch_flex_attention"] = time_fn(flex_step, warmup, iters, True)
                record_cuda_graph("pytorch_flex_attention_cuda_graph", flex_step)
            else:
                status["pytorch_flex_attention"] = ferr or "flex_attention failed"

    if op == "rope_halfsplit_yarn":
        b, t, h, d = int(p["B"]), int(p["T"]), int(p["H"]), int(p["D"])
        inv_freq_f64, mscale = yarn_inv_freq_mscale(
            d,
            float(p["base"]),
            float(p["factor"]),
            int(p["original_max_position_embeddings"]),
            float(p["beta_fast"]),
            float(p["beta_slow"]),
        )
        inv_freq = inv_freq_f64.to(torch.float32).to(device)
        pos_base = torch.arange(t, dtype=torch.float32, device=device)
        pos_offset = torch.tensor(float(p["pos_offset"]), dtype=torch.float32, device=device)
        half = d // 2
        x = det_f32((b, t, h, d), 1, 0.5, device, dtype).clone().requires_grad_(True)
        dy = det_f32((b, t, h, d), 2, 0.5, device, dtype)

        def fwd_fn(x_):
            angles = (pos_base + pos_offset)[:, None] * inv_freq[None, :]
            cos = (torch.cos(angles) * mscale).view(1, t, 1, half)
            sin = (torch.sin(angles) * mscale).view(1, t, 1, half)
            return rope_halfsplit_apply(x_, cos, sin)

        run_all_modes(fwd_fn, (x,), dy, (x,))

    elif op == "rope_interleaved_packed":
        b, t, h, d = int(p["B"]), int(p["T"]), int(p["H"]), int(p["D"])
        segs = [int(s) for s in p["seg_lens"]]
        local_pos, _, valid = packed_pos_and_mask(t, segs, device)
        half = d // 2
        inv_freq = float(p["base"]) ** (-(2.0 * torch.arange(half, dtype=torch.float64)) / float(d))
        angles = torch.arange(t, dtype=torch.float64)[:, None] * inv_freq[None, :]
        cos_tbl = torch.cos(angles).to(torch.float32).to(device)
        sin_tbl = torch.sin(angles).to(torch.float32).to(device)
        vmask = valid.to(torch.float32).view(1, t, 1, 1)
        x = det_f32((b, t, h, d), 1, 0.5, device, dtype).clone().requires_grad_(True)
        dy = det_f32((b, t, h, d), 2, 0.5, device, dtype)

        def fwd_fn(x_):
            cos = cos_tbl[local_pos].view(1, t, 1, half)
            sin = sin_tbl[local_pos].view(1, t, 1, half)
            return rope_interleaved_apply(x_, cos, sin, vmask)

        run_all_modes(fwd_fn, (x,), dy, (x,))

    elif op in (
        "sdpa_sliding_window",
        "sdpa_streaming_chunk",
        "sdpa_packed_cu_seqlens",
        "sdpa_packed_padded_dense_baseline",
        "sdpa_bool_mask",
    ):
        b, h, t, d = int(p["B"]), int(p["H"]), int(p["T"]), int(p["D"])
        q = det_f32((b, h, t, d), 1, 0.5, device, dtype).clone().requires_grad_(True)
        k = det_f32((b, h, t, d), 2, 0.5, device, dtype).clone().requires_grad_(True)
        v = det_f32((b, h, t, d), 3, 0.5, device, dtype).clone().requires_grad_(True)
        dy = det_f32((b, h, t, d), 4, 0.5, device, dtype)

        if op == "sdpa_packed_padded_dense_baseline":
            def fwd_fn(q_, k_, v_):
                return F.scaled_dot_product_attention(q_, k_, v_, is_causal=True)

            flex_fn = None
        else:
            if op == "sdpa_sliding_window":
                mask = build_sliding_window_bool_mask(t, int(p["left"]), p.get("right"), device)
            elif op == "sdpa_streaming_chunk":
                mask = build_streaming_chunk_bool_mask(
                    t, int(p["chunk_size"]), int(p["left_chunks"]), bool(p.get("causal_in_chunk", False)), device
                )
            elif op == "sdpa_packed_cu_seqlens":
                mask = build_packed_bool_mask(
                    t, [int(s) for s in p["seg_lens"]], bool(p.get("is_causal", True)), p.get("window_left"), device
                )
            else:
                mask = build_bool_mask(b, h, t, device)

            def fwd_fn(q_, k_, v_):
                return F.scaled_dot_product_attention(q_, k_, v_, attn_mask=mask)

            bm = build_flex_block_mask(op, p, device) if is_cuda else None
            flex_fn = (lambda q_, k_, v_: flex_attention(q_, k_, v_, block_mask=bm)) if bm is not None else None

        run_all_modes(fwd_fn, (q, k, v), dy, (q, k, v), flex_fwd_fn=flex_fn)

    elif op == "sdpa_additive_bias":
        b, h, t, d = int(p["B"]), int(p["H"]), int(p["T"]), int(p["D"])
        q = det_f32((b, h, t, d), 1, 0.5, device, dtype).clone().requires_grad_(True)
        k = det_f32((b, h, t, d), 2, 0.5, device, dtype).clone().requires_grad_(True)
        v = det_f32((b, h, t, d), 3, 0.5, device, dtype).clone().requires_grad_(True)
        bias = build_alibi_bias(h, t, device, dtype).clone().requires_grad_(True)
        dy = det_f32((b, h, t, d), 4, 0.5, device, dtype)

        def fwd_fn(q_, k_, v_, b_):
            return F.scaled_dot_product_attention(q_, k_, v_, attn_mask=b_)

        flex_fn = None
        if is_cuda:
            def flex_bias_fwd(q_, k_, v_, b_):
                def score_mod(score, bi, hi, q_idx, kv_idx):
                    return score + b_[0, hi, q_idx, kv_idx]

                return flex_attention(q_, k_, v_, score_mod=score_mod)

            flex_fn = flex_bias_fwd

        run_all_modes(fwd_fn, (q, k, v, bias), dy, (q, k, v, bias), flex_fwd_fn=flex_fn)

    elif op == "e2e_packed_rope_sdpa_step":
        b, h, t, d = int(p["B"]), int(p["H"]), int(p["T"]), int(p["D"])
        segs = [int(s) for s in p["seg_lens"]]
        local_pos, _, valid = packed_pos_and_mask(t, segs, device)
        half = d // 2
        inv_freq = float(p["base"]) ** (-(2.0 * torch.arange(half, dtype=torch.float64)) / float(d))
        angles = torch.arange(t, dtype=torch.float64)[:, None] * inv_freq[None, :]
        cos_tbl = torch.cos(angles).to(torch.float32).to(device)
        sin_tbl = torch.sin(angles).to(torch.float32).to(device)
        vmask = valid.to(dtype).view(1, 1, t, 1)
        mask = build_packed_bool_mask(t, segs, bool(p.get("is_causal", True)), p.get("window_left"), device)

        q_in = det_f32((b, h, t, d), 1, 0.5, device, dtype).clone().requires_grad_(True)
        k_in = det_f32((b, h, t, d), 2, 0.5, device, dtype).clone().requires_grad_(True)
        v_in = det_f32((b, h, t, d), 3, 0.5, device, dtype).clone().requires_grad_(True)
        target = det_f32((b, h, t, d), 4, 0.4, device, dtype)

        def fwd_fn(q_, k_, v_):
            cos = cos_tbl[local_pos].view(1, 1, t, half)
            sin = sin_tbl[local_pos].view(1, 1, t, half)
            qr = rope_halfsplit_apply(q_, cos, sin) * vmask
            kr = rope_halfsplit_apply(k_, cos, sin) * vmask
            attn = F.scaled_dot_product_attention(qr, kr, v_, attn_mask=mask)
            return (attn - target).square().to(torch.float32).mean()

        bm = build_flex_block_mask(op, p, device) if is_cuda else None
        flex_fn = None
        if bm is not None:
            def flex_e2e_fwd(q_, k_, v_):
                cos = cos_tbl[local_pos].view(1, 1, t, half)
                sin = sin_tbl[local_pos].view(1, 1, t, half)
                qr = rope_halfsplit_apply(q_, cos, sin) * vmask
                kr = rope_halfsplit_apply(k_, cos, sin) * vmask
                attn = flex_attention(qr, kr, v_, block_mask=bm)
                return (attn - target).square().to(torch.float32).mean()

            flex_fn = flex_e2e_fwd

        run_all_modes(fwd_fn, (q_in, k_in, v_in), None, (q_in, k_in, v_in), flex_fwd_fn=flex_fn)
    else:
        raise ValueError(f"unsupported bench op: {op}")

    return baselines, status


def run_fa_bench(
    fa_bin: str, device: str, warmup: int, iters: int, threads: int, cases: list[str]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    cmd = [fa_bin, "--bench", "--warmup", str(warmup), "--iters", str(iters)]
    if device == "cpu":
        cmd.extend(["--threads", str(threads)])
    for c in cases:
        cmd.extend(["--case", c])
    raw = subprocess.check_output(cmd, text=True)
    data = json.loads(raw)
    return data, {c["name"]: c for c in data["cases"]}


def emit_b3_receipt(args: argparse.Namespace, source_path: Path, report: dict[str, Any]) -> Path:
    """Build and store a canonical receipt-v1 JSON using tools/benchmark_receipt.py primitives.
    Emits ONLY real measured modes in comparisons (no synthetic 'best' pseudo-mode)."""
    resolved = source_path.resolve()
    now = datetime.now(timezone.utc)
    identity, publish, commit, device_label, boundary = br._resolve_identity_and_publish("b3", args, report)

    receipt_cases = []
    for row in report["summary"]:
        prec = br.canonical_precision(row["dtype"])
        comparisons: list[tuple[str, str, float | None]] = []
        for mode_key, canon_mode in MODE_SPECS:
            b_entry = row["baselines"].get(mode_key)
            if isinstance(b_entry, dict) and b_entry.get("median_us") is not None:
                comparisons.append((canon_mode, prec, b_entry["median_us"]))
        receipt_cases.append(
            br.make_case(
                row["name"],
                row["kind"],
                row["fa_median_us"],
                comparisons,
                p95_us=row.get("fa_p95_us"),
                p99_us=row.get("fa_p99_us"),
                gbps=row.get("fa_gbps") if (row.get("fa_gbps") or 0.0) > 0 else None,
                tflops=row.get("fa_tflops") if (row.get("fa_tflops") or 0.0) > 0 else None,
                workspace_bytes=row.get("workspace_bytes"),
            )
        )

    run_id = now.strftime("%Y%m%dT%H%M%S%fZ")
    source_retained = resolved.is_relative_to(br.ROOT)
    gpu_run = args.device == "cuda"
    context: dict[str, Any] = {
        "suite": "b3",
        "device_class": "cuda" if gpu_run else "cpu",
        "torch_version": report["torch_version"],
        "blocks": len(report["blocks"]),
        "warmup": report["warmup"],
        "iters": report["iters"],
        "source_retained": source_retained,
    }
    if not gpu_run:
        context["threads"] = report.get("threads", 1)
    if isinstance(report.get("parity"), dict):
        context["parity_passed"] = bool(report["parity"].get("passed", False))

    receipt = {
        "schema_version": 1,
        "id": identity,
        "run_id": run_id,
        "measured_at": now.isoformat().replace("+00:00", "Z"),
        "status": "current",
        "publishable": publish,
        "commit": commit,
        "protocol_id": "b3-v1",
        "stratum": device_label,
        "boundary": boundary,
        "source": str(resolved.relative_to(br.ROOT)) if source_retained else resolved.name,
        "source_sha256": hashlib.sha256(resolved.read_bytes()).hexdigest(),
        "context": context,
        "metrics": {},
        "cases": receipt_cases,
    }
    dest = br.store_receipt(receipt, source_parent=resolved.parent)
    print(f"Receipt: {dest}")
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=["cpu", "cuda"], required=True)
    ap.add_argument("--fa-bin", required=True)
    ap.add_argument("--verify", action="store_true", help="Run parity check vs PyTorch SDPA + flex_attention")
    ap.add_argument("--bench", action="store_true", help="Run counterbalanced paired benchmark")
    ap.add_argument("--skip-verify", action="store_true", help="Skip parity verification in default mode")
    ap.add_argument("--case", action="append", default=[], help="Filter to specific case name(s)")
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--verify-json", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--strict-gates", action="store_true", help="Exit non-zero if >=0.95x floor or >=1.8x packing gate fails")
    args = ap.parse_args()

    # For benchmark_receipt publishable check compatibility:
    args.only = args.case if args.case else None

    do_verify = args.verify or (not args.bench and not args.skip_verify)
    do_bench = args.bench or (not args.verify)
    warmup = args.warmup if args.warmup is not None else (4 if args.device == "cpu" else 15)
    iters = args.iters if args.iters is not None else (15 if args.device == "cpu" else 50)

    if args.device == "cpu":
        torch.set_num_threads(args.threads)

    parity = None
    if do_verify:
        parity = run_verify(args.fa_bin, args.device, args.verify_json)
        print(f"B3 Parity ({args.device.upper()}, PyTorch {torch.__version__}): PASS ({len(parity['cases'])} cases, 0 NaNs)")
        for c in parity["cases"]:
            sdpa_max = max(m["max_abs_err"] for m in c["vs_sdpa"].values())
            sdpa_rel = max(m["rel_l2"] for m in c["vs_sdpa"].values())
            flex_part = ""
            if c["vs_flex_attention"]:
                f_max = max(m["max_abs_err"] for m in c["vs_flex_attention"].values())
                flex_part = f" | flex max_abs={f_max:.2e}"
            print(f"  [PASS] {c['name']}: sdpa max_abs={sdpa_max:.2e}, rel_l2={sdpa_rel:.2e}{flex_part}")
        if not do_bench:
            if args.out_json:
                Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out_json).write_text(json.dumps(parity, indent=2) + "\n")
            return 0

    order_seq = ["PT-FA" if i % 2 else "FA-PT" for i in range(args.blocks)]
    fa_blocks: list[dict[str, dict[str, Any]]] = []
    pt_blocks: list[dict[str, dict[str, dict[str, float]]]] = []
    pt_status_all: dict[str, dict[str, str]] = {}
    fa_meta: dict[str, Any] | None = None

    # Probe case metadata first if block 0 starts with PT-FA.
    if order_seq[0] == "PT-FA":
        fa_meta, _ = run_fa_bench(args.fa_bin, args.device, 1, 1, args.threads, args.case)

    for order in order_seq:
        if order == "FA-PT":
            meta, fa_res = run_fa_bench(args.fa_bin, args.device, warmup, iters, args.threads, args.case)
            fa_meta = meta
            pt_res = {}
            for c_meta in fa_meta["cases"]:
                b_map, st_map = bench_pt_case(c_meta, args.device, warmup, iters)
                pt_res[c_meta["name"]] = b_map
                pt_status_all.setdefault(c_meta["name"], {}).update(st_map)
        else:
            assert fa_meta is not None
            pt_res = {}
            for c_meta in fa_meta["cases"]:
                b_map, st_map = bench_pt_case(c_meta, args.device, warmup, iters)
                pt_res[c_meta["name"]] = b_map
                pt_status_all.setdefault(c_meta["name"], {}).update(st_map)
            meta, fa_res = run_fa_bench(args.fa_bin, args.device, warmup, iters, args.threads, args.case)
            fa_meta = meta
        fa_blocks.append(fa_res)
        pt_blocks.append(pt_res)

    assert fa_meta is not None
    summary = []
    ratios_eager = []
    ratios_strongest = []
    floor_failures = []

    for c_meta in fa_meta["cases"]:
        name = c_meta["name"]
        kind = c_meta["kind"]
        fa_med = statistics.median(b[name]["median_us"] for b in fa_blocks)
        fa_p95 = statistics.median(b[name]["p95_us"] for b in fa_blocks)
        fa_p99 = statistics.median(b[name]["p99_us"] for b in fa_blocks)
        fa_gbps = statistics.median(b[name].get("gbps", 0.0) for b in fa_blocks)
        fa_tflops = statistics.median(b[name].get("tflops", 0.0) for b in fa_blocks)

        baselines: dict[str, dict[str, float]] = {}
        for mode_key, _ in MODE_SPECS:
            meds = [
                b[name][mode_key]["median_us"]
                for b in pt_blocks
                if mode_key in b[name]
            ]
            if meds:
                baselines[mode_key] = {
                    "median_us": statistics.median(meds),
                    "p95_us": statistics.median(
                        b[name][mode_key]["p95_us"] for b in pt_blocks if mode_key in b[name]
                    ),
                    "p99_us": statistics.median(
                        b[name][mode_key]["p99_us"] for b in pt_blocks if mode_key in b[name]
                    ),
                }

        strongest_mode, strongest_stats = min(
            baselines.items(), key=lambda kv: kv[1]["median_us"]
        )
        strongest_us = strongest_stats["median_us"]
        eager_us = baselines["pytorch_eager"]["median_us"]
        spd_eager = eager_us / fa_med if fa_med > 0 else 0.0
        spd_strongest = strongest_us / fa_med if fa_med > 0 else 0.0
        meets_floor = spd_strongest >= 0.95

        if kind != "calibration":
            ratios_eager.append(spd_eager)
            ratios_strongest.append(spd_strongest)
            if not meets_floor:
                floor_failures.append((name, strongest_mode, spd_strongest))

        summary.append(
            {
                "name": name,
                "op": c_meta["op"],
                "kind": kind,
                "dtype": c_meta["dtype"],
                "params": c_meta["params"],
                "fa_median_us": fa_med,
                "fa_p95_us": fa_p95,
                "fa_p99_us": fa_p99,
                "fa_gbps": fa_gbps,
                "fa_tflops": fa_tflops,
                "workspace_bytes": fa_blocks[0][name].get("workspace_bytes", 0),
                "captured": fa_blocks[0][name].get("captured", False),
                "baselines": baselines,
                "mode_status": pt_status_all.get(name, {}),
                "strongest_mode": strongest_mode,
                "strongest_us": strongest_us,
                "speedup_vs_eager": spd_eager,
                "speedup_vs_strongest": spd_strongest,
                "meets_floor_095x": meets_floor,
            }
        )

    # Compute packed vs padded-dense speedup ratio(s) (>= 1.8x exit gate).
    by_name = {r["name"]: r for r in summary}
    packing_ratios = []
    for r in summary:
        if r["op"] == "sdpa_packed_cu_seqlens":
            dense_name = f"sdpa_packed_padded_dense_baseline_{r['dtype']}"
            if dense_name in by_name:
                dense = by_name[dense_name]
                fa_ratio = dense["fa_median_us"] / r["fa_median_us"] if r["fa_median_us"] > 0 else 0.0
                pt_ratio = (
                    dense["strongest_us"] / r["strongest_us"] if r["strongest_us"] > 0 else 0.0
                )
                packing_ratios.append(
                    {
                        "dtype": r["dtype"],
                        "packed_case": r["name"],
                        "padded_dense_case": dense_name,
                        "fa_packed_us": r["fa_median_us"],
                        "fa_padded_dense_us": dense["fa_median_us"],
                        "fa_packing_speedup": fa_ratio,
                        "pt_strongest_packing_speedup": pt_ratio,
                        "meets_gate_1_8x": fa_ratio >= 1.8,
                    }
                )

    packing_failures = [pr for pr in packing_ratios if not pr["meets_gate_1_8x"]]

    payload = {
        "device": args.device,
        "gpu": fa_meta.get("gpu"),
        "threads": args.threads if args.device == "cpu" else None,
        "torch_version": torch.__version__,
        "blocks": order_seq,
        "warmup": warmup,
        "iters": iters,
        "parity": parity,
        "fa_blocks": fa_blocks,
        "pt_blocks": pt_blocks,
        "geomean_vs_eager": geomean(ratios_eager),
        "geomean_vs_strongest": geomean(ratios_strongest),
        "floor_pass_count": len(ratios_strongest) - len(floor_failures),
        "floor_total_count": len(ratios_strongest),
        "floor_failures": [
            {"name": n, "strongest_mode": m, "speedup": s} for n, m, s in floor_failures
        ],
        "packing_speedups": packing_ratios,
        "summary": summary,
    }

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2) + "\n")
        emit_b3_receipt(args, out_json, payload)

    # Render Markdown table.
    mode_cols = [
        ("pytorch_eager", "PT Eager"),
        ("pytorch_compile", "PT Compile"),
    ]
    if args.device == "cuda":
        mode_cols.extend(
            [
                ("pytorch_cuda_graph", "PT CG"),
                ("pytorch_compile_cuda_graph", "PT Comp+CG"),
                ("pytorch_flex_attention", "PT Flex"),
                ("pytorch_flex_attention_cuda_graph", "PT Flex+CG"),
            ]
        )

    dev_desc = fa_meta.get("gpu") or f"CPU ({args.threads}-thread)"
    gm_e = payload["geomean_vs_eager"]
    gm_s = payload["geomean_vs_strongest"]
    lines = [
        f"# Ticket B3 Paired Benchmark Receipt ({args.device.upper()})",
        "",
        f"- **PyTorch:** `{torch.__version__}`",
        f"- **Device:** `{dev_desc}`",
        f"- **Blocks:** `{', '.join(order_seq)}` (warmup={warmup}, iters={iters})",
        f"- **Parity:** `{'PASS' if (parity and parity['passed']) else 'SKIPPED'}`",
        f"- **Geomean vs Eager:** **`{gm_e:.3f}x`** | **vs Strongest PyTorch:** **`{gm_s:.3f}x`** | **>=0.95x Floor:** `{payload['floor_pass_count']}/{payload['floor_total_count']}`",
    ]
    for pr in packing_ratios:
        gate_str = "PASS" if pr["meets_gate_1_8x"] else "FAIL"
        lines.append(
            f"- **Packed vs Padded-Dense ({pr['dtype']}):** **`{pr['fa_packing_speedup']:.2f}x`** "
            f"({pr['fa_packed_us']:.1f} us vs {pr['fa_padded_dense_us']:.1f} us; gate >=1.80x: `{gate_str}`)"
        )
    lines.append("")

    header = "| Case | FA med (us) | FA p99 (us) | " + " | ".join(lbl + " (us)" for _, lbl in mode_cols) + " | Strongest | vs Strongest | Floor |"
    sep = "|---|---:|---:|" + "---:|" * len(mode_cols) + "---|---:|---|"
    lines.extend([header, sep])
    for r in summary:
        cols = []
        for mk, _ in mode_cols:
            val = r["baselines"].get(mk, {}).get("median_us")
            cols.append(f"{val:.2f}" if val is not None else "n/a")
        floor_tag = "PASS" if r["meets_floor_095x"] else "FAIL"
        lines.append(
            f"| `{r['name']}` | {r['fa_median_us']:.2f} | {r['fa_p99_us']:.2f} | "
            + " | ".join(cols)
            + f" | `{r['strongest_mode']}` | **{r['speedup_vs_strongest']:.3f}x** | `{floor_tag}` |"
        )

    md_text = "\n".join(lines) + "\n"
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(md_text)
    print(md_text)

    if args.strict_gates and (floor_failures or packing_failures):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
