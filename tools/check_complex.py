"""Check a FA_COMPLEX_EXPORT training result against PyTorch complex autograd."""

import argparse
import json
from pathlib import Path

import torch


def check(data, device, dtype):
    """Use PyTorch's complex operations with independent autograd and physical indexing."""
    raw = torch.tensor(data["input"], device=device, dtype=dtype)
    values = torch.view_as_complex(raw.reshape(7, 2))
    x = values[:4].clone().requires_grad_()
    y = values[4:].reshape(3, 1).clone().requires_grad_()
    selected = x[[3, 1]].expand(3, 2)
    z = selected.conj() * y - y.conj()
    loss = torch.sqrt(z.real.square() + z.imag.square() + data["eps"] ** 2).sum()
    dx, dy = torch.autograd.grad(loss, (x, y))
    grad = torch.view_as_real(torch.cat([dx, dy.flatten()])).flatten()
    result = {}
    for key, ref in (("loss", loss), ("gradient", grad)):
        actual = torch.tensor(data[key], device=device, dtype=dtype)
        torch.testing.assert_close(actual, ref, atol=2e-6, rtol=1e-6)
        result[key + "_max_abs"] = (actual - ref).abs().max().item()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    args = parser.parse_args()
    data = json.loads(args.export.read_text())
    if data["device"] != args.device:
        parser.error("native export and PyTorch device must match")
    report = {"torch": torch.__version__, "device": args.device}
    for dtype in (torch.float32, torch.float64):
        report[str(dtype)] = check(data, args.device, dtype)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
