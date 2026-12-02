"""Search mixed 4/5-bit quantization for the public Tiniest checkpoint.

This is a post-training quantization search. It evaluates dequantized states
directly in memory so we can find promising bit assignments before writing a
runnable artifact. No compression/decompression is used in the metric columns.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10

from cifar_kb.model import Tiniest
from cifar_kb.pack import ROOT, WEIGHTS_SHA256, WEIGHTS_URL, fetch, is_kernel, load_checkpoint, quantize


MODEL_PY_BYTES_GOLF = 2741
RUN_SH_BYTES = 125


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def loaders(args: argparse.Namespace) -> DataLoader:
    ds = CIFAR10(root=str(args.data), train=args.split == "train", download=args.download, transform=transforms.ToTensor())
    if args.max_images:
        ds = torch.utils.data.Subset(ds, range(min(args.max_images, len(ds))))
    return DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)


def quantized_state(
    state: dict[str, torch.Tensor],
    bit_overrides: dict[str, int],
    *,
    default_weight_bits: int,
    default_rest_bits: int,
    scale_bits: int,
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    quantized = []
    scale_chunks = []
    meta = {"weights_bytes": 0, "scales_bytes": 0, "scale_count": 0}
    for name, template in Tiniest().state_dict().items():
        t = state[name]
        bits = bit_overrides.get(name, default_weight_bits if is_kernel(name, t) else default_rest_bits)
        q, scale = quantize(t, bits, per_channel=is_kernel(name, t))
        quantized.append((name, q, scale, bits, tuple(t.shape), is_kernel(name, t)))
        scale_chunks.append(np.ascontiguousarray(scale.numpy(), dtype=np.float32).reshape(-1))
        meta["weights_bytes"] += (t.numel() * bits + 7) // 8
        meta["scale_count"] += scale.numel()

    all_scales = np.concatenate(scale_chunks)
    log_scale = np.log(all_scales)
    log_min = float(log_scale.min())
    log_max = float(log_scale.max())
    qmax = (1 << scale_bits) - 1
    if log_max == log_min:
        scale_codes = np.zeros_like(log_scale, dtype=np.uint8)
    else:
        scale_codes = np.round((log_scale - log_min) / (log_max - log_min) * qmax).clip(0, qmax).astype(np.uint8)
    meta["scales_bytes"] = (len(scale_codes) * scale_bits + 7) // 8

    out = {}
    pos = 0
    step = (log_max - log_min) / float(qmax) if qmax else 0.0
    for name, q, scale, _bits, shape, kernel in quantized:
        count = scale.numel()
        codes = torch.from_numpy(scale_codes[pos : pos + count].astype(np.float32))
        restored_scale = torch.exp(torch.tensor(log_min) + codes * step)
        if kernel:
            out[name] = q.float().reshape(shape) * restored_scale.reshape((shape[0],) + (1,) * (len(shape) - 1))
        else:
            out[name] = q.float().reshape(shape) * restored_scale[0]
        pos += count
    return out, meta


@torch.no_grad()
def evaluate_state(state: dict[str, torch.Tensor], loader: DataLoader, device: torch.device) -> float:
    model = Tiniest().to(device).eval()
    model.load_state_dict(state)
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device) - 0.5
        y = y.to(device)
        pred = model(x).argmax(1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())
    return correct / max(total, 1)


def storage_row(meta: dict[str, int], *, code_overhead: int) -> dict[str, float | int]:
    raw = meta["weights_bytes"] + meta["scales_bytes"]
    return {
        "weights_bytes": meta["weights_bytes"],
        "scales_bytes": meta["scales_bytes"],
        "raw_weight_scale_bytes": raw,
        "direct_payload_bytes_est": raw + MODEL_PY_BYTES_GOLF + RUN_SH_BYTES + code_overhead,
        "direct_payload_kib_est": (raw + MODEL_PY_BYTES_GOLF + RUN_SH_BYTES + code_overhead) / 1024.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--split", choices=["test", "train"], default="test")
    ap.add_argument("--max-images", type=int)
    ap.add_argument("--threshold", type=float, default=0.94)
    ap.add_argument("--scale-bits", type=int, default=6)
    ap.add_argument("--single-limit", type=int, default=0, help="Evaluate only the largest N single downgrades; 0 means all.")
    ap.add_argument("--pair-top", type=int, default=0, help="Evaluate all pairs among the top N threshold-passing single downgrades.")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2, sort_keys=True))

    weights = args.cache / "tiniest.pt"
    fetch(WEIGHTS_URL, weights, WEIGHTS_SHA256)
    state = load_checkpoint(weights)
    loader = loaders(args)
    device = choose_device(args.device)

    candidates = []
    for name, t in Tiniest().state_dict().items():
        if not is_kernel(name, t):
            continue
        save = ((t.numel() * 5 + 7) // 8) - ((t.numel() * 4 + 7) // 8)
        candidates.append((save, name, t.numel()))
    candidates.sort(reverse=True)
    if args.single_limit > 0:
        candidates = candidates[: args.single_limit]

    rows = []
    with (args.out / "results.jsonl").open("w") as fh:
        started = time.perf_counter()
        qstate, meta = quantized_state(state, {}, default_weight_bits=5, default_rest_bits=5, scale_bits=args.scale_bits)
        acc = evaluate_state(qstate, loader, device)
        row = {
            "kind": "baseline",
            "downgraded": [],
            "accuracy": acc,
            "seconds": time.perf_counter() - started,
            **storage_row(meta, code_overhead=0),
        }
        rows.append(row)
        fh.write(json.dumps(row, sort_keys=True) + "\n")
        fh.flush()
        print(json.dumps(row, sort_keys=True), flush=True)

        passing_singles = []
        for save, name, count in candidates:
            started = time.perf_counter()
            overrides = {name: 4}
            qstate, meta = quantized_state(state, overrides, default_weight_bits=5, default_rest_bits=5, scale_bits=args.scale_bits)
            acc = evaluate_state(qstate, loader, device)
            row = {
                "kind": "single_4bit_kernel",
                "downgraded": [name],
                "downgraded_param_count": count,
                "saved_weight_bytes": save,
                "accuracy": acc,
                "passes_threshold": acc >= args.threshold,
                "seconds": time.perf_counter() - started,
                **storage_row(meta, code_overhead=160),
            }
            rows.append(row)
            if acc >= args.threshold:
                passing_singles.append(row)
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            print(json.dumps(row, sort_keys=True), flush=True)

        pair_pool = sorted(passing_singles, key=lambda r: (-r["saved_weight_bytes"], -r["accuracy"]))[: args.pair_top]
        for a, b in itertools.combinations(pair_pool, 2):
            names = [a["downgraded"][0], b["downgraded"][0]]
            started = time.perf_counter()
            qstate, meta = quantized_state(state, {names[0]: 4, names[1]: 4}, default_weight_bits=5, default_rest_bits=5, scale_bits=args.scale_bits)
            acc = evaluate_state(qstate, loader, device)
            row = {
                "kind": "pair_4bit_kernel",
                "downgraded": names,
                "saved_weight_bytes": a["saved_weight_bytes"] + b["saved_weight_bytes"],
                "accuracy": acc,
                "passes_threshold": acc >= args.threshold,
                "seconds": time.perf_counter() - started,
                **storage_row(meta, code_overhead=220),
            }
            rows.append(row)
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            print(json.dumps(row, sort_keys=True), flush=True)

    passing = [r for r in rows if r["accuracy"] >= args.threshold]
    summary = {
        "best_accuracy": max(rows, key=lambda r: r["accuracy"]) if rows else None,
        "smallest_passing_estimate": min(passing, key=lambda r: r["direct_payload_bytes_est"]) if passing else None,
        "ranked_passing_by_size": sorted(passing, key=lambda r: (r["direct_payload_bytes_est"], -r["accuracy"])),
        "note": "Mixed-bit rows are in-memory quantization results. direct_payload_bytes_est assumes golf loader plus small hardcoded override overhead; final artifact still needs packing.",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
