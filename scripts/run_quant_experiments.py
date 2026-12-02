"""Run reproducible quantization/packing experiments for the Tiniest artifact."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10

from cifar_kb.pack import ROOT, WEIGHTS_SHA256, WEIGHTS_URL, fetch, load_checkpoint, sha256, tar_zstd, write_submission


@dataclass(frozen=True)
class Config:
    name: str
    weight_bits: int
    rest_bits: int
    kernel_scale: str
    scale_dtype: str
    model_source: str


DEFAULT_CONFIGS = [
    Config("pc_5w5r_f32_clean", 5, 5, "per_channel", "float32", "cifar_kb/model.py"),
    Config("pc_5w5r_f16_clean", 5, 5, "per_channel", "float16", "cifar_kb/model.py"),
    Config("pc_5w6r_f16_clean", 5, 6, "per_channel", "float16", "cifar_kb/model.py"),
    Config("pc_5w7r_f16_clean", 5, 7, "per_channel", "float16", "cifar_kb/model.py"),
    Config("pc_6w5r_f16_clean", 6, 5, "per_channel", "float16", "cifar_kb/model.py"),
    Config("pt_6w6r_f16_clean", 6, 6, "per_tensor", "float16", "cifar_kb/model.py"),
    Config("pt_7w7r_f16_clean", 7, 7, "per_tensor", "float16", "cifar_kb/model.py"),
    Config("pc_5w5r_f16_compact", 5, 5, "per_channel", "float16", "cifar_kb/artifact_model.py"),
    Config("pc_5w6r_f16_compact", 5, 6, "per_channel", "float16", "cifar_kb/artifact_model.py"),
    Config("pc_5w7r_f16_compact", 5, 7, "per_channel", "float16", "cifar_kb/artifact_model.py"),
    Config("pt_6w6r_f16_compact", 6, 6, "per_tensor", "float16", "cifar_kb/artifact_model.py"),
    Config("pc_5w5r_log8_compact", 5, 5, "per_channel", "log8", "cifar_kb/artifact_model.py"),
    Config("pc_5w5r_log7_compact", 5, 5, "per_channel", "log7", "cifar_kb/artifact_model.py"),
    Config("pc_5w5r_log6_compact", 5, 5, "per_channel", "log6", "cifar_kb/artifact_model.py"),
    Config("pc_5w5r_log5_compact", 5, 5, "per_channel", "log5", "cifar_kb/artifact_model.py"),
    Config("pc_5w5r_log4_compact", 5, 5, "per_channel", "log4", "cifar_kb/artifact_model.py"),
    Config("pc_5w6r_log8_compact", 5, 6, "per_channel", "log8", "cifar_kb/artifact_model.py"),
    Config("pt_6w6r_log8_compact", 6, 6, "per_tensor", "log8", "cifar_kb/artifact_model.py"),
]


def load_artifact_model(root: Path):
    spec = importlib.util.spec_from_file_location(f"artifact_model_{root.name}", root / "model.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {root / 'model.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_model(root)


def evaluate(root: Path, data: Path, device: torch.device, batch_size: int, *, download: bool, max_images: int | None) -> dict:
    ds = CIFAR10(root=str(data), train=False, download=download, transform=transforms.ToTensor())
    if max_images is not None:
        ds = torch.utils.data.Subset(ds, range(min(max_images, len(ds))))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model = load_artifact_model(root).to(device).eval()
    correct = 0
    total = 0
    started = time.perf_counter()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x - 0.5).argmax(1)
            correct += int((pred == y).sum().item())
            total += int(y.numel())
    return {
        "device": str(device),
        "correct": correct,
        "total": total,
        "accuracy": correct / total,
        "eval_seconds": time.perf_counter() - started,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "quant_search")
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    ap.add_argument("--max-images", type=int)
    ap.add_argument("--configs", nargs="*", help="Optional subset of config names.")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    selected = DEFAULT_CONFIGS
    if args.configs:
        wanted = set(args.configs)
        selected = [c for c in DEFAULT_CONFIGS if c.name in wanted]
        missing = wanted - {c.name for c in selected}
        if missing:
            raise SystemExit(f"unknown configs: {sorted(missing)}")

    if args.out.exists():
        shutil.rmtree(args.out)
    (args.out / "artifacts").mkdir(parents=True)
    weights = args.cache / "tiniest.pt"
    fetch(WEIGHTS_URL, weights, WEIGHTS_SHA256)
    state = load_checkpoint(weights)

    rows = []
    jsonl = args.out / "results.jsonl"
    for cfg in selected:
        root = args.out / "artifacts" / cfg.name
        tar = args.out / f"{cfg.name}.tar.zst"
        write_submission(
            state,
            root,
            weight_bits=cfg.weight_bits,
            rest_bits=cfg.rest_bits,
            kernel_scale=cfg.kernel_scale,
            scale_dtype=cfg.scale_dtype,
            model_source=ROOT / cfg.model_source,
        )
        artifact_bytes = tar_zstd(root, tar)
        eval_result = evaluate(root, args.data, device, args.batch_size, download=args.download, max_images=args.max_images)
        row = {
            **asdict(cfg),
            "artifact_bytes": artifact_bytes,
            "artifact_sha256": sha256(tar),
            "weights_bytes": (root / "weights.bin").stat().st_size,
            "scales_bytes": (root / "scales.bin").stat().st_size,
            "model_py_bytes": (root / "model.py").stat().st_size,
            "manifest_bytes": (root / "manifest.json").stat().st_size,
            **eval_result,
        }
        rows.append(row)
        with jsonl.open("a") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        print(json.dumps(row, sort_keys=True), flush=True)

    rows.sort(key=lambda r: (r["accuracy"] < 0.94, r["artifact_bytes"]))
    (args.out / "results.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    valid = [r for r in rows if r["accuracy"] >= 0.94]
    best = min(valid, key=lambda r: r["artifact_bytes"]) if valid else None
    (args.out / "SUMMARY.md").write_text(
        "# Quant Search Summary\n\n"
        + f"Device: `{device}`\n\n"
        + (f"Best >=94%: `{best['name']}` at {best['accuracy']:.4f}, {best['artifact_bytes']} bytes.\n" if best else "No >=94% candidate.\n")
    )


if __name__ == "__main__":
    main()
