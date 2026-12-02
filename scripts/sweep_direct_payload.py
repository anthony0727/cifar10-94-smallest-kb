"""Sweep direct runnable payload sizes for the public Tiniest checkpoint.

This intentionally reports uncompressed file payload bytes. Archive size is
secondary because compression/decompression should not decide the fair budget.
"""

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
    strip_manifest: bool = False


DEFAULT_CONFIGS = [
    Config("pc_5w5r_log6_golf", 5, 5, "per_channel", "log6", "cifar_kb/artifact_model_golf.py", True),
    Config("pc_5w4r_log6_clean", 5, 4, "per_channel", "log6", "cifar_kb/model.py"),
    Config("pc_5w3r_log6_clean", 5, 3, "per_channel", "log6", "cifar_kb/model.py"),
    Config("pc_5w5r_log5_clean", 5, 5, "per_channel", "log5", "cifar_kb/model.py"),
    Config("pc_5w5r_log4_clean", 5, 5, "per_channel", "log4", "cifar_kb/model.py"),
    Config("pc_4w5r_log6_clean", 4, 5, "per_channel", "log6", "cifar_kb/model.py"),
    Config("pc_4w4r_log6_clean", 4, 4, "per_channel", "log6", "cifar_kb/model.py"),
    Config("pt_5w5r_log6_clean", 5, 5, "per_tensor", "log6", "cifar_kb/model.py"),
    Config("pt_5w4r_log6_clean", 5, 4, "per_tensor", "log6", "cifar_kb/model.py"),
    Config("pt_4w5r_log6_clean", 4, 5, "per_tensor", "log6", "cifar_kb/model.py"),
]


def load_artifact_model(root: Path):
    spec = importlib.util.spec_from_file_location(f"artifact_model_{root.name}", root / "model.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {root / 'model.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_model(root)


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def direct_payload_bytes(root: Path) -> tuple[int, dict[str, int]]:
    sizes = {p.name: p.stat().st_size for p in root.iterdir() if p.is_file()}
    return sum(sizes.values()), sizes


def evaluate(root: Path, data: Path, device: torch.device, batch_size: int, *, split: str, download: bool, max_images: int | None) -> dict:
    if split not in {"test", "train"}:
        raise ValueError(f"unknown split: {split}")
    ds = CIFAR10(root=str(data), train=split == "train", download=download, transform=transforms.ToTensor())
    if max_images is not None:
        ds = torch.utils.data.Subset(ds, range(min(max_images, len(ds))))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model = load_artifact_model(root).to(device).eval()
    correct = 0
    total = 0
    started = time.perf_counter()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device) - 0.5
            y = y.to(device)
            pred = model(x).argmax(1)
            correct += int((pred == y).sum().item())
            total += int(y.numel())
    return {
        "eval_split": split,
        "device": str(device),
        "correct": correct,
        "total": total,
        "accuracy": correct / max(total, 1),
        "eval_seconds": time.perf_counter() - started,
    }


def parse_configs(path: Path | None) -> list[Config]:
    if path is None:
        return DEFAULT_CONFIGS
    payload = json.loads(path.read_text())
    if not isinstance(payload, list):
        raise SystemExit("config JSON must be a list")
    return [Config(**item) for item in payload]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--split", choices=["train", "test"], default="test")
    ap.add_argument("--max-images", type=int)
    ap.add_argument("--config-json", type=Path)
    args = ap.parse_args()

    device = choose_device(args.device)
    configs = parse_configs(args.config_json)
    if args.out.exists():
        shutil.rmtree(args.out)
    (args.out / "artifacts").mkdir(parents=True)
    (args.out / "config.json").write_text(json.dumps({**vars(args), "config_json": str(args.config_json) if args.config_json else ""}, default=str, indent=2, sort_keys=True))

    weights = args.cache / "tiniest.pt"
    fetch(WEIGHTS_URL, weights, WEIGHTS_SHA256)
    state = load_checkpoint(weights)

    rows = []
    with (args.out / "results.jsonl").open("w") as fh:
        for cfg in configs:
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
            if cfg.strip_manifest:
                (root / "manifest.json").unlink(missing_ok=True)
            archive_bytes = tar_zstd(root, tar)
            payload_bytes, file_sizes = direct_payload_bytes(root)
            eval_row = evaluate(root, args.data, device, args.batch_size, split=args.split, download=args.download, max_images=args.max_images)
            row = {
                **asdict(cfg),
                "direct_payload_bytes": payload_bytes,
                "direct_payload_kib": payload_bytes / 1024.0,
                "file_sizes": file_sizes,
                "archive_bytes": archive_bytes,
                "archive_sha256": sha256(tar),
                **eval_row,
            }
            rows.append(row)
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            print(json.dumps(row, sort_keys=True), flush=True)

    valid = [r for r in rows if r["accuracy"] >= 0.94]
    summary = {
        "best_accuracy": max(rows, key=lambda r: r["accuracy"]) if rows else None,
        "smallest_direct_payload_acc_ge_94": min(valid, key=lambda r: r["direct_payload_bytes"]) if valid else None,
        "ranked_by_direct_payload": sorted(rows, key=lambda r: (r["accuracy"] < 0.94, r["direct_payload_bytes"])),
        "note": "Direct payload bytes are sum(model.py, weights.bin, scales.bin, manifest/run.sh if present). Archive bytes are reported only as secondary.",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
