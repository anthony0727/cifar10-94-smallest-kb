"""Evaluate a packed CIFAR-KB artifact on torchvision CIFAR-10."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10


@contextmanager
def artifact_dir(path: Path):
    if path.is_dir():
        yield path
        return
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["tar", "-xf", str(path), "-C", td], check=True)
        yield Path(td)


def load_artifact_model(root: Path):
    spec = importlib.util.spec_from_file_location("artifact_model", root / "model.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not import {root / 'model.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_model(root)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("artifact", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    ds = CIFAR10(root=str(args.data), train=False, download=args.download, transform=transforms.ToTensor())
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    with artifact_dir(args.artifact) as root:
        model = load_artifact_model(root).to(device)
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device)
                y = y.to(device)
                pred = model(x - 0.5).argmax(1)
                correct += (pred == y).sum().item()
                total += y.numel()

    print(json.dumps({"device": str(device), "correct": correct, "total": total, "accuracy": correct / total}))


if __name__ == "__main__":
    main()
