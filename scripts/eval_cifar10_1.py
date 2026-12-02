"""Evaluate an artifact on CIFAR-10.1 v6."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from cifar_kb.eval import artifact_dir, load_artifact_model


URLS = {
    "data": "https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_data.npy",
    "labels": "https://raw.githubusercontent.com/modestyachts/CIFAR-10.1/master/datasets/cifar10.1_v6_labels.npy",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(path)


def load_cifar10_1(root: Path, download: bool) -> TensorDataset:
    data_path = root / "cifar10.1_v6_data.npy"
    labels_path = root / "cifar10.1_v6_labels.npy"
    if download:
        fetch(URLS["data"], data_path)
        fetch(URLS["labels"], labels_path)
    data = np.load(data_path)
    labels = np.load(labels_path).astype(np.int64)
    x = torch.from_numpy(data).permute(0, 3, 1, 2).float() / 255.0
    y = torch.from_numpy(labels)
    return TensorDataset(x, y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("artifact", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data/cifar10.1"))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    ds = load_cifar10_1(args.data, args.download)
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

    print(
        json.dumps(
            {
                "dataset": "cifar10.1_v6",
                "device": str(device),
                "correct": correct,
                "total": total,
                "accuracy": correct / total,
                "data_sha256": sha256(args.data / "cifar10.1_v6_data.npy"),
                "labels_sha256": sha256(args.data / "cifar10.1_v6_labels.npy"),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
