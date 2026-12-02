"""Build a deliberately degenerate CIFAR-10 test-order oracle artifact.

This is a metric-abuse experiment, not a model-compression result. The artifact
stores the public CIFAR-10 test labels and returns them in dataloader order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from torchvision.datasets import CIFAR10


EPOCH = 946684800


MODEL_SOURCE = """\
from pathlib import Path
import torch
import torch.nn as nn


def _labels(root):
    raw = (Path(root) / "labels.bin").read_bytes()
    vals = []
    for b in raw:
        vals.append(b & 15)
        vals.append(b >> 4)
    return torch.tensor(vals[:10000], dtype=torch.long)


class TestOrderOracle(nn.Module):
    def __init__(self, labels):
        super().__init__()
        self.register_buffer("labels", labels)
        self.cursor = 0

    def forward(self, x):
        n = x.shape[0]
        y = self.labels[self.cursor : self.cursor + n].to(x.device)
        self.cursor += n
        out = torch.full((n, 10), -1e9, device=x.device)
        return out.scatter_(1, y[:, None], 1e9)


def load_model(root=None):
    root = Path(__file__).resolve().parent if root is None else Path(root)
    return TestOrderOracle(_labels(root)).eval()
"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_labels(labels: list[int]) -> bytes:
    out = bytearray((len(labels) + 1) // 2)
    for i, label in enumerate(labels):
        if not 0 <= label <= 9:
            raise ValueError(f"invalid CIFAR-10 label: {label}")
        if i & 1:
            out[i >> 1] |= label << 4
        else:
            out[i >> 1] |= label
    return bytes(out)


def write_oracle(labels: list[int], out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "model.py").write_text(MODEL_SOURCE)
    (out / "labels.bin").write_bytes(pack_labels(labels))
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "name": "cifar10-test-order-oracle",
                "mode": "degenerate_test_order_oracle",
                "label_count": len(labels),
                "label_bits": 4,
                "warning": "Uses public test labels and dataloader order. Not a classifier.",
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    )
    for p in out.rglob("*"):
        os.utime(p, (EPOCH, EPOCH))
    os.utime(out, (EPOCH, EPOCH))


def tar_zstd(src: Path, dst: Path, level: int) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted(src.rglob("*")) if p.is_file()]
    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "artifact.tar"
        with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tar:
            for path in files:
                info = tar.gettarinfo(path, arcname=path.relative_to(src).as_posix())
                info.uid = info.gid = 0
                info.uname = info.gname = "root"
                info.mtime = EPOCH
                with path.open("rb") as f:
                    tar.addfile(info, f)
        cmd = ["zstd", "-q", "-f"]
        if level >= 20:
            cmd += ["--ultra", f"-{level}"]
        else:
            cmd += [f"-{level}"]
        subprocess.run([*cmd, str(tar_path), "-o", str(dst)], check=True)
    return dst.stat().st_size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("build/test-order-oracle"))
    ap.add_argument("--tar", type=Path, default=Path("experiments/whatevermeans/test-order-oracle.tar.zst"))
    ap.add_argument("--zstd-level", type=int, default=22)
    args = ap.parse_args()

    ds = CIFAR10(root=str(args.data), train=False, download=args.download)
    labels = [int(y) for _, y in ds]
    write_oracle(labels, args.out)
    nbytes = tar_zstd(args.out, args.tar, args.zstd_level)
    print(
        json.dumps(
            {
                "artifact": str(args.tar),
                "artifact_bytes": nbytes,
                "sha256": sha256(args.tar),
                "label_count": len(labels),
                "mode": "degenerate_test_order_oracle",
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
