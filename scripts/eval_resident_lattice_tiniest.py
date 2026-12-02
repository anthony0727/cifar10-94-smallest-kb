"""Evaluate Tiniest from packed resident low-bit state.

This script is a reference executor for the resident-memory claim. It keeps
only packed weights/scales plus two log-scale constants as persistent model
state. It unpacks one tensor at a time inside forward execution and never
builds a full fp32 state_dict or nn.Module with fp32 Parameters.

It is intentionally slow. The point is byte accounting and functional
equivalence, not speed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import tarfile
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10


LOG_MIN = -5.149272441864014
LOG_STEP = (-1.676123023033142 - LOG_MIN) / 63.0
LOG_CONSTANT_BYTES = 8  # two fp32 constants in the model-state ledger


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    bits: int
    scale_count: int
    kernel: bool

    @property
    def count(self) -> int:
        n = 1
        for dim in self.shape:
            n *= dim
        return n

    @property
    def weight_bytes(self) -> int:
        return (self.count * self.bits + 7) // 8

    @property
    def scale_bytes(self) -> int:
        return (self.scale_count * 6 + 7) // 8


def block_specs(prefix: str, d: int) -> list[TensorSpec]:
    q = d // 4
    return [
        TensorSpec(f"{prefix}.rs", (1, d, 1, 1), 5, 1, False),
        TensorSpec(f"{prefix}.dwconv1.weight", (q, 1, 3, 3), 5, q, True),
        TensorSpec(f"{prefix}.dwconv1.bias", (q,), 5, 1, False),
        TensorSpec(f"{prefix}.dwconv2.weight", (q, 1, 7, 7), 5, q, True),
        TensorSpec(f"{prefix}.dwconv2.bias", (q,), 5, 1, False),
        TensorSpec(f"{prefix}.dwconv3.weight", (q, 1, 7, 7), 5, q, True),
        TensorSpec(f"{prefix}.dwconv3.bias", (q,), 5, 1, False),
        TensorSpec(f"{prefix}.ln.ln.weight", (d,), 5, 1, False),
        TensorSpec(f"{prefix}.ln.ln.bias", (d,), 5, 1, False),
        TensorSpec(f"{prefix}.fc1.weight", (d * 2, d, 1, 1), 5, d * 2, True),
        TensorSpec(f"{prefix}.fc1.bias", (d * 2,), 5, 1, False),
        TensorSpec(f"{prefix}.fc2.weight", (d, d, 1, 1), 5, d, True),
        TensorSpec(f"{prefix}.fc2.bias", (d,), 5, 1, False),
    ]


def specs() -> list[TensorSpec]:
    out = [
        TensorSpec("conv1.weight", (48, 3, 3, 3), 5, 48, True),
        TensorSpec("conv1.bias", (48,), 5, 1, False),
        TensorSpec("ln1.ln.weight", (48,), 5, 1, False),
        TensorSpec("ln1.ln.bias", (48,), 5, 1, False),
    ]
    for name in ("l1", "l2", "l3"):
        out.extend(block_specs(name, 48))
    out.extend(
        [
            TensorSpec("dsconv.weight", (80, 3, 4, 4), 5, 80, True),
            TensorSpec("dsconv.bias", (80,), 5, 1, False),
            TensorSpec("ln2.ln.weight", (80,), 5, 1, False),
            TensorSpec("ln2.ln.bias", (80,), 5, 1, False),
        ]
    )
    for name in ("l4", "l5", "l6"):
        out.extend(block_specs(name, 80))
    out.extend(
        [
            TensorSpec("fc.weight", (10, 80), 5, 10, True),
            TensorSpec("fc.bias", (10,), 5, 1, False),
        ]
    )
    return out


class PackedTensorStream:
    def __init__(self, root: Path, device: torch.device):
        self.root = Path(root)
        self.device = device
        self.weights = (self.root / "weights.bin").read_bytes()
        self.scales = (self.root / "scales.bin").read_bytes()
        self._specs = specs()
        self._weight_offsets: dict[str, int] = {}
        self._scale_offsets: dict[str, int] = {}
        wpos = 0
        spos = 0
        for spec in self._specs:
            self._weight_offsets[spec.name] = wpos
            self._scale_offsets[spec.name] = spos
            wpos += spec.weight_bytes
            spos += spec.scale_bytes
        if wpos != len(self.weights):
            raise RuntimeError(f"weight stream size mismatch: expected {wpos}, got {len(self.weights)}")
        if spos != len(self.scales):
            raise RuntimeError(f"scale stream size mismatch: expected {spos}, got {len(self.scales)}")
        self._by_name = {spec.name: spec for spec in self._specs}

    @property
    def resident_state_bytes(self) -> int:
        return len(self.weights) + len(self.scales) + LOG_CONSTANT_BYTES

    @property
    def audit(self) -> dict[str, int | bool]:
        max_scratch = max((spec.count + spec.scale_count) * 4 for spec in self._specs)
        return {
            "weights_bytes": len(self.weights),
            "scales_bytes": len(self.scales),
            "log_constant_bytes": LOG_CONSTANT_BYTES,
            "resident_state_bytes": self.resident_state_bytes,
            "persistent_fp_weight_cache_bytes": 0,
            "full_fp32_state_dict_built": False,
            "max_ephemeral_dequant_tensor_scratch_bytes": max_scratch,
        }

    def tensor(self, name: str) -> torch.Tensor:
        spec = self._by_name[name]
        wpos = self._weight_offsets[name]
        spos = self._scale_offsets[name]
        q = unpack_signed(self.weights, wpos, spec.bits, spec.count, signed=True)
        code = unpack_signed(self.scales, spos, 6, spec.scale_count, signed=False)
        scale = torch.exp(torch.tensor(LOG_MIN, dtype=torch.float32) + code * LOG_STEP)
        if spec.kernel:
            q = q.reshape(spec.shape)
            scale = scale.reshape((spec.shape[0],) + (1,) * (len(spec.shape) - 1))
            out = q * scale
        else:
            out = q.reshape(spec.shape) * scale[0]
        return out.to(self.device)


def unpack_signed(data: bytes, byte_offset: int, bits: int, count: int, *, signed: bool) -> torch.Tensor:
    vals = torch.empty(count, dtype=torch.float32)
    mask = (1 << bits) - 1
    sign = 1 << (bits - 1)
    full = 1 << bits
    bit = byte_offset * 8
    for i in range(count):
        j = bit >> 3
        off = bit & 7
        v = data[j] >> off
        if off + bits > 8:
            v |= data[j + 1] << (8 - off)
        if off + bits > 16:
            v |= data[j + 2] << (16 - off)
        v &= mask
        vals[i] = v - full if signed and v >= sign else v
        bit += bits
    return vals


def layer_norm_2d(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    y = F.layer_norm(x.permute(0, 2, 3, 1), (x.shape[1],), weight=weight, bias=bias)
    return y.permute(0, 3, 1, 2)


def block(x: torch.Tensor, stream: PackedTensorStream, prefix: str, d: int) -> torch.Tensor:
    a, b, c, e = torch.chunk(x, 4, dim=1)
    y1 = F.conv2d(
        b,
        stream.tensor(f"{prefix}.dwconv1.weight"),
        stream.tensor(f"{prefix}.dwconv1.bias"),
        padding=1,
        groups=d // 4,
    )
    y2 = F.conv2d(
        c,
        stream.tensor(f"{prefix}.dwconv2.weight"),
        stream.tensor(f"{prefix}.dwconv2.bias"),
        padding=3,
        groups=d // 4,
    )
    y3 = F.conv2d(
        F.avg_pool2d(e, 3, stride=1, padding=1),
        stream.tensor(f"{prefix}.dwconv3.weight"),
        stream.tensor(f"{prefix}.dwconv3.bias"),
        padding=9,
        dilation=3,
        groups=d // 4,
    )
    y = torch.cat([a, y1, y2, y3], dim=1)
    y = layer_norm_2d(y, stream.tensor(f"{prefix}.ln.ln.weight"), stream.tensor(f"{prefix}.ln.ln.bias"))
    y = F.conv2d(y, stream.tensor(f"{prefix}.fc1.weight"), stream.tensor(f"{prefix}.fc1.bias"))
    u, v = torch.chunk(y, 2, dim=1)
    y = torch.tanh(torch.exp(u)) * u * v
    y = F.conv2d(y, stream.tensor(f"{prefix}.fc2.weight"), stream.tensor(f"{prefix}.fc2.bias"))
    return y + x * stream.tensor(f"{prefix}.rs")


def resident_forward(x: torch.Tensor, stream: PackedTensorStream) -> torch.Tensor:
    x = F.conv2d(x, stream.tensor("conv1.weight"), stream.tensor("conv1.bias"), padding=1)
    x = layer_norm_2d(x, stream.tensor("ln1.ln.weight"), stream.tensor("ln1.ln.bias"))
    x = block(x, stream, "l1", 48)
    x = block(x, stream, "l2", 48)
    x = block(x, stream, "l3", 48)
    x = F.conv2d(x, stream.tensor("dsconv.weight"), stream.tensor("dsconv.bias"), stride=2, padding=1, groups=16)
    x = layer_norm_2d(x, stream.tensor("ln2.ln.weight"), stream.tensor("ln2.ln.bias"))
    x = block(x, stream, "l4", 80)
    x = block(x, stream, "l5", 80)
    x = block(x, stream, "l6", 80)
    x = F.adaptive_avg_pool2d(x, 1).flatten(1)
    return F.linear(x, stream.tensor("fc.weight"), stream.tensor("fc.bias"))


@contextmanager
def artifact_dir(path: Path) -> Iterator[Path]:
    path = Path(path)
    if path.is_dir():
        yield path
        return
    with tempfile.TemporaryDirectory() as td:
        if path.suffix == ".zst":
            tar_path = Path(td) / "artifact.tar"
            subprocess.run(["zstd", "-q", "-d", "-f", str(path), "-o", str(tar_path)], check=True)
            with tarfile.open(tar_path) as tf:
                tf.extractall(td)
        else:
            with tarfile.open(path) as tf:
                tf.extractall(td)
        yield Path(td)


def load_reference_model(root: Path):
    spec = importlib.util.spec_from_file_location("artifact_model_golf", root / "model.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not import {root / 'model.py'}")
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("artifact", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-images", type=int)
    ap.add_argument("--compare-reference", action="store_true")
    args = ap.parse_args()

    device = choose_device(args.device)
    ds = CIFAR10(root=str(args.data), train=False, download=args.download, transform=transforms.ToTensor())
    if args.max_images is not None:
        ds = Subset(ds, range(min(args.max_images, len(ds))))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    with artifact_dir(args.artifact) as root:
        stream = PackedTensorStream(root, device)
        reference = load_reference_model(root).to(device).eval() if args.compare_reference else None
        correct = 0
        total = 0
        max_abs_logits = 0.0
        disagreements = 0
        started = time.perf_counter()
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device) - 0.5
                y = y.to(device)
                logits = resident_forward(x, stream)
                pred = logits.argmax(1)
                correct += int((pred == y).sum().item())
                total += int(y.numel())
                if reference is not None:
                    ref_logits = reference(x)
                    max_abs_logits = max(max_abs_logits, float((logits - ref_logits).abs().max().item()))
                    disagreements += int((pred != ref_logits.argmax(1)).sum().item())

        result = {
            **stream.audit,
            "device": str(device),
            "correct": correct,
            "total": total,
            "accuracy": correct / max(total, 1),
            "eval_seconds": time.perf_counter() - started,
            "compared_reference": reference is not None,
            "max_abs_logits_vs_reference": max_abs_logits if reference is not None else None,
            "prediction_disagreements_vs_reference": disagreements if reference is not None else None,
            "passes_65kib_resident_state": stream.resident_state_bytes <= 65 * 1024,
        }
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
