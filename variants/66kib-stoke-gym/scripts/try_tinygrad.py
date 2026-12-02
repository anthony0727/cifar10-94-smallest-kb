"""Try running the packed Tiniest artifact through tinygrad."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from tinygrad import Tensor
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10

from cifar_kb.model import load_model, load_state_from_raw


def tg(x) -> Tensor:
    return Tensor(np.ascontiguousarray(x.detach().cpu().numpy()).astype(np.float32))


class TinyTiniest:
    def __init__(self, state: dict[str, torch.Tensor]):
        self.p = {k: tg(v) for k, v in state.items()}

    def ln2d(self, x: Tensor, prefix: str) -> Tensor:
        x = x.permute(0, 2, 3, 1).layernorm(axis=-1)
        w = self.p[f"{prefix}.ln.weight"].reshape(1, 1, 1, -1)
        b = self.p[f"{prefix}.ln.bias"].reshape(1, 1, 1, -1)
        return (x * w + b).permute(0, 3, 1, 2)

    def conv(self, x: Tensor, prefix: str, stride=1, padding=0, dilation=1, groups=1) -> Tensor:
        return x.conv2d(self.p[f"{prefix}.weight"], self.p[f"{prefix}.bias"], groups, stride, dilation, padding)

    def block(self, x: Tensor, prefix: str, dim: int) -> Tensor:
        chunks = x.chunk(4, dim=1)
        x1 = self.conv(chunks[1], f"{prefix}.dwconv1", padding=1, groups=dim // 4)
        x2 = self.conv(chunks[2], f"{prefix}.dwconv2", padding=3, groups=dim // 4)
        x3 = chunks[3].avg_pool2d(kernel_size=(3, 3), stride=1, padding=1)
        x3 = self.conv(x3, f"{prefix}.dwconv3", padding=9, dilation=3, groups=dim // 4)
        y = chunks[0].cat(x1, x2, x3, dim=1)
        y = self.ln2d(y, f"{prefix}.ln")
        y = self.conv(y, f"{prefix}.fc1")
        y0, y1 = y.chunk(2, dim=1)
        y = y0.exp().tanh() * y0 * y1
        y = self.conv(y, f"{prefix}.fc2")
        return y + x * self.p[f"{prefix}.rs"]

    def __call__(self, x: Tensor) -> Tensor:
        x = self.ln2d(self.conv(x, "conv1", padding=1), "ln1")
        x = self.block(self.block(self.block(x, "l1", 48), "l2", 48), "l3", 48)
        x = self.ln2d(self.conv(x, "dsconv", stride=2, padding=1, groups=16), "ln2")
        x = self.block(self.block(self.block(x, "l4", 80), "l5", 80), "l6", 80)
        x = x.mean(axis=(2, 3))
        return x.linear(self.p["fc.weight"].T, self.p["fc.bias"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", type=Path, default=Path("build/tiniest-int5"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--batches", type=int, default=1)
    args = ap.parse_args()

    state = load_state_from_raw(args.artifact)
    torch_model = load_model(args.artifact).eval()
    tiny_model = TinyTiniest(state)
    ds = CIFAR10(root=str(args.data), train=False, download=args.download, transform=transforms.ToTensor())
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    correct = 0
    total = 0
    max_abs = 0.0
    for bi, (x, y) in enumerate(loader):
        if bi >= args.batches:
            break
        with torch.no_grad():
            torch_logits = torch_model(x - 0.5).detach().cpu().numpy()
        tiny_logits = tiny_model(Tensor(x.numpy().astype(np.float32)) - 0.5).realize().numpy()
        max_abs = max(max_abs, float(np.max(np.abs(torch_logits - tiny_logits))))
        pred = tiny_logits.argmax(axis=1)
        correct += int((pred == y.numpy()).sum())
        total += int(y.numel())

    print({"correct": correct, "total": total, "accuracy": correct / total, "max_abs_logits_vs_torch": max_abs})


if __name__ == "__main__":
    main()
