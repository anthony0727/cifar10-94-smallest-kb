"""Train scaled Tiniest-style CIFAR-10 models on a train/validation split.

This is an accuracy-first experiment track. It does not use the public CIFAR-10
test set, compression/decompression, lookup tables, STOKE, or tinygrad. The
logged byte estimate is direct low-bit parameter storage, not an archive size.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10


@dataclass(frozen=True)
class Config:
    name: str
    c1: int
    c2: int
    blocks1: int = 3
    blocks2: int = 3
    expansion: int = 1
    lr: float = 3.0e-3
    weight_decay: float = 2.0e-2
    label_smoothing: float = 0.05
    mixup_alpha: float = 0.2
    ema_decay: float = 0.999


DEFAULT_CONFIGS = [
    Config("tiniest_48_80_refshape", 48, 80, lr=3.0e-3),
    Config("tiniest_44_76", 44, 76, lr=3.2e-3),
    Config("tiniest_40_72", 40, 72, lr=3.5e-3),
    Config("tiniest_36_68", 36, 68, lr=3.8e-3),
    Config("tiniest_32_64", 32, 64, lr=4.0e-3),
    Config("tiniest_40_72_deep", 40, 72, blocks1=4, blocks2=4, lr=3.0e-3),
]


class LayerNorm2d(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.ln = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Block(nn.Module):
    def __init__(self, dim: int, expansion: int):
        super().__init__()
        q = dim // 4
        hidden = dim * expansion
        self.dwconv1 = nn.Conv2d(q, q, groups=q, kernel_size=3, padding="same")
        self.dwconv2 = nn.Conv2d(q, q, groups=q, kernel_size=7, padding="same")
        self.dwconv3 = nn.Conv2d(q, q, groups=q, kernel_size=7, dilation=3, padding="same")
        self.ln = LayerNorm2d(dim)
        self.fc1 = nn.Conv2d(dim, hidden * 2, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, dim, kernel_size=1)
        self.rs = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, xx: torch.Tensor) -> torch.Tensor:
        xc = torch.chunk(xx, 4, dim=1)
        x1 = self.dwconv1(xc[1])
        x2 = self.dwconv2(xc[2])
        x3 = self.dwconv3(F.avg_pool2d(xc[3], 3, stride=1, padding=1))
        x = torch.cat([xc[0], x1, x2, x3], dim=1)
        x = self.fc1(self.ln(x))
        x0, x1 = torch.chunk(x, 2, dim=1)
        x = torch.tanh(torch.exp(x0).clamp_max(20.0)) * x0 * x1
        return self.fc2(x) + xx * self.rs


class ScaledTiniest(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        if cfg.c1 % 4 or cfg.c2 % 4:
            raise ValueError("c1 and c2 must be divisible by 4")
        groups = math.gcd(math.gcd(cfg.c1, cfg.c2), 16)
        self.conv1 = nn.Conv2d(3, cfg.c1, kernel_size=3, padding=1)
        self.ln1 = LayerNorm2d(cfg.c1)
        self.stage1 = nn.Sequential(*[Block(cfg.c1, cfg.expansion) for _ in range(cfg.blocks1)])
        self.dsconv = nn.Conv2d(cfg.c1, cfg.c2, kernel_size=4, groups=groups, stride=2, padding=1)
        self.ln2 = LayerNorm2d(cfg.c2)
        self.stage2 = nn.Sequential(*[Block(cfg.c2, cfg.expansion) for _ in range(cfg.blocks2)])
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cfg.c2, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln1(self.conv1(x))
        x = self.stage1(x)
        x = self.ln2(self.dsconv(x))
        x = self.stage2(x)
        return self.fc(torch.flatten(self.avgpool(x), 1))


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def param_bytes(model: nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters())


def direct_lowbit_estimate(model: nn.Module, *, weight_bits: int = 5, rest_bits: int = 5, scale_bits: int = 6) -> int:
    weights = 0
    scales = 0
    for name, p in model.named_parameters():
        is_kernel = name.endswith(".weight") and p.ndim >= 2
        bits = weight_bits if is_kernel else rest_bits
        weights += (p.numel() * bits + 7) // 8
        scales += ((p.shape[0] if is_kernel else 1) * scale_bits + 7) // 8
    return weights + scales


def loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader]:
    try:
        rand_aug = transforms.RandAugment(num_ops=2, magnitude=args.randaugment)
    except AttributeError:
        rand_aug = transforms.Lambda(lambda x: x)
    train_tfm = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            rand_aug,
            transforms.ToTensor(),
            transforms.RandomErasing(p=args.erase_prob, scale=(0.02, 0.2), ratio=(0.3, 3.3), value=0.5),
        ]
    )
    val_tfm = transforms.ToTensor()
    train_ds = CIFAR10(root=str(args.data), train=True, download=args.download, transform=train_tfm)
    val_ds = CIFAR10(root=str(args.data), train=True, download=False, transform=val_tfm)
    gen = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(train_ds), generator=gen).tolist()
    val_idx = perm[: args.val_subset]
    train_idx = perm[args.val_subset : args.val_subset + args.train_subset]
    return (
        DataLoader(Subset(train_ds, train_idx), batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=False),
        DataLoader(Subset(val_ds, val_idx), batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=False),
    )


def mixup_loss(logits: torch.Tensor, y: torch.Tensor, alpha: float, label_smoothing: float) -> torch.Tensor:
    if alpha <= 0.0:
        return F.cross_entropy(logits, y, label_smoothing=label_smoothing)
    lam = float(torch.distributions.Beta(alpha, alpha).sample().item())
    idx = torch.randperm(y.shape[0], device=y.device)
    return lam * F.cross_entropy(logits, y, label_smoothing=label_smoothing) + (1.0 - lam) * F.cross_entropy(
        logits, y[idx], label_smoothing=label_smoothing
    )


def update_ema(model: nn.Module, ema: nn.Module, decay: float) -> None:
    with torch.no_grad():
        msd = model.state_dict()
        for k, v in ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(decay).add_(msd[k], alpha=1.0 - decay)
            else:
                v.copy_(msd[k])


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device) - 0.5
        y = y.to(device)
        pred = model(x).argmax(1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())
    return correct / max(total, 1)


def parse_configs(path: Path | None) -> list[Config]:
    if path is None:
        return DEFAULT_CONFIGS
    payload = json.loads(path.read_text())
    if not isinstance(payload, list):
        raise SystemExit("config JSON must be a list")
    return [Config(**item) for item in payload]


def train_config(cfg: Config, args: argparse.Namespace, train_loader: DataLoader, val_loader: DataLoader, device: torch.device) -> Iterable[dict]:
    model = ScaledTiniest(cfg).to(device)
    ema = ScaledTiniest(cfg).to(device)
    ema.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=max(cfg.lr * 0.02, 1e-5))
    best = {"accuracy": 0.0, "epoch": 0}
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        batches = 0
        for x, y in train_loader:
            x = x.to(device) - 0.5
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = mixup_loss(model(x), y, cfg.mixup_alpha, cfg.label_smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema(model, ema, cfg.ema_decay)
            loss_sum += float(loss.item())
            batches += 1
        sched.step()
        acc = evaluate(ema, val_loader, device)
        if acc > best["accuracy"]:
            best = {"accuracy": acc, "epoch": epoch}
            torch.save(
                {"config": asdict(cfg), "model": model.state_dict(), "ema": ema.state_dict(), "epoch": epoch, "val_accuracy": acc},
                args.out / f"{cfg.name}.best.pt",
            )
        yield {
            **asdict(cfg),
            "epoch": epoch,
            "train_loss": loss_sum / max(batches, 1),
            "val_accuracy": acc,
            "best_val_accuracy": best["accuracy"],
            "best_epoch": best["epoch"],
            "param_bytes_fp32": param_bytes(model),
            "param_kib_fp32": param_bytes(model) / 1024.0,
            "direct_5w5r_log6_bytes_est": direct_lowbit_estimate(model),
            "direct_5w5r_log6_kib_est": direct_lowbit_estimate(model) / 1024.0,
            "device": str(device),
            "seconds": time.perf_counter() - started,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--train-subset", type=int, default=45000)
    ap.add_argument("--val-subset", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--randaugment", type=int, default=7)
    ap.add_argument("--erase-prob", type=float, default=0.15)
    ap.add_argument("--config-json", type=Path)
    ap.add_argument("--max-configs", type=int, default=0)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    configs = parse_configs(args.config_json)
    if args.max_configs > 0:
        configs = configs[: args.max_configs]
    (args.out / "config.json").write_text(
        json.dumps({**vars(args), "config_json": str(args.config_json) if args.config_json else ""}, default=str, indent=2, sort_keys=True)
    )
    (args.out / "candidates.json").write_text(json.dumps([asdict(c) for c in configs], indent=2, sort_keys=True))

    device = choose_device(args.device)
    train_loader, val_loader = loaders(args)
    rows = []
    with (args.out / "results.jsonl").open("w") as fh:
        for cfg in configs:
            for row in train_config(cfg, args, train_loader, val_loader, device):
                rows.append(row)
                line = json.dumps(row, sort_keys=True)
                fh.write(line + "\n")
                fh.flush()
                print(line, flush=True)
    best = {}
    for row in rows:
        cur = best.get(row["name"])
        if cur is None or row["best_val_accuracy"] > cur["best_val_accuracy"]:
            best[row["name"]] = row
    ranked = sorted(best.values(), key=lambda r: (-r["best_val_accuracy"], r["direct_5w5r_log6_bytes_est"]))
    (args.out / "summary.json").write_text(
        json.dumps(
            {
                "ranked_by_validation_accuracy": ranked,
                "note": "Train-split validation only. Direct byte estimate excludes runner/framework and uses 5-bit weights/rest plus 6-bit per-kernel log scales.",
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
