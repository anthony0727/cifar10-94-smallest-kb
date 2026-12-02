"""AI-Scientist-style CIFAR tiny-model algorithm search.

This track is intentionally separate from tinygrad/STOKE/kernel rewriting.
It asks Codex CLI for bounded architecture hypotheses, then evaluates those
ideas with local PyTorch training on a CIFAR-10 train/validation split.
The public CIFAR-10 test set is not used.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10


FAMILIES = ("shared_mixer", "ghost_mixer", "sobel_shared", "proto_head", "early_exit_shared")


def _coerce_number(value: Any, default: float) -> float:
    if isinstance(value, list) and value:
        value = value[-1]
    if isinstance(value, dict):
        value = next(iter(value.values()), default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _coerce_int_list(value: Any, default: int) -> tuple[int, ...]:
    if not isinstance(value, list):
        return (int(_coerce_number(value, default)),)
    out = []
    for item in value:
        n = int(round(_coerce_number(item, default)))
        n = max(4, min(64, n))
        out.append(max(4, int(round(n / 4)) * 4))
    return tuple(out or [default])


@dataclass
class Proposal:
    name: str
    family: str
    channels: int
    repeats: int
    expansion: int = 1
    lr: float = 2.0e-3
    weight_decay: float = 2.0e-4
    label_smoothing: float = 0.0
    hypothesis: str = ""
    source: str = "codex"
    raw: dict[str, Any] = field(default_factory=dict)

    def normalized(self) -> "Proposal":
        name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", self.name).strip("_")[:64] or f"candidate_{uuid.uuid4().hex[:6]}"
        family = self.family if self.family in FAMILIES else "shared_mixer"
        channels = max(4, min(64, int(self.channels)))
        channels = max(4, int(round(channels / 4)) * 4)
        repeats = max(1, min(8, int(self.repeats)))
        expansion = max(1, min(4, int(self.expansion)))
        lr = max(1.0e-5, min(2.0e-2, float(self.lr)))
        weight_decay = max(0.0, min(5.0e-3, float(self.weight_decay)))
        label_smoothing = max(0.0, min(0.2, float(self.label_smoothing)))
        return Proposal(name, family, channels, repeats, expansion, lr, weight_decay, label_smoothing, self.hypothesis, self.source, self.raw)

    def channel_schedule(self) -> tuple[int, ...]:
        return _coerce_int_list(self.raw.get("channels", self.channels), self.channels)

    def repeat_schedule(self) -> tuple[int, ...]:
        repeats = _coerce_int_list(self.raw.get("repeats", self.repeats), self.repeats)
        return tuple(max(1, min(8, r)) for r in repeats)


class SharedBlock(nn.Module):
    def __init__(self, channels: int, expansion: int = 1):
        super().__init__()
        hidden = channels * expansion
        self.dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.pw1 = nn.Conv2d(channels, hidden, 1)
        self.pw2 = nn.Conv2d(hidden, channels, 1)
        self.norm = nn.GroupNorm(1, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw(x)
        y = F.silu(self.pw1(self.norm(y)))
        return x + self.pw2(y)


class SharedMixerNet(nn.Module):
    def __init__(self, channels: int, repeats: int, expansion: int):
        super().__init__()
        self.stem = nn.Conv2d(3, channels, 3, padding=1)
        self.block = SharedBlock(channels, expansion)
        self.repeats = repeats
        self.down = nn.Conv2d(channels, channels, 3, stride=2, padding=1, groups=channels)
        self.head = nn.Linear(channels, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.stem(x))
        for _ in range(self.repeats):
            x = self.block(x)
        x = F.silu(self.down(x))
        x = x.mean((2, 3))
        return self.head(x)


class StagedSharedMixerNet(nn.Module):
    def __init__(self, channels: tuple[int, ...], repeats: tuple[int, ...], expansion: int, *, sobel: bool = False):
        super().__init__()
        self.sobel = SobelStem() if sobel else None
        in_ch = 9 if sobel else 3
        self.proj = nn.ModuleList()
        self.blocks = nn.ModuleList()
        for i, ch in enumerate(channels):
            stride = 2 if i > 0 else 1
            self.proj.append(nn.Conv2d(in_ch, ch, 3, stride=stride, padding=1))
            self.blocks.append(SharedBlock(ch, expansion))
            in_ch = ch
        self.channels = channels
        self.repeats = repeats
        self.head = nn.Linear(channels[-1], 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.sobel is not None:
            x = torch.cat([x, self.sobel(x)], dim=1)
        for i, (proj, block) in enumerate(zip(self.proj, self.blocks)):
            x = F.silu(proj(x))
            reps = self.repeats[min(i, len(self.repeats) - 1)]
            for _ in range(reps):
                x = block(x)
        return self.head(x.mean((2, 3)))


class GhostMixerNet(nn.Module):
    def __init__(self, channels: int, repeats: int, expansion: int):
        super().__init__()
        base = max(4, channels // 2)
        self.primary = nn.Conv2d(3, base, 3, padding=1)
        self.cheap = nn.Conv2d(base, channels - base, 3, padding=1, groups=max(1, channels - base))
        self.mix = SharedBlock(channels, expansion)
        self.repeats = repeats
        self.head = nn.Linear(channels, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = F.silu(self.primary(x))
        x = torch.cat([p, F.silu(self.cheap(p))], dim=1)
        for _ in range(self.repeats):
            x = self.mix(x)
        return self.head(x.mean((2, 3)))


class StagedGhostMixerNet(nn.Module):
    def __init__(self, channels: tuple[int, ...], repeats: tuple[int, ...], expansion: int):
        super().__init__()
        first = channels[0]
        base = max(4, first // 2)
        self.primary = nn.Conv2d(3, base, 3, padding=1)
        self.cheap = nn.Conv2d(base, first - base, 3, padding=1, groups=max(1, first - base))
        self.proj = nn.ModuleList()
        self.blocks = nn.ModuleList()
        in_ch = first
        for i, ch in enumerate(channels):
            self.proj.append(nn.Identity() if i == 0 and in_ch == ch else nn.Conv2d(in_ch, ch, 1))
            self.blocks.append(SharedBlock(ch, expansion))
            in_ch = ch
        self.channels = channels
        self.repeats = repeats
        self.head = nn.Linear(channels[-1], 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = F.silu(self.primary(x))
        x = torch.cat([p, F.silu(self.cheap(p))], dim=1)
        for i, (proj, block) in enumerate(zip(self.proj, self.blocks)):
            x = F.avg_pool2d(x, 2) if i > 0 else x
            x = F.silu(proj(x)) if not isinstance(proj, nn.Identity) else x
            reps = self.repeats[min(i, len(self.repeats) - 1)]
            for _ in range(reps):
                x = block(x)
        return self.head(x.mean((2, 3)))


class SobelStem(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        kernel = torch.stack([kx, ky]).repeat(3, 1, 1).reshape(6, 1, 3, 3)
        self.register_buffer("kernel", kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.kernel, padding=1, groups=3)


class SobelSharedNet(nn.Module):
    def __init__(self, channels: int, repeats: int, expansion: int):
        super().__init__()
        self.sobel = SobelStem()
        self.project = nn.Conv2d(9, channels, 1)
        self.block = SharedBlock(channels, expansion)
        self.repeats = repeats
        self.head = nn.Linear(channels, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x, self.sobel(x)], dim=1)
        x = F.silu(self.project(x))
        for _ in range(self.repeats):
            x = self.block(x)
        return self.head(x.mean((2, 3)))


class ProtoHeadNet(nn.Module):
    def __init__(self, channels: int, repeats: int, expansion: int):
        super().__init__()
        self.features = SharedMixerNet(channels, repeats, expansion)
        self.prototype = nn.Parameter(torch.randn(10, channels) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.features.stem(x))
        for _ in range(self.features.repeats):
            x = self.features.block(x)
        z = F.normalize(x.mean((2, 3)), dim=1)
        p = F.normalize(self.prototype, dim=1)
        return z @ p.T * 12.0


class StagedProtoHeadNet(nn.Module):
    def __init__(self, channels: tuple[int, ...], repeats: tuple[int, ...], expansion: int, *, sobel: bool = False):
        super().__init__()
        self.backbone = StagedSharedMixerNet(channels, repeats, expansion, sobel=sobel)
        self.prototype = nn.Parameter(torch.randn(10, channels[-1]) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone.sobel is not None:
            x = torch.cat([x, self.backbone.sobel(x)], dim=1)
        for i, (proj, block) in enumerate(zip(self.backbone.proj, self.backbone.blocks)):
            x = F.silu(proj(x))
            reps = self.backbone.repeats[min(i, len(self.backbone.repeats) - 1)]
            for _ in range(reps):
                x = block(x)
        z = F.normalize(x.mean((2, 3)), dim=1)
        p = F.normalize(self.prototype, dim=1)
        return z @ p.T * 12.0


class EarlyExitSharedNet(nn.Module):
    def __init__(self, channels: int, repeats: int, expansion: int):
        super().__init__()
        self.stem = nn.Conv2d(3, channels, 3, padding=1)
        self.block = SharedBlock(channels, expansion)
        self.repeats = repeats
        self.exit_head = nn.Linear(channels, 10)
        self.final_head = nn.Linear(channels, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.stem(x))
        early = self.exit_head(x.mean((2, 3)))
        for _ in range(self.repeats):
            x = self.block(x)
        final = self.final_head(x.mean((2, 3)))
        return 0.35 * early + 0.65 * final


class StagedEarlyExitSharedNet(nn.Module):
    def __init__(self, channels: tuple[int, ...], repeats: tuple[int, ...], expansion: int):
        super().__init__()
        self.backbone = StagedSharedMixerNet(channels, repeats, expansion)
        self.early_head = nn.Linear(channels[0], 10)
        self.final_head = nn.Linear(channels[-1], 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        early = None
        for i, (proj, block) in enumerate(zip(self.backbone.proj, self.backbone.blocks)):
            x = F.silu(proj(x))
            reps = self.backbone.repeats[min(i, len(self.backbone.repeats) - 1)]
            for _ in range(reps):
                x = block(x)
            if i == 0:
                early = self.early_head(x.mean((2, 3)))
        final = self.final_head(x.mean((2, 3)))
        return 0.35 * early + 0.65 * final


def build_model(proposal: Proposal) -> nn.Module:
    p = proposal.normalized()
    channels = p.channel_schedule()
    repeats = p.repeat_schedule()
    if len(channels) > 1:
        if p.family == "shared_mixer":
            return StagedSharedMixerNet(channels, repeats, p.expansion)
        if p.family == "ghost_mixer":
            return StagedGhostMixerNet(channels, repeats, p.expansion)
        if p.family == "sobel_shared":
            return StagedSharedMixerNet(channels, repeats, p.expansion, sobel=True)
        if p.family == "proto_head":
            return StagedProtoHeadNet(channels, repeats, p.expansion)
        if p.family == "early_exit_shared":
            return StagedEarlyExitSharedNet(channels, repeats, p.expansion)
    if p.family == "shared_mixer":
        return SharedMixerNet(p.channels, p.repeats, p.expansion)
    if p.family == "ghost_mixer":
        return GhostMixerNet(p.channels, p.repeats, p.expansion)
    if p.family == "sobel_shared":
        return SobelSharedNet(p.channels, p.repeats, p.expansion)
    if p.family == "proto_head":
        return ProtoHeadNet(p.channels, p.repeats, p.expansion)
    if p.family == "early_exit_shared":
        return EarlyExitSharedNet(p.channels, p.repeats, p.expansion)
    raise ValueError(f"unknown family: {p.family}")


def model_bytes(model: nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters())


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def codex_proposals(args: argparse.Namespace) -> list[Proposal]:
    prior = ""
    if args.prior_summary:
        prior_path = Path(args.prior_summary)
        if prior_path.exists():
            prior = prior_path.read_text()[:12_000]
    prompt = {
        "task": "Propose small hyperparameter and architecture tweaks for CIFAR-10 tiny model algorithms. Do not propose compression/decompression, packing, lookup tables, test-set tricks, tinygrad, STOKE, or kernel rewrites.",
        "allowed_families": list(FAMILIES),
        "fields": ["name", "family", "channels", "repeats", "expansion", "lr", "weight_decay", "label_smoothing", "hypothesis"],
        "constraints": {
            "parameter_storage_goal": "below 64 KiB fp32 if possible",
            "evaluation": "local CIFAR-10 train split validation only; no public test-set selection",
            "novelty_axis": "algorithm/architecture/training/inference idea, not byte-container optimization",
            "learning_rate_range": "0.0005 to 0.01",
            "small_tweak_bias": "mutate the previous best shared mixer ideas before inventing unrelated families",
        },
        "prior_results": prior,
        "return": f"JSON array of exactly {args.proposals} objects, no markdown",
    }
    cmd = [
        "codex",
        "--model",
        args.codex_model,
        "--sandbox",
        "read-only",
        "-a",
        "never",
        "exec",
        "--ephemeral",
        "--ignore-rules",
        "--ignore-user-config",
        "--color",
        "never",
        "-c",
        f'model_reasoning_effort="{args.codex_reasoning}"',
        json.dumps(prompt),
    ]
    proc = subprocess.run(cmd, cwd=Path.cwd(), text=True, capture_output=True, timeout=args.codex_timeout, check=False)
    raw = proc.stdout.strip()
    (Path(args.out) / "codex_stdout.txt").write_text(raw)
    (Path(args.out) / "codex_stderr.txt").write_text(proc.stderr)
    if proc.returncode != 0:
        return []
    matches = re.findall(r"\[[\s\S]*\]", raw)
    if not matches:
        return []
    try:
        payload = json.loads(matches[-1])
    except json.JSONDecodeError:
        return []
    proposals = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        proposals.append(
            Proposal(
                name=str(item.get("name", "candidate")),
                family=str(item.get("family", "shared_mixer")),
                channels=int(_coerce_number(item.get("channels", 12), 12)),
                repeats=int(_coerce_number(item.get("repeats", 2), 2)),
                expansion=max(1, int(round(_coerce_number(item.get("expansion", 1), 1)))),
                lr=_coerce_number(item.get("lr", 2.0e-3), 2.0e-3),
                weight_decay=_coerce_number(item.get("weight_decay", 2.0e-4), 2.0e-4),
                label_smoothing=_coerce_number(item.get("label_smoothing", 0.0), 0.0),
                hypothesis=str(item.get("hypothesis", "")),
                raw=item,
            ).normalized()
        )
    return proposals


def fallback_proposals() -> list[Proposal]:
    return [
        Proposal("shared_recurrent_12x2", "shared_mixer", 12, 2, 1, hypothesis="Weight-shared blocks buy depth without parameter growth.", source="fallback"),
        Proposal("ghost_dw_16x2", "ghost_mixer", 16, 2, 1, hypothesis="Cheap generated channels improve representation per parameter.", source="fallback"),
        Proposal("sobel_shared_12x2", "sobel_shared", 12, 2, 1, hypothesis="Fixed edge features reduce learned stem burden.", source="fallback"),
        Proposal("proto_head_16x3", "proto_head", 16, 3, 1, hypothesis="Cosine prototype head may classify with fewer head parameters.", source="fallback"),
        Proposal("early_exit_12x2", "early_exit_shared", 12, 2, 1, hypothesis="Early/final head blending stabilizes tiny shared models.", source="fallback"),
    ]


def loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader]:
    tfm_train = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor()])
    tfm_val = transforms.ToTensor()
    train_ds = CIFAR10(root=str(args.data), train=True, download=args.download, transform=tfm_train)
    val_ds = CIFAR10(root=str(args.data), train=True, download=False, transform=tfm_val)
    gen = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(train_ds), generator=gen).tolist()
    val_idx = perm[: args.val_subset]
    train_idx = perm[args.val_subset : args.val_subset + args.train_subset]
    return (
        DataLoader(Subset(train_ds, train_idx), batch_size=args.batch_size, shuffle=True, num_workers=0),
        DataLoader(Subset(val_ds, val_idx), batch_size=args.batch_size, shuffle=False, num_workers=0),
    )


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


def train_one(proposal: Proposal, args: argparse.Namespace, train_loader: DataLoader, val_loader: DataLoader, device: torch.device) -> dict[str, Any]:
    p = proposal.normalized()
    model = build_model(p).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=p.lr, weight_decay=p.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1), eta_min=max(p.lr * 0.05, 1.0e-5))
    best = {"val_accuracy": 0.0, "epoch": 0}
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        batches = 0
        for x, y in train_loader:
            x = x.to(device) - 0.5
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y, label_smoothing=p.label_smoothing)
            loss.backward()
            opt.step()
            running += float(loss.item())
            batches += 1
        acc = evaluate(model, val_loader, device)
        sched.step()
        if acc > best["val_accuracy"]:
            best = {"val_accuracy": acc, "epoch": epoch}
        yield {
            "name": p.name,
            "family": p.family,
            "channels": p.channels,
            "repeats": p.repeats,
            "expansion": p.expansion,
            "epoch": epoch,
            "train_loss": running / max(batches, 1),
            "val_accuracy": acc,
            "best_val_accuracy": best["val_accuracy"],
            "best_epoch": best["epoch"],
            "param_bytes_fp32": model_bytes(model),
            "param_kib_fp32": model_bytes(model) / 1024.0,
            "device": str(device),
            "seconds": time.perf_counter() - started,
            "source": p.source,
            "label_smoothing": p.label_smoothing,
            "hypothesis": p.hypothesis,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--proposals", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--train-subset", type=int, default=10000)
    ap.add_argument("--val-subset", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--codex-model", default="gpt-5.5")
    ap.add_argument("--codex-reasoning", default="xhigh")
    ap.add_argument("--codex-timeout", type=int, default=180)
    ap.add_argument("--prior-summary", default="")
    ap.add_argument("--no-codex", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2, sort_keys=True))
    proposals = [] if args.no_codex else codex_proposals(args)
    proposals = proposals[: args.proposals] or fallback_proposals()[: args.proposals]
    (args.out / "proposals.json").write_text(json.dumps([p.__dict__ for p in proposals], indent=2, sort_keys=True))

    device = choose_device(args.device)
    train_loader, val_loader = loaders(args)
    rows = []
    with (args.out / "results.jsonl").open("w") as fh:
        for proposal in proposals:
            for row in train_one(proposal, args, train_loader, val_loader, device):
                fh.write(json.dumps(row, sort_keys=True) + "\n")
                fh.flush()
                rows.append(row)
                print(json.dumps(row, sort_keys=True), flush=True)
    final = {}
    for row in rows:
        current = final.get(row["name"])
        if current is None or row["best_val_accuracy"] > current["best_val_accuracy"]:
            final[row["name"]] = row
    ranked = sorted(final.values(), key=lambda r: (-r["best_val_accuracy"], r["param_bytes_fp32"]))
    smallest_reasonable = sorted([r for r in final.values() if r["best_val_accuracy"] >= 0.20], key=lambda r: (r["param_bytes_fp32"], -r["best_val_accuracy"]))
    summary = {
        "ranked_by_accuracy": ranked,
        "smallest_val_acc_ge_0_20": smallest_reasonable[0] if smallest_reasonable else None,
        "note": "Train-split proxy only. No CIFAR public test set, no compression/decompression, no tinygrad.",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
