"""Quantization-aware distillation of the Tiniest checkpoint (protocol v2).

Trains on CIFAR-10 training images only. Every forward pass uses the weights
that cifar_kb.pack.write_submission would write for the chosen bit widths;
gradients pass straight through the rounding. The float checkpoint is the
frozen teacher. See docs/PROTOCOL_V2.md.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.func import functional_call
from torchvision.datasets import CIFAR10

from cifar_kb.model import Tiniest
from cifar_kb.pack import ROOT, WEIGHTS_SHA256, WEIGHTS_URL, fetch, is_kernel, load_checkpoint


def fake_quant(params: dict[str, torch.Tensor], kernel_bits: int, rest_bits: int, scale_bits: int) -> dict[str, torch.Tensor]:
    """Mirror cifar_kb.pack: absmax scales, signed codes, one global log-scale grid."""
    entries = []
    for name, w in params.items():
        kernel = is_kernel(name, w)
        bits = kernel_bits if kernel else rest_bits
        qmax, qmin = (1 << (bits - 1)) - 1, -(1 << (bits - 1))
        wd = w.detach()
        if kernel:
            flat = wd.reshape(wd.shape[0], -1)
            s = flat.abs().amax(dim=1).clamp_min(1e-12) / qmax
            q = torch.round(flat / s[:, None]).clamp(qmin, qmax).reshape_as(wd)
        else:
            s = wd.abs().amax().clamp_min(1e-12).reshape(1) / qmax
            q = torch.round(wd / s[0]).clamp(qmin, qmax)
        entries.append((name, kernel, q, s))
    logs = torch.log(torch.cat([e[3] for e in entries]))
    lo, hi = logs.min(), logs.max()
    smax = (1 << scale_bits) - 1
    codes = torch.round((logs - lo) / (hi - lo) * smax).clamp(0, smax)
    restored = torch.exp(lo + codes * ((hi - lo) / smax))
    out, pos = {}, 0
    for name, kernel, q, s in entries:
        r = restored[pos : pos + s.numel()]
        pos += s.numel()
        w = params[name]
        deq = q * r.reshape((-1,) + (1,) * (w.ndim - 1)) if kernel else q * r[0]
        out[name] = deq + (w - w.detach())  # forward is exactly deq; gradient is identity
    return out


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random 32x32 crop from a 4-pixel zero pad, then random horizontal flip."""
    b = x.shape[0]
    padded = F.pad(x, (4, 4, 4, 4))
    iy = torch.randint(0, 9, (b,), generator=gen).to(x.device)
    ix = torch.randint(0, 9, (b,), generator=gen).to(x.device)
    ar = torch.arange(32, device=x.device)
    rows = (iy[:, None] + ar)[:, :, None]
    cols = (ix[:, None] + ar)[:, None, :]
    crop = padded[torch.arange(b, device=x.device)[:, None, None], :, rows, cols].permute(0, 3, 1, 2)
    flip = (torch.rand(b, generator=gen) < 0.5).to(x.device)[:, None, None, None]
    return torch.where(flip, crop.flip(3), crop)


@torch.no_grad()
def holdout_metrics(student, teacher, params, x_hold, y_hold, args) -> dict:
    qp = fake_quant(params, args.kernel_bits, args.rest_bits, args.scale_bits)
    s_correct = t_correct = agree = 0
    for i in range(0, x_hold.shape[0], 500):
        x = x_hold[i : i + 500]
        y = y_hold[i : i + 500]
        sp = functional_call(student, qp, (x,)).argmax(1)
        tp = teacher(x).argmax(1)
        s_correct += int((sp == y).sum())
        t_correct += int((tp == y).sum())
        agree += int((sp == tp).sum())
    n = x_hold.shape[0]
    return {"holdout_student_acc": s_correct / n, "holdout_teacher_acc": t_correct / n, "holdout_agreement": agree / n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel-bits", type=int, required=True)
    ap.add_argument("--rest-bits", type=int, default=5)
    ap.add_argument("--scale-bits", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=4.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout", type=int, default=5000)
    ap.add_argument("--max-steps", type=int, default=0, help="Smoke test only.")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2, sort_keys=True) + "\n")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    weights = args.cache / "tiniest.pt"
    fetch(WEIGHTS_URL, weights, WEIGHTS_SHA256)
    float_state = load_checkpoint(weights)
    teacher = Tiniest()
    teacher.load_state_dict({k: float_state[k] for k in teacher.state_dict()})
    teacher = teacher.to(device).eval().requires_grad_(False)
    student = Tiniest()
    student.load_state_dict({k: float_state[k] for k in student.state_dict()})
    student = student.to(device).train()

    train = CIFAR10(root=str(args.data), train=True, download=True)
    images = torch.from_numpy(train.data).permute(0, 3, 1, 2).contiguous()
    labels = torch.tensor(train.targets)
    perm = torch.randperm(len(labels), generator=torch.Generator().manual_seed(args.seed))
    hold_idx, fit_idx = perm[: args.holdout], perm[args.holdout :]
    x_fit = images[fit_idx].to(device)
    x_hold = images[hold_idx].to(device).float().div(255) - 0.5
    y_hold = labels[hold_idx].to(device)

    params = dict(student.named_parameters())
    opt = torch.optim.AdamW(params.values(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    steps_per_epoch = len(fit_idx) // args.batch_size
    total = steps_per_epoch * args.epochs

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        return args.lr * 0.5 * (1 + math.cos(math.pi * (step - args.warmup) / max(1, total - args.warmup)))

    gen = torch.Generator().manual_seed(args.seed + 1)
    log = (args.out / "log.jsonl").open("w")
    start = {"epoch": 0, "step": 0, **holdout_metrics(student, teacher, params, x_hold, y_hold, args)}
    log.write(json.dumps(start) + "\n")
    print(json.dumps(start), flush=True)

    step, t0, T = 0, time.perf_counter(), args.temperature
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(fit_idx), generator=gen)
        loss_sum = 0.0
        for i in range(steps_per_epoch):
            idx = order[i * args.batch_size : (i + 1) * args.batch_size].to(device)
            x = augment(x_fit[idx].float().div(255), gen) - 0.5
            with torch.no_grad():
                t_logits = teacher(x)
            s_logits = functional_call(student, fake_quant(params, args.kernel_bits, args.rest_bits, args.scale_bits), (x,))
            loss = F.kl_div(F.log_softmax(s_logits / T, 1), F.log_softmax(t_logits / T, 1), log_target=True, reduction="batchmean") * T * T
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), args.clip)
            opt.step()
            loss_sum += float(loss.detach())
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        row = {
            "epoch": epoch,
            "step": step,
            "train_kd_loss": loss_sum / max(1, i + 1),
            "seconds": round(time.perf_counter() - t0, 1),
            **holdout_metrics(student, teacher, params, x_hold, y_hold, args),
        }
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)
        if args.max_steps and step >= args.max_steps:
            break

    final = {k: v.detach().cpu() for k, v in student.state_dict().items()}
    torch.save(final, args.out / "student_final.pt")
    print(json.dumps({"saved": str(args.out / "student_final.pt")}), flush=True)


if __name__ == "__main__":
    main()
