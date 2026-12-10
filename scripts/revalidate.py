"""Re-run the configuration choice without selecting on the reported images.

Protocol, fixed before any number below was computed:

Candidates are the configuration family of the published artifact: signed
5-bit kernels and 5-bit rest tensors, per-channel kernel scales, and a
log-quantized scale stream of 4, 5, 6, 7 or 8 bits. Artifact size grows with
the scale bits, so "smallest" means fewest scale bits.

A (primary). Split the 10,000 CIFAR-10 test images with a fixed permutation
   (torch seed 0) into a 5,000-image selection half and a 5,000-image report
   half. Choose the fewest scale bits whose selection-half accuracy is at
   least 94%. Report that choice once on the report half, with a Wilson 95%
   interval.

B (no test images). The checkpoint was trained on the CIFAR-10 training set,
   so training accuracy cannot be compared with 94%. Instead, allow the
   quantized model to lose at most 0.6 points of training accuracy relative to
   the float checkpoint (the model card's 94.6% minus the 94% bar), choose the
   fewest scale bits within that budget, and evaluate the choice once on the
   full test set.

Reference, not selection: the float checkpoint on CIFAR-10 test and on
CIFAR-10.1 v6, and each chosen configuration on CIFAR-10.1 v6.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import transforms
from torchvision.datasets import CIFAR10

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_cifar10_1 import load_cifar10_1  # noqa: E402
from search_mixed_bits import evaluate_state, quantized_state  # noqa: E402

from cifar_kb.model import Tiniest  # noqa: E402
from cifar_kb.pack import ROOT, WEIGHTS_SHA256, WEIGHTS_URL, fetch, load_checkpoint  # noqa: E402

SCALE_BITS = [4, 5, 6, 7, 8]
BAR = 0.94
TRAIN_DROP_BUDGET = 0.946 - BAR


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def acc(state, ds, device, bs) -> tuple[int, int]:
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    a = evaluate_state(state, loader, device)
    n = len(ds)
    return round(a * n), n


def row(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"correct": k, "total": n, "accuracy": k / n, "wilson95": [lo, hi]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=500)
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "revalidation.json")
    args = ap.parse_args()
    device = torch.device(args.device)

    weights = args.cache / "tiniest.pt"
    fetch(WEIGHTS_URL, weights, WEIGHTS_SHA256)
    float_state = load_checkpoint(weights)
    float_state = {k: float_state[k] for k in Tiniest().state_dict()}

    tf = transforms.ToTensor()
    test = CIFAR10(root=str(args.data), train=False, download=True, transform=tf)
    train = CIFAR10(root=str(args.data), train=True, download=True, transform=tf)
    c101 = load_cifar10_1(args.data / "cifar10.1", download=True)

    perm = torch.randperm(len(test), generator=torch.Generator().manual_seed(0)).tolist()
    select_half, report_half = Subset(test, perm[:5000]), Subset(test, perm[5000:])

    states = {b: quantized_state(float_state, {}, default_weight_bits=5, default_rest_bits=5, scale_bits=b)[0] for b in SCALE_BITS}
    ev = lambda s, d: acc(s, d, device, args.batch_size)  # noqa: E731

    out: dict = {"device": str(device), "protocol": __doc__}

    # A: select on one half only.
    sel = {b: row(*ev(states[b], select_half)) for b in SCALE_BITS}
    out["A_selection_half"] = sel
    a_choice = next((b for b in SCALE_BITS if sel[b]["accuracy"] >= BAR), None)
    out["A_choice_scale_bits"] = a_choice
    if a_choice is not None:
        out["A_report_half"] = row(*ev(states[a_choice], report_half))

    # B: select on training images only.
    float_train = ev(float_state, train)
    train_rows = {b: row(*ev(states[b], train)) for b in SCALE_BITS}
    out["B_float_train"] = row(*float_train)
    out["B_train"] = train_rows
    f_acc = float_train[0] / float_train[1]
    b_choice = next((b for b in SCALE_BITS if f_acc - train_rows[b]["accuracy"] <= TRAIN_DROP_BUDGET), None)
    out["B_choice_scale_bits"] = b_choice
    if b_choice is not None:
        out["B_full_test"] = row(*ev(states[b_choice], test))

    # References.
    out["float_full_test"] = row(*ev(float_state, test))
    out["float_report_half"] = row(*ev(float_state, report_half))
    out["float_cifar10_1"] = row(*ev(float_state, c101))
    for b in sorted({x for x in (a_choice, b_choice, 6) if x is not None}):
        out[f"log{b}_cifar10_1"] = row(*ev(states[b], c101))
    out["log6_full_test_reproduction"] = row(*ev(states[6], test))

    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "protocol"}, indent=2))


if __name__ == "__main__":
    main()
