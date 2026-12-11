"""Single-look test evaluation of the frozen v2 artifacts (docs/PROTOCOL_V2.md).

Refuses to run twice: it writes a start marker before loading any test image.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_cifar10_1 import load_cifar10_1  # noqa: E402

from cifar_kb.eval import artifact_dir, load_artifact_model  # noqa: E402
from cifar_kb.model import Tiniest  # noqa: E402
from cifar_kb.pack import ROOT, WEIGHTS_SHA256, WEIGHTS_URL, fetch, load_checkpoint, sha256  # noqa: E402

BAR = 0.94


def wilson(k: int, n: int, z: float) -> list[float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def upper_tail(k: int, n: int, p: float) -> float:
    """Exact P(X >= k) for X ~ Binomial(n, p)."""
    logs = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * math.log(p) + (n - j) * math.log1p(-p) for j in range(k, n + 1)]
    m = max(logs)
    return math.exp(m) * sum(math.exp(x - m) for x in logs)


def summarize(k: int, n: int) -> dict:
    return {
        "correct": k,
        "total": n,
        "accuracy": k / n,
        "wilson95": wilson(k, n, 1.959964),
        "wilson97_5": wilson(k, n, 2.241403),
        "one_sided_p_vs_94": upper_tail(k, n, BAR),
    }


@torch.no_grad()
def count(model, ds, device: str) -> int:
    model = model.to(device).eval()
    correct = 0
    for x, y in DataLoader(ds, batch_size=500, shuffle=False):
        correct += int((model(x.to(device) - 0.5).argmax(1).cpu() == y).sum())
    return correct


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", type=Path, default=ROOT / "artifacts" / "v2" / "FROZEN.json")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "v2_final_eval.json")
    args = ap.parse_args()

    marker = args.out.with_suffix(".started")
    if args.out.exists() or marker.exists():
        raise SystemExit(f"{args.out} or its start marker exists: protocol v2 allows one test look")
    frozen = json.loads(args.frozen.read_text())
    for entry in frozen["artifacts"]:
        got = sha256(ROOT / entry["artifact"])
        if got != entry["sha256"]:
            raise SystemExit(f"{entry['artifact']} sha256 {got} does not match FROZEN.json")
    marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")

    test = CIFAR10(root=str(args.data), train=False, download=False, transform=transforms.ToTensor())
    c101 = load_cifar10_1(args.data / "cifar10.1", download=True)
    out = {"frozen": frozen, "results": {}}
    for entry in frozen["artifacts"]:
        with artifact_dir(ROOT / entry["artifact"]) as root:
            model = load_artifact_model(root)
            k_cpu = count(model, test, "cpu")
            k_mps = count(model, test, "mps") if torch.backends.mps.is_available() else None
            k_101 = count(model, c101, "cpu")
        out["results"][entry["id"]] = {
            "artifact_bytes": entry["artifact_bytes"],
            "cifar10_test_cpu": summarize(k_cpu, len(test)),
            "cifar10_test_mps_correct": k_mps,
            "cifar10_1_cpu": summarize(k_101, len(c101)),
        }
        print(json.dumps({entry["id"]: out["results"][entry["id"]]}), flush=True)

    path = ROOT / ".cache" / "tiniest.pt"
    fetch(WEIGHTS_URL, path, WEIGHTS_SHA256)
    state = load_checkpoint(path)
    teacher = Tiniest()
    teacher.load_state_dict({k: state[k] for k in teacher.state_dict()})
    out["results"]["float_teacher"] = {
        "cifar10_test_cpu": summarize(count(teacher, test, "cpu"), len(test)),
        "cifar10_1_cpu": summarize(count(teacher, c101, "cpu"), len(c101)),
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["results"]["float_teacher"]), flush=True)


if __name__ == "__main__":
    main()
