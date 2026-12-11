"""Build a golf-loader artifact (tar + zstd -22, no manifest) from a float state dict.

Used by protocol v2 (docs/PROTOCOL_V2.md). Applied to the float checkpoint with
5-bit kernels and rest tensors, it must reproduce the published 61,861-byte
artifact byte for byte.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qat_kd import fake_quant  # noqa: E402
from sweep_container_compression import tar_zstd  # noqa: E402

from cifar_kb.eval import load_artifact_model  # noqa: E402
from cifar_kb.model import Tiniest  # noqa: E402
from cifar_kb.pack import ROOT, WEIGHTS_SHA256, WEIGHTS_URL, fetch, load_checkpoint, sha256, write_submission  # noqa: E402

GOLF = ROOT / "cifar_kb" / "artifact_model_golf.py"


def golf_source(log_min: float, log_max: float, kernel_bits: int, rest_bits: int) -> str:
    src = GOLF.read_text()
    src = re.sub(r"^A = .*$", f"A = {log_min!r}", src, count=1, flags=re.M)
    src = re.sub(r"^D = \(.*$", f"D = ({log_max!r} - A) / 63", src, count=1, flags=re.M)
    if (kernel_bits, rest_bits) != (5, 5):
        old1 = "        nb, sb = (c * 5 + 7) // 8, (sc * 6 + 7) // 8\n"
        new1 = (
            f'        b = {kernel_bits} if pc and k[-1] == "t" else {rest_bits}\n'
            "        nb, sb = (c * b + 7) // 8, (sc * 6 + 7) // 8\n"
        )
        old2 = "U(w[wp : wp + nb], 5, c)"
        if old1 not in src or old2 not in src:
            raise RuntimeError("golf loader template changed")
        src = src.replace(old1, new1).replace(old2, "U(w[wp : wp + nb], b, c)")
    return src


def build(state: dict[str, torch.Tensor], out_tar: Path, kernel_bits: int, rest_bits: int) -> dict:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "artifact"
        write_submission(state, root, weight_bits=kernel_bits, rest_bits=rest_bits, kernel_scale="per_channel", scale_dtype="log6", model_source=GOLF)
        manifest = json.loads((root / "manifest.json").read_text())
        (root / "manifest.json").unlink()
        (root / "model.py").write_text(golf_source(manifest["scale_log_min"], manifest["scale_log_max"], kernel_bits, rest_bits))
        nbytes = tar_zstd(root, out_tar, 22)

        check = Path(td) / "check"
        check.mkdir()
        subprocess.run(["tar", "-xf", str(out_tar), "-C", str(check)], check=True)
        loaded = load_artifact_model(check).state_dict()
    expected = fake_quant({k: state[k] for k in Tiniest().state_dict()}, kernel_bits, rest_bits, 6)
    if [tuple(v.shape) for v in loaded.values()] != [tuple(v.shape) for v in expected.values()]:
        raise RuntimeError("golf loader and Tiniest disagree on tensor order")
    diffs = [(a - b).abs() for a, b in zip(loaded.values(), expected.values())]
    return {
        "artifact": str(out_tar.relative_to(ROOT)),
        "artifact_bytes": nbytes,
        "sha256": sha256(out_tar),
        "kernel_bits": kernel_bits,
        "rest_bits": rest_bits,
        "scale_log_min": manifest["scale_log_min"],
        "scale_log_max": manifest["scale_log_max"],
        "max_abs_diff_vs_training_forward": float(max(d.max() for d in diffs)),
        "elements_differing_by_over_1e-6": int(sum(int((d > 1e-6).sum()) for d in diffs)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, help="Float state dict; default is the public checkpoint.")
    ap.add_argument("--kernel-bits", type=int, default=5)
    ap.add_argument("--rest-bits", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.state is None:
        path = ROOT / ".cache" / "tiniest.pt"
        fetch(WEIGHTS_URL, path, WEIGHTS_SHA256)
        state = load_checkpoint(path)
    else:
        state = {k: v.float() for k, v in torch.load(args.state, map_location="cpu", weights_only=True).items()}
    print(json.dumps(build(state, args.out.resolve(), args.kernel_bits, args.rest_bits), indent=2))


if __name__ == "__main__":
    main()
