"""Download, quantize, and pack the public Tiniest CIFAR-10 checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
MODEL_SOURCE = ROOT / "cifar_kb" / "model.py"
WEIGHTS_URL = "https://huggingface.co/ego-thales/tiniest/resolve/main/tiniest.pt"
WEIGHTS_SHA256 = "1a5c6eed155922eac8df2511573408c23421cf8be8726070398f652e48d71e98"
EPOCH = 946684800
SCALE_DTYPES = {
    "float16": np.float16,
    "float32": np.float32,
    "log8": np.uint8,
    "log7": np.uint8,
    "log6": np.uint8,
    "log5": np.uint8,
    "log4": np.uint8,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, path: Path, expected_sha256: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        got = sha256(path)
        if got == expected_sha256:
            return
        raise RuntimeError(f"{path} sha256 mismatch: {got}")

    tmp = path.with_suffix(path.suffix + ".tmp")
    with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f)
    got = sha256(tmp)
    if got != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{url} sha256 mismatch: {got}")
    tmp.replace(path)


def tensor_bytes(t: torch.Tensor, dtype: np.dtype) -> bytes:
    return np.ascontiguousarray(t.numpy()).astype(dtype).tobytes()


def quantize(t: torch.Tensor, bits: int, per_channel: bool) -> tuple[torch.Tensor, torch.Tensor]:
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    if per_channel and t.ndim >= 2:
        flat = t.reshape(t.shape[0], -1)
        scale = flat.abs().amax(dim=1).clamp_min(1e-12) / qmax
        q = torch.round(flat / scale[:, None]).clamp(qmin, qmax).reshape_as(t)
        return q, scale
    scale = t.abs().amax().clamp_min(1e-12).reshape(1) / qmax
    q = torch.round(t / scale[0]).clamp(qmin, qmax)
    return q, scale


def pack_signed(q: torch.Tensor, bits: int) -> bytes:
    vals = np.ascontiguousarray(q.to(torch.int16).numpy().reshape(-1))
    codes = (vals & ((1 << bits) - 1)).astype(np.uint16)
    return pack_unsigned_codes(codes, bits)


def pack_unsigned_codes(codes: np.ndarray, bits: int) -> bytes:
    codes = np.ascontiguousarray(codes.reshape(-1)).astype(np.uint16)
    out = bytearray((len(codes) * bits + 7) // 8)
    bit = 0
    for code in codes:
        j = bit >> 3
        off = bit & 7
        shifted = int(code) << off
        out[j] |= shifted & 0xFF
        if off + bits > 8:
            out[j + 1] |= (shifted >> 8) & 0xFF
        if off + bits > 16:
            out[j + 2] |= (shifted >> 16) & 0xFF
        bit += bits
    return bytes(out)


def is_kernel(name: str, t: torch.Tensor) -> bool:
    return name.endswith(".weight") and t.ndim >= 2


def load_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    return {k: v.detach().cpu().float() for k, v in state.items()}


def write_submission(
    state: dict[str, torch.Tensor],
    out: Path,
    *,
    weight_bits: int,
    rest_bits: int,
    kernel_scale: str = "per_channel",
    scale_dtype: str = "float32",
    model_source: Path = MODEL_SOURCE,
) -> None:
    if kernel_scale not in {"per_channel", "per_tensor"}:
        raise ValueError(f"unsupported kernel scale mode: {kernel_scale}")
    if scale_dtype not in SCALE_DTYPES:
        raise ValueError(f"unsupported scale dtype: {scale_dtype}")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    from cifar_kb.model import Tiniest

    weights = bytearray()
    scale_tensors: list[torch.Tensor] = []
    for name, template in Tiniest().state_dict().items():
        t = state[name]
        if tuple(t.shape) != tuple(template.shape):
            raise RuntimeError(f"shape mismatch for {name}: {tuple(t.shape)} != {tuple(template.shape)}")
        bits = weight_bits if is_kernel(name, t) else rest_bits
        q, scale = quantize(t, bits, per_channel=is_kernel(name, t) and kernel_scale == "per_channel")
        weights.extend(pack_signed(q, bits))
        scale_tensors.append(scale)

    manifest_extra = {}
    if scale_dtype.startswith("log"):
        scale_bits = int(scale_dtype[3:])
        scale_arr = np.concatenate([np.ascontiguousarray(s.numpy(), dtype=np.float32).reshape(-1) for s in scale_tensors])
        log_scale = np.log(scale_arr)
        log_min = float(log_scale.min())
        log_max = float(log_scale.max())
        qmax = (1 << scale_bits) - 1
        if log_max == log_min:
            codes = np.zeros_like(log_scale, dtype=np.uint8)
        else:
            codes = np.round((log_scale - log_min) / (log_max - log_min) * qmax).clip(0, qmax).astype(np.uint8)
        scales = bytearray()
        pos = 0
        for scale in scale_tensors:
            count = scale.numel()
            chunk = codes[pos : pos + count]
            scales.extend(chunk.tobytes() if scale_bits == 8 else pack_unsigned_codes(chunk, scale_bits))
            pos += count
        manifest_extra = {"scale_log_min": log_min, "scale_log_max": log_max}
    else:
        scales = bytearray()
        for scale in scale_tensors:
            scales.extend(tensor_bytes(scale, SCALE_DTYPES[scale_dtype]))

    shutil.copy2(model_source, out / "model.py")
    (out / "weights.bin").write_bytes(weights)
    (out / "scales.bin").write_bytes(scales)
    scale_tag = f"{scale_dtype}s" if scale_dtype.startswith("log") else ("f16s" if scale_dtype == "float16" else "f32s")
    scale_mode = "pc" if kernel_scale == "per_channel" else "pt"
    manifest = {
        "name": f"tiniest-{scale_mode}{weight_bits}w{rest_bits}r-{scale_tag}",
        "weight_bits": weight_bits,
        "rest_bits": rest_bits,
        "kernel_scale": kernel_scale,
        "scale_dtype": scale_dtype,
        **manifest_extra,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n")
    (out / "run.sh").write_text(
        "#!/usr/bin/env bash\n"
        'cd "$(dirname "$0")"\n'
        "python3 - <<'PY'\n"
        "from model import load_model\n"
        "print(type(load_model()).__name__)\n"
        "PY\n"
    )
    os.chmod(out / "run.sh", 0o755)
    for p in out.rglob("*"):
        os.utime(p, (EPOCH, EPOCH))
    os.utime(out, (EPOCH, EPOCH))


def tar_zstd(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted(src.rglob("*")) if p.is_file()]
    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "submission.tar"
        with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tar:
            for path in files:
                info = tar.gettarinfo(path, arcname=path.relative_to(src).as_posix())
                info.uid = info.gid = 0
                info.uname = info.gname = "root"
                info.mtime = EPOCH
                with path.open("rb") as f:
                    tar.addfile(info, f)
        subprocess.run(["zstd", "-q", "-f", str(tar_path), "-o", str(dst)], check=True)
    return dst.stat().st_size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache")
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "tiniest-int5")
    ap.add_argument("--tar", type=Path, default=ROOT / "build" / "tiniest-int5.tar.zst")
    ap.add_argument("--weight-bits", type=int, default=5)
    ap.add_argument("--rest-bits", type=int, default=5)
    ap.add_argument("--kernel-scale", choices=["per_channel", "per_tensor"], default="per_channel")
    ap.add_argument("--scale-dtype", choices=sorted(SCALE_DTYPES), default="float32")
    ap.add_argument("--model-source", type=Path, default=MODEL_SOURCE)
    args = ap.parse_args()

    weights = args.cache / "tiniest.pt"
    fetch(WEIGHTS_URL, weights, WEIGHTS_SHA256)
    state = load_checkpoint(weights)
    write_submission(
        state,
        args.out,
        weight_bits=args.weight_bits,
        rest_bits=args.rest_bits,
        kernel_scale=args.kernel_scale,
        scale_dtype=args.scale_dtype,
        model_source=args.model_source,
    )
    nbytes = tar_zstd(args.out, args.tar)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "tar": str(args.tar),
                "artifact_bytes": nbytes,
                "sha256": sha256(args.tar),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
