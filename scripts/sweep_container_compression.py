"""Sweep tar.zst container choices for an existing CIFAR artifact."""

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


EPOCH = 946684800


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_artifact(artifact: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xf", str(artifact), "-C", str(dst)], check=True)


def prepare(src: Path, dst: Path, *, drop_run: bool, strip_manifest_name: bool, drop_manifest: bool) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    if drop_run:
        (dst / "run.sh").unlink(missing_ok=True)
    if drop_manifest:
        (dst / "manifest.json").unlink(missing_ok=True)
    elif strip_manifest_name:
        manifest_path = dst / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest.pop("name", None)
        manifest_path.write_text(json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n")
    for p in dst.rglob("*"):
        os.utime(p, (EPOCH, EPOCH))
    os.utime(dst, (EPOCH, EPOCH))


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
    ap.add_argument("artifact", type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("experiments/strict_compression"))
    ap.add_argument("--levels", type=int, nargs="+", default=[3, 9, 19, 22])
    ap.add_argument("--drop-manifest-variants", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        extracted = root / "extracted"
        extract_artifact(args.artifact, extracted)
        drop_manifest_options = [False, True] if args.drop_manifest_variants else [False]
        for drop_run in [False, True]:
            for strip_manifest_name in [False, True]:
                for drop_manifest in drop_manifest_options:
                    if drop_manifest and strip_manifest_name:
                        continue
                    work = root / f"work-r{int(drop_run)}-m{int(strip_manifest_name)}-d{int(drop_manifest)}"
                    prepare(
                        extracted,
                        work,
                        drop_run=drop_run,
                        strip_manifest_name=strip_manifest_name,
                        drop_manifest=drop_manifest,
                    )
                    for level in args.levels:
                        name = f"tiniest-log6-zstd{level}"
                        if drop_run:
                            name += "-no-run"
                        if strip_manifest_name:
                            name += "-manifest-min"
                        if drop_manifest:
                            name += "-no-manifest"
                        tar_path = args.out_dir / f"{name}.tar.zst"
                        nbytes = tar_zstd(work, tar_path, level)
                        rows.append(
                            {
                                "artifact": str(tar_path),
                                "artifact_bytes": nbytes,
                                "sha256": sha256(tar_path),
                                "zstd_level": level,
                                "drop_run": drop_run,
                                "strip_manifest_name": strip_manifest_name,
                                "drop_manifest": drop_manifest,
                            }
                        )
    rows.sort(key=lambda x: x["artifact_bytes"])
    (args.out_dir / "container_sweep.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    for row in rows:
        print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
