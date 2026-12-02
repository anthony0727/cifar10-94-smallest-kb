"""Docker runner for the official STOKE image."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .programs import ProgramSpec


@dataclass(frozen=True)
class StokeDockerRunner:
    """Small wrapper around `stanfordpl/stoke:latest`.

    The real STOKE search remains inside Docker because native macOS/arm64 build
    is not a pragmatic path for this old x86-64 research prototype.
    """

    docker_config: str | None = None
    image: str = "stoke-cifar-gym:search"
    platform: str = "linux/amd64"
    workdir: str = "/home/stoke/stoke"

    def build_command(self, stoke_args: Sequence[str]) -> list[str]:
        cmd = ["docker", "run", "--rm", "--platform", self.platform]
        cmd += ["-w", self.workdir, self.image]
        cmd += list(stoke_args)
        return cmd

    def docker_client_env(self) -> dict[str, str]:
        """Return host-side Docker CLI environment.

        `DOCKER_CONFIG` is a Docker client setting, not a variable the STOKE
        container needs.  Keeping it in the host subprocess environment avoids
        leaking host paths into the container command line.
        """

        env = os.environ.copy()
        docker_config = self.docker_config or env.get("DOCKER_CONFIG", "")
        if docker_config:
            env["DOCKER_CONFIG"] = docker_config
        return env

    def run(self, stoke_args: Sequence[str], timeout: int = 30) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            self.build_command(stoke_args),
            check=False,
            timeout=timeout,
            text=True,
            capture_output=True,
            env=self.docker_client_env(),
        )

    def smoke_check(self, timeout: int = 30) -> dict[str, object]:
        proc = self.run(["/home/stoke/stoke/bin/stoke", "--help"], timeout=timeout)
        return {
            "ok": proc.returncode == 0 and "Usage: stoke" in proc.stdout,
            "returncode": proc.returncode,
            "stdout_head": "\n".join(proc.stdout.splitlines()[:8]),
            "stderr_head": "\n".join(proc.stderr.splitlines()[:8]),
        }

    def evaluate(self, program: ProgramSpec) -> dict[str, object]:
        """Return current proxy metrics for `program`.

        A production version would materialize `program.asm_seed`, run STOKE
        optimize/synthesize with generated testcases, then execute the resulting
        microkernel against a CIFAR calibration harness.  Keeping this method
        side-effect-free makes the Gymnasium prototype fast and testable.
        """

        return {
            "correctness_error": program.correctness_error,
            "artifact_bytes": program.artifact_bytes,
            "latency_cycles": program.latency_cycles,
            "accuracy_proxy": program.accuracy_proxy,
            "stoke_invoked": False,
        }


def default_runner_for_scratch(root: str | os.PathLike[str]) -> StokeDockerRunner:
    """Create the runner using the scratch-local empty Docker config."""

    docker_config = Path(root) / ".docker-empty"
    return StokeDockerRunner(docker_config=str(docker_config))
