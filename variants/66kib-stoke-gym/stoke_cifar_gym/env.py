"""Gymnasium environment for STOKE-style CIFAR microkernel search."""

from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover - dependency error is explicit
    raise RuntimeError("Install with `uv sync --extra test` or `uv run ...` first") from exc

from .programs import ProgramSpec, candidate_programs, initial_program
from .runner import StokeDockerRunner


class StokeCifarMicrokernelEnv(gym.Env):
    """Tiny Gymnasium wrapper around STOKE-searchable inference seeds.

    Observation: `[accuracy_proxy, normalized_bytes, normalized_latency,
    correctness_error]`.

    Action: choose one candidate program/search seed.  Later versions should map
    actions to actual STOKE mutations/config knobs; this first version keeps the
    action space stable while the Docker/STOKE bridge is verified.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        stoke_runner: StokeDockerRunner | object | None = None,
        *,
        target_accuracy: float = 0.94,
        byte_budget: int = 16_384,
        max_steps: int = 8,
        byte_scale: int = 8_000_000,
        latency_scale: float = 3_000.0,
    ) -> None:
        super().__init__()
        self.programs = candidate_programs()
        self.action_space = spaces.Discrete(len(self.programs))
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.stoke_runner = stoke_runner or StokeDockerRunner()
        self.target_accuracy = target_accuracy
        self.byte_budget = byte_budget
        self.max_steps = max_steps
        self.byte_scale = byte_scale
        self.latency_scale = latency_scale
        self.steps = 0
        self.best_program: ProgramSpec | None = None
        self.best_reward = float("-inf")
        self.last_info: dict[str, object] = {}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.steps = 0
        self.best_program = None
        self.best_reward = float("-inf")
        obs, reward, info = self._evaluate(initial_program())
        self.best_program = initial_program()
        self.best_reward = reward
        self.last_info = info
        return obs, info

    def step(self, action: int):
        program = self.programs[int(action)]
        self.steps += 1
        obs, reward, info = self._evaluate(program)
        if reward > self.best_reward:
            self.best_reward = reward
            self.best_program = program
        info["best_program_id"] = self.best_program.program_id if self.best_program else program.program_id
        info["best_reward"] = self.best_reward
        self.last_info = info
        terminated = bool(
            info["accuracy_proxy"] >= self.target_accuracy
            and info["artifact_bytes"] <= self.byte_budget
            and info["correctness_error"] <= 0.0
        )
        truncated = self.steps >= self.max_steps and not terminated
        return obs, float(reward), terminated, truncated, info

    def render(self):
        if not self.last_info:
            return "StokeCifarMicrokernelEnv(uninitialized)"
        return (
            f"program={self.last_info['program_id']} "
            f"acc_proxy={self.last_info['accuracy_proxy']:.3f} "
            f"bytes={self.last_info['artifact_bytes']} "
            f"latency={self.last_info['latency_cycles']}"
        )

    def _evaluate(self, program: ProgramSpec):
        metrics = self.stoke_runner.evaluate(program)
        obs = np.array(
            [
                float(metrics["accuracy_proxy"]),
                min(float(metrics["artifact_bytes"]) / float(self.byte_scale), 1.0),
                min(float(metrics["latency_cycles"]) / float(self.latency_scale), 1.0),
                min(float(metrics["correctness_error"]), 1.0),
            ],
            dtype=np.float32,
        )
        reward = self._reward(metrics)
        info = {
            "program_id": program.program_id,
            "kernel_family": program.kernel_family,
            "rationale": program.rationale,
            "artifact_bytes": int(metrics["artifact_bytes"]),
            "latency_cycles": float(metrics["latency_cycles"]),
            "accuracy_proxy": float(metrics["accuracy_proxy"]),
            "correctness_error": float(metrics["correctness_error"]),
            "stoke_invoked": bool(metrics.get("stoke_invoked", False)),
        }
        return obs, reward, info

    @staticmethod
    def _reward(metrics: dict[str, object]) -> float:
        accuracy = float(metrics["accuracy_proxy"])
        artifact_bytes = float(metrics["artifact_bytes"])
        latency = float(metrics["latency_cycles"])
        correctness_error = float(metrics["correctness_error"])
        return (1000.0 * accuracy) - (0.015 * artifact_bytes) - (0.05 * latency) - (500.0 * correctness_error)
