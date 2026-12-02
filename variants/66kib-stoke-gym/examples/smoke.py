"""Smoke run for the STOKE/CIFAR Gymnasium prototype.

Usage:
  uv run --extra test python examples/smoke.py
"""

from __future__ import annotations

from pathlib import Path

from stoke_cifar_gym import StokeCifarMicrokernelEnv
from stoke_cifar_gym.runner import default_runner_for_scratch


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    runner = default_runner_for_scratch(ROOT)
    smoke = runner.smoke_check(timeout=30)
    print("STOKE Docker smoke:", smoke)

    env = StokeCifarMicrokernelEnv(stoke_runner=runner, max_steps=3)
    obs, info = env.reset(seed=0)
    print("reset obs:", obs.tolist())
    print("reset info:", {k: info[k] for k in ["program_id", "kernel_family", "artifact_bytes", "accuracy_proxy"]})

    for action in range(env.action_space.n):
        obs, reward, terminated, truncated, info = env.step(action)
        print(
            "step",
            action,
            {
                "program_id": info["program_id"],
                "reward": round(reward, 3),
                "terminated": terminated,
                "truncated": truncated,
                "best": info["best_program_id"],
            },
        )


if __name__ == "__main__":
    main()
