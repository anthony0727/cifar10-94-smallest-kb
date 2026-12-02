import os

import numpy as np

from stoke_cifar_gym import StokeCifarMicrokernelEnv
from stoke_cifar_gym.programs import initial_program, candidate_programs
from stoke_cifar_gym.runner import StokeDockerRunner


class FakeRunner:
    def __init__(self):
        self.calls = []

    def evaluate(self, program):
        self.calls.append(program.program_id)
        # Deterministic stand-in for a real STOKE/testcase evaluation.
        return {
            "correctness_error": program.correctness_error,
            "artifact_bytes": program.artifact_bytes,
            "latency_cycles": program.latency_cycles,
            "accuracy_proxy": program.accuracy_proxy,
            "stoke_invoked": False,
        }


def test_initial_program_is_xnor_popcount_not_original_cifar_cnn():
    program = initial_program()

    assert program.program_id == "xnor_popcount_binary_linear"
    assert "XNOR" in program.kernel_family
    assert program.artifact_bytes < 4096
    assert "original CIFAR CNN" not in program.rationale


def test_env_reset_reports_initial_program_metrics():
    env = StokeCifarMicrokernelEnv(stoke_runner=FakeRunner())

    obs, info = env.reset(seed=7)

    assert env.observation_space.contains(obs)
    assert info["program_id"] == "xnor_popcount_binary_linear"
    assert info["artifact_bytes"] == initial_program().artifact_bytes
    assert info["kernel_family"] == "XNOR-popcount binary dot product"
    np.testing.assert_allclose(obs[0], initial_program().accuracy_proxy, rtol=0, atol=1e-6)


def test_env_step_scores_program_candidates_and_tracks_best():
    runner = FakeRunner()
    env = StokeCifarMicrokernelEnv(stoke_runner=runner, max_steps=3)
    env.reset(seed=0)

    obs, reward, terminated, truncated, info = env.step(1)

    assert env.observation_space.contains(obs)
    assert not terminated
    assert not truncated
    assert info["program_id"] == candidate_programs()[1].program_id
    assert info["best_program_id"] in {candidate_programs()[0].program_id, candidate_programs()[1].program_id}
    assert isinstance(reward, float)
    assert runner.calls[-1] == candidate_programs()[1].program_id


def test_runner_builds_docker_command_without_leaking_client_config_into_container():
    runner = StokeDockerRunner(
        docker_config="/tmp/empty-docker-config",
        image="stoke-cifar-gym:search",
        platform="linux/amd64",
    )

    command = runner.build_command(["/home/stoke/stoke/bin/stoke", "--help"])

    assert command[:5] == ["docker", "run", "--rm", "--platform", "linux/amd64"]
    assert "-e" not in command
    assert "DOCKER_CONFIG=/tmp/empty-docker-config" not in command
    assert "stoke-cifar-gym:search" in command
    assert command[-2:] == ["/home/stoke/stoke/bin/stoke", "--help"]
