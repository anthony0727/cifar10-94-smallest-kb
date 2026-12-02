"""Initial program choices for CIFAR-sized STOKE search.

This is deliberately *not* a full CIFAR CNN.  The first tractable STOKE target is
an inference microkernel whose artifact could become part of a compressed CIFAR
classifier: binary/ternary dot products and tiny quantized convolutions.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class ProgramSpec:
    """A candidate low-level inference artifact/search seed."""

    program_id: str
    kernel_family: str
    artifact_bytes: int
    latency_cycles: float
    accuracy_proxy: float
    correctness_error: float
    rationale: str
    asm_seed: str


_XNOR_ASM = """\
# Seed sketch: XNOR-popcount binary dot product.
# Real STOKE target should be extracted from a tiny C/asm microkernel.
# Inputs: packed activation bits, packed weight bits, length in machine words.
# Output: integer score proportional to matching bits.
xorq %rax, %rax
.Lloop:
  movq (%rdi), %r8
  xorq (%rsi), %r8
  notq %r8
  popcntq %r8, %r8
  addq %r8, %rax
  addq $8, %rdi
  addq $8, %rsi
  decq %rdx
  jnz .Lloop
retq
"""

_TERNARY_ASM = """\
# Seed sketch: ternary/int8 depthwise 3x3 accumulation.
# STOKE target: shrink address arithmetic and fuse clamp/scale operations.
movq $0, %rax
# ... extracted compiler output goes here ...
retq
"""

_REFERENCE_CNN_ASM = """\
# Reference bucket: original/high-accuracy CIFAR CNN artifact.
# This is a baseline action, not the preferred search seed.
retq
"""


@lru_cache(maxsize=1)
def candidate_programs() -> tuple[ProgramSpec, ...]:
    """Return ordered candidate seeds for the Gymnasium action space.

    The first item is the reset/default seed.  Numeric fields are proxy metrics
    used by the environment smoke test; real runs should replace them with
    measured STOKE/test-harness metrics.
    """

    return (
        ProgramSpec(
            program_id="xnor_popcount_binary_linear",
            kernel_family="XNOR-popcount binary dot product",
            artifact_bytes=1536,
            latency_cycles=120.0,
            accuracy_proxy=0.72,
            correctness_error=0.0,
            rationale=(
                "Start with a binary feature/dot-product microkernel because it "
                "lets STOKE search low-level algorithms that directly trade bits, "
                "latency, and task accuracy; it is intentionally much smaller "
                "than a large dense convolutional baseline."
            ),
            asm_seed=_XNOR_ASM,
        ),
        ProgramSpec(
            program_id="ternary_3x3_depthwise_pointwise",
            kernel_family="ternary/int8 3x3 depthwise-pointwise convolution",
            artifact_bytes=3072,
            latency_cycles=280.0,
            accuracy_proxy=0.78,
            correctness_error=0.02,
            rationale=(
                "A second-stage seed for a tiny CNN block after the binary-linear "
                "path works; STOKE can attack address arithmetic, accumulation, "
                "quantized scaling, and clamp/fusion."
            ),
            asm_seed=_TERNARY_ASM,
        ),
        ProgramSpec(
            program_id="reference_original_cifar_cnn",
            kernel_family="float/int8 original CIFAR CNN baseline",
            artifact_bytes=7_880_000,
            latency_cycles=2500.0,
            accuracy_proxy=0.94,
            correctness_error=0.0,
            rationale=(
                "Use only as a reference/teacher or distillation source; it is too "
                "large to be the initial KB-minimization program."
            ),
            asm_seed=_REFERENCE_CNN_ASM,
        ),
    )


def initial_program() -> ProgramSpec:
    """The recommended first program for the CIFAR/STOKE search."""

    return candidate_programs()[0]
