# Protocol v2: Fix the Two Weaknesses

Sealed on 2026-12-11, before any v2 training run or test evaluation.

## Weaknesses

The 2026-12-10 re-validation left two weaknesses in the published 61,861-byte
artifact:

1. The 94% bar lies inside its 95% interval: 9419/10000, Wilson 93.71–94.63%.
2. Its format (5-bit weights, per-channel scales) was chosen during exploration
   that used the full CIFAR-10 test split.

## Fix

Recover the accuracy lost to packing with quantization-aware distillation,
trained on CIFAR-10 training images only. Freeze the resulting artifacts, then
evaluate each one exactly once on the CIFAR-10 test split.

This is a known method: straight-through quantization-aware training
(Bengio et al. 2013; Jacob et al. 2018), knowledge distillation (Hinton et al.
2015), and their combination for quantized students (Polino et al. 2018;
Mishra and Marr 2018).

`torch.ao.quantization` was considered. Its QAT fake-quantizes convolution and
linear weights with observer-chosen scales and keeps LayerNorm parameters and
biases in float. The artifact quantizes every tensor with absmax scales and a
6-bit log scale stream. A short straight-through wrapper around the packer's
own rule keeps the trained weights identical to the shipped ones, so
`scripts/qat_kd.py` uses that instead.

## Data

| Split | Images | Use |
|---|---:|---|
| fit | CIFAR-10 train `perm[5000:]`, torch seed 0 | training, with random crop (pad 4) and flip |
| holdout | CIFAR-10 train `perm[:5000]` | monitoring only: teacher agreement and accuracy |
| CIFAR-10 test | 10,000 | untouched until `artifacts/v2/FROZEN.json` is committed |
| CIFAR-10.1 v6 | 2,000 | untouched until `artifacts/v2/FROZEN.json` is committed |

No choice depends on the holdout. The float checkpoint was trained on those
images, so holdout accuracy is not an estimate of test accuracy.

## Candidates

| ID | Kernels | Rest tensors | Kernel scales | Scale stream | Role |
|---|---:|---:|---|---|---|
| C5 | 5-bit | 5-bit | per-channel | 6-bit log | primary: the published format |
| C4 | 4-bit | 5-bit | per-channel | 6-bit log | secondary, exploratory |

## Recipe

Both candidates use the same recipe. Nothing in it is tuned.

- Student initialization: float checkpoint, sha256 `1a5c6eed…48d71e98`.
- Teacher: the same checkpoint, frozen.
- Forward pass: the weights the packer would write. Rounding gradients pass
  straight through.
- Loss: KL(teacher ‖ student) at temperature 4, multiplied by 16. No label
  loss.
- Optimizer: AdamW, learning rate 2e-4, weight decay 0, betas (0.9, 0.999).
- Batch size: 256.
- Length: 5 epochs (875 steps).
- Learning-rate schedule: 100-step linear warmup, then cosine decay to 0.
- Gradient-norm clip: 1.0.
- Seed: 0.
- Device: MPS.
- Checkpoint: the final step's weights are packed. There is no early stopping
  or checkpoint selection.

## Build and Freeze

1. Pack the weights with `cifar_kb.pack.write_submission`.
2. Generate the golf loader with the new log-scale constants. For C4, also give
   it per-tensor bit widths.
3. Drop the manifest. Archive with tar and `zstd --ultra -22`.
4. Check the build path: applied to the float checkpoint, it must reproduce the
   published artifact's sha256, `7bd4ab35…be907f410`.
5. Commit `artifacts/v2/FROZEN.json`, holding each artifact's sha256 and size,
   before any test evaluation.

## Evaluation

Each artifact is evaluated once:

- CIFAR-10 test through the artifact's own loader on CPU. This is the reported
  number.
- The same evaluation on MPS, as a reference.
- CIFAR-10.1 v6 on CPU.

`scripts/final_eval_v2.py` verifies each sha256 against `FROZEN.json` and
refuses to run if its output already exists.

## Decision Rules

- Weakness 1 is fixed for C5 if its two-sided Wilson 95% lower bound on the
  CPU test evaluation exceeds 94%. That needs at least 9447/10000 correct.
- C4 is reported with its 95% interval and a Bonferroni 97.5% interval, for two
  test looks. It counts as a robust ≥94% result only if the 97.5% lower bound
  exceeds 94%. That needs at least 9454/10000.
- If C5 misses, the miss is the result. v2 gets no second test look.

## What This Does and Does Not Fix for Weakness 2

For the v2 artifacts, no choice uses test data:

- The format is either the published one (C5) or the fixed alternative (C4).
- The recipe is fixed above.
- The test is evaluated once.

One residual remains. The C5 size class came out of the earlier test-informed
exploration. v2 re-tests that size class with a single look; it does not select
within it.

## Predictions

These were recorded before any v2 run.

| Candidate | Holdout agreement with teacher | CIFAR-10 test | Chance of passing its rule |
|---|---:|---|---:|
| C5 | ≥ 99.5% | 94.5% (plausible range 94.3–94.7%) | about 0.6 |
| C4 | about 99% | 94.2% (plausible range 93.8–94.5%) | about 0.2 |

## Checks Done Before Sealing

These checks used no test or CIFAR-10.1 images.

- The build path applied to the float checkpoint reproduced the published
  artifact exactly: 61,861 bytes, sha256 `7bd4ab35…be907f410`. The training
  forward matched its loader within 7.2e-7.
- With the float checkpoint packed at 4-bit kernels, the build path gave a
  45,434-byte artifact. The training forward matched its loader within
  1.2e-6. Artifact size barely depends on the weight values, so C4 should land
  near 45 KB and C5 near 62 KB.
- A 30-step smoke run of C5 at 0.89 s per step raised holdout agreement with
  the teacher from 99.04% to 99.12%.

## Compute

Each candidate takes about 13 minutes on an Apple M4 GPU through MPS. The runs
are local because the Windows worker's SSH endpoint (port 2222) reset every
connection on 2026-12-11.

## Outcome

Recorded on 2026-12-11, after the single test evaluation. Sequence:

1. The protocol was sealed in [`ca8e20eb`](https://github.com/anthony0727/cifar10-94-smallest-kb/commit/ca8e20eb5607c2a8e9fe8dd6768a75f6fd2bd32d).
2. The artifacts were frozen in [`d1fb1d2a`](https://github.com/anthony0727/cifar10-94-smallest-kb/commit/d1fb1d2a7bdf0c7f8cf899bd395f05a5337034b0).
3. The single evaluation is in `experiments/v2_final_eval.json`, added in [`77d5e349`](https://github.com/anthony0727/cifar10-94-smallest-kb/commit/77d5e34967119ee818a8dea82589565eed39be75).

| Candidate | Bytes | Holdout agreement, end | CIFAR-10 test, CPU | Rule | Result |
|---|---:|---:|---:|---|---|
| C5 | 61,940 | 99.60% | 9450 (94.50%), Wilson 95% 94.04–94.93% | ≥ 9447 | pass |
| C4 | 45,380 | 99.16% | 9444 (94.44%), Bonferroni 97.5% 93.90–94.93% | ≥ 9454 | miss |

- MPS counts equal the CPU counts.
- CIFAR-10.1 v6 accuracies:
  - C5: 86.75%
  - C4: 87.00%
  - float teacher: 87.15%
- Against the predictions:
  - C5 landed on its predicted 94.5%.
  - C4 beat its predicted 94.2% but still missed its stricter rule.
  - Holdout agreement met both predictions.
