# Report: CIFAR-10 94.50% in 61,940 Bytes

## Claim

Result under the sealed protocol v2 ([PROTOCOL_V2.md](PROTOCOL_V2.md)):

```text
94.50% CIFAR-10 test accuracy, 9450 / 10000, Wilson 95% 94.04–94.93%
61,940 bytes complete tar.zst inference artifact
artifacts/v2/tiniest-qatkd-c5.tar.zst
sha256 f309cd955e31720ba2a95d64e8133d2416a8a7fea2a05d298d52da36ada5eb06
```

## Protocol v2 Result (2026-12-11)

Sequence, each step committed before the next (links point into this repository's history):

| Step | Commit |
|---|---|
| Protocol, recipe, pass rules and predictions sealed | [`ca8e20eb`](https://github.com/anthony0727/cifar10-94-smallest-kb/commit/ca8e20eb5607c2a8e9fe8dd6768a75f6fd2bd32d) |
| Training on CIFAR-10 training images only; artifacts built | — |
| Artifact sha256s frozen in `artifacts/v2/FROZEN.json` | [`d1fb1d2a`](https://github.com/anthony0727/cifar10-94-smallest-kb/commit/d1fb1d2a7bdf0c7f8cf899bd395f05a5337034b0) |
| Single test evaluation, `experiments/v2_final_eval.json` | [`77d5e349`](https://github.com/anthony0727/cifar10-94-smallest-kb/commit/77d5e34967119ee818a8dea82589565eed39be75) |

Method: straight-through quantization-aware training with distillation from
the float checkpoint. The loss is KL at temperature 4. The run is 5 epochs on
45,000 training images, using AdamW at a learning rate of 2e-4 with cosine
decay. The training forward pass equals the shipped artifact's weights exactly.

The build path reproduces v1 byte for byte from the float checkpoint.

| Artifact | Bytes | CIFAR-10 test, CPU | Wilson 95% | Bonferroni 97.5% | One-sided p vs 94% | CIFAR-10.1 v6 |
|---|---:|---:|---|---|---:|---:|
| C5, 5-bit, primary | 61,940 | 9450 (94.50%) | 94.04–94.93% | 93.97–94.99% | 0.018 | 86.75% |
| C4, 4-bit, exploratory | 45,380 | 9444 (94.44%) | 93.97–94.87% | 93.90–94.93% | 0.032 | 87.00% |
| float checkpoint | reference | 9463 (94.63%) | 94.17–95.05% | 94.10–95.11% | 0.004 | 87.15% |

MPS gave the same counts as CPU for both artifacts.

| Candidate | Holdout agreement with teacher, start → end | Predicted test | Measured test | Pre-registered rule | Outcome |
|---|---|---:|---:|---|---|
| C5 | 99.04% → 99.60% | 94.5% | 94.50% | ≥ 9447 correct | pass by 3 images |
| C4 | 98.14% → 99.16% | 94.2% | 94.44% | ≥ 9454 correct | miss by 10 images |

Reading:

- Weakness 1 is fixed for C5. Its 95% interval excludes 94%. The margin is
  thin: the lower bound is 94.04%.
- Weakness 2 is fixed for the v2 artifacts: no test image or label informed any
  choice. The 5-bit size class itself came from the earlier test-informed
  exploration, and v2 re-tests it with one look.
- The 4-bit C4 artifact gives 94.44% in 45,380 bytes. That is above 94%, but
  under its stricter two-look rule it is not established.
- Packing loss falls from 0.44 to 0.13 points on CIFAR-10, and from 0.75 to
  0.40 points on CIFAR-10.1.
- One training seed per candidate. A rerun would give a different artifact.

## v1 Artifact (Published Earlier)

```text
artifacts/tiniest-pc5w5r-log6-golf-no-manifest.tar.zst
sha256 7bd4ab3595667d32f33f27bdf33305877547dddede88a92459ecabebe907f410
```

v1 scores 94.19% (9419/10000) in 61,861 bytes. The complete artifact
includes loader code, scales, weights, and run script. It uses:

- a source-golfed constant-parameter loader;
- stronger zstd compression;
- no runtime `manifest.json`.

Its weights and scales come from plain post-training packing of the float
checkpoint. v2 uses the same loader and container.

## Why This Matters

A tiny CIFAR-10 artifact is only interesting if the benchmark rules make the
number meaningful. The strict result shows how far a public Tiniest-derived
classifier can be packed while keeping 94.50% full-test accuracy (v1: 94.19%). The invalid
oracle shows that an unconstrained byte/accuracy objective collapses into test
set addressing.

The result is therefore best read as a benchmark-protocol note: count the whole
artifact, specify the allowed side channels, and do not confuse an order/label
oracle with visual inference.

## Framing Inputs

The interpretation was built from these inputs:

- Hutter Prize style full-artifact accounting.
- Bitansky et al., arXiv:1401.0348, for the analogy that impossible or
  gameable goals force sharper definitions.
- Recht et al., arXiv:1806.00451, and CIFAR-10.1 for the warning that long-used
  test sets make accuracy numbers brittle.
- Geirhos et al., arXiv:2004.07780, for shortcut learning as the language for
  the order/label oracle failure mode.
- A strict separation between the Tiniest-derived compression artifact and the
  deliberately invalid "whatever means" frontier.

## Encoding

- signed 5-bit kernel weights
- signed 5-bit rest tensors
- per-output-channel kernel scales
- 6-bit log-quantized scale stream
- compact PyTorch loader

## Experiment Tracks

- `experiments/strict_compression/`: container-level sweeps on the
  Tiniest-derived artifact. These do not use test labels.
- `experiments/strict_compression_const/`: readable constant-loader variant.
- `experiments/strict_compression_golf/`: source-golfed loader variant.
- `experiments/whatevermeans/`: deliberately invalid test-order oracle. This
  proves a raw byte/accuracy metric can be gamed if test-set addressing is
  allowed.

## v1 Result Table

| Variant | Bytes | Correct | Accuracy | Note |
|---|---:|---:|---:|---|
| strict golf-loader no-manifest | 61,861 | 9419 | 94.19% | current strict best; keeps `run.sh` |
| eval-only golf-loader no-run no-manifest | 61,762 | 9419 | 94.19% | not primary; drops `run.sh` |
| strict const-loader no-manifest | 61,898 | 9419 | 94.19% | readable constant-loader variant |
| strict `pc5w5r-log6` zstd22 min-manifest | 62,157 | 9419 | 94.19% | previous strict best |
| strict `pc5w5r-log6` zstd19 original manifest | 62,181 | 9419 | 94.19% | same files/manifest as original, stronger zstd |
| eval-only `pc5w5r-log6` no-run min-manifest | 62,042 | 9419 | 94.19% | not primary; drops `run.sh` |
| previous final `pc5w5r-log6` compact-log loader | 62,676 | 9419 | 94.19% | default zstd artifact |
| sweep `pc_5w5r_log6_compact` | 62,834 | 9419 | 94.19% | earlier larger loader |
| sweep `pc_5w5r_log7_compact` | 63,052 | 9416 | 94.16% | larger, slightly worse |
| sweep `pc_5w5r_log8_compact` | 63,266 | 9419 | 94.19% | larger, same acc |
| sweep `pc_5w5r_log5_compact` | 62,639 | 9395 | 93.95% | smaller but misses 94% |
| sweep `pc_5w5r_log4_compact` | 62,445 | 9284 | 92.84% | smaller but fails |

## CIFAR-10.1 Check

CIFAR-10.1 v6 is a useful reality check because the original CIFAR-10 public
test split was used during exploration.

| Artifact | Bytes | Correct | Total | Accuracy |
|---|---:|---:|---:|---:|
| strict golf-loader no-manifest | 61,861 | 1728 | 2000 | 86.40% |
| invalid test-order oracle | 5,020 | 193 | 2000 | 9.65% |

The strict artifact has a real generalization drop. The oracle collapses to
chance-level performance because it encodes original-test order, not visual
inference.

## Degenerate Control

Round 2 also built a deliberately invalid test-order oracle:

```text
experiments/whatevermeans/test-order-oracle.tar.zst
5,020 bytes
10000 / 10000 correct
100.00% accuracy
```

This artifact stores the public CIFAR-10 test labels and returns them in
dataloader order. It proves that an unconstrained byte/accuracy metric is
degenerate. It is not a classifier and must not be reported as a model result.

## Benchmark Framing

The right framing is protocol design, not a raw leaderboard claim:

- Bitansky et al., arXiv:1401.0348, gives the cryptography analogy: impossible
  virtual-black-box-style goals force sharper definitions.
- Hutter Prize rules motivate counting the decompressor/artifact, not just the
  payload.
- Recht et al., arXiv:1806.00451, is the relevant CIFAR warning: long-used test
  sets make accuracy numbers brittle.
- Geirhos et al., arXiv:2004.07780, gives the ML-native language:
  order/label oracles are shortcut learning taken to the limit.

Sources:

- https://arxiv.org/abs/1401.0348
- https://www.hutter1.net/prize/
- https://arxiv.org/abs/1806.00451
- https://arxiv.org/abs/2004.07780
- https://github.com/modestyachts/CIFAR-10.1

## Threats To Validity

- v1 (94.19%): the public CIFAR-10 test split was used during the exploration
  that chose its format. The re-validation below shows that clean selection
  picks the same configuration. Its 95% interval still includes 94%.
- v2 C5 (94.50%):
  - The configuration and recipe were sealed before training, and the test
    split was evaluated once.
  - The remaining limits are the 3-image pass margin, the size class inherited
    from v1's exploration, and a single training seed.
- Upstream: `xvel/cifar10-tiniest/train.py` trains on the training split and
  uses the test split only for a final report. xvel reports a 5-run average of
  94.4%, and this checkpoint measures 94.63%. If the uploaded checkpoint was the
  best of several runs by test accuracy, that selection happened upstream of
  this work, and the teacher carries it.
- The CIFAR-10 test split has been reused by the whole field for years. Recht
  et al. show that this makes absolute accuracy numbers brittle, so the
  CIFAR-10.1 column is reported alongside.

## Re-validation (2026-12-10)

`scripts/revalidate.py` fixes the protocol in its docstring before computing
anything. Candidates: 5-bit weights and rest tensors, per-channel kernel
scales, log-scale stream of 4–8 bits; fewest scale bits wins. Device: MPS.

| Step | Data used for the choice | Choice | Reported on | Correct | Accuracy | Wilson 95% |
|---|---|---|---|---:|---:|---|
| A | test half 1 (5,000, seed 0) | log6 | test half 2 | 4718/5000 | 94.36% | 93.69–94.97% |
| B | training set only (drop ≤ 0.6 pt vs float) | log6 | full test | 9419/10000 | 94.19% | 93.71–94.63% |

Selection-half accuracies (4–8 bits): 92.76, 93.80, 94.02, 93.88, 94.02%.
Training accuracies: float 98.59%; 4–8 bits 97.13, 97.97, 98.07, 98.03, 98.11%.

Reference measurements:

| Model | CIFAR-10 test | CIFAR-10.1 v6 |
|---|---:|---:|
| float `tiniest` checkpoint | 94.63% | 87.15% |
| packed log6 artifact | 94.19% | 86.40% |

Reading:

- Both clean selection rules choose the published configuration, so selecting
  on the full test split did not change the artifact.
- The CIFAR-10.1 drop is the checkpoint's own (94.63% to 87.15%); packing adds
  0.75 points there and 0.44 points on CIFAR-10. It is not evidence that the
  packing overfit the test split.
- The 94% bar lies inside both intervals. The honest claim is a point estimate
  of 94.2–94.4%, not a statistically established pass.
- Not removed: the configuration family was chosen during exploration that saw
  full-test numbers.

## Benchmark Claim Requirement

Choose every variant without the test split, freeze the artifact-building code
and the chosen artifact, then run the CIFAR-10 test split once and report that
result. Protocol v2 follows this requirement.
