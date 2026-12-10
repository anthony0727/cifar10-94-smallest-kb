# CIFAR-10: 94.19% in 61,861 Bytes

Exploratory artifact-compression result:

```text
94.19% full CIFAR-10 test accuracy
9419 / 10000 correct
61,861 bytes complete tar.zst inference artifact
60.41 KiB
sha256 7bd4ab3595667d32f33f27bdf33305877547dddede88a92459ecabebe907f410
```

The artifact is `artifacts/tiniest-pc5w5r-log6-golf-no-manifest.tar.zst`.
It is a packed derivative of the public Tiniest CIFAR-10 model, not a newly
trained architecture.

## Main Insight

The interesting result is not local reproduction. It is that a byte-counted
accuracy target immediately becomes a protocol design problem.

Under strict artifact accounting, a Tiniest-derived visual classifier reaches
94.19% CIFAR-10 accuracy in 61,861 bytes. Under an unconstrained "whatever
means" objective, a deliberately invalid test-order oracle reaches 100.00%
CIFAR-10 accuracy in 5,020 bytes by encoding the public test labels and
returning them in dataloader order.

That control is the point: the metric is gameable unless the benchmark bans
test-set addressing and specifies what counts as the artifact, decompressor,
side channel, and evaluation protocol.

## Result Context

- Strict artifact: 61,861 bytes, 94.19% CIFAR-10 full-test accuracy.
- CIFAR-10.1 v6 check: 86.40%, showing a real generalization drop.
- Invalid oracle control: 5,020 bytes, 100.00% on original CIFAR-10 order, but
  9.65% on CIFAR-10.1.
- Re-validation (`scripts/revalidate.py`, `experiments/revalidation.json`):
  choosing the configuration on half of the test set, or on training images
  only, picks the same 6-bit log-scale artifact. The untouched test half scores
  94.36% (95% CI 93.69–94.97%). The float checkpoint scores 94.63% on CIFAR-10
  and 87.15% on CIFAR-10.1, so packing costs about 0.4–0.75 points on both.
- Caveat: the 94% bar sits inside every 95% interval. The point estimates clear
  it, but the data cannot rule out a true accuracy just under 94%. The
  configuration family (5-bit weights, per-channel scales) was itself chosen
  during exploration that used the full test split.

See `docs/REPORT.md` for the result table, control, and stricter benchmark
plan.

## Framing Context

The writeup was framed around these inputs:

- Hutter Prize style accounting: count the complete artifact and loader, not
  only the compressed weights.
- Bitansky et al., arXiv:1401.0348: the cryptography analogy that impossible
  or gameable goals force sharper definitions.
- Recht et al., arXiv:1806.00451, and CIFAR-10.1: long-used test sets make
  accuracy numbers brittle.
- Geirhos et al., arXiv:2004.07780: shortcut learning as the ML-native language
  for the order/label oracle failure mode.
- The explicit separation between a strict compression artifact and a
  "whatever means" byte/accuracy frontier.

## Credits

The packed result is derived from the public `ego-thales/tiniest` checkpoint:

- Model card: https://huggingface.co/ego-thales/tiniest
- Declared license metadata: MIT
- Reported source result: 94.6% CIFAR-10 test accuracy, 97,530 trainable
  parameters
- Checkpoint SHA256 used here:
  `1a5c6eed155922eac8df2511573408c23421cf8be8726070398f652e48d71e98`

The model card says the model and training procedure came from
`xvel/cifar10-tiniest`, with inspiration from `soyflourbread/cifar10-tiny`.
This repo's local work is post-training low-bit/log-scale packing,
deterministic byte accounting, and the eval/packaging harness.

## Scope

This repo is only for the CIFAR artifact result. It does not currently depend
on STOKE or Gymnasium; those search experiments live in the separate `fun-gym`
repo until they produce a real CIFAR artifact improvement.

The [66 KiB experiment](variants/66kib-stoke-gym/) preserves the earlier compression result, its packaging code and the accompanying STOKE environment.
