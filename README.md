# CIFAR-10: 94.50% in 61,940 Bytes

Primary result under protocol v2 ([docs/PROTOCOL_V2.md](docs/PROTOCOL_V2.md)):

```text
94.50% CIFAR-10 test accuracy, 9450 / 10000 correct
Wilson 95% interval 94.04–94.93%, which excludes 94%
61,940 bytes complete tar.zst inference artifact
sha256 f309cd955e31720ba2a95d64e8133d2416a8a7fea2a05d298d52da36ada5eb06
```

The artifact is `artifacts/v2/tiniest-qatkd-c5.tar.zst`. It is the public
Tiniest CIFAR-10 model, fine-tuned with quantization-aware distillation and
packed at 5 bits. It is not a newly trained architecture.

No test image or label was used to build it:

1. The protocol, recipe, and pass rule were committed before training.
2. Training used CIFAR-10 training images only.
3. The artifact's sha256 was committed before its single test evaluation.

## Results

| Artifact | Bytes | CIFAR-10 test | Wilson 95% | CIFAR-10.1 v6 | How the configuration was chosen |
|---|---:|---:|---|---:|---|
| v2 C5, primary | 61,940 | 94.50% | 94.04–94.93% | 86.75% | fixed in advance; one test look |
| v2 C4, exploratory | 45,380 | 94.44% | 93.97–94.87% | 87.00% | fixed in advance; one test look |
| v1, published earlier | 61,861 | 94.19% | 93.71–94.63% | 86.40% | exploration that used the test split |
| float checkpoint | reference | 94.63% | 94.17–95.05% | 87.15% | public model |

- Packing now costs 0.13 points on CIFAR-10 and 0.40 points on CIFAR-10.1.
  With v1 it cost 0.44 and 0.75.
- The 4-bit C4 artifact is 27% smaller than v1 and still scores above 94%.
  Because it was a second test look, its pre-registered rule required a
  Bonferroni 97.5% lower bound above 94%, which needs 9454 correct. It got 9444
  and therefore misses that rule.
- Remaining limits:
  - The C5 pass margin is 3 images: 9447 were needed.
  - The 5-bit size class came out of the earlier test-informed exploration.
    v2 re-tests that class with one look; it does not select within it.
  - Each candidate is one training seed, so this measures one artifact, not
    the spread of the recipe.
  - The upstream checkpoint was trained on the training split only, according
    to `xvel/cifar10-tiniest/train.py`, which uses the test split only for a
    final report. xvel reports a 5-run average of 94.4%, and this checkpoint
    measures 94.63%. If it was picked as the best of several runs by test
    accuracy, that selection happened upstream of this work.
- `scripts/revalidate.py` showed that clean selection would also have picked
  v1's configuration. `experiments/revalidation.json` has the numbers.

## Main Insight

A byte-counted accuracy target immediately becomes a protocol design problem.

Under strict artifact accounting, a Tiniest-derived visual classifier reaches
94.50% CIFAR-10 accuracy in 61,940 bytes. Under an unconstrained "whatever
means" objective, a deliberately invalid test-order oracle reaches 100.00%
CIFAR-10 accuracy in 5,020 bytes. It does this by encoding the public test
labels and returning them in dataloader order, and it scores 9.65% on
CIFAR-10.1.

That control is the point: the metric is gameable unless the benchmark bans
test-set addressing and specifies what counts as the artifact, decompressor,
side channel, and evaluation protocol.

See `docs/REPORT.md` for the full tables, the control, and the protocol
history.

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
This repo's local work is:

- quantization-aware distillation;
- low-bit and log-scale packing;
- deterministic byte accounting;
- the evaluation and packaging harness.

## Scope

This repo is only for the CIFAR artifact result. It does not depend on STOKE
or Gymnasium; those search experiments are kept elsewhere until they produce a
real CIFAR artifact improvement.

The [66 KiB experiment](variants/66kib-stoke-gym/) preserves the earlier compression result, its packaging code and the accompanying STOKE environment.
