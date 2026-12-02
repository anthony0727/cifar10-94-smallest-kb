# CIFAR-10 in 66 KiB

A byte-budget probe for CIFAR-10 classifiers.

Current local result:

| Artifact | Accuracy | Bytes | KiB |
|---|---:|---:|---:|
| `tiniest-int5w-int5r` | 94.18% | 68,089 | 66.49 |

This is **not** a new trained architecture. It is a post-training low-bit
packing of the public [`ego-thales/tiniest`](https://huggingface.co/ego-thales/tiniest)
checkpoint, whose model card reports 94.6% CIFAR-10 accuracy with 97,530
parameters. The training/architecture credit goes to
[`xvel/cifar10-tiniest`](https://github.com/xvel/cifar10-tiniest) and
`ego-thales/tiniest`.

The contribution here is narrower:

- count the whole inference artifact, not just parameter count
- pack the checkpoint into signed 5-bit weights plus fp32 scales
- ship a standalone raw loader
- make the tarball deterministic enough to compare bytes

## Reproduce

Requirements:

- Python 3.11+
- `uv`
- `zstd` CLI

Build the packed artifact:

```bash
uv run --extra cifar python scripts/pack_tiniest.py \
  --out build/tiniest-int5 \
  --tar build/tiniest-int5.tar.zst
```

Evaluate on CIFAR-10:

```bash
uv run --extra cifar python scripts/eval_cifar10.py \
  build/tiniest-int5 \
  --data data \
  --download
```

Expected local result on the canonical torchvision CIFAR-10 test split:

```json
{"correct": 9418, "total": 10000, "accuracy": 0.9418}
```

Expected pack result:

```json
{"artifact_bytes": 68089, "sha256": "c41b6b979bb63683e984938d83c6b5f6ecfb4379c3ba2c491b5202d89a1f6282"}
```

The model expects `transforms.ToTensor()` inputs and evaluates `x - 0.5`,
matching the upstream training/evaluation convention.

## What Gets Packed

The artifact directory contains only:

```text
manifest.json
model.py
run.sh
scales.bin
weights.bin
```

Encoding:

- convolution/linear kernel weights: signed 5-bit, per-output-channel scale
- LayerNorm, bias, layer-scale, and other non-kernel tensors: signed 5-bit,
  per-tensor scale
- compute: dequantized fp32 tensors in PyTorch

This is a byte-count artifact, not an inference-speed optimization.

## tinygrad Trial

The packed weights also run through a direct tinygrad port of the Tiniest
forward pass:

```bash
uv run --extra cifar --extra tinygrad python scripts/try_tinygrad.py \
  --artifact build/tiniest-int5 \
  --data data \
  --batch-size 128 \
  --batches 79
```

Observed result:

```python
{'correct': 9418, 'total': 10000, 'accuracy': 0.9418, 'max_abs_logits_vs_torch': 3.0100345611572266e-05}
```

This proves tinygrad can run the packed model numerically close to the PyTorch
loader. It does **not** change the current 68,089-byte artifact yet, because the
published artifact still ships the PyTorch-style loader in `model.py`.

tinygrad also has `BEAM`, a kernel-level search optimizer. It searches equivalent
codegen/schedule choices for generated kernels, such as upcast, unroll, local,
group, and tensor-core options. A smoke run on this model succeeds:

```bash
BEAM=1 BEAM_DEBUG=1 BEAM_TIMEOUT_SEC=2 BEAM_UOPS_MAX=1500 BEAM_MIN_PROGRESS=5 \
  uv run --extra cifar --extra tinygrad python scripts/try_tinygrad.py \
  --artifact build/tiniest-int5 \
  --data data \
  --batch-size 1 \
  --batches 1
```

Observed result:

```python
{'correct': 1, 'total': 1, 'accuracy': 1.0, 'max_abs_logits_vs_torch': 1.9073486328125e-06}
```

This confirms the tinygrad optimizer path is usable here. It is a speed/codegen
optimizer, not a model-compression method, so it does not reduce the artifact
byte count by itself.

## Public-Best Status

Do **not** claim trained-model SOTA. The best trained public result used here is
the upstream Tiniest checkpoint.

What may be novel is the exact benchmark framing and packing result:

- a full-artifact byte count at `>=94%` CIFAR-10
- a reproducible low-bit package derived from a public high-accuracy tiny model
- a clean place to add anti-cheat benchmark rules around image-keyed lookup

Before calling this benchmark-valid, run it through a strict harness that checks
network isolation, deterministic predictions, full byte accounting, and
perturbation probes against test-image lookup.

## STOKE Side Experiment

This repo also contains a small Gymnasium scaffold for STOKE-style CIFAR
microkernel search in `stoke_cifar_gym/`.

That scaffold is proxy-only today:

- `xnor_popcount_binary_linear`
- `ternary_3x3_depthwise_pointwise`
- `reference_original_cifar_cnn`

Those are not valid CIFAR-10 `>=94%` artifacts. They are tiny low-level search
seeds for future kernel work.

There is also one real STOKE task in `stoke_tasks/int5_unpack/`. It targets a
tiny signed 5-bit unpack kernel relevant to the packed artifact. The successful
delete-only run removed one instruction under the restricted `index in 0..7`
domain; see `stoke_tasks/int5_unpack/RESULT.md`. This has no effect on the
68,089-byte CIFAR artifact yet, because the current artifact uses a Python
loader.

Run its tests:

```bash
uv run --extra test pytest tests/test_env.py -q
```

## Attribution

See [NOTICE.md](NOTICE.md). The checkpoint and architecture are derived from
public upstream work; the packing, artifact accounting, deterministic tar path,
and evaluation harness here are local.
