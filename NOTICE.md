# Notice

This repository packs and evaluates small CIFAR-10 inference artifacts.

## Upstream Model

Every artifact here is derived from the public `ego-thales/tiniest` checkpoint:

- Model card and code: https://huggingface.co/ego-thales/tiniest
- License declared on the model card: MIT
- Checkpoint sha256:
  `1a5c6eed155922eac8df2511573408c23421cf8be8726070398f652e48d71e98`

The model card says the architecture and training procedure come from
https://github.com/xvel/cifar10-tiniest, with inspiration from
https://github.com/soyflourbread/cifar10-tiny.

`cifar_kb/model.py` follows the published Tiniest architecture. The following
are local work in this repository:

- the low-bit packing and golf loaders;
- the quantization-aware distillation;
- the evaluation harness.

## STOKE

The optional STOKE prototype in `variants/66kib-stoke-gym/` uses
https://github.com/StanfordPL/stoke conceptually and can build against Docker
images based on it. No STOKE source is vendored here.
