# Notice

This repository contains code for packing and evaluating small CIFAR-10
artifacts.

## Upstream Model

The packed result is derived from the public `ego-thales/tiniest` checkpoint:

- Model card: https://huggingface.co/ego-thales/tiniest
- Declared license metadata: MIT
- Reported result: 94.6% CIFAR-10 test accuracy, 97,530 trainable parameters
- Checkpoint SHA256 used here:
  `1a5c6eed155922eac8df2511573408c23421cf8be8726070398f652e48d71e98`

The Hugging Face model card says the model and training procedure were taken
from:

- https://github.com/xvel/cifar10-tiniest

It also notes inspiration from:

- https://github.com/soyflourbread/cifar10-tiny

The architecture in `cifar_kb/model.py` follows the public Tiniest architecture.
The raw low-bit packing and loading code is local work in this repository.

## STOKE

The optional STOKE scratch prototype uses StanfordPL/STOKE conceptually and can
build against Docker images based on:

- https://github.com/StanfordPL/stoke

Do not vendor the local `stoke/` clone into a public release.
