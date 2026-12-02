"""Tiniest CIFAR-10 model plus a compact raw low-bit loader.

Architecture source:
  https://huggingface.co/ego-thales/tiniest
  https://github.com/xvel/cifar10-tiniest

The loader below is ours: it reconstructs a state_dict from packed signed
integer weights and fp32 scales.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ln = nn.LayerNorm(dim)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.ln(x)
        return x.permute(0, 3, 1, 2)


class Block(nn.Module):
    def __init__(self, dim, ffdim):
        super().__init__()
        q = dim // 4
        self.dwconv1 = nn.Conv2d(q, q, groups=q, kernel_size=3, padding="same")
        self.dwconv2 = nn.Conv2d(q, q, groups=q, kernel_size=7, padding="same")
        self.dwconv3 = nn.Conv2d(q, q, groups=q, kernel_size=7, dilation=3, padding="same")
        self.ln = LayerNorm2d(dim)
        self.fc1 = nn.Conv2d(dim, ffdim * 2, kernel_size=1)
        self.fc2 = nn.Conv2d(ffdim, dim, kernel_size=1)
        self.rs = nn.Parameter(torch.ones(1, dim, 1, 1))

    def forward(self, xx):
        xc = torch.chunk(xx, 4, dim=1)
        x1 = self.dwconv1(xc[1])
        x2 = self.dwconv2(xc[2])
        x3 = self.dwconv3(F.avg_pool2d(xc[3], 3, stride=1, padding=1))
        x = torch.cat([xc[0], x1, x2, x3], dim=1)
        x = self.fc1(self.ln(x))
        x0, x1 = torch.chunk(x, 2, dim=1)
        x = torch.tanh(torch.exp(x0)) * x0 * x1
        return self.fc2(x) + xx * self.rs


class Tiniest(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 48, kernel_size=3, padding=1)
        self.ln1 = LayerNorm2d(48)
        self.l1 = Block(48, 48)
        self.l2 = Block(48, 48)
        self.l3 = Block(48, 48)
        self.dsconv = nn.Conv2d(48, 80, kernel_size=4, groups=16, stride=2, padding=1)
        self.ln2 = LayerNorm2d(80)
        self.l4 = Block(80, 80)
        self.l5 = Block(80, 80)
        self.l6 = Block(80, 80)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(80, 10)

    def forward(self, x):
        x = self.ln1(self.conv1(x))
        x = self.l3(self.l2(self.l1(x)))
        x = self.ln2(self.dsconv(x))
        x = self.l6(self.l5(self.l4(x)))
        return self.fc(torch.flatten(self.avgpool(x), 1))


def _is_kernel(name, tensor):
    return name.endswith(".weight") and tensor.ndim >= 2


def _unpack_signed(data, bits, count, signed=True):
    vals = torch.empty(count, dtype=torch.float32)
    mask = (1 << bits) - 1
    sign = 1 << (bits - 1)
    full = 1 << bits
    bit = 0
    for i in range(count):
        j = bit >> 3
        off = bit & 7
        v = data[j] >> off
        if off + bits > 8:
            v |= data[j + 1] << (8 - off)
        if off + bits > 16:
            v |= data[j + 2] << (16 - off)
        v &= mask
        vals[i] = v - full if signed and v >= sign else v
        bit += bits
    return vals


def load_state_from_raw(root=None):
    root = Path(__file__).resolve().parent if root is None else Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    weight_bits = int(manifest["weight_bits"])
    rest_bits = int(manifest["rest_bits"])
    kernel_scale = manifest.get("kernel_scale", "per_channel")
    scale_dtype_name = manifest.get("scale_dtype", "float32")
    if scale_dtype_name == "float16":
        scale_dtype = torch.float16
        scale_itemsize = 2
    elif scale_dtype_name == "float32":
        scale_dtype = torch.float32
        scale_itemsize = 4
    elif scale_dtype_name.startswith("log"):
        scale_bits = int(scale_dtype_name[3:])
        scale_log_min = float(manifest["scale_log_min"])
        scale_log_step = (float(manifest["scale_log_max"]) - scale_log_min) / float((1 << scale_bits) - 1)
    else:
        raise RuntimeError(f"unsupported scale dtype: {scale_dtype_name}")
    weights = (root / "weights.bin").read_bytes()
    scales = bytearray((root / "scales.bin").read_bytes())

    state = {}
    wpos = 0
    spos = 0
    for name, tensor in Tiniest().state_dict().items():
        shape = tuple(tensor.shape)
        count = tensor.numel()
        bits = weight_bits if _is_kernel(name, tensor) else rest_bits
        per_channel = kernel_scale == "per_channel" and _is_kernel(name, tensor)
        nbytes = (count * bits + 7) // 8
        scale_count = shape[0] if per_channel else 1
        if scale_dtype_name.startswith("log"):
            scale_nbytes = (scale_count * scale_bits + 7) // 8
            scale = _unpack_signed(scales[spos : spos + scale_nbytes], scale_bits, scale_count, signed=False)
            scale = torch.exp(scale_log_min + scale * scale_log_step)
        else:
            scale = torch.frombuffer(scales, dtype=scale_dtype, count=scale_count, offset=spos).float().clone()
        q = _unpack_signed(weights[wpos : wpos + nbytes], bits, count).reshape(shape)
        if per_channel:
            state[name] = q * scale.reshape((shape[0],) + (1,) * (len(shape) - 1))
        else:
            state[name] = q * scale[0]
        wpos += nbytes
        spos += (scale_count * scale_bits + 7) // 8 if scale_dtype_name.startswith("log") else scale_count * scale_itemsize
    return state


def load_model(root=None):
    model = Tiniest()
    model.load_state_dict(load_state_from_raw(root))
    model.eval()
    return model
