from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F


L0 = -5.149272441864014
LS = (-1.676123023033142 - L0) / 63.0


class N(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ln = nn.LayerNorm(d)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class B(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        q = d // 4
        self.dwconv1 = nn.Conv2d(q, q, 3, groups=q, padding="same")
        self.dwconv2 = nn.Conv2d(q, q, 7, groups=q, padding="same")
        self.dwconv3 = nn.Conv2d(q, q, 7, groups=q, dilation=3, padding="same")
        self.ln = N(d)
        self.fc1 = nn.Conv2d(d, f * 2, 1)
        self.fc2 = nn.Conv2d(f, d, 1)
        self.rs = nn.Parameter(torch.ones(1, d, 1, 1))

    def forward(self, x):
        a, b, c, d = torch.chunk(x, 4, 1)
        y = torch.cat([a, self.dwconv1(b), self.dwconv2(c), self.dwconv3(F.avg_pool2d(d, 3, 1, 1))], 1)
        y = self.fc1(self.ln(y))
        u, v = torch.chunk(y, 2, 1)
        return self.fc2(torch.tanh(torch.exp(u)) * u * v) + x * self.rs


class T(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 48, 3, padding=1)
        self.ln1 = N(48)
        self.l1 = B(48, 48)
        self.l2 = B(48, 48)
        self.l3 = B(48, 48)
        self.dsconv = nn.Conv2d(48, 80, 4, groups=16, stride=2, padding=1)
        self.ln2 = N(80)
        self.l4 = B(80, 80)
        self.l5 = B(80, 80)
        self.l6 = B(80, 80)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(80, 10)

    def forward(self, x):
        x = self.ln1(self.conv1(x))
        x = self.l3(self.l2(self.l1(x)))
        x = self.ln2(self.dsconv(x))
        x = self.l6(self.l5(self.l4(x)))
        return self.fc(torch.flatten(self.avgpool(x), 1))


def K(n, t):
    return n.endswith(".weight") and t.ndim >= 2


def U(data, bits, count, signed=1):
    vals = torch.empty(count, dtype=torch.float32)
    mask, sign, full, bit = (1 << bits) - 1, 1 << (bits - 1), 1 << bits, 0
    for i in range(count):
        j, off = bit >> 3, bit & 7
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
    weights = (root / "weights.bin").read_bytes()
    scales = bytearray((root / "scales.bin").read_bytes())
    state, wpos, spos = {}, 0, 0
    for name, tmpl in T().state_dict().items():
        shape, count = tuple(tmpl.shape), tmpl.numel()
        per_channel = K(name, tmpl)
        scale_count = shape[0] if per_channel else 1
        nbytes = (count * 5 + 7) // 8
        scale_nbytes = (scale_count * 6 + 7) // 8
        scale = torch.exp(L0 + U(scales[spos : spos + scale_nbytes], 6, scale_count, 0) * LS)
        q = U(weights[wpos : wpos + nbytes], 5, count).reshape(shape)
        state[name] = q * scale.reshape((shape[0],) + (1,) * (len(shape) - 1)) if per_channel else q * scale[0]
        wpos += nbytes
        spos += scale_nbytes
    return state


def load_model(root=None):
    model = T()
    model.load_state_dict(load_state_from_raw(root))
    model.eval()
    return model
