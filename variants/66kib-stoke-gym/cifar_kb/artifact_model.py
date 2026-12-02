import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ln = nn.LayerNorm(d)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Block(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        q = d // 4
        self.dwconv1 = nn.Conv2d(q, q, groups=q, kernel_size=3, padding="same")
        self.dwconv2 = nn.Conv2d(q, q, groups=q, kernel_size=7, padding="same")
        self.dwconv3 = nn.Conv2d(q, q, groups=q, kernel_size=7, dilation=3, padding="same")
        self.ln = LayerNorm2d(d)
        self.fc1 = nn.Conv2d(d, f * 2, kernel_size=1)
        self.fc2 = nn.Conv2d(f, d, kernel_size=1)
        self.rs = nn.Parameter(torch.ones(1, d, 1, 1))

    def forward(self, x):
        c = torch.chunk(x, 4, dim=1)
        y = torch.cat(
            [c[0], self.dwconv1(c[1]), self.dwconv2(c[2]), self.dwconv3(F.avg_pool2d(c[3], 3, stride=1, padding=1))],
            dim=1,
        )
        y = self.fc1(self.ln(y))
        y0, y1 = torch.chunk(y, 2, dim=1)
        return self.fc2(torch.tanh(torch.exp(y0)) * y0 * y1) + x * self.rs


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


def _k(n, t):
    return n.endswith(".weight") and t.ndim >= 2


def _u(data, bits, count, signed=1):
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
    m = json.loads((root / "manifest.json").read_text())
    wb, rb = int(m["weight_bits"]), int(m["rest_bits"])
    per_ch = m.get("kernel_scale", "per_channel") == "per_channel"
    sd = m.get("scale_dtype", "float32")
    if sd.startswith("log"):
        sbits = int(sd[3:])
        lmin = float(m["scale_log_min"])
        lstep = (float(m["scale_log_max"]) - lmin) / float((1 << sbits) - 1)
    else:
        dt, step = ((torch.float16, 2) if sd == "float16" else (torch.float32, 4))
    weights, scales = (root / "weights.bin").read_bytes(), bytearray((root / "scales.bin").read_bytes())
    state, wpos, spos = {}, 0, 0
    for name, tmpl in Tiniest().state_dict().items():
        shape, count = tuple(tmpl.shape), tmpl.numel()
        bits, k = (wb if _k(name, tmpl) else rb), (_k(name, tmpl) and per_ch)
        nbytes, scount = (count * bits + 7) // 8, (shape[0] if k else 1)
        if sd.startswith("log"):
            snbytes = (scount * sbits + 7) // 8
            scale = _u(scales[spos : spos + snbytes], sbits, scount, signed=0)
            scale = torch.exp(lmin + scale * lstep)
        else:
            scale = torch.frombuffer(scales, dtype=dt, count=scount, offset=spos).float().clone()
        q = _u(weights[wpos : wpos + nbytes], bits, count).reshape(shape)
        state[name] = q * scale.reshape((shape[0],) + (1,) * (len(shape) - 1)) if k else q * scale[0]
        wpos += nbytes
        spos += (scount * sbits + 7) // 8 if sd.startswith("log") else scount * step
    return state


def load_model(root=None):
    model = Tiniest()
    model.load_state_dict(load_state_from_raw(root))
    model.eval()
    return model
