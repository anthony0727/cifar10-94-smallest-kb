from pathlib import Path as P
import torch as t
import torch.nn as n
import torch.nn.functional as f

A = -5.149272441864014
D = (-1.676123023033142 - A) / 63


class N(n.Module):
    def __init__(s, d):
        super().__init__()
        s.n = n.LayerNorm(d)

    def forward(s, x):
        return s.n(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class B(n.Module):
    def __init__(s, d):
        super().__init__()
        q = d // 4
        s.a = n.Conv2d(q, q, 3, groups=q, padding="same")
        s.b = n.Conv2d(q, q, 7, groups=q, padding="same")
        s.c = n.Conv2d(q, q, 7, groups=q, dilation=3, padding="same")
        s.d = N(d)
        s.e = n.Conv2d(d, d * 2, 1)
        s.f = n.Conv2d(d, d, 1)
        s.g = n.Parameter(t.ones(1, d, 1, 1))

    def forward(s, x):
        a, b, c, d = t.chunk(x, 4, 1)
        y = t.cat([a, s.a(b), s.b(c), s.c(f.avg_pool2d(d, 3, 1, 1))], 1)
        u, v = t.chunk(s.e(s.d(y)), 2, 1)
        return s.f(t.tanh(t.exp(u)) * u * v) + x * s.g


class M(n.Module):
    def __init__(s):
        super().__init__()
        s.a = n.Conv2d(3, 48, 3, padding=1)
        s.b = N(48)
        s.c = B(48)
        s.d = B(48)
        s.e = B(48)
        s.f = n.Conv2d(48, 80, 4, groups=16, stride=2, padding=1)
        s.g = N(80)
        s.h = B(80)
        s.i = B(80)
        s.j = B(80)
        s.k = n.AdaptiveAvgPool2d(1)
        s.l = n.Linear(80, 10)

    def forward(s, x):
        x = s.b(s.a(x))
        x = s.e(s.d(s.c(x)))
        x = s.g(s.f(x))
        x = s.j(s.i(s.h(x)))
        return s.l(t.flatten(s.k(x), 1))


def U(d, b, c, sg=1):
    r = t.empty(c, dtype=t.float32)
    m, q, z, bit = (1 << b) - 1, 1 << (b - 1), 1 << b, 0
    for i in range(c):
        j, o = bit >> 3, bit & 7
        v = d[j] >> o
        if o + b > 8:
            v |= d[j + 1] << (8 - o)
        if o + b > 16:
            v |= d[j + 2] << (16 - o)
        v &= m
        r[i] = v - z if sg and v >= q else v
        bit += b
    return r


def load_state_from_raw(root=None):
    root = P(__file__).resolve().parent if root is None else P(root)
    w, s = (root / "weights.bin").read_bytes(), bytearray((root / "scales.bin").read_bytes())
    out, wp, sp = {}, 0, 0
    for k, x in M().state_dict().items():
        h, c = tuple(x.shape), x.numel()
        pc = x.ndim > 1
        sc = h[0] if pc else 1
        nb, sb = (c * 5 + 7) // 8, (sc * 6 + 7) // 8
        a = t.exp(A + U(s[sp : sp + sb], 6, sc, 0) * D)
        y = U(w[wp : wp + nb], 5, c).reshape(h)
        out[k] = y * a.reshape((h[0],) + (1,) * (len(h) - 1)) if pc else y * a[0]
        wp += nb
        sp += sb
    return out


def load_model(root=None):
    m = M()
    m.load_state_dict(load_state_from_raw(root))
    m.eval()
    return m
