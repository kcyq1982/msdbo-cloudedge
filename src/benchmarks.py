"""Benchmark suite: 23 classical functions + CEC2017.

Vectorised: f(x) accepts x of shape (d,) or (n, d) and returns (n,) or scalar.
If `opfunu` is importable (looked up in sys.path and in D:/pylibs), the full
official 29-function CEC2017 suite (cec2017_all) is used automatically;
otherwise a built-in 9-function shifted+rotated set (shifted_rotated_set) is used.
"""
import os
import sys

import numpy as np

for _p in (os.environ.get("PYLIBS"), "D:/pylibs", "D:////pylibs"):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)


# --------------------------------------------------------------------------
# 23 classical benchmark functions
# --------------------------------------------------------------------------
def _pen(x, a=5.0, k=100.0, m=4.0):
    y = np.zeros_like(x, dtype=float)
    hi = x > a
    lo = x < -a
    y[hi] = k * (x[hi] - a) ** m
    y[lo] = k * (-x[lo] - a) ** m
    return np.sum(y, axis=-1)


def _f7(x):
    d = x.shape[-1]
    w = np.arange(1, d + 1, dtype=float)
    base = np.sum(w * x ** 4, axis=-1)
    # deterministic pseudo-noise in [0,1): frac(sin(sum(0.5*i*x_i))*43758.5453)
    s = np.sum((np.arange(1, d + 1, dtype=float) + 0.5) * x, axis=-1)
    noise = np.modf(np.sin(s) * 43758.5453)[0]
    return base + np.abs(noise)


def _f12(x):
    d = x.shape[-1]
    y = 1.0 + (x + 1.0) / 4.0
    t1 = np.sin(np.pi * y[..., 0]) ** 2
    t2 = np.sum((y[..., :-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * y[..., 1:] + 1) ** 2), axis=-1)
    t3 = (y[..., -1] - 1) ** 2 * (1 + np.sin(2 * np.pi * y[..., -1]) ** 2)
    return 0.1 * (t1 + t2 + t3) + _pen(x)


def _f13(x):
    t1 = np.sin(3 * np.pi * x[..., 0]) ** 2
    t2 = np.sum((x[..., :-1] - 1) ** 2 * (1 + np.sin(3 * np.pi * x[..., 1:] + 1) ** 2), axis=-1)
    t3 = (x[..., -1] - 1) ** 2 * (1 + np.sin(2 * np.pi * x[..., -1]) ** 2)
    return 0.1 * (t1 + t2 + t3) + _pen(x)


_FA1 = np.repeat(np.array([-32.0, -16.0, 0.0, 16.0, 32.0]), 5)
_FA2 = np.tile(np.array([-32.0, -16.0, 0.0, 16.0, 32.0]), 5)


def _f14(x):
    s = np.zeros(x.shape[:-1])
    for j in range(25):
        s += 1.0 / ((j + 1) + (x[..., 0] - _FA1[j]) ** 2 + (x[..., 1] - _FA2[j]) ** 2)
    return (1.0 / 500.0 + s) ** -1


_KB = np.array([4.0, 2.0, 1.0, 0.5, 0.25, 0.167, 0.125, 0.1, 0.0833, 0.0714, 0.0625])
_KA = np.array([0.1957, 0.1947, 0.1735, 0.16, 0.0844, 0.0627, 0.0456, 0.0342, 0.0323, 0.0235, 0.0216])


def _f15(x):
    x1, x2, x3, x4 = x[..., 0:1], x[..., 1:2], x[..., 2:3], x[..., 3:4]
    num = x1 * (_KB ** 2 + _KB * x2)
    den = _KB ** 2 + _KB * x3 + x4
    return np.sum((_KA - num / den) ** 2, axis=-1)


def _f16(x):
    x1, x2 = x[..., 0], x[..., 1]
    return 4 * x1 ** 2 - 2.1 * x1 ** 4 + x1 ** 6 / 3 + x1 * x2 - 4 * x2 ** 2 + 4 * x2 ** 4


def _f17(x):
    x1, x2 = x[..., 0], x[..., 1]
    return (x2 - 5.1 / (4 * np.pi ** 2) * x1 ** 2 + 5 / np.pi * x1 - 6) ** 2 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1) + 10


def _f18(x):
    x1, x2 = x[..., 0], x[..., 1]
    t1 = 1 + (x1 + x2 + 1) ** 2 * (19 - 14 * x1 + 3 * x1 ** 2 - 14 * x2 + 6 * x1 * x2 + 3 * x2 ** 2)
    t2 = 30 + (2 * x1 - 3 * x2) ** 2 * (18 - 32 * x1 + 12 * x1 ** 2 + 48 * x2 - 36 * x1 * x2 + 27 * x2 ** 2)
    return t1 * t2


_H3A = np.array([[3, 10, 30], [0.1, 10, 35], [3, 10, 30], [0.1, 10, 35]], dtype=float)
_H3P = 1e-4 * np.array([[3689, 1170, 2673], [4699, 4387, 7470], [1091, 8732, 5547], [381, 5743, 8828]], dtype=float)
_H3a = np.array([1.0, 1.2, 3.0, 3.2])


def _f19(x):
    z = x[..., :3]
    s = np.zeros(z.shape[:-1])
    for i in range(4):
        s += _H3a[i] * np.exp(-np.sum(_H3A[i] * (z - _H3P[i]) ** 2, axis=-1))
    return -s


_H6A = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14], [3, 3.5, 1.7, 10, 17, 8],
                 [17, 8, 0.05, 10, 0.1, 14]], dtype=float)
_H6P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                        [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]], dtype=float)


def _f20(x):
    z = x[..., :6]
    s = np.zeros(z.shape[:-1])
    for i in range(4):
        s += _H3a[i] * np.exp(-np.sum(_H6A[i] * (z - _H6P[i]) ** 2, axis=-1))
    return -s


_SC = np.array([[4.0, 4.0, 4.0, 4.0], [1.0, 1.0, 1.0, 1.0], [8.0, 8.0, 8.0, 8.0], [6.0, 6.0, 6.0, 6.0],
                [3.0, 7.0, 3.0, 7.0], [2.0, 9.0, 2.0, 9.0], [5.0, 5.0, 3.0, 3.0], [8.0, 1.0, 8.0, 1.0],
                [6.0, 2.0, 6.0, 2.0], [7.0, 3.6, 7.0, 3.6]])
_SB = 0.1 * np.array([1.0, 2.0, 2.0, 4.0, 4.0, 6.0, 3.0, 7.0, 5.0, 5.0])


def _shekel(x, m):
    z = x[..., :4]
    s = np.zeros(z.shape[:-1])
    for i in range(m):
        s += 1.0 / (np.sum((z - _SC[i]) ** 2, axis=-1) + _SB[i])
    return -s


# name, dim, lb, ub, f*
CLASSIC = [
    ("F1_Sphere", 30, -100.0, 100.0, 0.0, lambda x: np.sum(x ** 2, axis=-1)),
    ("F2_Schwefel222", 30, -10.0, 10.0, 0.0, lambda x: np.sum(np.abs(x), axis=-1) + np.prod(np.abs(x), axis=-1)),
    ("F3_Schwefel12", 30, -100.0, 100.0, 0.0, lambda x: np.sum(np.cumsum(x, axis=-1) ** 2, axis=-1)),
    ("F4_Schwefel221", 30, -100.0, 100.0, 0.0, lambda x: np.max(np.abs(x), axis=-1)),
    ("F5_Rosenbrock", 30, -30.0, 30.0, 0.0,
     lambda x: np.sum(100 * (x[..., 1:] - x[..., :-1] ** 2) ** 2 + (x[..., :-1] - 1) ** 2, axis=-1)),
    ("F6_Step", 30, -100.0, 100.0, 0.0, lambda x: np.sum(np.floor(x + 0.5) ** 2, axis=-1)),
    ("F7_Quartic", 30, -1.28, 1.28, 0.0, _f7),
    ("F8_Schwefel226", 30, -500.0, 500.0, 418.9829 * 30 - 30 * 418.982887272433, lambda x: 418.9829 * 30 - np.sum(x * np.sin(np.sqrt(np.abs(x))), axis=-1)),
    ("F9_Rastrigin", 30, -5.12, 5.12, 0.0, lambda x: 10 * x.shape[-1] + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x), axis=-1)),
    ("F10_Ackley", 30, -32.0, 32.0, 0.0,
     lambda x: -20 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2, axis=-1) / x.shape[-1]))
     - np.exp(np.sum(np.cos(2 * np.pi * x), axis=-1) / x.shape[-1]) + 20 + np.e),
    ("F11_Griewank", 30, -600.0, 600.0, 0.0,
     lambda x: np.sum(x ** 2, axis=-1) / 4000 - np.prod(np.cos(x / np.sqrt(np.arange(1, x.shape[-1] + 1))), axis=-1) + 1),
    ("F12_Penalized1", 30, -50.0, 50.0, 0.0, _f12),
    ("F13_Penalized2", 30, -50.0, 50.0, 0.0, _f13),
    ("F14_Foxholes", 2, -65.536, 65.536, 0.9980038377944496, _f14),
    ("F15_Kowalik", 4, -5.0, 5.0, 0.0003074859878056041, _f15),
    ("F16_SixHumpCamel", 2, -5.0, 5.0, -1.031628453489877, _f16),
    ("F17_Branin", 2, -5.0, 10.0, 0.397887357729738, _f17),
    ("F18_GoldsteinPrice", 2, -2.0, 2.0, 3.0, _f18),
    ("F19_Hartmann3", 3, 0.0, 1.0, -3.8627797869493365, _f19),
    ("F20_Hartmann6", 6, 0.0, 1.0, -3.322368011391339, _f20),
    ("F21_Shekel5", 4, 0.0, 10.0, -10.153199679058231, lambda x: _shekel(x, 5)),
    ("F22_Shekel7", 4, 0.0, 10.0, -10.402940566818662, lambda x: _shekel(x, 7)),
    ("F23_Shekel10", 4, 0.0, 10.0, -10.536409816692005, lambda x: _shekel(x, 10)),
]


# --------------------------------------------------------------------------
# CEC2017 simple functions (F1, F3-F11), shifted + rotated
# NOTE: shift/rotation seeds are local (not the official ones), so absolute
# values differ from published CEC tables. Install `opfunu` for the full 29.
# --------------------------------------------------------------------------
class _ShiftRot:
    def __init__(self, fn, dim, seed, bias):
        rng = np.random.default_rng(seed)
        self.shift = rng.uniform(-80, 80, dim)
        a = rng.standard_normal((dim, dim))
        q, r = np.linalg.qr(a)
        self.rot = q * np.sign(np.diag(r))
        self.fn = fn
        self.dim = dim
        self.bias = bias

    def __call__(self, x):
        z = (x - self.shift) @ self.rot.T
        return self.fn(z) + self.bias


def _bent_cigar(z):
    return z[..., 0] ** 2 + 1e6 * np.sum(z[..., 1:] ** 2, axis=-1)


def _sum_pow(z):
    d = z.shape[-1]
    p = 2 + 4 * np.arange(d) / (d - 1)
    return np.sum(np.abs(z) ** p, axis=-1)


def _zakharov(z):
    d = z.shape[-1]
    w = np.arange(1, d + 1) * 0.5
    s = np.sum(w * z, axis=-1)
    return np.sum(z ** 2, axis=-1) + s ** 2 + s ** 4


def _rosen(z):
    return np.sum(100 * (z[..., 1:] - z[..., :-1] ** 2) ** 2 + (z[..., :-1] - 1) ** 2, axis=-1)


def _rastrigin(z):
    return np.sum(z ** 2 - 10 * np.cos(2 * np.pi * z) + 10, axis=-1)


def _schaffer(z):
    d = z.shape[-1]
    z1 = z
    z2 = np.roll(z, -1, axis=-1)
    g = 0.5 + (np.sin(np.sqrt(z1 ** 2 + z2 ** 2)) ** 2 - 0.5) / (1 + 0.001 * (z1 ** 2 + z2 ** 2)) ** 2
    return np.sum(g, axis=-1)


def _lunacek(z):
    dim = z.shape[-1]
    mu0 = 2.5
    d0 = 1.0
    s = 1 - 1 / (2 * np.sqrt(dim + 20) - 8.2)
    mu1 = -np.sqrt((mu0 ** 2 - d0) / s)
    x = z
    term1 = np.sum((x - mu0) ** 2, axis=-1)
    term2 = d0 + s * np.sum((x - mu1) ** 2, axis=-1)
    return np.minimum(term1, term2) + 10 * (dim - np.sum(np.cos(2 * np.pi * (x - mu0)), axis=-1))


def _ncr(z):
    zz = np.where(np.abs(z) > 0.5, 0.5 * np.round(2 * z), z)
    return np.sum(zz ** 2 - 10 * np.cos(2 * np.pi * zz) + 10, axis=-1)


def _levy(z):
    d = z.shape[-1]
    w = 1 + z / 4.0
    s = np.sin(np.pi * w[..., 0]) ** 2
    s = s + np.sum((w[..., :-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[..., :-1] + 1) ** 2), axis=-1)
    s = s + (w[..., -1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[..., -1]) ** 2)
    return s


def _schwefel(z):
    return 418.9829 * z.shape[-1] - np.sum(z * np.sin(np.sqrt(np.abs(z))), axis=-1)


_SR_DEFS = [
    ("BentCigar", _bent_cigar),
    ("Zakharov", _zakharov),
    ("Rosenbrock", _rosen),
    ("Rastrigin", _rastrigin),
    ("Schaffer", _schaffer),
    ("Lunacek", _lunacek),
    ("NCRastrigin", _ncr),
    ("Levy", _levy),
    ("Schwefel", _schwefel),
]


def shifted_rotated_set(dim=30, seed=20170):
    """Built-in fallback: 9 shifted+rotated functions (bias 0, bounds [-100,100]).
    Not the official CEC2017 seeds -- use only when opfunu is unavailable."""
    out = []
    for k, (name, fn) in enumerate(_SR_DEFS):
        out.append((f"SR_{name}", dim, -100.0, 100.0, 0.0, _ShiftRot(fn, dim, seed + 37 * k, 0.0)))
    return out


def has_opfunu():
    try:
        import opfunu  # noqa: F401
        return True
    except Exception:
        return False


def cec2017_all(dim=30):
    """Official CEC2017 29-function suite (F1, F3-F30) through the opfunu package.

    opfunu labels its 29 classes sequentially F1..F29 (F2 there is the shifted/rotated
    Zakharov function).  The official CEC2017 numbering skips F2, so opfunu F_k (k >= 2)
    is reported here under its official number F_{k+1}: F1, F3..F30, biases 100..2900.
    """
    try:
        from opfunu.cec_based import cec2017 as m17
    except Exception:
        import opfunu.cec_based.cec2017 as m17
    out = []
    for i in list(range(1, 30)):
        cls = getattr(m17, f"F{i}2017", None)
        if cls is None:
            continue
        inst = cls(ndim=dim)
        official = i if i == 1 else i + 1

        def f(x, _inst=inst):
            X = np.atleast_2d(np.asarray(x, dtype=float))
            return np.array([float(_inst.evaluate(row)) for row in X])

        fg = getattr(inst, "f_global", None)
        out.append((f"CEC17_F{official}", dim, -100.0, 100.0, float(fg) if fg is not None else 0.0, f))
    return out


def get_suite(which="all", dim=30, use_opfunu=None):
    """which: 'classic' | 'cec' | 'all'. use_opfunu=None -> auto-detect."""
    if use_opfunu is None:
        use_opfunu = has_opfunu()
    out = []
    if which in ("classic", "all"):
        out += CLASSIC
    if which in ("cec", "all"):
        out += cec2017_all(dim) if use_opfunu else shifted_rotated_set(dim)
    return out


if __name__ == "__main__":
    print("opfunu available:", has_opfunu())
    rng = np.random.default_rng(0)
    for name, dim, lb, ub, fstar, fn in get_suite("all"):
        x = rng.uniform(lb, ub, size=(5, dim))
        v = fn(x)
        assert v.shape == (5,), (name, v.shape)
        print(f"{name:22s} dim={dim:3d} f*={fstar:12.4f} sample={v[0]:.4e}")
