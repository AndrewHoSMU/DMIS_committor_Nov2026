"""The three non-overdamped systems of arXiv:2604.13213 (Section H.2.1), in a common form

    dX = b(t, X) dt + sigma dW,   X in R^2, W in R^m, sigma a constant 2 x m matrix, D = sigma sigma^T / 2.

  udw  : underdamped 1D double well, state (x, v): dx = v dt, dv = (-4x(x^2-1) - v) dt + sqrt2 dW  (gamma = kT = 1),
         m = 1, A = {H < 0.3, x < 0}, B = {H < 0.3, x > 0}, H = v^2/2 + (x^2-1)^2; stationary density exp(-H).
  ms   : Maier-Stein, dX = (u - u^3 - 10 u v^2, -(1+u^2) v) dt + sqrt(0.1) dW, m = 2, discs of radius 0.025 at (+-1, 0).
  ptw  : periodically driven triple-well, dX = (-grad(V_TW/4) + 1.4 cos(2 pi t/1.8) (-y, x)) dt + sqrt(0.1) dW, m = 2,
         period 1.8, discs at (+-1, 0). The committor q(t, x) is periodic in t and solves d_t q + L_t q = 0.

The boxes are not given in the paper; they are read off its figures (udw: ellipse positions and sizes in Fig. 2;
ms and ptw: aspect of the panels of Figs 3 and 5 with A, B at the known positions). `box` is the computational
box (reflection / no-flux), `ebox` the box the errors are reported on (the paper's).

Drift functions take (t, x) with x of shape (..., 2) and work for numpy and torch (xp = np or torch).
"""
import math
import numpy as np

import systems


class GSystem:
    def __init__(self, name, drift, sigma, box, inA, inB, dA, dB, period=None, U=None, Umin=0.0, ebox=None, nA=None, nB=None):
        self.name, self._drift, self.sigma = name, drift, np.asarray(sigma, float)
        self.box, self.period = box, period
        self.ebox = ebox or box                  # the box the errors are measured on (the paper's); box may be larger
        self._inA, self._inB, self._dA, self._dB = inA, inB, dA, dB
        self._nA, self._nB = nA, nB              # outward unit normals of the set boundaries (for the bridge correction)
        self._U, self.Umin = U, Umin
        self.m = self.sigma.shape[1]
        self.D = 0.5 * self.sigma @ self.sigma.T
        self.dlog = None      # set_dlog(eps): use log(1 + d/eps) instead of the distance d in lam, mu (2D log profile at a disc)

    def set_dlog(self, eps):
        self.dlog = eps

    def drift(self, t, x, xp=np):
        return self._drift(t, x, xp)

    def inA(self, x):
        return self._inA(x, np)

    def inB(self, x):
        return self._inB(x, np)

    def inAB(self, x):
        return self.inA(x) | self.inB(x)

    def dA(self, x, xp=np):
        d = self._dA(x, xp)
        return xp.log1p(d / self.dlog) if self.dlog else d

    def dB(self, x, xp=np):
        d = self._dB(x, xp)
        return xp.log1p(d / self.dlog) if self.dlog else d

    def has_U(self):
        return self._U is not None

    def U(self, x, xp=np):
        return self._U(x, xp)

    def normal_var(self, x, xp=np):
        """n^T sigma sigma^T n for the outward unit normals n of A and B at the boundary point nearest to x:
        the noise variance per unit time across the set boundary (Brownian-bridge absorption probability)."""
        SS = self.sigma @ self.sigma.T
        out = []
        for nf in (self._nA, self._nB):
            n = nf(x, xp)
            if xp is np:
                out.append(np.einsum("...i,ij,...j->...", n, SS, n))
            else:
                M = xp.as_tensor(SS, dtype=x.dtype, device=x.device)
                out.append(((n @ M) * n).sum(-1))
        return out

    def raw_dist(self, x, xp=np):
        """Euclidean-type distances to A and B (without the log option)."""
        return self._dA(x, xp), self._dB(x, xp)

    def lam(self, x, xp=np):
        a, b = self.dA(x, xp), self.dB(x, xp)
        return a / _clampmin(a + b, 1e-300, xp)

    def mu(self, x, xp=np):
        a, b = self.dA(x, xp), self.dB(x, xp)
        return a * b / _clampmin(a + b, 1e-300, xp)

    def grad_lam_mu(self, x, eps=1e-6):
        """numpy finite-difference gradients of lam and mu (for the linear control variate)."""
        gl, gm = np.zeros_like(x), np.zeros_like(x)
        for k in range(2):
            e = np.zeros(2); e[k] = eps
            gl[..., k] = (self.lam(x + e) - self.lam(x - e)) / (2 * eps)
            gm[..., k] = (self.mu(x + e) - self.mu(x - e)) / (2 * eps)
        return gl, gm


def _clampmin(a, m, xp):
    return xp.maximum(a, m) if xp is np else a.clamp(min=m)


def _maxzero(a, xp):
    return np.maximum(a, 0.0) if xp is np else a.clamp(min=0.0)


# ---------------------------------------------------------------- underdamped double well
def _H(x, xp):
    return 0.5 * x[..., 1] ** 2 + (x[..., 0] ** 2 - 1) ** 2


def _udw_drift(t, x, xp):
    q, v = x[..., 0], x[..., 1]
    return xp.stack([v, -4 * q * (q * q - 1) - v], -1)


def _udw_inA(x, xp):
    return (_H(x, xp) < 0.3) & (x[..., 0] < 0)


def _udw_inB(x, xp):
    return (_H(x, xp) < 0.3) & (x[..., 0] > 0)


def _udw_dA(x, xp):      # 0 exactly on A, positive elsewhere (H excess plus the distance across x = 0)
    return _maxzero(_H(x, xp) - 0.3, xp) + _maxzero(x[..., 0], xp)


def _udw_dB(x, xp):
    return _maxzero(_H(x, xp) - 0.3, xp) + _maxzero(-x[..., 0], xp)


def _udw_normal(x, xp):          # unit normal of the H level set, grad H / |grad H|
    q, v = x[..., 0], x[..., 1]
    g = xp.stack([4 * q * (q * q - 1), v], -1)
    n = xp.sqrt((g * g).sum(-1))
    return g / _clampmin(n, 1e-300, xp)[..., None]


# ---------------------------------------------------------------- Maier-Stein
def _ms_drift(t, x, xp):
    u, v = x[..., 0], x[..., 1]
    return xp.stack([u - u ** 3 - 10.0 * u * v * v, -(1 + u * u) * v], -1)


def _disc(center, rad):
    c = np.asarray(center, float)

    def inside(x, xp):
        cc = c if xp is np else _tt(xp, x, c)
        return ((x - cc) ** 2).sum(-1) <= rad * rad

    def dist(x, xp):
        cc = c if xp is np else _tt(xp, x, c)
        return _maxzero(xp.sqrt(((x - cc) ** 2).sum(-1)) - rad, xp)

    def normal(x, xp):
        cc = c if xp is np else _tt(xp, x, c)
        d = x - cc
        n = xp.sqrt((d * d).sum(-1))
        return d / _clampmin(n, 1e-300, xp)[..., None]

    return inside, dist, normal


def _tt(xp, like, arr):
    return xp.as_tensor(arr, dtype=like.dtype, device=like.device)


# ---------------------------------------------------------------- periodically driven triple well
_TW_K = 10

def _ptw_drift(t, x, xp):
    X, Y = x[..., 0], x[..., 1]
    if xp is np:
        g = systems._tw_grad(X, Y)
    else:
        e1 = xp.exp(-X ** 2 - (Y - 1 / 3) ** 2); e2 = xp.exp(-X ** 2 - (Y - 5 / 3) ** 2)
        e3 = xp.exp(-(X - 1) ** 2 - Y ** 2); e4 = xp.exp(-(X + 1) ** 2 - Y ** 2)
        gx = (3 * e1 * (-2 * X) - 3 * e2 * (-2 * X) - 5 * e3 * (-2 * (X - 1)) - 5 * e4 * (-2 * (X + 1)) + 0.8 * X ** 3)
        gy = (3 * e1 * (-2 * (Y - 1 / 3)) - 3 * e2 * (-2 * (Y - 5 / 3)) - 5 * e3 * (-2 * Y) - 5 * e4 * (-2 * Y)
              + 0.8 * (Y - 1 / 3) ** 3)
        g = xp.stack([gx, gy], -1)
    # t: a float, or an array / tensor of shape x.shape[:-1] (one phase per point)
    if hasattr(t, "shape") and t.ndim > 0:
        c = 1.4 * xp.cos(2 * math.pi * t / 1.8)
        c = c[..., None]
    else:
        c = 1.4 * math.cos(2 * math.pi * float(t) / 1.8)
    return -g / 4 + c * xp.stack([-Y, X], -1)


_inA_ms, _dA_ms, _nA_ms = _disc((-1.0, 0.0), 0.025)
_inB_ms, _dB_ms, _nB_ms = _disc((1.0, 0.0), 0.025)

SYSTEMS = {
    # udw: the committor on the paper's box [-2,2]x[-4,4] depends on the box boundary condition at the 4e-3 level
    # (corners with |b| ~ 30); computing on [-3,3]x[-6,6] makes the inner solution box-independent to 7e-4.
    "udw": GSystem("udw", _udw_drift, [[0.0], [math.sqrt(2.0)]], ((-3.0, 3.0), (-6.0, 6.0)),
                   _udw_inA, _udw_inB, _udw_dA, _udw_dB, U=_H, Umin=0.0, ebox=((-2.0, 2.0), (-4.0, 4.0)),
                   nA=_udw_normal, nB=_udw_normal),
    "ms": GSystem("ms", _ms_drift, math.sqrt(0.1) * np.eye(2), ((-1.5, 1.5), (-1.85, 1.85)),
                  _inA_ms, _inB_ms, _dA_ms, _dB_ms, nA=_nA_ms, nB=_nB_ms),
    "ptw": GSystem("ptw", _ptw_drift, math.sqrt(0.1) * np.eye(2), ((-2.0, 2.0), (-2.0, 3.0)),
                   _inA_ms, _inB_ms, _dA_ms, _dB_ms, period=1.8, nA=_nA_ms, nB=_nB_ms),
}


def get(name):
    return SYSTEMS[name]


if __name__ == "__main__":
    import torch
    rng = np.random.default_rng(0)
    for name, S in SYSTEMS.items():
        x = rng.uniform(-1, 1, size=(4, 2))
        t = 0.37
        bn = S.drift(t, x)
        bt = S.drift(torch.tensor(t, dtype=torch.float64), torch.tensor(x), torch).numpy()
        print(name, "m =", S.m, "|b| max", np.abs(bn).max().round(3), "numpy-torch", np.abs(bn - bt).max(),
              "lam at A,B-ish:", S.lam(np.array([[-1.0, 0.0], [1.0, 0.0]])), "mu:", S.mu(np.array([[0.0, 0.0]])))
