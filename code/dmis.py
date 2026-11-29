"""One-step DMIS residual for the committor (design Section 1.2), shared by the linear and the network code.

    xt = x + (b(x) + sqrt2 a) h + sqrt2 xi sqrt(h),   z = exp(-a.xi sqrt(h) - |a|^2 h/2),
    r  = z (q(xt) + C) - (q(x) + C),   q(xt) = 0 on A, 1 on B;  a = sqrt2 grad q / (q + C), clipped at |a| <= 0.5/sqrt(h).

A step that leaves the box is reflected back (no-flux). Everything here is numpy; the network code has its own torch copy.
"""
import numpy as np

SIG = np.sqrt(2.0)


def reflect(S, x):
    (x0, x1), (y0, y1) = S.box
    out = x.copy()
    for k, (lo, hi) in enumerate(((x0, x1), (y0, y1))):
        v = out[..., k]
        v = np.where(v < lo, 2 * lo - v, v)
        v = np.where(v > hi, 2 * hi - v, v)
        out[..., k] = np.clip(v, lo, hi)
    return out


def control(S, q, gradq, C, h, clip=0.5):
    a = SIG * gradq / (q + C)[..., None]
    amax = clip / np.sqrt(h)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a * np.minimum(1.0, amax / np.maximum(n, 1e-300))


def step(S, x, a, xi, h):
    """xt and z for points x (n,2), control a (n,2), normals xi (..., n, 2) broadcast over leading axes."""
    xt = x + (S.drift(x) + SIG * a) * h + SIG * xi * np.sqrt(h)
    z = np.exp(-(a * xi).sum(-1) * np.sqrt(h) - 0.5 * (a * a).sum(-1) * h)
    return reflect(S, xt), z


class GridInterp:
    """bilinear interpolation of a reference committor on its cell-centered grid, with q = 0/1 inside A/B."""

    def __init__(self, S, xs, ys, q):
        self.S, self.xs, self.ys, self.q = S, xs, ys, q
        self.dx = xs[1] - xs[0]

    def __call__(self, x):
        xs, ys, q, dx = self.xs, self.ys, self.q, self.dx
        fx = np.clip((x[..., 0] - xs[0]) / dx, 0, len(xs) - 1 - 1e-9)
        fy = np.clip((x[..., 1] - ys[0]) / dx, 0, len(ys) - 1 - 1e-9)
        i, j = fx.astype(int), fy.astype(int)
        tx, ty = fx - i, fy - j
        v = ((1 - tx) * (1 - ty) * q[i, j] + tx * (1 - ty) * q[i + 1, j]
             + (1 - tx) * ty * q[i, j + 1] + tx * ty * q[i + 1, j + 1])
        v = np.where(self.S.inA(x), 0.0, v)
        return np.where(self.S.inB(x), 1.0, v)

    def grad(self, x):
        xs, ys, q, dx = self.xs, self.ys, self.q, self.dx
        fx = np.clip((x[..., 0] - xs[0]) / dx, 0, len(xs) - 1 - 1e-9)
        fy = np.clip((x[..., 1] - ys[0]) / dx, 0, len(ys) - 1 - 1e-9)
        i, j = fx.astype(int), fy.astype(int)
        tx, ty = fx - i, fy - j
        gx = ((1 - ty) * (q[i + 1, j] - q[i, j]) + ty * (q[i + 1, j + 1] - q[i, j + 1])) / dx
        gy = ((1 - tx) * (q[i, j + 1] - q[i, j]) + tx * (q[i + 1, j + 1] - q[i + 1, j])) / dx
        return np.stack([gx, gy], -1)
