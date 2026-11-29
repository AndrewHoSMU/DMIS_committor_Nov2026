"""The three overdamped Langevin systems of arXiv:2604.13213 (Section H.2.1).

Scaled potential U = V / (k_B T); dynamics dX = -grad U dt + sqrt(2) dW, stationary density rho ~ exp(-U).
A and B are discs of radius `rad` about the given centers; `box` is the computational domain (the paper does not
state its box; these are the extents of its figures).
"""
import numpy as np


class System:
    def __init__(self, name, V, gradV, hessV, kT, A, B, box, rad=0.025):
        self.name, self._V, self._gradV, self._hessV, self.kT = name, V, gradV, hessV, kT
        self.A, self.B, self.box, self.rad = np.asarray(A, float), np.asarray(B, float), box, rad

    # scaled potential and derivatives; x has shape (..., 2)
    def U(self, x):
        return self._V(x[..., 0], x[..., 1]) / self.kT

    def gradU(self, x):
        return self._gradV(x[..., 0], x[..., 1]) / self.kT

    def hessU(self, x):
        return self._hessV(x[..., 0], x[..., 1]) / self.kT

    def drift(self, x):
        return -self.gradU(x)

    def Umin(self):
        if not hasattr(self, "_Umin"):
            (x0, x1), (y0, y1) = self.box
            X, Y = np.meshgrid(np.linspace(x0, x1, 801), np.linspace(y0, y1, 801), indexing="ij")
            self._Umin = float(self.U(np.stack([X, Y], -1)).min())
        return self._Umin

    def dA(self, x):
        return np.maximum(np.linalg.norm(x - self.A, axis=-1) - self.rad, 0.0)

    def dB(self, x):
        return np.maximum(np.linalg.norm(x - self.B, axis=-1) - self.rad, 0.0)

    def inA(self, x):
        return np.linalg.norm(x - self.A, axis=-1) <= self.rad

    def inB(self, x):
        return np.linalg.norm(x - self.B, axis=-1) <= self.rad

    def lam(self, x):
        """geometric guess: 0 on A, 1 on B."""
        a, b = self.dA(x), self.dB(x)
        return a / np.maximum(a + b, 1e-300)

    def mu(self, x):
        """vanishes on A and B."""
        a, b = self.dA(x), self.dB(x)
        return a * b / np.maximum(a + b, 1e-300)

    def _grad_d(self, x, center):
        v = x - center
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        return np.where(n > self.rad, v / np.maximum(n, 1e-300), 0.0)

    def grad_lam(self, x):
        a, b = self.dA(x)[..., None], self.dB(x)[..., None]
        ga, gb = self._grad_d(x, self.A), self._grad_d(x, self.B)
        return (b * ga - a * gb) / np.maximum(a + b, 1e-300) ** 2

    def grad_mu(self, x):
        a, b = self.dA(x)[..., None], self.dB(x)[..., None]
        ga, gb = self._grad_d(x, self.A), self._grad_d(x, self.B)
        return (b * b * ga + a * a * gb) / np.maximum(a + b, 1e-300) ** 2


# ---------------------------------------------------------------- triple well (eq. 321)
def _tw(x, y):
    return (3 * np.exp(-x**2 - (y - 1 / 3) ** 2) - 3 * np.exp(-x**2 - (y - 5 / 3) ** 2)
            - 5 * np.exp(-(x - 1) ** 2 - y**2) - 5 * np.exp(-(x + 1) ** 2 - y**2)
            + 0.2 * x**4 + 0.2 * (y - 1 / 3) ** 4)


def _tw_grad(x, y):
    e1 = np.exp(-x**2 - (y - 1 / 3) ** 2); e2 = np.exp(-x**2 - (y - 5 / 3) ** 2)
    e3 = np.exp(-(x - 1) ** 2 - y**2); e4 = np.exp(-(x + 1) ** 2 - y**2)
    gx = (3 * e1 * (-2 * x) - 3 * e2 * (-2 * x) - 5 * e3 * (-2 * (x - 1)) - 5 * e4 * (-2 * (x + 1)) + 0.8 * x**3)
    gy = (3 * e1 * (-2 * (y - 1 / 3)) - 3 * e2 * (-2 * (y - 5 / 3)) - 5 * e3 * (-2 * y) - 5 * e4 * (-2 * y)
          + 0.8 * (y - 1 / 3) ** 3)
    return np.stack([gx, gy], -1)


def _gauss_hess(c, ax, ay, x, y):
    """Hessian of c*exp(-(x-ax)^2-(y-ay)^2)."""
    e = c * np.exp(-(x - ax) ** 2 - (y - ay) ** 2)
    dx, dy = -2 * (x - ax), -2 * (y - ay)
    return e * (dx * dx - 2), e * dx * dy, e * (dy * dy - 2)


def _tw_hess(x, y):
    hxx = hxy = hyy = 0.0
    for c, ax, ay in [(3, 0, 1 / 3), (-3, 0, 5 / 3), (-5, 1, 0), (-5, -1, 0)]:
        a, b, c2 = _gauss_hess(c, ax, ay, x, y)
        hxx = hxx + a; hxy = hxy + b; hyy = hyy + c2
    hxx = hxx + 2.4 * x**2; hyy = hyy + 2.4 * (y - 1 / 3) ** 2
    return np.stack([np.stack([hxx, hxy], -1), np.stack([hxy, hyy], -1)], -2)


# ---------------------------------------------------------------- Müller-Brown (eq. 322)
_MB = [(-200, -1, 0, -10, 1, 0), (-100, -1, 0, -10, 0, 0.5),
       (-170, -6.5, 11, -6.5, -0.5, 1.5), (15, 0.7, 0.6, 0.7, -1, 1)]
# terms  A exp(a (x-x0)^2 + b (x-x0)(y-y0) + c (y-y0)^2)


def _mb_terms(x, y):
    for A, a, b, c, x0, y0 in _MB:
        dx, dy = x - x0, y - y0
        e = A * np.exp(a * dx * dx + b * dx * dy + c * dy * dy)
        px, py = 2 * a * dx + b * dy, b * dx + 2 * c * dy
        yield e, px, py, a, b, c


def _mb(x, y):
    return sum(e for e, *_ in _mb_terms(x, y))


def _mb_grad(x, y):
    gx = sum(e * px for e, px, py, *_ in _mb_terms(x, y))
    gy = sum(e * py for e, px, py, *_ in _mb_terms(x, y))
    return np.stack([gx, gy], -1)


def _mb_hess(x, y):
    hxx = sum(e * (px * px + 2 * a) for e, px, py, a, b, c in _mb_terms(x, y))
    hxy = sum(e * (px * py + b) for e, px, py, a, b, c in _mb_terms(x, y))
    hyy = sum(e * (py * py + 2 * c) for e, px, py, a, b, c in _mb_terms(x, y))
    return np.stack([np.stack([hxx, hxy], -1), np.stack([hxy, hyy], -1)], -2)


def _rmb(x, y):
    return _mb(x, y) + 9 * np.sin(10 * np.pi * x) * np.sin(10 * np.pi * y)


def _rmb_grad(x, y):
    g = _mb_grad(x, y)
    k = 10 * np.pi
    g[..., 0] += 9 * k * np.cos(k * x) * np.sin(k * y)
    g[..., 1] += 9 * k * np.sin(k * x) * np.cos(k * y)
    return g


def _rmb_hess(x, y):
    H = _mb_hess(x, y)
    k = 10 * np.pi
    H[..., 0, 0] += -9 * k * k * np.sin(k * x) * np.sin(k * y)
    H[..., 1, 1] += -9 * k * k * np.sin(k * x) * np.sin(k * y)
    c = 9 * k * k * np.cos(k * x) * np.cos(k * y)
    H[..., 0, 1] += c; H[..., 1, 0] += c
    return H


SYSTEMS = {
    "tw": System("tw", _tw, _tw_grad, _tw_hess, 0.5, (-1.0, 0.0), (1.0, 0.0), ((-2.0, 2.0), (-1.0, 2.5))),
    "mb": System("mb", _mb, _mb_grad, _mb_hess, 10.0, (-0.558, 1.442), (0.623, 0.028), ((-1.5, 1.2), (-0.2, 2.0))),
    "rmb": System("rmb", _rmb, _rmb_grad, _rmb_hess, 15.0, (-0.57, 1.43), (0.56, 0.044), ((-1.5, 1.2), (-0.2, 2.0))),
}


def get(name):
    return SYSTEMS[name]


if __name__ == "__main__":
    # finite-difference check of the gradients and Hessians
    rng = np.random.default_rng(0)
    for name, S in SYSTEMS.items():
        x = rng.uniform(-1, 1.5, size=(5, 2))
        eps = 1e-6
        g_fd = np.stack([(S.U(x + eps * np.eye(2)[i]) - S.U(x - eps * np.eye(2)[i])) / (2 * eps) for i in range(2)], -1)
        H_fd = np.stack([(S.gradU(x + eps * np.eye(2)[i]) - S.gradU(x - eps * np.eye(2)[i])) / (2 * eps) for i in range(2)], -2)
        print(name, "grad err", np.abs(g_fd - S.gradU(x)).max(), "hess err", np.abs(H_fd - S.hessU(x)).max(),
              "min of U at A,B:", S.U(S.A), S.U(S.B), "|gradU| at A,B:", np.linalg.norm(S.gradU(S.A)), np.linalg.norm(S.gradU(S.B)))
