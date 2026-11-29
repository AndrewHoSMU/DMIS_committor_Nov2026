"""Linear ansatz for the committor with the one-step DMIS loss (design Sections 1.4 and 3).

    q(x) = lam(x) + mu(x) sum_l c_l E_l(x),   E_l = tensor-product hats on an n x n grid over the box.

Row for a point x and a draw (xi, weight w):  r/h = [ z mu(xt) E(xt) - mu(x) E(x) ] . c / h + [ z (lam(xt) + C) - (lam(x) + C) ] / h.
Two estimators of the least-squares problem  min_c sum_x |E_xi r|^2 / h^2 :
  'quad' : E_xi by tensor Gauss-Hermite (n_q^2 nodes), a = 0 (the mean does not depend on a) -> plain normal equations.
  'mc'   : K independent draws per point, control a (or 0), U-statistic normal matrix
           N = sum_x (1/(K(K-1))) sum_{i != j} A_i^T A_j,  rhs likewise.
Dead columns (hats no row touches) are dropped; a relative ridge `ridge` * trace/J is added.
"""
import os, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import systems, reference, dmis

HERE = os.path.dirname(os.path.abspath(__file__))


class _Grid:
    def __init__(self, S, n):
        (x0, x1), (y0, y1) = S.box
        self.nx = n
        self.ny = int(round(n * (y1 - y0) / (x1 - x0)))
        self.dx, self.dy = (x1 - x0) / self.nx, (y1 - y0) / self.ny
        self.x0, self.y0 = x0, y0

    def _cell(self, x):
        fx = np.clip((x[:, 0] - self.x0) / self.dx, 0, self.nx - 1e-12)
        fy = np.clip((x[:, 1] - self.y0) / self.dy, 0, self.ny - 1e-12)
        i, j = np.minimum(fx.astype(int), self.nx - 1), np.minimum(fy.astype(int), self.ny - 1)
        return i, j, fx - i, fy - j

    def _assemble(self, x, cols, vals, scale):
        s = np.ones(len(x)) if scale is None else scale
        rows = np.repeat(np.arange(len(x)), cols.shape[1])
        return sp.csr_matrix(((vals * s[:, None]).ravel(), (rows, cols.ravel())), shape=(len(x), self.J))


class Hats(_Grid):
    """tensor-product piecewise-linear hats, nodes (nx+1) x (ny+1)."""

    def __init__(self, S, n):
        super().__init__(S, n)
        self.J = (self.nx + 1) * (self.ny + 1)

    def _cols(self, i, j):
        w = self.ny + 1
        return np.stack([i * w + j, (i + 1) * w + j, i * w + j + 1, (i + 1) * w + j + 1], 1)

    def design(self, x, scale=None):
        i, j, tx, ty = self._cell(x)
        vals = np.stack([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty], 1)
        return self._assemble(x, self._cols(i, j), vals, scale)

    def design_grad(self, x, scale=None):
        i, j, tx, ty = self._cell(x)
        gx = np.stack([-(1 - ty), (1 - ty), -ty, ty], 1) / self.dx
        gy = np.stack([-(1 - tx), -tx, (1 - tx), tx], 1) / self.dy
        return self._assemble(x, self._cols(i, j), gx, scale), self._assemble(x, self._cols(i, j), gy, scale)


def _bspline(t):
    """uniform cubic B-spline b(t) and b'(t) on |t| < 2 (t array)."""
    a = np.abs(t)
    b = np.where(a < 1, 2 / 3 - a**2 + a**3 / 2, np.where(a < 2, (2 - a) ** 3 / 6, 0.0))
    db = np.where(a < 1, -2 * a + 1.5 * a**2, np.where(a < 2, -0.5 * (2 - a) ** 2, 0.0)) * np.sign(t)
    return b, db


class Bsplines(_Grid):
    """tensor-product uniform cubic B-splines; knots extended one cell beyond the box, (nx+3) x (ny+3) functions."""

    def __init__(self, S, n):
        super().__init__(S, n)
        self.J = (self.nx + 3) * (self.ny + 3)

    def _parts(self, x):
        i, j, tx, ty = self._cell(x)
        w = self.ny + 3
        offs = np.array([-1, 0, 1, 2])
        bx, dbx = _bspline(tx[:, None] - offs[None, :])        # (n,4) basis centered at i+off, local coord tx - off
        by, dby = _bspline(ty[:, None] - offs[None, :])
        ci = (i[:, None] + offs[None, :] + 1)                    # shift by 1 for the extended knot at -1
        cj = (j[:, None] + offs[None, :] + 1)
        cols = (ci[:, :, None] * w + cj[:, None, :]).reshape(len(x), 16)
        return cols, bx, dbx, by, dby

    def design(self, x, scale=None):
        cols, bx, dbx, by, dby = self._parts(x)
        vals = (bx[:, :, None] * by[:, None, :]).reshape(len(x), 16)
        return self._assemble(x, cols, vals, scale)

    def design_grad(self, x, scale=None):
        cols, bx, dbx, by, dby = self._parts(x)
        gx = (dbx[:, :, None] * by[:, None, :]).reshape(len(x), 16) / self.dx
        gy = (bx[:, :, None] * dby[:, None, :]).reshape(len(x), 16) / self.dy
        return self._assemble(x, cols, gx, scale), self._assemble(x, cols, gy, scale)


BASES = {"hats": Hats, "bsp": Bsplines}


def points_uniform(S, m, jitter=None, rng=None):
    """m x m' cell-centered grid on the box outside A, B (m' keeps the cells square); jitter in [0,1) cells optional."""
    (x0, x1), (y0, y1) = S.box
    mx, my = m, int(round(m * (y1 - y0) / (x1 - x0)))
    xs = x0 + (x1 - x0) * (np.arange(mx) + 0.5) / mx
    ys = y0 + (y1 - y0) * (np.arange(my) + 0.5) / my
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X, Y], -1).reshape(-1, 2)
    if jitter is not None:
        P = P + (rng.uniform(-0.5, 0.5, P.shape) * jitter) * np.array([(x1 - x0) / mx, (y1 - y0) / my])
    return P[~(S.inA(P) | S.inB(P))]


def rows(S, hats, x, a, xi, h, C, cv=False):
    """sparse A (rows of (z mu(xt) E(xt) - mu(x) E(x)) / h) and vector b (= (z (lam(xt)+C) - (lam(x)+C)) / h).

    cv=True subtracts the additive control variate, the O(sqrt h) term of each row and of b:
        (sigma grad(mu E_l) - mu E_l a) . xi / sqrt h     and     (sigma grad lam - (lam + C) a) . xi / sqrt h.
    """
    xt, z = dmis.step(S, x, a, xi, h)
    A = (hats.design(xt, z * S.mu(xt)) - hats.design(x, S.mu(x))) / h
    b = (z * (S.lam(xt) + C) - (S.lam(x) + C)) / h
    if cv:
        mu, lam = S.mu(x), S.lam(x)
        gmu, glam = S.grad_mu(x), S.grad_lam(x)
        axi = (a * xi).sum(-1)
        Dx, Dy = hats.design_grad(x, dmis.SIG * mu)
        cvA = (hats.design(x, dmis.SIG * (gmu * xi).sum(-1) - mu * axi) + Dx.multiply(xi[:, [0]]) + Dy.multiply(xi[:, [1]]))
        A = A - cvA / np.sqrt(h)
        b = b - (dmis.SIG * (glam * xi).sum(-1) - (lam + C) * axi) / np.sqrt(h)
    return A, b


def row_weights(S, x, wmode):
    """per-point weight of the squared residual:
    'uniform' = 1;  'drift' = 1/max(1, |b|/10)^2;  'boltz:T:floor' = max(exp(-(U - U_min)/T), floor)."""
    if wmode == "uniform":
        return np.ones(len(x))
    if wmode == "drift":
        return 1.0 / np.maximum(1.0, np.linalg.norm(S.drift(x), axis=-1) / 10.0) ** 2
    if wmode.startswith("boltz:"):
        _, T, floor = wmode.split(":")
        return np.maximum(np.exp(-(S.U(x) - S.Umin()) / float(T)), float(floor))
    if wmode.startswith("reac:"):            # 'reac:T:floor', tempered reactive density with REF_Q (oracle q) or lam
        _, T, floor = wmode.split(":")
        q = REF_Q(x) if REF_Q is not None else S.lam(x)
        w = np.exp(-(S.U(x) - S.Umin()) / float(T)) * q * (1 - q)
        return np.maximum(w / w.max(), float(floor))
    if wmode.startswith("cut:"):             # 'cut:kappa:T': boltz T weight, zero where |b| sqrt(h)/sigma > kappa
        _, kappa, T = wmode.split(":")
        w = np.exp(-(S.U(x) - S.Umin()) / float(T))
        return w * (np.linalg.norm(S.drift(x), axis=-1) * np.sqrt(ROW_H) / dmis.SIG <= float(kappa))
    raise ValueError(wmode)


REF_Q = None      # optional callable q(x) used by the 'reac' weights (set by the calling script)
ROW_H = 1e-4      # step used by the 'cut' weights (set by fit)


def normal_quad(S, hats, x, h, C, n_q=16, wmode="uniform"):
    nodes, w = np.polynomial.hermite_e.hermegauss(n_q)
    w = w / w.sum()
    Abar = sp.csr_matrix((len(x), hats.J)); bbar = np.zeros(len(x))
    a0 = np.zeros_like(x)
    for p in range(n_q):
        for r in range(n_q):
            xi = np.stack([np.full(len(x), nodes[p]), np.full(len(x), nodes[r])], -1)
            A, b = rows(S, hats, x, a0, xi, h, C)
            Abar = Abar + (w[p] * w[r]) * A; bbar += (w[p] * w[r]) * b
    sw = np.sqrt(row_weights(S, x, wmode))
    Abar = sp.diags(sw) @ Abar; bbar = sw * bbar
    return (Abar.T @ Abar).tocsr(), -(Abar.T @ bbar), Abar, bbar


def normal_mc(S, hats, x, h, C, K, a, rng, cv=False, wmode="uniform"):
    """U-statistic normal equations with K draws per point; a (n,2) is the (detached) control."""
    Abar = sp.csr_matrix((len(x), hats.J)); bbar = np.zeros(len(x))
    D = sp.csr_matrix((hats.J, hats.J)); d = np.zeros(hats.J)
    sw = sp.diags(np.sqrt(row_weights(S, x, wmode)))
    for k in range(K):
        xi = rng.standard_normal(x.shape)
        A, b = rows(S, hats, x, a, xi, h, C, cv=cv)
        A = sw @ A; b = sw.diagonal() * b
        Abar = Abar + A; bbar += b
        D = D + A.T @ A; d += A.T @ b
    N = (Abar.T @ Abar - D) / (K * (K - 1))
    rhs = -(Abar.T @ bbar - d) / (K * (K - 1))
    return N.tocsr(), rhs


def solve_normal(N, rhs, ridge=1e-6):
    """ridge is relative to the diagonal of N (Jacobi-scaled Tikhonov); dead columns are dropped."""
    diag = N.diagonal()
    alive = diag > 1e-14 * diag.max()
    Na = N[alive][:, alive]
    Na = Na + ridge * sp.diags(np.abs(diag[alive]))
    c = np.zeros(len(diag))
    c[alive] = spla.spsolve(Na.tocsc(), rhs[alive])
    return c


class Ansatz:
    def __init__(self, S, hats, c):
        self.S, self.hats, self.c = S, hats, c

    def __call__(self, x):
        shp = x.shape[:-1]
        x = x.reshape(-1, 2)
        q = self.S.lam(x) + self.S.mu(x) * (self.hats.design(x) @ self.c)
        return q.reshape(shp)

    def grad(self, x, eps=1e-5):
        g = np.stack([(self(x + eps * np.eye(2)[k]) - self(x - eps * np.eye(2)[k])) / (2 * eps) for k in range(2)], -1)
        return g


def evaluate(S, qfun, ref):
    """metrics 1-3 against the reference (xs, ys, q, U)."""
    xs, ys, qref, U = ref
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X, Y], -1)
    q = np.clip(qfun(P), 0, 1)
    err = np.abs(q - qref)
    rho = np.exp(-(U - U.min())); rho /= rho.sum()
    wre = rho * qref * (1 - qref); wre /= wre.sum()
    st = reference.stats(S, xs, ys, q, U)
    st_ref = reference.stats(S, xs, ys, qref, U)
    return dict(mean_err=float(err.mean()), max_err=float(err.max()), reac_err=float((err * wre).sum()),
                rho_err=float((err * rho).sum()),
                stats={k: float(v) for k, v in st.items()},
                rel_stats={k: float(st[k] / st_ref[k] - 1) for k in st})


def fit(S, n, h, C, mode="quad", m_pts=256, K=4, a_from=None, n_q=16, ridge=1e-6, seed=0, jitter=1.0,
        basis="bsp", cv=False, wmode="uniform", Ucut=None, verbose=True):
    """one least-squares solve. a_from: callable giving (q, grad q) at points (for the control) or None (a = 0).
    wmode: row weights (see row_weights); Ucut: keep only points with U - U_min < Ucut."""
    t0 = time.time()
    global ROW_H
    ROW_H = h
    rng = np.random.default_rng(seed)
    hats = BASES[basis](S, n)
    x = points_uniform(S, m_pts, jitter=jitter if mode == "mc" else None, rng=rng)
    if Ucut is not None:
        x = x[S.U(x) - S.Umin() < Ucut]
    if mode == "quad":
        N, rhs, _, _ = normal_quad(S, hats, x, h, C, n_q=n_q, wmode=wmode)
    else:
        if a_from is None:
            a = np.zeros_like(x)
        else:
            qv, gq = a_from(x)
            a = dmis.control(S, qv, gq, C, h)
        N, rhs = normal_mc(S, hats, x, h, C, K, a, rng, cv=cv, wmode=wmode)
    c = solve_normal(N, rhs, ridge=ridge)
    ans = Ansatz(S, hats, c)
    if verbose:
        print(f"  fit n={n} h={h:g} C={C} mode={mode} pts={len(x)} J={hats.J} {time.time()-t0:.1f}s", flush=True)
    return ans
