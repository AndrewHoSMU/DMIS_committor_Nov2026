"""Linear ansatz with the one-step DMIS loss for the systems of gsys.py (underdamped, Maier-Stein, periodic TW).

    q(t, x) = lam(x) + mu(x) sum_l c_l E_l(t, x),
    E = tensor cubic B-splines in x (n x n'), times periodic cubic B-splines in t (n_t functions) for ptw.

One-step residual with the general noise (sigma 2 x m, xi in R^m, control a in R^m):
    xt = x + (b(t, x) + sigma a) h + sigma xi sqrt(h)  (reflected at the box),  z = exp(-a.xi sqrt h - |a|^2 h/2),
    r / h = [z mu(xt) E(t+h, xt) - mu(x) E(t, x)] . c / h + [z (lam(xt) + C) - (lam(x) + C)] / h,
with lam = 0 / 1 and mu = 0 inside A / B by construction (absorption).
Estimators of the normal equations: 'quad' (tensor Gauss-Hermite in xi, a = 0) and 'mc' (K draws, U-statistic,
optional additive control variate per row). Row weights: uniform, or exp(-(U - Umin)/T) where the system has a U.

Evaluation (gref reference): mean |q - q_ref| over the box grid (averaged over the 10 phases for ptw), the error
weighted by rho q(1-q) where rho is known (udw), and the paper's "q = 0.5 level": the mean of the learned q on the
reference's q = 0.5 isoline.

usage: python glin.py <udw|ms|ptw> [--n 64] [--h 1e-3] [--C 0.1] [--mode quad] [--m 256] [--nq 12] [--nt 12]
                      [--w uniform] [--K 16] [--cv 1] [--seed 0] [--tag x]
"""
import os, sys, time, json
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gsys, gref, linear

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
REF_DX = {"udw": "rich", "ms": 0.0025, "ptw": 0.01}      # udw: Richardson extrapolation of the 0.005 / 0.0025 grids


# ------------------------------------------------------------------ bases
class BsplinesT:
    """periodic cubic B-splines in t (n_t functions on [0, T)) x linear.Bsplines in x."""

    def __init__(self, S, n, n_t):
        self.bx = linear.Bsplines(S, n)
        self.n_t, self.T = n_t, S.period
        self.dt = S.period / n_t
        self.J = n_t * self.bx.J

    def design(self, t, x, scale=None):
        A2 = self.bx.design(x, scale).tocoo()                      # (M, J2)
        ft = (np.asarray(t) % self.T) / self.dt
        i = np.floor(ft).astype(int); tt = ft - i
        offs = np.array([-1, 0, 1, 2])
        bt, _ = linear._bspline(tt[:, None] - offs[None, :])      # (M, 4)
        kt = (i[:, None] + offs[None, :]) % self.n_t                # periodic index
        rows = np.repeat(A2.row, 4); cols = (kt[A2.row] * self.bx.J + A2.col[:, None]).ravel()
        vals = (A2.data[:, None] * bt[A2.row]).ravel()
        return sp.csr_matrix((vals, (rows, cols)), shape=(len(x), self.J))


def make_basis(S, n, n_t):
    return BsplinesT(S, n, n_t) if S.period is not None else linear.Bsplines(S, n)


def design(basis, t, x, scale=None):
    return basis.design(t, x, scale) if isinstance(basis, BsplinesT) else basis.design(x, scale)


# ------------------------------------------------------------------ one-step rows
def reflect(S, x):
    (x0, x1), (y0, y1) = S.box
    out = x.copy()
    for k, (lo, hi) in enumerate(((x0, x1), (y0, y1))):
        v = out[..., k]
        v = np.where(v < lo, 2 * lo - v, v); v = np.where(v > hi, 2 * hi - v, v)
        out[..., k] = np.clip(v, lo, hi)
    return out


def control(S, q, gradq, C, h, clip=0.5):
    """a = sigma^T grad q / (q + C) in R^m, clipped at |a| <= clip / sqrt h."""
    a = (gradq @ S.sigma) / (q + C)[..., None]
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a * np.minimum(1.0, (clip / np.sqrt(h)) / np.maximum(n, 1e-300))


def step(S, t, x, a, xi, h):
    xt = x + (S.drift(t, x) + a @ S.sigma.T) * h + (xi @ S.sigma.T) * np.sqrt(h)
    z = np.exp(-(a * xi).sum(-1) * np.sqrt(h) - 0.5 * (a * a).sum(-1) * h)
    return reflect(S, xt), z


def bridge(S, x, xt, h, xp=np):
    """Brownian-bridge absorption probabilities (pA, pB) during the step x -> xt: half-space formula
    exp(-2 d(x) d(xt) / (v_n h)) with d the distance to the set and v_n the noise variance across its boundary."""
    dA0, dB0 = S.raw_dist(x, xp); dA1, dB1 = S.raw_dist(xt, xp)
    vA, vB = S.normal_var(x, xp)
    ex = np.exp if xp is np else xp.exp
    eps = 1e-30                                   # representable in float32 (the torch runs); 0/0 would poison the masked sum
    pA = ex(-xp.minimum(2 * dA0 * dA1 / (vA * h + eps), 60.0 * (dA0 * 0 + 1)) if xp is np else -(2 * dA0 * dA1 / (vA * h + eps)).clamp(max=60.0))
    pB = ex(-xp.minimum(2 * dB0 * dB1 / (vB * h + eps), 60.0 * (dB0 * 0 + 1)) if xp is np else -(2 * dB0 * dB1 / (vB * h + eps)).clamp(max=60.0))
    return pA, pB


def rows(S, basis, t, x, a, xi, h, C, cv=False, use_bridge=False):
    xt, z = step(S, t, x, a, xi, h)
    t1 = t + h if S.period is not None else t
    if use_bridge:
        pA, pB = bridge(S, x, xt, h)
        s = (1 - pA) * (1 - pB)
        A = (design(basis, t1, xt, z * s * S.mu(xt)) - design(basis, t, x, S.mu(x))) / h
        b = (z * (s * (S.lam(xt) + C) + pA * C + pB * (1 + C)) - (S.lam(x) + C)) / h
    else:
        A = (design(basis, t1, xt, z * S.mu(xt)) - design(basis, t, x, S.mu(x))) / h
        b = (z * (S.lam(xt) + C) - (S.lam(x) + C)) / h
    if cv:
        # additive control variate: subtract (sigma^T grad(mu E_l) - mu E_l a) . xi / sqrt h from each column,
        # and (sigma^T grad lam - (lam + C) a) . xi / sqrt h from b
        mu, lam = S.mu(x), S.lam(x)
        glam, gmu = S.grad_lam_mu(x)
        sxi = xi @ S.sigma.T                                        # sigma xi, in R^2
        axi = (a * xi).sum(-1)
        bx = basis.bx if isinstance(basis, BsplinesT) else basis
        Dx, Dy = bx.design_grad(x, mu)
        if isinstance(basis, BsplinesT):
            # time factor of the gradient rows: rebuild with the t-weights (same sparsity pattern as design)
            Gx = _with_time(basis, t, x, Dx); Gy = _with_time(basis, t, x, Dy)
        else:
            Gx, Gy = Dx, Dy
        cvA = (design(basis, t, x, (gmu * sxi).sum(-1) - mu * axi)
               + Gx.multiply(sxi[:, [0]]) + Gy.multiply(sxi[:, [1]]))
        A = A - cvA / np.sqrt(h)
        b = b - ((glam * sxi).sum(-1) - (lam + C) * axi) / np.sqrt(h)
    return A, b


def _with_time(basis, t, x, A2):
    A2 = A2.tocoo()
    ft = (np.asarray(t) % basis.T) / basis.dt
    i = np.floor(ft).astype(int); tt = ft - i
    offs = np.array([-1, 0, 1, 2])
    bt, _ = linear._bspline(tt[:, None] - offs[None, :])
    kt = (i[:, None] + offs[None, :]) % basis.n_t
    rows_ = np.repeat(A2.row, 4); cols = (kt[A2.row] * basis.bx.J + A2.col[:, None]).ravel()
    vals = (A2.data[:, None] * bt[A2.row]).ravel()
    return sp.csr_matrix((vals, (rows_, cols)), shape=(len(x), basis.J))


def row_weights(S, x, wmode):
    if wmode == "uniform":
        return np.ones(len(x))
    if wmode.startswith("boltz:"):
        T = float(wmode.split(":")[1])
        return np.exp(-(S.U(x) - S.Umin) / T)
    raise ValueError(wmode)


def points(S, m, n_t_pts=None, jitter=None, rng=None):
    """m x m' cell-centered grid on the box outside A, B; for ptw also n_t_pts phases per point."""
    (x0, x1), (y0, y1) = S.box
    mx, my = m, int(round(m * (y1 - y0) / (x1 - x0)))
    xs = x0 + (x1 - x0) * (np.arange(mx) + 0.5) / mx
    ys = y0 + (y1 - y0) * (np.arange(my) + 0.5) / my
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X, Y], -1).reshape(-1, 2)
    if jitter is not None:
        P = P + rng.uniform(-0.5, 0.5, P.shape) * jitter * np.array([(x1 - x0) / mx, (y1 - y0) / my])
    P = P[~S.inAB(P)]
    if S.period is None:
        return 0.0, P
    ts = S.period * (np.arange(n_t_pts) + 0.5) / n_t_pts
    T = np.repeat(ts, len(P)); P = np.tile(P, (n_t_pts, 1))
    if jitter is not None:
        T = (T + rng.uniform(-0.5, 0.5, len(T)) * jitter * S.period / n_t_pts) % S.period
    return T, P


# ------------------------------------------------------------------ normal equations
def normal_quad(S, basis, t, x, h, C, n_q=12, wmode="uniform", use_bridge=False):
    nodes, w = np.polynomial.hermite_e.hermegauss(n_q)
    w = w / w.sum()
    Abar = sp.csr_matrix((len(x), basis.J)); bbar = np.zeros(len(x))
    a0 = np.zeros((len(x), S.m))
    for idx in np.ndindex(*([n_q] * S.m)):
        xi = np.stack([np.full(len(x), nodes[i]) for i in idx], -1)
        wq = np.prod([w[i] for i in idx])
        A, b = rows(S, basis, t, x, a0, xi, h, C, use_bridge=use_bridge)
        Abar = Abar + wq * A; bbar += wq * b
    sw = np.sqrt(row_weights(S, x, wmode))
    Abar = sp.diags(sw) @ Abar; bbar = sw * bbar
    return (Abar.T @ Abar).tocsr(), -(Abar.T @ bbar)


def normal_mc(S, basis, t, x, h, C, K, a, rng, cv=False, wmode="uniform", use_bridge=False):
    Abar = sp.csr_matrix((len(x), basis.J)); bbar = np.zeros(len(x))
    D = sp.csr_matrix((basis.J, basis.J)); d = np.zeros(basis.J)
    sw = sp.diags(np.sqrt(row_weights(S, x, wmode)))
    for k in range(K):
        xi = rng.standard_normal((len(x), S.m))
        A, b = rows(S, basis, t, x, a, xi, h, C, cv=cv, use_bridge=use_bridge)
        A = sw @ A; b = sw.diagonal() * b
        Abar = Abar + A; bbar += b
        D = D + A.T @ A; d += A.T @ b
    N = (Abar.T @ Abar - D) / (K * (K - 1))
    rhs = -(Abar.T @ bbar - d) / (K * (K - 1))
    return N.tocsr(), rhs


# ------------------------------------------------------------------ ansatz and evaluation
class Ansatz:
    def __init__(self, S, basis, c):
        self.S, self.basis, self.c = S, basis, c

    def __call__(self, t, x):
        shp = x.shape[:-1]
        x = x.reshape(-1, 2)
        tt = np.broadcast_to(np.asarray(t, float), shp).reshape(-1) if self.S.period is not None else 0.0
        q = self.S.lam(x) + self.S.mu(x) * (design(self.basis, tt, x) @ self.c)
        return q.reshape(shp)

    def grad(self, t, x, eps=1e-5):
        return np.stack([(self(t, x + eps * np.eye(2)[k]) - self(t, x - eps * np.eye(2)[k])) / (2 * eps) for k in range(2)], -1)


def level_mean(xs, ys, qref, qhat, level=0.5):
    """mean of qhat on the isoline qref = level (contour vertices, bilinear interpolation of qhat)."""
    fig = plt.figure(); ax = fig.add_subplot(111)
    cs = ax.contour(xs, ys, qref.T, levels=[level])
    segs = cs.allsegs[0]
    plt.close(fig)
    if not segs:
        return float("nan")
    pts = np.concatenate(segs)
    dx = xs[1] - xs[0]; dy = ys[1] - ys[0]
    fx = np.clip((pts[:, 0] - xs[0]) / dx, 0, len(xs) - 1 - 1e-9); fy = np.clip((pts[:, 1] - ys[0]) / dy, 0, len(ys) - 1 - 1e-9)
    i, j = fx.astype(int), fy.astype(int); tx, ty = fx - i, fy - j
    v = ((1 - tx) * (1 - ty) * qhat[i, j] + tx * (1 - ty) * qhat[i + 1, j] + (1 - tx) * ty * qhat[i, j + 1] + tx * ty * qhat[i + 1, j + 1])
    return float(v.mean())


def _inner(S, xs, ys):
    (x0, x1), (y0, y1) = S.ebox
    return (xs > x0) & (xs < x1), (ys > y0) & (ys < y1)


def evaluate(S, qfun, ref):
    """qfun(t, P) on the reference grid. Errors on S.ebox (the paper's box): mean_err, max_err, level05 (mean of q on
    the reference q = 1/2 isoline), per-phase lists for ptw; reac_err / rho_err where the density is known (whole grid)."""
    ix, iy = _inner(S, ref[0], ref[1])
    xs, ys = ref[0][ix], ref[1][iy]
    if S.period is None:
        xs0, ys0, qref0, U = ref
        X, Y = np.meshgrid(xs0, ys0, indexing="ij"); P = np.stack([X, Y], -1)
        q = np.clip(qfun(0.0, P), 0, 1)
        err = np.abs(q - qref0)
        qi, qri = q[np.ix_(ix, iy)], qref0[np.ix_(ix, iy)]
        out = dict(mean_err=float(np.abs(qi - qri).mean()), max_err=float(np.abs(qi - qri).max()), level05=level_mean(xs, ys, qri, qi))
        if S.has_U():
            rho = np.exp(-(U - U.min())); rho /= rho.sum()
            wre = rho * qref0 * (1 - qref0); wre /= wre.sum()
            out["reac_err"] = float((err * wre).sum()); out["rho_err"] = float((err * rho).sum())
        return out, q
    xs0, ys0, qref, ts = ref
    X, Y = np.meshgrid(xs0, ys0, indexing="ij"); P = np.stack([X, Y], -1)
    qs, errs, maxs, lvls = [], [], [], []
    for k, tk in enumerate(ts):
        q = np.clip(qfun(float(tk), P), 0, 1)
        qi, qri = q[np.ix_(ix, iy)], qref[k][np.ix_(ix, iy)]
        qs.append(q); errs.append(float(np.abs(qi - qri).mean())); maxs.append(float(np.abs(qi - qri).max()))
        lvls.append(level_mean(xs, ys, qri, qi))
    return dict(mean_err=float(np.mean(errs)), max_err=float(max(maxs)), level05=float(np.nanmean(lvls)),
                phase_err=errs, phase_level=lvls), np.stack(qs)


def load_ref(name):
    return gref.load(name, REF_DX[name])


# ------------------------------------------------------------------ fit
def fit(S, n, h, C, mode="quad", m_pts=256, n_t=12, n_t_pts=None, n_q=12, K=16, cv=True, a_from=None, ridge=1e-6,
        seed=0, wmode="uniform", dcut=0.0, use_bridge=False, verbose=True):
    """dcut: drop the points closer than dcut to A or B (the layer where the chain's committor is not the continuous
    one); use_bridge: Brownian-bridge absorption inside the one-step kernel instead."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    basis = make_basis(S, n, n_t)
    n_t_pts = n_t_pts or (2 * n_t if S.period is not None else None)
    t, x = points(S, m_pts, n_t_pts, jitter=1.0 if mode == "mc" else None, rng=rng)
    if dcut > 0:
        dA, dB = S.raw_dist(x)
        keep = (dA >= dcut) & (dB >= dcut)
        x = x[keep]; t = t[keep] if np.ndim(t) else t
    if mode == "quad":
        N, rhs = normal_quad(S, basis, t, x, h, C, n_q=n_q, wmode=wmode, use_bridge=use_bridge)
    else:
        if a_from is None:
            a = np.zeros((len(x), S.m))
        else:
            qv, gq = a_from(t, x)
            a = control(S, qv, gq, C, h)
        N, rhs = normal_mc(S, basis, t, x, h, C, K, a, rng, cv=cv, wmode=wmode, use_bridge=use_bridge)
    c = linear.solve_normal(N, rhs, ridge=ridge)
    ans = Ansatz(S, basis, c)
    if verbose:
        print(f"  fit {S.name} n={n} h={h:g} C={C} mode={mode} pts={len(x)} J={basis.J} {time.time()-t0:.1f}s", flush=True)
    return ans, time.time() - t0


def main(argv):
    name = argv[0]
    opt = dict(n=64, h=1e-3, C=0.1, mode="quad", m=256, nq=12, nt=12, ntp=0, w="uniform", K=16, cv=1, seed=0, tag="",
               ridge=1e-6, dlog=0.0, dcut=0.0, bridge=0)
    k = 1
    while k < len(argv):
        key, val = argv[k].lstrip("-"), argv[k + 1]
        opt[key] = type(opt[key])(val) if not isinstance(opt[key], str) else val
        k += 2
    S = gsys.get(name); ref = load_ref(name)
    if opt["dlog"]:
        S.set_dlog(opt["dlog"])
    ans, dt = fit(S, opt["n"], opt["h"], opt["C"], opt["mode"], opt["m"], opt["nt"], opt["ntp"] or None, opt["nq"],
                  opt["K"], bool(opt["cv"]), None, opt["ridge"], opt["seed"], opt["w"], opt["dcut"], bool(opt["bridge"]))
    ev, qg = evaluate(S, ans, ref)
    base = f"glin_{name}_n{opt['n']}_h{opt['h']:g}_{opt['mode']}" + (f"_K{opt['K']}{'cv' if opt['cv'] else ''}" if opt["mode"] == "mc" else "") \
        + (f"_nt{opt['nt']}" if S.period is not None else "") + (f"_{opt['w'].replace(':', '')}" if opt["w"] != "uniform" else "") \
        + (f"_dlog{opt['dlog']:g}" if opt["dlog"] else "") + (f"_dcut{opt['dcut']:g}" if opt["dcut"] else "") \
        + ("_bridge" if opt["bridge"] else "") + (f"_{opt['tag']}" if opt["tag"] else "")
    out = dict(opt=opt, metrics=ev, time=dt)
    with open(os.path.join(RES, base + ".json"), "w") as f:
        json.dump(out, f, indent=1)
    np.save(os.path.join(RES, base + "_q.npy"), qg.astype(np.float32))
    print(f"{base}: mean err {ev['mean_err']:.3e}  max {ev['max_err']:.2e}  level05 {ev['level05']:.4f}"
          + (f"  reac {ev['reac_err']:.3e}" if "reac_err" in ev else "") + f"  {dt:.0f}s", flush=True)
    if "phase_err" in ev:
        print("  per phase:", " ".join(f"{e:.2e}" for e in ev["phase_err"]))


if __name__ == "__main__":
    main(sys.argv[1:])
