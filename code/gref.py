"""Finite-difference references for the systems of gsys.py.

Steady systems (udw, ms): L q = b . grad q + sum_k D_kk d_kk q = 0 on a cell-centered grid, q = 0/1 on cells inside
A/B, zero normal derivative on the box. Diffusion by central differences; the drift term by central differences
where the cell Peclet number |b_k| dx / D_kk < 1.9 and by the one-sided difference in the direction of the drift
(the point the trajectory moves to, which is the monotone choice for the backward operator) elsewhere and in a
direction without diffusion (udw in x). Nonsymmetric sparse direct solve.

Periodic system (ptw): d_t q + L_t q = 0, q periodic with period 1.8. Explicit Euler backward in time on the grid,
q(t - dt) = q(t) + dt L_t q(t), with the absorbing values re-imposed every step; the map g -> q(0) given q(T) = g is
affine, g = M g + c, and the periodic committor solves (I - M) g = c by GMRES (M is a strict contraction). Output:
q at the 10 phases t_k = k T/10 of the paper.

usage: python gref.py udw 0.01        -> results/gref_udw_0.0100.npz (xs, ys, q, U)
       python gref.py ms 0.005
       python gref.py ptw 0.01        -> results/gref_ptw_0.0100.npz (xs, ys, q [10, nx, ny], ts)
"""
import os, sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import gsys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def grid(S, dx):
    (x0, x1), (y0, y1) = S.box
    nx, ny = int(round((x1 - x0) / dx)), int(round((y1 - y0) / dx))
    return x0 + dx * (np.arange(nx) + 0.5), y0 + dx * (np.arange(ny) + 0.5)


def operator(S, xs, ys, t=0.0):
    """sparse L on the grid (rows = cells), Neumann at the box faces (ghost = own value)."""
    nx, ny = len(xs), len(ys)
    dx = xs[1] - xs[0]
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X, Y], -1)
    b = S.drift(t, P)
    idx = np.arange(nx * ny).reshape(nx, ny)
    rows, cols, vals = [], [], []
    diag = np.zeros((nx, ny))

    def add(i, j, v):
        rows.append(i.ravel()); cols.append(j.ravel()); vals.append(v.ravel())

    for k in range(2):
        Dk = S.D[k, k]
        bk = b[..., k]
        # neighbors along axis k
        if k == 0:
            plus, minus = idx[1:, :], idx[:-1, :]
            has_p = np.zeros((nx, ny), bool); has_p[:-1, :] = True
            has_m = np.zeros((nx, ny), bool); has_m[1:, :] = True
        else:
            plus, minus = idx[:, 1:], idx[:, :-1]
            has_p = np.zeros((nx, ny), bool); has_p[:, :-1] = True
            has_m = np.zeros((nx, ny), bool); has_m[:, 1:] = True
        # coefficients of q_{i+1} (cp) and q_{i-1} (cm) for this axis, per cell
        cp = np.full((nx, ny), Dk / dx**2); cm = np.full((nx, ny), Dk / dx**2)
        central = (Dk > 0) & (np.abs(bk) * dx / max(Dk, 1e-300) < 1.9)
        cp = cp + np.where(central, bk / (2 * dx), np.where(bk > 0, bk / dx, 0.0))
        cm = cm + np.where(central, -bk / (2 * dx), np.where(bk < 0, -bk / dx, 0.0))
        # ghost = own value at the faces: fold the missing neighbor into the diagonal
        diag -= np.where(has_p, cp, 0.0) + np.where(has_m, cm, 0.0)
        if k == 0:
            add(idx[:-1, :], plus, cp[:-1, :]); add(idx[1:, :], minus, cm[1:, :])
        else:
            add(idx[:, :-1], plus, cp[:, :-1]); add(idx[:, 1:], minus, cm[:, 1:])
    add(idx, idx, diag)
    L = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nx * ny, nx * ny))
    return L, P


def solve_steady(S, dx, verbose=True):
    t0 = time.time()
    xs, ys = grid(S, dx)
    L, P = operator(S, xs, ys)
    inA, inB = S.inA(P).ravel(), S.inB(P).ravel()
    fixed = inA | inB; free = ~fixed
    qfix = inB.astype(float)
    rhs = -L[free][:, fixed] @ qfix[fixed]
    q = qfix.copy()
    q[free] = spla.spsolve(L[free][:, free].tocsc(), rhs)
    q = q.reshape(len(xs), len(ys))
    U = S.U(P) if S.has_U() else np.zeros_like(q)
    if verbose:
        print(f"[{S.name}] dx={dx} grid {len(xs)}x{len(ys)}, A {inA.sum()} B {inB.sum()} cells, q in [{q.min():.3f}, {q.max():.3f}], "
              f"{time.time()-t0:.1f}s", flush=True)
    return xs, ys, q, U


def solve_periodic(S, dx, n_phase=10, dt=None, verbose=True):
    t0 = time.time()
    xs, ys = grid(S, dx)
    nx, ny = len(xs), len(ys)
    T = S.period
    Dmax = S.D.max()
    if dt is None:
        dt = 0.45 * dx**2 / (2 * Dmax)
    nsteps = int(np.ceil(T / dt)); dt = T / nsteps
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X, Y], -1)
    inA, inB = S.inA(P), S.inB(P)
    fixed = inA | inB
    qfix = inB.astype(float)
    Dx, Dy = S.D[0, 0], S.D[1, 1]
    # static and rotating parts of the drift (ptw): b(t) = b0 + cos(2 pi t / T) b1
    b0 = S.drift(T / 4, P)                   # cos = 0
    b1 = S.drift(0.0, P) - b0                # cos = 1
    print(f"[{S.name}] dx={dx} grid {nx}x{ny}, dt={dt:.2e}, {nsteps} steps per period, |b| max {np.abs(b0 + b1).max():.2f}",
          flush=True)

    def Lq(q, t):
        b = b0 + np.cos(2 * np.pi * t / T) * b1
        out = np.zeros_like(q)
        # diffusion, Neumann
        out[1:-1, :] += Dx * (q[2:, :] - 2 * q[1:-1, :] + q[:-2, :]) / dx**2
        out[0, :] += Dx * (q[1, :] - q[0, :]) / dx**2; out[-1, :] += Dx * (q[-2, :] - q[-1, :]) / dx**2
        out[:, 1:-1] += Dy * (q[:, 2:] - 2 * q[:, 1:-1] + q[:, :-2]) / dx**2
        out[:, 0] += Dy * (q[:, 1] - q[:, 0]) / dx**2; out[:, -1] += Dy * (q[:, -2] - q[:, -1]) / dx**2
        # drift, central inside, one-sided at the faces
        gx = np.empty_like(q); gy = np.empty_like(q)
        gx[1:-1, :] = (q[2:, :] - q[:-2, :]) / (2 * dx); gx[0, :] = (q[1, :] - q[0, :]) / dx; gx[-1, :] = (q[-1, :] - q[-2, :]) / dx
        gy[:, 1:-1] = (q[:, 2:] - q[:, :-2]) / (2 * dx); gy[:, 0] = (q[:, 1] - q[:, 0]) / dx; gy[:, -1] = (q[:, -1] - q[:, -2]) / dx
        out += b[..., 0] * gx + b[..., 1] * gy
        return out

    def period_map(g, record=None):
        q = g.reshape(nx, ny).copy()
        q[fixed] = qfix[fixed]
        t = T
        phases = {} if record is not None else None
        for s in range(nsteps):
            if record is not None:
                for k, tk in enumerate(record):
                    if abs(t - tk) < 0.5 * dt and k not in phases:
                        phases[k] = q.copy()
            q = q + dt * Lq(q, t)
            t -= dt
            q[fixed] = qfix[fixed]
        if record is not None:
            phases[0] = q.copy()
            return q, phases
        return q

    c = period_map(np.zeros(nx * ny)).ravel()
    A = spla.LinearOperator((nx * ny, nx * ny), matvec=lambda g: g - (period_map(g).ravel() - c))
    it = [0]

    def cb(r):
        it[0] += 1
        if verbose:
            print(f"   gmres it {it[0]} res {r:.2e} ({time.time()-t0:.0f}s)", flush=True)
    g, info = spla.gmres(A, c, x0=c, rtol=1e-8, restart=40, maxiter=200, callback=cb, callback_type="pr_norm")
    ts = T * np.arange(n_phase) / n_phase
    q0, phases = period_map(g, record=list(ts))
    print(f"[{S.name}] gmres info {info}, |q(0) - g| {np.abs(q0.ravel() - g).max():.2e}, {time.time()-t0:.0f}s", flush=True)
    q = np.stack([phases[k] for k in range(n_phase)])
    return xs, ys, q, ts


def load(name, dx):
    """dx: grid spacing, or a tag such as 'rich' (Richardson extrapolation of the 0.005 and 0.0025 udw grids)."""
    d = np.load(os.path.join(RES, f"gref_{name}_{dx}.npz" if isinstance(dx, str) else f"gref_{name}_{dx:.4f}.npz"))
    if "ts" in d:
        return d["xs"], d["ys"], d["q"], d["ts"]
    return d["xs"], d["ys"], d["q"], d["U"]


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    name = sys.argv[1]
    S = gsys.get(name)
    prev = None
    for dx in [float(a) for a in sys.argv[2:]]:
        if S.period is None:
            xs, ys, q, U = solve_steady(S, dx)
            np.savez(os.path.join(RES, f"gref_{name}_{dx:.4f}.npz"), xs=xs, ys=ys, q=q, U=U, dx=dx)
            cur = q
        else:
            xs, ys, q, ts = solve_periodic(S, dx)
            np.savez(os.path.join(RES, f"gref_{name}_{dx:.4f}.npz"), xs=xs, ys=ys, q=q, ts=ts, dx=dx)
            cur = q
        if prev is not None:
            xs0, q0 = prev
            f = int(round((xs0[1] - xs0[0]) / dx))
            if f > 1:
                qc = cur.reshape(cur.shape[:-2] + (len(xs0), f, -1, f)).mean(axis=(-3, -1))
                print(f"  mean |q_fine - q_coarse| = {np.abs(qc - q0).mean():.2e}, max = {np.abs(qc - q0).max():.2e}")
        prev = (xs, cur)
