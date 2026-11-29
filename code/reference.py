"""Finite-difference reference committor and reaction statistics.

Conservative scheme for  div( exp(-U) grad q ) = 0  on the box, no-flux on the box boundary, q = 0 on A, q = 1 on B
(cells whose center lies in the disc). Uniform grid of spacing dx; the face weights are exp(-U) at the face
midpoints, scaled by exp(U_min) to avoid underflow. The reaction statistics (paper's eqs. 315-320, with beta = 1
after scaling):
    nu_R = int |grad q|^2 rho,  p_A = int (1-q) rho,  p_B = int q rho,  k_AB = nu_R/p_A,  k_BA = nu_R/p_B,
    Z_AB = int q(1-q) rho,  K_eq = p_B/p_A,     rho = exp(-U)/int exp(-U).

usage: python reference.py tw 0.01          (writes results/ref_tw_0.0100.npz and prints the statistics)
"""
import os, sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import systems

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def grid(S, dx):
    (x0, x1), (y0, y1) = S.box
    nx, ny = int(round((x1 - x0) / dx)), int(round((y1 - y0) / dx))
    xs = x0 + dx * (np.arange(nx) + 0.5)
    ys = y0 + dx * (np.arange(ny) + 0.5)
    return xs, ys


def solve(S, dx, verbose=True):
    t0 = time.time()
    xs, ys = grid(S, dx)
    nx, ny = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X, Y], -1)
    U = S.U(P)
    Umin = U.min()
    # face weights
    wx = np.exp(-(S.U(np.stack([0.5 * (X[1:] + X[:-1]), Y[1:]], -1)) - Umin))      # (nx-1, ny) faces between i,i+1
    wy = np.exp(-(S.U(np.stack([X[:, 1:], 0.5 * (Y[:, 1:] + Y[:, :-1])], -1)) - Umin))  # (nx, ny-1)
    idx = np.arange(nx * ny).reshape(nx, ny)
    rows, cols, vals = [], [], []

    def add(i, j, v):
        rows.append(i.ravel()); cols.append(j.ravel()); vals.append(v.ravel())

    # x faces
    add(idx[:-1], idx[1:], -wx); add(idx[1:], idx[:-1], -wx)
    add(idx[:-1], idx[:-1], wx); add(idx[1:], idx[1:], wx)
    add(idx[:, :-1], idx[:, 1:], -wy); add(idx[:, 1:], idx[:, :-1], -wy)
    add(idx[:, :-1], idx[:, :-1], wy); add(idx[:, 1:], idx[:, 1:], wy)
    L = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nx * ny, nx * ny))
    inA, inB = S.inA(P).ravel(), S.inB(P).ravel()
    fixed = inA | inB
    free = ~fixed
    qfix = inB.astype(float)
    rhs = -L[free][:, fixed] @ qfix[fixed]
    Lff = L[free][:, free].tocsc()
    q = qfix.copy()
    q[free] = spla.spsolve(Lff, rhs)
    q = q.reshape(nx, ny)
    if verbose:
        print(f"[{S.name}] dx={dx} grid {nx}x{ny}, fixed cells A {inA.sum()} B {inB.sum()}, solve {time.time()-t0:.1f}s")
    return xs, ys, q, U


def stats(S, xs, ys, q, U):
    dx = xs[1] - xs[0]
    rho = np.exp(-(U - U.min()))
    Z = rho.sum() * dx * dx
    rho /= Z
    qx, qy = np.gradient(q, dx, dx)
    g2 = qx**2 + qy**2
    nu = (g2 * rho).sum() * dx * dx
    pB = (q * rho).sum() * dx * dx
    pA = 1 - pB
    ZAB = (q * (1 - q) * rho).sum() * dx * dx
    return dict(nu_R=nu, k_AB=nu / pA, k_BA=nu / pB, p_A=pA, p_B=pB, Z_AB=ZAB, K_eq=pB / pA)


PAPER_FEM = {
    "tw": dict(nu_R=1.74e-2, k_AB=3.47e-2, k_BA=3.47e-2, p_A=0.5, p_B=0.5, Z_AB=1.50e-2, K_eq=1.0),
    "mb": dict(nu_R=4.96e-4, k_AB=5.09e-4, k_BA=1.93e-2, p_A=0.974, p_B=2.57e-2, Z_AB=2.57e-4, K_eq=2.64e-2),
    "rmb": dict(nu_R=8.43e-3, k_AB=9.36e-3, k_BA=8.54e-2, p_A=0.901, p_B=9.88e-2, Z_AB=4.92e-3, K_eq=0.110),
}


def load(name, dx):
    d = np.load(os.path.join(RES, f"ref_{name}_{dx:.4f}.npz"))
    return d["xs"], d["ys"], d["q"], d["U"]


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    name = sys.argv[1]
    dxs = [float(a) for a in sys.argv[2:]] or [0.01]
    S = systems.get(name)
    prev = None
    for dx in dxs:
        xs, ys, q, U = solve(S, dx)
        np.savez(os.path.join(RES, f"ref_{name}_{dx:.4f}.npz"), xs=xs, ys=ys, q=q, U=U, dx=dx)
        st = stats(S, xs, ys, q, U)
        print(f"  {'stat':6s} {'FD':>12s} {'paper FEM':>12s} {'ratio':>8s}")
        for k, v in st.items():
            print(f"  {k:6s} {v:12.4e} {PAPER_FEM[name][k]:12.4e} {v/PAPER_FEM[name][k]:8.3f}")
        if prev is not None:
            # compare with the previous (coarser) grid by averaging the fine grid onto it
            xs0, ys0, q0 = prev
            f = int(round((xs0[1] - xs0[0]) / dx))
            if f > 1 and len(xs) == f * len(xs0) and len(ys) == f * len(ys0):
                qc = q.reshape(len(xs0), f, len(ys0), f).mean(axis=(1, 3))
                print(f"  mean |q_fine - q_coarse| = {np.abs(qc - q0).mean():.2e}, max = {np.abs(qc - q0).max():.2e}")
        prev = (xs, ys, q)
