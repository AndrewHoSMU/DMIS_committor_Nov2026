"""Diagnostics for the Müller-Brown small-h degradation.

part 'proj': best L2 approximation of q_ref in the n = 64 B-spline ansatz (basis floor) and the quadrature loss
             sum_x |E r|^2/h^2 at that projection, at the L1 minimizer, and at the reference itself (interpolated).
part 'chain': Monte Carlo committor of the Euler chain with absorption checked at grid times, at 24 points
             (band q_ref ~ 0.5, q_ref ~ 0.1, q_ref ~ 0.9), h in {1e-3, 1e-4}, compared with q_ref and the L1 solution.
usage: python diag_mb.py proj|chain
"""
import sys, time
import numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as spla
import systems, reference, linear, dmis

S = systems.get("mb"); ref = reference.load("mb", 0.0025)
xs, ys, qref, U = ref
interp = dmis.GridInterp(S, xs, ys, qref)


def proj():
    n = 64
    B = linear.Bsplines(S, n)
    x = linear.points_uniform(S, 256)
    Dm = B.design(x, S.mu(x))
    y = interp(x) - S.lam(x)
    N = (Dm.T @ Dm).tocsr(); c_proj = linear.solve_normal(N, Dm.T @ y, ridge=1e-8)
    ev = linear.evaluate(S, linear.Ansatz(S, B, c_proj), ref)
    print(f"basis floor (L2 projection of q_ref, n={n}): mean err {ev['mean_err']:.3e} reac {ev['reac_err']:.3e} max {ev['max_err']:.3e}")
    for h in (1e-3, 1e-4):
        for wmode in ("uniform", "drift"):
            Nq, rq, Abar, bbar = linear.normal_quad(S, B, x, h, 0.1, n_q=16, wmode=wmode)
            c_l1 = linear.solve_normal(Nq, rq)
            loss = lambda c: float(np.mean((Abar @ c + bbar) ** 2))
            ev1 = linear.evaluate(S, linear.Ansatz(S, B, c_l1), ref)
            print(f"h={h:g} {wmode:8s}: loss at projection {loss(c_proj):.4e}, at L1 minimizer {loss(c_l1):.4e} "
                  f"(err {ev1['mean_err']:.3e}); loss ratio {loss(c_proj)/loss(c_l1):.2f}", flush=True)
        # loss of the interpolated reference itself (not in the ansatz): rows applied to the reference function
        nodes, w = np.polynomial.hermite_e.hermegauss(16); w = w / w.sum()
        m = np.zeros(len(x))
        for p in range(16):
            for r in range(16):
                xi = np.stack([np.full(len(x), nodes[p]), np.full(len(x), nodes[r])], -1)
                xt, z = dmis.step(S, x, np.zeros_like(x), xi, h)
                m += w[p] * w[r] * (interp(xt) - interp(x))
        sw2 = linear.row_weights(S, x, "uniform")
        print(f"h={h:g} loss of the interpolated reference (uniform weights): {np.mean(sw2 * (m / h) ** 2):.4e}; "
              f"median |E r|/h over points {np.median(np.abs(m / h)):.3e}, 90% {np.quantile(np.abs(m/h), 0.9):.3e}", flush=True)


def chain():
    rng = np.random.default_rng(0)
    X, Y = np.meshgrid(xs, ys, indexing="ij"); P = np.stack([X, Y], -1).reshape(-1, 2); qr = qref.ravel()
    pts = []
    for lo, hi in ((0.45, 0.55), (0.08, 0.12), (0.88, 0.92)):
        cand = P[(qr > lo) & (qr < hi)]
        pts.append(cand[rng.choice(len(cand), 8, replace=False)])
    pts = np.concatenate(pts)
    B = linear.Bsplines(S, 64)
    sols = {h: linear.Ansatz(S, B, np.load(f"results/l1_bsp_mb_n64_h{h:g}.npy")) for h in (1e-3, 1e-4)}
    npath = 4000
    for h in (1e-3, 1e-4):
        nmax = int(round(20.0 / h))
        t0 = time.time()
        x = np.repeat(pts[:, None, :], npath, axis=1).reshape(-1, 2)
        state = np.zeros(len(x), int)      # 0 alive, 1 -> A, 2 -> B
        alive = np.ones(len(x), bool)
        for k in range(nmax):
            idx = np.nonzero(alive)[0]
            if len(idx) == 0:
                break
            xi = rng.standard_normal((len(idx), 2))
            xt, _ = dmis.step(S, x[idx], np.zeros((len(idx), 2)), xi, h)
            x[idx] = xt
            inA, inB = S.inA(xt), S.inB(xt)
            state[idx[inA]] = 1; state[idx[inB]] = 2
            alive[idx[inA | inB]] = False
        st = state.reshape(len(pts), npath)
        qc = (st == 2).mean(1); unabs = (st == 0).mean(1)
        se = np.sqrt(qc * (1 - qc) / npath)
        print(f"h={h:g} ({time.time()-t0:.0f}s, max steps {nmax}, unabsorbed fraction max {unabs.max():.3f})")
        print(f"{'q_ref':>8} {'q_chain':>8} {'se':>7} {'L1(h=1e-3)':>11} {'L1(h=1e-4)':>11}")
        for i, p in enumerate(pts):
            print(f"{interp(p[None])[0]:8.4f} {qc[i]:8.4f} {se[i]:7.4f} {sols[1e-3](p[None])[0]:11.4f} {sols[1e-4](p[None])[0]:11.4f}")
        d = qc - interp(pts)
        print(f"  mean(q_chain - q_ref) {d.mean():+.4f}, mean |.| {np.abs(d).mean():.4f}; "
              f"mean |q_chain - L1(h=1e-4)| {np.abs(qc - sols[1e-4](pts)).mean():.4f}, "
              f"mean |q_chain - L1(h=1e-3)| {np.abs(qc - sols[1e-3](pts)).mean():.4f}", flush=True)


if __name__ == "__main__":
    {"proj": proj, "chain": chain}[sys.argv[1]]()
