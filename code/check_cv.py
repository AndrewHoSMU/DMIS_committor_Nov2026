"""Checks: analytic grad_lam/grad_mu and B-spline gradients against finite differences; then the normal-matrix noise
|N_mc - N_quad| / |N_quad| and the solve error for: no control, multiplicative control (oracle), additive CV (a = 0),
both bases, small case (tw, n = 32, h = 1e-3, 128^2 points)."""
import sys, time
import numpy as np, scipy.sparse.linalg as spla
import systems, reference, linear, dmis

S = systems.get("tw")
rng = np.random.default_rng(0)
x = rng.uniform([-1.5, -0.5], [1.5, 2.0], size=(200, 2))
eps = 1e-6
for f, g in ((S.lam, S.grad_lam), (S.mu, S.grad_mu)):
    fd = np.stack([(f(x + eps * np.eye(2)[k]) - f(x - eps * np.eye(2)[k])) / (2 * eps) for k in range(2)], -1)
    print(f.__name__, "grad err", np.abs(fd - g(x)).max())
for name in ("hats", "bsp"):
    B = linear.BASES[name](S, 16)
    c = rng.standard_normal(B.J)
    f = lambda y: B.design(y) @ c
    fd = np.stack([(f(x + eps * np.eye(2)[k]) - f(x - eps * np.eye(2)[k])) / (2 * eps) for k in range(2)], -1)
    Dx, Dy = B.design_grad(x)
    print(name, "grad err", np.abs(fd - np.stack([Dx @ c, Dy @ c], -1)).max(), " partition of unity err",
          np.abs(B.design(x).sum(1) - 1).max())

ref = reference.load("tw", 0.0025); interp = dmis.GridInterp(S, *ref[:3])
h, C, n = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-3, 0.1, 32
for name in ("hats", "bsp"):
    B = linear.BASES[name](S, n)
    x = linear.points_uniform(S, 128, jitter=1.0, rng=np.random.default_rng(0))
    Nq, rq, _, _ = linear.normal_quad(S, B, x, h, C, n_q=16)
    cq = linear.solve_normal(Nq, rq)
    print(f"[{name}] quad: mean err {linear.evaluate(S, linear.Ansatz(S, B, cq), ref)['mean_err']:.3e}")
    for var in ("none", "oracle", "cv", "cv+oracle"):
        for K in (4, 16):
            a = np.zeros_like(x) if var in ("none", "cv") else dmis.control(S, interp(x), interp.grad(x), C, h)
            t = time.time()
            N, r = linear.normal_mc(S, B, x, h, C, K, a, np.random.default_rng(1), cv=var.startswith("cv"))
            rel = spla.norm(N - Nq) / spla.norm(Nq)
            c = linear.solve_normal(N, r)
            ev = linear.evaluate(S, linear.Ansatz(S, B, c), ref)
            print(f"[{name}] {var:10s} K={K:3d} |N-Nq|/|Nq| {rel:.2e}  mean err {ev['mean_err']:.3e}  "
                  f"|c-cq|/|cq| {np.linalg.norm(c-cq)/np.linalg.norm(cq):.2e}  ({time.time()-t:.1f}s)", flush=True)
