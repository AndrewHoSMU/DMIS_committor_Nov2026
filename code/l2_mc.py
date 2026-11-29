"""L2: Monte Carlo least squares with K draws per point; which control helps the linear solve.

Variants (design Section 3, L2, extended after the first trials):
  none     : a = 0, z = 1 (product loss on the uncontrolled step)
  mult     : multiplicative control a = sqrt2 grad q^[k] / (q^[k] + C) from the previous iterate, q^[0] = lam, `iters` Picard iterations
  oracle   : multiplicative control from the finite-difference reference
  cv       : a = 0 plus the additive control variate (the C -> infinity limit): rows minus (sqrt2 grad(mu E_l)).xi/sqrt h
  cv+mult  : both (Picard as in mult)
For each (K, variant) and `seeds` seeds: mean error, reactive-weighted error, relative error of nu_R, and the distance of
c to the quadrature solution of L1 (results/l1_<basis>_<name>_n<n>_h<h>.npy) if present.

usage: python l2_mc.py <system> <dx_ref> <n> <h> [basis] [C] [K ...]        e.g.  python l2_mc.py tw 0.0025 64 1e-4 bsp 0.1 4 16 64
"""
import os, sys, json
import numpy as np

import systems, reference, linear, dmis

HERE = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ("none", "mult", "oracle", "cv", "cv+mult")


def lam_from(S):
    def f(x):
        g = np.stack([(S.lam(x + 1e-5 * np.eye(2)[k]) - S.lam(x - 1e-5 * np.eye(2)[k])) / 2e-5 for k in range(2)], -1)
        return S.lam(x), g
    return f


def main(name, dx, n, h, basis="bsp", C=0.1, Ks=(4, 16, 64), seeds=5, iters=2, m_pts=None, variants=VARIANTS, wmode="uniform"):
    S = systems.get(name)
    ref = reference.load(name, dx)
    interp = dmis.GridInterp(S, *ref[:3])
    linear.REF_Q = interp
    m_pts = m_pts or max(256, 4 * n)
    tag = basis if wmode == "uniform" else f"{basis}_{wmode.replace(':', '_')}"
    cq_path = os.path.join(HERE, "results", f"l1_{tag}_{name}_n{n}_h{h:g}.npy")
    c_quad = np.load(cq_path) if os.path.exists(cq_path) else None
    out = {}
    print(f"{'variant':8s} {'K':>3} {'it':>2} {'mean err':>18} {'reac err':>18} {'nu_R rel':>18} {'|c-c_quad|/|c|':>15}")
    for K in Ks:
        for var in variants:
            cv = var.startswith("cv")
            errs = []
            for s in range(seeds):
                if var in ("none", "cv"):
                    chain = [linear.fit(S, n, h, C, mode="mc", m_pts=m_pts, K=K, a_from=None, seed=s, basis=basis, cv=cv, wmode=wmode, verbose=False)]
                elif var == "oracle":
                    chain = [linear.fit(S, n, h, C, mode="mc", m_pts=m_pts, K=K, a_from=lambda x: (interp(x), interp.grad(x)),
                                        seed=s, basis=basis, cv=cv, wmode=wmode, verbose=False)]
                else:
                    chain, prev = [], None
                    for it in range(iters):
                        a_from = lam_from(S) if prev is None else (lambda x, p=prev: (p(x), p.grad(x)))
                        ans = linear.fit(S, n, h, C, mode="mc", m_pts=m_pts, K=K, a_from=a_from, seed=1000 * it + s,
                                         basis=basis, cv=cv, wmode=wmode, verbose=False)
                        chain.append(ans); prev = ans
                row = []
                for ans in chain:
                    ev = linear.evaluate(S, ans, ref)
                    dist = float(np.linalg.norm(ans.c - c_quad) / np.linalg.norm(c_quad)) if c_quad is not None else np.nan
                    row.append((ev["mean_err"], ev["reac_err"], ev["rel_stats"]["nu_R"], dist))
                errs.append(row)
            errs = np.array(errs)                     # (seeds, iters, 4)
            for it in range(errs.shape[1]):
                m, sd = errs[:, it].mean(0), errs[:, it].std(0)
                out[f"{var}_K{K}_it{it}"] = dict(mean_err=[m[0], sd[0]], reac_err=[m[1], sd[1]], nu_rel=[m[2], sd[2]], dist=[m[3], sd[3]])
                print(f"{var:8s} {K:3d} {it:2d} {m[0]:9.3e}±{sd[0]:8.2e} {m[1]:9.3e}±{sd[1]:8.2e} {m[2]:+9.2e}±{sd[2]:8.2e} {m[3]:7.3e}±{sd[3]:7.1e}", flush=True)
            with open(os.path.join(HERE, "results", f"l2_{tag}_{name}_n{n}_h{h:g}_C{C}.json"), "w") as f:
                json.dump(out, f, indent=1)


if __name__ == "__main__":
    # python l2_mc.py <system> <dx_ref> <n> <h> [basis] [C] [--w wmode] [--v var1,var2] [K ...]
    args = sys.argv[1:]
    name, dx, n, h = args[0], float(args[1]), int(args[2]), float(args[3])
    rest = args[4:]
    basis = rest.pop(0) if rest and not rest[0].startswith("--") else "bsp"
    C = float(rest.pop(0)) if rest and not rest[0].startswith("--") else 0.1
    wmode, variants = "uniform", VARIANTS
    while rest and rest[0].startswith("--"):
        if rest[0] == "--w":
            wmode = rest[1]
        elif rest[0] == "--v":
            variants = tuple(rest[1].split(","))
        rest = rest[2:]
    Ks = tuple(int(a) for a in rest) or (4, 16, 64)
    main(name, dx, n, h, basis=basis, C=C, Ks=Ks, wmode=wmode, variants=variants)
