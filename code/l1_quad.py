"""L1: discretization and basis error of the one-step least-squares collocation, expectation by quadrature.

usage: python l1_quad.py <system> <dx_ref> <basis: bsp|hats> [--w <wmode>] [--h h1,h2,...] [n ...]
       e.g.  python l1_quad.py tw 0.0025 bsp 32 64 128        python l1_quad.py mb 0.0025 bsp --w boltz:4:0 64 128
Writes results/l1_<basis>[_<wmode>]_<name>.json, coefficient files, and prints a table
(mean |q - q_ref| over the box, reactive-weighted error, max error, relative errors of nu_R, Z_AB, k_AB).
"""
import os, sys, json
import numpy as np

import systems, reference, linear, dmis

HERE = os.path.dirname(os.path.abspath(__file__))
HS = [1e-3, 3e-4, 1e-4, 3e-5, 1e-5]


def main(name, dx, basis, ns, hs=HS, C=0.1, n_q=16, wmode="uniform"):
    S = systems.get(name)
    ref = reference.load(name, dx)
    linear.REF_Q = dmis.GridInterp(S, *ref[:3])
    tag = basis if wmode == "uniform" else f"{basis}_{wmode.replace(':', '_')}"
    out = {}
    print(f"{'n':>4} {'h':>8} {'mean err':>10} {'reac err':>10} {'max err':>9} {'nu_R rel':>9} {'Z_AB rel':>9} {'k_AB rel':>9}")
    for n in ns:
        m_pts = max(256, 4 * n)
        for h in hs:
            ans = linear.fit(S, n, h, C, mode="quad", m_pts=m_pts, n_q=n_q, basis=basis, wmode=wmode, verbose=False)
            ev = linear.evaluate(S, ans, ref)
            out[f"n{n}_h{h:g}"] = ev
            print(f"{n:4d} {h:8.1e} {ev['mean_err']:10.3e} {ev['reac_err']:10.3e} {ev['max_err']:9.3e} "
                  f"{ev['rel_stats']['nu_R']:9.2e} {ev['rel_stats']['Z_AB']:9.2e} {ev['rel_stats']['k_AB']:9.2e}", flush=True)
            np.save(os.path.join(HERE, "results", f"l1_{tag}_{name}_n{n}_h{h:g}.npy"), ans.c)
            with open(os.path.join(HERE, "results", f"l1_{tag}_{name}.json"), "w") as f:
                json.dump(out, f, indent=1)


if __name__ == "__main__":
    args = sys.argv[1:]
    name, dx, basis = args[0], float(args[1]), args[2]
    rest, wmode, hs = args[3:], "uniform", HS
    while rest and rest[0].startswith("--"):
        if rest[0] == "--w":
            wmode = rest[1]
        elif rest[0] == "--h":
            hs = [float(a) for a in rest[1].split(",")]
        rest = rest[2:]
    ns = [int(a) for a in rest] or [32, 64, 128]
    main(name, dx, basis, ns, hs=hs, wmode=wmode)
