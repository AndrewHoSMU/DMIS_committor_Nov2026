"""Reaction statistics of saved solutions next to the paper's Table 1.
usage: python rates_table.py <system> <n> <coef.npy> [<label>]
       <coef.npy>: B-spline coefficients (1-d) or q on the 0.0025 reference grid (2-d, from nn.py; n ignored)"""
import sys
import numpy as np
import systems, reference, linear

name, n, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
label = sys.argv[4] if len(sys.argv) > 4 else path
S = systems.get(name); ref = reference.load(name, 0.0025)
arr = np.load(path)
ans = (lambda P, g=arr.astype(float): g) if arr.ndim == 2 else linear.Ansatz(S, linear.Bsplines(S, n), arr)
ev = linear.evaluate(S, ans, ref)
st_ref = reference.stats(S, *ref)
print(f"{name} {label}: mean err {ev['mean_err']:.3e}, reactive-weighted {ev['reac_err']:.3e}")
print(f"{'stat':6s} {'FD ref':>11s} {'DMIS':>11s} {'rel err':>9s} {'paper FEM':>11s}")
for k in ("nu_R", "k_AB", "k_BA", "p_A", "p_B", "Z_AB", "K_eq"):
    print(f"{k:6s} {st_ref[k]:11.4e} {ev['stats'][k]:11.4e} {ev['rel_stats'][k]:+9.2e} {reference.PAPER_FEM[name][k]:11.4e}")
