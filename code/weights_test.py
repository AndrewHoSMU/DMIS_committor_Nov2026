"""Row-weight test for the quadrature solve: python weights_test.py <system> <n> <h> <wmode> [<wmode> ...]
Prints full-box mean error, error on U - U_min < 16, reactive-weighted error, and the rate errors."""
import sys
import numpy as np
import systems, reference, linear

import dmis
name, n, h = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
S = systems.get(name); ref = reference.load(name, 0.0025); xs, ys, qref, U = ref; dU = U - U.min()
linear.REF_Q = dmis.GridInterp(S, xs, ys, qref)
X, Y = np.meshgrid(xs, ys, indexing="ij"); P = np.stack([X, Y], -1)
for wmode in sys.argv[4:]:
    ans = linear.fit(S, n, h, 0.1, mode="quad", m_pts=max(256, 4 * n), wmode=wmode, verbose=False)
    ev = linear.evaluate(S, ans, ref)
    e = np.abs(np.clip(ans(P), 0, 1) - qref)
    print(f"{name} n={n} h={h:g} {wmode:16s}: mean err {ev['mean_err']:.3e} | dU<16 {e[dU<16].mean():.3e} | "
          f"reac {ev['reac_err']:.3e} | max {ev['max_err']:.3e} | nu_R {ev['rel_stats']['nu_R']:+.2e} "
          f"Z_AB {ev['rel_stats']['Z_AB']:+.2e} k_AB {ev['rel_stats']['k_AB']:+.2e}", flush=True)
    np.save(f"results/wt_{name}_n{n}_h{h:g}_{wmode.replace(':', '_')}.npy", ans.c)
