"""L0: predicted and measured variance of the one-step residual at the reference committor, with and without control.

Predictions (design Section 1.2, with sigma = sqrt2 I so sigma^T M sigma = 2M):
    without control:  Var(r)/h^2 ~ |sigma^T grad q|^2 / h = 2 |grad q|^2 / h
    with control:     Var(r)/h^2 ~ 2 |B|_F^2,   B = (q + C) * Hess log(q + C) = Hess q - grad q grad q^T / (q + C)
Measured: Var over n_xi draws of r/h at 200 points (100 on the q = 0.5 band, 100 uniform), using the FD reference q
(bilinear) and its Hessian by finite differences of the bilinear gradient on the grid scale.

usage: python l0_gain.py tw 0.005
"""
import os, sys, json
import numpy as np

import systems, reference, dmis

HERE = os.path.dirname(os.path.abspath(__file__))


def hess_fd(interp, x, eps):
    H = np.zeros(x.shape + (2,))
    for k in range(2):
        e = np.zeros(2); e[k] = eps
        H[..., :, k] = (interp.grad(x + e) - interp.grad(x - e)) / (2 * eps)
    return 0.5 * (H + np.swapaxes(H, -1, -2))


def main(name, dx, hs=(1e-3, 1e-4, 1e-5), Cs=(0.01, 0.1, 1.0), n_xi=20000, seed=0):
    S = systems.get(name)
    xs, ys, q, U = reference.load(name, dx)
    interp = dmis.GridInterp(S, xs, ys, q)
    rng = np.random.default_rng(seed)
    # points: 100 on the band 0.4 < q < 0.6, 100 uniform in the box outside A, B
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X, Y], -1).reshape(-1, 2)
    band = P[(q.ravel() > 0.4) & (q.ravel() < 0.6)]
    pts_band = band[rng.choice(len(band), 100, replace=False)]
    (x0, x1), (y0, y1) = S.box
    pts_uni = rng.uniform([x0, y0], [x1, y1], size=(100, 2))
    pts_uni = pts_uni[~(S.inA(pts_uni) | S.inB(pts_uni))]
    rho = np.exp(-(U - U.min())); rho /= rho.sum() * dx * dx
    out = {}
    for label, pts in (("band", pts_band), ("uniform", pts_uni)):
        qv, gq = interp(pts), interp.grad(pts)
        H = hess_fd(interp, pts, 2 * dx)
        pred_nc = 2 * (gq**2).sum(-1)                       # times 1/h
        for C in Cs:
            B = H - gq[:, :, None] * gq[:, None, :] / (qv + C)[:, None, None]
            pred_c = 2 * (B**2).sum((-1, -2))
            for h in hs:
                a = dmis.control(S, qv, gq, C, h)
                clipped = float(np.mean(np.linalg.norm(dmis.SIG * gq / (qv + C)[:, None], axis=-1) > 0.5 / np.sqrt(h)))
                xi = rng.standard_normal((n_xi, len(pts), 2))
                res = {}
                for ctrl in (True, False):
                    aa = a if ctrl else np.zeros_like(a)
                    xt, z = dmis.step(S, pts, aa, xi, h)
                    r = z * (interp(xt) + C) - (qv + C)
                    res[ctrl] = (r.var(0) / h**2, r.mean(0) / h)
                var_c, mean_c = res[True]; var_nc, mean_nc = res[False]
                key = f"{label}_C{C}_h{h:g}"
                out[key] = dict(
                    pred_nc=float(np.median(pred_nc / h)), meas_nc=float(np.median(var_nc)),
                    pred_c=float(np.median(pred_c)), meas_c=float(np.median(var_c)),
                    ratio_pred=float(np.median(pred_nc / h / np.maximum(pred_c, 1e-300))),
                    ratio_meas=float(np.median(var_nc / np.maximum(var_c, 1e-300))),
                    abs_a_med=float(np.median(np.linalg.norm(a, axis=-1))), clip_frac=clipped,
                    mean_c=float(np.median(np.abs(mean_c))), mean_nc=float(np.median(np.abs(mean_nc))),
                    zmin=float(z.min()), zmax=float(z.max()))
                o = out[key]
                print(f"{key:22s} no-ctrl pred {o['pred_nc']:9.3e} meas {o['meas_nc']:9.3e} | ctrl pred {o['pred_c']:9.3e} "
                      f"meas {o['meas_c']:9.3e} | ratio pred {o['ratio_pred']:8.1f} meas {o['ratio_meas']:8.1f} | "
                      f"|a| {o['abs_a_med']:6.2f} clip {o['clip_frac']:.2f} | |E r|/h ctrl {o['mean_c']:.2e} none {o['mean_nc']:.2e}")
    with open(os.path.join(HERE, "results", f"l0_{name}.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]))
