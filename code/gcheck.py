"""One-step residual E_xi[r]/h (Gauss-Hermite) of the FD reference and of a DMIS solution on the same points.
usage: python gcheck.py <system> <q.npy> [h] [nq]"""
import sys
import numpy as np
import gsys, glin, dmis

name, path = sys.argv[1], sys.argv[2]
h = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
nq = int(sys.argv[4]) if len(sys.argv) > 4 else 12
S = gsys.get(name); ref = glin.load_ref(name)
xs, ys, qref = ref[0], ref[1], ref[2]
fr = dmis.GridInterp(S, xs, ys, qref)
fd = dmis.GridInterp(S, xs, ys, np.load(path).astype(float))
rng = np.random.default_rng(0)
(x0, x1), (y0, y1) = S.ebox
x = np.stack([rng.uniform(x0, x1, 40000), rng.uniform(y0, y1, 40000)], -1)
x = x[~S.inAB(x)]
nodes, w = np.polynomial.hermite_e.hermegauss(nq); w = w / w.sum()


def resid(f):
    m = np.zeros(len(x))
    for idx in np.ndindex(*([nq] * S.m)):
        xi = np.stack([np.full(len(x), nodes[i]) for i in idx], -1)
        xt, z = glin.step(S, 0.0, x, np.zeros((len(x), S.m)), xi, h)
        m += np.prod([w[i] for i in idx]) * f(xt)
    return (m - f(x)) / h


rr, rd = resid(fr), resid(fd)
U = S.U(x) if S.has_U() else np.zeros(len(x))
print(f"{name} h={h:g}: mean (E r/h)^2  reference {np.mean(rr**2):.3e}   DMIS {np.mean(rd**2):.3e}   (ratio {np.mean(rr**2)/np.mean(rd**2):.2f})")
print(f"  median |E r/h|: reference {np.median(np.abs(rr)):.3e}  DMIS {np.median(np.abs(rd)):.3e}")
d = np.linalg.norm(x - np.array(S.box).mean(1), axis=-1)
for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 2.0), (2.0, 10.0)):
    dA = np.minimum(S._dA(x, np), S._dB(x, np))
    msk = (dA >= lo) & (dA < hi)
    if msk.sum() > 50:
        print(f"  distance to nearest set in [{lo},{hi}): n={msk.sum():6d}  ref {np.mean(rr[msk]**2):.3e}  DMIS {np.mean(rd[msk]**2):.3e}")
