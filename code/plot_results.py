"""Figures: reference committor, DMIS solution, and error map per system, with the q = 0.5 isolines.
usage: python plot_results.py <system> <n> <coef.npy> <title>     -> figs/<system>_<title>.png
       <coef.npy> is a B-spline coefficient vector (1-d) or q on the 0.0025 reference grid (2-d, from nn.py; n ignored)."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import systems, reference, linear

name, n, path, title = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
S = systems.get(name); xs, ys, qref, U = reference.load(name, 0.0025)
X, Y = np.meshgrid(xs, ys, indexing="ij"); P = np.stack([X, Y], -1)
arr = np.load(path)
q = np.clip(arr.astype(float) if arr.ndim == 2 else linear.Ansatz(S, linear.Bsplines(S, n), arr)(P), 0, 1)
e = q - qref
kind = "network" if arr.ndim == 2 else "linear"
dU = U - U.min()
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
for a, z, lab in ((ax[0], qref, "reference (FD)"), (ax[1], q, f"DMIS {kind}, {title}")):
    im = a.pcolormesh(xs, ys, z.T, cmap="RdYlBu_r", vmin=0, vmax=1, shading="auto", rasterized=True)
    a.contour(xs, ys, dU.T, levels=np.arange(0, 20, 2), colors="k", linewidths=0.3, alpha=0.5)
    a.contour(xs, ys, qref.T, levels=[0.5], colors="r", linewidths=1.5)
    a.contour(xs, ys, q.T, levels=[0.5], colors="k", linewidths=1.0, linestyles="--")
    a.set_title(lab); a.set_aspect("equal")
    plt.colorbar(im, ax=a, fraction=0.046)
vmax = min(0.1, np.abs(e).max())
im = ax[2].pcolormesh(xs, ys, e.T, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto", rasterized=True)
ax[2].contour(xs, ys, dU.T, levels=[16], colors="k", linewidths=0.6)
ax[2].set_title(f"DMIS - reference (mean |.| {np.abs(e).mean():.1e}; black: U-Umin=16)"); ax[2].set_aspect("equal")
plt.colorbar(im, ax=ax[2], fraction=0.046)
for a in ax:
    for c, col in ((S.A, "w"), (S.B, "w")):
        a.add_patch(plt.Circle(c, S.rad, fill=False, color=col, lw=1))
os.makedirs("figs", exist_ok=True)
out = f"figs/{name}_{title.replace(' ', '_').replace('=', '').replace('/', '')}.png"
plt.tight_layout(); plt.savefig(out, dpi=130)
print("wrote", out)
