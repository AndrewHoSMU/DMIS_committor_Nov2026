"""Figures for the gsys systems: reference / DMIS solution / error, with the q = 0.5 isolines and the sets.
usage: python gplot.py <udw|ms|ptw> <q.npy> <title> [phase]     -> figs/g_<system>_<title>.png
       <q.npy>: q on the reference grid (2-d), or [10, nx, ny] for ptw (phase index selects the panel; default 0)
       python gplot.py <system> ref <title>                      -> reference only (with the drift field)"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gsys, glin

name, path, title = sys.argv[1], sys.argv[2], sys.argv[3]
phase = int(sys.argv[4]) if len(sys.argv) > 4 else 0
S = gsys.get(name); ref = glin.load_ref(name)
xs, ys = ref[0], ref[1]
qref = ref[2][phase] if S.period is not None else ref[2]
t = float(ref[3][phase]) if S.period is not None else 0.0
X, Y = np.meshgrid(xs, ys, indexing="ij"); P = np.stack([X, Y], -1)
os.makedirs("figs", exist_ok=True)
lab = {"udw": ("x", "v"), "ms": ("u", "v"), "ptw": ("x", "y")}[name]


def decorate(a):
    a.contour(xs, ys, S.inA(P).astype(float).T, levels=[0.5], colors="w", linewidths=1)
    a.contour(xs, ys, S.inB(P).astype(float).T, levels=[0.5], colors="w", linewidths=1)
    if S.ebox != S.box:
        (ex0, ex1), (ey0, ey1) = S.ebox
        a.add_patch(plt.Rectangle((ex0, ey0), ex1 - ex0, ey1 - ey0, fill=False, color="k", lw=0.8, ls=":"))
    a.set_xlabel(lab[0]); a.set_ylabel(lab[1]); a.set_aspect("equal")


if path == "ref":
    fig, a = plt.subplots(figsize=(6, 5.5))
    im = a.pcolormesh(xs, ys, qref.T, cmap="RdYlBu_r", vmin=0, vmax=1, shading="auto", rasterized=True)
    a.contour(xs, ys, qref.T, levels=[0.5], colors="r", linewidths=1.5)
    s = max(1, len(xs) // 25)
    b = S.drift(t, P[::s, ::s])
    a.quiver(X[::s, ::s], Y[::s, ::s], b[..., 0], b[..., 1], color="k", alpha=0.5, width=0.003)
    decorate(a); a.set_title(f"{name} reference (FD){', t = ' + format(t, '.2f') if S.period is not None else ''}")
    plt.colorbar(im, ax=a, fraction=0.046)
    out = f"figs/g_{name}_{title}.png"
    plt.tight_layout(); plt.savefig(out, dpi=130); print("wrote", out); sys.exit()

arr = np.load(path).astype(float)
q = np.clip(arr[phase] if arr.ndim == 3 else arr, 0, 1)
e = q - qref
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for a, z, lab2 in ((ax[0], qref, "reference (FD)"), (ax[1], q, f"DMIS, {title}")):
    im = a.pcolormesh(xs, ys, z.T, cmap="RdYlBu_r", vmin=0, vmax=1, shading="auto", rasterized=True)
    a.contour(xs, ys, qref.T, levels=[0.5], colors="r", linewidths=1.5)
    a.contour(xs, ys, q.T, levels=[0.5], colors="k", linewidths=1.0, linestyles="--")
    decorate(a); a.set_title(lab2 + (f", t = {t:.2f}" if S.period is not None else ""))
    plt.colorbar(im, ax=a, fraction=0.046)
vmax = min(0.1, np.abs(e).max())
im = ax[2].pcolormesh(xs, ys, e.T, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto", rasterized=True)
decorate(ax[2]); ax[2].set_title(f"DMIS - reference (mean |.| {np.abs(e).mean():.1e})")
plt.colorbar(im, ax=ax[2], fraction=0.046)
out = f"figs/g_{name}_{title.replace(' ', '_').replace('=', '').replace('/', '')}" + (f"_p{phase}" if arr.ndim == 3 else "") + ".png"
plt.tight_layout(); plt.savefig(out, dpi=130); print("wrote", out)
