"""Figures for the arXiv manuscript (paper/figs/): for each of the six systems, one row with the reference committor,
the DMIS linear solve, the DMIS network, and the two error maps; plus the training curves of the control variants.
usage: python paper_figs.py            -> paper/figs/*.pdf, *.png
Requires the result files listed in BEST below (results/)."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
import systems, reference, linear, gsys, glin

OUT = "paper/figs"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "pdf.fonttype": 42, "figure.dpi": 150})
CMAP_Q = "viridis"            # sequential, one hue family, perceptually uniform
CMAP_E = "RdBu_r"             # diverging, neutral midpoint

# best solution of each ansatz per system (from RESULTS.md / RESULTS2.md)
BEST = {
    "tw":  dict(lin=("coef", 64, "results/l1_bsp_tw_n64_h1e-05.npy"),
                nn="results/nn_tw_mixed_cvmult_h0.0001_C0.1_b16384_q.npy",
                lin_lab=r"linear, $n=64$, $h=10^{-5}$", nn_lab=r"network, cv+mult, $h=10^{-4}$"),
    "mb":  dict(lin=("coef", 128, "results/l1_bsp_boltz_1_0_mb_n128_h0.001.npy"),
                nn="results/nn_mb_mixed_cvmult_h0.001_C0.1_boltz2_b16384_paper_q.npy",
                lin_lab=r"linear, $n=128$, $h=10^{-3}$, $w=\rho$", nn_lab=r"network, paper ansatz, $w=e^{-\Delta U/2}$"),
    "rmb": dict(lin=("coef", 64, "results/l1_bsp_boltz_2_0_rmb_n64_h0.0001.npy"),
                nn="results/nn_rmb_mixed_mult_h0.001_C0.1_boltz2_b16384_K10_q.npy",
                lin_lab=r"linear, $n=64$, $h=10^{-4}$, $w=e^{-\Delta U/2}$", nn_lab=r"network, 10-step window, $w=e^{-\Delta U/2}$"),
    "udw": dict(lin=("grid", None, "results/glin_udw_n192_h0.0001_quad_boltz2_bridge_r9_q.npy"),
                nn="results/gnn_udw_mixed_cvmult_h0.001_C0.1_dcut0.05_U20s40k_q.npy",
                lin_lab=r"linear, $n=192$, $h=10^{-4}$, bridge", nn_lab=r"network, layer exclusion, 40k steps"),
    "ms":  dict(lin=("grid", None, "results/glin_ms_n128_h0.001_quad_bridge_r9_q.npy"),
                nn="results/gnn_ms_uniform_cvmult_h0.001_C0.1_paper_bridge_q.npy",
                lin_lab=r"linear, $n=128$, $h=10^{-3}$, bridge", nn_lab=r"network, paper ansatz, bridge"),
    "ptw": dict(lin=("grid", None, "results/glin_ptw_n48_h0.001_quad_nt24_r9_q.npy"),
                nn="results/gnn_ptw_uniform_cvmult_h0.001_C0.1_q.npy",
                lin_lab=r"linear, $n=48$, $n_t=24$", nn_lab=r"network, cv+mult"),
}
TITLE = {"tw": "triple-well", "mb": "Müller–Brown", "rmb": "rugged Müller–Brown",
         "udw": "underdamped double well", "ms": "Maier–Stein", "ptw": "driven triple-well"}
LAB = {"tw": ("x", "y"), "mb": ("x", "y"), "rmb": ("x", "y"), "udw": ("x", "v"), "ms": ("u", "v"), "ptw": ("x", "y")}
PTW_PHASE = 3                 # t = 0.54


def load_system(name, phase=PTW_PHASE):
    """returns xs, ys, qref, q_lin, q_nn, draw(ax) decorator, (x-range, y-range) of the paper's box, t"""
    b = BEST[name]
    if name in ("tw", "mb", "rmb"):
        S = systems.get(name); xs, ys, qref, U = reference.load(name, 0.0025)
        X, Y = np.meshgrid(xs, ys, indexing="ij"); P = np.stack([X, Y], -1)
        kind, n, path = b["lin"]
        qlin = linear.Ansatz(S, linear.Bsplines(S, n), np.load(path))(P)
        qnn = np.load(b["nn"]).astype(float)
        ebox = S.box; t = None

        def decorate(a):
            for c in (S.A, S.B):
                a.add_patch(plt.Circle(c, S.rad, fill=False, color="w", lw=0.8))
            a.contour(xs, ys, (U - U.min()).T, levels=[16], colors="k", linewidths=0.35, alpha=0.6)
    else:
        S = gsys.get(name); ref = glin.load_ref(name)
        xs, ys = ref[0], ref[1]
        if S.period is not None:
            qref = ref[2][phase]; t = float(ref[3][phase])
        else:
            qref = ref[2]; t = None
        X, Y = np.meshgrid(xs, ys, indexing="ij"); P = np.stack([X, Y], -1)
        arr = np.load(b["lin"][2]).astype(float); qlin = arr[phase] if arr.ndim == 3 else arr
        arr = np.load(b["nn"]).astype(float); qnn = arr[phase] if arr.ndim == 3 else arr
        ebox = S.ebox

        def decorate(a):
            a.contour(xs, ys, S.inA(P).astype(float).T, levels=[0.5], colors="w", linewidths=0.8)
            a.contour(xs, ys, S.inB(P).astype(float).T, levels=[0.5], colors="w", linewidths=0.8)
    return xs, ys, qref, np.clip(qlin, 0, 1), np.clip(qnn, 0, 1), decorate, ebox, t


def ebox_mask(xs, ys, ebox):
    (x0, x1), (y0, y1) = ebox
    return np.ix_((xs > x0) & (xs < x1), (ys > y0) & (ys < y1))


def row(axs, name, show_titles):
    xs, ys, qref, qlin, qnn, decorate, ebox, t = load_system(name)
    m = ebox_mask(xs, ys, ebox)
    (x0, x1), (y0, y1) = ebox
    elin, enn = qlin - qref, qnn - qref
    err_lin, err_nn = np.abs(elin[m]).mean(), np.abs(enn[m]).mean()
    vmax = 0.05
    panels = [(qref, "reference (FD)", CMAP_Q, 0, 1), (qlin, "DMIS, linear", CMAP_Q, 0, 1), (qnn, "DMIS, network", CMAP_Q, 0, 1),
              (elin, "error, linear", CMAP_E, -vmax, vmax), (enn, "error, network", CMAP_E, -vmax, vmax)]
    ims = []
    for a, (z, lab, cm, lo, hi) in zip(axs, panels):
        im = a.pcolormesh(xs, ys, z.T, cmap=cm, vmin=lo, vmax=hi, shading="auto", rasterized=True)
        ims.append(im)
        if cm == CMAP_Q:
            a.contour(xs, ys, qref.T, levels=[0.5], colors="w", linewidths=1.2)
            if z is not qref:
                a.contour(xs, ys, z.T, levels=[0.5], colors="k", linewidths=0.8, linestyles="--")
        else:
            e = err_lin if z is elin else err_nn
            a.text(0.03, 0.97, f"mean {e:.1e}", transform=a.transAxes, ha="left", va="top", fontsize=6.5,
                   bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        decorate(a)
        a.set_xlim(x0, x1); a.set_ylim(y0, y1); a.set_aspect("equal")
        a.set_title(lab if show_titles else "", pad=2)
        a.set_xticks([]); a.set_yticks([])
    tt = f", $t={t:.2f}$" if t is not None else ""
    axs[0].set_ylabel(TITLE[name] + tt, fontsize=8)
    return ims


def panel_figure(names, fname):
    nr = len(names)
    H = (1.4 if names[0] == "tw" else 1.55) * nr + 0.3
    fig, axs = plt.subplots(nr, 5, figsize=(7.0, H), gridspec_kw=dict(wspace=0.05, hspace=0.12))
    axs = np.atleast_2d(axs)
    for i, name in enumerate(names):
        ims = row(axs[i], name, show_titles=(i == 0))
    fig.subplots_adjust(left=0.035, right=0.905, top=1 - 0.22 / H, bottom=0.01)
    fig.canvas.draw()
    top = axs[0, 4].get_position().y1; bot = axs[-1, 4].get_position().y0; mid = 0.5 * (top + bot)
    cax1 = fig.add_axes([0.915, mid + 0.03, 0.012, top - mid - 0.03]); cb1 = fig.colorbar(ims[0], cax=cax1); cb1.set_label("$q$", labelpad=2)
    cax2 = fig.add_axes([0.915, bot, 0.012, mid - bot - 0.03]); cb2 = fig.colorbar(ims[3], cax=cax2); cb2.set_label("error", labelpad=2)
    for cb in (cb1, cb2):
        cb.ax.tick_params(labelsize=7)
    fig.savefig(f"{OUT}/{fname}.pdf"); fig.savefig(f"{OUT}/{fname}.png", dpi=200); plt.close(fig)
    print("wrote", fname)


def isolines_figure():
    """q = 1/2 isolines of reference, linear and network for all six systems."""
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.4))
    for a, name in zip(axs.ravel(), ["tw", "mb", "rmb", "udw", "ms", "ptw"]):
        xs, ys, qref, qlin, qnn, decorate, ebox, t = load_system(name)
        (x0, x1), (y0, y1) = ebox
        a.pcolormesh(xs, ys, qref.T, cmap="Greys", vmin=-0.6, vmax=2.2, shading="auto", rasterized=True)
        a.contour(xs, ys, qref.T, levels=[0.5], colors="#555555", linewidths=2.2)
        a.contour(xs, ys, qlin.T, levels=[0.5], colors="#1b6ca8", linewidths=1.0)
        a.contour(xs, ys, qnn.T, levels=[0.5], colors="#d1495b", linewidths=1.0, linestyles="--")
        if name in ("tw", "mb", "rmb"):
            S = systems.get(name)
            for c in (S.A, S.B):
                a.add_patch(plt.Circle(c, S.rad, fill=False, color="k", lw=0.8))
        else:
            S = gsys.get(name); X, Y = np.meshgrid(xs, ys, indexing="ij"); P = np.stack([X, Y], -1)
            a.contour(xs, ys, S.inA(P).astype(float).T, levels=[0.5], colors="k", linewidths=0.8)
            a.contour(xs, ys, S.inB(P).astype(float).T, levels=[0.5], colors="k", linewidths=0.8)
        a.set_xlim(x0, x1); a.set_ylim(y0, y1); a.set_aspect("equal")
        a.set_title(TITLE[name] + (f", $t={t:.2f}$" if t is not None else ""), pad=3)
        a.set_xlabel(LAB[name][0], labelpad=0); a.set_ylabel(LAB[name][1], labelpad=0)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color="#555555", lw=2.2, label="reference"), Line2D([], [], color="#1b6ca8", lw=1.0, label="DMIS linear"),
                        Line2D([], [], color="#d1495b", lw=1.0, ls="--", label="DMIS network")], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(f"{OUT}/isolines.pdf"); fig.savefig(f"{OUT}/isolines.png", dpi=200); plt.close(fig)
    print("wrote isolines")


def ptw_phases_figure():
    """linear solve of the driven triple-well at five phases: reference isoline vs DMIS."""
    S = gsys.get("ptw"); ref = glin.load_ref("ptw"); xs, ys, qs, ts = ref
    qlin = np.load(BEST["ptw"]["lin"][2]).astype(float)
    X, Y = np.meshgrid(xs, ys, indexing="ij"); P = np.stack([X, Y], -1)
    phases = [0, 1, 2, 3, 4]
    fig, axs = plt.subplots(2, len(phases), figsize=(7.0, 3.1), gridspec_kw=dict(wspace=0.06, hspace=0.25))
    for j, k in enumerate(phases):
        for i, (z, cm, lo, hi) in enumerate([(np.clip(qlin[k], 0, 1), CMAP_Q, 0, 1), (np.clip(qlin[k], 0, 1) - qs[k], CMAP_E, -0.02, 0.02)]):
            a = axs[i, j]
            im = a.pcolormesh(xs, ys, z.T, cmap=cm, vmin=lo, vmax=hi, shading="auto", rasterized=True)
            if i == 0:
                a.contour(xs, ys, qs[k].T, levels=[0.5], colors="w", linewidths=1.2)
                a.contour(xs, ys, qlin[k].T, levels=[0.5], colors="k", linewidths=0.8, linestyles="--")
                a.set_title(f"$t={float(ts[k]):.2f}$", pad=2)
            a.contour(xs, ys, S.inA(P).astype(float).T, levels=[0.5], colors="w", linewidths=0.8)
            a.contour(xs, ys, S.inB(P).astype(float).T, levels=[0.5], colors="w", linewidths=0.8)
            a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
            if i == 1:
                e = np.abs((np.clip(qlin[k], 0, 1) - qs[k])[ebox_mask(xs, ys, S.ebox)]).mean()
                a.set_title(f"error, mean {e:.1e}", pad=2)
            ims = im if j == len(phases) - 1 else None
            if j == len(phases) - 1:
                cb = fig.colorbar(im, ax=a, fraction=0.05, pad=0.03); cb.ax.tick_params(labelsize=6)
    axs[0, 0].set_ylabel("DMIS linear"); axs[1, 0].set_ylabel("DMIS $-$ reference")
    fig.subplots_adjust(left=0.03, right=0.94, top=0.92, bottom=0.03)
    fig.savefig(f"{OUT}/ptw_phases.pdf"); fig.savefig(f"{OUT}/ptw_phases.png", dpi=200); plt.close(fig)
    print("wrote ptw_phases")


def training_figure():
    """EMA mean error against the step for the four control variants on TW (h = 1e-3 and 1e-4) and on ptw."""
    runs = {
        r"TW, $h=10^{-3}$": {c: f"results/nn_tw_mixed_{c}_h0.001_C0.1_b16384.json" for c in ("none", "mult", "cv", "cvmult")},
        r"TW, $h=10^{-4}$": {c: f"results/nn_tw_mixed_{c}_h0.0001_C0.1_b16384.json" for c in ("none", "mult", "cv", "cvmult")},
        r"driven TW, $h=10^{-3}$": {c: f"results/gnn_ptw_uniform_{c}_h0.001_C0.1.json" for c in ("none", "mult", "cv", "cvmult")},
    }
    col = {"none": "#7a7a7a", "mult": "#e0a100", "cv": "#1b6ca8", "cvmult": "#d1495b"}
    lab = {"none": "no control", "mult": "multiplicative (IS)", "cv": "additive variate", "cvmult": "both"}
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
    for a, (title, files) in zip(axs, runs.items()):
        for c, f in files.items():
            if not os.path.exists(f):
                print("missing", f); continue
            d = json.load(open(f)); s = d["seeds"][list(d["seeds"].keys())[0]]
            st = [h["step"] for h in s["hist"]]; e = [h.get("ema_mean_err", h["mean_err"]) for h in s["hist"]]
            a.semilogy(st, e, color=col[c], lw=1.6, label=lab[c], marker="o", ms=2.5)
        a.set_title(title, pad=3); a.set_xlabel("training step"); a.grid(alpha=0.25, lw=0.5)
    axs[0].set_ylabel("mean committor error")
    axs[0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/training.pdf"); fig.savefig(f"{OUT}/training.png", dpi=200); plt.close(fig)
    print("wrote training")


if __name__ == "__main__":
    panel_figure(["tw", "mb", "rmb"], "panels_overdamped")
    panel_figure(["udw", "ms", "ptw"], "panels_general")
    isolines_figure()
    ptw_phases_figure()
    training_figure()
