"""Collect results/nn_*.json into the N1 / N2 / N3 tables (markdown to stdout).
usage: python nn_tables.py"""
import os, glob, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = {"tw": (4.2e-3, 0.034, 0.087), "mb": (2.7e-2, 0.004, 0.0), "rmb": (1.3e-2, 0.011, 0.22)}   # REACT-VM best: mean err, |nu_R rel|, |Z_AB rel|


def load():
    out = {}
    for f in sorted(glob.glob(os.path.join(HERE, "results", "nn_*.json"))):
        base = os.path.basename(f)[:-5]
        if "check" in base or "smoke" in base or "ema" in base:
            continue
        with open(f) as fh:
            out[base] = json.load(fh)
    return out


def fmt(v, sd=None, rel=False):
    if rel:
        return f"{100*v:+.1f}%" + (f" ± {100*sd:.1f}" if sd is not None and sd > 0 else "")
    return f"{v:.2e}" + (f" ± {sd:.1e}" if sd is not None and sd > 0 else "")


def summary(d):
    fin = np.array([[s["final"]["mean_err"], s["final"]["reac_err"], s["final"]["rel_stats"]["nu_R"],
                     s["final"]["rel_stats"]["Z_AB"], s["hist"][-1]["time"]] for s in d["seeds"].values()])
    return fin.mean(0), fin.std(0), len(fin)


def main():
    R = load()
    print("### N1: both ansatze, h=1e-3, mixed points, control on, batch 2^14, 20k steps\n")
    print("| system | ansatz | seeds | mean err | reactive-weighted | nu_R rel | Z_AB rel | s/run | paper REACT-VM: mean err / nu_R / Z_AB |")
    print("|---|---|---|---|---|---|---|---|---|")
    for sysn in ("tw", "mb", "rmb"):
        for ans, tag in (("lin", ""), ("paper", "_paper")):
            for extra in ("", "_w2"):
                k = f"nn_{sysn}_mixed_mult_h0.001_C0.1{extra}_b16384{tag}"
                if k not in R:
                    continue
                m, sd, n = summary(R[k])
                p = PAPER[sysn]
                print(f"| {sysn} | {ans}{' width 2' if extra else ''} | {n} | {fmt(m[0], sd[0])} | {fmt(m[1], sd[1])} | "
                      f"{fmt(m[2], sd[2], True)} | {fmt(m[3], sd[3], True)} | {m[4]:.0f} | {p[0]:.1e} / {100*p[1]:.1f}% / {100*p[2]:.1f}% |")
    print("\n### N2: control variants, one seed (final EMA net; loss variance Var(r1 r2)/h^4 of each estimator at the end)\n")
    print("| system | h | trained with | mean err | reactive | nu_R rel | Z_AB rel | var none | var mult | var cv | s/run |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for sysn in ("tw", "mb"):
        for h in ("0.001", "0.0001", "1e-05"):
            for ctrl in ("none", "mult", "cv", "cvmult"):
                k = f"nn_{sysn}_mixed_{ctrl}_h{h}_C0.1_b16384"
                if k not in R:
                    continue
                d = R[k]; m, sd, n = summary(d)
                last = list(d["seeds"].values())[0]["hist"][-1]
                print(f"| {sysn} | {h} | {ctrl} | {fmt(m[0])} | {fmt(m[1])} | {fmt(m[2], rel=True)} | {fmt(m[3], rel=True)} | "
                      f"{last['var_none']:.1e} | {last['var_mult']:.1e} | {last.get('var_cv', float('nan')):.1e} | {m[4]:.0f} |")
    print("\n### N2: error against training step (EMA net, mean err), h=1e-3 and 1e-4\n")
    for sysn in ("tw", "mb"):
        for h in ("0.001", "0.0001"):
            rows = {}
            for ctrl in ("none", "mult", "cv", "cvmult"):
                k = f"nn_{sysn}_mixed_{ctrl}_h{h}_C0.1_b16384"
                if k in R:
                    hist = list(R[k]["seeds"].values())[0]["hist"]
                    rows[ctrl] = [(r["step"], r["ema_mean_err"]) for r in hist]
            if not rows:
                continue
            steps = [s for s, _ in next(iter(rows.values()))]
            print(f"{sysn}, h={h}: step | " + " | ".join(rows))
            for i, s in enumerate(steps):
                print(f"  {s:6d} | " + " | ".join(f"{rows[c][i][1]:.2e}" if i < len(rows[c]) else "-" for c in rows))
    print("\n### N3: point distributions, h=1e-3, control on, one seed\n")
    print("| system | points | mean err | reactive-weighted | rho-weighted | nu_R rel | Z_AB rel |")
    print("|---|---|---|---|---|---|---|")
    for sysn in ("tw", "mb"):
        for pts in ("uniform", "ucut", "rho", "mixed", "paths"):
            k = f"nn_{sysn}_{pts}_mult_h0.001_C0.1_b16384"
            if k not in R:
                continue
            d = R[k]; m, sd, n = summary(d)
            rho = np.mean([s["final"]["rho_err"] for s in d["seeds"].values()])
            print(f"| {sysn} | {pts} | {fmt(m[0], sd[0])} | {fmt(m[1], sd[1])} | {rho:.2e} | {fmt(m[2], sd[2], True)} | {fmt(m[3], sd[3], True)} |")


if __name__ == "__main__":
    main()
