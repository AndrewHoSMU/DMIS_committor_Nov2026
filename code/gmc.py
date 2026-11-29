"""Monte Carlo committor of the continuous SDE at a few points (Euler, small h, GPU), to arbitrate between the FD
reference and a DMIS solution.   usage: python gmc.py <system> [<q.npy of a DMIS solution>] [h] [n_walk]"""
import sys, math
import numpy as np
import torch
import gsys, gref, glin, dmis

name = sys.argv[1]
qpath = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
h = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4
n_walk = int(sys.argv[4]) if len(sys.argv) > 4 else 200000
S = gsys.get(name); ref = glin.load_ref(name)
xs, ys, qref = ref[0], ref[1], ref[2]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")      # CUDA_VISIBLE_DEVICES='' forces the CPU
n_pts = int(sys.argv[5]) if len(sys.argv) > 5 else 6
sig = torch.tensor(S.sigma, device=dev, dtype=torch.float64)
lo = torch.tensor([S.box[0][0], S.box[1][0]], device=dev, dtype=torch.float64)
hi = torch.tensor([S.box[0][1], S.box[1][1]], device=dev, dtype=torch.float64)
pts = {"ms": [(-0.5, 0.0), (-0.3, 0.5), (0.3, 0.0), (0.0, 0.8), (-0.8, 0.3), (-1.2, 0.0)],
       "udw": [(-0.5, 0.0), (0.0, 1.0), (0.0, -1.0), (-1.0, 1.5), (1.0, -1.5), (0.0, 3.0)]}[name]
interp_ref = dmis.GridInterp(S, xs, ys, qref)
interp_dmis = dmis.GridInterp(S, xs, ys, np.load(qpath).astype(float)) if qpath else None
gen = torch.Generator(device=dev); gen.manual_seed(0)
print(f"{name}: MC with h={h:g}, {n_walk} walkers per point, on {dev}", flush=True)
for p in pts[:n_pts]:
    x = torch.tensor(p, device=dev, dtype=torch.float64).repeat(n_walk, 1)
    alive = torch.ones(n_walk, dtype=torch.bool, device=dev)
    hitB = torch.zeros(n_walk, dtype=torch.bool, device=dev)
    steps = 0
    while alive.any() and steps < int(200 / h):
        xa = x[alive]
        xi = torch.randn((len(xa), S.m), device=dev, generator=gen, dtype=torch.float64)
        xa = xa + S.drift(0.0, xa, torch) * h + (xi @ sig.T) * math.sqrt(h)
        xa = torch.maximum(torch.minimum(torch.where(xa > hi, 2 * hi - xa, torch.where(xa < lo, 2 * lo - xa, xa)), hi), lo)
        x[alive] = xa
        a = S._inA(xa, torch); b = S._inB(xa, torch)
        idx = alive.nonzero().squeeze(-1)
        hitB[idx[b]] = True
        alive[idx[a | b]] = False
        steps += 1
    q = hitB.double().mean().item(); se = math.sqrt(q * (1 - q) / n_walk)
    P = np.array([p])
    line = f"  x={p}: MC {q:.4f} +- {se:.4f}   FD {interp_ref(P)[0]:.4f}"
    if interp_dmis is not None:
        line += f"   DMIS {interp_dmis(P)[0]:.4f}"
    print(line + f"   (unabsorbed {int(alive.sum())}, {steps} steps)", flush=True)
