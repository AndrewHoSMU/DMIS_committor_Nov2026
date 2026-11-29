"""Variance of the product loss of a trained network against h, by control variant and energy band.
usage: python nn_vardiag.py <system> <state.pt> [ansatz]
Tests whether the controlled variance is flat in h (second-order term h xi^T grad^2 q xi, which the controls do not
remove) or decreases with h (first-order martingale term)."""
import sys, math
import numpy as np
import torch
import systems, reference, nn

name, path = sys.argv[1], sys.argv[2]
ansatz = sys.argv[3] if len(sys.argv) > 3 else "lin"
nn.set_dtype(64)
S = systems.get(name); ref = reference.load(name, 0.0025); T = nn.TSystem(S)
net = nn.Net(T, ansatz=ansatz).to(nn.DEV)
net.load_state_dict(torch.load(path, map_location=nn.DEV))
gen = torch.Generator(device=nn.DEV); gen.manual_seed(1)
x = nn.Sampler(T, "mixed", ref, 20.0, gen)(32768)
dU = (T.U(x) - T.Umin).detach()
bands = [(0, 4), (4, 8), (8, 12), (12, 20)]
print(f"{name} {path}: Var(r1 r2 / h^2) on 32768 mixed points, all / by U-Umin band {bands}")
for ctrl in ("none", "mult", "cv"):
    for h in (1e-2, 1e-3, 1e-4, 1e-5):
        with torch.no_grad():
            rr, mask = nn.products(net, T, x, h, 0.1, ctrl, gen)
        v = rr / h**2
        tot = float(v[mask].var())
        bb = " ".join(f"[{a},{b}) {float(v[mask & (dU >= a) & (dU < b)].var()):.1e}" for a, b in bands)
        print(f"  {ctrl:5s} h={h:.0e}: mean {float(v[mask].mean()):+.2e} var {tot:.1e} | {bb}")
# size of the second-order term: h^2 E[(xi^T H xi)^2] / h^2 with H the Hessian of q (autograd), on the same points
xg = x.clone().requires_grad_(True)
q = net(xg)
g = torch.autograd.grad(q.sum(), xg, create_graph=True)[0]
H = torch.stack([torch.autograd.grad(g[:, i].sum(), xg, retain_graph=True)[0] for i in range(2)], -1)  # (M,2,2)
with torch.no_grad():
    xi = torch.randn((2,) + x.shape, device=nn.DEV, generator=gen, dtype=nn.DT)
    s = torch.einsum("kmi,mij,kmj->km", xi, H, xi)                     # xi^T H xi, two draws
    lap = H[:, 0, 0] + H[:, 1, 1]
    prod = (s[0] * s[1])[mask]
    print(f"  second-order term (xi^T H xi)_1 (xi^T H xi)_2: mean {float(prod.mean()):+.2e} var {float(prod.var()):.1e};"
          f"  |grad q| mean {float(g.norm(dim=-1)[mask].mean()):.2f}, |Lap q| mean {float(lap[mask].abs().mean()):.2f}")
