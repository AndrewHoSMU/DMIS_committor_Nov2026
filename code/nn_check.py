"""Warm-start check of the network loss: fit psi_theta to the reference by regression, then (i) report the DMIS loss,
its per-region breakdown and the mean one-step residual E[r]/h against the generator residual of the fitted net,
(ii) continue with the DMIS loss for `steps` steps and see whether the solution stays.
usage: python nn_check.py <system> [ctrl] [h] [pts] [steps] [lr]"""
import sys, math, time
import numpy as np
import torch
import systems, reference, linear, dmis, nn

name = sys.argv[1]
ctrl = sys.argv[2] if len(sys.argv) > 2 else "mult"
h = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4
pts = sys.argv[4] if len(sys.argv) > 4 else "mixed"
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 3000
lr = float(sys.argv[6]) if len(sys.argv) > 6 else 1e-3
C = 0.1
nn.set_dtype(32)
S = systems.get(name); ref = reference.load(name, 0.0025); T = nn.TSystem(S)
interp = dmis.GridInterp(S, *ref[:3])
gen = torch.Generator(device=nn.DEV); gen.manual_seed(0)
torch.manual_seed(0)
net = nn.Net(T).to(nn.DEV)
samp = nn.Sampler(T, pts, ref, 20.0, gen, h=h, C=C)

# regression pretraining
opt = torch.optim.Adam(net.parameters(), 1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000, eta_min=1e-5)
for it in range(4000):
    x = samp(4096)
    qr = torch.tensor(interp(x.cpu().numpy()), device=nn.DEV, dtype=nn.DT)
    loss = ((net(x) - qr) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
ev, _ = nn.evaluate(net, S, ref)
print(f"after regression: mean err {ev['mean_err']:.2e} reac {ev['reac_err']:.2e} nu_R {ev['rel_stats']['nu_R']:+.2e} Z_AB {ev['rel_stats']['Z_AB']:+.2e}")

# loss value and breakdown
x = samp(65536)
with torch.no_grad():
    dU = (T.U(x) - T.Umin)
    for c in ("none", "mult"):
        rr, mask = nn.products(net, T, x, h, C, c, gen)
        v = (rr / h**2)[mask]
        print(f"  loss ({c}): {v.mean():.3e}  std {v.std():.2e};  by dU: ", end="")
        for lo, hi in ((0, 4), (4, 8), (8, 12), (12, 20)):
            sel = ((dU >= lo) & (dU < hi))[mask]
            print(f"[{lo},{hi}) {v[sel].mean():9.3e} ({int(sel.sum())}) ", end="")
        print()
# generator residual of the fitted net by autograd vs E[r]/h from many draws
xs = samp(512)
xg = xs.detach().requires_grad_(True)
q = net(xg); g = torch.autograd.grad(q.sum(), xg, create_graph=True)[0]
lap = sum(torch.autograd.grad(g[:, k].sum(), xg, retain_graph=True)[0][:, k] for k in range(2))
Lq = (lap + (T.drift(xs) * g).sum(-1)).detach()
with torch.no_grad():
    acc = torch.zeros(len(xs), device=nn.DEV)
    n_rep = 200
    for _ in range(n_rep):
        q0, g0 = net.q_grad(xs, create_graph=False)
        a = nn.control(g0, q0, C, h)
        xi = torch.randn((64,) + xs.shape, device=nn.DEV, generator=gen)
        xt = T.reflect(xs + (T.drift(xs) + nn.SIG * a) * h + nn.SIG * xi * math.sqrt(h))
        z = torch.exp(-(a * xi).sum(-1) * math.sqrt(h) - 0.5 * (a * a).sum(-1) * h)
        r = z * (net(xt.reshape(-1, 2)).reshape(64, -1) + C) - (q0 + C)
        acc += r.mean(0) / h
    Er = acc / n_rep
sel = ~T.inAB(xs)
print(f"  E[r]/h vs Lq (controlled, 12800 draws/pt): corr {np.corrcoef(Er[sel].cpu(), Lq[sel].cpu())[0,1]:.4f}, "
      f"|Lq| mean {Lq[sel].abs().mean():.3e}, |E[r]/h - Lq| mean {(Er - Lq)[sel].abs().mean():.3e}, "
      f"E[(Lq)^2] {(Lq[sel]**2).mean():.3e}")

# continue with the DMIS loss
opt = torch.optim.Adam(net.parameters(), lr)
hist = []
t0 = time.time()
for it in range(1, steps + 1):
    x = samp(2048)
    loss = nn.loss_fn(net, T, x, h, C, ctrl, gen)
    opt.zero_grad(); loss.backward(); opt.step()
    hist.append(loss.item())
    if it % 500 == 0:
        ev, _ = nn.evaluate(net, S, ref)
        print(f"  DMIS {ctrl} step {it}: loss {np.mean(hist[-500:]):.3e}  mean err {ev['mean_err']:.2e} reac {ev['reac_err']:.2e} "
              f"nu_R {ev['rel_stats']['nu_R']:+.2e} Z_AB {ev['rel_stats']['Z_AB']:+.2e}  {time.time()-t0:.0f}s", flush=True)
