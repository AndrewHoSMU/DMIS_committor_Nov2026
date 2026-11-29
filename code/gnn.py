"""Network ansatz with the one-step DMIS product loss for the systems of gsys.py (udw, ms, ptw).

Same construction as nn.py with a general drift b(t, x), a constant 2 x m noise matrix sigma and, for the periodic
system, the time as an input (cos 2 pi t/T, sin 2 pi t/T) and q(t + h, xt) in the residual:
    xt = x + (b(t, x) + sigma a) h + sigma xi sqrt h,   z = exp(-a.xi sqrt h - |a|^2 h/2),   xi in R^m,
    r = z (q(t+h, xt) + C) - (q(t, x) + C),   a = sigma^T grad q / (q + C) detached, clipped at |a| <= 0.5/sqrt h,
    loss = mean(r1 r2) / h^2 (two independent draws).
Control (--ctrl): none | mult | cv | cv+mult (cv: r -= (sigma^T grad q - (q+C) a).xi sqrt h with grad q in the graph).
Ansatz (--ansatz): lin = lam + mu psi | paper = dA psi1 / (dA psi1 + dB psi2) (softplus outputs).
Points (--pts): uniform (box, random phase for ptw) | ucut (U - Umin < Ucut, udw only) | rho (exp(-U) on the reference
grid, udw only) | mixed (half ucut, half rho; = uniform where no U) | paths (half: walkers under the controlled dynamics,
reinjected uniformly when they reach B; half: uniform/ucut).
Weights (--w): uniform | boltz:T (needs U).  Window (--Kw): Kw substeps per residual (none/mult only).
Metrics (glin.evaluate): mean error over the box (averaged over the 10 phases for ptw), the paper's q = 0.5 level, and
the rho q(1-q)-weighted error where rho is known.

usage: python gnn.py <udw|ms|ptw> [--pts mixed] [--ctrl cv+mult] [--h 1e-3] [--C 0.1] [--steps 20000] [--batch 16384]
                     [--seeds 0,1,2] [--width 1] [--Ucut 8] [--eval_every 2000] [--dtype 32] [--lr 1e-3] [--w uniform]
                     [--Kw 1] [--ansatz lin] [--ema 0.999] [--tag x]
writes results/gnn_<system>_<pts>_<ctrl>_h<h>_C<C>[_w<width>][_<w>][_b<batch>][_K<Kw>][_<ansatz>][_<tag>].json, _q.npy, _s<seed>.pt
"""
import os, sys, json, time, math, copy
import numpy as np
import torch

import gsys, glin

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = torch.float64


def set_dtype(bits):
    global DT
    DT = torch.float64 if int(bits) == 64 else torch.float32
    torch.set_default_dtype(DT)


set_dtype(64)


class TG:
    """torch view of a gsys.GSystem."""

    def __init__(self, S):
        self.S, self.m, self.period = S, S.m, S.period
        self.sigma = torch.tensor(S.sigma, device=DEV, dtype=DT)             # (2, m)
        (x0, x1), (y0, y1) = S.box
        self.lo = torch.tensor([x0, y0], device=DEV, dtype=DT); self.hi = torch.tensor([x1, y1], device=DEV, dtype=DT)
        self.Umin = S.Umin

    def drift(self, t, x):
        return self.S.drift(t, x, torch)

    def has_U(self):
        return self.S.has_U()

    def U(self, x):
        return self.S.U(x, torch)

    def dA(self, x):
        return self.S.dA(x, torch)

    def dB(self, x):
        return self.S.dB(x, torch)

    def inAB(self, x):
        return self.S._inA(x, torch) | self.S._inB(x, torch)

    def inB(self, x):
        return self.S._inB(x, torch)

    def lam_mu(self, x):
        a, b = self.dA(x), self.dB(x)
        s = (a + b).clamp(min=1e-300)
        return a / s, a * b / s

    def reflect(self, x):
        x = torch.where(x < self.lo, 2 * self.lo - x, x)
        x = torch.where(x > self.hi, 2 * self.hi - x, x)
        return torch.maximum(torch.minimum(x, self.hi), self.lo)


class Net(torch.nn.Module):
    def __init__(self, T, width=1, hidden=(32, 64, 128, 64, 32), ansatz="lin"):
        super().__init__()
        d = 4 if T.period is not None else 2
        layers = []
        for w in hidden:
            layers += [torch.nn.Linear(d, w * width), torch.nn.Tanh()]
            d = w * width
        layers += [torch.nn.Linear(d, 1 if ansatz == "lin" else 2)]
        self.psi = torch.nn.Sequential(*layers)
        self.T, self.ansatz = T, ansatz

    def feats(self, t, x):
        if self.T.period is None:
            return x
        w = 2 * math.pi / self.T.period
        tt = t if torch.is_tensor(t) else torch.full((len(x),), float(t), device=x.device, dtype=x.dtype)
        return torch.cat([x, torch.cos(w * tt)[:, None], torch.sin(w * tt)[:, None]], -1)

    def forward(self, t, x):
        p = self.psi(self.feats(t, x))
        if self.ansatz == "lin":
            lam, mu = self.T.lam_mu(x)
            return lam + mu * p.squeeze(-1)
        p = torch.nn.functional.softplus(p) + 1e-12
        a, b = self.T.dA(x) * p[:, 0], self.T.dB(x) * p[:, 1]
        return a / torch.clamp(a + b, min=1e-300)

    def q_grad(self, t, x, create_graph):
        with torch.enable_grad():
            xg = x.detach().requires_grad_(True)
            q = self(t, xg)
            g = torch.autograd.grad(q.sum(), xg, create_graph=create_graph, retain_graph=True)[0]
        return q, g


# ------------------------------------------------------------------ samplers
class Sampler:
    def __init__(self, T, mode, ref, Ucut, gen, h=None, C=None, n_walk=1024):
        self.T, self.mode, self.Ucut, self.gen, self.h, self.C, self.n_walk = T, mode, Ucut, gen, h, C, n_walk
        xs, ys = ref[0], ref[1]
        self.dx = float(xs[1] - xs[0])
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        self.cells = torch.tensor(np.stack([X, Y], -1).reshape(-1, 2), device=DEV, dtype=DT)
        if T.has_U():
            U = T.S.U(np.stack([X, Y], -1))
            p = np.exp(-(U - U.min())).ravel(); p[T.S.inAB(np.stack([X, Y], -1)).ravel()] = 0.0
            self.cdf = torch.tensor(np.cumsum(p / p.sum()), device=DEV, dtype=torch.float64)
        self.walk = None

    def _phase(self, M):
        if self.T.period is None:
            return 0.0
        return torch.rand(M, device=DEV, generator=self.gen, dtype=DT) * self.T.period

    def uniform(self, M):
        u = torch.rand((M, 2), device=DEV, generator=self.gen, dtype=DT)
        return self.T.lo + (self.T.hi - self.T.lo) * u

    def ucut(self, M):
        if not self.T.has_U():
            return self.uniform(M)
        out = []
        n = 0
        while n < M:
            x = self.uniform(4 * M)
            x = x[self.T.U(x) - self.T.Umin < self.Ucut]
            out.append(x); n += len(x)
        return torch.cat(out)[:M]

    def rho(self, M):
        u = torch.rand(M, device=DEV, generator=self.gen, dtype=torch.float64)
        idx = torch.searchsorted(self.cdf, u).clamp(max=len(self.cdf) - 1)
        x = self.cells[idx] + (torch.rand((M, 2), device=DEV, generator=self.gen, dtype=DT) - 0.5) * self.dx
        return x

    def paths(self, M, net):
        T = self.T
        if self.walk is None:
            self.walk = self.ucut(self.n_walk)
            self.walk_t = self._phase(self.n_walk)
        with torch.no_grad():
            x, t = self.walk, self.walk_t
            for _ in range(10):
                q, g = net.q_grad(t, x, create_graph=False)
                a = control(g.detach(), q.detach(), self.C, self.h, T.sigma)
                xi = torch.randn((len(x), T.m), device=DEV, generator=self.gen, dtype=DT)
                x = T.reflect(x + (T.drift(t, x) + a @ T.sigma.T) * self.h + (xi @ T.sigma.T) * math.sqrt(self.h))
                if T.period is not None:
                    t = (t + self.h) % T.period
                hit = T.inB(x)
                if hit.any():
                    x[hit] = self.ucut(int(hit.sum()))
            self.walk, self.walk_t = x, t
        idx = torch.randint(0, self.n_walk, (M,), device=DEV, generator=self.gen)
        return self.walk_t[idx] if T.period is not None else 0.0, self.walk[idx]

    def __call__(self, M, net=None):
        if self.mode == "uniform":
            return self._phase(M), self.uniform(M)
        if self.mode == "ucut":
            return self._phase(M), self.ucut(M)
        if self.mode == "rho":
            return self._phase(M), self.rho(M)
        if self.mode == "mixed":
            if not self.T.has_U():
                return self._phase(M), self.uniform(M)
            return self._phase(M), torch.cat([self.ucut(M // 2), self.rho(M - M // 2)])
        if self.mode == "paths":
            t2, x2 = self.paths(M - M // 2, net)
            t1, x1 = self._phase(M // 2), self.ucut(M // 2)
            if self.T.period is None:
                return 0.0, torch.cat([x1, x2])
            return torch.cat([t1, t2]), torch.cat([x1, x2])
        raise ValueError(self.mode)


def control(g, q, C, h, sigma, clip=0.5):
    a = (g @ sigma) / (q + C)[..., None]
    n = a.norm(dim=-1, keepdim=True)
    return a * torch.clamp((clip / math.sqrt(h)) / torch.clamp(n, min=1e-300), max=1.0)


# ------------------------------------------------------------------ loss
OPT = {"dcut": 0.0, "bridge": False}      # layer exclusion / Brownian-bridge absorption (set by train)


def point_mask(T, x):
    """points that carry an equation: outside A u B and, with dcut, outside the layer of width dcut around them."""
    mask = ~T.inAB(x)
    if OPT["dcut"] > 0:
        dA, dB = T.S.raw_dist(x, torch)
        mask = mask & (dA >= OPT["dcut"]) & (dB >= OPT["dcut"])
    return mask


def _t_plus(T, t, h):
    if T.period is None:
        return t
    return (t + h) % T.period


def products(net, T, t, x, h, C, ctrl, gen, n_draw=2):
    mask = point_mask(T, x)
    if ctrl == "none":
        q = net(t, x); g = None; a = torch.zeros((len(x), T.m), device=DEV, dtype=DT)
    elif ctrl == "mult":
        q, g = net.q_grad(t, x, create_graph=False); a = control(g.detach(), q.detach(), C, h, T.sigma)
    elif ctrl == "cv":
        q, g = net.q_grad(t, x, create_graph=True); a = torch.zeros((len(x), T.m), device=DEV, dtype=DT)
    elif ctrl == "cv+mult":
        q, g = net.q_grad(t, x, create_graph=True); a = control(g.detach(), q.detach(), C, h, T.sigma)
    else:
        raise ValueError(ctrl)
    b = T.drift(t, x)
    xi = torch.randn((n_draw, len(x), T.m), device=DEV, generator=gen, dtype=DT)
    xt = T.reflect(x + (b + a @ T.sigma.T) * h + (xi @ T.sigma.T) * math.sqrt(h))
    z = torch.exp(-(a * xi).sum(-1) * math.sqrt(h) - 0.5 * (a * a).sum(-1) * h)
    t1 = _t_plus(T, t, h)
    tt = t1.repeat(n_draw) if torch.is_tensor(t1) else t1
    qt = net(tt, xt.reshape(-1, 2)).reshape(n_draw, -1)
    if OPT["bridge"]:
        pA, pB = glin.bridge(T.S, x, xt, h, torch)
        s = (1 - pA) * (1 - pB)
        r = z * (s * (qt + C) + pA * C + pB * (1 + C)) - (q + C)
    else:
        r = z * (qt + C) - (q + C)
    if ctrl.startswith("cv"):
        r = r - ((g @ T.sigma - (q + C)[:, None] * a) * xi).sum(-1) * math.sqrt(h)
    return r[0] * r[1], mask


def products_window(net, T, t, x, h, C, ctrl, gen, Kw, n_draw=2):
    assert ctrl in ("none", "mult")
    mask = point_mask(T, x)
    q0 = net(t, x)
    xk = x.unsqueeze(0).expand(n_draw, -1, -1).reshape(-1, 2)
    tk = t.repeat(n_draw) if torch.is_tensor(t) else t
    logz = torch.zeros(len(xk), device=DEV, dtype=DT)
    with torch.no_grad():
        for _ in range(Kw):
            if ctrl == "mult":
                qk, gk = net.q_grad(tk, xk, create_graph=False)
                a = control(gk, qk, C, h, T.sigma)
            else:
                a = torch.zeros((len(xk), T.m), device=DEV, dtype=DT)
            xi = torch.randn((len(xk), T.m), device=DEV, generator=gen, dtype=DT)
            logz = logz - (a * xi).sum(-1) * math.sqrt(h) - 0.5 * (a * a).sum(-1) * h
            xk = T.reflect(xk + (T.drift(tk, xk) + a @ T.sigma.T) * h + (xi @ T.sigma.T) * math.sqrt(h))
            tk = _t_plus(T, tk, h)
    qt = net(tk, xk).reshape(n_draw, -1)
    r = torch.exp(logz).reshape(n_draw, -1) * (qt + C) - (q0 + C)
    return r[0] * r[1], mask


def weights(net, T, x, wmode):
    if wmode == "uniform":
        return torch.ones(len(x), device=DEV, dtype=DT)
    if wmode.startswith("boltz:"):
        Tb = float(wmode.split(":")[1])
        with torch.no_grad():
            return torch.exp(-(T.U(x) - T.Umin) / Tb)
    raise ValueError(wmode)


def loss_fn(net, T, t, x, h, C, ctrl, gen, wmode="uniform", Kw=1):
    rr, mask = (products(net, T, t, x, h, C, ctrl, gen) if Kw == 1 else products_window(net, T, t, x, h, C, ctrl, gen, Kw))
    w = weights(net, T, x, wmode) * mask
    return (rr * w).sum() / w.sum() / (Kw * h) ** 2


# ------------------------------------------------------------------ evaluation
def q_on_grid(net, t, ref, chunk=1 << 18):
    xs, ys = ref[0], ref[1]
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = torch.tensor(np.stack([X, Y], -1).reshape(-1, 2), device=DEV, dtype=DT)
    out = []
    with torch.no_grad():
        for k in range(0, len(P), chunk):
            out.append(net(t, P[k:k + chunk]).cpu().numpy())
    return np.concatenate(out).reshape(len(xs), len(ys))


def evaluate(net, S, ref):
    cache = {}

    def qfun(t, P):
        if t not in cache:
            cache[t] = q_on_grid(net, t, ref)
        return cache[t]
    return glin.evaluate(S, qfun, ref)


def variance_diag(net, T, td, xd, h, C, gen):
    out = {}
    with torch.no_grad():
        for ctrl in ("mult", "none", "cv"):
            rr, mask = products(net, T, td, xd, h, C, ctrl, gen)
            v = rr[mask] / h ** 2
            out[ctrl] = (float(v.mean()), float(v.var()))
    return out


# ------------------------------------------------------------------ training
def train(name, pts="mixed", ctrl="cv+mult", h=1e-3, C=0.1, steps=20000, batch=16384, seed=0, width=1, Ucut=8.0,
          eval_every=2000, lr=1e-3, wmode="uniform", Kw=1, ansatz="lin", ema_decay=0.999, dlog=0.0, dcut=0.0,
          use_bridge=False, verbose=True):
    S = gsys.get(name)
    if dlog:
        S.set_dlog(dlog)
    OPT["dcut"], OPT["bridge"] = dcut, use_bridge
    ref = glin.load_ref(name)
    T = TG(S)
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    net = Net(T, width=width, ansatz=ansatz).to(DEV)
    samp = Sampler(T, pts, ref, Ucut, gen, h=h, C=C)
    gen_d = torch.Generator(device=DEV); gen_d.manual_seed(12345)
    td, xd = Sampler(T, "mixed", ref, Ucut, gen_d)(4096)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    ema = copy.deepcopy(net)
    hist, run, t0 = [], [], time.time()
    for it in range(1, steps + 1):
        t, x = samp(batch, net)
        loss = loss_fn(net, T, t, x, h, C, ctrl, gen, wmode, Kw)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        with torch.no_grad():
            d = min(ema_decay, (1 + it) / (10 + it))
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.mul_(d).add_(p, alpha=1 - d)
        run.append(loss.item())
        if it % eval_every == 0 or it == steps:
            ev, _ = evaluate(net, S, ref)
            eve, _ = evaluate(ema, S, ref)
            vd = variance_diag(net, T, td, xd, h, C, gen_d)
            rec = dict(step=it, loss=float(np.mean(run)), mean_err=ev["mean_err"], level05=ev["level05"],
                       ema_mean_err=eve["mean_err"], ema_level05=eve["level05"],
                       var_mult=vd["mult"][1], var_none=vd["none"][1], var_cv=vd["cv"][1], time=time.time() - t0)
            if "reac_err" in ev:
                rec["reac_err"] = ev["reac_err"]; rec["ema_reac_err"] = eve["reac_err"]
            hist.append(rec); run = []
            if verbose:
                print(f"  {it:6d} loss {rec['loss']:9.3e} mean {rec['mean_err']:.2e} lvl {rec['level05']:.3f} | ema mean "
                      f"{rec['ema_mean_err']:.2e} lvl {rec['ema_level05']:.3f}"
                      + (f" reac {rec['ema_reac_err']:.2e}" if "reac_err" in rec else "")
                      + f" | var mult/none/cv {rec['var_mult']:.2e}/{rec['var_none']:.2e}/{rec['var_cv']:.2e} {rec['time']:.0f}s", flush=True)
    ev, _ = evaluate(net, S, ref)
    eve, qg = evaluate(ema, S, ref)
    eve["raw"] = ev
    return ema, hist, eve, qg


def main(argv):
    name = argv[0]
    opt = dict(pts="mixed", ctrl="cv+mult", h=1e-3, C=0.1, steps=20000, batch=16384, seeds="0", width=1, Ucut=8.0,
               eval_every=2000, tag="", dtype=32, lr=1e-3, w="uniform", Kw=1, ansatz="lin", ema=0.999, dlog=0.0,
               dcut=0.0, bridge=0)
    k = 1
    while k < len(argv):
        key, val = argv[k].lstrip("-"), argv[k + 1]
        opt[key] = type(opt[key])(val) if not isinstance(opt[key], str) else val
        k += 2
    set_dtype(opt["dtype"])
    seeds = [int(s) for s in opt["seeds"].split(",")]
    base = f"gnn_{name}_{opt['pts']}_{opt['ctrl'].replace('+', '')}_h{opt['h']:g}_C{opt['C']:g}"
    if opt["width"] != 1:
        base += f"_w{opt['width']}"
    if opt["w"] != "uniform":
        base += f"_{opt['w'].replace(':', '')}"
    if opt["batch"] != 16384:
        base += f"_b{opt['batch']}"
    if opt["Kw"] != 1:
        base += f"_K{opt['Kw']}"
    if opt["ansatz"] != "lin":
        base += f"_{opt['ansatz']}"
    if opt["dlog"]:
        base += f"_dlog{opt['dlog']:g}"
    if opt["dcut"]:
        base += f"_dcut{opt['dcut']:g}"
    if opt["bridge"]:
        base += "_bridge"
    if opt["tag"]:
        base += f"_{opt['tag']}"
    print(base, "on", DEV, flush=True)
    out = dict(opt=opt, seeds={})
    for s in seeds:
        print(f" seed {s}", flush=True)
        net, hist, ev, qg = train(name, opt["pts"], opt["ctrl"], opt["h"], opt["C"], opt["steps"], opt["batch"], s,
                                  opt["width"], opt["Ucut"], opt["eval_every"], lr=opt["lr"], wmode=opt["w"], Kw=opt["Kw"],
                                  ansatz=opt["ansatz"], ema_decay=opt["ema"], dlog=opt["dlog"], dcut=opt["dcut"],
                                  use_bridge=bool(opt["bridge"]))
        out["seeds"][str(s)] = dict(hist=hist, final=ev)
        if s == seeds[0]:
            np.save(os.path.join(HERE, "results", base + "_q.npy"), qg.astype(np.float32))
            torch.save(net.state_dict(), os.path.join(HERE, "results", base + f"_s{s}.pt"))
        with open(os.path.join(HERE, "results", base + ".json"), "w") as f:
            json.dump(out, f, indent=1)
    fin = np.array([[d["final"]["mean_err"], d["final"]["level05"], d["hist"][-1]["time"]] for d in out["seeds"].values()])
    m, sd = fin.mean(0), fin.std(0)
    print(f"{base}: mean err {m[0]:.3e}±{sd[0]:.1e}  level05 {m[1]:.4f}±{sd[1]:.4f}  {m[2]:.0f}s/run", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
