"""N1/N2/N3: the DMIS one-step product loss with a network ansatz (design Section 4, addendum 6b).

Ansatz   q_theta(x) = lam(x) + mu(x) psi_theta(x),  psi_theta a tanh MLP (32, 64, 128, 64, 32) x width.
Loss     (1/M) sum_i r_i1 r_i2 / h^2 over M points from nu, two independent draws xi_1, xi_2 per point,
             r_k = z_k (q(xt_k) + C) - (q(x) + C),  xt_k = x + (b + sqrt2 a) h + sqrt2 xi_k sqrt h (reflected at the box),
             z_k = exp(-a.xi_k sqrt h - |a|^2 h / 2).
Control  (--ctrl)  none    : a = 0
                   mult    : a = sqrt2 grad q / (q + C), detached, clipped at |a| <= 0.5/sqrt h   (DMIS)
                   cv      : a = 0 and r_k -= sqrt2 grad q(x).xi_k sqrt h   (additive control variate, grad q kept in the graph)
                   cv+mult : both; the variate is (sqrt2 grad q - (q + C) a).xi_k sqrt h, zero in value where a is not
                             clipped but not in its theta-gradient.
Points   (--pts)   uniform : uniform on the box
                   ucut    : uniform on {U - Umin < Ucut}
                   rho     : the equilibrium density exp(-U) (cells of the reference grid, jittered)
                   mixed   : half ucut, half rho                                                     (main line)
                   paths   : a persistent population of walkers under the controlled dynamics (b + 2 grad q/(q + C)),
                             reinjected from rho when they reach B; half of the batch, the other half ucut
Points inside A or B carry no equation (mask).  Adam 1e-3, cosine to 1e-5, float64 on the GPU.  The reported network
is the exponential moving average of the weights (--ema 0.999; the raw net's final metrics are kept under "raw").
Every `eval_every` steps: metrics of linear.evaluate against the reference, and Var(r1 r2)/h^4 of the product with
and without the multiplicative control on a fixed diagnostic batch (the N2 quantity).

Weights (--w)      uniform | drift:c = 1/max(1,|b|/c)^2 | rel:c = 1/(q(1-q)+c)^2 with the detached q.
Window  (--Kw)     Kw substeps of size h per residual (none/mult only), loss normalized by (Kw h)^2.
Ansatz  (--ansatz) lin = lam + mu psi | paper = dA psi1/(dA psi1 + dB psi2), softplus outputs (eq. 59 of the paper).

usage: python nn.py <system> [--pts mixed] [--ctrl mult] [--h 1e-4] [--C 0.1] [--steps 20000] [--batch 2048]
                    [--seeds 0,1,2,3,4] [--width 1] [--Ucut 20] [--eval_every 1000] [--dtype 64] [--lr 1e-3]
                    [--w uniform] [--Kw 1] [--tag extra]
writes results/nn_<system>_<pts>_<ctrl>_h<h>_C<C>[_w<width>][_<w>][_b<batch>][_K<Kw>][_<tag>].json
       (+ _q.npy: q of seed 0 on the reference grid, + _s<seed>.pt state dict of the first seed)
"""
import os, sys, json, time, math, copy
import numpy as np
import torch

import systems, reference, linear

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SIG = math.sqrt(2.0)
DT = torch.float64


def set_dtype(bits):
    """64 (default) or 32; float32 is ~3x faster on the laptop GPU and is enough for h >= 1e-4 (see RESULTS.md)."""
    global DT
    DT = torch.float64 if int(bits) == 64 else torch.float32
    torch.set_default_dtype(DT)


set_dtype(64)


# ------------------------------------------------------------------ potentials in torch
def _U_tw(x, y):
    return (3 * torch.exp(-x**2 - (y - 1 / 3) ** 2) - 3 * torch.exp(-x**2 - (y - 5 / 3) ** 2)
            - 5 * torch.exp(-(x - 1) ** 2 - y**2) - 5 * torch.exp(-(x + 1) ** 2 - y**2)
            + 0.2 * x**4 + 0.2 * (y - 1 / 3) ** 4)


def _U_mb(x, y):
    u = 0.0
    for A, a, b, c, x0, y0 in systems._MB:
        dx, dy = x - x0, y - y0
        u = u + A * torch.exp(a * dx * dx + b * dx * dy + c * dy * dy)
    return u


def _U_rmb(x, y):
    return _U_mb(x, y) + 9 * torch.sin(10 * math.pi * x) * torch.sin(10 * math.pi * y)


_V = {"tw": _U_tw, "mb": _U_mb, "rmb": _U_rmb}


class TSystem:
    """torch copy of systems.System: U, drift (autograd), lam, mu, reflect, masks."""

    def __init__(self, S):
        self.S = S
        self.V = _V[S.name]
        self.kT = S.kT
        self.A = torch.tensor(S.A, device=DEV, dtype=DT); self.B = torch.tensor(S.B, device=DEV, dtype=DT)
        self.rad = S.rad
        (x0, x1), (y0, y1) = S.box
        self.lo = torch.tensor([x0, y0], device=DEV, dtype=DT); self.hi = torch.tensor([x1, y1], device=DEV, dtype=DT)
        self.Umin = S.Umin()

    def U(self, x):
        return self.V(x[..., 0], x[..., 1]) / self.kT

    def drift(self, x):
        with torch.enable_grad():
            xg = x.detach().requires_grad_(True)
            g = torch.autograd.grad(self.U(xg).sum(), xg)[0]
        return -g

    def dA(self, x):
        return torch.clamp((x - self.A).norm(dim=-1) - self.rad, min=0.0)

    def dB(self, x):
        return torch.clamp((x - self.B).norm(dim=-1) - self.rad, min=0.0)

    def inAB(self, x):
        return ((x - self.A).norm(dim=-1) <= self.rad) | ((x - self.B).norm(dim=-1) <= self.rad)

    def inB(self, x):
        return (x - self.B).norm(dim=-1) <= self.rad

    def lam_mu(self, x):
        a, b = self.dA(x), self.dB(x)
        s = torch.clamp(a + b, min=1e-300)
        return a / s, a * b / s

    def reflect(self, x):
        x = torch.where(x < self.lo, 2 * self.lo - x, x)
        x = torch.where(x > self.hi, 2 * self.hi - x, x)
        return torch.maximum(torch.minimum(x, self.hi), self.lo)


# ------------------------------------------------------------------ network
class Net(torch.nn.Module):
    """ansatz 'lin'  : q = lam + mu psi            (design Section 1.4; additive, the wells need psi to cancel lam)
       ansatz 'paper': q = dA psi1 / (dA psi1 + dB psi2), psi = softplus(MLP) (eq. 59 of the paper; logit q =
                       log(dA/dB) + log(psi1/psi2), relative accuracy in the wells)."""

    def __init__(self, T, width=1, hidden=(32, 64, 128, 64, 32), ansatz="lin"):
        super().__init__()
        layers, d = [], 2
        for w in hidden:
            layers += [torch.nn.Linear(d, w * width), torch.nn.Tanh()]
            d = w * width
        layers += [torch.nn.Linear(d, 1 if ansatz == "lin" else 2)]
        self.psi = torch.nn.Sequential(*layers)
        self.T, self.ansatz = T, ansatz

    def forward(self, x):
        if self.ansatz == "lin":
            lam, mu = self.T.lam_mu(x)
            return lam + mu * self.psi(x).squeeze(-1)
        p = torch.nn.functional.softplus(self.psi(x)) + 1e-12
        a, b = self.T.dA(x) * p[:, 0], self.T.dB(x) * p[:, 1]
        return a / torch.clamp(a + b, min=1e-300)

    def q_grad(self, x, create_graph):
        """q and grad_x q at x."""
        with torch.enable_grad():
            xg = x.detach().requires_grad_(True)
            q = self(xg)
            g = torch.autograd.grad(q.sum(), xg, create_graph=create_graph, retain_graph=True)[0]
        return q, g


# ------------------------------------------------------------------ samplers
class Sampler:
    def __init__(self, T, mode, ref, Ucut, gen, h=None, C=None, n_walk=1024):
        self.T, self.mode, self.Ucut, self.gen = T, mode, Ucut, gen
        xs, ys, _, U = ref
        self.dx = float(xs[1] - xs[0])
        self.gx0, self.gy0, self.ny = float(xs[0]), float(ys[0]), len(ys)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        P = np.stack([X, Y], -1)
        p = np.exp(-(U - U.min())).ravel()
        p[(T.S.inA(P) | T.S.inB(P)).ravel()] = 0.0
        self.cdf = torch.tensor(np.cumsum(p) / p.sum(), device=DEV, dtype=DT)
        self.h, self.C, self.walk = h, C, None
        self.n_walk = n_walk
        self.acc = float((U - U.min() < Ucut).mean())      # acceptance rate of the Ucut rejection

    def uniform(self, M):
        return self.T.lo + (self.T.hi - self.T.lo) * torch.rand(M, 2, device=DEV, generator=self.gen)

    def ucut(self, M):
        out = []
        n = 0
        while n < M:
            x = self.uniform(int(1.2 * (M - n) / max(self.acc, 0.05)) + 16)
            x = x[self.T.U(x) - self.T.Umin < self.Ucut]
            out.append(x); n += len(x)
        return torch.cat(out)[:M]

    def rho(self, M):
        u = torch.rand(M, device=DEV, generator=self.gen)
        idx = torch.searchsorted(self.cdf, u).clamp(max=len(self.cdf) - 1)
        i, j = idx // self.ny, idx % self.ny
        jit = torch.rand(M, 2, device=DEV, generator=self.gen) - 0.5
        x = torch.stack([self.gx0 + i * self.dx, self.gy0 + j * self.dx], -1) + jit * self.dx
        return self.T.reflect(x)

    def paths(self, M, net):
        T = self.T
        if self.walk is None:
            self.walk = self.rho(self.n_walk)
        with torch.no_grad():
            x = self.walk
            for _ in range(10):
                q, g = net.q_grad(x, create_graph=False)
                a = control(g.detach(), q.detach(), self.C, self.h)
                xi = torch.randn(x.shape, device=DEV, generator=self.gen)
                x = T.reflect(x + (T.drift(x) + SIG * a) * self.h + SIG * xi * math.sqrt(self.h))
                hit = T.inB(x)
                if hit.any():
                    x[hit] = self.rho(int(hit.sum()))
            self.walk = x
        idx = torch.randint(0, self.n_walk, (M,), device=DEV, generator=self.gen)
        return self.walk[idx]

    def __call__(self, M, net=None):
        if self.mode == "uniform":
            return self.uniform(M)
        if self.mode == "ucut":
            return self.ucut(M)
        if self.mode == "rho":
            return self.rho(M)
        if self.mode == "mixed":
            return torch.cat([self.ucut(M // 2), self.rho(M - M // 2)])
        if self.mode == "paths":
            return torch.cat([self.ucut(M // 2), self.paths(M - M // 2, net)])
        raise ValueError(self.mode)


def control(g, q, C, h, clip=0.5):
    a = SIG * g / (q + C)[..., None]
    n = a.norm(dim=-1, keepdim=True)
    return a * torch.clamp((clip / math.sqrt(h)) / torch.clamp(n, min=1e-300), max=1.0)


# ------------------------------------------------------------------ loss
def products_window(net, T, x, h, C, ctrl, gen, Kw, n_draw=2):
    """window of Kw controlled Euler steps of size h (design L5/N5): r = Z_Kw (q(X_Kw) + C) - (q(X_0) + C), with the
    control recomputed (detached) at every substep; none/mult only."""
    assert ctrl in ("none", "mult")
    mask = ~T.inAB(x)
    q0 = net(x)
    xk = x.unsqueeze(0).expand(n_draw, -1, -1).reshape(-1, 2)
    logz = torch.zeros(len(xk), device=DEV, dtype=DT)
    with torch.no_grad():
        for _ in range(Kw):
            if ctrl == "mult":
                qk, gk = net.q_grad(xk, create_graph=False)
                a = control(gk, qk, C, h)
            else:
                a = torch.zeros_like(xk)
            xi = torch.randn(xk.shape, device=DEV, generator=gen)
            logz = logz - (a * xi).sum(-1) * math.sqrt(h) - 0.5 * (a * a).sum(-1) * h
            xk = T.reflect(xk + (T.drift(xk) + SIG * a) * h + SIG * xi * math.sqrt(h))
    qt = net(xk).reshape(n_draw, -1)
    r = torch.exp(logz).reshape(n_draw, -1) * (qt + C) - (q0 + C)
    return r[0] * r[1], mask


def products(net, T, x, h, C, ctrl, gen, n_draw=2):
    """r_1 r_2 per point (M,) for the given control variant, and the mask of points outside A u B."""
    mask = ~T.inAB(x)
    if ctrl == "none":
        q = net(x); g = None; a = torch.zeros_like(x)
    elif ctrl == "mult":
        q, g = net.q_grad(x, create_graph=False)
        a = control(g.detach(), q.detach(), C, h)
    elif ctrl == "cv":
        q, g = net.q_grad(x, create_graph=True)
        a = torch.zeros_like(x)
    elif ctrl == "cv+mult":
        q, g = net.q_grad(x, create_graph=True)
        a = control(g.detach(), q.detach(), C, h)
    else:
        raise ValueError(ctrl)
    b = T.drift(x)
    xi = torch.randn((n_draw,) + x.shape, device=DEV, generator=gen)
    xt = T.reflect(x + (b + SIG * a) * h + SIG * xi * math.sqrt(h))
    z = torch.exp(-(a * xi).sum(-1) * math.sqrt(h) - 0.5 * (a * a).sum(-1) * h)
    qt = net(xt.reshape(-1, 2)).reshape(n_draw, -1)
    r = z * (qt + C) - (q + C)
    if ctrl.startswith("cv"):
        r = r - ((SIG * g - (q + C)[:, None] * a) * xi).sum(-1) * math.sqrt(h)
    return r[0] * r[1], mask


def weights(net, T, x, wmode):
    """'uniform'; 'drift:c' = 1/max(1, |b|/c)^2 (tames the walls, as in linear.row_weights);
    'rel:c' = 1/(q(1-q) + c)^2 with the detached current q (relative residual: resolves the wells where q or 1-q ~ 1e-2)."""
    if wmode == "uniform":
        return torch.ones(len(x), device=DEV, dtype=DT)
    if wmode.startswith("drift:"):
        c = float(wmode.split(":")[1])
        return 1.0 / torch.clamp(T.drift(x).norm(dim=-1) / c, min=1.0) ** 2
    if wmode.startswith("rel:"):
        c = float(wmode.split(":")[1])
        with torch.no_grad():
            q = net(x).clamp(0.0, 1.0)
        return 1.0 / (q * (1 - q) + c) ** 2
    if wmode.startswith("boltz:"):                   # exp(-(U - Umin)/T), the linear round's 'boltz:T' weight
        Tb = float(wmode.split(":")[1])
        with torch.no_grad():
            return torch.exp(-(T.U(x) - T.Umin) / Tb)
    raise ValueError(wmode)


def loss_fn(net, T, x, h, C, ctrl, gen, wmode="uniform", Kw=1):
    rr, mask = (products(net, T, x, h, C, ctrl, gen) if Kw == 1 else products_window(net, T, x, h, C, ctrl, gen, Kw))
    w = weights(net, T, x, wmode) * mask
    return (rr * w).sum() / w.sum() / (Kw * h) ** 2


# ------------------------------------------------------------------ evaluation
def q_on_grid(net, ref, chunk=1 << 18):
    xs, ys = ref[0], ref[1]
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = torch.tensor(np.stack([X, Y], -1).reshape(-1, 2), device=DEV, dtype=DT)
    out = []
    with torch.no_grad():
        for k in range(0, len(P), chunk):
            out.append(net(P[k:k + chunk]).cpu().numpy())
    return np.concatenate(out).reshape(len(xs), len(ys))


def evaluate(net, S, ref):
    qg = q_on_grid(net, ref)
    ev = linear.evaluate(S, lambda P: qg, ref)
    return ev, qg


def variance_diag(net, T, xd, h, C, gen):
    """mean and Var of r1 r2 / h^2 on the diagnostic points with the multiplicative control and without."""
    out = {}
    with torch.no_grad():
        for ctrl in ("mult", "none", "cv"):
            rr, mask = products(net, T, xd, h, C, ctrl, gen)
            v = rr[mask] / h**2
            out[ctrl] = (float(v.mean()), float(v.var()))
    return out


# ------------------------------------------------------------------ training
def train(name, pts="mixed", ctrl="mult", h=1e-4, C=0.1, steps=20000, batch=2048, seed=0, width=1, Ucut=20.0,
          eval_every=1000, lr=1e-3, wmode="uniform", Kw=1, ansatz="lin", ema_decay=0.999, verbose=True):
    S = systems.get(name)
    ref = reference.load(name, 0.0025)
    T = TSystem(S)
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    net = Net(T, width=width, ansatz=ansatz).to(DEV)
    samp = Sampler(T, pts, ref, Ucut, gen, h=h, C=C)
    gen_d = torch.Generator(device=DEV); gen_d.manual_seed(12345)
    xd = Sampler(T, "mixed" if pts != "uniform" else "uniform", ref, Ucut, gen_d)(4096)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    ema = copy.deepcopy(net)                 # exponential moving average of the weights (time constant 1/(1-ema_decay) steps)
    hist, run, t0 = [], [], time.time()
    for it in range(1, steps + 1):
        x = samp(batch, net)
        loss = loss_fn(net, T, x, h, C, ctrl, gen, wmode, Kw)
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
            vd = variance_diag(net, T, xd, h, C, gen_d)
            rec = dict(step=it, loss=float(np.mean(run)), mean_err=ev["mean_err"], reac_err=ev["reac_err"],
                       rho_err=ev["rho_err"], nu_R=ev["rel_stats"]["nu_R"], Z_AB=ev["rel_stats"]["Z_AB"],
                       ema_mean_err=eve["mean_err"], ema_reac_err=eve["reac_err"], ema_nu_R=eve["rel_stats"]["nu_R"],
                       ema_Z_AB=eve["rel_stats"]["Z_AB"],
                       var_mult=vd["mult"][1], var_none=vd["none"][1], var_cv=vd["cv"][1],
                       mean_mult=vd["mult"][0], mean_none=vd["none"][0], mean_cv=vd["cv"][0],
                       time=time.time() - t0)
            hist.append(rec); run = []
            if verbose:
                print(f"  {it:6d} loss {rec['loss']:9.3e} mean {rec['mean_err']:.2e} reac {rec['reac_err']:.2e} "
                      f"nu_R {rec['nu_R']:+.2e} Z_AB {rec['Z_AB']:+.2e} | ema mean {rec['ema_mean_err']:.2e} "
                      f"nu_R {rec['ema_nu_R']:+.2e} Z_AB {rec['ema_Z_AB']:+.2e} | var mult/none/cv {rec['var_mult']:.2e}/{rec['var_none']:.2e}/{rec['var_cv']:.2e} "
                      f"{rec['time']:.0f}s", flush=True)
    ev, _ = evaluate(net, S, ref)
    eve, qg = evaluate(ema, S, ref)
    eve["raw"] = ev
    return ema, hist, eve, qg


def main(argv):
    name = argv[0]
    opt = dict(pts="mixed", ctrl="mult", h=1e-4, C=0.1, steps=20000, batch=2048, seeds="0,1,2,3,4", width=1, Ucut=20.0,
               eval_every=1000, tag="", dtype=64, lr=1e-3, w="uniform", Kw=1, ansatz="lin", ema=0.999)
    k = 1
    while k < len(argv):
        key, val = argv[k].lstrip("-"), argv[k + 1]
        opt[key] = type(opt[key])(val) if not isinstance(opt[key], str) else val
        k += 2
    set_dtype(opt["dtype"])
    seeds = [int(s) for s in opt["seeds"].split(",")]
    base = f"nn_{name}_{opt['pts']}_{opt['ctrl'].replace('+', '')}_h{opt['h']:g}_C{opt['C']:g}"
    if opt["width"] != 1:
        base += f"_w{opt['width']}"
    if opt["w"] != "uniform":
        base += f"_{opt['w'].replace(':', '')}"
    if opt["batch"] != 2048:
        base += f"_b{opt['batch']}"
    if opt["Kw"] != 1:
        base += f"_K{opt['Kw']}"
    if opt["ansatz"] != "lin":
        base += f"_{opt['ansatz']}"
    if opt["tag"]:
        base += f"_{opt['tag']}"
    print(base, "on", DEV, flush=True)
    out = dict(opt=opt, seeds={})
    for s in seeds:
        print(f"seed {s}", flush=True)
        net, hist, ev, qg = train(name, opt["pts"], opt["ctrl"], opt["h"], opt["C"], opt["steps"], opt["batch"], s,
                                  opt["width"], opt["Ucut"], opt["eval_every"], lr=opt["lr"], wmode=opt["w"], Kw=opt["Kw"], ansatz=opt["ansatz"], ema_decay=opt["ema"])
        out["seeds"][s] = dict(hist=hist, final=ev)
        if s == seeds[0]:
            np.save(os.path.join(HERE, "results", base + "_q.npy"), qg.astype(np.float32))
            torch.save(net.state_dict(), os.path.join(HERE, "results", base + f"_s{s}.pt"))
        with open(os.path.join(HERE, "results", base + ".json"), "w") as f:
            json.dump(out, f, indent=1)
    fin = np.array([[d["final"]["mean_err"], d["final"]["reac_err"], d["final"]["rel_stats"]["nu_R"],
                     d["final"]["rel_stats"]["Z_AB"], d["hist"][-1]["time"]] for d in out["seeds"].values()])
    m, sd = fin.mean(0), fin.std(0)
    print(f"{base}: mean err {m[0]:.2e}±{sd[0]:.1e}  reac err {m[1]:.2e}±{sd[1]:.1e}  nu_R {m[2]:+.2e}±{sd[2]:.1e}  "
          f"Z_AB {m[3]:+.2e}±{sd[3]:.1e}  {m[4]:.0f}s/run", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
