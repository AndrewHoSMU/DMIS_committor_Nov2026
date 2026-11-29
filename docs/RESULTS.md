# DMIS committor experiments: results (overdamped systems)

Started 2026-11-23. Design in `../experiment-design-DMIS-committor-overdamped.md`; code in this folder (`README.md`).
Paper numbers from `../summary-REACT-committor-paper-experiments.md` (Table 1). Sections 0, L0-L2: linear ansatz
(2026-11-23); Section N: network ansatz (2026-11-23/24).

## 0. Reference solutions (`reference.py`)

Conservative finite differences, boxes $[-2,2]\times[-1,2.5]$ (triple-well) and $[-1.5,1.2]\times[-0.2,2]$ (both
Müller-Brown), spacing $0.0025$ ($1600\times1400$ and $1080\times880$ cells). The reaction statistics reproduce the
paper's FEM row:

| system | $\nu_R$ (FD / paper) | $k_{AB}$ | $Z_{AB}$ | $K_{eq}$ | mean $|q_{0.0025}-q_{0.005}|$ |
|---|---|---|---|---|---|
| triple-well | $1.731\cdot10^{-2}$ / $1.74\cdot10^{-2}$ | $3.46\cdot10^{-2}$ / $3.47\cdot10^{-2}$ | $1.498\cdot10^{-2}$ / $1.50\cdot10^{-2}$ | 1.000 / 1.0 | $4\cdot10^{-5}$ |
| Müller-Brown | $4.91\cdot10^{-4}$ / $4.96\cdot10^{-4}$ | $5.04\cdot10^{-4}$ / $5.09\cdot10^{-4}$ | $2.54\cdot10^{-4}$ / $2.57\cdot10^{-4}$ | $2.61\cdot10^{-2}$ / $2.64\cdot10^{-2}$ | $1.6\cdot10^{-4}$ |
| rugged MB | $8.43\cdot10^{-3}$ / $8.43\cdot10^{-3}$ | $9.35\cdot10^{-3}$ / $9.36\cdot10^{-3}$ | $4.92\cdot10^{-3}$ / $4.92\cdot10^{-3}$ | $0.1096$ / $0.110$ | $8\cdot10^{-5}$ |

All within 1.2% (Müller-Brown) and 0.5% (the other two), so the box, the scaling $U=V/k_BT$ and the set
definitions match the paper's. The box truncation is therefore not an issue for the rates. Solve times 4-25 s.

## L0. Variance of the one-step residual at the reference (`l0_gain.py`)

Predicted and measured $\operatorname{Var}_\xi(r)/h^2$ at 100 points on the band $0.4<q<0.6$ and 100 uniform points,
$2\cdot10^4$ draws each, medians. Prediction without control $2|\nabla q|^2/h$, with control $2|B|_F^2$,
$B=\nabla^2 q-\nabla q\nabla q^\top/(q+C)$, $C=0.1$:

| system | points | $h$ | no control: pred / meas | control: pred / meas | ratio pred / meas | median $|a|$ |
|---|---|---|---|---|---|---|
| triple-well | band | $10^{-3}$ | 59.9 / 60.9 | 0.139 / 0.149 | 408 / 380 | 0.42 |
| triple-well | band | $10^{-4}$ | 599 / 599 | 0.139 / 0.141 | 4083 / 4028 | 0.42 |
| triple-well | band | $10^{-5}$ | 5986 / 6005 | 0.139 / 0.146 | 40829 / 37540 | 0.42 |
| triple-well | uniform | $10^{-4}$ | 509 / 507 | 0.178 / 0.179 | 1692 / 1701 | 0.35 |
| Müller-Brown | band | $10^{-4}$ | $4.97\cdot10^4$ / $4.96\cdot10^4$ | 63.8 / 64.2 | 720 / 710 | 3.9 |
| Müller-Brown | uniform | $10^{-4}$ | 111 / 112 | 0.32 / 0.33 | 208 / 202 | 0.15 |
| rugged MB | band | $10^{-4}$ | $3.20\cdot10^4$ / $3.25\cdot10^4$ | 182 / 215 | 130 / 146 | 3.0 |
| rugged MB | uniform | $10^{-4}$ | 444 / 480 | 4.4 / 5.0 | 87 / 86 | 0.39 |

The $O(h)$ expansion of `report_main` Section 2.3 holds to a few percent in all cases (the rugged band is off by
15%, the reference's bilinear interpolation on the ripple). The clip $|a|\le0.5/\sqrt h$ never activates.
The dependence on $C\in\{0.01,0.1,1\}$ is weak (ratios within a factor 1.5). Full tables: `results/l0_*.json`.

## L1 with hats: a $C^0$ basis is inconsistent as $h\to0$ (`results/l1_tw.json`, `l1_mb.json`)

Quadrature solve, piecewise-linear hats, triple-well, mean $|q-q_{ref}|$:

| $n$ | $h=10^{-3}$ | $3\cdot10^{-4}$ | $10^{-4}$ | $3\cdot10^{-5}$ | $10^{-5}$ |
|---|---|---|---|---|---|
| 32 | $9.6\cdot10^{-3}$ | $2.5\cdot10^{-2}$ | $3.7\cdot10^{-2}$ | $3.9\cdot10^{-2}$ | $3.3\cdot10^{-2}$ |
| 64 | $1.1\cdot10^{-3}$ | $4.4\cdot10^{-3}$ | $1.8\cdot10^{-2}$ | $2.5\cdot10^{-2}$ | $3.2\cdot10^{-2}$ |
| 128 | $2.2\cdot10^{-3}$ | $2.1\cdot10^{-3}$ | (not run) | | |

The error grows as $h$ decreases. Reason: the one-step row $(\mathbb E\,E_\ell(x+bh+\sigma\xi\sqrt h)-E_\ell(x))/h$
tends to $\mathcal L E_\ell$, and a hat has no Laplacian except at its kinks, so for $\sigma\sqrt h\ll$ cell the
collocation degenerates to the drift equation $b\cdot\nabla q=0$. At $h=10^{-3}$ the Gaussian smoothing width
($0.045$) is a third of the cell and regularizes this. On Müller-Brown (cells $0.04$ at $n=64$) the hats fail at
every $h$ (errors $0.07$-$0.24$). Hence the main basis is the $C^2$ cubic B-spline (below); the hats are kept only
as this cautionary result. The same applies to the network ansatz only through its smoothness, which a tanh MLP has.

## L1 with cubic B-splines (`results/l1_bsp_*.json`, uniform points and weights)

Quadrature solve ($16^2$ Gauss-Hermite nodes), $256^2$ points ($512^2$ for $n=128$), $C=0.1$, ridge $10^{-6}$.
Triple-well, mean $|q-q_{ref}|$ over the box (reactive-weighted error in parentheses, relative error of $\nu_R$ in the last column group):

| $n$ | $h=10^{-3}$ | $3\cdot10^{-4}$ | $10^{-4}$ | $3\cdot10^{-5}$ | $10^{-5}$ | $\nu_R$ rel. at $10^{-4}$ / $10^{-5}$ |
|---|---|---|---|---|---|---|
| 32 | $2.90\cdot10^{-3}$ (2.5) | $2.84\cdot10^{-3}$ | $2.77\cdot10^{-3}$ | $2.64\cdot10^{-3}$ | $2.47\cdot10^{-3}$ (2.2) | 0.6% / 0.5% |
| 64 | $2.07\cdot10^{-3}$ (1.9) | $1.68\cdot10^{-3}$ | $1.52\cdot10^{-3}$ | $1.26\cdot10^{-3}$ | $0.99\cdot10^{-3}$ (0.75) | 0.36% / 0.06% |
| 128 | $1.46\cdot10^{-3}$ (1.5) | $3.55\cdot10^{-3}$ | $1.00\cdot10^{-2}$ | $1.51\cdot10^{-2}$ | $1.72\cdot10^{-2}$ | 1.4% / 4.3% |

At $n\le64$ every entry is below the paper's best (REACT-VM $4.2\cdot10^{-3}$), the error decreases with $h$, and the
rate $\nu_R$ is within 0.5%. $Z_{AB}$ is the hard quantity: it is $\int q(1-q)\rho$ and is dominated by the wells,
where $q_{ref}\sim10^{-2}$ (the discs are tiny), so an absolute error of $3\cdot10^{-3}$ there is a 24% error in
$Z_{AB}$ ($n=32$); $n=64$, $h=10^{-5}$ brings it to 2.5%. This is the same sensitivity that makes the paper's BKE
baselines miss $Z_{AB}$ by factors of 4-10.

Müller-Brown and rugged Müller-Brown with the same uniform setup:

| system | $n$ | $h=10^{-3}$ | $3\cdot10^{-4}$ | $10^{-4}$ | $10^{-5}$ |
|---|---|---|---|---|---|
| Müller-Brown | 64 | $6.1\cdot10^{-3}$ | $2.2\cdot10^{-2}$ | $3.2\cdot10^{-2}$ | $3.3\cdot10^{-2}$ |
| Müller-Brown | 128 | $9.4\cdot10^{-3}$ | $4.7\cdot10^{-2}$ | $8.4\cdot10^{-2}$ | $1.0\cdot10^{-1}$ |
| rugged MB | 64 | $1.4\cdot10^{-2}$ | $4.4\cdot10^{-2}$ | $7.0\cdot10^{-2}$ | $9.1\cdot10^{-2}$ |
| rugged MB | 128 | $5.7\cdot10^{-3}$ | $2.4\cdot10^{-2}$ | $5.0\cdot10^{-2}$ | $7.4\cdot10^{-2}$ |

Here the error grows as $h$ decreases, and so does the $n=128$ triple-well. Diagnosis (`diag_mb.py`, Müller-Brown,
$n=64$, $h=10^{-4}$):

* the basis is not the limit: the $L^2$ projection of $q_{ref}$ onto the ansatz has mean error $2\cdot10^{-6}$;
* the Euler chain is not the limit: its committor, estimated by Monte Carlo at 24 points with $q_{ref}\in\{0.1,0.5,0.9\}$,
  agrees with $q_{ref}$ to $0.004$ (the Monte Carlo error) at both $h=10^{-3}$ and $10^{-4}$;
* the fit is a smooth bump of $-0.1$ in the middle of the domain; the rows are correct (quadrature agrees with a
  brute-force one-step mean), but **$q_{ref}$ violates them in the high-energy corners of the box**: at
  $(1.19, 1.99)$, $U-U_{min}=338$, $|b|=1476$, the one-step mean of $q_{ref}$ is $76$ against $10^{-3}$ in the interior.
  The no-flux condition creates a boundary layer of width $D/|b|\approx10^{-3}$ there, which an Euler step of length
  $|b|h=0.14$ cannot resolve: in that region the chain's committor is a different function. Under uniform weights
  the 4% of rows with $|r|>0.5$ (mean $U-U_{min}=116$) dominate the least squares, and the smooth ansatz spreads
  the misfit over the whole box. At $h=10^{-3}$ the wider Gaussian smoothing hides part of this, which is why the
  error looked better there.

So the DMIS loss identifies the committor of the Euler chain, and with uniform collocation it is the regions where
the chain is *not* a faithful discretization (not where the physics is) that decide the fit. The paper's samplers
(reactive density, controlled rollouts) never put weight there.

### Row weights (`weights_test.py`, Müller-Brown, $n=64$, $h=10^{-4}$)

Weight $w(x)$ on the squared residual (equivalently, the density of the collocation points):

| weight | mean err (box) | err on $U-U_{min}<16$ | reactive-weighted | $\nu_R$ rel | $Z_{AB}$ rel |
|---|---|---|---|---|---|
| uniform | $3.2\cdot10^{-2}$ | $3.3\cdot10^{-2}$ | $7.2\cdot10^{-2}$ | +53% | +660% |
| $1/\max(1,|b|/10)^2$ | $1.8\cdot10^{-2}$ | $1.7\cdot10^{-2}$ | $3.9\cdot10^{-2}$ | +18% | +340% |
| $e^{-\Delta U/16}$ | $2.2\cdot10^{-2}$ | $2.2\cdot10^{-2}$ | $5.0\cdot10^{-2}$ | +13% | +235% |
| $e^{-\Delta U/8}$ | $1.7\cdot10^{-2}$ | $1.7\cdot10^{-2}$ | $3.9\cdot10^{-2}$ | +7.2% | +144% |
| $e^{-\Delta U/4}$ | $1.26\cdot10^{-2}$ | $1.2\cdot10^{-2}$ | $2.7\cdot10^{-2}$ | +3.3% | +73% |
| $e^{-\Delta U/2}$ | $1.16\cdot10^{-2}$ | $7.3\cdot10^{-3}$ | $1.6\cdot10^{-2}$ | +1.2% | +32% |
| $e^{-\Delta U}=\rho$ | $2.5\cdot10^{-2}$ | $3.0\cdot10^{-3}$ | $6.3\cdot10^{-3}$ | **+0.25%** | **+7.2%** |
| $\rho\,q(1-q)$ (reactive, oracle $q$) | $2.8\cdot10^{-2}$ | $9.1\cdot10^{-3}$ | $1.9\cdot10^{-2}$ | +1.8% | +55% |
| $e^{-\Delta U/2}q(1-q)$ | $2.0\cdot10^{-2}$ | $1.6\cdot10^{-2}$ | $3.4\cdot10^{-2}$ | +19% | +434% |

(paper, REACT-VM: mean err $2.7$-$3.2\cdot10^{-2}$, $\nu_R$ within 1%, $Z_{AB}$ within 5%; BKE: $Z_{AB}$ off by 4x.)

The physically relevant quantities improve monotonically as the weight approaches the equilibrium density
$\rho=e^{-U}$; with $w=\rho$ the error on the region that carries any mass is $3\cdot10^{-3}$ and the rates are at
the level of REACT-VM. The domain-mean error then rises to $2.5\cdot10^{-2}$ because the high-energy half of the box
gets no weight and is left to the ansatz's extrapolation (max error 0.38 there); this is presumably also what the
paper's domain-mean numbers on Müller-Brown measure, since its rollouts never visit that region either.
The reactive-density weight $\rho q(1-q)$, the paper's $\mu_0$ for REACT-VM, is worse than $\rho$ here: it removes
the weight from the wells, and the wells are where $Z_{AB}$ is decided. Conclusion: sample (or weight) the one-step
residual by the equilibrium density, as the dynamics would; the uniform collocation that is tempting in 2D is wrong
for the committor problem whenever the box contains regions the dynamics never visit.

### Weight dependence on the other two systems ($h=10^{-4}$)

| system, $n$ | uniform | $e^{-\Delta U/8}$ | $e^{-\Delta U/4}$ | $e^{-\Delta U/2}$ | $\rho$ | $\rho q(1-q)$ |
|---|---|---|---|---|---|---|
| triple-well, 64: mean err | $1.5\cdot10^{-3}$ | | $2.4\cdot10^{-3}$ | $3.0\cdot10^{-3}$ | $5.4\cdot10^{-3}$ | $1.7\cdot10^{-3}$ |
| triple-well, 64: $Z_{AB}$ rel | $-16\%$ | | $-22\%$ | $-24\%$ | $-28\%$ | $-15\%$ |
| triple-well, 128: mean err | $1.0\cdot10^{-2}$ | $5.0\cdot10^{-3}$ | $3.3\cdot10^{-3}$ | | | |
| triple-well, 128: $Z_{AB}$ rel | $+17\%$ | $-1.2\%$ | $-10\%$ | | | |
| rugged MB, 128: mean err | $5.0\cdot10^{-2}$ | | $3.1\cdot10^{-2}$ | | | |

On the triple-well at $k_BT=0.5$ the equilibrium density is so concentrated in the wells ($e^{-8}$ at the saddle)
that $w=\rho$ starves the transition region, and uniform or mildly tempered weights are better; the $n=128$
degradation seen with uniform weights is cured by any tempered weight (same corner mechanism as on Müller-Brown,
weaker). There is no single best $T$: the weight must cover the transition region *and* avoid the regions where the
Euler step is invalid. For the network experiments this means points from the controlled dynamics (which do exactly
that) rather than any fixed weight.

## Summary against the paper's Table 1 (linear ansatz, quadrature solve)

Best linear solutions so far, with the reaction statistics (relative errors against the FD reference; the paper's
REACT-VM and BKE rows are relative to its FEM):

| system | setting | mean err (box) | reactive-weighted | $\nu_R$ | $k_{AB}$ | $Z_{AB}$ | $K_{eq}$ |
|---|---|---|---|---|---|---|---|
| triple-well | $n=64$, $h=10^{-5}$, uniform | $9.9\cdot10^{-4}$ | $7.5\cdot10^{-4}$ | +0.06% | +0.06% | $-2.5\%$ | 0 |
| triple-well | $n=128$, $h=10^{-4}$, $e^{-\Delta U/8}$ | $5.0\cdot10^{-3}$ | $3.2\cdot10^{-3}$ | +0.5% | +0.5% | $-1.2\%$ | 0 |
| paper REACT-VM $\kappa=0.8$ | | $4.2\cdot10^{-3}$ | | +3.4% | +3.7% | $-8.7\%$ | 0 |
| paper BKE | | $8.8\cdot10^{-3}$ | | $-5\%$ | $-5\%$ | $+40\%$ | 0 |
| Müller-Brown | $n=128$, $h=10^{-3}$, $\rho$ | $2.5\cdot10^{-2}$ | $1.2\cdot10^{-3}$ | +0.13% | +0.14% | $-2.9\%$ | |
| Müller-Brown | $n=64$, $h=10^{-3}$, $\rho$ | $2.4\cdot10^{-2}$ | $3.4\cdot10^{-3}$ | +0.16% | +0.16% | $-9.5\%$ | +0.08% |
| Müller-Brown | $n=64$, $h=10^{-4}$, $\rho$ | $2.5\cdot10^{-2}$ | $6.3\cdot10^{-3}$ | +0.25% | +0.25% | $+7.2\%$ | $-0.07\%$ |
| paper REACT-VM $\kappa=0.8$ | | $2.7\cdot10^{-2}$ | | $-0.4\%$ | $-0.6\%$ | 0% | $-0.4\%$ |
| paper BKE | | $1.1\cdot10^{-1}$ | | $-29\%$ | $-29\%$ | $-73\%$ | 0 |
| rugged MB | $n=64$, $h=10^{-4}$, $e^{-\Delta U/2}$ | $8.6\cdot10^{-3}$ | $1.5\cdot10^{-2}$ | +0.9% | +0.8% | $+3.5\%$ | $-0.6\%$ |
| rugged MB | $n=64$, $h=10^{-5}$, $\rho$ | $1.6\cdot10^{-2}$ | $1.5\cdot10^{-2}$ | +0.9% | +1.0% | $-19\%$ | |
| paper REACT-VM $\kappa=1$ | | $1.3\cdot10^{-2}$ | | +1.1% | +1.0% | $+22\%$ | $-0.9\%$ |
| paper BKE | | $5.6\cdot10^{-2}$ | | +5.6% | +5.6% | $+2\%$ | $-1\%$ |

Full $w=\rho$ sweep (`l1_bsp_boltz_1_0_*`), mean err / reactive-weighted err / $\nu_R$ rel / $Z_{AB}$ rel:

| system | $n$ | $h=10^{-3}$ | $10^{-4}$ | $10^{-5}$ |
|---|---|---|---|---|
| triple-well | 64 | $5.6\cdot10^{-3}$ / $4.1\cdot10^{-3}$ / 0.8% / $-28\%$ | $5.4\cdot10^{-3}$ / $4.1\cdot10^{-3}$ / 0.9% / $-28\%$ | $4.2\cdot10^{-3}$ / $3.2\cdot10^{-3}$ / 0.5% / $-22\%$ |
| triple-well | 128 | $5.3\cdot10^{-3}$ / $3.9\cdot10^{-3}$ / 0.8% / $-28\%$ | $3.2\cdot10^{-3}$ / $2.7\cdot10^{-3}$ / 0.7% / $-26\%$ | $4.6\cdot10^{-3}$ / $3.1\cdot10^{-3}$ / 0.7% / $-24\%$ |
| Müller-Brown | 64 | $2.4\cdot10^{-2}$ / $3.4\cdot10^{-3}$ / 0.16% / $-9.5\%$ | $2.5\cdot10^{-2}$ / $6.3\cdot10^{-3}$ / 0.25% / $+7.2\%$ | $2.7\cdot10^{-2}$ / $1.1\cdot10^{-2}$ / 0.6% / $+16\%$ |
| Müller-Brown | 128 | $2.5\cdot10^{-2}$ / $1.2\cdot10^{-3}$ / 0.13% / $-2.9\%$ | $5.2\cdot10^{-2}$ / $6.4\cdot10^{-2}$ / 17% / $+127\%$ | $8.0\cdot10^{-2}$ / $1.3\cdot10^{-1}$ / 73% / $+250\%$ |
| rugged MB | 64 | $1.8\cdot10^{-2}$ / $1.6\cdot10^{-2}$ / 7.7% / $-16\%$ | $1.7\cdot10^{-2}$ / $1.7\cdot10^{-2}$ / 1.0% / $-20\%$ | $1.6\cdot10^{-2}$ / $1.5\cdot10^{-2}$ / 0.9% / $-19\%$ |
| rugged MB | 128 | $1.7\cdot10^{-2}$ / $1.3\cdot10^{-2}$ / 7.6% / $-11\%$ | $1.9\cdot10^{-2}$ / $2.0\cdot10^{-2}$ / 1.5% / $+8\%$ | $3.9\cdot10^{-2}$ / $6.0\cdot10^{-2}$ / 9.7% / $+35\%$ |

Two cautions from this table. (i) On Müller-Brown the error under $w=\rho$ grows as $h$ decreases at fixed $n$, and
$n=128$ at $h=10^{-4}$ fails outright (17% in $\nu_R$) while $n=128$ at $h=10^{-3}$ is the best solution of the round.
A weight floor of $10^{-8}$ or $10^{-10}$ (so that the zero-weight half of the box is determined by its own rows
instead of the ridge) leaves the numbers unchanged (reactive-weighted error $6.4\cdot10^{-2}$, $\nu_R$ +17% either way), so
the ridge-pinned outside is *not* the cause; what goes wrong at a fine basis with a small step under the $\rho$ weight
is an open point of this round. In practice $n=64$ at any $h$, or $n=128$ at $h=10^{-3}$, gives the rates to better than
1%. (ii) The $Z_{AB}$ column on the triple-well shows the $\rho$ weight starving its transition region; uniform points
remain right there.

## Open points after this round

* Why the $n=128$ B-spline solve with $w=\rho$ degrades for $h\le10^{-4}$ on both Müller-Brown systems while $h=10^{-3}$
  gives the best rates of all (the basis floor is $2\cdot10^{-6}$ and the chain is right, so it is the weighted
  least-squares problem itself).
* A single weight for all three systems does not exist in the Boltzmann family; the network round should take its
  points from the controlled dynamics instead (design Section 1.6, "paths").
* The multiplicative control has been tested only for the linear solve; its effect on gradient training (N2) is open.
* Only the quadrature and Monte Carlo *least-squares* variants were run; the window ablation (L5) was not.

The weight must be stricter for a finer basis: at $n=128$, $h=10^{-4}$ the $e^{-\Delta U/2}$ weight gives
$4.4\cdot10^{-2}$ on Müller-Brown and $2.3\cdot10^{-2}$ on the rugged system (against $1.2\cdot10^{-2}$ and $8.6\cdot10^{-3}$
at $n=64$), while $\rho$ at $n=128$ gives the best Müller-Brown rates of all (row above). A finer basis has more freedom
to follow the rows in the regions where the chain is invalid, so less of the smoothness regularization that helped
at $n=64$ remains.

Rugged MB weight dependence at $n=64$, $h=10^{-4}$ (mean err / $Z_{AB}$ rel): uniform $7.0\cdot10^{-2}$ / +150%;
$e^{-\Delta U/4}$ $2.6\cdot10^{-2}$ / +35%; $e^{-\Delta U/2}$ $8.6\cdot10^{-3}$ / +3.5%; $\rho$ $1.7\cdot10^{-2}$ / $-20\%$;
$\rho q(1-q)$ $1.9\cdot10^{-2}$ / +33%. The ridge $\sin(10\pi x)\sin(10\pi y)$ has period 0.2, so at $n=64$ (cell 0.042)
the basis resolves it; $n=128$ rows are pending.

Figures `figs/<system>_*.png`: reference, DMIS solution and error map with the $q=0.5$ isolines (red reference, black
dashed DMIS). On all three systems the isolines coincide; on the two Müller-Brown systems the only visible error is the
extrapolation into the top-right corner above $U-U_{min}=16$, which carries no probability mass.

## L2. Monte Carlo solve: which control helps a linear least-squares fit (`check_cv.py`, `results/l2_bsp_*.json`)

Diagnostic on the triple-well, $n=32$ B-splines, $128^2$ points, 5 estimators of the normal matrix
$N=\sum_x\mathbb E_\xi[A]^\top\mathbb E_\xi[A]$ (U-statistic over $K$ draws), relative noise $\|N_{mc}-N_{quad}\|_F/\|N_{quad}\|_F$:

| $h$ | $K$ | none | multiplicative (oracle) | additive CV | CV + mult |
|---|---|---|---|---|---|
| $10^{-3}$ | 4 | 0.56 | 0.56 | 0.33 | 0.33 |
| $10^{-3}$ | 16 | 0.22 | 0.22 | 0.15 | 0.15 |
| $10^{-4}$ | 4 | 3.5 | 3.5 | 0.42 | 0.42 |
| $10^{-4}$ | 16 | 0.92 | 0.92 | 0.23 | 0.23 |

**The multiplicative control $a=\sigma^\top\nabla q/(q+C)$ leaves the noise of the normal matrix unchanged.** Its
$O(\sqrt h)$ cancellation holds for the one function $w=q+C$ that defines it; the row of a basis function $E_\ell$
keeps the defect $(\sigma^\top\nabla(\mu E_\ell)-\mu E_\ell a)\cdot\xi/\sqrt h$. What the control does reduce is the
residual at the solution, i.e. the right-hand side $\sum_{i\ne j}A_i^\top r_j(c^\star)$, by the L0 factor. For an
exact linear solve that is not enough once $N$ is noisy along its small eigenvalues (the smooth modes). The
additive control variate, subtracting $(\sigma^\top\nabla(\mu E_\ell))\cdot\xi/\sqrt h$ from every row (the
$C\to\infty$ limit of the shift, Appendix B of Yuliang's manuscript, and the $\nabla\phi\cdot dW$ term of REACT-VM),
removes the $O(\sqrt h)$ term of every row and makes the noise independent of $h$. Solve errors (mean $|q-q_{ref}|$,
quadrature solution $2.8\cdot10^{-3}$; this diagnostic used a ridge of $10^{-10}$):

| $h$ | $K$ | none | mult (oracle) | CV | CV + mult |
|---|---|---|---|---|---|
| $10^{-3}$ | 4 | 0.30 | 0.11 | 0.048 | 0.044 |
| $10^{-3}$ | 16 | 0.31 | 0.052 | 0.0057 | 0.014 |
| $10^{-4}$ | 4 | 0.25 | 0.29 | 0.34 | 0.10 |
| $10^{-4}$ | 16 | 0.33 | 0.36 | 0.031 | 0.011 |

Systematic version (`l2_mc.py`): triple-well, $n=32$ B-splines, $256^2$ jittered points, $C=0.1$, ridge $10^{-6}$,
5 seeds, mean $|q-q_{ref}|$ (mean ± sd over seeds). "mult" is the Picard control from $q^{[0]}=\lambda$ (first
iterate shown; the second is no better), "oracle" the control from the reference. Quadrature solution: $2.9\cdot10^{-3}$
($h=10^{-3}$), $2.8\cdot10^{-3}$ ($h=10^{-4}$).

| $h$ | $K$ | none | mult | oracle | CV | CV + mult |
|---|---|---|---|---|---|---|
| $10^{-3}$ | 4 | $0.36\pm0.12$ | $0.25\pm0.07$ | $0.11\pm0.08$ | $0.057\pm0.045$ | $0.057\pm0.054$ |
| $10^{-3}$ | 16 | $0.18\pm0.10$ | $0.11\pm0.02$ | $0.023\pm0.023$ | $0.0061\pm0.0025$ | $0.0071\pm0.0020$ |
| $10^{-3}$ | 64 | $0.16\pm0.12$ | $0.098\pm0.058$ | $0.015\pm0.016$ | $0.0035\pm0.0006$ | $0.0037\pm0.0009$ |
| $10^{-4}$ | 4 | $0.31\pm0.08$ | $0.24\pm0.14$ | $0.30\pm0.06$ | $0.033\pm0.028$ | $0.041\pm0.028$ |
| $10^{-4}$ | 16 | $0.44\pm0.11$ | $0.25\pm0.07$ | $0.088\pm0.077$ | $0.0059\pm0.0021$ | $0.0071\pm0.0012$ |
| $10^{-4}$ | 64 | $0.42\pm0.10$ | $0.37\pm0.05$ | $0.038\pm0.036$ | $0.0034\pm0.0005$ | $0.0036\pm0.0008$ |

With the additive control variate, $K=64$ draws per point reach the quadrature solution ($3.4\cdot10^{-3}$ vs
$2.8$-$2.9\cdot10^{-3}$) at both step sizes, with $\nu_R$ within 0.7%; $K=16$ gives $6\cdot10^{-3}$. Without any control
the solve is useless at these $K$ (errors 0.2-0.4). The multiplicative control alone helps only when it comes from
the reference (oracle) and then by a factor 10 at best; the Picard iteration from $\lambda$ does not converge, because
its first iterate (error 0.25) gives a control that is worse than none. Adding the multiplicative control to the CV
changes nothing. The ranking is the same at $h=10^{-3}$ and $10^{-4}$, i.e. the CV makes the Monte Carlo solve
independent of $h$, as the noise analysis predicts.

Müller-Brown, $n=64$, $h=10^{-4}$, weight $\rho$, 5 seeds (quadrature solution: reactive-weighted error $6.3\cdot10^{-3}$,
$\nu_R$ +0.25%):

| $K$ | variant | mean err (box) | reactive-weighted | $\nu_R$ rel |
|---|---|---|---|---|
| 16 | none | $0.21\pm0.05$ | $0.051\pm0.025$ | $+1550\%$ |
| 16 | oracle (mult.) | $0.15\pm0.11$ | $0.056\pm0.084$ | $+5000\%$ |
| 16 | CV | $0.0253\pm0.0009$ | $0.0057\pm0.0022$ | $+0.28\pm0.08\%$ |
| 64 | none | $0.087\pm0.035$ | $0.039\pm0.019$ | $+240\%$ |
| 64 | oracle (mult.) | $0.030\pm0.007$ | $0.0032\pm0.0014$ | $+0.9\pm1.1\%$ |
| 64 | CV | $0.0253\pm0.0005$ | $0.0061\pm0.0010$ | $+0.26\pm0.05\%$ |

Same picture on the harder system: the control variate reproduces the quadrature solution already at $K=16$; the
multiplicative control needs the reference and $K=64$ to get there, with ten times the seed scatter in $\nu_R$.

**Conclusion for the linear ansatz.** The DMIS loss with the multiplicative importance-sampling control is not a usable
estimator for a linear least-squares solve of the committor; the additive control variate (the $C\to\infty$ limit of
the same construction) is. This does not carry over to gradient training of a network, where the relevant noise is
that of the gradient at the current iterate, which the multiplicative control does reduce near the solution (N2 will
test this).

## N. Network ansatz (`nn.py`, GPU, 2026-11-23/24)

Setup as in design Section 4: $\psi_\theta$ a tanh MLP (32, 64, 128, 64, 32), product loss
$\frac1M\sum r_1r_2/h^2$ with two independent draws per point, Adam $10^{-3}$ with cosine decay to $10^{-5}$,
shift $C=0.1$, control $a=\sqrt2\nabla q_\theta/(q_\theta+C)$ detached and clipped at $0.5/\sqrt h$. Points: half
uniform on $\{U-U_{min}<20\}$, half from $\rho=e^{-U}$ ("mixed"), after the addendum. Two boundary constructions:
the additive one of the design, $q=\lambda+\mu\psi_\theta$ ("lin"), and the paper's eq. 59,
$q=d_A\psi^{(1)}/(d_A\psi^{(1)}+d_B\psi^{(2)})$ with softplus outputs ("paper"), which is $\mathrm{logit}\,q=
\log(d_A/d_B)+\log(\psi^{(1)}/\psi^{(2)})$. Float32 (a step costs 6-20 ms and is launch-bound up to a batch of
$2^{14}$; float64 is 3x slower and compute-bound; a float64 check at $h=10^{-3}$ is in N2). The reported network is
the exponential moving average of the weights (time constant 1000 steps), which does not change the end point of
the cosine schedule but removes the step-to-step scatter of the raw iterate.

### N0. Finding a trainable configuration (triple-well, 6000-step screen, one seed)

The first runs did not train: with the design's $h=10^{-4}$, batch 2048, uniform weights, the mean error stayed at
$0.07$-$0.1$ and the rates were off by factors 3-7 after 6000 steps, with or without the control, while the same
equations give $10^{-3}$ in the linear solve. A warm-start test (`nn_check.py`: regress $\psi_\theta$ onto the
reference, mean error $2\cdot10^{-3}$, then switch to the DMIS loss) located the cause: at that point the controlled
loss is $0.074$ (the one-step mean agrees with the generator residual, so the loss is right), far below the $2.5$
that training from scratch reaches, and Adam at $10^{-3}$ *leaves* it within 500 steps (error $5\cdot10^{-2}$); at
$10^{-4}$ it drifts to $3\cdot10^{-2}$, at $10^{-5}$ it stays at $5$-$10\cdot10^{-3}$. The loss at $h=10^{-4}$ is
the squared generator residual, which penalizes every small-scale wiggle of the network through its Laplacian and
is dominated by the walls, where $|b|$ is large (the band $U-U_{min}\in[12,20)$, 6% of the points, carries most of
the loss of the regressed net). The step-size of Adam therefore sets an error floor, and the gradient noise adds to
it. What changed the picture (mean error / $\nu_R$ / $Z_{AB}$ after 6000 steps, mixed points, control on):

| change from ($h=10^{-4}$, batch 2048, lr $10^{-3}$, "lin") | mean err | $\nu_R$ rel | $Z_{AB}$ rel |
|---|---|---|---|
| none (baseline) | $9.1\cdot10^{-2}$ | +280% | +270% |
| control off | $1.7\cdot10^{-1}$ | +650% | +510% |
| lr $10^{-4}$ | $7.0\cdot10^{-2}$ | +58% | +13% |
| points $\propto\rho$ only | $1.8\cdot10^{-1}$ | +290% | $-80\%$ |
| uniform points on $U-U_{min}<8$ | $9.0\cdot10^{-2}$ | +140% | +220% |
| drift weight $1/\max(1,|b|/10)^2$ | $6.0\cdot10^{-2}$ | +17% | $-30\%$ |
| batch $2^{14}$ | $3.1\cdot10^{-2}$ | +8.9% | $-19\%$ |
| $h=10^{-3}$ | $1.9\cdot10^{-2}$ | +2.4% | $-32\%$ |
| $h=3\cdot10^{-3}$ | $2.1\cdot10^{-2}$ | +2.1% | $-33\%$ |
| $h=10^{-2}$ | $1.6\cdot10^{-2}$ | +1.9% | $-33\%$ |
| $h=10^{-3}$, batch $2^{14}$ | $6.7\cdot10^{-3}$ | +1.0% | $-27\%$ |
| $h=10^{-3}$, batch $2^{14}$, $C=0.01$ | $1.5\cdot10^{-2}$ | +1.3% | $-28\%$ |
| $h=10^{-3}$, batch $2^{14}$, relative weight $1/(q(1-q)+0.05)^2$ | $2.8\cdot10^{-2}$ | +2.9% | $-34\%$ |
| $h=10^{-3}$, batch $2^{14}$, "paper" ansatz | $1.3\cdot10^{-2}$ | +0.7% | $-12\%$ |
| window of 10 steps of $h=10^{-4}$, batch $2^{14}$ | $6.4\cdot10^{-3}$ (best eval $3.4\cdot10^{-3}$) | +0.9% | $-26\%$ |
| window of 10 steps, "paper" ansatz (3000 steps) | $4.1\cdot10^{-2}$ | +2.9% | $-20\%$ |

Reading: (i) **the step size is the main lever**: $h=10^{-3}$ or a window of ten $10^{-4}$-steps (the same chain,
the N5 ablation) trains, a single $10^{-4}$-step does not. The one-step residual over a step of size $\sqrt{2h}$ is a
mollified generator residual: modes of wavenumber $k$ with $k^2h\gg1$ are penalized by $1/h^2$ instead of $k^4$,
which is what conditions the problem for gradient descent. Larger $h$ ($3\cdot10^{-3}$, $10^{-2}$) does not help
further and the step then exceeds the disc radius. (ii) **Batch**: $2^{14}$ instead of 2048 halves to thirds the error at
equal wall-clock in float32. (iii) The control is necessary (the uncontrolled loss has a variance $10^4$ times larger at
$h=10^{-3}$, see N2) but does not by itself fix the conditioning. (iv) **$Z_{AB}$ is 30% low in every "lin" run,
including the warm starts.** Decomposition of the 20k-step run: the net's $\rho$-weighted mean of $q$ in well $A$ is
$0.0012$ against $0.0068$ for the reference (and symmetrically $1-q$ in $B$); the upper well ($q=1/2$) and the band
are right. The residual of this error is tiny ($q\sim10^{-2}$ varying over 0.3), so the loss does not see it; worse,
with $q=\lambda+\mu\psi$ the guess $\lambda\approx0.15$ in well $A$ must be cancelled by $\mu\psi$ to 2% to give
$q=0.007$, so the relative accuracy of $q$ in the wells is the absolute accuracy of the net. The paper's
parameterization puts the net in the logit and gets $Z_{AB}$ to $-12\%$ (paper's REACT-VM: $-8.7\%$) at the price of
a larger mean error at this step count. Weighting the residual by $1/(q(1-q)+c)^2$ did not help; this is a
parameterization issue, not a weighting issue.

Configuration for N1-N3: $h=10^{-3}$, mixed points, batch $2^{14}$, 20 000 steps (6-7 min per run), EMA, both
ansatze. Logs of the screen: `results/nnchk_*.txt`.

### N1. Three systems, both ansatze, three seeds (`run_nn.ps1`, `nn_tables.py`)

$h=10^{-3}$, mixed points, multiplicative control, batch $2^{14}$, 20 000 steps, EMA network; mean $\pm$ sd over seeds
0-2. Last column: the paper's best network row (REACT-VM, Table 1).

| system | ansatz | mean err (box) | reactive-weighted | $\nu_R$ rel | $Z_{AB}$ rel | s/run | paper: mean err / $\nu_R$ / $Z_{AB}$ |
|---|---|---|---|---|---|---|---|
| triple-well | lin | $8.3\cdot10^{-3}\pm1.4\cdot10^{-3}$ | $9.3\cdot10^{-3}$ | +1.0% | $-28.3\%\pm0.2$ | 266 | $4.2\cdot10^{-3}$ / 3.4% / $-8.7\%$ |
| triple-well | paper | $7.9\cdot10^{-3}\pm2.1\cdot10^{-3}$ | $9.2\cdot10^{-3}$ | +0.7% | $-20.6\%\pm0.4$ | 270 | |
| Müller-Brown | lin | $1.15\cdot10^{-1}\pm1.0\cdot10^{-2}$ | $2.7\cdot10^{-1}$ | +320% $\pm$ 54 | +340% | 268 | $2.7\cdot10^{-2}$ / $-0.4\%$ / 0% |
| Müller-Brown | paper | $1.00\cdot10^{-1}\pm1.0\cdot10^{-2}$ | $2.3\cdot10^{-1}$ | +240% $\pm$ 52 | +360% | 274 | |
| rugged MB | lin | $1.85\cdot10^{-1}\pm4.3\cdot10^{-2}$ | $3.7\cdot10^{-1}$ | +360% $\pm$ 130 | +66% | 486 | $1.3\cdot10^{-2}$ / 1.1% / +22% |
| rugged MB | paper | $9.1\cdot10^{-2}\pm3.2\cdot10^{-2}$ | $2.0\cdot10^{-1}$ | +120% $\pm$ 51 | +80% | 512 | |
| rugged MB | lin, width 2 | $1.13\cdot10^{-1}$ (1 seed) | $2.4\cdot10^{-1}$ | +150% | +76% | 688 | |

**Triple-well** is reproduced: the rates are within 1% (the paper's network: 3.4%), the mean error is twice the
paper's at this step count and is brought to the paper's value by the control variate in N2 ($4.7\cdot10^{-3}$,
$\nu_R$ +0.9%). Seed scatter is 20-25%. $Z_{AB}$ remains the weak quantity ($-28\%$ additive, $-21\%$ paper
parameterization; paper $-8.7\%$), for the reason given in N0. Figures `figs/tw_nn_*.png`: the $q=1/2$ isolines
coincide; the error is a smooth $\pm5\cdot10^{-3}$ pattern across the whole box.

**Both Müller-Brown systems fail** in this configuration, with every seed, ansatz and width: the $q=1/2$ isoline is
displaced toward $B$ by 0.1-0.2 and the committor is $0.1$ too low across the entire channel from the intermediate
well to $B$ (`figs/mb_nn_lin_h1e-3_mult.png`, `rmb_nn_paper_h1e-3_mult.png`), so $\nu_R$ is overestimated by factors
2-4 (the gradient of $q$ sits in the intermediate well, where $\rho$ is large) and $Z_{AB}$ by 2-4. The $\rho$-weighted
error is small ($1.5\cdot10^{-3}$): the wells are right, the transition region is not. The cause is identified in N3b.

### N2. Control variants during gradient training (one seed, `results/nn_<sys>_N2_*`)

Same configuration, trained with: no control ("none"), the multiplicative control ("mult"), the additive control
variate $r-\sqrt2\nabla q_\theta\cdot\xi\sqrt h$ with $\nabla q_\theta$ in the graph ("cv"), and both ("cv+mult").
Final EMA network; the last three columns are $\mathrm{Var}(r_1r_2)/h^4$ of each estimator *evaluated at the final
network* on a fixed batch of 4096 mixed points (so the three variances in a row are comparable).

| system | $h$ | trained with | mean err | reactive | $\nu_R$ rel | $Z_{AB}$ rel | var none | var mult | var cv | s/run |
|---|---|---|---|---|---|---|---|---|---|---|
| triple-well | $10^{-3}$ | none | $2.4\cdot10^{-2}$ | $2.2\cdot10^{-2}$ | +4.0% | $-37\%$ | $5\cdot10^{5}$ | 40 | 36 | 394 |
| | | mult | $8.3\cdot10^{-3}$ | $9.3\cdot10^{-3}$ | +1.0% | $-28\%$ | $5\cdot10^{5}$ | 36 | 31 | 266 |
| | | cv | $5.7\cdot10^{-3}$ | $6.0\cdot10^{-3}$ | +0.9% | $-29\%$ | $5\cdot10^{5}$ | 35 | 29 | 602 |
| | | cv+mult | $5.7\cdot10^{-3}$ | $6.1\cdot10^{-3}$ | +0.9% | $-28\%$ | $5\cdot10^{5}$ | 34 | 29 | 602 |
| triple-well | $10^{-4}$ | none | $5.9\cdot10^{-2}$ | $6.8\cdot10^{-2}$ | +110% | +150% | $1\cdot10^{7}$ | 70 | 130 | 399 |
| | | mult | $1.5\cdot10^{-2}$ | $1.7\cdot10^{-2}$ | +1.5% | $-28\%$ | $5\cdot10^{7}$ | 41 | 29 | 330 |
| | | cv | $5.0\cdot10^{-3}$ | $4.8\cdot10^{-3}$ | +0.9% | $-29\%$ | $5\cdot10^{7}$ | 42 | 27 | 600 |
| | | cv+mult | $\mathbf{4.7\cdot10^{-3}}$ | $4.2\cdot10^{-3}$ | +0.9% | $-28\%$ | $5\cdot10^{7}$ | 40 | 27 | 592 |
| triple-well | $10^{-5}$ (float64) | none | $1.4\cdot10^{-1}$ | $1.3\cdot10^{-1}$ | +930% | +530% | $4\cdot10^{9}$ | $4\cdot10^{5}$ | $7\cdot10^{4}$ | 2211 |
| | | mult | $6.4\cdot10^{-2}$ | $4.8\cdot10^{-2}$ | +32% | $-8\%$ | $3\cdot10^{9}$ | 13 | 24 | 2498 |
| Müller-Brown | $10^{-3}$ | none | $2.4\cdot10^{-1}$ | $5.6\cdot10^{-1}$ | +1350% | +340% | $1\cdot10^{6}$ | $9\cdot10^{2}$ | $2\cdot10^{2}$ | 404 |
| | | mult | $1.2\cdot10^{-1}$ | $2.7\cdot10^{-1}$ | +320% | +340% | $1\cdot10^{6}$ | $1\cdot10^{3}$ | $1\cdot10^{3}$ | 268 |
| | | cv | $4.4\cdot10^{-2}$ | $9.9\cdot10^{-2}$ | +43% | +160% | $6\cdot10^{6}$ | $8\cdot10^{3}$ | $7\cdot10^{3}$ | 608 |
| | | cv+mult | $4.3\cdot10^{-2}$ | $9.8\cdot10^{-2}$ | +42% | +170% | $6\cdot10^{6}$ | $8\cdot10^{3}$ | $8\cdot10^{3}$ | 618 |
| Müller-Brown | $10^{-4}$ | none | $2.5\cdot10^{-1}$ | $5.8\cdot10^{-1}$ | +1690% | +470% | $9\cdot10^{7}$ | $1\cdot10^{4}$ | $2\cdot10^{2}$ | 404 |
| | | mult | $1.4\cdot10^{-1}$ | $3.2\cdot10^{-1}$ | +440% | +330% | $1\cdot10^{8}$ | $7\cdot10^{2}$ | $7\cdot10^{2}$ | 337 |
| | | cv | $5.5\cdot10^{-2}$ | $1.2\cdot10^{-1}$ | +66% | +190% | $6\cdot10^{8}$ | $7\cdot10^{3}$ | $7\cdot10^{3}$ | 605 |
| | | cv+mult | $6.4\cdot10^{-2}$ | $1.5\cdot10^{-1}$ | +96% | +220% | $5\cdot10^{8}$ | $5\cdot10^{3}$ | $5\cdot10^{3}$ | 603 |

Error of the EMA network against the training step, triple-well (mean error):

| step | $h=10^{-3}$: none | mult | cv | cv+mult | $h=10^{-4}$: none | mult | cv | cv+mult |
|---|---|---|---|---|---|---|---|---|
| 2000 | $3.9\cdot10^{-2}$ | $1.1\cdot10^{-2}$ | $5.4\cdot10^{-3}$ | $5.4\cdot10^{-3}$ | $1.4\cdot10^{-1}$ | $5.6\cdot10^{-2}$ | $7.3\cdot10^{-3}$ | $6.3\cdot10^{-3}$ |
| 6000 | $3.4\cdot10^{-2}$ | $9.0\cdot10^{-3}$ | $6.0\cdot10^{-3}$ | $6.3\cdot10^{-3}$ | $1.3\cdot10^{-1}$ | $2.1\cdot10^{-2}$ | $6.0\cdot10^{-3}$ | $6.1\cdot10^{-3}$ |
| 10000 | $2.8\cdot10^{-2}$ | $7.7\cdot10^{-3}$ | $5.1\cdot10^{-3}$ | $5.0\cdot10^{-3}$ | $8.6\cdot10^{-2}$ | $2.3\cdot10^{-2}$ | $5.2\cdot10^{-3}$ | $5.3\cdot10^{-3}$ |
| 14000 | $2.2\cdot10^{-2}$ | $8.2\cdot10^{-3}$ | $4.9\cdot10^{-3}$ | $4.9\cdot10^{-3}$ | $5.8\cdot10^{-2}$ | $1.7\cdot10^{-2}$ | $4.8\cdot10^{-3}$ | $5.0\cdot10^{-3}$ |
| 20000 | $2.4\cdot10^{-2}$ | $1.0\cdot10^{-2}$ | $5.8\cdot10^{-3}$ | $5.7\cdot10^{-3}$ | $5.9\cdot10^{-2}$ | $1.5\cdot10^{-2}$ | $5.0\cdot10^{-3}$ | $4.7\cdot10^{-3}$ |

Reading. (i) **Variance**: the control divides the variance of the loss by $10^4$ at $h=10^{-3}$, $10^6$ at
$10^{-4}$ and $10^8$ at $10^{-5}$: the uncontrolled variance grows as $1/h^2$ (the product of two $O(\sqrt h)$
martingale terms over $h^2$), the controlled one is flat in $h$ (30-40 on the triple-well). The additive variate
removes the same variance as the multiplicative control; both together gain nothing more. (ii) **Training**: without
control the network does not converge within 20k steps at any $h$ and the rates are wrong by factors 2-10 at
$h\le10^{-4}$; the multiplicative control gives $8\cdot10^{-3}$ at $h=10^{-3}$ and degrades to $1.5\cdot10^{-2}$ at
$10^{-4}$ and $6\cdot10^{-2}$ at $10^{-5}$ (the conditioning of N0, now with a variance of only 13). **The control variate
is the better training signal**: $5\cdot10^{-3}$ at both $h=10^{-3}$ and $10^{-4}$, reached in 2000 steps and flat
afterwards, i.e. it removes the $h$-dependence of the multiplicative-control runs. The difference between the two
at equal loss variance is the gradient: with the multiplicative control the variance reduction is applied to the
value of the loss through a detached $a$, while the variate $\sqrt2\nabla q_\theta\cdot\xi\sqrt h$ with $\nabla q_\theta$
in the graph also cancels the $O(\sqrt h)$ martingale term of $\partial_\theta r$, so the gradient noise is reduced
too (the linear round saw the same, L2: `cv` was the only estimator that lowered the noise of the normal equations).
Cost: the variate needs a double backward (create_graph), 2.3x the time per step.

What is left after the control (`nn_vardiag.py`, the final cv+mult networks, 32768 mixed points, float64,
$\mathrm{Var}(r_1r_2)/h^4$ for all points / by band $U-U_{min}\in[0,4),[4,8),[8,12),[12,20)$):

| system | control | $h=10^{-2}$ | $10^{-3}$ | $10^{-4}$ | $10^{-5}$ | by band at $10^{-4}$ |
|---|---|---|---|---|---|---|
| triple-well | none | $3\cdot10^3$ | $5\cdot10^5$ | $6\cdot10^7$ | $6\cdot10^9$ | $1.5\cdot10^5$ / $2.4\cdot10^8$ / $6\cdot10^5$ / $3\cdot10^5$ |
| triple-well | mult | 36 | 65 | 64 | 50 | 0.8 / 250 / 0.03 / 4 |
| triple-well | cv | 22 | 33 | 35 | 31 | 1.0 / 130 / 0.02 / 0.3 |
| Müller-Brown | none | $1\cdot10^4$ | $5\cdot10^6$ | $8\cdot10^8$ | $6\cdot10^{10}$ | 0.04 / $1.4\cdot10^6$ / $1\cdot10^9$ / $2.5\cdot10^9$ |
| Müller-Brown | mult | $2\cdot10^3$ | $2.3\cdot10^4$ | $2.0\cdot10^4$ | $2.7\cdot10^4$ | $10^{-3}$ / 9 / $1.2\cdot10^4$ / $7\cdot10^4$ |
| Müller-Brown | cv | $6\cdot10^3$ | $1.4\cdot10^4$ | $1.9\cdot10^4$ | $1.3\cdot10^4$ | $2\cdot10^{-4}$ / 7 / $1\cdot10^4$ / $7\cdot10^4$ |

The uncontrolled variance is $\propto1/h^2$; the controlled one is **independent of $h$**, and its size is that of the
second-order term of the residual, $h\,\xi^\top\nabla^2q_\theta\,\xi$, which neither control touches: the variance of
$(\xi_1^\top\nabla^2q\,\xi_1)(\xi_2^\top\nabla^2q\,\xi_2)$ on the same points is 91 on the triple-well and $1.1\cdot10^5$
on Müller-Brown, against 33 and $1.4\cdot10^4$ measured. So after the control the loss noise per sample is set by
the curvature of the current network, not by $h$, and smaller $h$ buys nothing. On Müller-Brown this curvature
noise lives entirely in the walls: the bands $U-U_{min}\ge8$ carry $10^4$-$10^5$ per sample against $10^{-4}$ in
the wells and $\sim10$ around the saddles, so with uniform weights on $\{U-U_{min}<20\}$ half of every batch
contributes nothing but noise $10^3$ times larger than the signal of the physical region. That is the Müller-Brown
failure of N1, and it is the same wall problem the linear round met (L1), in its gradient-descent form.
(iii) On Müller-Brown the
ordering is the same (none $0.25$, flat from the start, no learning at all; mult $0.12$; cv $0.044$), and the cv
runs are still descending at 20k steps (table of N3b), but none reaches the paper's $2.7\cdot10^{-2}$ in this
configuration.

### N3. Point distributions ($h=10^{-3}$, multiplicative control, one seed)

| system | points | mean err | reactive-weighted | $\rho$-weighted | $\nu_R$ rel | $Z_{AB}$ rel |
|---|---|---|---|---|---|---|
| triple-well | uniform (whole box) | $9.8\cdot10^{-3}$ | $1.2\cdot10^{-2}$ | $3.7\cdot10^{-3}$ | +0.7% | $-20\%$ |
| triple-well | $\rho$ | $9.8\cdot10^{-3}$ | $6.1\cdot10^{-3}$ | $4.8\cdot10^{-3}$ | +1.1% | $-31\%$ |
| triple-well | mixed ($\tfrac12$ uniform on $U-U_{min}<20$, $\tfrac12$ $\rho$) | $8.3\cdot10^{-3}$ | $9.3\cdot10^{-3}$ | $4.7\cdot10^{-3}$ | +1.0% | $-28\%$ |
| triple-well | paths ($\tfrac12$ controlled walkers, $\tfrac12$ uniform cut) | $6.4\cdot10^{-3}$ | $6.9\cdot10^{-3}$ | $4.3\cdot10^{-3}$ | +0.9% | $-27\%$ |
| Müller-Brown | uniform (whole box) | $1.7\cdot10^{-1}$ | $3.9\cdot10^{-1}$ | $2.3\cdot10^{-3}$ | +660% | +450% |
| Müller-Brown | $\rho$ | $1.0\cdot10^{-1}$ | $1.5\cdot10^{-1}$ | $7.3\cdot10^{-4}$ | +97% | +180% |
| Müller-Brown | mixed | $1.2\cdot10^{-1}$ | $2.7\cdot10^{-1}$ | $1.5\cdot10^{-3}$ | +320% | +340% |
| Müller-Brown | paths | $1.3\cdot10^{-1}$ | $3.1\cdot10^{-1}$ | $1.6\cdot10^{-3}$ | +410% | +330% |

On the triple-well the distribution matters little once the control is on (all within $6$-$10\cdot10^{-3}$); the
controlled walkers are the best single-seed result with the multiplicative control, and uniform points on the whole
box give the best $Z_{AB}$ ($-20\%$), consistent with the linear round (the wells want points). On Müller-Brown
no distribution rescues the uniform-weight loss; the $\rho$ points are the least bad, which points at the weighting
(N3b).

### N3b. Müller-Brown: taking the walls out of the loss (`results/nn_mb_N3b_*`, `nn_rmb_N3b_*`)

The warm-start test on Müller-Brown (`results/nnchk_mb_*.txt`) repeats the triple-well picture with larger numbers:
at the regressed reference the controlled loss is 0.78, of which the band $U-U_{min}\in[12,20)$ (25% of the points)
carries 3.5 per point and the band $[0,4)$ (50%) $2\cdot10^{-3}$; the per-sample standard deviation of the product
is 215, so a batch of $2^{14}$ has a loss noise of 1.7 per step, larger than the loss itself; Adam leaves the
reference within 500 steps (error $1\cdot10^{-2}\to5$-$9\cdot10^{-2}$). With the variance table of N2 this is
one mechanism: the curvature noise of the walls drowns the signal of the channel. Two ways of taking the walls out,
all with cv+mult, $h=10^{-3}$, mixed points, batch $2^{14}$, 20k steps, one seed:

| variant | mean err (box) | reactive-weighted | $\nu_R$ rel | $Z_{AB}$ rel | s/run |
|---|---|---|---|---|---|
| uniform weight on $U-U_{min}<20$ (N2) | $4.3\cdot10^{-2}$ | $9.8\cdot10^{-2}$ | +42% | +170% | 618 |
| same, 60k steps | $2.0\cdot10^{-2}$ | $4.3\cdot10^{-2}$ | +8.3% | +61% | 1602 |
| points $\propto\rho$ only, uniform weight | $8.4\cdot10^{-2}$ | $5.9\cdot10^{-2}$ | +15% | +79% | 374 |
| cut at $U-U_{min}<12$ | $5.6\cdot10^{-2}$ | $2.6\cdot10^{-2}$ | +3.4% | +30% | 516 |
| cut at $U-U_{min}<8$ | $6.1\cdot10^{-2}$ | $8.2\cdot10^{-3}$ | **+1.4%** | $-15\%$ | 518 |
| weight $e^{-\Delta U/2}$ | $3.3\cdot10^{-2}$ | $1.6\cdot10^{-2}$ | **+1.3%** | +15% | 468 |
| weight $e^{-\Delta U/4}$ | $1.8\cdot10^{-2}$ | $2.3\cdot10^{-2}$ | +2.5% | +30% | 562 |
| weight $e^{-\Delta U/8}$ | $2.3\cdot10^{-2}$ | $5.1\cdot10^{-2}$ | +12% | +82% | 648 |
| paper REACT-VM | $2.7\cdot10^{-2}$ | | $-0.4\%$ | 0% | |

The Boltzmann weight $e^{-\Delta U/2}$, the linear round's choice, or a cut of the uniform points at $\Delta U<8$,
brings $\nu_R$ (and $k_{AB}$, $k_{BA}$) to 1-1.5% of the reference, from +42%; the paper's network gets 0.4%. The
box-mean error of the cut variants is large because nothing determines $q$ outside the sampled region; the
reactive-weighted error ($8\cdot10^{-3}$ at the cut 8) is the relevant one, and the figure
`figs/mb_nn_lin_h1e-3_cv+mult_boltz2.png` shows the isoline on the reference along the whole channel with the only
visible error in the unsampled top-right corner, as for the linear solutions. $\rho$ points alone do not do it (all
points are then $\rho$-distributed, the walls are gone but so is most of the saddle region where $q$ changes, and
the 6000-step screen of N0 showed the same on the triple-well; +15% in $\nu_R$). $Z_{AB}$ is $\pm15$-30% for the same reason as on the triple-well (well levels
under the additive ansatz).

With the weight $e^{-\Delta U/2}$ fixed: three seeds of the additive ansatz give mean error $3.1\cdot10^{-2}\pm0.1$,
reactive-weighted $2.1\cdot10^{-2}\pm0.7$, $\nu_R$ $+2.0\%\pm1.4$ (+1.3, +1.1, +3.8%), $Z_{AB}$ $+22\%\pm11$; the
paper's ansatz (one seed) gives mean error $1.7\cdot10^{-2}$, reactive-weighted $7.3\cdot10^{-3}$, $\nu_R$ **+0.44%**,
$k_{AB}$ +0.44%, $Z_{AB}$ +16%, $K_{eq}$ $-0.01\%$ (`figs/mb_nn_paper_h1e-3_cv+mult_boltz2.png`): the paper's
Müller-Brown network row ($2.7\cdot10^{-2}$ / $-0.4\%$ / 0%) is matched in error and rate, not in $Z_{AB}$. On the
triple-well the same weight changes nothing ($6.2\cdot10^{-3}$, $\nu_R$ +1.0%, $Z_{AB}$ $-30\%$; the walls there carry
little noise, N2 table).

**Rugged Müller-Brown is not fixed by the weight** (cv+mult, $h=10^{-3}$, one seed): $e^{-\Delta U/2}$ gives mean error
$7.0\cdot10^{-2}$, $\nu_R$ +27%, $Z_{AB}$ $-67\%$ (isoline displaced toward $A$ this time,
`figs/rmb_nn_lin_h1e-3_cv+mult_boltz2.png`); $e^{-\Delta U/4}$ $4.7\cdot10^{-2}$, +16%, $-47\%$. The variance diagnostic
of that network says why: the curvature noise is no longer confined to the walls, the saddle band $[4,8)$ carries
$3$-$5\cdot10^5$ per sample (Müller-Brown: 7, triple-well: 130), because the ridges of period 0.2 give $q$ a Laplacian
of mean 4.3 against 1.2 and 0.4 on the other two systems. Every point that matters is $10^4$ times noisier than on
the triple-well, so at batch $2^{14}$ the gradient is noise. Two levers that follow from the mechanism:

* a larger step, $h=10^{-2}$ ($\sqrt{2h}=0.14$, comparable to the ridge period, 40x lower variance at the same
  network): mean error $2.9\cdot10^{-2}$ and $Z_{AB}$ $-8\%$, but $\nu_R$ **+830%**: the mollified residual no longer
  sees modes shorter than the step, and the network grows diagonal stripes of unresolved wiggles along the ridges
  (`figs/rmb_nn_lin_h1e-2_cv+mult_boltz2.png`) which $\int\rho|\nabla q|^2$ punishes. Mollification is not free on a
  rugged landscape.
* a window of $K=10$ steps of $h=10^{-3}$ (multiplicative control, same weight): the signal $K h Lq$ grows as $K$,
  the accumulated curvature noise as $\sqrt K$, so the per-sample signal-to-noise ratio gains a factor $K$ while the
  chain resolves the ridges. This is the one rugged run that works: mean error $1.26\cdot10^{-2}$ (the paper's network:
  $1.3\cdot10^{-2}$), reactive-weighted $2.2\cdot10^{-2}$, $\nu_R$ +7.7%, $k_{AB}$ +7.8%, $Z_{AB}$ $-21\%$, $K_{eq}$ +1%
  (`figs/rmb_nn_lin_K10_h1e-3_mult_boltz2.png`; 20 min, ten substeps per residual). Its trajectory says what is
  still missing: the EMA network is best at 6000-8000 steps ($5.6$-$6.0\cdot10^{-3}$, $\nu_R$ +5%, $Z_{AB}$ $-6$ to $-8\%$)
  and degrades afterwards to $1.3\cdot10^{-2}$ while the loss keeps falling and the measured curvature noise of the
  network grows from $2.5\cdot10^4$ to $1.3\cdot10^5$: with the learning rate still at $\sim10^{-3}$ the network
  picks up ridge-scale structure that the noisy loss cannot discriminate, i.e. the remaining gap on the rugged system
  is the curvature noise again, not the chain. A larger window, an earlier stop or the second-order variate are the
  options; none was run.

### Summary of the network round against the paper's Table 1

Best network solution per system (relative errors of the statistics against the FD reference; the paper's rows are
relative to its FEM). All: $h=10^{-3}$, batch $2^{14}$, 20k steps, mixed points, EMA.

| system | setting | mean err (box) | reactive-weighted | $\nu_R$ | $k_{AB}$ | $Z_{AB}$ | $K_{eq}$ | min/run |
|---|---|---|---|---|---|---|---|---|
| triple-well | lin, cv+mult, $h=10^{-4}$ | $4.7\cdot10^{-3}$ | $4.2\cdot10^{-3}$ | +0.9% | +0.9% | $-28\%$ | +0.02% | 10 |
| triple-well | paper ansatz, mult | $5.0\cdot10^{-3}$ (seed 0; 3 seeds $7.9\cdot10^{-3}$) | $4.6\cdot10^{-3}$ | +0.7% | +0.7% | $-21\%$ | +0.04% | 4.5 |
| paper REACT-VM $\kappa=0.8$ | | $4.2\cdot10^{-3}$ | | +3.4% | +3.7% | $-8.7\%$ | 0 | |
| linear round, $n=64$ B-splines, $h=10^{-5}$ | | $9.9\cdot10^{-4}$ | $7.5\cdot10^{-4}$ | +0.06% | +0.06% | $-2.5\%$ | 0 | |
| Müller-Brown | paper ansatz, cv+mult, $e^{-\Delta U/2}$ | $1.7\cdot10^{-2}$ | $7.3\cdot10^{-3}$ | +0.44% | +0.44% | +16% | $-0.01\%$ | 9 |
| Müller-Brown | lin, cv+mult, $e^{-\Delta U/2}$ (3 seeds) | $3.1\cdot10^{-2}$ | $2.1\cdot10^{-2}$ | +2.0% $\pm$ 1.4 | | +22% $\pm$ 11 | | 9 |
| paper REACT-VM $\kappa=0.8$ | | $2.7\cdot10^{-2}$ | | $-0.4\%$ | $-0.6\%$ | 0% | $-0.4\%$ | |
| linear round, $n=128$, $h=10^{-3}$, $\rho$ | | $2.5\cdot10^{-2}$ | $1.2\cdot10^{-3}$ | +0.13% | +0.14% | $-2.9\%$ | | |
| rugged MB | lin, window $K=10$ of $h=10^{-3}$, mult, $e^{-\Delta U/2}$ | $1.26\cdot10^{-2}$ (best eval $5.6\cdot10^{-3}$) | $2.2\cdot10^{-2}$ | +7.7% | +7.8% | $-21\%$ | +1.0% | 20 |
| paper REACT-VM $\kappa=1$ | | $1.3\cdot10^{-2}$ | | +1.1% | +1.0% | +22% | $-0.9\%$ | |
| linear round, $n=64$, $h=10^{-4}$, $e^{-\Delta U/2}$ | | $8.6\cdot10^{-3}$ | $1.5\cdot10^{-2}$ | +0.9% | +0.8% | +3.5% | $-0.6\%$ | |

### What the network round established

1. The one-step DMIS loss trains a committor network to the paper's accuracy on the triple-well and Müller-Brown,
   but not with the design's settings: it needs $h=10^{-3}$ (or a window of $10^{-4}$ steps), batch $2^{14}$, the
   additive control variate in the graph, an EMA, and on the Müller-Brown systems a Boltzmann residual weight. The
   paper's network row is matched for the rates (0.4-1%) and the mean error; $Z_{AB}$ (the well levels) is the one
   statistic the paper's REACT-VM does better, by its parameterization and its reactive sampler.
2. The control is a variance question *and* a gradient question: the multiplicative control and the additive
   variate remove the same $10^4$-$10^8$ of loss variance, but only the variate with $\nabla q_\theta$ in the graph
   removes the martingale term from the gradient, and that is what makes training $h$-independent.
3. What the control leaves is the curvature noise $h\,\xi^\top\nabla^2q_\theta\,\xi$, flat in $h$. It is the
   quantity that decides whether a system is easy (triple-well, 30), needs the walls removed (Müller-Brown, $10^4$
   in the walls, 7 at the saddles) or is hard everywhere (rugged, $10^5$ at the saddles). The linear least-squares
   solve is immune to it (it averages $2^{16}$ exact quadrature rows); gradient descent is not.
4. The linear round remains better than any network on every system, at a fraction of the cost.

### Open points after the network round

* A second-order control variate, $h(\xi^\top\nabla^2q_\theta\,\xi-\Delta q_\theta)$, would remove the curvature
  noise exactly (it is a zero-mean functional of $\xi$ at fixed $x$); it costs a Hessian-vector product per sample
  in the graph. On the rugged system it would reduce the per-sample noise by $10^4$. Not implemented.
* $Z_{AB}$: the well levels want either the paper's reactive sampler (points where $q(1-q)\rho$ is large *and*
  the wells) or a loss term on the wells; the parameterization halves the deficit but does not remove it.
* The window (N5) was run only on the rugged system and the N0 screen; a systematic $K$ sweep at fixed $Kh$ is open.
* N4 (controlled transition paths as the training distribution) was run as "paths" in N3 only; it is the best
  single-seed triple-well result with the multiplicative control, untested with the variate.
* Multi-seed statistics exist only for N1 and the Müller-Brown fix; N2 and N3 are single-seed.
