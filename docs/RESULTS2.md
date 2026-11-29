# DMIS committor experiments, round 2: the non-overdamped systems of arXiv:2604.13213

Started 2026-11-27. Systems in `gsys.py`, references in `gref.py`, linear ansatz `glin.py`, network `gnn.py`,
figures `gplot.py`, diagnostics `gcheck.py` (one-step residual of a solution) and `gmc.py` (Monte Carlo committor at a
few points). Paper numbers: its Tables 2-4 (mean committor error over the domain; for Maier-Stein and the driven
triple-well also the mean of the learned $q$ on the reference $q=\tfrac12$ surface).

## 0. Systems, boxes, references

| system | dynamics | noise | $A$, $B$ | box used | error box (paper's) |
|---|---|---|---|---|---|
| udw | $dx=v\,dt$, $dv=(-4x(x^2-1)-v)dt+\sqrt2\,dW$ ($\gamma=k_BT=1$) | on $v$ only, $m=1$ | $\{H<0.3,\ x\lessgtr0\}$, $H=\tfrac12v^2+(x^2-1)^2$ | $[-3,3]\times[-6,6]$ | $[-2,2]\times[-4,4]$ |
| ms | $dX=(u-u^3-10uv^2,\ -(1+u^2)v)dt+\sqrt{0.1}\,dW$ | isotropic, $D=0.05$ | discs $r=0.025$ at $(\pm1,0)$ | $[-1.5,1.5]\times[-1.85,1.85]$ | same |
| ptw | $dX=(-\nabla V_{TW}/4+1.4\cos(2\pi t/1.8)(-y,x))dt+\sqrt{0.1}\,dW$ | isotropic, $D=0.05$ | discs $r=0.025$ at $(\pm1,0)$ | $[-2,2]\times[-2,3]$ | same |

The paper does not state its boxes; these are read off its figures (udw: the ellipses $H<0.3$ have the right
positions and sizes for $[-2,2]\times[-4,4]$ in its Fig. 2; ms, ptw: panel aspect with $A$, $B$ at the known places).

References (`gref.py`): finite differences, central for the diffusion, central for the drift where the cell Peclet
number is below 1.9 and one-sided *in the direction of the drift* otherwise (the monotone choice for the backward
operator; the only choice in the $x$-direction of udw, which has no diffusion), zero normal derivative on the box,
Dirichlet cells inside $A$, $B$; nonsymmetric sparse direct solve. For ptw the backward equation $\partial_tq+\mathcal L_tq=0$
is stepped explicitly backward over one period on the grid and the periodic solution found by GMRES on the period
map $g\mapsto q(0)$ given $q(T)=g$ (9 iterations to $10^{-8}$); $q$ is stored at the paper's ten phases.

| system | grids | successive-grid difference (mean / max) | reference used |
|---|---|---|---|
| udw | $0.01,\ 0.005,\ 0.0025$ | $2.0\cdot10^{-3}$ then $1.0\cdot10^{-3}$ / $0.03$ (first order: upwind transport) | Richardson $2q_{0.005}-q_{0.01}$ on the big box (agrees with $2q_{0.0025}-q_{0.005}$ to $1.8\cdot10^{-4}$) |
| ms | $0.01,\ 0.005,\ 0.0025$ | $1.0\cdot10^{-3}$ then $1.4\cdot10^{-4}$ / $7\cdot10^{-4}$ (second order) | $0.0025$ |
| ptw | $0.02,\ 0.01$ | $5.4\cdot10^{-4}$ / $5\cdot10^{-3}$ (second order; $0.005$ running) | $0.01$ |

**Box sensitivity** (same scheme, bigger box, compared on the paper's box): udw $3.8\cdot10^{-3}$ mean, $0.06$ max,
concentrated in the corners $x=\pm2$, $v=\mp4$ where $|b|\approx30$ points inward and the no-flux condition is
artificial; $[-3,3]\times[-6,6]$ against $[-2.5,2.5]\times[-5,5]$ differ by $7\cdot10^{-4}$, so the udw committor is
computed on the big box and reported on the paper's. ms: $2\cdot10^{-6}$ (all faces have inward drift). ptw:
$1.8\cdot10^{-4}$. So the paper's udw numbers depend on a box choice it does not state at the $4\cdot10^{-3}$ level;
the other two do not.

Symmetries used as checks: udw $q(x,v)=1-q(-x,-v)$; ms $q(u,v)=1-q(-u,v)$; ptw $q(t+T/2,-x,y)=1-q(t,x,y)$ (the
per-phase errors repeat with period 5). In all three the paper's "$q=\tfrac12$ level" metric is exactly $0.5$ for any
solution that respects the symmetry (every linear solve does, to $10^{-4}$); it measures the asymmetry of a network's
error, not its size.

## 1. The absorbing layer: where the one-step chain is not the diffusion

First linear solves (B-splines, quadrature, uniform points and weights, $C=0.1$) gave a floor that no $n$, $h$,
ridge or log-distance construction moved: ms $1.3$-$1.4\cdot10^{-2}$ at $n=64,128$ and $h=10^{-3}..10^{-5}$, udw
$2.0\cdot10^{-2}$ at $n=96$ on the big box. The error maps are smooth, basin-wide and antisymmetric (ms: DMIS more
extreme than the reference by $\pm0.03$ around the wells; udw: lobes of $\pm0.05$ next to the sets along the flow).

`gcheck.py` evaluates the one-step residual $\mathbb E_\xi r/h$ (Gauss-Hermite, $h=10^{-3}$) of the *reference* and of
the DMIS solution on the same 40k uniform points (ms, $n=128$ solution):

| distance to the nearest set | points | mean $(\mathbb E r/h)^2$, reference | DMIS solution |
|---|---|---|---|
| $[0,0.1)$ | 354 | $8.0\cdot10^{-2}$ | $2.7\cdot10^{-3}$ |
| $[0.1,0.3)$ | 2012 | $3.9\cdot10^{-8}$ | $3.5\cdot10^{-4}$ |
| $[0.3,0.6)$ | 5973 | $6.0\cdot10^{-7}$ | $2.1\cdot10^{-5}$ |
| $[0.6,1.0)$ | 10625 | $1.3\cdot10^{-4}$ | $1.3\cdot10^{-5}$ |
| $[1,2)$ | 20918 | $1.9\cdot10^{-5}$ | $2.1\cdot10^{-5}$ |
| all | 40000 | $7.5\cdot10^{-4}$ | $5.9\cdot10^{-5}$ |

Away from the sets the reference satisfies the one-step equation to $10^{-5}$ or better; within $0.1$ of a disc its
residual is $10^3$ times larger, and that 1% of the points carries 94% of its loss. At $h=10^{-4}$ the near-disc
residual of the reference *grows* ($0.15$): it is the $O(\sqrt h)$ layer of width $\sim\sigma\sqrt h$ around an
absorbing set in which the Euler chain, which absorbs only at step ends, has a different committor from the
diffusion (the exit-problem order). The least squares then buys a 30x smaller residual in that layer by distorting the
smooth solution over the whole basin. On the overdamped systems this was invisible because $q\approx0$ on both
sides of $\partial A$ in a deep well; here the wells are shallow ($D=0.05$ against a quasi-potential barrier of $0.25$
on ms) and $q$ rises steeply right outside the disc, and on udw the sets are large and $q$ is $O(1)$ next to them.

Two remedies, both in `glin.py` / `gnn.py`:

* **layer exclusion** (`--dcut d`): points closer than $d$ to $A$ or $B$ carry no equation;
* **Brownian-bridge absorption** (`--bridge 1`): the one-step kernel absorbs during the step with the half-space
  probability $p=\exp(-2\,d(x)\,d(\tilde x)/(v_nh))$, $v_n=n^\top\sigma\sigma^\top n$ the noise variance across the
  boundary ($n$ the outward normal), i.e. $r=z\big[(1-p_A)(1-p_B)(q(\tilde x)+C)+p_AC+p_B(1+C)\big]-(q(x)+C)$. For udw,
  $v_n=2n_v^2$ vanishes at the tips of the ellipses ($v=0$), where absorption is by transport only, as it should.

Effect on the linear solve ($n=64$ ms / $n=96$ udw, $h=10^{-3}$, mean error on the paper's box):

| system | plain | dcut 0.03 | dcut 0.05 | dcut 0.1 | bridge | paper's best network |
|---|---|---|---|---|---|---|
| ms | $1.38\cdot10^{-2}$ | $1.75\cdot10^{-3}$ | $\mathbf{1.78\cdot10^{-3}}$ | (running) | $6.1\cdot10^{-3}$ | $2.4\cdot10^{-2}$ |
| udw | $2.05\cdot10^{-2}$ | | $1.19\cdot10^{-2}$ | $9.2\cdot10^{-2}$ (!) | $\mathbf{4.1\cdot10^{-3}}$ | $2.2\cdot10^{-2}$ |

On ms the exclusion of a band of 2-5 $\sigma\sqrt h$ is enough (the disc is tiny, the ansatz bridges the gap); the
half-space bridge formula is only a partial correction for a disc of radius $0.025$ at $\sigma\sqrt h=0.01$. On udw
the sets are large and the bridge formula is accurate, while the exclusion removes the only rows that pin the
solution near the sets and the ansatz runs away ($0.9$ max error at $d\ge0.1$). Both fixes are O(1) lines of code and
leave the loss unbiased elsewhere.

**Monte Carlo arbitration** (`gmc.py`: Euler paths of the continuous SDE, $h=5\cdot10^{-4}$, 4000 walkers per point,
all absorbed): at six points the FD reference and the corrected DMIS solutions agree with each other to $10^{-3}$
and with the Monte Carlo estimate within its $\pm0.005$-$0.007$ error bar (ms: $0.104\pm0.005$ / FD $0.111$ / DMIS $0.110$
at $(-0.5,0)$, $0.339\pm0.008$ / $0.344$ / $0.344$ at $(-0.3,0.5)$, $0.804\pm0.006$ / $0.796$ / $0.797$ at $(0.3,0)$; udw:
$0.151\pm0.006$ / $0.144$ / $0.145$ at $(-0.5,0)$, $0.780\pm0.007$ / $0.782$ / $0.782$ at $(0,1)$, $0.217\pm0.007$ / $0.218$ /
$0.218$ at $(0,-1)$). So the references are right and the $10^{-2}$ floors below were the one-step problem's.

## 2. Linear ansatz (quadrature solves, `glin.py`)

Mean error on the paper's box; $h=10^{-3}$ unless stated; uniform points and weights unless stated. The ridge of the
normal equations matters for the fine bases here (round 1 used $10^{-6}\,\mathrm{diag}$): the slowest mode of
$\mathcal L^2$ has a tiny eigenvalue on these shallow-well systems and a $10^{-6}$ Jacobi ridge displaces it by $10^{-2}$.

**Maier-Stein** (dcut 0.05 unless stated; paper: REACT-DBP $2.4\cdot10^{-2}$, REACT-VM $2.8\cdot10^{-2}$):

| $n$ | ridge | $h=10^{-3}$ | $h=10^{-4}$ | $h=10^{-5}$ | notes |
|---|---|---|---|---|---|
| 48 | $10^{-6}$ | $1.9\cdot10^{-3}$ | | | |
| 64 | $10^{-6}$ | $1.8\cdot10^{-3}$ | $2.2\cdot10^{-3}$ | $2.2\cdot10^{-3}$ | plain (no dcut): $1.38\cdot10^{-2}$, $1.40\cdot10^{-2}$, $1.30\cdot10^{-2}$; bridge $6.1\cdot10^{-3}$; dcut 0.03 $1.75\cdot10^{-3}$; dcut 0.1 $4.7\cdot10^{-3}$ |
| 96 | $10^{-6}$ | $4.7\cdot10^{-3}$ | | | |
| 128 | $10^{-6}$ | $1.08\cdot10^{-2}$ | $1.02\cdot10^{-2}$ | | the fine basis degrades under the $10^{-6}$ ridge (plain $1.29\cdot10^{-2}$) |
| 64 | $10^{-9}$ | $6.9\cdot10^{-4}$ | $8.3\cdot10^{-4}$ | | |
| 96 | $10^{-9}$ | $9.3\cdot10^{-4}$ | $8.1\cdot10^{-4}$ | | |
| 128 | $10^{-9}$ | $3.8\cdot10^{-4}$ | $3.2\cdot10^{-4}$ | $3.8\cdot10^{-4}$ | max error $3.7\cdot10^{-3}$; dcut 0.03: $3.1\cdot10^{-4}$; **bridge instead of dcut: $2.9\cdot10^{-4}$** (max $1.1\cdot10^{-3}$); plain: $1.27\cdot10^{-2}$ |

Monte Carlo solve ($n=64$, $K=16$ draws per point, dcut 0.05): with the additive control variate $3.6\cdot10^{-3}$,
without any control $0.27$ (unusable), as in round 1. The log-distance construction does not help ($7.4\cdot10^{-3}$
with dcut). Figure `figs/g_ms_lin_n128_h1e-3_dcut0.05_ridge1e-9.png`.

**Underdamped double well** (bridge unless stated; paper: REACT-DBP $3.9\cdot10^{-2}$, REACT-VM $2.2\cdot10^{-2}$):

| $n$ (cells $6/n$) | ridge | weight | $h=10^{-3}$ | $h=10^{-4}$ | notes |
|---|---|---|---|---|---|
| 64 | $10^{-6}$ | uniform | $8.4\cdot10^{-3}$ | | |
| 96 | $10^{-6}$ | uniform | $4.1\cdot10^{-3}$ | $1.0\cdot10^{-2}$ | plain (no bridge) $2.05\cdot10^{-2}$ / $2.15\cdot10^{-2}$; dcut 0.05 $1.19\cdot10^{-2}$, dcut $\ge0.1$ fails ($0.09$-$0.15$); $h=10^{-2}$ $1.5\cdot10^{-2}$; $n_q=32$ identical |
| 96 | $10^{-6}$ | $e^{-H/2}$ | $5.9\cdot10^{-3}$ | | |
| 128 | $10^{-6}$ | uniform | $8.2\cdot10^{-3}$ | | |
| 192 | $10^{-6}$ | uniform | $2.3\cdot10^{-2}$ | $7.7\cdot10^{-2}$ | the fine basis degrades |
| 96 | $10^{-9}$ | uniform | $7.5\cdot10^{-3}$ | $2.2\cdot10^{-2}$ | |
| 128 | $10^{-9}$ | uniform | $5.4\cdot10^{-3}$ | $1.3\cdot10^{-2}$ | plain (no bridge): $2.4\cdot10^{-2}$ |
| 128 | $10^{-9}$ | $e^{-H/2}$ | $2.75\cdot10^{-3}$ | $1.07\cdot10^{-2}$ | reactive-weighted $5.3\cdot10^{-3}$; $e^{-H/4}$ $2.4\cdot10^{-3}$, $e^{-H}$ $3.9\cdot10^{-3}$ |
| 192 | $10^{-9}$ | uniform | | $4.5\cdot10^{-3}$ | |
| 192 | $10^{-9}$ | $e^{-H/2}$ | $1.9\cdot10^{-3}$ | $\mathbf{3.8\cdot10^{-4}}$ | reactive-weighted $1.4\cdot10^{-3}$ / $4.7\cdot10^{-4}$; max error $0.17$ / $0.36$ at the tips |

Unlike ms, udw is not monotone in the ridge or in $h$: the transport direction has no smoothing, the fine
B-splines pick up oscillations that the one-step rows at small $h$ do not penalize (the mollification argument of
round 1), and a mild Boltzmann weight ($e^{-H/2}$, with $\rho=e^{-H}$) helps as on the triple-well. The remaining
error sits at the tips of the ellipses ($v=0$, where the bridge probability vanishes and absorption is by transport
only; max error $0.06$ there) and in two thin streaks along the flow from the tips
(`figs/g_udw_lin_n128_h1e-3_bridge_ridge1e-9.png`). The Monte Carlo solve fails on udw even with the control variate
($0.14$ at $K=16$, $0.25$ at $K=64$ with the bridge): open; the bridge factor is a steep function of $\xi$ near the
sets which the variate does not touch, but the failure without bridge ($0.14$) says the problem is elsewhere
(the 1-d noise makes the U-statistic rows nearly collinear along the transport direction).

**Periodically driven triple-well** (paper: REACT-DBP $1.5\cdot10^{-2}$, REACT-VM $1.2\cdot10^{-2}$; errors are the
mean over the 10 phases): $n=48$ in $x$, $n_t=12$ periodic B-splines in $t$, $96\times120\times24$ points,
$6^2$ Gauss-Hermite nodes, $h=10^{-3}$: **$5.2\cdot10^{-3}$** (per phase $4.5$-$6.2\cdot10^{-3}$, with the half-period
symmetry exact to the digits shown), 5 min. Here the layer exclusion *hurts* ($1.33\cdot10^{-2}$): the wells of
$V_{TW}/4$ at $D=0.05$ are deep ($U_{\rm eff}=5V_{TW}$), $q\approx0$ on both sides of $\partial A$ as on the overdamped
systems, so there is no layer problem to fix and the exclusion only removes the rows that pin the solution at the
tiny discs. Bridge $6.1\cdot10^{-3}$ ($5.8\cdot10^{-3}$ with ridge $10^{-9}$; no gain, same reason); ridge $10^{-9}$
$5.0\cdot10^{-3}$; $h=10^{-4}$ $5.1\cdot10^{-3}$; $n=64$, $n_t=16$, $128\times160\times32$ points, ridge $10^{-9}$:
$1.4\cdot10^{-3}$ (max $1.7\cdot10^{-2}$, 20 min; the same with dcut $9.9\cdot10^{-3}$); $n=48$, $n_t=24$ (twice the
time resolution, $96\times120\times48$ points), ridge $10^{-9}$: **$5.8\cdot10^{-4}$** (max $3.9\cdot10^{-2}$, 29 min). The
time resolution was the limit: the forcing period $1.8$ with $n_t=12$ gives a knot spacing of $0.15$. The error ($\pm0.02$, max $0.1$) sits in the
corners of the box where the rotating drift runs along the faces, i.e. it is the reflecting-box condition of the
chain against the zero-flux condition of the reference, not the physics; the paper's reported numbers depend on the
same unstated choice. Figures `figs/g_ptw_lin_n48_nt12_h1e-3_p*.png`.

## 3. Network ansatz (`gnn.py`)

Configuration of round 1 (paper's MLP, cv+mult, $h=10^{-3}$, batch $2^{14}$, Adam $10^{-3}$ with cosine decay, EMA,
float32), 20k steps for udw and ms, 40k for ptw (as the paper); time input $(\cos,\sin)(2\pi t/T)$ for ptw. Points:
uniform on the box (random phase for ptw); udw half uniform on $\{H<U_{cut}\}$, half $\propto e^{-H}$. Absorbing-layer
treatment as found in Section 1: dcut 0.05 (ms, additive ansatz), bridge (udw; and ms with the paper's ansatz,
since the exclusion makes $q\equiv0$ a near-minimizer of $d_A\psi^1/(d_A\psi^1+d_B\psi^2)$ when the band around $B$
carries no equation: the ms paper-ansatz run with dcut collapsed to mean error $0.35$), nothing for ptw (deep wells;
the exclusion costs a factor 2.5 in the linear solve).

### Main lines, three seeds (mean error on the paper's box; level = mean of $q$ on the reference $q=\tfrac12$ surface)

| system | ansatz | points | layer | mean err | level | min/run | paper REACT-DBP / REACT-VM |
|---|---|---|---|---|---|---|---|
| udw | lin | $U_{cut}=8$ | bridge | $3.86\cdot10^{-2}\pm0.22$ | $0.501$ | 11 | $3.9\cdot10^{-2}$ / $2.2\cdot10^{-2}$ |
| udw | lin | $U_{cut}=20$ | bridge | $2.79\cdot10^{-2}\pm0.08$ | $0.504$ | 14 | |
| udw | paper | $U_{cut}=8$ | bridge | $2.98\cdot10^{-2}\pm0.03$ | $0.499$ | 13 | |
| udw | paper | $U_{cut}=20$ | bridge | $2.44\cdot10^{-2}$ (1 seed) | $0.496$ | 17 | |
| udw | lin | $U_{cut}=20$, batch $2^{16}$ | bridge | $2.66\cdot10^{-2}$ (1 seed) | $0.502$ | 30 | |
| udw | lin | $U_{cut}=20$ | **dcut 0.05** | **$1.41\cdot10^{-2}\pm0.27$** | $0.501\pm0.004$ | 5 | the exclusion beats the bridge for the network (bridge factor adds loss variance 10-30 vs $10^{-2}$) |
| udw | lin | $U_{cut}=20$, half walkers | dcut 0.05 | $1.41\cdot10^{-2}$ (1 seed) | $0.506$ | 18 | dcut 0.03: $1.8\cdot10^{-2}$, dcut 0.1: $1.6\cdot10^{-2}$, dcut + bridge: $1.8\cdot10^{-2}$ |
| udw | lin | $U_{cut}=20$, 40k steps | dcut 0.05 | **$9.96\cdot10^{-3}$** (1 seed) | $0.503$ | 8 | 2.2x below the paper's best |
| ptw | lin | half walkers | none | $3.40\cdot10^{-3}$ (1 seed) | $0.497$ | 46 | bridge $3.9\cdot10^{-3}$, dcut $4.4\cdot10^{-3}$ |
| ms | lin | uniform | dcut 0.05 | $1.47\cdot10^{-2}\pm1.1$ | $0.500$ | 8 | $2.4\cdot10^{-2}$ ($0.498$) / $2.8\cdot10^{-2}$ ($0.511$) |
| ms | paper | uniform | bridge | $1.37\cdot10^{-2}\pm0.04$ | $0.499\pm0.005$ | 11 | |
| ptw | lin | uniform | none | $\mathbf{3.64\cdot10^{-3}\pm0.08}$ | $0.5005\pm0.0013$ | 20 | $1.5\cdot10^{-2}$ ($0.497$) / $1.2\cdot10^{-2}$ ($0.510$) |

(ms lin: seed 0 $1.62\cdot10^{-2}$, seeds 1-2 $1.39\cdot10^{-2}\pm0.05$. The $U_{cut}=8$ udw runs leave the part of the
paper's box with $H>8$, i.e. $|v|>4$ or $|x|>1.9$ at $v=0$, unsampled and the network free there; $U_{cut}=20$ covers it.)

**Driven triple-well**: 3-4x below the paper's best, with the symmetric level $0.5005$ (the paper's networks: $0.497$,
$0.510$). **Maier-Stein**: 1.7-2x below the paper, level within $0.005$. **Underdamped**: the one system where the
paper's REACT-VM ($2.2\cdot10^{-2}$) is better than our networks ($2.4$-$2.8\cdot10^{-2}$, at the level of its REACT-DBP),
while the linear solve of the same loss is at $4\cdot10^{-4}$.

### Why the networks stop where they stop

`gcheck.py` on the trained networks: the one-step residual away from the sets is $2$-$5\cdot10^{-4}$ on ms and
$3\cdot10^{-3}$-$1.7\cdot10^{-2}$ on udw, against $10^{-7}$-$10^{-5}$ for the linear solutions. The networks have not
minimized the loss; the error they carry is the slow mode of $\mathcal L^2$ (the basin level), along which the loss
is nearly flat: on ms a $10^{-6}$ Jacobi ridge displaces the linear solution by $10^{-2}$, and a residual of $10^{-4}$
costs $1.5\cdot10^{-2}$ in $q$. The error maps of the networks have exactly the shape of the uncorrected linear
solutions (basin-wide, antisymmetric), i.e. gradient descent with the stochastic loss resolves the fast modes and
leaves the slow one. On udw the loss variance per sample is $10^4$ times that of ms (noise $\sigma^2=2$ on $v$ against
$0.1$, and $O(1)$ curvature of $q$ near the sets), so the floor is higher there; the batch $2^{16}$ and the longer runs
move it slowly ($2.8\to2.7\cdot10^{-2}$).

### Variants (one seed; mean error)

| variant | udw (bridge, $U_{cut}=8$ unless stated) | ms (dcut 0.05) | ptw (none) |
|---|---|---|---|
| cv+mult, $h=10^{-3}$ (main) | $3.9\cdot10^{-2}$ (3 seeds) | $1.5\cdot10^{-2}$ (3 seeds) | $3.6\cdot10^{-3}$ (3 seeds) |
| cv | $3.6\cdot10^{-2}$ | $1.6\cdot10^{-2}$ | $3.7\cdot10^{-3}$ |
| mult | $4.0\cdot10^{-2}$ | $2.0\cdot10^{-2}$ | $2.4\cdot10^{-2}$ |
| none | $7.3\cdot10^{-2}$ | $2.7\cdot10^{-2}$ | $8.3\cdot10^{-2}$ |
| cv+mult, $h=10^{-4}$ | $0.27$ (diverged) | $1.9\cdot10^{-2}$ | $1.2\cdot10^{-2}$ |
| mult, $h=10^{-4}$ | $0.10$ | | |
| none, $h=10^{-4}$ | $0.19$ | | |
| window $K=10$ of $h=10^{-3}$, mult | $3.9\cdot10^{-2}$ ($U_{cut}=20$) | $1.7\cdot10^{-2}$ | |
| paper ansatz | $3.0\cdot10^{-2}$ (3 seeds); $2.4\cdot10^{-2}$ ($U_{cut}=20$) | $1.4\cdot10^{-2}$ (3 seeds, bridge) | $5.4\cdot10^{-3}\pm2.1$ (3 seeds) |
| 40k / 60k steps | $2.40\cdot10^{-2}$ ($U_{cut}=20$, 40k) | **$1.02\cdot10^{-2}$** (60k) | |
| batch $2^{16}$ | $2.66\cdot10^{-2}$ ($U_{cut}=20$) | | |
| lr $3\cdot10^{-4}$ | | $3.8\cdot10^{-2}$ | |
| bridge instead of dcut (lin ansatz) | | $1.64\cdot10^{-2}$ | (running) |
| Boltzmann weight $e^{-H/2}$ | $5.6\cdot10^{-2}$ | | |
| no layer treatment | $6.2\cdot10^{-2}$ | (dcut 0.05 vs plain: see Section 1) | $3.6\cdot10^{-3}$ (main) |
| dcut 0.05 instead of the bridge | **$1.46\cdot10^{-2}$** ($U_{cut}=8$; 3-seed $U_{cut}=20$ line below) | | (running) |
| 40k steps, $U_{cut}=8$, bridge | $3.5\cdot10^{-2}$ | | |
| points uniform on the whole (big) box | $0.13$ | | |
| points: half walkers under the controlled dynamics | **$2.20\cdot10^{-2}$** | $1.10\cdot10^{-2}$ | (running) |

The picture of round 1 holds on all three systems: without control the network does not converge; the additive
variate is the signal; $h=10^{-4}$ is worse than $10^{-3}$ (and diverges on udw with the bridge, whose factor is a
steep function of $\xi$ at the smaller step); the window does not help here (the floor is not noise but the slow
mode); a lower learning rate makes it worse (it is not an Adam-noise floor either). What helps on udw is covering
the evaluation box with points ($U_{cut}=20$), the paper's parameterization, more steps or a larger batch, each
by $10$-$20\%$, and half of the points from walkers under the controlled dynamics ($2.2\cdot10^{-2}$, the paper's
best). On ms the slow mode is descended slowly: $1.5\cdot10^{-2}$ at 20k steps, $1.0\cdot10^{-2}$ at 60k (loss
$1.4\cdot10^{-4}\to5\cdot10^{-5}$), and the walkers give $1.1\cdot10^{-2}$ at 20k.
