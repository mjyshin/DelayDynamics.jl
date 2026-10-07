# Quasipotential dynamics from $z_t$ — summary

Living overview of the idea, the theory, and how each piece is estimated. Equations are
LaTeX (`$…$`, `$$…$$`), for VS Code's Markdown preview. The other two write-ups:

- [quasipotential_plan.md](quasipotential_plan.md): the forward plan (next stages, gates,
  risks);
- [quasipotential_log.md](quasipotential_log.md): dated results, decisions, and dropped ideas.

Scripts, result tables, and figures are in `experiments/quasipotential/`.

Last updated: 2026-10-07 (assessment of utility; priorities).

---

## 1. The idea in one paragraph

The embedding turns a time series into a path $z_t$ in phase space. A long path fills a
cloud. The aim is to explain the motion through the cloud with two parts we can interpret: a
**landscape** $U(z)$, whose valleys are where the system spends its time and which pulls the
system into them, and a **flux**, a circulation that carries the system around the cloud
without piling it up anywhere. A pure landscape cannot make a system loop (it only sinks into
a valley); the flux is what keeps the loop going. For seasonal data, a third part appears:
**seasonal transport**, the motion of the cloud itself as the season moves the landscape. All
of it is learned from $z_t$ alone, with Gaussian processes (GPs).

## 2. Notation

| Symbol | Meaning |
| --- | --- |
| $z \in \mathbb{R}^m$ | a point in phase space (one column of `emb.z`) |
| $\tilde z$ | the epidemic (noisy) rows of $z$; the other rows are the season clock |
| $\theta \in [0, 1)$ | phase of the season (fraction of the year) |
| $\Delta t$ | sampling step (one week for flu) |
| $\boldsymbol\mu(z)$ | forward drift: the average push per unit time |
| $\bar{\boldsymbol\mu}(z)$ | backward drift: the drift of the series played backwards |
| $\mathbf D(z)$ | diffusion matrix: size and direction of the random kicks; $d(z)$ when $\mathbf D = d\,\mathbf I$ |
| $\rho(z)$ | stationary density: how much time the system spends near $z$ (the cloud) |
| $U(z) = -\log\rho(z)$ | potential (landscape); defined up to an additive constant |
| $\mathbf J(z)$ | probability current: net flow of probability through $z$ |
| $\mathbf v = \mathbf J/\rho$ | flux velocity (the circulation) |
| $\mathbf g(z)$ | even drift: the part of the drift that does not change under time reversal |
| $\mathbf u(\theta)$ | seasonal transport: the velocity of the cloud's centre at phase $\theta$ |
| $\mathbf w(z)$ | circulation: the flux minus the transport |
| $\hat{\ }$ (hat) | an estimate from data |

## 3. The model

Treat the phase-space path as a stochastic differential equation: a deterministic push plus
random kicks,

$$
dz = \boldsymbol\mu(z)\,dt + \boldsymbol\sigma(z)\,dW, \qquad \mathbf D = \tfrac12\boldsymbol\sigma\boldsymbol\sigma^\top .
$$

**The cloud is the stationary density.** Many copies of the system spread out with density
$\rho$, which obeys the Fokker–Planck equation

$$
\frac{\partial\rho}{\partial t} = -\nabla\cdot\mathbf J, \qquad \mathbf J = \boldsymbol\mu\rho - \nabla\cdot(\mathbf D\rho).
$$

The cloud we see is stationary, $\partial\rho/\partial t = 0$, so $\nabla\cdot\mathbf J = 0$.
That does **not** mean $\mathbf J = 0$: probability can circulate forever without piling up,
like water in a whirlpool.

**The split.** Solve the definition of $\mathbf J$ for the drift:

$$
\boldsymbol\mu
= \underbrace{\mathbf D\nabla\log\rho}_{\text{landscape pull}}
+ \underbrace{\nabla\cdot\mathbf D}_{\text{noise-gradient drift}}
+ \underbrace{\mathbf J/\rho}_{\text{flux}} .
$$

With $U = -\log\rho$, the landscape pull is $-\mathbf D\nabla U$: downhill into the valleys of
$U$. This holds at any noise level (the potential–flux picture of Wang, Xu & Wang 2008).

- $\mathbf J = 0$ (detailed balance): a ball rolling in a noisy bowl. A movie of it looks the
  same played backwards.
- $\mathbf J \neq 0$: the system is out of equilibrium and has a preferred direction of
  travel. Played backwards, the movie looks wrong.

## 4. The key step: time reversal

Play a stationary diffusion backwards and you see another diffusion (Haussmann & Pardoux
1986). Its drift is

$$
\bar{\boldsymbol\mu} = -\boldsymbol\mu + 2\mathbf D\nabla\log\rho + 2\nabla\cdot\mathbf D .
$$

Take half the difference and half the sum of the two drifts:

$$
\mathbf v = \frac{\boldsymbol\mu - \bar{\boldsymbol\mu}}{2} = \frac{\mathbf J}{\rho}
\quad\text{(flux: flips sign when time is reversed)},
$$

$$
\mathbf g = \frac{\boldsymbol\mu + \bar{\boldsymbol\mu}}{2} = \mathbf D\nabla\log\rho + \nabla\cdot\mathbf D
\quad\text{(even drift: the same in both directions)}.
$$

So **the flux is the arrow of time in the data**, and the landscape is the part that does not
care about the direction of time. Both drifts can be learned from the series: one from the
series as recorded, one from the series reversed. No density estimate is needed.

## 5. How each piece is estimated

The only input is the series $z_1, \dots, z_n$ (`emb.z`).

### 5.1 Drift and diffusion: two GP fits

Regress each one-step change on the current point, with one GP per coordinate. This is the
package's phase delta propagator, `Propagator(z; prop_mode = DeltaMode(), Δt = 1)`. The GP
mean and the GP noise variance give

$$
\hat{\boldsymbol\mu}(z) \approx \frac{\mathbb E[z_{t+1} - z_t \mid z_t = z]}{\Delta t},
\qquad
\hat d(z) \approx \frac{\operatorname{Var}[z_{t+1} - z_t \mid z_t = z]}{2\Delta t}.
$$

The same fit on the reversed series gives $\hat{\bar{\boldsymbol\mu}}$. The noise model can be
constant (`Homoscedastic()`) or vary with $z$ (a heteroscedastic noise GP); choose per data set.

### 5.2 The chord correction

Data come every $\Delta t$, so the one-step change is a **chord** of the path, not its
tangent. On a curved path, the chord points slightly toward the inside of the curve. To
second order (Itô–Taylor),

$$
\frac{\mathbb E[z_{t+1} - z_t \mid z]}{\Delta t}
= \boldsymbol\mu + \frac{\Delta t}{2}\,(\boldsymbol\mu\cdot\nabla)\boldsymbol\mu + O(\Delta t^2).
$$

The extra term is half a step of acceleration along the path. It does not change sign under
time reversal, so if left in, it lands in the even drift $\mathbf g$ and looks like a pull
toward the centre of the curve, of size about $\delta/2$ of the speed, where $\delta$ is the
turn per step. So each fitted drift is corrected before the split:

$$
\boldsymbol\mu \approx \hat{\boldsymbol\mu} - \frac{\Delta t}{2}\,\mathbf{J}_{\hat{\boldsymbol\mu}}\,\hat{\boldsymbol\mu},
$$

with $\mathbf J_{\hat{\boldsymbol\mu}}$ the Jacobian of the GP mean (by automatic
differentiation), and the same for $\bar{\boldsymbol\mu}$. (Here $\mathbf J$ with a subscript
is a Jacobian matrix, not the current.)

### 5.3 The potential $U$: a GP observed through its gradient

When the noise is the same in every direction, $\mathbf D = d\,\mathbf I$, the even drift is

$$
\mathbf g = d\,\nabla\log\rho + \nabla d = d\,\nabla\log(d\rho).
$$

Divide by $d$, and what is left is a pure gradient:

$$
\nabla U_{\text{eff}} = -\frac{\mathbf g}{d}, \qquad U_{\text{eff}} = -\log(d\rho),
\qquad U = U_{\text{eff}} + \log d .
$$

This route needs the noise **level** $d$, never its slope $\nabla d$ (which is fragile to
estimate). At about 400 data points $z_i$ we form the observed slopes
$G_i = -\hat{\mathbf g}(z_i)/\hat d(z_i)$, and fit a GP to the scalar $U_{\text{eff}}$ using
only these slopes:

$$
U_{\text{eff}} \sim \mathcal{GP}(0, k), \qquad
G_i = \nabla U_{\text{eff}}(z_i) + \varepsilon_i, \qquad
\operatorname{Var}\varepsilon_i \propto 1/\hat d(z_i).
$$

Differentiation is linear, so the slopes are jointly Gaussian with $U_{\text{eff}}$, with
covariances $\operatorname{Cov}\big(\partial_a U(x), \partial_b U(y)\big) = \partial_{x_a}\partial_{y_b}k(x, y)$,
and the fit is exact GP regression (`gradgp.jl`, squared-exponential $k$, hyperparameters by
marginal likelihood). Intuitively, it integrates the slopes in every direction at once,
averages out noise, and ignores any part that is not a gradient. The slope noise is larger
where $\hat d$ is small (a drift error of size $\propto\sqrt{\hat d}$, divided by $\hat d$),
hence $\operatorname{Var}\varepsilon_i \propto 1/\hat d(z_i)$. Finally
$\hat U = \hat U_{\text{eff}} + \log\hat d$: the system spends less time where the noise is
strong, so $U$ is higher there.

**Why compute $U$?** The dynamics do not need it ($\mathbf v$ and $\mathbf g$ give the whole
drift). It is for reading: one map of valleys and ridges; differences that are densities,
$\rho(z_a)/\rho(z_b) = e^{-(U(z_a) - U(z_b))}$ (so "how atypical is this state?" becomes a
height); and a check, since the slopes must be a gradient (a large leftover curl warns of
model error).

### 5.4 Seasons: the clock, and seasonal transport

Feed the season as a clock: $\cos(2\pi\theta)$, delay-embedded and reduced by its own PCA to
two rows (one cos-like, one sin-like). The clock turns at a fixed speed with no noise, so the
method finds it as **pure flux**, a built-in check. The epidemic rows take the clock as an
input, so their drift depends on the phase of the season.

The cloud has no thickness along the clock, so $U$ exists only along the epidemic rows at
each phase: $U(\tilde z \mid \theta)$, with **its own zero at each phase** (heights can be
compared within a week, not between weeks).

Slice at a fixed phase. Because the landscape moves with the season, the flux is no longer
divergence-free within the slice, $\nabla\cdot\mathbf J = -\partial_\theta\rho$ (per unit
phase speed). Split it into the motion of the cloud and the rest:

$$
\mathbf v = \underbrace{\mathbf u(\theta)}_{\text{seasonal transport}} + \underbrace{\mathbf w}_{\text{circulation}},
\qquad \nabla\cdot(\rho\,\mathbf w) = 0 \ \text{within each slice}.
$$

The condition on $\mathbf w$ says that circulation only moves probability *around* within the
slice. Integrating it over the slice shows that its average is zero,
$\mathbb E[\mathbf w \mid \theta] = 0$. So the **mean flux in each week is pure transport**,
and it equals the velocity of the cloud's centre:

$$
\mathbf u(\theta) = \mathbb E[\mathbf v \mid \theta] = \frac{d}{dt}\,\mathbb E[\tilde z \mid \theta].
$$

This needs no extra fit: average $\hat{\mathbf v}$ over the data points of each week. The right-hand
side gives a data check (the week-to-week movement of the average $\tilde z$). A change in the
cloud's *shape* is counted as circulation here. (A finer split, $\mathbf v = \nabla\psi + \mathbf w$
with $\nabla\cdot(\rho\nabla\psi) = -\partial_\theta\rho$, also captures shape changes, but its
estimate proved unstable; see the log.)

So the epidemic drift has three readable parts, and their shares can be followed week by
week through the season:

$$
\boldsymbol\mu = \underbrace{\mathbf g}_{\text{landscape pull}} + \underbrace{\mathbf u(\theta)}_{\text{seasonal transport}} + \underbrace{\mathbf w}_{\text{circulation}} .
$$

## 6. What we know so far

Details and tables: [quasipotential_log.md](quasipotential_log.md).

- **The split works on test systems with a known answer** (a rotating linear SDE, a limit
  cycle, a seasonally forced SDE, a system with varying noise): flux, landscape pull, $U$,
  and seasonal transport are recovered, with errors of roughly 15–45% for ~20 loops of data.
- **Error budget.** At weekly sampling with flu-like data, noise from too few seasons
  dominates. Errors halve from ~10 to ~20 seasons; for ~13 flu seasons expect roughly
  20–35% in 2-D: good for pictures, rough as numbers.
- **Seasonality needs no special model.** The clock comes out as pure flux; the epidemic rows
  are as good as with hand-handled weeks.
- **Edges look flatter than they are.** Where data are sparse, the GP falls back to its prior,
  so walls of the landscape come out too low. Unusual seasons sit there.
- **Lorenz** (from $x(t)$ alone): 96–99.8% flux, robustly. Its first "landscape" was the chord
  artifact; with the chord correction and fine sampling, $\hat U$ has a sane scale. Two
  cautions for real data: delay coordinates carry memory (their noise is not exactly
  independent from step to step), and observation noise looks like landscape (its
  bounce-back is the same forwards and backwards).
- **Synthetic SIRS** (a seasonally forced epidemic model, observed as weekly log incidence
  plus the clock, 13 and 26 seasons). Stable across runs:
  - the epidemic drift is about **5–10% landscape pull, 35% seasonal transport, 55–60%
    circulation**;
  - through the season: the **pull** is largest in the trough and pre-season (up to ~45%
    around week 10), **transport** dominates onset and peak (weeks 15–35), **circulation**
    dominates the decline (weeks 38–50, ~70%);
  - **larger seasons sit higher on the landscape** (correlation ≈ +0.67 in every run): they
    are less typical than average for their weeks;
  - the clock is clean, and the delay coordinates show little memory (the 6-week window is
    short against the 52-week season);
  - within a week, $\hat U$ varies partly through the noise level ($\log\hat d$): the system
    spends less time where the noise is strong.

  Figure: `experiments/quasipotential/results/fig_sirs_s1_26.png`.

- **The user's SIRS simulation** (deterministic, driven by a smooth random shock on
  $\mathcal R_0(t)$, with measurement noise). Here the randomness is a *slow driver*, not
  white-noise kicks, which breaks the assumption behind $U$. What the method still finds,
  consistently: the epidemic drift is about **89% seasonal transport and 10% circulation,
  with no landscape pull**. The season carries the epidemic around its loop; nothing random
  needs to be pulled back. Two practical lessons:
  - with a 2-week window, **measurement noise fakes a landscape**: in the quiet trough
    weeks its back-and-forth looks the same in both time directions, so it reads as
    "pull" (88%!). A 6-week window averages it out;
  - measurement noise can **hide memory**: without it, the residuals of the slow driver are
    strongly correlated from week to week (0.79).

  Figures: `fig_sirs_user_d6.png` (the real picture), `fig_sirs_user_d2.png` (the artifact).

## 7. Practical rules so far

1. Use time reversal with the chord correction for the split; it needs no density estimate.
2. Feed the season as a delay-embedded clock; check that it comes out as pure flux.
3. Report seasonal transport as the mean flux of each week, $\mathbf u(\theta) = \mathbb E[\mathbf v\mid\theta]$.
4. Check the residuals for memory (lag-1 autocorrelation near 0; variance ratio near 1). If
   they show memory, report flux, transport and circulation, but not $U$.
5. Watch for measurement noise: it reads as landscape in quiet periods. Use a window long
   enough to average it out.

## 8. Interpretation: what the framework is, and what it is not

**The robust core is the time-reversal split, not the potential.** Splitting each fitted
drift into its time-odd part $\mathbf v$ (flux: the arrow of time) and its time-even part
$\mathbf g$ held up in every test, including a deterministic system with a smooth driver,
Lorenz, and incidence without the week. Seasonal transport $\mathbf u(\theta) = \mathbb E[\mathbf v\mid\theta]$
is robust and checkable against the data.

**The potential is the strong claim.** Reading $U = -\log\rho$ off the even drift uses
$\mathbf g = \mathbf D\nabla\log\rho + \nabla\cdot\mathbf D$, which needs three conditions:

1. the coordinates are Markov, with white-noise kicks (check: residual autocorrelation near 0,
   variance ratio near 1);
2. the sampling is fine enough for the path's curvature (or the chord correction is applied);
3. measurement noise is small compared with the true motion.

When these hold, the shape of $U$ is recovered (walls too flat at the edges). When they
fail, the diagnostics say so, and $U$ should not be reported.

**Where the randomness lives decides what can be read:**

| Source of randomness | Example | What the split shows |
| --- | --- | --- |
| white kicks | fast environmental shocks, demographic noise | a meaningful landscape (small for epidemics: 5–10% in synthetic SIRS) |
| slow driver | smooth shocks on $\mathcal R_0(t)$ (the user's simulation) | mostly transport and circulation; the landscape is invisible at first order |
| measurement noise | reporting noise | a fake landscape in quiet periods |

Real flu likely mixes all three, so the diagnostics are essential.

**Why a slow driver hides the landscape.** The seasonal cycle can be stable (deviations die
out), yet the even drift is about 0. With a smooth driver, the current position barely
predicts the next step; the deviation's *velocity* does. The restoring effect acts through
velocity, a second-order effect that a first-order drift $\boldsymbol\mu(z)$ cannot see. The
descriptive landscape $U(\tilde z\mid\theta) = -\log\rho(\tilde z\mid\theta)$ still exists; reaching it
needs a Markov state (add the velocity or the driver) or a time step longer than the driver's
memory.

**Without the week.** The flux still carries the season (the split, read by the true week,
barely changes), but the embedding holds only about half to two-thirds of the phase, and the
missing part acts as hidden memory. The method cannot then name "transport" by itself: the
season is part of one self-driven loop. Feeding the week is a choice about interpretation.

**Covariates and counterfactuals.** A known, deterministic covariate behaves like the clock
(pure flux of its own; conditional landscape $U(\tilde z\mid c)$; transport = how the cloud moves
as $c$ changes), so the split attributes a covariate's effect to a part of the motion. A random
external covariate (temperature) must be fed in, or it acts as hidden memory; counterfactuals
then simulate $\boldsymbol\mu(z, c)$ under another path of $c$, trustworthy only within the observed
range of $c$. A feedback covariate (mobility) is part of the state: "setting" it is an
intervention, which needs causal assumptions a fitted drift cannot supply. Counterfactual
simulation belongs to the forecasting model; the split interprets the same fitted drift.

**For epidemics, the quasipotential view is mostly a flux view.** In every epidemic test,
flux (transport plus circulation) is 90% or more of the motion. The most informative outputs:
the seasonal transport curve $\mathbf u(\theta)$; the circulation share by week (the epidemic's
own dynamics, dominant in the decline); the pull share (restoring, mainly in the trough); and
the atypicality of a season from $U$, only when the diagnostics pass.

## 9. Assessment and next

**What is worth keeping.** The flux / transport / circulation split is validated and cheap
(two extra propagator fits): a figure that says when and how strongly the season drives the
epidemic. The potential $U$ is fragile for epidemic data and is deprioritised.

**What it means for forecasting.** The most useful finding is a diagnostic: the one-step
residuals have **memory**. Over $k$ steps, the variance of the summed residuals is
$\operatorname{Var}\big(\sum_{j=1}^{k} r_{t+j}\big) = k\,\operatorname{Var}(r)\cdot\text{(variance ratio)}$, with a
variance ratio of 2.6 on the user's noise-free simulation (up to 5 on Lorenz), where
independent sampling assumes 1. So forecast intervals built from independent step noise are
too narrow at longer horizons, which likely explains the known Lorenz coverage gap. Next:
test correlated (for example AR(1)) residual sampling against independent sampling for
forecast coverage, on the user's simulation where the truth is known.

**Other propagators.** The split needs a one-step mean in some state space: the phase value
propagator gives it directly, $(\hat f(z) - z)/\Delta t$; the data propagators (the forecasting
default) give it through the implied phase drift (shift the window, append the predicted $y$,
re-encode).
