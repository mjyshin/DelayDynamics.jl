# Forecast intervals across the delay dimension $d$ — context and plan

Status (2026-10-07): Phase 0 batch A done (log: [forecast_calibration_log.md](forecast_calibration_log.md)):
the narrowing is reproduced; one-step calibration is fine; the spread grows too slowly with
the horizon for $d \ge 6$. Phase 1 done: with `extend_phase` on, the cause is residual memory
(H2), masked at lag 1; `extend_phase` prevents H1. Batch B done: without `extend_phase` the full narrow-and-worse pattern appears at $d \ge 8$.
Next: Phase 2, revised order (H5 measurement, multi-`Δt`, consistent function sampling).
Branch `fix/forecast-calibration`.
Equations are LaTeX (`$…$`, `$$…$$`), for VS Code's Markdown preview.

## 1. The problem

In the forecasting pipeline (`Dynamics` with `DataSpace`, `prop_mode = JointMode()`), a larger
delay dimension $d$ gives **narrower** prediction intervals but **less accurate** forecasts.
Prequential (expanding-window) evaluation therefore picks a small $d$. That is a loss: a
longer window should filter measurement noise better. And the intervals should not shrink,
because the future of the signal is uncertain.

**Real-data symptom (draft paper, "Forecasting epidemics in a data-driven phase space via
delay embedding", Fig. 5 and Table 1).** On French ILI data, the selected $\hat d_{>s}$ is 7–15
for the early validation seasons, then drops to 2 (PCA) or 3–4 (DMaps, UMAP) from 2017–2018
onwards. If intervals narrow with $d$ (H1–H3), this drop may be partly a calibration effect:
as the training set grows, the noise estimate tightens (H3), and overconfidence at large $d$
costs more WIS. Phase 0 checks whether this alone reproduces the drop.

## 2. How a forecast is made now

Each rollout step (`simple_data_step!`, `src/dynamics/step.jl`):

1. draw $y'$ from the GP's predictive distribution at the current phase point $z_t$,
   **independently** of earlier steps (`_rand_single`, `src/propagation/predict.jl`);
2. write $y'$ into the delay window;
3. re-encode $z_{t+1}$ from the window (`predict_step!`), and repeat.

**With `extend_phase` (the default in `DataSpace`),** the GP input is not $z_t$ alone but
$x_t = (y_t, z_t)$: the latest raw $y$, standardized, on top of the reduced phase
(`extended_data_step!`, `src/dynamics/step.jl`). In a rollout, that $y_t$ is the latest
**sampled** value. `extend_phase` exists because the reduction (PCA to 90% variance) may drop
recent detail that predicts the next step; the raw $y_t$ puts it back.

The one-step model is

$$
y_{t+1} = f(x_t) + \varepsilon_{t+1}, \qquad \varepsilon_{t+1} \sim \mathcal N\big(0, \sigma^2(x_t)\big),
\qquad x_t = (y_t, z_t),
$$

with $f$ and $\sigma^2$ fitted by the heteroscedastic GP to one-step pairs $(x_t, y_{t+1})$.

## 3. Hypotheses: why the intervals shrink with $d$

**H1. The noise term mixes two kinds of noise, and $d$ decides how it behaves.** The fitted
$\varepsilon$ lumps together

- **measurement noise**: it should *not* change the future (the true state did not move);
- **process noise**: it *should* change the future (a real shock carries forward).

The rollout writes every sampled $\varepsilon$ into the window, as if it were real. How much it
then moves the next prediction is the **feedback gain**

$$
g_d = \frac{\partial\, \mathbb E[y_{t+1} \mid z_t]}{\partial y_t},
$$

taken through both channels: directly (the raw $y_t$ row of $x_t$) and through the encoder
($z_t$). With a short window, $y_t$ is a large part of $z_t$: $g_d$ is large, sampled shocks build
up, and the model behaves as if all noise were process noise. With a long window, PCA spreads
its weight over $d$ lags, so the encoder channel averages shocks away. The direct channel
remains, so whether shocks still propagate depends on how much the GP uses the raw $y_t$: its
ARD lengthscale on that row. **Refined H1:** as $d$ grows, $z_t$ alone predicts well in training,
the GP gives the raw-$y$ row a long lengthscale, the direct channel closes, and $g_d$ falls.
The model then behaves as if all noise were measurement noise, and the forecast fan stops
widening with the horizon.

**H2. Residual memory.** One-step errors are correlated in time. If $r_t$ are the one-step
residuals, the variance of their sum over $k$ steps is

$$
\operatorname{Var}\Big(\sum_{j=1}^{k} r_{t+j}\Big) = k\,\operatorname{Var}(r)\cdot \kappa_k,
\qquad \kappa_k = 1 + \frac{2}{k}\sum_{j=1}^{k-1} (k - j)\,\operatorname{corr}(r_t, r_{t+j}),
$$

and independent sampling assumes the variance ratio $\kappa_k = 1$. Measured in phase space
(quasipotential branch, `notes/quasipotential_log.md`): lag-1 autocorrelation up to 0.8, and
$\kappa_6$ of 2.6 on the user's noise-free SIRS simulation, up to 5 on Lorenz. In the user's
simulation without the clock, $\kappa$ **grew with $d$** (about 1.3 at $d = 6$, about 3.3 at
$d = 12$). Positive memory means an error made this week persists, so multi-step errors grow
faster than independent sampling assumes.

**H3. The noise is underestimated, more at large $d$.** Consecutive training inputs share
$d - 1$ values, so the training pairs are strongly correlated, and the GP overcounts its
information. More input dimensions also let it fit the training data more closely. Both make
$\hat\sigma^2$ too small. This is consistent with the known Lorenz coverage gap
(`docs/src/coupled_noise.md`, §4: held-out 90% coverage 0.86–0.88 against 0.991 by exact
LOO, "likely correlated residuals").

**H5. Uncertainty about the dynamics function is redrawn at every step.** Each rollout step
draws one value from the GP's *marginal* predictive distribution at the current point
(`_gp_sample`, `src/propagation/predict.jl`). That marginal holds both the noise variance and
the GP's posterior variance of the function $f$ (its uncertainty about the dynamics, which is
*epistemic*). The function error is the same every time a trajectory passes a region, so
along one trajectory it is strongly correlated; redrawing it independently at each step makes
it average out instead of accumulate. This treats "signal" uncertainty as noise. It predicts
the Phase 0 pattern: calibrated at one step (the marginal is right), too narrow later, and worse
at large $d$ (more input dimensions, sparser data, more function uncertainty). Fix in
principle: **consistent function sampling**, each trajectory follows one draw of $f$ (sample
the GP jointly along the trajectory, conditioning on earlier draws), the standard treatment in
GP state-space models.

**H4. Accuracy drops for a separate reason.** A GP with ~500 points in more input
dimensions has fewer near neighbours for each new point, and a longer window lags behind fast
changes.

Together: the model trusts itself more (H1–H3) exactly when it should trust itself less (H4).

## 4. Plan

Keep compute small: one Julia process, BLAS threads = 1. State the plan before each run.
Experiments in `experiments/forecast_calibration/`, with their own environment.

**Test data.** The user's SIRS simulation (`phase-predict/src/sirs/sirs copy.ipynb`; a copy
is `experiments/quasipotential/user_sirs.jl` on the quasipotential branch): a deterministic
ODE driven by a smooth shock on $\mathcal R_0(t)$, plus iid measurement noise on $\log y$. The
truth is known, and measurement noise and process noise can be switched separately. Then
Lorenz (the documented coverage gap).

### Phase 0 — reproduce, with the paper's protocol (draft §2.4)

Data: the user's SIRS simulation (draft §2.5). Measurement noise as in the draft's Eq. (11),
sd 0.05 on $\log y$ (the notebook uses $0.05\cdot\operatorname{std}(\log y)$; to confirm with
the user). Enough seasons for ~10 validation seasons after ≥ 5 training seasons.

Pipeline as in the draft: $\tilde y = \log y$; the epidemic week $w(t)$ as a raw, not
delay-embedded row (the draft; the notebook used $\cos(2\pi w/52)$); $\tau = 1$; PCA to 90%;
joint data propagator, mixed as a GMM; `extend_phase` with $\tilde z = [z, \tilde y]$ (`w` not in
the extension); Matérn 5/2.

Protocol (draft §2.4, Fig. 4): for each validation season $s$, train encoder and propagator
once on all earlier seasons; at each week of the season's **epidemic period** (proposed for
the simulation: weeks where the noise-free incidence exceeds 10% of that season's peak; to
confirm), forecast 4 weeks ahead (10,000 trajectories in the paper; fewer here, for compute,
stated in the results). Score: WIS with the 10–90%, 95%, and 98% intervals on the
back-transformed scale, averaged over the horizon. Selection as in Eq. (8): past-averaged
risk with weights $\alpha_{s'} = s' - 1$ normalised to mean 1 (on the simulation the seasons
are exchangeable, so the weights matter little; per-season scores are reported as well).

Grid: $d \in \{2, 3, 4, 6, 8, 12\}$, `extend_phase` on (the default) **and off**. Report for
each $d$ and horizon $h = 1, \dots, 4$: WIS, 50/80/95% coverage, and mean interval width; and
$\hat d_{>s}$ by season (does it drift down as the training set grows, as in the paper's
Fig. 5?). The `extend_phase` off case shows how much of the effect the direct channel already
absorbs. Gate: the narrow-and-worse pattern appears.

### Phase 1 — find the mechanism (each hypothesis measured separately)

1. **H3, one-step calibration:** coverage and PIT at horizon 1; fitted $\hat\sigma^2$ against the
   held-out one-step error variance; in-sample against held-out one-step error.
2. **H2, memory:** residual autocorrelation and $\kappa_k$ for $k = 1, \dots, 8$, by $d$.
3. **H1, noise propagation:** the feedback gain $g_d$ (AD or a small perturbation of the
   newest $y$), split into its direct and encoder channels; the fitted ARD lengthscale of the
   raw-$y$ row against $d$; and how fast the simulated spread grows with the horizon against
   how fast the actual error grows.
4. **H1, noise types:** rerun with measurement noise off, then with the $\mathcal R_0$ shock
   off. Which one drives the shrinkage?

### Phase 2 — candidate fixes, principled first (revised after Phases 0–1)

Phases 0–1 found: one-step intervals calibrated at every $d$; the spread grows too slowly with
the horizon for $d \ge 6$; with `extend_phase` on, the gain stays ≈ 1 (no H1) and the residual
memory is modest ($\kappa_4 \approx 1.2$), not enough to explain the gap (spread ratio 1.26 at
$h = 4$ needs a variance ratio of ~1.6). Order:

1. **Measure H5** (cheap): the share of function (posterior) variance in the one-step predictive
   variance, $\sigma_f^2 / (\sigma_f^2 + \sigma_\varepsilon^2)$, at forecast points, against $d$.
2. **The package's multi-`Δt`** (`Δt = [1, 2, 3, 4]`), in the Phase 0 protocol. Package-native, no
   new code. Note: with `Mixture`, each rollout step picks a lag $k$ at random and predicts the
   next value from the phase $k - 1$ steps back with the lag-$k$ GP; this widens every step,
   including the one-step forecast that is already calibrated.
3. **Consistent function sampling** (if H5 holds): each trajectory follows one draw of $f$.
   A principled package change.
4. ~~Direct multi-step forecasting~~ and ~~F3 (rescale by lag-$h$ fits)~~ are **dropped as fixes**:
   both need a fitted lag for every horizon ($\Delta t_{\max} \ge h$), so they cannot forecast
   beyond $\Delta t_{\max}$. The recursive scheme (multi-`Δt` included) reaches any horizon from a
   small, fixed set of lags; every fix must keep that. Direct lag-$h$ forecasts may still serve
   as a *diagnostic* (a calibrated reference for $h \le \Delta t_{\max}$), never as the forecaster.
5. **Last resort, post hoc:** horizon-wise recalibration from past seasons' errors (old F2).
   Data-specific; only if nothing structural works.
6. Separating measurement from process noise (old F4) remains the principled answer to the
   lag-1 bounce; needs a noise model, larger effort. Works inside the recursion (any horizon).

**Requirement for every fix:** it must work for any horizon with a fixed, small set of lags
(the recursive scheme's property).

### Phase 2 after the independent review (2026-10-07, log)

The review moved the diagnosis: the multi-step impulse response of sampled noise (not the
lag-1 gain) sets the fan; without measurement noise every $d$ is badly overconfident (an
integrated smooth driver); small-$d$ calibration is an accident; H5 is small (≤ ~15% of the
gap). New order:

1. **Stronger protocol** (re-checks the review): 45 seasons, ≥ 30 validation, $d \in \{2, 12\}$,
   measurement noise $\in \{0, 0.05, 0.075\}$, season-bootstrap intervals, $h$-step IRF.
2. **Persistent residual process as rollout state** (ARMA(1,1) or local linear trend on LOO
   residuals, StateSpaceModels.jl): first offline (predict $\operatorname{Var}_h$ from residual ACF and
   IRF), then a scripted rollout, then the Phase 0 protocol. Any horizon, $O(1)$ per step.
3. Consistent function sampling (exact sequential conditioning, AbstractGPs) only if the
   function-variance share exceeds ~0.2 without measurement noise.
4. Measurement/process noise separation only together with step 2.
5. Long term: a latent driver input (GP-SSM / latent force model).

### Phase 3 — package change

Only for a fix that wins in Phase 2. Its own review and a fresh independent sign-off; tests,
formatter, and docs build locally; `[skip ci]` on every pushed commit until 2026-11-05.

## 5. Related work in this repository

- Draft paper (Shin, Parag, Paireau & Cauchemez, "Forecasting epidemics in a data-driven
  phase space via delay embedding"): §2.4 (model selection protocol), §2.5 (simulation),
  Fig. 5 (selected $d$ by season), Discussion (forward and backward runs for imputation —
  the quasipotential branch has a backward propagator fit that could serve this).

- `docs/src/coupled_noise.md` §4: the Lorenz coverage gap and the correlated-residual
  hypothesis.
- Quasipotential branch (`feature/quasipotential`, `notes/quasipotential_log.md`): the memory
  diagnostics (lag-1 autocorrelation, $\kappa_k$) and where they were measured.
- Parked calibration-layer plan (2026-10-03): post-hoc PIT recalibration from nested CV.
- Window selection by GP evidence (branch `feature/select-d`): the evidence for $d$ equals a
  prequential score; tabled.

## References

- Kuleshov, Fenner & Ermon, "Accurate uncertainties for deep learning using calibrated
  regression", ICML (2018).
- Rumack, Tibshirani & Rosenfeld, "Recalibrating probabilistic forecasts of epidemics",
  PLoS Comput. Biol. (2022).
- Stark, "Delay embeddings for forced systems. I. Deterministic forcing", J. Nonlinear Sci.
  (1999).
