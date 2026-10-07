# Forecast intervals across $d$ — results log

Dated results and decisions, oldest first. The plan is in
[forecast_calibration.md](forecast_calibration.md). Scripts and tables are in
`experiments/forecast_calibration/`.

## How to read the diagnostics

All errors are on the **log scale** (the model works with $\tilde y = \log y$), so an error of
0.1 means the forecast is about 10% off, whatever the incidence level.

**Coverage** (80%, by horizon $h$). The fraction of forecast origins where the observed
value $y_{t+h}$ falls inside the forecast's central 80% interval (the 10% and 90% sample
quantiles). Nominal: 0.80. Below it: intervals too narrow; above it: too wide. It is noisy
with ~100 origins (±0.04).

**Width** (80%, log scale). $\log u - \log l$ for the 80% interval $[l, u]$: how wide the forecast
is, in relative terms. It shows *how* the intervals change with $d$, independent of the truth.

**Spread ratio** (actual / forecast spread, by horizon). The standard deviation of the actual
log errors $\log y_{t+h} - \log\operatorname{median}(\hat y_{t+h})$ over all origins, divided
by the forecast's own standard deviation implied by its 80% interval,
$(\log u - \log l)/(2 \times 1.2816)$. 1: the forecast spread is right; above 1: too narrow (1.26
means the real errors are 26% larger than the forecast admits); below 1: too wide. Less noisy
than coverage, and it shows *how fast* the spread grows with the horizon compared with the
real errors.

**One-step residual** $r_t$. The quantity the next three diagnostics are computed from:

$$
r_t = \log y_{t+1} - \mathbb E\big[\log \hat y_{t+1} \mid y_{1:t}\big],
$$

the error of the model's one-week-ahead mean forecast (mean of 500 sampled trajectories), at
every week of the held-out seasons 20–24 (consecutive weeks, so it is a time series).

**Lag-1 autocorrelation** $\rho_1 = \operatorname{corr}(r_t, r_{t+1})$, over consecutive weeks.
*Why it matters:* the rollout samples each week's error independently, which is right only if
$\rho_1 \approx 0$. *Reading it:* positive means an error tends to persist into the next week (a
real shock with memory), so errors pile up and multi-week intervals must be wider than
independent sampling makes them. Negative means an error tends to reverse next week, the
signature of measurement noise (a noisy observation is followed by a correction). Values here:
−0.12 to −0.15 at small $d$ (mild measurement-noise bounce); +0.56 at $d = 12$ without
`extend_phase` (strong persistence).

**Variance ratio** $\kappa_k$. How the sum of $k$ consecutive one-step errors grows compared
with independent errors:

$$
\kappa_k = \frac{\operatorname{Var}(r_{t+1} + \dots + r_{t+k})}{k\,\operatorname{Var}(r)}
= 1 + \frac{2}{k}\sum_{j=1}^{k-1}(k - j)\,\rho_j .
$$

*Why it matters:* a $k$-week forecast error is built roughly from $k$ one-week errors.
Independent sampling assumes $\kappa_k = 1$. *Reading it:* $\kappa_k > 1$ means real errors
accumulate faster, so the $k$-week interval should be $\sqrt{\kappa_k}$ times wider; below 1,
errors partly cancel. It includes correlations at all lags up to $k - 1$, so it can exceed 1 even
when $\rho_1 < 0$ (memory at lags 2–3 hidden behind a measurement-noise bounce at lag 1). Values:
0.8 (slight cancellation) to 1.2 ($\approx$10% wider needed) with `extend_phase` on; 2.6 at $d = 12$
without it ($\approx$60% wider).

**Feedback gain** $g_d$. How much the next week's forecast moves when the latest observation
moves:

$$
g_d = \frac{\partial\,\mathbb E[\log\hat y_{t+1} \mid y_{1:t}]}{\partial \log y_t},
$$

computed by a central difference: multiply the latest observation $y_t$ by $e^{+0.05}$ and by
$e^{-0.05}$, recompute the mean one-step forecast each time with the same random numbers, and
divide the difference by $2 \times 0.05$. Averaged over the same weeks as $r_t$. *Why it matters:*
in a rollout, each sampled value becomes the "latest observation" for the next step, so $g_d$
says how much of a sampled shock carries into the next step. $g_d \approx 1$: a shock persists
(log incidence is persistent week to week); $g_d \ll 1$: the shock is mostly forgotten, sampled
noise does not accumulate, and the forecast fan stays narrow. Values: about 1 at every $d$ with
`extend_phase` on; down to 0.61 at $d = 12$ without it.

**`extend_phase` on/off.** On (the default): the GP input is $(y_t, z_t)$, the latest raw value
plus the reduced phase. Off: $z_t$ only.

## 2026-10-07 — Phase 0, batch A (`extend_phase` on)

Script `phase0.jl` (summary `phase0_summary.jl`); tables `results/phase0_ext_on.tsv`,
`results/phase0_summary_on.tsv`; figure `results/fig_phase0_on.png`.

Setup: the user's SIRS simulation (draft §2.5), 25 seasons with the first 10 discarded;
measurement noise as in the draft's Eq. (11) (sd 0.05 on $\log y$). The draft's pipeline:
`Dynamics(y, d; delay = 1, reduce_delay = PCAReducer(pratio = 0.9), transform = 1 => log,
prop_space = DataSpace(propagate = 1))`, with the raw week $w$ not delay-embedded and fed in the
future through `yt`; joint mode; Matérn 5/2. The draft's protocol (§2.4): 10 validation seasons
(15–24), each trained once on all earlier seasons; forecasts at each week of the epidemic
period, 4 weeks ahead, 1,000 trajectories (the draft uses 10,000). Epidemic period: weeks where
the noise-free incidence exceeds 0.0058, a threshold set so the periods last 10 weeks on
average (the real data's ~10 weeks). Warnings in the log are benign (the PCA floors 1
component to 2 at small $d$; alignment notices).

**By $d$ (mean over 10 seasons; widths are 80% intervals on the log scale):**

| $d$ | WIS (×10⁻⁴) | 80% coverage, h = 1…4 | 80% width, h = 1…4 | actual / forecast spread, h = 1…4 |
| --- | --- | --- | --- | --- |
| 2 | 8.86 | 0.78, 0.87, 0.87, 0.80 | 0.22, 0.40, 0.55, 0.67 | 1.03, 0.90, 0.93, 0.99 |
| 3 | 7.53 | 0.82, 0.86, 0.90, 0.89 | 0.21, 0.34, 0.49, 0.61 | 0.97, 0.91, 0.84, 0.86 |
| 4 | 7.05 | 0.80, 0.84, 0.81, 0.83 | 0.20, 0.30, 0.40, 0.51 | 0.97, 0.95, 0.93, 0.93 |
| 6 | 6.89 | 0.75, 0.79, 0.75, 0.66 | 0.20, 0.27, 0.33, 0.39 | 0.98, 1.04, 1.12, 1.20 |
| 8 | 6.99 | 0.73, 0.78, 0.72, 0.64 | 0.20, 0.28, 0.33, 0.38 | 0.99, 1.05, 1.14, 1.26 |
| 12 | 6.78 | 0.83, 0.79, 0.76, 0.64 | 0.20, 0.28, 0.34, 0.39 | 0.98, 1.03, 1.13, 1.26 |

("actual / forecast spread" = sd of the actual log-errors over the spread implied by the 80%
interval; above 1 means too narrow)

- **The narrowing is reproduced.** At $h = 4$ the width falls from 0.67 ($d = 2$) to 0.39
  ($d \ge 6$), and coverage from about 0.85 to 0.64. At $h = 1$ the width is the same for every
  $d$ (0.20–0.22).
- **One step ahead, every $d$ is calibrated** (actual / forecast spread ≈ 1.0). So the one-step
  noise level is right: **H3 (underestimated noise) is not the cause** here.
- **For $d \ge 6$ the gap grows with the horizon** (1.12–1.26 at $h = 3$–4): the forecast spread
  grows too slowly. Uncertainty does not propagate through the rollout — the signature of H1
  (sampled noise averaged away) or H2 (residual memory). Phase 1 separates the two.
- **Accuracy does not get worse with $d$ in this simulation; it improves** (WIS 8.86 → 6.8,
  flat from $d = 4$). The "less accurate" half of the real-data observation is not
  reproduced. In the simulation, a larger $d$ gives better point forecasts but too-narrow
  long-horizon intervals.
- **The selected $d$ drifts down without any non-stationarity.** Eq. (8) picks $d = 12$ after
  seasons 15–21, then 4, 4, 6 — like the draft's Fig. 5 — although the simulation is
  stationary. Width at $d = 12$ does not shrink as the training set grows (0.34–0.39 in every
  season), so it is not a tightening noise estimate. It comes from season-to-season variation:
  in a few seasons (21–23) large $d$ fails badly (80% coverage at $h = 3$–4 as low as 0.12 in
  season 23). With ~10 seasons, the selection is noisy. **Implication for the draft:** the drop
  of $\hat d_{>s}$ in Fig. 5 is not, by itself, evidence of non-stationarity.

**Per-season WIS (×10⁻⁴):**

| season | $d=2$ | 3 | 4 | 6 | 8 | 12 | best |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 15 | 6.37 | 6.60 | 7.07 | 7.09 | 6.68 | 5.61 | 12 |
| 16 | 7.08 | 6.04 | 5.53 | 4.97 | 4.85 | 4.56 | 12 |
| 17 | 6.33 | 5.58 | 5.13 | 4.35 | 4.12 | 4.24 | 8 |
| 18 | 18.25 | 13.57 | 12.62 | 11.97 | 11.52 | 11.38 | 12 |
| 19 | 7.32 | 6.29 | 5.44 | 4.93 | 4.89 | 4.72 | 12 |
| 20 | 6.97 | 6.35 | 6.69 | 6.69 | 6.95 | 7.18 | 3 |
| 21 | 12.39 | 9.75 | 8.18 | 8.40 | 9.22 | 8.73 | 4 |
| 22 | 7.46 | 6.40 | 6.20 | 7.30 | 7.96 | 7.87 | 4 |
| 23 | 4.95 | 6.55 | 7.78 | 8.92 | 9.08 | 8.89 | 2 |
| 24 | 10.68 | 8.05 | 6.25 | 5.04 | 5.35 | 5.39 | 6 |

## 2026-10-07 — Phase 1: H1 against H2

Script `phase1.jl`; table `results/phase1.tsv`. For each $d$ and `extend_phase` setting: one fit
on seasons before 20, then one-step forecasts (500 trajectories) at every week of seasons
20–24. Memory: lag-1 autocorrelation and $\kappa_4$ of the one-step residuals on the log
scale. Propagation: the feedback gain $g_d = \partial\,\mathbb E[\log\hat y_{t+1}]/\partial\log y_t$,
central difference ($e^{\pm 0.05}$) with common random numbers.

| $d$ | gain, on | gain, off | lag-1 acf, on | lag-1 acf, off | $\kappa_4$, on | $\kappa_4$, off |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 1.06 | 1.06 | −0.12 | −0.12 | 1.11 | 1.10 |
| 3 | 1.06 | 1.05 | −0.15 | −0.14 | 0.80 | 0.81 |
| 4 | 1.00 | 0.95 | −0.14 | −0.10 | 0.81 | 0.85 |
| 6 | 0.90 | 0.80 | −0.04 | +0.06 | 1.13 | 1.29 |
| 8 | 0.94 | 0.71 | −0.03 | +0.27 | 1.22 | 1.82 |
| 12 | 1.00 | 0.61 | −0.05 | +0.56 | 1.21 | 2.61 |

- **H1 is real, and `extend_phase` already prevents it.** Without the raw-$y$ channel, the
  gain falls with $d$ (1.06 → 0.61): the long window averages sampled shocks away. With the
  channel (the default), the gain stays near 1 at every $d$. So `extend_phase` does more than
  restore information: it keeps sampled noise propagating.
- **With `extend_phase` on, the remaining cause is memory (H2).** $\kappa_4$ rises from 0.8
  ($d = 3$–4) to 1.2 ($d \ge 6$), where Phase 0 found the spread growing too slowly.
- **The memory is masked at lag 1.** With `extend_phase` on, the lag-1 autocorrelation is
  slightly negative (measurement-noise bounce-back) while $\kappa_4 > 1$ (positive correlation at
  lags 2–3, the smooth driver's ~6.5-week memory). So an AR(1) residual model fitted at lag 1
  (F1) would get the wrong sign and narrow the intervals further. The residuals look like
  measurement noise (negative, lag 1) plus a persistent process part (positive, longer lags):
  an ARMA(1,1)-type structure. Better candidates: F2/F3 (calibrate the spread by horizon
  from the multi-step residual variance, $\kappa_h$), or F4 (separate the two noise types).
- **The memory explains only part of the Phase 0 gap.** $\kappa_4 = 1.21$ against a variance
  ratio of ~1.6 implied by the spread ratio 1.26 at $h = 4$. Part of the rest is probably the
  seasons themselves (a whole season's errors share the same driver $\eta$; Phase 0's season
  23 had coverage 0.12), which a one-season residual series understates.

## 2026-10-07 — Phase 0, batch B (`extend_phase` off)

Same as batch A with `DataSpace(propagate = 1, extend_phase = false)`. Tables
`results/phase0_ext_off.tsv`, `results/phase0_summary_off.tsv`; figure `results/fig_phase0_off.png`.

| $d$ | WIS ×10⁻⁴, on | off | 80% cov. $h = 4$, on | off | actual / forecast spread $h = 4$, on | off |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 8.86 | 8.87 | 0.80 | 0.81 | 0.99 | 0.99 |
| 3 | 7.53 | 7.52 | 0.89 | 0.90 | 0.86 | 0.86 |
| 4 | 7.05 | 7.02 | 0.83 | 0.82 | 0.93 | 0.93 |
| 6 | 6.89 | 6.86 | 0.66 | 0.69 | 1.20 | 1.20 |
| 8 | 6.99 | 7.12 | 0.64 | 0.57 | 1.26 | 1.42 |
| 12 | 6.78 | 7.67 | 0.64 | 0.58 | 1.26 | 1.57 |

- **Without `extend_phase`, the full real-data pattern appears:** at $d \ge 8$ the intervals
  are narrower and too narrow (spread ratio 1.42–1.57 at $h = 4$), **and** the WIS gets worse
  ($d = 12$: 7.67 against 6.86 at $d = 6$). This matches Phase 1: the gain falls to 0.61 and the
  memory grows ($\kappa_4 = 2.6$).
- **With `extend_phase` (the default), large $d$ keeps its accuracy** and the overconfidence is
  smaller (ratio 1.26). So `extend_phase` protects both accuracy and calibration at large $d$.
- Selection (Eq. 8) again drifts down (8 → 4–6), in a stationary simulation.
- For $d \le 4$ the two settings agree.

**Decision.** Keep `extend_phase` on. The remaining overconfidence at $d \ge 6$ (spread ratio
~1.2–1.26 at $h = 3$–4) is residual memory plus season-level error. Phase 2 first tests F2/F3:
calibrate the spread at each horizon from earlier seasons' multi-step errors.

## 2026-10-07 — Independent expert review (fresh agent)

A fresh applied/computational-mathematics agent reviewed the plan, the results, and the code
(read-only; quick checks only; its scripts are copied to `experiments/forecast_calibration/review/`).
Its findings below are its own, **not yet re-run by us**; the first recommended step re-checks them.

- **The cause is the multi-step impulse response (IRF), not the lag-1 gain.** IRF
  $=\partial\,\mathbb E[\log\hat y_{t+h}]/\partial\log y_t$ (common random numbers), `extend_phase`
  on, epidemic-period origins of seasons 20–24: $d = 2$: 1.47, 1.63, 1.60, 1.47 (shocks
  amplified); $d = 12$: 0.98, 0.93, 0.85, 0.74 (shocks decay). The forecast fan matches
  $\sigma_\epsilon\sqrt{\sum_j \mathrm{IRF}_j^2}$ (for example $0.078\sqrt{3.5} = 0.146$ at $d = 12$). So
  "`extend_phase` prevents H1" holds at lag 1 only. The lag-1 gain also depends on the set of
  origins (1.06 over all weeks; 1.47 at epidemic origins).
- **Without measurement noise, every $d$ is badly overconfident** (spread ratio 2.6–2.8 at
  $h = 4$). The actual error grows like $\approx h^{1.7}$: an integrated smooth driver (the
  $\mathcal R_0$ shock $\eta$), super-diffusive. **Small-$d$ calibration is an accident:** the model
  treats measurement noise as a change of trend and amplifies it (IRF > 1), which supplies the
  missing spread; at large $d$ it filters measurement noise correctly and the deficit shows.
- **H5 is real but small.** Confirmed in code (each step draws from the marginal, variance
  $\sigma_f^2 + \epsilon^2$: `step.jl:211`, `predict.jl:185-189, 455`, `HeteroscedasticGPs/single/predict.jl:20-31`,
  `single/types.jl:211-212`), but the share $\sigma_f^2/(\sigma_f^2+\epsilon^2)$ is 0.05–0.06 at every $d$
  (0.09–0.10 without measurement noise); fully correlated, it closes at most ~15% of the gap.
- **Ruled out:** delta/value mixture (between-model sd 0.005–0.009 vs $\epsilon \approx 0.08$); the noise GP
  off the data (it falls back to the mean of its targets, `single/fit.jl:94`); rollouts leaving
  the data ($\sigma_f$ the same at origin and step 3); Float32 (identical in Float64). PCA refit per
  season not tested (unlikely to matter).
- **Protocol power.** ~100 pooled origins ≈ 10 independent seasons. Season bootstrap, $h = 4$
  spread ratio at $d = 12$: 90% CI (0.95, 1.50) with `extend_phase` on (borderline), (1.16, 1.87)
  off (clear). Calibration at small $d$ depends on the measurement-noise level (0.05 vs the
  notebook's $0.05\cdot\operatorname{std}(\log y)$).
- **Fixes.** Multi-`Δt`: $h = 1$ about 2× too wide, no coherent $h$-step law — diagnostic only.
  Consistent function sampling: ≤ ~15% of the gap. Separating measurement from process noise
  *alone* worsens calibration (removes the accidental IRF > 1; the noise-free oracle still has
  ratio 2.6–2.8).
- **Recommended fix (4a): a persistent residual process carried as rollout state.**
  $y_{t+1} = f(x_t) + \epsilon(x_t)\,\xi_{t+1}$, $\xi$ an ARMA(1,1) (negative lag 1 from measurement
  noise, positive lags 2–3 from the driver) or local-linear-trend process, fitted on
  standardized LOO residuals (closed form; `_hat_diag` exists) with StateSpaceModels.jl; each
  trajectory carries $\xi_t$ from the filtered state at the origin. Any horizon; $O(1)$ per step.
  Risk: the GP absorbs part of the persistence; double counting through the IRF. Principled
  long-term version: a latent driver input (GP-SSM / latent force model).
- **Recommended next steps.** (1) Fix the protocol: 45 seasons, ≥ 30 validation, $d \in \{2, 12\}$,
  noise $\in \{0, 0.05, 0.075\}$, 300 trajectories, season bootstrap, $h$-step IRF. (2) Test 4a
  offline: predict $\operatorname{Var}_h = \sigma^2\sum_{i,j} g_{h-i}\,g_{h-j}\,\rho_{|i-j|}$ from the LOO-residual
  ACF and the IRF, compare with the actual sd at $h = 1..4$; if it closes the gap, a scripted
  rollout carrying $\xi$, then the Phase 0 protocol.

