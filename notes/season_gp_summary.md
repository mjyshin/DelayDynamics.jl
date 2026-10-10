# Forecast confidence across d — summary of findings (2026-10-10)

Branch `feature/season-gp`. Details, configs and every number: `notes/season_gp_log.md`.
Scripts and results: `experiments/season_gp/`. Proposal and GP review:
`notes/season_gp.md`, `notes/season_gp_review.md`.

## 1. The question

On real flu data (French national ED data, expanding-window TSCV, 4-week-ahead WIS), the
best delay dimension d jumps from season to season. Larger d gives cleaner phase
coordinates z, but the forecasts become overconfident. Goal: forecasts that are not so
sensitive to d. The extra uncertainty must come from the training data, fit one step
at a time, with nothing tuned on the horizon h and no separate calibration set.

## 2. Setup used in all experiments

- Data: Oscour, age `all`, region `National`; seasons 2019-20 to 2021-22 removed and the
  rest spliced. Origins: epidemic period, `season_week_start − 1` to `season_week_end − 1`.
  2024-25 (three co-circulating subtypes) is reported separately.
- Model: GP data propagator on `Δ log y`, inputs `[log y_t; PCA(90%) of the window; week]`
  (extend_phase on). Homoscedastic noise, delta mode, unless stated. 10 validation seasons,
  114 origins, 300 trajectories, d ∈ {2, 4, 6, 8, 12}.
- "Spread ratio" = realized error / forecast spread. 1 is calibrated; above 1 is
  overconfident.

## 3. Solid findings

1. **The real error does not depend on d; only the model's confidence does.** The
   4-week error is about 0.6 (log scale) at every d. The model's 4-week spread falls
   from 0.45 (d = 2) to 0.35 (d = 12). Spread ratio at h = 4: 1.32 at d = 2, 1.70–1.90 at d ≥ 4.
2. **Most of the variation in L(d) is between seasons, not between d.** The sd of log L is
   0.40 between seasons and 0.10 between d. The chosen d* is mostly selection noise.
3. **One-step forecasts are only slightly overconfident** (ratio 1.13–1.23), about equally at
   every d. The gap opens as steps are chained.
4. **The errors come in streaks during epidemics.** Held-out one-step errors in epidemic
   weeks: lag-1 correlation about 0.46 at d ≥ 6, then negative at lags 3–4 (about −0.3 to −0.5).
   Training residuals show the same pattern once quiet weeks are excluded (lag 1 about 0.35).
   Quiet weeks show no memory.
5. **Giving the kicks memory fixes h = 4 at large d.** AR(1) kicks with ϕ ≈ 0.6–0.7 on the
   whole kick bring the h = 4 ratio to 0.96 (d = 6) and 1.04 (d = 12). WIS improves by 1–2%.
   This used `c = 1`, which the training residuals over all weeks do not support. The
   oscillating correlation shape is also not AR(1). **Beyond h = 4 it is too wide** (ratio
   0.45–0.82 at h = 8–12; WIS at h = 12 up to 7× worse), so persistent AR(1) memory is wrong.
6. **The model under-predicts on the approach to each season's peak** (h = 1: +0.09 to +0.14;
   h = 4: +0.26 to +0.44), and this is visible in training too. See §5 for why this is
   mostly a selection effect.

## 4. Ruled out

| Idea | Result |
| --- | --- |
| Time-indexed deviation `k_f + σ_g² k_g·k_t` (M2) and `f + η(t)` (M1) | `σ_g` grows with seasons as expected, but `g` shifts the forecast confidently instead of widening it. WIS 1–12% worse; more d-sensitive. On SIRS with a slow driver it passes at h = 4 but is too wide at h = 1–2. |
| Leakage through overlapping windows | Training block-left-out residuals match the model's variance (ratio 0.98–1.04). |
| Recalibrating one-step noise from block residuals | h = 1 and h = 4 barely change. |
| Heteroscedastic noise (ImprovedMLHGP) | On the log scale the noise is nearly flat (3–8% lower at peaks). No effect. |
| Linear mean term; rational-quadratic kernel | Evidence switches both off (σ_lin ≈ 0, α → ∞). No effect. |
| Week covariate flattens the peak | Removing it makes the bias and the streaks worse; cos/sin ≈ raw week. |
| Student-t process | Rejected on theory: a global per-step scale cannot create persistence. |

## 5. Interpretation

Similar states lead to different futures: from the same z, seasons turn at different
times (the paths cross). The GP mean is the average over those futures, which is the
correct expectation given z, and its one-step spread is about right. Aligning errors to
each season's realized peak selects the seasons that kept growing, so the average
looks too low there. That is the "peak bias", and it is mostly a selection effect.

What the model lacks is that **each season stays on its branch**. A late-turning season is
late every week. The rollout draws independent noise each week, as if the season could
switch branches every week. This explains the streaks (positive before the turn,
negative after), the narrow multi-step fan, and why AR(1) memory helps. A longer window
does not reveal the branch any better. It only makes the model more sure of itself.

## 6. Open and next

- **AR(2) process noise in epidemic weeks only** (process plus measurement split), fit on
  one-step training residuals, tested out to h = 12. AR(2) can produce the
  positive-then-negative correlation of a timing shift.
- Not tested yet: Lorenz.

## 7. Phase-space RNN against the package GP

A GRU on the GP's inputs `[log y; z; week]`, with delta and value heads mixed as in
JointMode, and iterations set by early stopping on the last training season only.

| arm | L (h = 1..4, ×1e4) at d = 2 / 6 / 12 | h = 4 spread ratio at d = 2 / 6 / 12 |
| --- | --- | --- |
| Package GP (JointMode, defaults) | 34.9 / 36.2 / 36.6 | 1.06 / 1.90 / 1.87 |
| RNN | 51.0 / 53.2 / 59.8 | 1.54 / 1.87 / 1.88 |

- **The package GP is the best arm** at every d, and it is calibrated at d = 2. At d ≥ 6 it is
  overconfident, about 2× at h = 8–12. That is the problem this branch set out to fix.
- **The RNN is 40–60% worse** in WIS, no better calibrated, and the most sensitive to d.
  Across hidden sizes and seeds, L ranges from 47.8 to 60.4. Without early stopping it
  overfits badly.
- Speed: the GP fits in about 7 s per season, the RNN in about 21 s. Forecasting takes
  about 1.6 s for both.
