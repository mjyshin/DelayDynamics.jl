# Season random effect in the signal GP — proposal

Branch `feature/season-gp` (from `fix/forecast-calibration`). Context:
`notes/forecast_calibration.md` and `notes/forecast_calibration_log.md`.

## 1. Observation (real flu data, expanding-window TSCV)

The retrospective risk `L^(s)(d)` (4-week-ahead WIS, averaged over season `s`'s
epidemic period) varies mostly between seasons, not between `d`. The selected `d*`
does not settle as training seasons accumulate. 2024–25 (three co-circulating
(sub)types) is out of scope.

The user's expectation: after a few heterogeneous seasons, the model should raise
its *smooth-signal* uncertainty. The results do not show this.

## 2. Diagnosis (hypothesis, not yet measured)

1. With fixed hyperparameters, the GP posterior variance `σ_f²(z)` depends only on the
   input locations, not on the targets. Each added season can only shrink it.
2. Two seasons that pass through the same `z` and then move differently cannot both be
   fit by one `f(z)`. The fit sends this disagreement to the noise `ϵ(z)` (ImprovedMLHGP
   noise GP) or to a shorter lengthscale.
3. Noise is redrawn every step. At large `d` the window averages it away (impulse
   response ×0.74 at `d = 12`, log). So between-season variation has little effect on
   the forecast fan.

Consequence: no term in the model means "this season's curve differs from the others".

## 3. Proposal

Add a season random effect to the signal:

    y = f(z) + g_s(z) + ϵ(z) ξ,   f ~ GP(0, k_f),  g_s ~ GP(0, k_g) iid over seasons s

The signal GP keeps one kernel on the augmented input `(z, s)`:

    k((z, s), (z', s')) = k_f(z, z') + k_g(z, z') · [s = s']

(KernelFunctions: `k_f + k_g ⊗ WhiteKernel()` on the augmented input, or an
equivalent composition.) One Cholesky of the same `N × N` matrix; two extra
hyperparameters (`g` variance, `g` lengthscale). ImprovedMLHGP steps are unchanged;
residuals now come from the `f + g_s` mean, so between-season disagreement leaves `ϵ`.

Forecasting a new season: `g_new` starts at its prior variance; in-season weeks
condition it, so the fan starts wide and narrows.

### 3a. Requirement: no season labels (user, 2026-10-10)

The method must work for data without explicit seasons. It should capture variation of
the signal at or near `z` across repeat visits. Season labels are only a special case.
General form: index the deviation by time, not by label:

    k((z, t), (z', t')) = k_f(z, z') + k_g(z, z') · k_t(t, t')

`g(z, t)` drifts slowly in time; the `k_t` lengthscale is fit by evidence. A
block-diagonal `k_t` recovers the season model. In a forecast, `g` is extrapolated in
time, so its variance grows with time since the last data. If a region of `z` is
visited only once, `g` there is not identifiable and stays at its prior.

## 4. Known constraints

- About 10 seasons: the variance of `g` is estimated from ~10 independent draws.
  A simpler `g` (constant offset per season) or a prior on its scale may be more stable.
- The rollout currently redraws from the GP marginal at each step (H5). `g_new` must be
  drawn once per trajectory and kept, or it becomes independent noise again. This
  needs consistent function sampling along a trajectory.
- Unknown whether `fit`/`build_prior(k, θ)` accept a composite kernel with season as an
  extra input coordinate.
- Package rules: `CLAUDE.md`, `CONTRIBUTING.md`. NaN never crosses a submodule boundary.

## 5. Cheap diagnostic before any package change

With expanding-window fits, plot against the number of training seasons:
mean fitted `ϵ`, `σ_f` along each season's forecast trajectories, signal lengthscale.
Prediction if §2 holds: `ϵ` grows or stays flat, `σ_f` shrinks.
