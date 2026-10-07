# Forecast intervals across $d$ — results log

Dated results and decisions, oldest first. The plan is in
[forecast_calibration.md](forecast_calibration.md). Scripts and tables are in
`experiments/forecast_calibration/`.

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
