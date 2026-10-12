# d-sensitivity experiment log

Plan and readings: `notes/d_sensitivity_plan.md` §3. Code: `experiments/d_sensitivity/`.
Results: `experiments/d_sensitivity/results/` (CSV; the `.jls` fits are not committed, `e0.jl` remakes them).
L values are ×1e-4 unless stated. "5→6" means the step from d = 5 to d = 6.

## 2026-10-12

### Set-up

- Config: production pipeline of `flu-fr_valid.ipynb` cell 30 on the current package API.
  y = [log incidence; raw season week] (notebook `delay_week = false` → week is `identity`),
  `delay = 1`, `PCAReducer(pratio = 0.9)`, `DataSpace(propagate = 1, extend_phase = true)`,
  JointMode, ImprovedMLHGP, Matérn 5/2, Mixture, Float32, h = 4. One fit per season on all
  earlier seasons. Data: `Oscour_data_fixed.csv` (equal to `Oscour_data_20260401.csv` for
  seasons before 2024 except number format). N = 1000 trajectories.
- GP inputs (P = 4): z-scored u, PC1, PC2, week. PCA keeps 1 component, the floor makes it 2.
- One Julia process, BLAS threads = 1, Zygote. A fit takes about 1 s, a season of
  forecasts about 1.6 s (after 25 s of compilation).
- Internal code (experiment only, no src/ change): `replay` reruns `HGP.optimize_loss` to
  read iterations, convergence and jitter; `fit_imlhgp`/`rebuild` copy
  `fit(AbstractImprovedMLHGP)` so each GP gets its own starts or frozen θ.

### E0 — reproduce (e0.jl)

| case | d | L | saved L | diff |
| --- | --- | --- | --- | --- |
| 2014 | 4 / 5 / 6 / 7 | 36.7 / 30.1 / 19.4 / 16.4 | 36.5 / 29.9 / 19.4 / 16.5 | ≤ 0.9 % |
| 2013 | 7 / 8 / 9 / 10 | 21.4 / 20.4 / 13.6 / 13.7 | 21.6 / 19.6 / 13.9 / 14.0 | −2.2 … +4.1 % |

- Pass for 2014. 2013 d = 8 is 4.1 % off (h = 4 cell); the 8→9 drop is present (−33 % vs −29 %).
- Per-horizon values also match (`e0_L_*.csv`).
- All 16 sub-fits per case converged (LBFGS, 16–99 iterations). Jitter stayed at 1e-9.
- 2014: delta signal l = (0.92, 39, 2.5, 0.26) at d = 5; PC1 is irrelevant (l 11–39).
  The noise GPs are flat (σ ≈ 1e-4, homoscedastic) for d ≤ 5. At d = 6 the delta noise GP
  becomes week-dependent (σ 0.016, l_week 0.19); ϵ range 0.103–0.150.
- 2013: PC2 is off in the delta GP (l 220–550). The value signal GP turns PC2 off at 8→9
  (l 7.6 → 340), l_week 0.6 → 1.6, and its noise range widens to 0.055–0.42.

### E1 — multi-start and warm start (e1.jl)

- 8 shared log-uniform starts, a per-GP best-lml selection over 9 starts, and a warm-start
  path (each GP starts at the warm θ̂(d − 1)).
- Signal GPs are unimodal: lml spread over 9 starts ≤ 0.6 (one case 3.0). Only the PC1
  lengthscale wanders (flat direction).
- Noise GPs are multimodal: lml spread 1–5 nats; the default start is 0.6–4.6 below the best.
  Basins: flat, week-dependent, and near-interpolating (l ≈ 0.01). The best-lml noise basin
  interpolates and lifts the final signal lml from ~60 to ~135.
- 2014 5→6: default −36 %, best −30 %, warm −34 %. Start spread at one d: about ±10 %.
- 2013 8→9: default −33 %, best −6 %, warm −34 %. Start spread at d = 8: 13.7–21.4 (as large
  as the jump).
- Verdict: multiple optima exist (noise GP), but the plan's confirm reading fails for 2014.
  Basin choice is not the main cause. In 2013 the start choice alone moves L as much as d does.

### E2 — frozen hyperparameters (e2.jl, e2b.jl, e2c.jl)

| arm | 2014 L(4..7) | 5→6 | 2013 L(7..10) | 8→9 |
| --- | --- | --- | --- | --- |
| A free (Delta, Homosc.) | 36.8 30.5 22.9 24.1 | −25 % | 17.7 18.2 18.4 18.2 | +1 % |
| A frozen θ̂(5)/θ̂(8) | 36.9 30.5 23.3 21.7 | −23 % | 17.2 18.2 19.0 19.7 | +4 % |
| B free (production) | 36.7 30.1 19.4 16.4 | −36 % | 21.4 20.4 13.6 13.7 | −33 % |
| B frozen θ̂(5)/θ̂(8) | 36.8 30.1 21.3 18.1 | −29 % | 18.4 20.4 21.9 23.1 | +7 % |
| B frozen θ̂(6)/θ̂(9) | 35.3 28.2 19.4 16.8 | −31 % | 12.1 12.8 13.6 14.1 | +6 % |
| B signal frozen, noise free | 36.8 30.1 20.7 16.5 | −31 % | 17.2 20.4 22.0 23.4 | +8 % |
| B noise frozen, signal free | 36.7 30.1 19.8 18.4 | −34 % | 20.9 20.4 14.0 14.1 | −31 % |

- 2014: refute. Frozen θ keeps 80–95 % of the jump. The cause is the inputs at fixed θ.
- 2013: confirm. Frozen θ makes L smooth (steps ≤ 8 %). The signal GP θ (value mode) carries
  the jump, not the noise GP (E2b).
- E2c (A frozen, one input switched off with l = 1e6):
  2014 PC2 off → 44.4 44.3 44.2 44.1 (flat, and 45 % worse at d = 6); PC1 off → no change.
  2013 PC1 off → 11.1 at every d (flat, and better than any d); PC2 off → no change (already off).
- So at fixed θ, all of the d-dependence enters through the active PCA coordinate.

### E3 — recursive vs teacher-forced (e3e5.jl)

- Teacher-forced (TF) score at (k, h): one-step forecast from the true history at k + h − 1.
- 2014 TF L: 18.2 16.6 12.2 11.3 (5→6 −26 %); recursive −36 %; h = 1 −26 %.
- 2013 TF L: 10.3 9.2 7.6 7.4 (8→9 −17 %); recursive −33 %.
- Verdict: both are rough, as expected. Compounding amplifies the step (×1.4–2) but does not
  make it.

### E5 — scoring (e3e5.jl)

- 2014: log-WIS 0.141 0.116 0.079 0.070 (5→6 −31 %); WIS/y 0.122 0.103 0.074 0.068 (−28 %).
- 2013: log-WIS 0.157 0.145 0.115 0.112 (8→9 −21 %); WIS/y 0.186 0.171 0.134 0.131 (−22 %).
- Verdict: refute. The step does not drop by half on a log or relative scale.

### Reading

- MC noise, aggregator, scoring scale and rollout are not the source (findings 1–6, E3, E5).
- The source is the one-step GP map from the PCA delay coordinates. Two routes:
  (1) at fixed θ, the active PCA coordinate (PC2 in 2014: window slope) changes meaning
  with d, and the forecast follows it (2014);
  (2) with θ refit per d, the ARD lengthscales on the PCA coordinates move sharply (a
  single, unimodal optimum that turns a coordinate on or off) (2013, n ≈ 150).
- Optimizer basins (noise GP) add start-dependent noise of about ±10 % (up to ±25 % in 2013),
  but continuation in d does not remove the jumps.
- Lead for a fix: make the GP input independent of d's arbitrary PCA basis (e.g. fixed
  physically defined coordinates such as u_t and a fixed-width slope), or regularize the ARD
  lengthscales (priors) so PCA coordinates cannot switch on and off between d. 2013 with PC1
  off is better than every d (11.1 vs 13.6–21.4).

## 2026-10-12 (later seasons, small d)

Question: why do later seasons jump at small d (2023, 2025 at d = 2→3)? Same config and rules
as above. Scripts: `h1.jl` (H1), `h3.jl` (H3), `e0.jl`, `e3e5.jl`. Fits take about 10 s at
n ≈ 520; one H3 case takes 15–22 min.

### Reproduction (e0.jl)

- 2023 d = 2..5: 27.7 / 19.9 / 20.5 / 19.6 against saved 27.5 / 19.8 / 20.4 / 19.4 (≤ 0.9 %).
- 2025 d = 2..5: 24.1 / 28.2 / 25.8 / 26.7 against saved 24.1 / 28.3 / 26.5 / 26.6 (≤ 2.7 %).
- Teacher-forced (e3e5.jl): 2023 2→3 is −28 % recursive but only −4 % teacher-forced, so
  the rollout makes this step. 2025 2→3 is +17 % recursive and +23 % teacher-forced.

### H1 — lossless vs PCA-2 (h1.jl)

| season | PCA-2 (production) | PCA, all d components | no reducer |
| --- | --- | --- | --- |
| 2023 | 27.7 19.9 20.5 19.6 (2→3 −28 %) | 27.7 23.9 26.0 25.2 (−14 %) | 40.9 20.8 20.8 19.5 |
| 2025 | 24.1 28.2 25.8 26.7 (+17 %) | 24.1 23.1 24.5 24.4 (−4 %) | 26.1 27.1 29.0 29.2 |

- With all d components, the step gets smaller: 2025 has no jump (−4 %), 2023 is half (−14 %).
- The value GP of the all-components fit keeps the d = 2 lengthscale pattern at d ≥ 3 (level
  and week effectively off: 2023 d = 3 l = 3.4/162/17/31/3.4). See H3: the effect is that
  regime, not lost information.
- "No reducer" at d = 2 has unrotated inputs (u_t, u_{t−1}) and is a different model
  (ARD is not rotation invariant).

### H3 — basins and continuation (h3.jl)

- Production lengthscales (value signal, inputs u/PC1/PC2/week):
  2023 d = 2: 3.7/198/20/3.8; d = 3: 4.1/6.0/10/0.61. 2025 d = 2: 3.5/170/21/3.6; d = 3: 4.5/5.4/13/0.62.
  At d = 2, the default fit turns off PC1 (the level) and almost turns off the week. At d ≥ 3
  both are on. The delta GP changes less (2025 d = 2 turns off u, l_u 39).
- At d = 2 the value signal GP has two basins: A (level off, week l ≈ 3.7), reached from the
  default start and 6–8 of 9 starts; B (level on, week l ≈ 0.7), reached from 1–2 starts.
  B has the higher evidence: +1.65 (2023), +4.79 (2025). At d = 3, all 9 starts reach B.
- L pinned to basin B at d = 2: 2023 23.2 (default 27.7); 2025 27.7 (default 24.1).
  With B at d = 2, 2→3 becomes 2023 23.2→19.9 (−14 %) and 2025 27.7→28.2 (+2 %).
- Continuation shows hysteresis:
  2023 up (from d = 2): 27.7 27.0 20.4 19.8; down (from d = 5): 23.2 19.9 20.4 19.6.
  2025 up: 24.1 22.4 26.7 26.5; down: 28.6 27.4 28.0 26.7.
  The jump moves to another d when the start changes.
- Noise GP basins: Δlml up to ±7, but pinned L changes are ≤ 2.5 (most ≤ 1).
- Verdict: H3 confirmed for both seasons. The small-d jump is a basin switch of the value
  GP between A and B. The default start finds the lower-evidence basin A at d = 2. The sign
  of the jump depends on which basin forecasts better in that season (A in 2025, B in 2023).

### Extra runs done before the scope cut (not analysed further)

- `h2.jl` (continuous window), 2022 (d = 4..8), and DMaps (`dm.jl`, `h3.jl … dmaps`) ran
  before the user dropped them. Results are in `results/h2_*`, `*_2022*`, `dm_*`, `h3_*_dmaps.csv`.
  Short notes: in the free fit, the value GP changes regime between window lengths 2 and 2.5,
  and after that L is smooth in the window length. DMaps reproduces (≤ 3.4 %). With the
  bandwidth fixed, the DMaps jumps stay. The DMaps jumps occur together with the same
  "week on, ψ1 off" lengthscale switch.

## 2026-10-12 — Log-lengthscale prior, 2025 PCA d = 2, value-signal GP (`prior.jl`, ~1 min)

Penalty Σ(log lᵢ)²/(2s²) on standardized inputs; starts 0 (default) and 1 (h3).
Lengthscales u/PC1/PC2/week and log evidence (data term):
- s = ∞: 3.51/170/20.6/3.58, 392.73 | 6.95/7.78/24.7/0.694, 397.52 (reproduces h3).
- s = 2: 3.50/7.15/18.5/3.23, 392.47 | 6.09/6.53/20.2/0.674, 397.38.
- s = 1: 3.18/4.34/13.9/2.72, 391.36 | 4.61/4.59/14.5/0.638, 396.18.
The prior stops the PC1 runoff and cuts iterations (34 → 16–21), but the two optima remain.
They differ mainly in the week lengthscale (~3 vs ~0.65), both plausible, ~5 nats apart. The
default start (all l = 1) does not reach the better one. A prior alone does not remove the switch.

## 2026-10-12 — Deterministic second start l = 0.3 (`starts.jl`, ~1 min, stopped after 2025)

2025 PCA d = 2, value-signal GP. Start l = 0.3 (all inputs) reaches the same optimum as l = 1:
lml 392.73 (no prior; l = 3.53/53.8/20.6/3.59) and 392.48 (s = 2). The better optimum (397.5)
needs a short week lengthscale relative to the others; a uniform start cannot target it.
Stop check triggered; 2023 not run. A stateless fix would need one-input-short starts
(~P + 1 fits per GP).

## 2026-10-12 — Week encoding vs. GP optima (`week.jl`, ~2 min)

2025 PCA d = 2, value-signal GP, 4 starts (default + 3 random), no prior. Log evidence by start:
- raw week: 392.73, 397.52, 392.73, 392.73. Two optima 4.8 nats apart; default misses the better one.
- cos, sin (undelayed): 412.68, 413.05 ×3. Spread 0.37 nats; similar lengthscales (cos off, sin 1.5).
- cos delay-embedded, not propagated: 412.39–412.57. Spread 0.18 nats; default within 0.2 of best.
Smooth periodic encodings raise the evidence by ~15 nats (same targets) and remove the distinct
second optimum. Some lengthscales still run off (88–560), so the prior remains useful. Forecast
effect and other d/seasons untested.

## 2026-10-12 — Prior × smooth week encoding: speed and uniqueness (`week.jl`, ~2 min)

Same GP; 4 starts; s = ∞ vs s = 2. Iterations / time (s) / log evidence spread across starts:
- cos, sin: s = ∞ 28–51 it, 2.3–4.3 s, spread 0.37 | s = 2 28–36 it, 2.3–3.6 s, spread 0.02.
- cos delayed: s = ∞ 30–40 it, 2.5–3.5 s, spread 0.18 | s = 2 26–34 it, 2.2–2.7 s, spread 0.05.
Default start: 28 → 36 it (cos, sin) and 31 → 34 it (cos delayed), so not faster. Mean over
starts falls by about 10–15%. With s = 2 all starts end at the same lengthscales (runoffs bounded
at 20–41); evidence cost 0.1–1.4 nats. Gain = a unique, reproducible optimum, not speed.

## 2026-10-12 — L(d) with delay-embedded cos week, 2025 PCA (`ld.jl`, ~2 min)

Package defaults, no prior, N = 1000. L×1e4 at d = 2..5: cos delayed 28.3 / 29.0 / 28.2 / 28.2
(steps ≤ 2.5%) vs raw week (E0) 24.1 / 28.2 / 25.8 / 26.7 (2→3 +17%). The curve is flat, but its
level sits near the raw d = 3 value: the raw d = 2 optimum that forecast best in 2025 is gone.
Mean over d: 28.4 vs 26.2 (+8%).
- 2023 (same script, `ld.jl 2023`): cos delayed 22.2 / 19.6 / 19.3 / 18.8 vs raw 27.7 / 19.9 / 20.5 / 19.6.
  2→3 step −12% (raw −28%); other steps ≤ 3%. Mean over d 20.0 vs 21.9 (−9%); best 18.8 vs 19.6.
  Across the two seasons: steadier in d, mean L about even (+8% in 2025, −9% in 2023).

## 2026-10-12 — Cluster run with cos/sin week (`cosweek_cluster.py`, saved outputs only)

User's cluster run, files `*cos_week-true*` (PCA, DMaps; d = 2..15; 12 seasons). Same origins and
horizons as the baseline; no identical cells. PCA 2023/2025 at d = 2..5 match the local
delayed-cos run within ~1–3% (2023: 22.0/19.9/19.3/18.7; 2025: 28.5/29.0/28.9/28.3).
Later seasons (2017+) mostly steadier: PCA max adjacent step 2023 35→10%, 2024 40→17%, 2025 16→9%
(2022 worse, 20→29%); DMaps 2023 45→16%, 2024 21→14%, 2025 13→9% (2016 worse, 19→39%).
Early seasons (2011–2014) are not steadier. Mean L over seasons and d: PCA 44.1→43.1, DMaps 44.6→43.1.
Best d still varies by season.

## 2026-10-12 — d-selection weights; prior on 2022 (`prior_L.jl`, ~3 min)

Selection from past seasons (saved runs, target seasons 2012+, mean L excl. 2024): with the cos/sin
week, PCA log weights pick d = 8/9 in 10 of 11 seasons (linear: 2–15) and score 35.0 vs 36.4
(linear) and 35.4 (equal). DMaps: log = linear. Raw week PCA: log 35.4 vs linear 34.6.
2022 PCA cos/sin, d = 6 → 7: default 26.8 → 32.1 (cluster 26.8 → 32.0); all 4 GPs refit with the
prior (s = 2): 28.1 → 32.6. The prior does not remove this jump and costs ~5% at d = 6.
- Selection criterion horizon (saved runs; changes of selected d over 11 targets; mean L h1–4 excl. 2024):
  PCA cos: h1 lin/log 3 changes (d → 2), L 36.1; h1–4 lin 8 / log 4 changes, L 36.4 / 35.0; h4 lin 7 / log 3
  changes (d → 8), L 35.9 / 35.4. PCA raw similar. DMaps: 1–4 changes for every criterion, L 36.5–38.0.
  Linear weights are the main source of PCA instability; the horizon mainly decides which d (h1 → 2, h4 → 8).
