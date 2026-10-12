# Why is L^(s)(d) rough in d? Structure, saved-output numbers, and experiment plan

Branch `investigate/d-sensitivity`, 2026-10-12. Question and pointers: `notes/d_sensitivity.md`.
Tags: **[V]** verified (code read or number computed here), **[C]** conjecture.
Scripts for §2 (pure python3 / one short Julia file, read-only): session scratchpad `dsens/`.
They only read the saved CSVs and the data CSV. Rerun them from the snippets in §2 if needed.

## 1. Structure of the map d ↦ L^(s)(d)

L^(s)(d) = mean over origins w ∈ W_s and h = 1..4 of WIS(F̂_{d,w,h}, y_{w+h}). F̂ is the
Monte Carlo forecast of a model that is fit **once per season** on the seasons before s
(`flu-fr_valid.ipynb` cell 30; old script line 101). Every origin of a season uses the same fit.
d is an integer, so "continuity" means: consecutive d give nearly the same forecaster.

Steps that are continuous in the data (given d):
- Transform and z-score of y: `encoding/fit.jl:782` (`_fit_std`). [V]
- Delay embedding: `encoding/fit.jl:786`. Training size n = N − d + 1 (`fit.jl:773`): each step
  in d drops one early pair. [V]
- Final z-score of the phase coordinates `std_phase`: `encoding/fit.jl:808`. It puts PC2 (a small
  variance direction) at unit scale. This interacts only with the GP start value l = 1. [V]
- extend_phase prepends z-scored u_t: `propagation/fit.jl:252,258`. [V]
- GP posterior for fixed hyperparameters θ: smooth in inputs and θ. [V, standard]
- WIS for fixed quantiles: piecewise linear, continuous (`evaluation/wis.jl:10–17`). [V]

Steps that are discontinuous or non-smooth:
- PCA component count: pratio threshold (`encoding/fit.jl:295`, `332–340`), floor to
  min_components = 2 (`fit.jl:305–317`). [V] On this data the count is constant: pratio = 0.9
  selects 1 component for d ≤ 7 and 2 for d ≥ 8; the floor makes it 2 for every d = 2..15
  (training sets of 2011, 2017, 2024 all agree). [V, `dsens/pcs.jl`] So PCA never adds a
  dimension in this range. The user's mental model ("a new phase dimension appears") does not
  apply to PCA. [V]
- PCA eigenvector swaps: λ₂/λ₃ ≥ 9.8 for all d ≥ 3. No swap between kept and dropped PCs. [V]
- Eigenvector sign and order: exact symmetries of a stationary ARD kernel when every
  lengthscale starts at the same value (L-BFGS is equivariant under axis permutation and
  sign). They cannot change the fit. [V, argument] Only a swap between a kept and a dropped
  vector, or a rotation inside a near-degenerate subspace, matters. [V, argument]
- DMaps: bandwidth ϵ* and intrinsic dimension by `argmax` over a grid (`DiffusionMaps/fit.jl:353–356`),
  k-NN size ⌈√n⌉ (`fit.jl:406`), eigen order `sortperm` (`fit.jl:162`), sign fix by `argmax |·|`
  (`fit.jl:9–12`); component count from a preliminary PCA (`encoding/fit.jl:323–327`). [V]
- UMAP/PaCMAP: random initialisation and pair sampling; discrete k-NN graph. [V]
- GP hyperparameters: one L-BFGS start θ₀ = (σ = 1, l = 1, ϵ = 0.1) (`HeteroscedasticGPs/single/fit.jl:3,52–61,77–90`;
  optimizer `core.jl:86–89`). The arg-max of a non-convex evidence jumps when two basins
  exchange order or a basin boundary crosses θ₀. [V code; C that it happens here]
- Stop rule g_tol = 4e-5·√n (`core.jl:107`, `single/fit.jl:69`): a discrete iteration count. Small effect. [V code]
- Jitter escalation ×10 on Cholesky failure (`core.jl:191–211`): a discrete restart. [V code; C here]
- ImprovedMLHGP chains three fits: signal, noise GP on |studentized residual|, refit
  (`single/fit.jl:284–318`). A change in the first fit moves the noise targets. [V code]
- JointMode fits two GPs (delta, value) (`propagation/fit.jl:266–275`); Mixture picks one per
  step at random (`propagation/predict.jl:455`). Random, but smooth in expectation. [V]
- Selection d* = argmin_d L (comparisons cells 28–29). Discontinuous by construction. [V]

Amplifiers (continuous but with a large Lipschitz constant):
- Recursive rollout over h = 4 steps. [V code]
- Small training sets: 2011-12 trains on one season (n ≈ 52 − d). [V, `pcs.jl`]
- One fit per season: a fit change moves all origins of the season together. [V]
- Absolute WIS weights peak weeks. [V]

## 2. Numbers from the saved outputs (no new fits)

Data: 19 run families in `output/flu-fr/valid/short/data/serial/`. 12 seasons (start years
2011–2018, 2022–2025), 135 origins, d = 2..15. "old" = old script (one value per origin,
3 aggregators, n_traj 5k/10k/20k). "new" = per-horizon files (generating script not found). [V]
Roughness = relative total variation TV = Σ_d |ΔL| / mean_d L, median over seasons;
rms1 = rms of ΔL / mean L.

| quantity | PCA | DMaps | UMAP | PaCMAP |
| --- | --- | --- | --- | --- |
| TV (new, h 1–4) | 0.62 | 0.72 | 0.81 | 0.81 |
| rms1 (new, h 1–4) | 0.081 | 0.077 | 0.093 | 0.081 |
| TV at h = 1 / h = 4 | 0.59 / 0.67 | 0.58 / 0.81 | 0.67 / 1.01 | 0.66 / 1.04 |
| corr(ΔL) h = 1 vs h = 4 | 0.61 | 0.75 | 0.83 | – |
| corr(ΔL) old vs new run | 0.98 | 0.98 | 0.67 | 0.92 |
| TV over d ≥ 3 only | 0.49 | 0.61 | 0.64 | 0.62 |
| share of TV from the 2→3 step | 0.20 | 0.20 | 0.19 | 0.22 |

Findings:
1. **Monte Carlo noise is negligible.** [V] Same fit, n_traj 10k vs 20k: rel. rms difference
   0.17–0.30 % (PCA, DMaps, all aggregators); corr(ΔL) = 1.000; d* identical in 12/12
   (PCA) and 11–12/12 (DMaps). Step size rms1 is about 8 %: 30× the MC floor.
   The 5k runs differ more at isolated cells (DMaps 2011 d = 15: +44 %; PCA 2013 d = 12: −5 %).
   The 5k runs have only MomentMatching, so they were probably separate runs. [C: a
   separate fit that landed elsewhere, or a code change between runs]
2. **The aggregator does not matter.** [V] Mixture vs MomentMatching on the same fit:
   corr(ΔL) = 1.000 (PCA), 0.999 (DMaps); vs Wasserstein 0.994. The roughness is fixed
   before sampling, by the embedding and the GP fit.
3. **The roughness is deterministic.** [V] Old vs new code: corr(ΔL) = 0.98 for PCA and DMaps.
   UMAP is 0.67: its random embedding adds its own roughness.
4. **It is reducer-specific, not season-specific.** [V] corr(ΔL) between reducers is 0.20–0.57.
   If week mix or scoring caused the jumps, all reducers would share them.
5. **Most of it is already there at h = 1.** [V] TV(h = 1) is 65–88 % of TV(h = 4). Rollout
   adds some (UMAP/PaCMAP most), but it is not the main source.
6. **Not a peak-week artefact.** [V] The 3 weeks with the highest WIS carry 49–50 % of L and
   49–59 % of var(ΔL): proportional, not concentrated. Without them the rest of the season is
   as rough (TV 0.75–0.93). Weighting each week equally (WIS / its across-d mean) does not
   smooth L (TV 0.77–0.93); mean log WIS has TV 0.70–0.93. [V on these proxies; a true
   log-scale WIS needs the samples, see E5]
7. **Steps are coherent across weeks.** [V] 40–47 % of consecutive-d steps have a paired
   |t| > 2 across the season's origins (≈ 5 % expected under pure noise). [C: errors are
   autocorrelated in epidemic weeks, so t is inflated; the direction still says the whole
   season's forecasts move together, as a refit would do]
8. **Small training sets are the roughest.** [V] PCA rms of 2nd differences (d ≥ 3): 2011 0.27,
   2013 0.18, 2014 0.15; seasons from 2015 on 0.02–0.10. DMaps/UMAP show the same order.
9. **PCA d = 2 vs d ≥ 3 is real but a minor part.** [V] 2024-25: L·1e4 = 78 at d = 2 vs
   118–136 at d ≥ 3 (old run: 82 vs 123–141), as the earlier answer said. Over all seasons
   the 2→3 step is 20 % of TV. At d = 2 the two PCs are a lossless rotation of (u_t, u_{t−1});
   at d ≥ 3 they are level and window slope, and u_t − u_{t−1} is lost. [V]
10. **Raw delay coordinates (no reducer)** are as rough as PCA (2011: TV 1.93 vs 2.14; 2012:
    0.82 vs 0.44). [V, only 2 seasons] The reducer is not needed for roughness.
11. Variance of log L over (season, d): season 79–94 %, d main effect ≤ 1 %, interaction
    6–19 %. [V] d* jumps between 2 and 15 for PCA. [V]
12. `dt-4` files (meaning not checked) are smoother: TV 0.43–0.51. [V number; C meaning]

Reading: the jumps come from the fit, once per season and per d. MC noise, aggregation,
week weighting and the PCA component count are ruled out. The open candidates are
(a) the hyperparameter optimizer (basin switch from one fixed start; chained ImprovedMLHGP fits),
(b) a steep but continuous dependence of the fit on z when the training set is small, and
(c) for DMaps/UMAP/PaCMAP, the discrete or random embedding steps. [C]

## 3. Targeted local experiments (ranked)

Common set-up: one Julia process, `BLAS.set_num_threads(1)`, no src/ changes. Use the
production config (log transform, extend_phase, JointMode, Mixture, Matern52, ImprovedMLHGP,
week covariate) and the loop of `flu-fr_valid.ipynb` cell 30. Primary case: **season 2014,
PCA, d ∈ {4, 5, 6, 7}** (largest d ≥ 3 jump of a deterministic reducer: d = 5→6, −42 % of L;
4 training seasons, n ≈ 200, fast fits). Second case: **2013, PCA, d ∈ {7, 8, 9, 10}**
(8→9, −37 %). n_traj = 1000 (MC rms < 1 % by finding 1). All origins of the season (≈ 11).
Runtimes assume ≈ 5–15 s per JointMode ImprovedMLHGP fit at n ≈ 200 and < 2 s per season of
forecasts (from `season_gp_summary.md` §7), plus 2–3 min of compilation once. [C]

**E0. Reproduce and log (prerequisite).** Fit d = 4..7 for 2014. Log for each GP (delta and value;
signal and noise): σ, the 4 lengthscales, ϵ, lml, and whether jitter δ > 1e-9 was used.
Compute L(d) per horizon. Pass: L(d) within 3 % of the saved new-run values and the 5→6 drop
present. Fail: stop and find the data or code difference first. ~5 min.

**E1. Optimizer basins (rank 1).** Hypothesis: θ̂(d) switches basin between d = 5 and 6.
Procedure: per d, 8 fits with `θ_init` drawn log-uniform (l ∈ [0.3, 3], σ ∈ [0.5, 2],
ϵ ∈ [0.03, 0.3]; fixed seeds), plus one warm start θ_init = θ̂(d − 1) (continuation). Record
lml, θ̂ and L(d) for each fit. Confirm: two or more optima with Δlml > 2, θ̂ jumps at 5→6
with the default start, and the best-lml or the continuation path gives |ΔL| ≤ 10 % at 5→6.
Refute: all starts reach the same θ̂ (lengthscales within 5 %) and the jump stays.
Note: `θ_init` is shared by all GPs of a `Dynamics` call; report per GP. ~15–20 min.

**E2. Frozen hyperparameters (rank 2): embedding alone.** Hypothesis: with θ fixed, L(d) is
smooth; so the roughness lives in θ̂(d). The PCA input dimension is 4 for every d ≥ 3 (verified
count), so θ transfers across d. Procedure: use `prop_mode = DeltaMode()`, `noise = Homoscedastic()`
(one GP, one θ). Control: free fit at d = 4..7; check that the 5→6 jump is still present.
Test: θ_init = θ̂(5), `iterations = 0`, at d = 4..7. Also repeat with θ̂(6). Confirm: frozen
|ΔL| ≤ 1/3 of free |ΔL|. Refute: frozen is as rough, so the cause is z geometry and n
(go to E4). ~5 min.

**E3. Rollout at identical fits (rank 3).** Hypothesis: compounding adds only a minor part
(finding 5). Procedure: reuse the E0 fits. Per d and h, compare (i) the recursive forecast and
(ii) a "teacher-forced" forecast that feeds the true history into each step, so only the
one-step model at the true state is scored. Confirm compounding: (ii) is smooth in d while (i)
is rough. Expected from finding 5: both rough. ~3 min, no new fits.

**E4. Training size (rank 4).** Hypothesis: the fit is steep in z when n is small (finding 8).
Procedure: season 2024 (n ≈ 570, smooth for d ≥ 3: rms2 0.02). Refit at d = 3..7 on (i) all prior
seasons and (ii) the last 4 prior seasons only. Confirm: (ii) rms2 rises to ≥ 0.10, like 2013–14.
Refute: (ii) stays near 0.02. ~10 min (the full-data fits are slower).

**E5. Scoring (rank 5).** Hypothesis: a log-scale score is not smoother (finding 6 says no).
Procedure: from the E0 samples, compute WIS on log y and the relative WIS; no new fits.
Confirm absolute weighting as a cause only if log-WIS TV drops by more than half. ~1 min.

**E6. DMaps discrete steps (rank 6).** Hypothesis: the DMaps jumps (2013 d = 5→6, +51 %;
2011 d = 8→9, −93 %) line up with a change in ϵ*, the grid index, the k-NN size, or which
eigenvectors are kept. Procedure: encoder only (seconds per d). Log ϵ*, d_int, k, λ₁..λ₄ and the
kept indices for 2013 d = 4..7. Then refit with ϵ fixed at its d = 5 value (via `kwargs`) at
d = 5, 6 (2 fits). Confirm: the jump vanishes with ϵ fixed. ~5 min.

**E7. Embedding randomness (rank 7).** Hypothesis: UMAP/PaCMAP add seed noise (old vs new
corr 0.67/0.92). Procedure: UMAP, 2013, d ∈ {5, 6, 7}, 3 seeds each. Report the seed spread of L
against the d-step. ~15 min (UMAP fits and transforms are slow). Monte Carlo seeds for the GP
rollout need no run: finding 1 rules them out.

Decision rule: run E0–E2 first (≈ 30 min). If E1 or E2 confirms, the fix belongs in the GP
fit (multi-start, continuation in d, or hyperparameter priors); try it on 2013 as a holdout.
If both refute, run E4 and E6 next.
