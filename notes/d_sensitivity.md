# Why is the retrospective risk L(d) so noisy in d? — question and pointers

Branch `investigate/d-sensitivity` (from `feature/season-gp`). Started 2026-10-12.

## The question (user)

"Give me some reasons for this sensitivity to d. Within a season, you would expect the true
risk L(d) to vary rather continuously with d. Increasing d only smooths the phase
trajectories a bit more until a new phase dimension is introduced, and the smoothing for
that dimension starts. The GP is trained from the increasingly smooth z to y' (y future). I
don't see the reason for such noisy risk landscapes in each season."

Goal of the project: a forecaster that is stable with respect to d. First find *why* L(d)
is so sensitive to d, and *which part of the package* contributes most.

`L^(s)(d)`: mean over the epidemic-period forecast origins of season s of the WIS averaged
over horizons 1..4 (absolute scale, after back-transforming log incidence), for a model
trained on all seasons before s. The user's heatmaps (PCA, DMaps, UMAP; d = 2..15; seasons
2011–2025) show strong season-to-season variation and a ragged d-profile within seasons.

## An earlier answer (another assistant; treat as hypotheses, not facts)

1. PCA with pratio = 0.9 keeps 1 component for every d (floor of 2 applies): d = 2 is a lossless
   rotation of (y_t, y_{t−1}); d ≥ 3 becomes level + smoothed trend, losing the latest change.
   Claimed: PCA 2024 gives 7.8 at d = 2 against 11.8–13.6 at d = 3..15.
2. GP hyperparameter optimisation (ImprovedMLHGP, per-dimension lengthscales, single start
   at 1, L-BFGS) can land in different local optima as d changes.
3. WIS is absolute, so dominated by the 5–7 peak weeks; the GP acts like an analog method
   over ~10–15 past epidemics, and d changes which past seasons are "closest".
4. Errors compound over 4 recursive steps; near the peak a small first-step change decides
   whether a path turns over.
5. DMaps eigenvector order/sign swaps when eigenvalues are close; UMAP is stochastic.
   Claimed: Monte Carlo noise is ruled out (doubling trajectories moved per-week WIS ~0.5%).
Suggested probes: log fitted hyperparameters per d; multi-start or frozen hyperparameters;
fix n_components (e.g. 3); recompute risk with relative / log-scale WIS.

## Pointers

- Production configuration (user): National series ("region = all" in filenames means
  National), age "all", log transform, DataSpace(extend_phase = true), JointMode, Mixture
  aggregator, Matern52Kernel, week as a known covariate (cos in the old script), n_traj
  5–10k, h = 4, model trained once per season on the earlier seasons.
- Old run script: `~/Projects/pasteur/phase-predict/src/flu-fr/valid/flu-fr_valid-short_space-data.jl`
  (older package API). Newer runs (files with `n_samp`, columns `year, week, horizon, wis`)
  probably come from `~/Projects/pasteur/phase-predict/src/flu-fr/valid/flu-fr_valid.ipynb`.
- Saved runs: `~/Projects/pasteur/phase-predict/output/flu-fr/valid/short/data/serial/`
  (old: `..._n_traj-10000_prop_mode-JointMode_red_delay-<R>Reducer_..._transf-transf_log.csv`,
  per-origin WIS; new: `..._d-<d>_dt-1_n_samp-10000_reduce_delay-<R>Reducer_region-all.csv`,
  per-origin and horizon). Loading and heatmap code: `~/Projects/pasteur/phase-predict/src/comparisons.ipynb`
  cells 26–31 (`get_res`, `get_res_new`, `get_wis`, `get_wis_new`, `plot_model_sel*`).
- Data: `~/Projects/pasteur/datasets/influenza/2025/Oscour_data_fixed.csv` (age all, National),
  epidemic periods `epiperiods_national_fixed.csv`; loader `~/Projects/pasteur/phase-predict/src/flu-fr/extract_data.jl`.
- Package code: embedding/reducers `src/encoding/`, propagator fit/predict `src/propagation/`,
  GP fitting `src/HeteroscedasticGPs/` (`core.jl` optimizer, `single/fit.jl` ImprovedMLHGP).
- Earlier findings on this data: `notes/season_gp_summary.md` (one-step error is about flat in d;
  the model's spread shrinks with d; errors streak in epidemic weeks).
- Rules: `CLAUDE.md`, `CONTRIBUTING.md`; one Julia process, BLAS threads = 1; GP AD is
  reverse-mode (Zygote), never ForwardDiff; no src/ changes during the investigation;
  commits with `[skip ci]`.
- Compute: the full validation runs (d = 2..15, all seasons, 10k trajectories) were run on a
  cluster because they take long. Locally, analyse the saved outputs first; new runs must be
  targeted (one or two seasons, a few d, fewer trajectories, few origins) on this laptop.
