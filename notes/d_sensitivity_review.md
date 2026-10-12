# Independent review of the d-sensitivity conclusions (C1–C6)

Reviewer: independent agent, 2026-10-12. Scope: `d_sensitivity_conclusions.md`, checked
against the plan, the log, the scripts and the CSVs in `experiments/d_sensitivity/`.
Own checks: python on the result CSVs and the saved cluster runs; one Julia script that
recomputes the PCA loadings from the E0 fits (scratchpad `rev/pc.jl`, read-only).

## New facts from this review

R1. **The 2013 value-signal GP is bimodal at d = 8** (`e1_basins_2013.csv`). The default
    start reaches l_PC2 = 7.6, l_week = 0.60, lml 59.104. Start 6 reaches l_PC2 = 1140,
    l_week = 1.77, lml 59.210. The two optima differ by 0.1 nat. At d = 9 all 9 starts
    reach the PC2-off optimum. At d = 7 the signal GP also has two optima (lml 60.68 vs
    61.27). So "a single, unimodal optimum" (log, Reading 2) and "signal GPs have one
    optimum" (C4) are false for 2013. "lml spread ≤ 0.6" is true, but it hides two
    distinct optima with near-equal evidence.
R2. **The 2013 jump moves when the start changes** (`e1_L_2013.csv`). Default path:
    21.4, 20.4, 13.6, 13.7 (step at 8→9). Best-lml path: 16.7, 13.7, 12.9, 12.9 (step at
    7→8). At d = 8, start 6 gives 13.7, equal to d = 9. So the 2013 jump is the default
    start choosing between two near-tied optima. It is not a property of d.
R3. **The 2014 profile is smooth, not ragged** (saved new run, d = 2..15):
    37.5 36.9 36.5 29.9 19.4 16.5 18.2 18.9 19.6 21.2 22.5 22.9 23.1 23.3. The 5→6 step is
    the steepest part of one smooth descent, then a smooth rise. 2014 explains a steep
    trend. It does not show the raggedness the user asks about.
R4. **PC2 is the window slope, and its change in d is smooth** (checked, not only
    inferred). My PC2 matches the package coordinate (|r| = 1.00). Loadings are the linear
    contrast. |cor(PC2, Δu_t)| on 2014 training data: 0.76, 0.69, 0.63, 0.59 for
    d = 4..7. The 5→6 change in the input is no larger than 4→5 or 6→7. The L steps are
    −18 %, −36 %, −15 %. So the steepness at 5→6 is in the map, not in the input.
    No sign flip (sign is an exact symmetry of the ARD kernel anyway). PCA standardization
    (`std_phase`) puts PC2 at unit scale at every d.
R5. **The jumps sit in a few rising-phase weeks** (`e0_scores_*.csv`). 2014 per-origin
    ratio WIS(d=6)/WIS(d=5): 0.54–0.72 for weeks 24–29, 0.94–1.08 after. 2013
    WIS(9)/WIS(8): 0.47–0.63 for the first 4 origins, 0.88–1.23 after. The top 3 weeks
    carry 68 % (2014) and 83 % (2013) of the drop. 2013 has 7 origins, not about 10–11.
    The effective sample is one epidemic rise per season.
R6. **In 2014, longer windows give a steadier slope at the test origins.** Test PC2 at the
    rising origins: d = 4: 2.07, 1.47, 0.80, 1.29; d = 6: 1.81, 1.75, 1.59, 1.51. The
    short window's slope follows week-to-week noise. The long window's slope does not.
    L improves as d grows. This is the opposite direction to C5.

## Per-claim verdicts

**C1 (MC, aggregator, scoring scale, PCA component changes are not the cause): supported.**
- MC and aggregator: same-fit comparisons on saved runs, corr(ΔL) ≥ 0.994. Enough.
- Component count: constant 2 for d = 2..15, λ₂/λ₃ ≥ 9.8. Enough for PCA.
- Scoring: E5 covers two cases only; the saved-output proxies cover all seasons. Enough.
- Objection: C1 reads as general, but the mechanism evidence is PCA-only. DMaps/UMAP
  discrete steps (E6, E7) are not tested. Limit C1 to PCA.

**C2 (rollout amplifies, does not create): supported.**
- E3 teacher-forced scores use the same targets and fits. TF 5→6 −26 % vs recursive −36 %;
  2013 −17 % vs −33 %. Ratio 1.4–1.9.
- Minor: "65–88 %" is 63–88 % in the plan table (PaCMAP 0.66/1.04).
- Objection: for 2013 the TF step is also a start artefact (R2). C2 says nothing about the
  source.

**C3a (2014: PC2 meaning changes, map is steep): partly supported.**
- E2 is a fair freeze. Arm A freezes the one GP. Arm B freezes every θ (signal and noise,
  delta and value) via `rebuild(...; iterations = 0)`. Caveat: the noise *function* is not
  frozen. The noise GP posterior is refit to new residuals, and ϵ(x) moves (0.099–0.104).
  θ is frozen in standardized units, so the raw-scale lengthscales change with std(y) and
  std(PC2). State this.
- E2c is close to a tautology. With PC2 off, the active inputs are u_t and week (PC1 has
  l ≈ 39). None of them depend on d. A flat L is then guaranteed. E2c does show two
  useful things: the training-size change (one pair per d) has no effect, and PC2 is
  the only d-dependent channel. It does not show *why* the map is steep at 5→6.
- R4 now checks the "meaning" story: the input changes smoothly and evenly. So C3a reduces
  to "the forecast is a steep function of a smoothly changing input". That is a
  description, not a mechanism. And R3 shows this case is a smooth trend, not raggedness.
- Alternatives not excluded: the GP extrapolates (test PC2 near the edge of the training
  range at the rise); one epidemic rise dominates (R5).
- Minimal check: sweep a continuous window parameter (e.g. an exponentially weighted
  slope with half-life h ∈ [1, 8], fixed θ). Smooth L(h) means "steep but continuous";
  a kink means a threshold in the map.

**C3b (2013: discrete ARD relevance switch in type-II ML): not supported as stated.**
- E2/E2b show the signal θ carries the jump. But R1 shows two near-tied optima at d = 8
  (Δlml 0.1 nat), and R2 shows the jump moves to 7→8 with best-lml selection. The cause
  is optimizer basin choice between equal-evidence models, not a switch of the unique
  optimum with d.
- E2b does not isolate l_PC2. l_week also moves (0.60 → 1.57–1.77), and a signal change
  also moves the noise targets. The split "signal vs noise" is confounded.
- E2c 2013 used arm A (DeltaMode). Arm A has no 2013 jump (17.7–18.4). So E2c says
  nothing about the 2013 jump.
- Minimal check: at d = 8, take the default θ and change only l_PC2 to 340 (then only
  l_week to 1.6). Score both. Also profile the value-signal lml over l_PC2 at d = 7..10.

**C4 (optimizer is secondary): not supported for 2013; partly for 2014.**
- 2014: signal GPs are unimodal (only l_PC1 wanders); start spread ±10 % is smaller than the
  −36 % step. Secondary there: supported.
- 2013: start spread at d = 8 (13.7–21.4) equals the jump, and the best path moves the
  jump (R2). There the optimizer is the primary source.
- "Warm start does not remove the jumps" is true but weak. A warm start keeps the path in
  one basin only if the basin persists; at 2013 d = 9 the PC2-on basin disappears.
- Minimal check: continuation from d = 10 downward and from d = 7 upward. If the jump sits
  at a different d in each direction, it is hysteresis between basins.

**C5 (loss of the latest weekly change): not tested; the direction is contradicted.**
- No experiment measures the information in Δu_t. No run adds Δu_t as an explicit input.
- R6: in 2014 L *improves* as PC2 moves away from Δu_t (d = 4 → 7). Then a longer-trend
  slope is the better signal, not a loss. Saved 2024 PCA (d = 2 best) goes the other way.
  So the sign is season-dependent, and "transmission state in the latest weekly change"
  is a domain claim with no test here.
- The generation-interval argument is plausible biology, but weekly ILI data average over
  about two generations, and Δu_t is noisy (R6).
- Minimal check: fixed-θ GP with inputs (u_t, Δu_t, week) and (u_t, 4-week slope, week)
  on 2013, 2014, 2024. Compare L.

**C6 (fix: d-free inputs, ARD priors, multi-start): partly follows; evidence is weak.**
- d-free inputs make L flat in d by construction. That is not evidence that they forecast
  well. In 2014, removing the slope makes L 45 % worse than d = 6 (E2c). In 2013, u_t +
  week alone (arm A, PC1 off with PC2 already off) beats every d. The two seasons point in
  opposite directions.
- "2013 with PC1 off beats every d" is chosen on the test season, in arm A (not production),
  with 7 origins. It is post hoc. Do not cite it as support.
- ARD priors do not address 2014 (the jump survives frozen θ). For 2013, a prior only breaks
  a 0.1-nat tie arbitrarily. Averaging the predictive over the near-tied optima (or over
  starts, weighted by evidence) fits R1 better than a prior.
- Multi-start for the noise GP alone does not fix 2013. The 2013 bimodality is in the
  *signal* GP (R1).

## The three most serious problems

1. C3b and C4 rest on "signal GPs are unimodal". The basin CSV shows a 0.1-nat tie at 2013
   d = 8, and the jump moves with the start. The 2013 case is an optimizer artefact.
2. Two hand-picked extreme cases, 7 and 11 origins, with the drop in 4–6 consecutive
   rising-phase weeks. 2014 is a smooth trend, not raggedness. Nothing here tests the
   typical ragged season (e.g. 2011, 2013 d = 2..15 PCA bumps, or DMaps/UMAP).
3. C5 is untested and its direction is contradicted in 2014. C6's evidence is post hoc and
   conflicts between the two seasons.

## Is E0 adequate?

Yes, for these cells. 2014 within 0.9 %, 2013 within 4.1 %; per-horizon values match; the
generating script for the saved runs is missing, so the config is inferred and only these 8
cells confirm it. Given R1, a near-tie at 2013 d = 8 could flip on Float32 or version
changes; the 4 % gap is consistent with the same basin.

## Ranked minimal checks

1. 2013 basin test (no new code): at d = 7..10, fit the value signal GP from both basins
   (l_PC2 small and large) and score L for each. Expect two smooth curves. ~5 min.
2. Bidirectional continuation in d (2013 and 2014). Hysteresis confirms basin switching.
3. Explicit inputs (u_t, Δu_t, week) vs (u_t, k-week slope, week), fixed θ, on 2013, 2014,
   2024. Tests C5 and C6 directly.
4. Continuous window parameter (EW slope half-life) at fixed θ, 2014. Tests whether C3a is
   a smooth steep map or a threshold.
5. Repeat E1 + E2 on one typical ragged season (median TV) and one DMaps case, to remove the
   selection of the two largest PCA steps.
6. Evidence-weighted average over starts (or a short MCMC over θ) at 2013 d = 7..10. If L
   becomes smooth, C6 should lead with hyperparameter averaging, not priors.
