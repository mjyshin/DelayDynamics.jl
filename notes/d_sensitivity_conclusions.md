# Why L(d) is ragged in d — draft conclusions (for critical review)

Evidence: `notes/d_sensitivity_plan.md` (saved-output analysis), `notes/d_sensitivity_log.md`
(E0–E5, E2b, E2c), scripts and CSVs in `experiments/d_sensitivity/`. Cases: 2014 PCA d = 4..7
(5→6 jump), 2013 PCA d = 7..10 (8→9 jump). E0 reproduces the saved cluster values within
about 1–4%.

## Claims

C1. **Not the cause:** Monte Carlo sampling, the aggregator, the scoring scale (absolute,
    log or relative WIS), and PCA adding or swapping components. Evidence: saved-output
    analysis; E5.

C2. **The rollout amplifies but does not create the jumps.** Teacher-forced one-step
    forecasts already jump by 17–26%; recursion makes the jump 1.4–2× larger (E3). Saved h = 1
    roughness is 65–88% of h = 4.

C3. **The source is the one-step GP map on the PCA delay coordinates.** Two routes:
    - C3a (2014): the GP relies on one PCA coordinate (PC2, the window slope). Its meaning
      changes with d: it is a linear functional of the window, and its weights and timescale
      change as d grows. With the hyperparameters frozen across d, 80–95% of the jump remains
      (E2). With PC2 switched off, L is flat in d (E2c). So the map responds steeply to a
      continuous change in what the input means.
    - C3b (2013): refitting the hyperparameters per d switches an ARD lengthscale on or off
      between neighbouring d (PC2: 7.6 → 340 at 8→9). With the signal GPs' θ frozen, the jump
      disappears (E2b). This is a discrete relevance switch inside type-II maximum likelihood
      with small n (about 150 training points).

C4. **The optimizer is a secondary source.** Signal GPs have one optimum. The ImprovedMLHGP
    noise GPs have several basins, 1–5 nats apart. The default start lands below the best by
    0.6–4.6 nats and moves L by about ±10% (up to ±25% in 2013), but a warm start in d does
    not remove the jumps (E1).

C5. **Why the user's continuity intuition fails.** Larger d does not just smooth z a bit.
    The slope coordinate changes from "the latest weekly change" toward "the trend over d
    weeks". For flu, the latest weekly change carries the transmission state (generation
    interval under a week), so its loss or dilution is a real change in information, and the
    GP, which uses that coordinate with a short lengthscale, follows it. With few training
    seasons, the map is steep, so the change shows as large jumps.

C6. **Implication for a fix (conjecture).** Give the GP inputs whose meaning does not depend on
    d (for example u_t and the latest weekly change, plus slower coordinates), and/or put
    priors on the ARD lengthscales; use multi-start for the noise GP. 2013 with PC1 switched off
    already beats every d.

## Status after independent review (2026-10-12, `notes/d_sensitivity_review.md`)

- C1 and C2 stand (C1 for PCA only; DMaps and UMAP were not tested).
- C3b and C4 are wrong as stated. In 2013 the value-mode signal GP has two optima 0.1 nat apart
  (l_PC2 7.6 with l_week 0.60, against l_PC2 1140 with l_week 1.77). Which one the default start
  reaches decides the jump, and with best-evidence starts the jump moves from 8→9 to 7→8.
  So the 2013 jump is a switch between near-tied type-II ML optima of the signal GP.
- C3a is descriptive only. The PC2 input changes evenly with d (|cor(PC2, Δu_t)| 0.76, 0.69,
  0.63, 0.59 for d = 4..7), but the L steps are uneven (−18%, −36%, −15%). The 2014 profile is a
  smooth trend with one steep section, not raggedness. Its cause is open.
- C5 is withdrawn. No experiment tested it, and in 2014 L improves as PC2 moves away from Δu_t.
- C6 partly follows. Inputs that do not depend on d are flat by construction, and the two
  seasons disagree on whether dropping the slope helps. Evidence-weighted averaging over
  hyperparameter optima is the better-motivated candidate for the 2013 type of jump.
- Both cases were picked as the largest steps, and each is in effect one epidemic rise
  (7 and 11 origins). The generality of either mechanism is unknown.

## Later seasons: 2023 and 2025, PCA, d = 2..5 (2026-10-12, log commit 264d60b)

- The 2→3 jump comes from the value-mode signal GP at d = 2. Its default start lands in a
  lower-evidence basin (level off, week weak). A higher-evidence basin (level and week on;
  +1.65 nats in 2023, +4.79 in 2025) exists, but only 1–2 of 9 starts reach it. At d = 3, all
  starts reach it. Pinning that basin at d = 2 shrinks the 2→3 step from −28% to −14% (2023)
  and from +17% to +2% (2025). Continuation in d shows hysteresis.
- Keeping all PCA components does not test information loss cleanly. That fit keeps the
  d = 2 basin pattern, so its smaller step is a side effect of the basin.
- The sign of the jump depends on which basin forecasts better that season: the
  higher-evidence basin in 2023, the default one in 2025. So best evidence makes L
  consistent in d, but not always lower.
- In 2023 the step is almost all rollout amplification: −28% recursive, −4% teacher-forced.
- Reproduction note: the cluster "new" files (n_samp) were reproduced within 0.9–2.7%.
  The 2025 figures quoted earlier (23.8 → 29.0) came from the old-format files.

Conclusion: in the cases tested (2013, 2023, 2025), the jumps between neighbouring d come
mainly from the GP hyperparameter fit landing in different optima of the marginal
likelihood from one fixed start. This is not a property of the embedding. Candidate fixes:
multi-start that keeps the best evidence (makes L consistent), or evidence-weighted
averaging over basins (also hedges when the best-evidence basin forecasts worse). Untested.

## Decision on the selection criterion (2026-10-13)

For the recursive GP model (trained on t → t+1), select d by the one-step out-of-sample risk
(TSCV, log weights): this is Markov-order selection, as AIC is for ARIMA. Report h-step WIS and
calibration as diagnostics of the Markov assumption, not as the criterion. A horizon-matched
criterion suits direct, per-horizon methods (e.g. KCDE). With the cos/sin week, this selects
PCA d = 2 and DMaps d = 3 for s = 2017–2024.
