---
name: mimo-gp-redesign
description: MIMO GP redesign on feature/mimo-gp — moved multi-output GPs into HeteroscedasticGPs, deleted prediction/, simplified propagation/decoding
metadata:
  type: project
---

Branch `feature/mimo-gp` (sub-branch of `feature/pca-propagation`) implements the major MIMO GP redesign.

**What changed:**
- `src/HeteroscedasticGPs/indep.jl`: `MIMOGaussianProcess`, `FiniteMIMOGP`, `Indep{Homoscedastic,MLHGP,ImprovedMLHGP}GP`
- `src/HeteroscedasticGPs/pca.jl`: `PCA{Homoscedastic,MLHGP,ImprovedMLHGP}GP` + `variance_explained()`
- `src/HeteroscedasticGPs/fit.jl`: `fit(GaussianProcess, X, Y::AbstractMatrix; method, pca, pratio)`
- `src/HeteroscedasticGPs/io.jl`: save/load for all 6 MIMO types
- `src/prediction/` — **deleted** (Predictor/FinitePredictor/BatchFinitePredictor gone)
- `src/decoding/`: Decoder now stores `MIMOGaussianProcess` directly
- `src/propagation/`: propagators store `Vector{G<:MIMOGaussianProcess}` per lag; `pca=true/false` kwarg replaces `vars_pca`; no more mixing of PCA+Indep variables

**Key design decisions:**
- MIMO GP callable: `gp(X::AbstractMatrix)` → `FiniteMIMOGP`; statistics: `mean(fgp)` → `D×N Matrix`
- PCA type stores `std` (ZScoreTransform), `W` (D×R), `λ_pc` (R), `λ_res` (D per-output residual variances in std space)
- `variance_explained(gp) = sum(λ_pc) / (sum(λ_pc) + sum(λ_res))`
- Decoder train kwarg renamed: `heteroscedastic` → `method`; Propagator: `vars_pca` → `pca`

**Why:** Consolidate MIMO GP logic into HeteroscedasticGPs to eliminate the intermediate Predictor layer.

**How to apply:** When working on GP training or inference code, note that `Predictor`, `FinitePredictor`, `BatchFinitePredictor` no longer exist. Use `MIMOGaussianProcess`, `FiniteMIMOGP`, and the new fit dispatcher instead.
