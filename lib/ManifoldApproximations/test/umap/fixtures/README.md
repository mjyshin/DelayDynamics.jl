# UMAP reference fixtures

Every `.csv` here is numeric output only, from `umap-learn` 0.5.12 on a fixed dataset:
the first 300 rows of `../../fixtures/swissroll_x_ref.csv` as `Float32` (the transform uses the
next 50 rows). Points are rows and indices are 0-based. `umap_meta.txt` gives the package
versions and settings. No reference source is vendored here.

| file | content | test |
|---|---|---|
| `umap_ab_ref.csv` | `find_ab_params(spread, min_dist)` on a grid | `test_graph_parity.jl` |
| `umap_knn_idx_ref.csv`, `umap_knn_dist_ref.csv` | exact 15-NN, self first | `test_graph_parity.jl` |
| `umap_sigma_rho_ref.csv` | `smooth_knn_dist` | `test_graph_parity.jl` |
| `umap_graph_ref.csv` | the fuzzy union (row, col, value) | `test_graph_parity.jl` |
| `umap_epochs_ref.csv` | the pruned edges, weights and epochs per sample | `test_graph_parity.jl`, `test_sgd_parity.jl` |
| `umap_sgd_init_ref.csv`, `umap_sgd_rng_state_ref.csv` | a spectral start and RNG state (`RandomState(7)`) | `test_sgd_parity.jl` |
| `umap_sgd_epochs{10,50}_ref.csv` | `optimize_layout_euclidean` from that start | `test_sgd_parity.jl` |
| `umap_transform_*_ref.csv` | `UMAP.transform` of the 50 new points: training embedding, RNG state, k-NN, σ and ρ, start, result | `test_sgd_parity.jl` |
| `umap_fit_seed{1..5}_ref.csv` | `UMAP(random_state=s).fit_transform` | `test_fit.jl` |

## The SGD trajectories are computed without fastmath

umap-learn compiles its SGD with numba's `fastmath`, which lets LLVM fuse multiply-adds. These
change some coordinates by 1 ulp per epoch. Near-coincident points have a repulsion
coefficient up to about `2000 / (1 + a)` per unit offset (clipped to ±4), so a 1-ulp change in
their offset can flip a step of size 4. The trajectories then differ everywhere within a few
epochs, and no tolerance is honest. The generator therefore runs `umap.layouts` compiled with
`fastmath=False` for `umap_sgd_epochs*`. The Julia port agrees with it bit for bit, so the test
requires equality. The fit and transform fixtures use the real (fastmath) code: the transform
matches to about 2e-6, because new points do not repel each other, and the full fits are
compared by statistics.
