# Reference fixtures

## `gp_v1_*` — format-1 GP file

`gp_v1_residual_pca.jld2` is a `ResidualPCAGP` (`ImprovedMLHGP` noise, `P=2`, `D=3`, `n=50`)
written by `save_gp` in serialization format 1, before the GP type restructure. Its data are
`rng = MersenneTwister(4)`, `X = randn(rng, 2, 50)`, `Y = [sin(2x₁); cos(x₂); x₁x₂] .+
(0.1 .+ 0.3|x₁|) .* randn(rng, 3, 50)`, fit with `iterations = 20`. The query points are the
next draw, `Xq = randn(rng, 2, 7)`, stored in `gp_v1_residual_pca_xq.csv` (2×7) because the
`MersenneTwister` stream differs between Julia versions (1.10 and 1.13 give different `Xq`).
`gp_v1_residual_pca_ref.csv` holds the fitted model's
`vec(mean(gp(Xq)))` (row 1) and `vec(var(gp(Xq)))` (row 2), from the same code before the file
was saved.
