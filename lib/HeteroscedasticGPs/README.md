# HeteroscedasticGPs

Gaussian process regression with homoscedastic or input-dependent (heteroscedastic) noise,
for one or many outputs: `HomoscedasticGP`, `HeteroscedasticGP` (`MLHGP`, `ImprovedMLHGP`),
`IndependentMOGP`, `ResidualCopulaGP` and `ResidualPCAGP`, with `save_gp`/`load_gp`. It is a
package in the `lib/` folder of the DelayDynamics repository, which depends on it. It does
not depend on DelayDynamics.

## Dependencies

AbstractGPs, Copulas, DifferentiationInterface, Distributions, JLD2, KernelFunctions,
LinearAlgebra, MultivariateStats, NLSolversBase, Optim, ParameterHandling, QuadGK, Random,
SpecialFunctions, Statistics, StatsBase and Zygote.

## Plan

DelayDynamics calls these internals: `_fit_gp`, `_fit_with_jitter`, `_point_dist`,
`_point_dists`, `_point_marginals`, `default_sample_δmax`, `_SingleOutputGP` and
`_MultiOutputGP`. Before this package leaves the repository, give DelayDynamics a public
entry point.

## Tests

Run them from this folder with `julia --project -e 'using Pkg; Pkg.test()'`. The GP file
fixture is described in `test/fixtures/README.md`.
