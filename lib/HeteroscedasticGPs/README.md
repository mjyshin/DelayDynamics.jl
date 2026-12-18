# HeteroscedasticGPs

Gaussian process regression with homoscedastic or input-dependent (heteroscedastic) noise,
for one or many outputs: `HomoscedasticGP`, `HeteroscedasticGP` (`MLHGP`, `ImprovedMLHGP`),
`IndependentMOGP`, `ResidualCopulaGP` and `ResidualPCAGP`, with `save_gp`/`load_gp`.

## Dependencies

AbstractGPs, Copulas, DifferentiationInterface, Distributions, JLD2, KernelFunctions,
LinearAlgebra, MultivariateStats, NLSolversBase, Optim, ParameterHandling, QuadGK, Random,
SpecialFunctions, Statistics, StatsAPI, StatsBase and Zygote.

## Tests

Run them from this folder with `julia --project -e 'using Pkg; Pkg.test()'`. The GP file
fixture is described in `test/fixtures/README.md`.
