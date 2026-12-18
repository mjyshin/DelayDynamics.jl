# HeteroscedasticGPs

Gaussian process regression with homoscedastic or input-dependent (heteroscedastic) noise,
for one or many outputs: `HomoscedasticGP`, `HeteroscedasticGP` (`MLHGP`, `ImprovedMLHGP`),
`IndependentMOGP`, `ResidualCopulaGP` and `ResidualPCAGP`, with `save_gp`/`load_gp`
(load JLD2 to use them).

## Dependencies

AbstractGPs, Copulas, DifferentiationInterface, Distributions, KernelFunctions,
LinearAlgebra, NLSolversBase, Optim, ParameterHandling, QuadGK, Random,
SpecialFunctions, Statistics, StatsAPI, StatsBase and Zygote. JLD2 is a weak dependency:
its package extension gives `save_gp` and `load_gp`.

## Tests

Run them from this folder with `julia --project -e 'using Pkg; Pkg.test()'`.
