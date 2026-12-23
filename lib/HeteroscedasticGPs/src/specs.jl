## Algorithm specs ##
#
# A spec holds every option of a fit: `fit(noise_spec, X, y)` for one output,
# `fit(coupling_spec, X, Y)` for several.

## GP fitting options, shared by every noise spec ##

# The options of one homoscedastic GP fit. Every noise spec holds one, in its `options`
# field, and its inner GP fits use the same options.
struct _GPOptions{K <: Kernel, I <: NamedTuple, O, A}
    kernel::K
    init_params::I
    jitter::Float64
    max_jitter::Float64
    optimizer::O
    autodiff::A
    iterations::Int
    g_tol::Union{Nothing, Float64}
    show_trace::Bool
    function _GPOptions(kernel::K, init_params::I, jitter::Real, max_jitter::Real,
            optimizer::O, autodiff::A, iterations::Integer, g_tol::Union{Nothing, Real},
            show_trace::Bool) where {K, I, O, A}
        jitter ≥ 0 || throw(ArgumentError("jitter must be ≥ 0, got $jitter"))
        max_jitter ≥ jitter ||
            throw(ArgumentError("max_jitter ($max_jitter) must be ≥ jitter ($jitter)"))
        iterations ≥ 0 || throw(ArgumentError("iterations must be ≥ 0, got $iterations"))
        isnothing(g_tol) || g_tol > 0 ||
            throw(ArgumentError("g_tol must be positive, got $g_tol"))
        new{K, I, O, A}(
            kernel, init_params, Float64(jitter), Float64(max_jitter), optimizer,
            autodiff, Int(iterations), isnothing(g_tol) ? nothing : Float64(g_tol),
            show_trace)
    end
end
function _GPOptions(; kernel::Kernel = SEKernel(), init_params::NamedTuple = NamedTuple(),
        jitter::Real = 1.0e-9, max_jitter::Real = 1.0e-3, optimizer = _default_optimizer,
        autodiff = _default_autodiff, iterations::Integer = 1_000,
        g_tol::Union{Nothing, Real} = nothing, show_trace::Bool = false)
    _GPOptions(kernel, init_params, jitter, max_jitter, optimizer, autodiff, iterations,
        g_tol, show_trace)
end

const _GP_OPTIONS_DOC = """
GP fitting options (the same for every GP this spec fits):

- `kernel`: the KernelFunctions.jl base kernel, scaled by `σ²` and lengthscale `l`
  (default `SEKernel()`).
- `init_params`: starting `σ`, `l`, `ϵ` (defaults `1`, each input's std, `0.1`); `l` is a
  scalar or a length-`P` vector.
- `jitter`: initial diagonal jitter (default `1e-9`); it rises 10× per Cholesky failure up
  to `max_jitter` (default `1e-3`).
- `optimizer`: the Optim.jl optimizer (default LBFGS with a backtracking line search).
- `autodiff`: a reverse-mode DifferentiationInterface backend (default `AutoZygote()`).
- `iterations`, `show_trace`: passed to `Optim.Options` (defaults `1000`, `false`).
- `g_tol`: LBFGS gradient tolerance; `nothing` (default) means
  [`default_g_tol`](@ref)`(n)`."""

## Noise model — the per-output / per-PC scalar noise strategy ##

"""
    AbstractNoiseModel

Supertype of the noise-model specs. `fit(spec, X, y)` fits one output with it, and the
coupling specs ([`AbstractMultiOutput`](@ref)) fit each output with it. Concrete specs:

- [`Homoscedastic`](@ref) — constant observation noise.
- [`MLHGP`](@ref) — Kersting (2007) most-likely heteroscedastic GP (EM loop).
- [`ImprovedMLHGP`](@ref) — Zhang & Ni (2020) improved MLHGP (moment GP with power `v`).
"""
abstract type AbstractNoiseModel end

"""
    Homoscedastic(; kernel=SEKernel(), init_params, jitter, max_jitter, optimizer, autodiff,
                  iterations, g_tol, show_trace)

Constant (homoscedastic) observation noise. `fit(Homoscedastic(; …), X, y)` returns a
[`HomoscedasticGP`](@ref).

$_GP_OPTIONS_DOC
"""
struct Homoscedastic{G <: _GPOptions} <: AbstractNoiseModel
    options::G
end
Homoscedastic(; kwargs...) = Homoscedastic(_GPOptions(; kwargs...))

"""
    MLHGP(; maxiter=20, tol=1e-4, refit=2, kernel=SEKernel(), …)

Kersting et al. (2007) most-likely heteroscedastic GP, fit by the EM loop of its
Algorithm 1. Each iteration:

1. Get posterior mean `μ_y`, latent variance `σ²_f` and hat diagonal `H` from the current
   signal GP with per-point noise `D`.
2. Form `g²ᵢ = ½[rᵢ² + σ²_fi + Dᵢ]` from the raw residual `r = y − μ_y`, then
   `zᵢ = log(g²ᵢ) − κ(Hᵢ)` with the Jensen offset [`_log_target_offset`](@ref).
3. Fit a noise GP on `(X, z)`. Iterations after the first `refit` keep its hyperparameters
   and only update its posterior.
4. Predict `g̃²ᵢ = exp(μ_z(xᵢ))` at training points.
5. Refit the signal GP with diagonal noise `Diagonal(g̃²)`.
6. Convergence: `‖log.(g̃²_new) − log.(g̃²_prev)‖ / (‖log.(g̃²_prev)‖ + ϵ) < tol`.

The loop stops after `maxiter` iterations, with a warning (once per session) if step 6 has
not converged. At a training point `σ²_fi = Hᵢ·Dᵢ`, so `E[g²ᵢ] = Dᵢ` with the raw residual;
step 2 removes the offset `κ(Hᵢ)` of `log g²`. `fit(MLHGP(; …), X, y)` returns a
[`HeteroscedasticGP`](@ref).

$_GP_OPTIONS_DOC
"""
struct MLHGP{G <: _GPOptions} <: AbstractNoiseModel
    maxiter::Int
    tol::Float64
    refit::Int
    options::G
    function MLHGP(maxiter::Integer, tol::Real, refit::Integer, options::G) where {G}
        maxiter ≥ 1 || throw(ArgumentError("MLHGP requires maxiter ≥ 1 (got $maxiter); " *
                            "the EM loop must run at least once to fit the noise GP"))
        refit ≥ 1 || throw(ArgumentError("MLHGP requires refit ≥ 1 (got $refit); the " *
                            "first iteration must fit the noise GP"))
        tol ≥ 0 || throw(ArgumentError("MLHGP requires tol ≥ 0 (got $tol)"))
        new{G}(Int(maxiter), Float64(tol), Int(refit), options)
    end
end
function MLHGP(; maxiter::Integer = 20, tol::Real = 1.0e-4, refit::Integer = 2, kwargs...)
    MLHGP(maxiter, tol, refit, _GPOptions(; kwargs...))
end

"""
    ImprovedMLHGP(; v=1, loo_correct=true, l_min=0.5, kernel=SEKernel(), …)

Zhang & Ni (2020) improved most-likely heteroscedastic GP:

1. Fit a homoscedastic signal GP `gp_1` on `(X, y)`.
2. Form pseudo-targets `zᵢ = |rᵢ|ᵛ` from the residual `rᵢ = yᵢ − μ_1(xᵢ)`. If
   `loo_correct=true` (default), `r` is first studentized, `rᵢ/√(1−Hᵢᵢ)` (see
   [`_hat_diag`](@ref)/[`_studentize_residual`](@ref)).
3. Fit a homoscedastic noise GP `gp_2` on `(X, z)`, the absolute `v`-th moment. Each of its
   lengthscales is at least `l_min` times the median pairwise spacing of the training inputs
   along that input.
4. Recover per-point noise stds `ϵᵢ = (μ_2(xᵢ) · s_v)^(1/v)`
   ([`moment_to_noise_var`](@ref)), at least 1 % of the noise GP's global level
   `(s_v · m_z)^(1/v)` (`m_z`, the noise GP's constant mean, is the mean of `|r|ᵛ`).
5. Refit the signal GP with the recovered diagonal noise.

`v=1` (default) uses absolute deviations, `v=2` variance moments.

`loo_correct`: `μ_1(xᵢ)` is `gp_1`'s own posterior mean at its own training points, so
the raw `rᵢ` has variance `ϵ²(1−Hᵢᵢ)`, not `ϵ²`. The studentized residual has variance
`ϵ²` exactly under `gp_1`'s model and stays Gaussian, so `s_v` applies to it unchanged.
Zhang & Ni (2020) do not correct for this. On synthetic data with `N=100` it moves 90%
held-out coverage from 0.888 to 0.900. Pass `loo_correct=false` for the paper's raw
residual. `fit(ImprovedMLHGP(; …), X, y)` returns a [`HeteroscedasticGP`](@ref).

`l_min` (≥ 0; `0` turns it off): the targets `|rᵢ|ᵛ` are very noisy (coefficient of
variation ≈ 0.76 for `v = 1`), and without a bound the noise GP can reach optima with very
short lengthscales that follow single residuals. Which optimum it reaches then depends on the
start. The bound removes them. In tests on multi-input data (n = 100–1000), `0.5` gave a
held-out log score on average not worse than no bound in every test case, and it removed
most of the start dependence; `0.25` was worse; `1.0` was better when the noise varies
smoothly but worse for a localized noise feature. Lower it if the noise can change within
half a typical input spacing. If at least half the pairs of inputs share a value along an
input, the median spacing is 0 and that input has no bound. The same bound applies to the
noise GPs of [`ResidualPCA`](@ref).

The noise minimum: the noise GP's mean can fall below 0 where the true noise is small. A
bare `max(0, ·)` then leaves almost no noise there, the signal refit interpolates those
points, and the predictive density is overconfident (test NLPD ≈ 1e6 in one Williams (1996)
benchmark case, n = 400). The minimum is active only below 1 % of the global level.

$_GP_OPTIONS_DOC
"""
struct ImprovedMLHGP{G <: _GPOptions} <: AbstractNoiseModel
    v::Int
    loo_correct::Bool
    l_min::Float64
    options::G
    function ImprovedMLHGP(v::Integer, loo_correct::Bool, l_min::Real, options::G) where {G}
        v > 0 || throw(ArgumentError("absolute-moment order v must be positive, got $v"))
        (isfinite(l_min) && l_min ≥ 0) ||
            throw(ArgumentError("l_min must be finite and ≥ 0, got $l_min"))
        new{G}(Int(v), loo_correct, Float64(l_min), options)
    end
end
function ImprovedMLHGP(;
        v::Integer = 1, loo_correct::Bool = true, l_min::Real = 0.5, kwargs...)
    ImprovedMLHGP(v, loo_correct, l_min, _GPOptions(; kwargs...))
end

# The homoscedastic spec of a noise spec's inner GP fits
_homoscedastic(n::AbstractNoiseModel) = Homoscedastic(n.options)

## Multi-output coupling — how multiple outputs share structure ##

"""
    AbstractMultiOutput

Supertype of the output-coupling specs: `fit(spec, X, Y)` fits the `D` rows of `Y`. Each
spec holds the noise spec `noise` of its per-output GPs; `nothing` (default) means
[`ImprovedMLHGP`](@ref)`()`. Concrete specs:

- [`Independent`](@ref) — no coupling; one GP per output.
- [`ResidualPCA`](@ref) — couples the noise through an input-dependent Gaussian copula.
- [`ResidualCopula`](@ref) — couples the noise through a constant copula of any family.

"""
abstract type AbstractMultiOutput end

"""
    Independent(; noise=nothing)

No output coupling: one GP per output, each fit with `noise`. `fit(Independent(; …), X, Y)`
returns an [`IndependentMOGP`](@ref); a one-row `Y` gives a one-model `IndependentMOGP`.
"""
struct Independent{N <: Union{Nothing, AbstractNoiseModel}} <: AbstractMultiOutput
    noise::N
end
Independent(; noise::Union{Nothing, AbstractNoiseModel} = nothing) = Independent(noise)

"""
    ResidualPCA(; pratio=1.0, noise=nothing)

Couple the outputs' noise through the principal components of their leave-one-out
residuals, each divided by its output's own noise scale (the residuals
[`ResidualCopula`](@ref) uses). `pratio` is the explained-variance ratio setting how many
principal components may vary with the input. `fit(ResidualPCA(; …), X, Y)` returns a
[`ResidualPCAGP`](@ref); `Y` needs at least two rows.
"""
struct ResidualPCA{N <: Union{Nothing, AbstractNoiseModel}} <: AbstractMultiOutput
    pratio::Float64
    noise::N
    function ResidualPCA(pratio::Real, noise::N) where {N}
        0 < pratio ≤ 1 ||
            throw(ArgumentError("ResidualPCA requires 0 < pratio ≤ 1 (got $pratio)"))
        new{N}(Float64(pratio), noise)
    end
end
function ResidualPCA(; pratio::Real = 1.0, noise::Union{Nothing, AbstractNoiseModel} = nothing)
    ResidualPCA(Float64(pratio), noise)
end

"""
    ResidualCopula(; family=GaussianCopula, noise=nothing)

Couple the outputs' noise through a copula of type `family` (a Copulas.jl copula type,
e.g. `GaussianCopula` or `TCopula`, not an instance), fit to the leave-one-out residuals of
independent per-output GPs. `fit(ResidualCopula(; …), X, Y)` returns a
[`ResidualCopulaGP`](@ref); `Y` needs at least two rows.
"""
struct ResidualCopula{F <: Copulas.Copula, N <: Union{Nothing, AbstractNoiseModel}} <:
       AbstractMultiOutput
    family::Type{F}
    noise::N
end
function ResidualCopula(; family::Type{<:Copulas.Copula} = GaussianCopula,
        noise::Union{Nothing, AbstractNoiseModel} = nothing)
    ResidualCopula(family, noise)
end

# The noise spec of a coupling spec's per-output GPs
_noise(m::AbstractMultiOutput) = something(m.noise, ImprovedMLHGP())
