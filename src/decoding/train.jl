## Decoder constructor ##

"""
    Decoder(z, y; vars=nothing, noise=:heteroscedastic, corr=false, pratio_trend=1.0, pratio_noise=1.0, …) -> Decoder

Train a [`Decoder`](@ref) from phase coordinates `z` to data `y`.

`vars` selects which ambient data indices this decoder maps to (default: `1:D`
inferred from `y`). `z` and `y` are auto-aligned.

`corr` mirrors the propagator convention: `false` (default) trains independent
per-output GPs for all variables; `true`/`:dual` trains a `DualPCAImprovedMLHGP`
for all variables; `:residual` trains a `ResidualPCA*` GP for all variables;
`corr=[i,j,…]` trains a coupled (`:dual`) GP for the listed variables and
independent GPs for the rest (falls back to all-independent when ≤1 variable
would be coupled). `pratio_trend`/`pratio_noise` set the PCA variance-retention
thresholds (only used when `corr≠false`).
"""
function Decoder(
        z::_Input,
        y::_Target;
        vars::Union{AbstractVector{Int}, Nothing} = nothing,
        noise::Symbol = :heteroscedastic,
        corr::Union{Bool, Symbol, AbstractVector{Int}} = false,
        pratio_trend::Real = 1.0,
        pratio_noise::Real = 1.0,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        v::Int = 2,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false,
    )
    Z = _to_colmajor(z)
    Y = _align_yz(Z, _targets_to_colmajor(y))
    resolved_vars = isnothing(vars) ? collect(1:size(Y, 1)) : collect(vars)
    vars_indep, vars_corr_v, corr_strategy = _resolve_corr(resolved_vars, corr)
    fit_kw = (; θ_init, kernel, δ, δ_max, iterations, g_tol, show_trace)
    noise ∈ (:heteroscedastic, :imlhgp) && (fit_kw = merge(fit_kw, (; v)))
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(backend)   || (fit_kw = merge(fit_kw, (; backend)))
    gp_indep = isempty(vars_indep) ? nothing :
               fit(GaussianProcess, ColVecs(Z), ColVecs(Y[vars_indep, :]); noise, corr = false, pratio_trend, pratio_noise, fit_kw...)
    gp_corr  = isempty(vars_corr_v) ? nothing :
               fit(GaussianProcess, ColVecs(Z), ColVecs(Y[vars_corr_v, :]); noise, corr = corr_strategy, pratio_trend, pratio_noise, fit_kw...)
    return Decoder(gp_indep, gp_corr, vars_indep, vars_corr_v)
end

"""
    Decoder(emb::Embedding, y; …) -> Decoder

Convenience wrapper. Equivalent to `Decoder(emb.z, y; …)`.
"""
Decoder(emb::Embedding, y::_Target; kwargs...) = Decoder(emb.z, y; kwargs...)
