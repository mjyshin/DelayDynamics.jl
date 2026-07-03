## Decoder constructor ##

"""
    Decoder(z, y; vars=nothing, noise=ImprovedMLHGP(), corr=nothing, vars_corr=nothing, …) -> Decoder

Train a [`Decoder`](@ref) from phase coordinates `z` to data `y`.

`vars` selects which ambient data indices this decoder maps to (default: `1:D`
inferred from `y`). `z` and `y` are auto-aligned.

`corr` mirrors the propagator convention: `false` / [`Independent`](@ref)`()`
trains independent per-output GPs; `true` / [`DualPCA`](@ref)`()` trains a
`DualPCAImprovedMLHGP`; [`ResidualPCA`](@ref)`()` trains a `ResidualPCA*` GP.
`vars_corr` restricts coupling to a subset of variable indices (default `nothing` =
all); the rest use independent GPs (falls back to all-independent when ≤1 variable
would be coupled). Leaving `corr` at its default (`nothing`) resolves to `false`
unless `vars_corr` is given explicitly, in which case it resolves to `true` —
naming a coupled subset implies you want it coupled. PCA variance thresholds are
fields of the coupling spec.
"""
function Decoder(
        z::_Input,
        y::_Target;
        vars::Union{AbstractVector{Int}, Nothing} = nothing,
        noise::NoiseModel = ImprovedMLHGP(),
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false,
    )
    Z = _to_colmajor(z)
    Y = _align_yz(Z, _targets_to_colmajor(y))
    resolved_vars = isnothing(vars) ? collect(1:size(Y, 1)) : collect(vars)
    vars_indep, vars_corr_v, coupling = _resolve_corr(resolved_vars, corr, vars_corr)
    fit_kw = (; θ_init, kernel, δ, δ_max, iterations, g_tol, show_trace)
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(backend)   || (fit_kw = merge(fit_kw, (; backend)))
    gp_indep = isempty(vars_indep) ? nothing :
               fit(GaussianProcess, ColVecs(Z), ColVecs(Y[vars_indep, :]); noise, corr = Independent(), fit_kw...)
    gp_corr  = isempty(vars_corr_v) ? nothing :
               fit(GaussianProcess, ColVecs(Z), ColVecs(Y[vars_corr_v, :]); noise, corr = coupling, fit_kw...)
    return Decoder(gp_indep, gp_corr, vars_indep, vars_corr_v)
end

"""
    Decoder(emb::Embedding, y; …) -> Decoder

Convenience wrapper. Equivalent to `Decoder(emb.z, y; …)`.
"""
Decoder(emb::Embedding, y::_Target; kwargs...) = Decoder(emb.z, y; kwargs...)
