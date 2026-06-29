## Decoder constructor ##

"""
    Decoder(z, y; vars=nothing, method=:heteroscedastic, pca=false, pratio=1.0, …) -> Decoder

Train a [`Decoder`](@ref) from phase coordinates `z` to data `y`.

`vars` selects which ambient data indices this decoder maps to (default: `1:D`
inferred from `y`). `z` and `y` are auto-aligned.

`pca` mirrors the propagator convention: `false` (default) trains independent
per-output GPs for all variables; `true` trains a PCA MIMO GP for all variables;
`pca=[i,j,…]` trains a PCA MIMO GP for the listed variables and independent GPs
for the rest (falls back to all-independent when ≤1 variable would use PCA).
`pratio` sets the PCA variance-retention threshold (only used when PCA is active).
"""
function Decoder(
        z::_Input,
        y::_Target;
        vars::Union{AbstractVector{Int}, Nothing} = nothing,
        method::Symbol = :heteroscedastic,
        pca::Union{Bool, Int, AbstractVector{Int}} = false,
        pratio::Real = 1.0,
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
    vars_indep, vars_pca_v = _resolve_pca(resolved_vars, pca)
    fit_kw = (; θ_init, kernel, δ, δ_max, iterations, g_tol, show_trace)
    method ∈ (:heteroscedastic, :imlhgp) && (fit_kw = merge(fit_kw, (; v)))
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(backend)   || (fit_kw = merge(fit_kw, (; backend)))
    gp_indep = isempty(vars_indep) ? nothing :
               fit(GaussianProcess, ColVecs(Z), ColVecs(Y[vars_indep, :]); method, pca=false, pratio, fit_kw...)
    gp_pca   = isempty(vars_pca_v) ? nothing :
               fit(GaussianProcess, ColVecs(Z), ColVecs(Y[vars_pca_v, :]); method, pca=true, pratio, fit_kw...)
    return Decoder(gp_indep, gp_pca, vars_indep, vars_pca_v)
end

"""
    Decoder(emb::Embedding, y; …) -> Decoder

Convenience wrapper. Equivalent to `Decoder(emb.z, y; …)`.
"""
Decoder(emb::Embedding, y::_Target; kwargs...) = Decoder(emb.z, y; kwargs...)
