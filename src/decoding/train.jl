## Decoder constructor ##

"""
    Decoder(z, y; vars=nothing, method=:heteroscedastic, pca=false, pratio=1.0, …) -> Decoder

Train a [`Decoder`](@ref) from phase coordinates `z` to data `y`.
Fits one [`MIMOGaussianProcess`](@ref) mapping `P`-dimensional phase to `D` outputs.

`vars` selects which ambient data indices this decoder maps to (default: `1:D`
inferred from `y`). `z` and `y` are auto-aligned.

`pca` mirrors the propagator convention: `false` (default) trains independent
per-output GPs; `true` or a vector of variable indices trains a PCA MIMO GP (falls
back to independent when ≤1 variable would use PCA). `pratio` sets the PCA
variance-retention threshold (only used when PCA is active).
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
    # Convert pca → pca_bool with degenerate-single-var fallback.
    pca_bool = if pca === false
        false
    elseif pca === true
        length(resolved_vars) > 1
    else
        pca_v = filter(x -> x ∈ resolved_vars, sort(unique(collect(Int, pca isa Int ? [pca] : pca))))
        length(pca_v) > 1
    end
    # Build fit kwargs; v is only valid for ImprovedMLHGP-family methods.
    fit_kw = (; θ_init, kernel, δ, δ_max, iterations, g_tol, show_trace)
    method ∈ (:heteroscedastic, :imlhgp) && (fit_kw = merge(fit_kw, (; v)))
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(backend)   || (fit_kw = merge(fit_kw, (; backend)))
    gp = fit(GaussianProcess, ColVecs(Z), ColVecs(Y); method, pca=pca_bool, pratio, fit_kw...)
    return Decoder(gp, resolved_vars)
end

"""
    Decoder(emb::Embedding, y; …) -> Decoder

Convenience wrapper. Equivalent to `Decoder(emb.z, y; …)`.
"""
Decoder(emb::Embedding, y::_Target; kwargs...) = Decoder(emb.z, y; kwargs...)
