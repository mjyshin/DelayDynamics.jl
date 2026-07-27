## Decoder constructor ##

"""
    Decoder(z, y; vars=nothing, noise=ImprovedMLHGP(), corr=nothing, vars_corr=nothing,
            asinh=false, …) -> Decoder or TransformedDecoder

Train a [`Decoder`](@ref) from phase coordinates `z` to data `y`.

`vars` selects which ambient data indices this decoder maps to (default: `1:D`
inferred from `y`). `z` and `y` are auto-aligned.

`corr` mirrors the propagator convention. `false` or [`Independent`](@ref)`()`
trains independent per-output GPs. `true` or [`DualPCA`](@ref)`()` trains a
`DualPCAImprovedMLHGP`. [`ResidualPCA`](@ref)`()` trains a `ResidualPCA*` GP.

`vars_corr` restricts coupling to a subset of variable indices (default `nothing`
means all). The rest use independent GPs. If ≤1 variable would be coupled, this
falls back to all-independent.

If `corr` is left at its default (`nothing`), it resolves to `false`. If `vars_corr`
is given explicitly, `corr` resolves to `true` instead — naming a coupled subset
means you want it coupled. PCA variance thresholds are fields of the coupling spec.

`asinh::Bool=false` fits the GP against `asinh(zscore(y))` instead of raw `y`. This
is a variance-stabilizing "warped GP" target transform (see [`Propagator`](@ref)'s
`asinh` kwarg for the full rationale). It is self-contained: it works with or without
an `Embedding` in scope, and it is completely independent of any `asinh` used to fit
`z`'s `Embedding`. When `true`, it returns a [`TransformedDecoder`](@ref) instead of
a `Decoder`. Its predictions (`mean`/`var`/`std`/`rand`) are automatically reported
in native `y` units.
"""
function Decoder(
        z::_Input,
        y::_Target;
        vars::Union{AbstractVector{Int}, Nothing} = nothing,
        noise::NoiseModel = ImprovedMLHGP(),
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        asinh::Bool = false,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false
)
    Z = _to_colmajor(z)
    Y = _align_yz(Z, _targets_to_colmajor(y))
    resolved_vars = isnothing(vars) ? collect(1:size(Y, 1)) : collect(vars)
    Yt, std = _asinh_target(Y, asinh)
    tr = isnothing(std) ? nothing : _slice_std(std, resolved_vars)
    vars_indep, vars_corr_v, coupling = _resolve_corr(resolved_vars, corr, vars_corr)
    fit_kw = (; θ_init, kernel, δ, δ_max, iterations, g_tol, show_trace)
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(backend) || (fit_kw = merge(fit_kw, (; backend)))
    gp_indep = isempty(vars_indep) ? nothing :
               fit(GaussianProcess, ColVecs(Z), ColVecs(Yt[vars_indep, :]);
        noise, corr = Independent(), fit_kw...)
    gp_corr = isempty(vars_corr_v) ? nothing :
              fit(GaussianProcess, ColVecs(Z), ColVecs(Yt[vars_corr_v, :]);
        noise, corr = coupling, fit_kw...)
    dec = Decoder(gp_indep, gp_corr, vars_indep, vars_corr_v)
    return isnothing(tr) ? dec : TransformedDecoder(dec, tr)
end

"""
    Decoder(emb::Embedding, y; vars=nothing, noise=ImprovedMLHGP(), corr=nothing,
            vars_corr=nothing, asinh=nothing, …) -> Decoder or TransformedDecoder

Convenience wrapper around `Decoder(emb.z, y; ...)`. It fits a decoder using the phase
coordinates from `emb` and training data `y`. `emb` contributes only `emb.z`. Nothing
about how `emb` was fit (its own standardization, its own `asinh`, …) affects how the
returned decoder standardizes or transforms `y` — see [`Decoder`](@ref)'s `z, y` method
for what `asinh` actually does.

`emb` does set one default: `asinh::Union{Nothing,Bool}=nothing`. Left at its default,
it mirrors `has_asinh(emb.encoder)`. If you fit `emb` with `asinh=true`, the decoder's
target uses it too, by default, with no extra flag to remember. Pass `true` or `false`
explicitly to override.

GP training kwargs: `noise::`[`NoiseModel`](@ref), `θ_init`, `kernel`, `δ`, `δ_max`,
`optimizer`, `backend`, `iterations`, `g_tol`, `show_trace`.
"""
function Decoder(
        emb::Embedding,
        y::_Target;
        vars::Union{AbstractVector{Int}, Nothing} = nothing,
        noise::NoiseModel = ImprovedMLHGP(),
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        asinh::Union{Nothing, Bool} = nothing,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false
)
    asinh_target = isnothing(asinh) ? has_asinh(emb.encoder) : asinh
    gp_kw = _gp_kw(;
        θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    return Decoder(emb.z, y; vars, noise, corr, vars_corr, asinh = asinh_target, gp_kw...)
end
