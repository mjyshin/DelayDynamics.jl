## Decoder constructor ##

"""
    Decoder(z, y; vars=nothing, noise=ImprovedMLHGP(), corr=nothing, vars_corr=nothing,
            asinh=false, …) -> Decoder or TransformedDecoder

Train a [`Decoder`](@ref) from phase coordinates `z` to data `y` (auto-aligned).

- `vars`: which ambient data indices to map to. Default `1:D`, inferred from `y`.
- `corr`: output-coupling strategy, mirroring [`Propagator`](@ref)'s convention.
  `false`/[`Independent`](@ref)`()` trains independent per-output GPs;
  `true`/[`ResidualCopula`](@ref)`()` trains [`ResidualCopulaGP`](@ref);
  [`ResidualPCA`](@ref)`()` trains [`ResidualPCAGP`](@ref). Left at its default
  (`nothing`), resolves to `true` if `vars_corr` is given, else `false`.
- `vars_corr`: restricts coupling to a subset (default `nothing` = all); the
  rest use independent GPs. Falls back to all-independent if ≤1 variable
  would be coupled.
- `asinh::Bool=false`: fit the GP against `asinh(zscore(y))` instead of raw
  `y` — see [`Propagator`](@ref)'s `asinh` kwarg for the rationale.
  Self-contained and independent of any `asinh` used to fit `z`'s
  `Embedding`. Returns a [`TransformedDecoder`](@ref) instead of a
  `Decoder`, whose predictions are reported in native `y` units automatically.
  The z-scoring step is NaN-tolerant per row — see [`_fit_std`](@ref).

!!! warning
    A `NaN`-contaminated `(z, y)` training pair (from `missing`/`NaN` in the input) is
    dropped before fitting, with a `@warn` naming the count. Masking is per output
    group (independent vs. correlated) — a NaN confined to one group's outputs doesn't
    cost the other group any training data, mirroring [`Propagator`](@ref)'s masking.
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
        g_tol::Union{Nothing, Real} = nothing,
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
    # Masked per group (not jointly): gp_indep and gp_corr are fit and queried
    # independently, so there's no correctness reason to force them onto identical
    # training columns — doing so would only discard usable data.
    gp_indep = if isempty(vars_indep)
        nothing
    else
        Zi, Yi = _drop_nan_pairs(
            Z, view(Yt, vars_indep, :), "the (z, y) training pairs (independent outputs)")
        fit(GaussianProcess, ColVecs(Zi), ColVecs(Yi);
            noise, multi = Independent(), fit_kw...)
    end
    gp_corr = if isempty(vars_corr_v)
        nothing
    else
        Zc, Yc = _drop_nan_pairs(
            Z, view(Yt, vars_corr_v, :), "the (z, y) training pairs (correlated outputs)")
        fit(GaussianProcess, ColVecs(Zc), ColVecs(Yc); noise, multi = coupling, fit_kw...)
    end
    dec = Decoder(gp_indep, gp_corr, vars_indep, vars_corr_v)
    return isnothing(tr) ? dec : TransformedDecoder(dec, tr)
end

"""
    Decoder(emb::Embedding, y; vars=nothing, noise=ImprovedMLHGP(), corr=nothing,
            vars_corr=nothing, asinh=nothing, …) -> Decoder or TransformedDecoder

Convenience wrapper around `Decoder(emb.z, y; ...)`. `emb` contributes only
`emb.z` — nothing about how `emb` was fit affects how the returned decoder
standardizes or transforms `y`.

`asinh::Union{Nothing,Bool}=nothing` is the one default `emb` sets: left
unset, it mirrors `has_asinh(emb.encoder)`, so a decoder trained from an
`asinh=true` embedding warps its own target too, by default. Pass `true`/`false`
to override.

GP training: `noise::`[`NoiseModel`](@ref), `θ_init`, `kernel`, `δ`, `δ_max`,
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
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    asinh_target = isnothing(asinh) ? has_asinh(emb.encoder) : asinh
    gp_kw = _gp_kw(;
        θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    return Decoder(emb.z, y; vars, noise, corr, vars_corr, asinh = asinh_target, gp_kw...)
end
