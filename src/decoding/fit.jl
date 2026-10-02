## Decoder constructor ##

"""
    Decoder(z, y; decode=nothing, corr=nothing, noise=ImprovedMLHGP(), asinh=false, …)
        -> Decoder or TransformedDecoder

Train a [`Decoder`](@ref) from phase coordinates `z` to data `y` (auto-aligned).

- `decode`: the rows of `y` to decode to (`Int` or vector). Default `nothing`, all rows.
- `corr`: which outputs to couple, and how, as for [`Propagator`](@ref): `nothing`
  (default), a [`MultiOutput`](@ref) spec (every output), rows, or `rows => spec`.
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
        decode::Union{Nothing, _Rows} = nothing,
        corr = nothing,
        noise::NoiseModel = ImprovedMLHGP(),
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
    resolved_vars = _resolve_vars(Y, decode)
    Yt, std = _asinh_target(Y, asinh)
    tr = isnothing(std) ? nothing : _slice_std(std, resolved_vars)

    vars_indep, vars_corr_v, coupling = _resolve_corr(resolved_vars, corr)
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
    decoder = Decoder(gp_indep, gp_corr, vars_indep, vars_corr_v)
    return isnothing(tr) ? decoder : TransformedDecoder(decoder, tr)
end

"""
    Decoder(embedding::Embedding, y; decode=nothing, corr=nothing, noise=ImprovedMLHGP(),
            asinh=nothing, …) -> Decoder or TransformedDecoder

Convenience wrapper around `Decoder(embedding.z, y; ...)`. `embedding` contributes only
`embedding.z` — nothing about how `embedding` was fit affects how the returned decoder
standardizes or transforms `y`.

`asinh::Union{Nothing,Bool}=nothing` is the one default `embedding` sets: left
unset, it mirrors `has_asinh(embedding.encoder)`, so a decoder trained from an
`asinh=true` embedding warps its own target too, by default. Pass `true`/`false`
to override.

GP training: `noise::`[`NoiseModel`](@ref), `θ_init`, `kernel`, `δ`, `δ_max`,
`optimizer`, `backend`, `iterations`, `g_tol`, `show_trace`.
"""
function Decoder(
        embedding::Embedding,
        y::_Target;
        decode::Union{Nothing, _Rows} = nothing,
        corr = nothing,
        noise::NoiseModel = ImprovedMLHGP(),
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
    asinh_target = isnothing(asinh) ? has_asinh(embedding.encoder) : asinh
    gp_kw = _gp_kw(;
        θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    return Decoder(embedding.z, y; decode, corr, noise, asinh = asinh_target, gp_kw...)
end
