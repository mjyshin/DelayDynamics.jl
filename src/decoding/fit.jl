## Decoder constructor ##

"""
    Decoder(z, y; predict=nothing, correlate=nothing, noise=ImprovedMLHGP(), transform=nothing, …)
        -> Decoder or TransformedDecoder

Train a [`Decoder`](@ref) from phase coordinates `z` to data `y` (auto-aligned).

- `predict`: the rows of `y` to predict (`Int` or vector). Default `nothing`, all rows.
- `correlate`: which outputs to couple, and how, as for [`Propagator`](@ref): `nothing`
  (default), a [`AbstractMultiOutput`](@ref) spec (every output), rows, or `rows => spec`.
- `transform=nothing`: a per-variable data transform, as for [`Propagator`](@ref): a spec
  is fitted on `y`, a fitted one (`emb.encoder.transform`) is reused as is. Returns a
  [`TransformedDecoder`](@ref), whose predictions are reported in raw `y` units.
- `bound=nothing`: per-variable data bounds, as for `Embedding`, fitted with `transform`.

!!! warning
    A `NaN`-contaminated `(z, y)` training pair (from `missing`/`NaN` in the input) is
    dropped before fitting, with a `@warn` naming the count. Masking is per output
    group (independent vs. correlated) — a NaN confined to one group's outputs doesn't
    cost the other group any training data, mirroring [`Propagator`](@ref)'s masking.
"""
function Decoder(
        z::_Input,
        y::_Target;
        predict::Union{Nothing, _Rows} = nothing,
        correlate = nothing,
        noise::AbstractNoiseModel = ImprovedMLHGP(),
        transform = nothing,
        bound = nothing,
        init_params::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        jitter::Real = 1.0e-9,
        max_jitter::Real = 1.0e-3,
        optimizer = nothing,
        autodiff = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    Z = _to_colmajor(z)
    Y_raw = _targets_to_colmajor(y)
    tr = _fit_transf(Y_raw, transform; bound)
    Yt = _align_yz(Z, _forward(tr, Y_raw))
    idxs_predicted = _parse_idxs(predict, axes(Yt, 1), "predict", "the rows of y")

    idxs_independent, idxs_correlated, coupling = _parse_correlate(idxs_predicted, correlate, "decoder rows")
    fit_kw = (; init_params, kernel, jitter, max_jitter, iterations, g_tol, show_trace)
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(autodiff) || (fit_kw = merge(fit_kw, (; autodiff)))
    # Masked per group (not jointly): gp_independent and gp_correlated are fit and queried
    # independently, so there's no correctness reason to force them onto identical
    # training columns — doing so would only discard usable data.
    gp_independent = if isempty(idxs_independent)
        nothing
    else
        Zi, Yi = _drop_nan_pairs(
            Z, view(Yt, idxs_independent, :),
            "the (z, y) training pairs (independent outputs)")
        HeteroscedasticGPs._fit_gp(ColVecs(Zi), ColVecs(Yi);
            noise, multi = Independent(), fit_kw...)
    end
    gp_correlated = if isempty(idxs_correlated)
        nothing
    else
        Zc, Yc = _drop_nan_pairs(
            Z, view(Yt, idxs_correlated, :), "the (z, y) training pairs (correlated outputs)")
        HeteroscedasticGPs._fit_gp(ColVecs(Zc), ColVecs(Yc); noise, multi = coupling,
            fit_kw...)
    end
    decoder = Decoder(gp_independent, gp_correlated, idxs_independent, idxs_correlated)
    return tr isa NoStage ? decoder : TransformedDecoder(decoder, tr)
end

"""
    Decoder(embedding::Embedding, y; predict=nothing, correlate=nothing, noise=ImprovedMLHGP(),
            …) -> Decoder or TransformedDecoder

Convenience wrapper around `Decoder(embedding.z, y; ...)`. It inherits `embedding`'s
fitted `transform` (`embedding.encoder.transform`), so `y` is raw data, as for `Embedding`;
passing a `transform` here throws `ArgumentError`. `y` is the data that made `embedding`, or
its last `length(embedding.z)` samples, as for [`Propagator`](@ref)`(embedding, y)`.
[`Seasonal`](@ref) clock rows are left out of the default `predict`; naming one throws.

GP training: `noise::`[`AbstractNoiseModel`](@ref), `init_params`, `kernel`, `jitter`, `max_jitter`,
`optimizer`, `autodiff`, `iterations`, `g_tol`, `show_trace`.
"""
function Decoder(
        embedding::Embedding,
        y::_Target;
        predict::Union{Nothing, _Rows} = nothing,
        correlate = nothing,
        noise::AbstractNoiseModel = ImprovedMLHGP(),
        transform = nothing,
        init_params::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        jitter::Real = 1.0e-9,
        max_jitter::Real = 1.0e-3,
        optimizer = nothing,
        autodiff = nothing,
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        show_trace::Bool = false
)
    _check_inherited_transform(transform, "Decoder")
    gp_kw = _gp_kw(;
        init_params, kernel, jitter, max_jitter, optimizer, autodiff, iterations, g_tol, show_trace)
    enc = embedding.encoder
    predict = _rows_without_seasonal(predict, _idxs_seasonal(enc), indim(enc), "predict")
    return Decoder(
        embedding.z, _trim_to_embedding(y, embedding); predict, correlate, noise,
        transform = embedding.encoder.transform, gp_kw...)
end
