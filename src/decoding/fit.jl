## Decoder description and train ##

"""
    Decoder(; predict=nothing, correlate=nothing, noise=ImprovedMLHGP(), …) -> Decoder
    train(dec::Decoder, emb::Embedding, y) -> Decoder

A decoder description: the settings of the map from phase points `z` to data rows. It holds
no data. [`train`](@ref) fits it from the phase points `emb.z` of a trained
[`Embedding`](@ref) to the raw data `y` (the data `emb` was trained on, or its last
`length(emb.z)` samples). `train` never changes `dec`.

- `predict`: the rows of `y` to predict (`Int` or vector). Default `nothing`: all rows
  except the [`Seasonal`](@ref) clock rows; naming a clock row throws.
- `correlate`: which outputs to couple, and how, as for [`Propagator`](@ref): `nothing`
  (default), a [`AbstractMultiOutput`](@ref) spec (every output), rows, or `rows => spec`.

GP training: `noise::`[`AbstractNoiseModel`](@ref) (default [`ImprovedMLHGP`](@ref)`()`),
`init_params`, `kernel`, `jitter`, `max_jitter`, `optimizer`, `autodiff`, `iterations`,
`g_tol`, `show_trace`.

The GPs are fit in the transformed units `u = f(y / s)` of `emb`'s `transform`, and the
trained decoder predicts in those units. A rollout of the whole model ([`Dynamics`](@ref))
returns raw `y`.

!!! warning
    A `NaN`-contaminated `(z, y)` training pair (from `missing`/`NaN` in the input) is
    dropped before fitting, with a `@warn` naming the count. Masking is per output
    group (independent vs. correlated) — a NaN confined to one group's outputs doesn't
    cost the other group any training data, mirroring [`Propagator`](@ref)'s masking.
"""
function Decoder(;
        predict::Union{Nothing, _Rows} = nothing,
        correlate = nothing,
        noise::AbstractNoiseModel = ImprovedMLHGP(),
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
    return Decoder(predict, correlate, noise, init_params, kernel, jitter, max_jitter,
        optimizer, autodiff, iterations, g_tol, show_trace, nothing)
end

function train(dec::Decoder, emb::Embedding, y::_Target)
    _check_trained(emb, "train(dec, emb, y)")
    _check_y_length(emb, y)
    enc = emb.encoder
    predict = _rows_without_seasonal(dec.predict, _idxs_seasonal(enc), indim(enc), "predict")
    return _fit_decoder(dec, emb.z, y; predict, transform = enc.transform)
end

# Fit `dec`'s settings from phase points `z` to data `y` (auto-aligned), in the units of
# the embedding's fitted `transform`
function _fit_decoder(dec::Decoder, z::_Input, y::_Target; predict = dec.predict,
        transform::Union{NoStage, RowTransform} = _NO)
    Z = _to_colmajor(z)
    Y_raw = _targets_to_colmajor(y)
    Yt = _align_yz(Z, _forward(_fit_transf(Y_raw, transform), Y_raw))
    idxs_predicted = _parse_idxs(predict, axes(Yt, 1), "predict", "the rows of y")

    idxs_independent, idxs_correlated, coupling = _parse_correlate(
        idxs_predicted, dec.correlate, "decoder rows")
    (; noise, init_params, kernel, jitter, max_jitter, iterations, g_tol, show_trace) = dec
    fit_kw = (; init_params, kernel, jitter, max_jitter, iterations, g_tol, show_trace)
    isnothing(dec.optimizer) || (fit_kw = merge(fit_kw, (; dec.optimizer)))
    isnothing(dec.autodiff) || (fit_kw = merge(fit_kw, (; dec.autodiff)))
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
    predictor = Predictor(_one_lag(gp_independent), _one_lag(gp_correlated),
        idxs_independent, idxs_correlated)
    return _with_predictor(dec, predictor)
end

## Deprecated data constructors ##

"""
    Decoder(z, y; …) -> Decoder
    Decoder(embedding, y; …) -> Decoder

Deprecated: build a description and train it, `train(Decoder(; …), emb, y)`. The
`(z, y)` form fits on the phase points `z` directly. It takes no `transform` or `bound`:
those are `Embedding` settings. Unlike 0.1, a trained decoder predicts in the transformed
units of the embedding.
"""
function Decoder(z::_Input, y::_Target; transform = nothing, bound = nothing, kwargs...)
    Base.depwarn(
        "`Decoder(z, y; …)` is deprecated: use `train(Decoder(; …), emb, y)` " *
        "with a trained Embedding `emb`.",
        :Decoder)
    _check_no_transform(transform, bound, "Decoder(z, y)")
    return _fit_decoder(Decoder(; kwargs...), z, y)
end

function Decoder(embedding::Embedding, y::_Target; transform = nothing, kwargs...)
    Base.depwarn(
        "`Decoder(emb, y; …)` is deprecated: use `train(Decoder(; …), emb, y)`. " *
        "Unlike 0.1, a trained decoder predicts in the transformed units of " *
        "the embedding.",
        :Decoder)
    _check_trained(embedding, "Decoder")
    _check_inherited_transform(transform, "Decoder")
    return train(Decoder(; kwargs...), embedding, y)
end
