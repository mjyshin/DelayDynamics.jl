## Decoder description and train ##

"""
    Decoder(; predict=nothing, correlate=nothing,
            noise=ImprovedMLHGP(; kernel = Matern52Kernel())) -> Decoder
    train(dec::Decoder, emb::Embedding, y) -> Decoder

A decoder description: the settings of the map from phase points `z` to data rows. It holds
no data. [`train`](@ref) fits it from the phase points `emb.z` of a trained
[`Embedding`](@ref) to the raw data `y` (the data `emb` was trained on, or its last
`length(emb.z)` samples). `train` never changes `dec`.

- `predict`: the rows of `y` to predict (`Int` or vector). Default `nothing`: all rows
  except the [`Seasonal`](@ref) clock rows; naming a clock row throws.
- `correlate`: which outputs to couple, and how, as for [`Propagator`](@ref): `nothing`
  (default), a [`AbstractMultiOutput`](@ref) spec (every output), rows, or `rows => spec`.
- `noise::`[`AbstractNoiseModel`](@ref): the noise spec and GP fitting options, as for
  [`Propagator`](@ref). Default [`ImprovedMLHGP`](@ref)`(; kernel = Matern52Kernel())`.

The GPs are fit in the transformed units `u = f(y / s)` of `emb`'s `transform`, and the
trained decoder predicts in those units. A rollout of the whole model ([`DelayMap`](@ref))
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
        noise::AbstractNoiseModel = _DEFAULT_NOISE
)
    return Decoder(predict, correlate, noise, nothing)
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
    noise = dec.noise
    # Masked per group (not jointly): gp_independent and gp_correlated are fit and queried
    # independently, so there's no correctness reason to force them onto identical
    # training columns — doing so would only discard usable data.
    gp_independent = if isempty(idxs_independent)
        nothing
    else
        Zi, Yi = _drop_nan_pairs(
            Z, view(Yt, idxs_independent, :),
            "the (z, y) training pairs (independent outputs)")
        # With no coupled rows, `coupling` is the `Independent` spec that keeps the noise
        # spec of `correlate`
        _fit_gp(noise, isempty(idxs_correlated) ? coupling : Independent(), Zi, Yi)
    end
    gp_correlated = if isempty(idxs_correlated)
        nothing
    else
        Zc, Yc = _drop_nan_pairs(
            Z, view(Yt, idxs_correlated, :), "the (z, y) training pairs (correlated outputs)")
        _fit_gp(noise, coupling, Zc, Yc)
    end
    predictor = Predictor(_one_lag(gp_independent), _one_lag(gp_correlated),
        idxs_independent, idxs_correlated)
    return _with_predictor(dec, predictor)
end
