## Decoder description and train ##

"""
    Decoder(; predict=nothing, correlate=nothing,
            noise=ImprovedMLHGP(; kernel = Matern52Kernel())) -> Decoder
    train(dec::Decoder, emb::Embedding, y) -> Decoder

A decoder description: the settings of the map from phase points `z` to data rows. It holds
no data. [`train`](@ref) fits it from the phase points `emb.z` of a trained
[`Embedding`](@ref) to the raw data `y` (the data `emb` was trained on, or its last
`length(emb.z)` samples). `train` never changes `dec`.

`train` picks the method from `emb`. If `z` keeps the newest value of every decoded row (for
example with no reduction, or PCA that keeps every component), the decoder is the exact
linear map back to it: no GP is fit, only the length of `y` is used, and the decoder adds no
uncertainty, so `save_predictive = true` throws in an ensemble `solve`. Else it is a GP. A
nonlinear reducer (UMAP, diffusion maps, PaCMAP) always gives a GP. With
`PCAReducer(; pratio)` the data decide how many components are kept, and so the method.

- `predict`: the rows of `y` to predict (`Int` or vector). Default `nothing`: all rows
  except the [`Seasonal`](@ref) clock rows; naming a clock row throws.
- `correlate`: which outputs to couple, and how, as for [`Propagator`](@ref): `nothing`
  (default), a [`AbstractMultiOutput`](@ref) spec (every output), rows, or `rows => spec`.
- `noise::`[`AbstractNoiseModel`](@ref): the noise spec and GP fitting options, as for
  [`Propagator`](@ref). Default [`ImprovedMLHGP`](@ref)`(; kernel = Matern52Kernel())`.

`correlate` and `noise` apply to a GP only. `train` logs an `@info` note if one of them is set
and the decoder is exact.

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
    rows = _predict_rows(emb, dec.predict)
    exact = _exact_predictor(enc, rows)
    if exact !== nothing
        _parse_correlate(rows, dec.correlate, "decoder rows")    # a wrong value still throws
        dec.correlate === nothing && dec.noise === _DEFAULT_NOISE ||
            @info "The embedding keeps the newest value of every decoded row, so the decoder " *
                  "is exact and fits no GP: its `noise` and `correlate` are not used."
        return _with_predictor(dec, exact)
    end
    return _fit_decoder(dec, emb.z, y; predict = rows, transform = enc.transform)
end

# The data rows a `predict` setting names, for the trained `emb`
function _predict_rows(emb::Embedding, predict)
    enc = emb.encoder
    rows = _rows_without_seasonal(predict, _idxs_seasonal(enc), indim(enc), "predict")
    return _parse_idxs(rows, collect(1:indim(enc)), "predict", "the rows of y")
end

"""
    _exact_predictor(enc::Encoder, rows) -> Union{Nothing, ExactPredictor}

The linear map from the phase point `z` to the newest transformed values of the data rows
`rows`, or `nothing` if `z` does not determine every one of them, or `enc` has a nonlinear
reducer. After `std_data`, an encoder with PCA reducers only is affine in the delay window
`x`: `z = M x + c`. Row `v` is recoverable when the unit vector of its newest entry of `x`
lies in the row space of `M`.
"""
function _exact_predictor(enc::Encoder{T}, rows::Vector{Int}) where {T}
    _is_affine(enc.reducer_delay) && _is_affine(enc.reducer_phase) || return nothing
    # The images of 0 and of each unit vector give `c` and `M`
    n_x = delay_rows(enc.d)
    Z = Float64.(_encode_delay(enc, hcat(zeros(T, n_x), Matrix{T}(LinearAlgebra.I, n_x, n_x))))
    newest = cumsum(enc.d)                     # the last row of each variable's block
    # The clock's cos/sin are not linear, but they read and write rows of their own
    known = setdiff(1:outdim(enc), _clock_phase_coords(enc))
    lags = setdiff(1:n_x, newest[_idxs_seasonal(enc)])
    isempty(known) && return nothing
    c = Z[known, 1]
    M = Z[known, 1 .+ lags] .- c
    s = sqrt.(sum(abs2, M; dims = 2))          # `std_phase` scales the rows very unequally
    Mt = permutedims(M ./ s)
    E = Float64[l == newest[v] for l in lags, v in rows]
    W = LinearAlgebra.qr(Mt, LinearAlgebra.ColumnNorm()) \ E
    maximum(abs, Mt * W .- E) ≤ sqrt(eps(T)) || return nothing
    A = zeros(length(rows), outdim(enc))
    A[:, known] .= enc.std_data.scale[rows] .* permutedims(W ./ s)
    b = enc.std_data.mean[rows] .- A[:, known] * c
    return ExactPredictor(Matrix{T}(A), Vector{T}(b), rows)
end

_is_affine(::NoStage) = true
function _is_affine(r::Union{DelayReducer, PhaseReducer})
    all(m -> m isa Union{PCA, SeasonalFeatures}, r.reducers)
end

# The encoder's stages after the delay embedding, on delay windows `X` (one per column)
function _encode_delay(enc::Encoder{T}, X::Matrix{T}) where {T}
    n = size(X, 2)
    Z_delay = Matrix{T}(undef, _n_z_delay(enc), n)
    apply_delay_reducer!(Z_delay, enc.reducer_delay, X, enc.d)
    apply!(Z_delay, enc.std_delay, Z_delay)
    Z = Matrix{T}(undef, outdim(enc), n)
    gather = Matrix{T}(undef, _phase_gather_width(enc.reducer_phase), n)
    apply_phase_reducer!(Z, enc.reducer_phase, Z_delay, gather)
    return apply!(Z, enc.std_phase, Z)
end

# Fit `dec`'s settings with GPs from phase points `z` to data `y` (auto-aligned), in the units of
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
