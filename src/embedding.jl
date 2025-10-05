mutable struct Embedding
    d::Int
    τ::Int
    idx::AbstractVector{Int}
    std_data::Union{ZScoreTransform, Nothing}
    pca_data::Union{PCA, Nothing}
    pca_phase::Union{PCA, Nothing}
    slope::Union{AbstractArray{<:Real}, Nothing}
    t0::Union{Int, Nothing}
    std_phase::Union{ZScoreTransform, Nothing}
end
Embedding(d, τ, idx) = Embedding(d, τ, idx, nothing, nothing, nothing, nothing, nothing, nothing)

"""
    delay_embed(y::AbstractVector{<:Real}, d::Int, τ::Int=1)

Delay embed 1-dimensional time series `y` into an `d`-dimensional time series with delay `τ`.
"""
delay_embed(y::AbstractVector{<:Real}, d::Int, τ::Int=1) = hcat([y[1:D][end:-τ:1][d:-1:1] for D ∈ (d-1)*τ+1:length(y)]...)
delay_embed(Y::AbstractMatrix{<:Real}, d::Int, τ::Int=1) = cat(delay_embed.(eachrow(Y), d, τ)..., dims=1)

function detrend(y::AbstractVector{<:Real}, x0::Int=length(y))
    n = length(y)
    X = [ones(n) (1:n) .- x0]
    b = X \ y
    y_trend = X * b
    y_detrend = y - y_trend
    y_detrend, b
end
function detrend(y::AbstractVector{<:Real}, b::AbstractVector{<:Real}, x0::Int=length(y))
    n = length(y)
    X = [ones(n) (1:n) .- x0]
    y_trend = X * b
    y - y_trend
end
function retrend(y::AbstractVector{<:Real}, b::AbstractVector{<:Real}, x0::Int=1)
    n = length(y)
    X = [ones(n) (1:n) .- x0]
    y_trend = X * b
    y + y_trend
end

function encode(
        Y::AbstractMatrix{<:Real}, d::Int, τ::Int=1;
        idx::AbstractVector{Int}=1:size(Y, 1),
        std_data::Bool=true,
        pca_data::Bool=true,
        pca_phase::Bool=true,
        trend::Bool=false,
        std_phase::Bool=true,
        pratio::Real=0.99,
        kwargs...
    )
    pca_data = size(Y, 1) == 1 || length(idx) == 1 ? false : pca_data
    pratio = min(max(pratio^(1/(pca_data + pca_phase)), 0), 1)
    idx′ = setdiff(1:size(Y, 1), idx)    # non-embedded vars
    emb = Embedding(d, τ, idx)    # init Embedding object

    # (1) Standardize data
    if std_data
        if size(Y, 1) == 1
            std = fit(ZScoreTransform, Y[:])
            Y = StatsBase.transform(std, Y[:])'    # standardize vars
        else
            std = fit(ZScoreTransform, Y)
            Y = StatsBase.transform(std, Y)    # standardize vars
        end
        emb.std_data = std
    end

    # (2) PCA data
    if pca_data
        pca = fit(PCA, Y[idx, :], pratio=pratio; kwargs...)
        Ỹ = predict(pca, Y[idx, :])    # PCA vars
        emb.pca_data = pca
    else
        Ỹ = Y[idx, :]
    end

    # (3) Delay embed
    X̃ = delay_embed(Ỹ, d, τ)
    X = vcat(X̃, Y[idx′, end-(size(X̃, 2)-1):end])

    # (4) PCA phase
    if pca_phase
        pca = fit(PCA, X, pratio=pratio; kwargs...)
        if size(pca, 2) == 1 pca = fit(PCA, X, pratio=1, maxoutdim=2; kwargs...) end    # out dims ≥ 2
        X = predict(pca, X)
        emb.pca_phase = pca
    end

    # (5) Detrend
    if trend
        slope = detrend.(eachrow(X))
        X = hcat(first.(slope)...)'[:, :]
        slope = hcat(last.(slope)...)'[:, :]
        emb.slope = slope
        emb.t0 = size(X, 2)
    end

    # (6) Standardize phase
    if std_phase
        std = fit(ZScoreTransform, X)
        X = StatsBase.transform(std, X)    # standardize vars
        emb.std_phase = std
    end

    return X, emb
end
function encode(Y::AbstractMatrix{<:Real}, emb::Embedding)
    if size(Y, 1) == 1 || length(emb.idx) == 1
        @assert isnothing(emb.pca_data)
    end
    idx′ = setdiff(1:size(Y, 1), emb.idx)

    # (1) Standardize data
    Y = !isnothing(emb.std_data) ? size(Y, 1) == 1 ? StatsBase.transform(emb.std_data, Y[:])' : StatsBase.transform(emb.std_data, Y) : Y

    # (2) PCA data
    Ỹ = !isnothing(emb.pca_data) ? predict(emb.pca_data, Y[emb.idx, :]) : Y[emb.idx, :]

    # (3) Delay embed
    X̃ = delay_embed(Ỹ, emb.d, emb.τ)

    # (4) PCA phase
    X = ndims(Y) == 1 ? X̃ : vcat(X̃, Y[idx′, end-(size(X̃, 2)-1):end])
    X = !isnothing(emb.pca_phase) ? predict(emb.pca_phase, X) : X

    # (5) Detrend
    X = !isnothing(emb.slope) && !isnothing(emb.t0) ? hcat(detrend.(eachrow(X), eachrow(emb.slope), emb.t0)...)'[:, :] : X

    # (6) Standardize phase
    X = !isnothing(emb.std_phase) ? StatsBase.transform(emb.std_phase, X) : X

    return X
end
encode(
    y::AbstractVector{<:Real}, d::Int, τ::Int=1;
    std_data::Bool=true,
    pca::Bool=true,
    trend::Bool=false,
    std_phase::Bool=true,
    pratio::Real=0.99,
    kwargs...
) = encode(y', d, τ, std_data=std_data, pca_data=false, pca_phase=pca, trend=trend, std_phase=std_phase, pratio=pratio; kwargs...)
encode(y::AbstractVector{<:Real}, emb::Embedding; kwargs...) = encode(y', emb; kwargs...)

function decode(X::AbstractMatrix{<:Real}, emb::Embedding, t0::Int=1)
    # (6) Unstandardize phase
    X = !isnothing(emb.std_phase) ? StatsBase.reconstruct(emb.std_phase, X) : X

    # (5) Retrend
    X = !isnothing(emb.slope) && !isnothing(emb.t0) ? hcat(retrend.(eachrow(X), eachrow(emb.slope), t0)...)'[:, :] : X

    # (4) Inverse PCA phase
    X = !isnothing(emb.pca_phase) ? reconstruct(emb.pca_phase, X) : X

    # (3) Project to data space
    n = length(emb.idx)
    n = emb.d*(!isnothing(emb.pca_data) ? min(n, size(emb.pca_data, 2)) : n)
    Ỹ = X[emb.d:emb.d:n, :]

    # (2) Inverse PCA data
    Ỹ = !isnothing(emb.pca_data) ? reconstruct(emb.pca_data, Ỹ) : Ỹ

    n′ = size(X, 1) - n
    Ỹ′ = X[n+1:end, :]
    N = size(Ỹ, 1) + n′
    idx′ = setdiff(1:N, emb.idx)
    Y = zeros(N, size(Ỹ, 2))
    Y[emb.idx, :] = Ỹ
    Y[idx′, :] = Ỹ′

    # (1) Unstandardize data
    Y = size(Y, 1) == 1 ? Y[:] : Y
    Y = !isnothing(emb.std_data) ? StatsBase.reconstruct(emb.std_data, Y) : Y
end
decode(X::AbstractArray{<:Real, 3}, emb::Embedding, t0::Int=1) = begin
    Y = decode.(eachslice(X, dims=3), Ref(emb), t0)
    ndims(Y[1]) == 1 ? hcat(Y...) : cat(Y..., dims=3)
end
decode(x::AbstractVector{<:Real}, emb::Embedding, t0::Int=1) = begin
    y = decode(x[:, 1:1], emb, t0)[:, 1]
    length(y) == 1 ? y[1] : y
end
