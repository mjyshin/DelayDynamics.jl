mutable struct Embedding
    d::Int
    τ::Int
    idx::Union{Int, AbstractVector{Int}}
    std_data::Union{ZScoreTransform, Nothing}
    pca_data::Union{PCA, Nothing}
    pca_phase::Union{Vector{<:PCA}, Nothing}
    slope::Union{AbstractArray{<:Real}, Nothing}
    t0::Union{Int, Nothing}
    std_phase::Union{ZScoreTransform, Nothing}
end
Embedding(d, τ, idx) = Embedding(d, τ, idx, nothing, nothing, nothing, nothing, nothing, nothing)
Base.keys(emb::Embedding) = fieldnames(typeof(emb))
Base.values(emb::Embedding) = getfield.(Ref(emb), keys(emb))
Base.NamedTuple(emb::Embedding) = (; (keys(emb) .=> values(emb))...)
Embedding(emb::Embedding; kwargs...) = begin
    emb = (; NamedTuple(emb)..., kwargs...)
    Embedding(emb.d, emb.τ, emb.idx, emb.std_data, emb.pca_data, emb.pca_phase, emb.slope, emb.t0, emb.std_phase)
end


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
        idx::Union{Int, AbstractVector{Int}}=1:size(Y, 1),
        std_data::Bool=true,
        pca_data::Bool=false,
        pca_phase::Bool=false,
        trend::Bool=false,
        std_phase::Bool=true,
        pratio::Real=0.99,
        kwargs...
    )
    dims = size(Y, 1)
    n_idx = length(idx)
    idx = n_idx == 1 ? idx[1] : idx
    pca_data = dims == 1 || n_idx == 1 ? false : pca_data
    pratio = min(max(pratio^(1/(pca_data + pca_phase)), 0), 1)
    idx′ = setdiff(1:dims, idx)    # non-embedded vars
    emb = Embedding(d, τ, idx)    # init Embedding object

    # (1) Standardize data (apply to ALL vars)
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

    # (2) PCA data (apply to vars in `idx`)
    if pca_data
        pca = fit(PCA, Y[idx, :], pratio=pratio; kwargs...)
        Ỹ = predict(pca, Y[idx, :])    # PCA vars
        emb.pca_data = pca
    else
        Ỹ = Y[idx, :]
    end

    # (3) Delay embed (apply to vars in `idx`)
    X̃ = delay_embed(Ỹ, d, τ)
    Y′ = Y[idx′, end-(size(X̃, 2)-1):end]

    # (4) PCA phase (apply to EACH var in `idx`)
    if pca_phase
        X, pca = [], PCA[]
        for i ∈ 1:n_idx
            idx_i = (i-1)*d .+ (1:d)
            pca_i = fit(PCA, X̃[idx_i, :], pratio=pratio; kwargs...)
            # if size(pca_i, 2) == 1 && dims == 1 pca_i = fit(PCA, X̃[idx_i, :], pratio=1, maxoutdim=2; kwargs...) end    # out dims ≥ 2
            X_i = predict(pca_i, X̃[idx_i, :])
            push!(X, X_i)
            push!(pca, pca_i)
        end
        # pca = fit(PCA, X, pratio=pratio; kwargs...)
        # if size(pca, 2) == 1 pca = fit(PCA, X, pratio=1, maxoutdim=2; kwargs...) end    # out dims ≥ 2
        # X = predict(pca, X)
        X = vcat(X...)
        emb.pca_phase = pca
    else
        X = X̃
    end
    X = vcat(X, Y′)

    # (5) Detrend (apply to ALL vars)
    if trend
        slope = detrend.(eachrow(X))
        X = hcat(first.(slope)...)'[:, :]
        slope = hcat(last.(slope)...)'[:, :]
        emb.slope = slope
        emb.t0 = size(X, 2)
    end

    # (6) Standardize phase (apply to ALL vars)
    if std_phase
        std = fit(ZScoreTransform, X)
        X = StatsBase.transform(std, X)    # standardize vars
        emb.std_phase = std
    end

    return X, emb
end
function encode(Y::AbstractMatrix{<:Real}, emb::Embedding)
    dims = size(Y, 1)
    if dims == 1 || length(emb.idx) == 1
        @assert isnothing(emb.pca_data)
    end
    idx′ = setdiff(1:dims, emb.idx)

    # (1) Standardize data (apply to ALL vars)
    Y = !isnothing(emb.std_data) ? dims == 1 ? StatsBase.transform(emb.std_data, Y[:])' : StatsBase.transform(emb.std_data, Y) : Y

    # (2) PCA data (apply to vars in `idx`)
    Ỹ = !isnothing(emb.pca_data) ? predict(emb.pca_data, Y[emb.idx, :]) : Y[emb.idx, :]

    # (3) Delay embed (apply to vars in `idx`)
    X̃ = delay_embed(Ỹ, emb.d, emb.τ)
    Y′ = Y[idx′, end-(size(X̃, 2)-1):end]

    # (4) PCA phase (apply to EACH var in `idx`)
    X = !isnothing(emb.pca_phase) ? vcat([predict(pca, X̃[(i-1)*emb.d .+ (1:emb.d), :]) for (i, pca) ∈ enumerate(emb.pca_phase)]...) : X̃
    X = vcat(X, Y′)
    # X = ndims(Y) == 1 ? X̃ : vcat(X̃, Y′)
    # X = !isnothing(emb.pca_phase) ? predict(emb.pca_phase, X) : X

    # (5) Detrend (apply to ALL vars)
    X = !isnothing(emb.slope) && !isnothing(emb.t0) ? hcat(detrend.(eachrow(X), eachrow(emb.slope), emb.t0)...)'[:, :] : X

    # (6) Standardize phase (apply to ALL vars)
    X = !isnothing(emb.std_phase) ? StatsBase.transform(emb.std_phase, X) : X

    return X
end
encode(
    y::AbstractVector{<:Real}, d::Int, τ::Int=1;
    std_data::Bool=true,
    pca_phase::Bool=false,
    trend::Bool=false,
    std_phase::Bool=true,
    pratio::Real=0.99,
    kwargs...
) = encode(y', d, τ, std_data=std_data, pca_data=false, pca_phase=pca_phase, trend=trend, std_phase=std_phase, pratio=pratio; kwargs...)
encode(y::AbstractVector{<:Real}, emb::Embedding; kwargs...) = encode(y', emb; kwargs...)

function decode(X::AbstractMatrix{<:Real}, emb::Embedding, t0::Int=1)
    # (6) Unstandardize phase
    X = !isnothing(emb.std_phase) ? StatsBase.reconstruct(emb.std_phase, X) : X

    # (5) Retrend
    X = !isnothing(emb.slope) && !isnothing(emb.t0) ? hcat(retrend.(eachrow(X), eachrow(emb.slope), t0)...)'[:, :] : X

    # (4) Inverse PCA phase
    if !isnothing(emb.pca_phase)
        X̃ = vcat([
            reconstruct(pca, X[[1; cumsum(size.(emb.pca_phase, 2)).+1][i]:cumsum(size.(emb.pca_phase, 2))[i], :])
        for (i, pca) ∈ enumerate(emb.pca_phase)]...)
        Y′ = X[sum(size.(emb.pca_phase, 2))+1:end, :]
        X = vcat(X̃, Y′)
    end
    # X = !isnothing(emb.pca_phase) ? reconstruct(emb.pca_phase, X) : X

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
