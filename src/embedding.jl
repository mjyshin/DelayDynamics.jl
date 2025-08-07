mutable struct Embedding
    d::Int
    τ::Int
    std::Union{ZScoreTransform, Nothing}
    pca0::Union{PCA, Nothing}
    pca::Union{PCA, Nothing}
    norm::Union{Bool, Nothing}
end
Embedding(d, τ) = Embedding(d, τ, nothing, nothing, nothing, nothing)

"""
    delay_embed(y::AbstractVector{<:Real}, d::Int, τ::Int=1)

Delay embed 1-dimensional time series `y` into an `d`-dimensional time series with delay `τ`.
"""
delay_embed(y::AbstractVector{<:Real}, d::Int, τ::Int=1) = hcat([y[1:D][end:-τ:1][1:d] for D ∈ (d-1)*τ+1:length(y)]...)
delay_embed(Y::AbstractMatrix{<:Real}, d::Int, τ::Int=1) = cat(delay_embed.(eachrow(Y), d, τ)..., dims=1)

function encode(
        Y::AbstractMatrix{<:Real}, d::Int, τ::Int=1;
        standardize::Bool=true, pre_pca::Bool=true, pca::Bool=true, norm_pcs::Bool=true, kwargs...
    )
    Y = size(Y, 1) == 1 ? Y[:] : Y
    emb = Embedding(d, τ)
    if standardize
        std = fit(ZScoreTransform, Y)
        Y = StatsBase.transform(std, Y)    # standardize vars
        emb.std = std
    end
    if pre_pca
        pca0 = fit(PCA, Y; kwargs...)
        Y = predict(pca0, Y)    # PCA vars
        emb.pca0 = pca0
    end
    X = delay_embed(Y, d, τ)    # delay embed
    if pca
        pca1 = fit(PCA, X; kwargs...)
        X = norm_pcs ? predict(pca1, X) ./ sqrt.(pca1.prinvars) : predict(pca1, X)    # pseudo U
        emb.pca = pca1
        emb.norm = norm_pcs
    end
    return X, emb
end
function encode(Y::AbstractMatrix{<:Real}, emb::Embedding; kwargs...)
    Y = isnothing(emb.std) ? Y : transform(emb.std, Y)
    Y = isnothing(emb.pca0) ? Y : predict(emb.pca0, Y)
    X = delay_embed(Y, emb.d, emb.τ)
    X = isnothing(emb.pca) ? norm ? predict(emb.pca, X) ./ sqrt.(emb.pca.prinvars) : predict(emb.pca, X) : X
    return X, emb
end
encode(
    y::AbstractVector{<:Real}, d::Int, τ::Int=1; standardize::Bool=true, pca::Bool=true, norm_pcs::Bool=true, kwargs...
) = encode(y', d, τ, standardize=standardize, pre_pca=false, pca=pca, norm_pcs=norm_pcs; kwargs...)
encode(y::AbstractVector{<:Real}, emb::Embedding; kwargs...) = encode(y', emb; kwargs...)

function decode(X::AbstractMatrix{<:Real}, emb::Embedding)
    X = !isnothing(emb.pca) ? emb.norm ? reconstruct(emb.pca, X .* sqrt.(emb.pca.prinvars)) : reconstruct(emb.pca, X) : X
    Y = X[1:emb.d:end, :]
    Y = !isnothing(emb.pca0) ? reconstruct(emb.pca0, Y) : Y
    Y = size(Y, 1) == 1 ? Y[:] : Y
    Y = !isnothing(emb.std) ? StatsBase.reconstruct(emb.std, Y) : Y
end
decode(X::AbstractArray{<:Real, 3}, emb::Embedding) = begin
    Y = decode.(eachslice(X, dims=3), Ref(emb))
    ndims(Y[1]) == 1 ? hcat(Y...) : cat(Y..., dims=3)
end
decode(x::AbstractVector{<:Real}, emb::Embedding) = begin
    y = decode(x[:, 1:1], emb)[:, 1]
    length(y) == 1 ? y[1] : y
end
