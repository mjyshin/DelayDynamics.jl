mutable struct Embedding
    d::Int
    τ::Int
    vars::Union{AbstractVector{Int}}
    std_data::Union{Vector{<:ZScoreTransform}, Nothing}
    pca::Union{Vector{<:PCA}, Nothing}
    slope::Union{AbstractArray{<:Real}, Nothing}
    t0::Union{Int, Nothing}
    std_phase::Union{Vector{<:ZScoreTransform}, Nothing}
    idx::Union{Vector{<:AbstractVector{Int}}, Nothing}
end
Embedding(d, τ, vars) = Embedding(d, τ, vars, nothing, nothing, nothing, nothing, nothing, nothing)
Base.keys(emb::Embedding) = fieldnames(typeof(emb))
Base.values(emb::Embedding) = getfield.(Ref(emb), keys(emb))
Base.NamedTuple(emb::Embedding) = (; (keys(emb) .=> values(emb))...)
Embedding(emb::Embedding; kwargs...) = begin
    emb = (; NamedTuple(emb)..., kwargs...)
    Embedding(emb.d, emb.τ, emb.vars, emb.std_data, emb.pca, emb.slope, emb.t0, emb.std_phase, emb.idx)
end


"""
    delay_embed(y::AbstractVector{<:Real}, d::Int, τ::Int=1)

Delay embed 1-dimensional time series `y` into an `d`-dimensional time series with delay `τ`.
"""
delay_embed(y::AbstractVector{<:Real}, d::Int, τ::Int=1) = hcat([y[1:D][end:-τ:1][d:-1:1] for D ∈ (d-1)*τ+1:length(y)]...)
delay_embed(Y::AbstractMatrix{<:Real}, d::Int, τ::Int=1) = vcat(delay_embed.(eachrow(Y), d, τ)...)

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
        vars::Union{Int, AbstractVector{Int}}=1:size(Y, 1),
        std_data::Bool=true,
        pca::Bool=false,
        trend::Bool=false,
        std_phase::Bool=true,
        pratio::Real=0.99,
        kwargs...
    )
    dims, T = size(Y)
    vars = length(vars) == 1 ? (vars[1]:vars[1]) : sort(vars)
    emb = Embedding(d, τ, vars)    # init Embedding object

    # (1) Standardize data (apply to ALL vars)
    if std_data
        std = [fit(ZScoreTransform, y) for y ∈ eachrow(Y)]
        Y = [StatsBase.transform(std_i, y) for (std_i, y) ∈ zip(std, eachrow(Y))]
        emb.std_data = std
    else
        Y = eachrow(Y)
    end

    # (2) Delay embed (apply to `vars`)
    n = T - (d-1)*τ
    X = [i ∈ vars ? delay_embed(y, d, τ) : y[end-(n-1):end]' for (i, y) ∈ enumerate(Y)]    # vector of matrices

    # (3) PCA phase (apply to EACH var in `vars`)
    if pca
        pca = Vector{PCA}(undef, length(vars))
        for (n, i) ∈ enumerate(vars)
            pca_i = fit(PCA, X[i], pratio=pratio; kwargs...)
            X[i] = vcat(predict(pca_i, X[i]), X[i][end, :]')    # replace X[i]
            pca[n] = pca_i
        end
        emb.pca = pca
    end
    idx = [1:size(x, 1) for x ∈ X]
    for i ∈ 2:dims idx[i] = idx[i-1][end] .+ idx[i] end
    emb.idx = idx

    # (4) Detrend (apply to ALL vars)
    if trend
        slope = detrend.(eachrow(X))
        X = hcat(first.(slope)...)'[:, :]
        slope = hcat(last.(slope)...)'[:, :]
        emb.slope = slope
        emb.t0 = size(X, 2)
    end

    # (5) Standardize phase (apply to ALL vars)
    if std_phase
        std = [fit(ZScoreTransform, size(x, 1) == 1 ? x[:] : x) for x ∈ X]
        X = [
            size(x, 1) == 1 ? StatsBase.transform(std_i, x[:])' : StatsBase.transform(std_i, x)
        for (std_i, x) ∈ zip(std, X)]
        emb.std_phase = std
    end

    return vcat(X...), emb
end
encode(
    y::AbstractVector{<:Real}, d::Int, τ::Int=1;
    std_data::Bool=true,
    pca::Bool=false,
    trend::Bool=false,
    std_phase::Bool=true,
    pratio::Real=0.99,
    kwargs...
) = encode(y', d, τ, std_data=std_data, pca=pca, trend=trend, std_phase=std_phase, pratio=pratio; kwargs...)

"""
    encode(Y, emb, vars=1:size(Y, 1))

Encode data `Y` using previously defined embedding `emb`.
"""
function encode(Y::AbstractMatrix{<:Real}, emb::Embedding, vars::Union{Int, AbstractVector{Int}}=1:size(Y, 1))
    T = size(Y, 2)
    vars = length(vars) == 1 ? (vars[1]:vars[1]) : sort(vars)

    # (1) Standardize data (apply to ALL vars)
    Y = !isnothing(emb.std_data) ? [StatsBase.transform(std, y) for (std, y) ∈ zip(emb.std_data[vars], eachrow(Y)[vars])] : eachrow(Y)[vars]

    # (2) Delay embed (apply to `vars`)
    n = T - (emb.d-1)*emb.τ
    X = [var ∈ emb.vars ? delay_embed(Y[i], emb.d, emb.τ) : Y[i][end-(n-1):end]' for (i, var) ∈ enumerate(vars)]

    # (3) PCA phase (apply to EACH var in `vars`)
    if !isnothing(emb.pca) for (i, pca) ∈ enumerate(emb.pca[emb.vars .∈ Ref(vars)]) X[i] = vcat(predict(pca, X[i]), X[i][end, :]') end end

    # (4) Detrend (apply to ALL vars)
    X = !isnothing(emb.slope) && !isnothing(emb.t0) ? hcat(detrend.(eachrow(X), eachrow(emb.slope), emb.t0)...)'[:, :] : X

    # (5) Standardize phase (apply to ALL vars)
    X = !isnothing(emb.std_phase) ? [
        size(x, 1) == 1 ? StatsBase.transform(std, x[:])' : StatsBase.transform(std, x)
    for (std, x) ∈ zip(emb.std_phase[vars], X)] : X

    return vcat(X...)
end
encode(y::AbstractVector{<:Real}, emb::Embedding) = encode(y', emb)


"""
    decode(X, emb; t0=1)

Decode phase `X` using embedding `emb`.
"""
function decode(X::AbstractMatrix{<:Real}, emb::Embedding; t0::Int=1)
    # (5) Unstandardize phase
    X = [X[i, :] for i ∈ emb.idx]
    X = !isnothing(emb.std_phase) ? [
        size(x, 1) == 1 ? StatsBase.reconstruct(std, x[:])' : StatsBase.reconstruct(std, x)
    for (std, x) ∈ zip(emb.std_phase, X)] : X

    # (4) Retrend
    X = !isnothing(emb.slope) && !isnothing(emb.t0) ? hcat(retrend.(eachrow(X), eachrow(emb.slope), t0)...)'[:, :] : X
    # X = [X[i, :] for i ∈ emb.idx]

    # (3) Inverse PCA phase
    # if !isnothing(emb.pca) for (i, pca) ∈ zip(emb.vars, emb.pca) X[i] = reconstruct(pca, X[i]) end end

    # (2) Project to data space
    Y = vcat([i ∈ emb.vars ? x[end, :]' : x for (i, x) ∈ enumerate(X)]...)

    # (1) Unstandardize data
    Y = !isnothing(emb.std_data) ? vcat([StatsBase.reconstruct(std, y)' for (std, y) ∈ zip(emb.std_data, eachrow(Y))]...) : Y
    # Y = size(Y, 1) == 1 ? Y[:] : Y
    # Y = !isnothing(emb.std_data) ? StatsBase.reconstruct(emb.std_data, Y) : Y
end
decode(X::AbstractArray{<:Real, 3}, emb::Embedding, t0::Int=1) = begin
    Y = decode.(eachslice(X, dims=3), Ref(emb), t0)
    ndims(Y[1]) == 1 ? hcat(Y...) : cat(Y..., dims=3)
end
decode(x::AbstractVector{<:Real}, emb::Embedding, t0::Int=1) = begin
    y = decode(x[:, 1:1], emb, t0)[:, 1]
    length(y) == 1 ? y[1] : y
end
