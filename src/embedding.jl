"""
    delay_embed(y::AbstractVector{<:Real}; τ::Int=1, m::Int=2)

Delay embed 1-dimensional time series `y` into an `m`-dimensional time series with delay `τ`.
"""
delay_embed(y::AbstractVector{<:Real}, m::Int; τ::Int=1) = hcat([y[1:M][end:-τ:1][1:m] for M ∈ (m-1)*τ+1:length(y)]...)
delay_embed(Y::AbstractMatrix{<:Real}, m::Int; τ::Int=1) = cat(delay_embed.(eachrow(Y), m, τ=τ)..., dims=1)

function encode(Y::AbstractMatrix{<:Real}, m::Int, pca::Union{PCA, AbstractVector{<:PCA}, Nothing}=nothing; τ::Int=1, norm::Bool=true, double_pca::Bool=true, kwargs...)
    if double_pca
        pca1 = isnothing(pca) ? fit(PCA, Y; kwargs...) : pca[1]
        Y = predict(pca1, Y)
    end
    X = delay_embed(Y, m, τ=τ)
    pca2 = isnothing(pca) ? fit(PCA, X; kwargs...) : double_pca ? pca[2] : pca
    Z = norm ? predict(pca2, X) ./ sqrt.(pca2.prinvars) : predict(pca2, X)    # pseudo U
    return Z, double_pca ? [pca1, pca2] : pca2
end
encode(y::AbstractVector{<:Real}, m::Int, pca::Union{PCA, Nothing}=nothing; τ::Int=1, norm::Bool=true, kwargs...) = encode(y', m, pca, τ=τ, norm=norm, double_pca=false; kwargs...)

function decode(Z::AbstractMatrix{<:Real}, m::Int, pca::Union{PCA, AbstractVector{<:PCA}}; norm::Bool=true)
    double_pca = typeof(pca) <: AbstractVector{<:PCA}
    pca2 = double_pca ? pca[2] : pca
    Z = norm ? Z .* sqrt.(pca2.prinvars) : Z
    Y = reconstruct(pca2, Z)[1:m:end, :]
    if !double_pca
        return size(Y, 1) == 1 ? Y[1, :] : Y
    end
    return reconstruct(pca[1], Y)
end
decode(Z::AbstractArray{<:Real, 3}, m::Int, pca::Union{PCA, AbstractVector{<:PCA}}; norm::Bool=true) = begin
    Y = decode.(eachslice(Z, dims=3), m, Ref(pca), norm=norm)
    ndims(Y[1]) == 1 ? hcat(Y...) : cat(Y..., dims=3)
end
decode(z::AbstractVector{<:Real}, m::Int, pca::Union{PCA, AbstractVector{<:PCA}}; norm::Bool=true) = begin
    y = decode(z[:, 1:1], m, pca; norm=norm)[:, 1]
    length(y) == 1 ? y[1] : y
end
