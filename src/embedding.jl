"""
    delay_embed(y::AbstractVector{<:Real}; τ::Int=1, m::Int=2)

Delay embed 1-dimensional time series `y` into an `m`-dimensional time series with delay `τ`.
"""
delay_embed(y::AbstractVector{<:Real}; τ::Int=1, m::Int=2) = hcat([y[1:M][end:-τ:1][1:m] for M ∈ (m-1)*τ+1:length(y)]...)
delay_embed(Y::AbstractMatrix{<:Real}; τ::Int=1, m::Int=2) = cat(delay_embed.(eachrow(Y), τ=τ, m=m)..., dims=1)

function encode(y::AbstractVector{<:Real}, pca::Union{PCA, Nothing}=nothing; τ::Int=1, m::Int=2, norm::Bool=true, kwargs...)
    X = delay_embed(y, τ=τ, m=m)
    pca = isnothing(pca) ? fit(PCA, X; kwargs...) : pca
    Z = norm ? predict(pca, X) ./ sqrt.(pca.prinvars) : predict(pca, X)    # pseudo U
    return Z, pca
end
function decode(Z::AbstractMatrix{<:Real}, pca::PCA; norm::Bool=true)
    Z = norm ? Z .* sqrt.(pca.prinvars) : Z
    reconstruct(pca, Z)[1, :]
end
decode(Z::AbstractArray{<:Real, 3}, pca::PCA; norm::Bool=true) = hcat(decode.(eachslice(Z, dims=3), Ref(pca), norm=norm)...)
decode(z::AbstractVector{<:Real}, pca::PCA; norm::Bool=true) = decode(z[:, 1:1], pca; norm=norm)[1]
