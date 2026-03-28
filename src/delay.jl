#===================#
#= Delay embedding =#
#===================#

"""
    delay_embed(y::AbstractVector{<:Real}, d::Int, τ::Int=1)

Delay embed 1-dimensional time series `y` into an `d`-dimensional time series with delay `τ`.
"""
delay_embed(y::AbstractVector{<:Real}, d::Int, τ::Int=1) = begin
    t = 1:length(y) - (d - 1)*τ
    X = hcat([y[t .+ (i-1)*τ] for i ∈ 1:d]...)'[:, :]
end

"""
    delay_embed(Y::AbstractMatrix{<:Real}, d::Int, τ::Int=1)

Delay embed `p`-dimensional time series `Y` into an `d`-dimensional time series with delay `τ`.
"""
delay_embed(Y::AbstractMatrix{<:Real}, d::Int, τ::Int=1) = vcat(delay_embed.(eachrow(Y), d, τ)...)
