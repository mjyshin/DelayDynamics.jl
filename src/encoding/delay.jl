#===================#
#= Delay embedding =#
#===================#

"""
    delay(Y::AbstractVecOrMat{<:Real}, d::Int, τ::Int=1)

Delay embed `M`-dimensional time series `Y ≔ [yₜ]ₜ` into an `d`-dimensional time series with delay `τ`.
"""
delay(y::AbstractVector{<:Real}, d::Int, τ::Int=1) = begin
    t = 1:length(y) - (d-1)*τ
    hcat([y[t .+ (i-1)*τ] for i ∈ 1:d]...)'[:, :]
end
delay(Y::AbstractMatrix{<:Real}, d::Int, τ::Int=1) = vcat(delay.(eachrow(Y), d, τ)...)
