#=================#
#= Train decoder =#
#=================#

function train_decoder(
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    het::Bool=true,
    moment::Int=2,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    progress::Bool=true,
    kwargs...
)
    model = train_predictor(Z, Y, het=het, moment=moment, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=progress; kwargs...)

    return Decoder(model)
end
train_decoder(
    Z::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    het::Bool=true,
    moment::Int=2,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    kwargs...
) = train_decoder(Z, y', het=het, moment=moment, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=false; kwargs...)
