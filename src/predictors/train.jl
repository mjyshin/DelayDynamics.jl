#======================#
#= Train GP predictor =#
#======================#

function train_predictor(
    Z::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    het::Bool=true,
    moment::Int=2,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    kwargs...
)
    train_gp = het ? train_het_gp : train_hom_gp
    args = (θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max)
    if het args = (args..., v=moment) end

    return train_gp(Z, y; args..., kwargs...)
end
function train_predictor(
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
    pm = progress ? Progress(size(Y, 1)) : nothing
    models = [begin
        model = train_predictor(Z, y, het=het, moment=moment, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max; kwargs...)
        if progress next!(pm) end
        model
    end for y ∈ eachrow(Y)]
    if progress finish!(pm) end

    return Predictor(models)
end
