#====================#
#= Train propagator =#
#====================#

"""
    train_propagator(Z::AbstractMatrix{<:Real}, Y::AbstractVecOrMat{<:Real}; Δt=1, delta=true)

Train `Propagator` from `zₜ₋ₗ ∈ Z ≔ [zₜ]ₜ` to `yₜ ∈ Y ≔ [yₜ]ₜ` for lag `l = Δt`, either directly (`delta = false`)
or via `Δyₜ₋ₗ` (default: `delta = true`).
"""
function train_propagator(
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    vars::Union{Int, AbstractVector{Int}}=1:size(Y, 1),
    Δt::Int=1,
    delta::Bool=true,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    progress::Bool=true,
    kwargs...
)
    m = size(Z, 1)    # phase dimensions
    M = size(Y, 1)    # data dimensions
    @assert all(1 .≤ vars .≤ M)
    vars = typeof(vars) == Int ? (vars:vars) : sort(unique(vars))

    X = Z[:, 1:end-Δt]    # input matrix
    Y = delta ? diff(Y[vars, :], Δt, dims=2) : Y[vars, 1+Δt:end]    # output matrix
    prop = train_prediction(X, Y, θ_init=θ_init, kernel=kernel, δ=δ, progress=progress; kwargs...)

    return Propagator(prop..., kernel, m, M, vars, Δt, delta)
end
train_propagator(
    Z::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    Δt::Int=1,
    delta::Bool=true,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    progress::Bool=true,
    kwargs...
) = train_propagator(Z, y', Δt=Δt, delta=delta, θ_init=θ_init, kernel=kernel, δ=δ, progress=progress; kwargs...)


#=========================#
#= Propagation functions =#
#=========================#

propagate(
    ρ_post::AbstractGPs.PosteriorGP,
    ϵ::Real,
    z::AbstractVector{<:Real};
    δ::Real=1e-12
) = rand(ρ_post(z[:, 1:1], ϵ^2 + δ))[1]
propagate(
    ρ_post::AbstractVector{<:AbstractGPs.PosteriorGP},
    ϵ::AbstractVector{<:Real},
    z::AbstractVector{<:Real};
    δ::Real=1e-12
) = propagate.(ρ_post, ϵ, Ref(z), δ=δ)
"""
    propagate(prop::Propagator, z::AbstractVector{<:Real}; vars, δ)

Sample `vars`-th value(s) of future data vector (`Δy′` or `y′`) from present phase vector `z`.
"""
propagate(
    prop::Propagator,
    z::AbstractVector{<:Real};
    vars::Union{Int, AbstractVector{Int}}=prop.vars,
    δ::Real=1e-12
) = begin
    idx = prop.vars .∈ Ref(vars)
    propagate(prop.model[idx], getindex.(prop.θ, :ϵ)[idx], z, δ=δ)
end
"""
    propagate(prop::Propagator, z::AbstractVector{<:Real}, y::AbstractVector{<:Real}; vars, δ)

Propagate function for simple sampler. Propagate from `vars`-th element(s) of present data vector `y`
    to future data vector `y′` via present phase vector `z`.
"""
propagate(
    prop::Propagator,
    z::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    vars::Union{Int, AbstractVector{Int}}=prop.vars,
    δ::Real=1e-12
) = begin
    y′ = fill(NaN, prop.dims_data)
    y′[vars] = propagate(prop, z, vars=vars, δ=δ)
    prop.delta ? y + y′ : y′
end
