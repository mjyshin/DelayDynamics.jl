#=====================#
#= Propagator object =#
#=====================#

struct Propagator
    model::Vector{<:AbstractGPs.PosteriorGP}
    θ::Vector{<:NamedTuple}
    lml::Vector{<:Real}
    kernel::Kernel
    dims_in::Int
    dims_out::Int
    vars::AbstractVector{Int}
    Δt::Int
    delta::Bool
end


#====================#
#= Train propagator =#
#====================#

"""
    train_propagator(Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}, delta::Bool=true, Δt::Int=1)

Train propagtor from ``z(t) \\in \\texttt Z`` to ``y(t + \\Delta t) \\in \\texttt Y`` or to ``\\Delta y(t) \\in \\texttt Y``.
"""
function train_propagator(
    Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real};
    vars::Union{Int, AbstractVector{Int}}=1:size(Y, 1),
    Δt::Int=1,
    delta::Bool=true,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-9,
    progress::Bool=true,
    kwargs...
)
    m = size(Z, 1)    # phase dimensions
    M = size(Y, 1)    # data dimensions
    @assert all(0 .< vars .≤ M)
    vars = typeof(vars) == Int ? (vars:vars) : sort(vars)

    X = Z[:, 1:end-Δt]    # input matrix
    Y = delta ? diff(Y[vars, :], Δt, dims=2) : Y[vars, 1+Δt:end]    # output matrix
    prop = train_prediction(X, Y, θ_init=θ_init, kernel=kernel, δ=δ, progress=progress; kwargs...)

    return Propagator(prop..., kernel, m, M, vars, Δt, delta)
end
train_propagator(
    Z::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
    Δt::Int=1,
    delta::Bool=true,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-9,
    progress::Bool=true,
    kwargs...
) = train_propagator(Z, y', Δt=Δt, delta=delta, θ_init=θ_init, kernel=kernel, δ=δ, progress=progress; kwargs...)


#================#
#= Propagate GP =#
#================#

propagate(
    ρ_post::AbstractGPs.PosteriorGP,
    ϵ::Real,
    z::AbstractVector{<:Real};
    δ::Real=1e-9
) = rand(ρ_post(z[:, 1:1], ϵ^2 + δ))[1]
propagate(
    ρ_post::AbstractGPs.PosteriorGP,
    ϵ::Real,
    Z::AbstractMatrix{<:Real};
    δ::Real=1e-9
) = propagate.(Ref(ρ_post), ϵ, ColVecs(Z), δ=δ)
propagate(
    ρ_post::AbstractVector{<:AbstractGPs.PosteriorGP},
    ϵ::AbstractVector{<:Real},
    z::AbstractVector{<:Real};
    δ::Real=1e-9
) = propagate.(ρ_post, ϵ, Ref(z), δ=δ)
propagate(
    ρ_post::AbstractVector{<:AbstractGPs.PosteriorGP},
    ϵ::AbstractVector{<:Real},
    Z::AbstractMatrix{<:Real};
    δ::Real=1e-9
) = hcat(propagate.(ρ_post, ϵ, Ref(Z), δ=δ)...)'[:, :]
"""
    propagate(prop::Propagator, Z::AbstractMatrix{<:Real}; vars, δ)

Description.
"""
propagate(
    prop::Propagator,
    Z::AbstractMatrix{<:Real};
    vars::Union{Int, AbstractVector{Int}}=prop.vars,
    δ::Real=1e-9
) = begin
    idx = prop.vars .∈ Ref(vars)
    propagate(prop.model[idx], getindex.(prop.θ, :ϵ)[idx], Z, δ=δ)
end
"""
    propagate(prop::Propagator, Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}; vars, δ)

Description.
"""
propagate(
    prop::Propagator,
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    vars::Union{Int, AbstractVector{Int}}=prop.vars,
    δ::Real=1e-9
) = begin
    Y′ = fill(NaN, prop.dims_out, size(Y, 2))
    Y′[vars, :] = propagate(prop, Z, vars=vars, δ=δ)
    prop.delta ? Y + Y′ : Y′
end
"""
    propagate(prop::Propagator, z::AbstractVector{<:Real}, y::AbstractVector{<:Real}; vars, δ)

Description.
"""
propagate(
    prop::Propagator,
    z::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    vars::Union{Int, AbstractVector{Int}}=prop.vars,
    δ::Real=1e-9
) = propagate(prop, z[:, 1:1], y[:, 1:1], vars=vars, δ=δ)[:, 1]


"""
    propagate(prop::Propagator, z::AbstractVector{<:Real}; var, δ)

Sample single `var`-th data value (`Δy` or `y`) from present phase vector `z`.
"""
propagate(
    prop::Propagator,
    z::AbstractVector{<:Real};
    var::Int,
    δ::Real=1e-9
) = begin
    idx = findfirst(prop.vars .== var)
    propagate(prop.model[idx], getindex.(prop.θ, :ϵ)[idx], z, δ=δ)
end
"""
    propagate(prop::Propagator, z::AbstractVector{<:Real}, y::Real; var, δ)

Propagate from `var`-th present data `y` to future data `y′` via present phase vector `z`.
"""
propagate(
    prop::Propagator,
    z::AbstractVector{<:Real},
    y::Real;
    var::Int,
    δ::Real=1e-9
) = begin
    y′ = propagate(prop, z, var=var, δ=δ)
    prop.delta ? y + y′ : y′
end
