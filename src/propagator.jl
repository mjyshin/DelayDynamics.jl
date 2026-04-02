#=====================#
#= Propagator object =#
#=====================#

struct Propagator
    model::Vector{<:AbstractGPs.PosteriorGP}
    θ::Vector{<:NamedTuple}
    lml::Vector{<:Real}
    kernel::Kernel
    dims_phase::Int
    dims_data::Int
    vars::AbstractVector{Int}
    Δt::Int
    delta::Bool
    function Propagator(
        model::Vector{<:AbstractGPs.PosteriorGP},
        θ::Vector{<:NamedTuple},
        lml::Vector{<:Real},
        kernel::Kernel,
        dims_phase::Int,
        dims_data::Int,
        vars::AbstractVector{Int},
        Δt::Int,
        delta::Bool
    )
        i = sortperm(vars)
        new(model[i], θ[i], lml[i], kernel, dims_phase, dims_data, vars[i], Δt, delta)
    end
end


#====================#
#= Train propagator =#
#====================#

"""
    train_propagator(Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}; Δt::Int=1, delta::Bool=true)

Train propagtor from ``z(t) \\in \\texttt Z`` to ``y(t + \\Delta t) \\in \\texttt Y`` or to ``\\Delta y(t) \\in \\texttt Y``.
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
    vars = typeof(vars) == Int ? (vars:vars) : sort(vars)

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
    Z::AbstractMatrix{<:Real};
    δ::Real=1e-12
) = rand(ρ_post(ColVecs(Z), ϵ^2 + δ))
propagate(
    ρ_post::AbstractGPs.PosteriorGP,
    ϵ::Real,
    z::AbstractVector{<:Real};
    δ::Real=1e-12
) = propagate(ρ_post, ϵ, z[:, 1:1], δ=δ)[1]
propagate(
    ρ_post::AbstractVector{<:AbstractGPs.PosteriorGP},
    ϵ::AbstractVector{<:Real},
    z::AbstractVector{<:Real};
    δ::Real=1e-12
) = propagate.(ρ_post, ϵ, Ref(z), δ=δ)
propagate(
    ρ_post::AbstractVector{<:AbstractGPs.PosteriorGP},
    ϵ::AbstractVector{<:Real},
    Z::AbstractMatrix{<:Real};
    δ::Real=1e-12
) = hcat(propagate.(ρ_post, ϵ, Ref(Z), δ=δ)...)'[:, :]
"""
    propagate(prop::Propagator, Z::AbstractMatrix{<:Real}; vars, δ)

Sample `vars`-th value(s) of data matrix (`ΔY = [Δyₜ]ₜ` or `Y = [yₜ]ₜ`) from present phase matrix `Z = [zₜ]ₜ`.
"""
propagate(
    prop::Propagator,
    Z::AbstractMatrix{<:Real};
    vars::Union{Int, AbstractVector{Int}}=prop.vars,
    δ::Real=1e-12
) = begin
    idx = prop.vars .∈ Ref(vars)
    propagate(prop.model[idx], getindex.(prop.θ, :ϵ)[idx], Z, δ=δ)
end
"""
    propagate(prop::Propagator, Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}; vars, δ)

Sample for propagation step. Propagate from `vars`-th element(s) of present data matrix `Y = [yₜ]ₜ` to future data matrix `Y′ = [yₜ′]ₜ` via present phase matrix `Z = [zₜ]ₜ`.
"""
propagate(
    prop::Propagator,
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    vars::Union{Int, AbstractVector{Int}}=prop.vars,
    δ::Real=1e-12
) = begin
    Y′ = fill(NaN, prop.dims_data, size(Y, 2))
    Y′[vars, :] = propagate(prop, Z, vars=vars, δ=δ)
    prop.delta ? Y + Y′ : Y′
end
"""
    propagate(prop::Propagator, z::AbstractVector{<:Real}, y::AbstractVector{<:Real}; vars, δ)

Sample for propagation step. Propagate from `vars`-th element(s) of present data vector `y` to future data vector `y′` via present phase vector `z`.
"""
propagate(
    prop::Propagator,
    z::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    vars::Union{Int, AbstractVector{Int}}=prop.vars,
    δ::Real=1e-12
) = propagate(prop, z[:, 1:1], y[:, 1:1], vars=vars, δ=δ)[:, 1]
"""
    propagate(prop::Propagator, z::AbstractVector{<:Real}, y::Real; var, δ)

Sample for filtering step. Propagate from `var`-th element (scalar) of present data `y` to future data `y′` (scalar) via present phase vector `z`.
"""
propagate(
    prop::Propagator,
    z::AbstractVector{<:Real},
    y::Real;
    var::Int,
    δ::Real=1e-12
) = begin
    y′ = propagate(prop, z[:, 1:1], vars=var, δ=δ)[1, 1]
    prop.delta ? y + y′ : y′
end
