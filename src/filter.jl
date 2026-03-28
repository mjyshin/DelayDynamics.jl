#=================#
#= Filter object =#
#=================#

struct Filter
    model::Matrix{<:AbstractGPs.PosteriorGP}
    θ::Matrix{<:NamedTuple}
    lml::Matrix{<:Real}
    kernel::Kernel
    dims_in::Int
    dims_out::Int
    vars::AbstractVector{Int}
    Δt::AbstractVector{Int}
    delta::Bool
    phase::Bool
end


#======================#
#= Train phase filter =#
#======================#

"""
    train_filter(Z, Δt=1)

Train filter from ``z(t) \\in \\texttt Z`` to ``y(t+h) \\in \\texttt Y`` for ``h = 1, \\dots, \\texttt{horizon}``.
"""
function train_filter(
    Z::AbstractMatrix{<:Real};
    vars::Union{Int, AbstractVector{Int}}=1:size(Z, 1),
    Δt::Union{Int, AbstractVector{Int}}=1,
    delta::Bool=true,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-9,
    progress::Bool=true,
    kwargs...
)
    m = size(Z, 1)    # phase dimensions
    @assert all(0 .< vars .≤ m)
    vars = typeof(vars) == Int ? (vars:vars) : sort(vars)
    Δt = typeof(Δt) == Int ? (Δt:Δt) : sort(Δt)

    # Initialize outputs
    L = length(Δt)    # number of lags
    ρ_post = Vector{Any}(undef, L)
    θ_opt = Vector{Any}(undef, L)
    lml = Vector{Any}(undef, L)

    # Train GPs
    pm = progress ? Progress(L) : nothing
    for (i, τ) ∈ enumerate(Δt)
        X = Z[:, 1:end-τ]
        y = delta ? diff(Z[vars, :], τ, dims=2) : Z[vars, 1+τ:end]
        ρ, θ, l = train_prediction(X, y, θ_init=θ_init, kernel=kernel, δ=δ, progress=false; kwargs...)
        ρ_post[i] = ρ
        θ_opt[i] = θ
        lml[i] = l
        if progress next!(pm) end
    end
    if progress finish!(pm) end

    ρ_post = hcat([ρ for ρ ∈ ρ_post]...)
    θ_opt = hcat([θ for θ ∈ θ_opt]...)
    lml = hcat([l for l ∈ lml]...)

    return Filter(ρ_post, θ_opt, lml, kernel, m, m, vars, Δt, delta, true)
end


#=====================#
#= Train data filter =#
#=====================#

"""
    train_filter(Z, Y, Δt=1)

Train filter from ``z(t) \\in \\texttt Z`` to ``y(t+h) \\in \\texttt Y`` for ``h = 1, \\dots, \\texttt{horizon}``.
"""
function train_filter(
    Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real};
    vars::Union{Int, AbstractVector{Int}}=1:size(Y, 1),
    delta::Bool=true,
    Δt::Union{Int, AbstractVector{Int}}=1,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-9,
    progress::Bool=true,
    kwargs...
)
    m = size(Z, 1)    # phase dimensions
    M = size(Y, 1)    # data dimensions
    @assert all(0 .< vars .≤ M)
    Δt = typeof(Δt) == Int ? (Δt:Δt) : sort(Δt)
    vars = typeof(vars) == Int ? (vars:vars) : sort(vars)

    # Initialize outputs
    L = length(Δt)    # number of lags
    ρ_post = Vector{Any}(undef, L)
    θ_opt = Vector{Any}(undef, L)
    lml = Vector{Any}(undef, L)

    # Train GPs
    pm = progress ? Progress(L) : nothing
    for (i, τ) ∈ enumerate(Δt)
        X = Z[:, 1:end-τ]
        y = delta ? diff(Y[vars, :], τ, dims=2) : Y[vars, 1+τ:end]
        ρ, θ, l = train_prediction(X, y, θ_init=θ_init, kernel=kernel, δ=δ, progress=false; kwargs...)
        ρ_post[i] = ρ
        θ_opt[i] = θ
        lml[i] = l
        if progress next!(pm) end
    end
    if progress finish!(pm) end

    ρ_post = hcat([ρ for ρ ∈ ρ_post]...)
    θ_opt = hcat([θ for θ ∈ θ_opt]...)
    lml = hcat([l for l ∈ lml]...)

    return Filter(ρ_post, θ_opt, lml, kernel, m, M, vars, Δt, delta, false)
end
train_filter(
    Z::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
    delta::Bool=true,
    Δt::Union{Int, AbstractVector{Int}}=1,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-9,
    progress::Bool=true,
    kwargs...
) = train_filter(Z, y', delta=delta, Δt=Δt, θ_init=θ_init, kernel=kernel, δ=δ, progress=progress; kwargs...)


#=======================#
#= Filtering functions =#
#=======================#

filter(
    ρ_post::AbstractGPs.PosteriorGP,
    ϵ::Real,
    z::AbstractVector{<:Real};
    δ::Real=1e-9
) = x -> logpdf(ρ_post(z[:, 1:1], ϵ^2 + δ), [x])
filter(
    ρ_post::AbstractVector{<:AbstractGPs.PosteriorGP},
    ϵ::AbstractVector{<:Real},
    z::AbstractVector{<:Real};
    δ::Real=1e-9
) = filter.(ρ_post, ϵ, Ref(z), δ=δ)
filter(
    ρ_post::AbstractMatrix{<:AbstractGPs.PosteriorGP},
    ϵ::AbstractMatrix{<:Real},
    Z::AbstractMatrix{<:Real};
    δ::Real=1e-9
) = hcat([filter(ρ, e, z, δ=δ) for (ρ, e, z) ∈ zip(eachcol(ρ_post), eachcol(ϵ), eachcol(Z))]...)
"""
    filter(prop::Propagator, z::AbstractVector{<:Real}; vars, δ)

Description.
"""
filter(
    prop::Propagator,
    z::AbstractVector{<:Real};
    vars::Union{Int, AbstractVector{Int}}=eachindex(prop.model),
    δ::Real=1e-9
) = filter(prop.model[vars], getindex.(prop.θ, :ϵ)[vars], z, δ=δ)
"""
    filter(filt::Filter, Z::AbstractMatrix{<:Real}; vars, δ)

Description.
"""
filter(
    filt::Filter,
    Z::AbstractMatrix{<:Real};
    vars::Union{Int, AbstractVector{Int}}=filt.filter,
    δ::Real=1e-9
) = begin
    idx = filt.filter .∈ Ref(vars)
    filter(filt.model[idx, :], getindex.(filt.θ, :ϵ)[idx, :], Z, δ=δ)
end


filter(
    ρ_post::AbstractGPs.PosteriorGP,
    ϵ::Real,
    z::AbstractVector{<:Real},
    x::Real;
    δ::Real=1e-9
) = logpdf(ρ_post(z[:, 1:1], ϵ^2 + δ), [x])
filter(
    ρ_post::AbstractVector{<:AbstractGPs.PosteriorGP},
    ϵ::AbstractVector{<:Real},
    Z::AbstractMatrix{<:Real},
    x::AbstractVector{<:Real};
    δ::Real=1e-9
) = filter.(ρ_post, ϵ, eachcol(Z), x, δ=δ)
# filter(
#     ρ_post::AbstractMatrix{<:AbstractGPs.PosteriorGP},
#     ϵ::AbstractMatrix{<:Real},
#     Z::AbstractMatrix{<:Real},
#     X::AbstractMatrix{<:Real};
#     δ::Real=1e-9
# ) = hcat([filter(ρ, e, z, x, δ=δ) for (ρ, e, z, x) ∈ zip(eachcol(ρ_post), eachcol(ϵ), eachcol(Z), eachcol(X))]...)
"""
    filter(prop::Propagtor, z::AbstractVector{<:Real}, x′::Real; x, var, δ=1e-9)

Description.
"""
filter(
    prop::Propagator,
    z::AbstractVector{<:Real},
    x′::Real;
    x::Real,
    var::Int,
    δ::Real=1e-9
) = begin
    y = prop.delta ? x′ - x : x
    idx = findfirst(prop.vars .== var)
    filter(prop.model[idx], getindex.(prop.θ, :ϵ)[idx], z, y, δ=δ)
end
"""
    filter(filt::Filter, Z::AbstractMatrix{<:Real}, x′::Real; x, var, δ=1e-9)

Description.
"""
filter(
    filt::Filter,
    Z::AbstractMatrix{<:Real},
    x′::Real;
    x::AbstractVector{<:Real},
    var::Union{Int, AbstractVector{Int}},
    δ::Real=1e-9
) = begin
    y = filt.delta ? x′ .- x : fill(x′, length(x))
    idx = findfirst(filt.vars .== var)
    filter(filt.model[idx, :], getindex.(filt.θ, :ϵ)[idx, :], Z, y, δ=δ)
end
