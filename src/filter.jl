#=================#
#= Filter object =#
#=================#

struct Filter
    model::Matrix{<:AbstractGPs.PosteriorGP}
    θ::Matrix{<:NamedTuple}
    lml::Matrix{<:Real}
    kernel::Kernel
    dims_phase::Int
    dims_data::Int
    vars::AbstractVector{Int}
    Δt::AbstractVector{Int}
    delta::Bool
    function Filter(
        model::Matrix{<:AbstractGPs.PosteriorGP},
        θ::Matrix{<:NamedTuple},
        lml::Matrix{<:Real},
        kernel::Kernel,
        dims_phase::Int,
        dims_data::Int,
        vars::AbstractVector{Int},
        Δt::AbstractVector{Int},
        delta::Bool
    )
        @assert length(vars) == length(unique(vars)) "Repeated variables."
        @assert length(vars) == size(model, 1) == size(θ, 1) == size(lml, 1) "Variable mismatch."
        @assert length(Δt) == length(unique(Δt)) "Repeated time lags."
        @assert length(Δt) == size(model, 2) == size(θ, 2) == size(lml, 2) "Time lag mismatch."
        i, j = sortperm(vars), sortperm(Δt)
        new(model[i, j], θ[i, j], lml[i, j], kernel, dims_phase, dims_data, vars[i], Δt[j], delta)
    end
end


#================#
#= Train filter =#
#================#

"""
    train_filter(Z, Y, Δt=1)

Train filter from ``z(t) \\in \\texttt Z`` to ``y(t+h) \\in \\texttt Y`` for ``h = 1, \\dots, \\texttt{horizon}``.
"""
function train_filter(
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    vars::Union{Int, AbstractVector{Int}}=1:size(Y, 1),
    Δt::Union{Int, AbstractVector{Int}}=1,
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
    Δt = typeof(Δt) == Int ? (Δt:Δt) : sort(unique(Δt))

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

    return Filter(ρ_post, θ_opt, lml, kernel, m, M, vars, Δt, delta)
end
train_filter(
    Z::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
    Δt::Union{Int, AbstractVector{Int}}=1,
    delta::Bool=true,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    progress::Bool=true,
    kwargs...
) = train_filter(Z, y', Δt=Δt, delta=delta, θ_init=θ_init, kernel=kernel, δ=δ, progress=progress; kwargs...)


#=======================#
#= Filtering functions =#
#=======================#

filter(
    ρ_post::AbstractGPs.PosteriorGP,
    ϵ::Real,
    z::AbstractVector{<:Real},
    x::Real;
    δ::Real=1e-12
) = logpdf(ρ_post(z[:, 1:1], ϵ^2 + δ), [x])
filter(
    ρ_post::AbstractVector{<:AbstractGPs.PosteriorGP},
    ϵ::AbstractVector{<:Real},
    Z::AbstractMatrix{<:Real},
    x::AbstractVector{<:Real};
    δ::Real=1e-12
) = sum(filter.(ρ_post, ϵ, ColVecs(Z), x, δ=δ))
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
    δ::Real=1e-12
) = begin
    y = prop.delta ? x′ - x : x
    idx = findfirst(prop.vars .== var)
    filter(prop.model[idx], getindex.(prop.θ, :ϵ)[idx], z, y, δ=δ)
end
"""
    filter(filt::Filter, Z::AbstractMatrix{<:Real}, x′::Real; x, var, δ=1e-9)

Description `Z = [zₜ₋ₗ]ₗ`.
"""
filter(
    filt::Filter,
    Z::AbstractMatrix{<:Real},
    x′::Real;
    x::AbstractVector{<:Real},
    var::Int,
    δ::Real=1e-12
) = begin
    y = filt.delta ? x′ .- x : fill(x′, length(x))
    idx = findfirst(filt.vars .== var)
    filter(filt.model[idx, :], getindex.(filt.θ, :ϵ)[idx, :], Z, y, δ=δ)
end


#=========================#
#= Propagation functions =#
#=========================#

normalize(
    ρ_post::AbstractGPs.PosteriorGP,
    ϵ::Real,
    z::AbstractVector{<:Real};
    δ::Real=1e-12
) = Normal(
    mean(ρ_post(z[:, 1:1]))[1],
    sqrt(var(ρ_post(z[:, 1:1]))[1] + ϵ^2 + δ)
)
normalize(
    prop::Propagator,
    z::AbstractVector{<:Real};
    vars::Union{Int, AbstractVector{Int}}=prop.vars,
    δ::Real=1e-12
) = begin
    idx = prop.vars .∈ Ref(vars)
    normalize.(prop.model[idx], getindex.(prop.θ, :ϵ)[idx], Ref(z), δ=δ)
end
normalize(
    filt::Filter,
    Z::AbstractMatrix{<:Real};
    vars::Union{Int, AbstractVector{Int}}=filt.vars,
    δ::Real=1e-12
) = begin
    idx = filt.vars .∈ Ref(vars)
    hcat([
        normalize.(ρ[idx], ϵ[idx], Ref(z), δ=δ)
    for (ρ, ϵ, z) ∈ zip(eachcol(filt.model), eachcol(getindex.(filt.θ, :ϵ)), ColVecs(Z))]...)
end
function Statistics.mean(𝒩::AbstractVector{<:Normal{<:Real}})
    conv = 𝒩[1]
    n = length(𝒩)
    if n == 1 return conv end
    for i ∈ 2:n
        conv = convolve(conv, 𝒩[i])
    end
    return conv/n
end
mix(𝒩::AbstractVector{<:Normal{<:Real}}) = MixtureModel(𝒩)
"""
    propagate(prop::Propagator, z::AbstractVector{<:Real}, y::AbstractVector{<:Real},
    filt::Filter, Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}; agg, vars, δ)

Propagate function for filtered sampler. Propagate from `vars`-th element(s) of present data vector `y` and matrix `Y = [yₗ]ₗ`
    to future data vector `y′` via present phase vector `z` and matrix `Z = [zₗ]ₗ`.
"""
function propagate(
    prop::Propagator,
    z::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    filt::Filter,
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    agg::Function=mix,
    vars::Union{Int, AbstractVector{Int}}=prop.vars,
    δ::Real=1e-12
)
    𝒩_prop = normalize(prop, z, vars=vars, δ=δ)
    𝒩_prop = prop.delta ? 𝒩_prop .+ y[vars] : 𝒩_prop

    i_filt = intersect(vars, filt.vars)
    𝒩_filt = normalize(filt, Z, vars=i_filt, δ=δ)
    𝒩_filt = filt.delta ? 𝒩_filt .+ Y[i_filt, :] : 𝒩_filt

    y′ = fill(NaN, length(y))
    for i ∈ vars
        idx = i_filt .∈ i
        ρ = agg([𝒩_prop[i]; 𝒩_filt[idx, :]][:])
        y′[i] = rand(ρ)
    end

    return y′
end
