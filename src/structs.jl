#====================#
#= Embedding struct =#
#====================#

struct Embedding
    d::Int
    τ::Int
    vars::AbstractVector{Int}
    std_data::Union{Nothing, ZScoreTransform}
    red_vars::Union{Nothing, Vector{<:PCA}, Vector{<:UMAP.UMAPResult}}
    std_vars::Union{Nothing, ZScoreTransform}
    red_phase::Union{Nothing, PCA, UMAP.UMAPResult}
    std_phase::Union{Nothing, ZScoreTransform}
    dims_data::Int
    dims_phase::Int
    kwargs_pca::NamedTuple
    kwargs_umap::NamedTuple
end


#=====================#
#= Propagator struct =#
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
        @assert length(vars) == length(unique(vars)) "Repeated variables."
        @assert length(vars) == length(model) == length(θ) == length(lml) "Variable mismatch."
        i = sortperm(vars)
        new(model[i], θ[i], lml[i], kernel, dims_phase, dims_data, vars[i], Δt, delta)
    end
end


#=================#
#= Filter struct =#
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


#====================#
#= Dynamics structs =#
#====================#

abstract type Dynamics end

struct PhaseDynamics <: Dynamics
    emb::Embedding
    prop::Propagator
    function PhaseDynamics(emb::Embedding, prop::Propagator)
        @assert emb.dims_data  == prop.dims_data  "Data dimensions mismatch."
        @assert emb.dims_phase == prop.dims_phase   "Phase dimensions mismatch."
        new(emb, prop)
    end
end

struct FilteredDynamics <: Dynamics
    phase::PhaseDynamics
    filt::Filter
    function FilteredDynamics(phase::PhaseDynamics, filt::Filter)
        @assert phase.emb.dims_data == filt.dims_data "Data dimensions mismatch."
        @assert phase.emb.dims_phase == filt.dims_phase "Phase dimensions mismatch."
        if phase.prop.delta == filt.delta && phase.prop.Δt ∈ filt.Δt
            if length(filt.Δt) == 1 return phase end
            Δt = filt.Δt .≠ phase.prop.Δt
            filt = Filter(
                filt.model[:, Δt],
                filt.θ[:, Δt],
                filt.lml[:, Δt],
                filt.kernel,
                filt.dims_phase,
                filt.dims_data,
                filt.vars,
                filt.Δt[Δt],
                filt.delta
            )
        end
        new(phase, filt)
    end
end


#=====================#
#= Statistics struct =#
#=====================#

struct Stats
    μ::Union{Real, AbstractVecOrMat{<:Real}}
    σ::Union{Real, AbstractVecOrMat{<:Real}}
    m::Union{Real, AbstractVecOrMat{<:Real}}
    l::AbstractArray{<:Real}
    u::AbstractArray{<:Real}
    n_samples::Int
    sig::AbstractVector{<:Real}
    function Stats(
        μ::Union{Real, AbstractVecOrMat{<:Real}},
        σ::Union{Real, AbstractVecOrMat{<:Real}},
        m::Union{Real, AbstractVecOrMat{<:Real}},
        l::AbstractArray{<:Real},
        u::AbstractArray{<:Real},
        n_samples::Int,
        sig::AbstractVector{<:Real}
    )
        @assert size(μ) == size(σ) == size(m) && size(l) == size(u) && ndims(m)+1 == ndims(l)  "Data size mismatch."
        if ndims(m) == 2
            @assert size(m) == size(l)[1:2] "Data size mismatch."
        elseif ndims(m) == 1
            @assert length(m) == size(l)[1] "Data size mismatch."
        end
        @assert size(l)[end] == size(u)[end] == length(sig) "Incomplete PIs."
        @assert n_samples > 0 "Invalid sample size."
        @assert length(sig) == length(unique(sig)) "Repeated PIs."
        @assert all(0 .< sig .≤ 1) "Invalid percentile(s)."
        new(μ, σ, m, l, u, n_samples, sig)
    end
end


#===================#
#= Forecast struct =#
#===================#

struct Forecast
    samples::AbstractArray{<:Real}
    stats::Stats
    function Forecast(samples::AbstractArray{<:Real}, stats::Stats)
        @assert 2 ≤ ndims(samples) ≤ 3 "Invalid data dimensions."
        @assert ndims(samples) == ndims(stats.l) "Data dimensions mismatch."
        @assert size(samples)[end] == stats.n_samples "Sample size mismatch."
        new(samples, stats)
    end
end
