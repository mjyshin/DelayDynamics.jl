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


#======================#
#= Propagator structs =#
#======================#

abstract type Propagator end

struct DeltaPropagator <: Propagator
    model::Matrix{<:AbstractGPs.PosteriorGP}
    θ::Matrix{<:NamedTuple}
    lml::Matrix{<:Real}
    kernel::Kernel
    dims_data::Int
    dims_phase::Int
    vars::AbstractVector{Int}
    Δt::AbstractVector{Int}
    function DeltaPropagator(
        model::Matrix{<:AbstractGPs.PosteriorGP},
        θ::Matrix{<:NamedTuple},
        lml::Matrix{<:Real},
        kernel::Kernel,
        dims_data::Int,
        dims_phase::Int,
        vars::AbstractVector{Int},
        Δt::AbstractVector{Int},
    )
        @assert length(vars) == length(unique(vars)) "Repeated variables."
        @assert all(vars .> 0) "Invalid variables."
        @assert length(Δt) == length(unique(Δt)) "Repeated time lags."
        @assert all(Δt .> 0) "Invalid time lags."
        @assert size(model) == size(θ) == size(lml) == (length(vars), length(Δt)) "Model size mismatch."
        i, j = sortperm(vars), sortperm(Δt)
        new(model[i, j], θ[i, j], lml[i, j], kernel, dims_data, dims_phase, vars[i], Δt[j])
    end
end

struct DataPropagator <: Propagator
    model::Matrix{<:AbstractGPs.PosteriorGP}
    θ::Matrix{<:NamedTuple}
    lml::Matrix{<:Real}
    kernel::Kernel
    dims_data::Int
    dims_phase::Int
    vars::AbstractVector{Int}
    Δt::AbstractVector{Int}
    function DataPropagator(
        model::Matrix{<:AbstractGPs.PosteriorGP},
        θ::Matrix{<:NamedTuple},
        lml::Matrix{<:Real},
        kernel::Kernel,
        dims_data::Int,
        dims_phase::Int,
        vars::AbstractVector{Int},
        Δt::AbstractVector{Int},
    )
        @assert length(vars) == length(unique(vars)) "Repeated variables."
        @assert all(vars .> 0) "Invalid variables."
        @assert length(Δt) == length(unique(Δt)) "Repeated time lags."
        @assert all(Δt .> 0) "Invalid time lags."
        @assert size(model) == size(θ) == size(lml) == (length(vars), length(Δt)) "Model size mismatch."
        i, j = sortperm(vars), sortperm(Δt)
        new(model[i, j], θ[i, j], lml[i, j], kernel, dims_data, dims_phase, vars[i], Δt[j])
    end
end

struct JointPropagator <: Propagator
    delta::DeltaPropagator
    data::DataPropagator
    dims_data::Int
    dims_phase::Int
    vars::AbstractVector{Int}
    Δt::AbstractVector{Int}
    function JointPropagator(
        delta::DeltaPropagator,
        data::DataPropagator,
        dims_data::Int,
        dims_phase::Int,
        vars::AbstractVector{Int},
        Δt::AbstractVector{Int},
    )
        @assert delta.dims_data == data.dims_data "Data dimensions mismatch."
        @assert delta.dims_phase == data.dims_phase "Phase dimensions mismatch."
        @assert union(delta.vars, data.vars) == vars "Invalid variables."
        @assert union(delta.Δt, data.Δt) == Δt "Invalid time lags."
        new(delta, data, dims_data, dims_phase, vars, Δt)
    end
end
JointPropagator(delta::DeltaPropagator, data::DataPropagator) = begin
    JointPropagator(delta, data, delta.dims_data, delta.dims_phase, union(delta.vars, data.vars), union(delta.Δt, data.Δt))
end
JointPropagator(data::DataPropagator, delta::DeltaPropagator) = JointPropagator(delta, data)


#===================#
#= Dynamics struct =#
#===================#

struct Dynamics
    emb::Embedding
    prop::Propagator
    dims_data::Int
    dims_phase::Int
    function Dynamics(emb::Embedding, prop::Propagator, dims_data::Int, dims_phase::Int)
        @assert dims_data == emb.dims_data  == prop.dims_data "Data dimensions mismatch."
        @assert dims_phase == emb.dims_phase == prop.dims_phase "Phase dimensions mismatch."
        new(emb, prop, dims_data, dims_phase)
    end
end
Dynamics(emb::Embedding, prop::Propagator) = Dynamics(emb, prop, emb.dims_data, emb.dims_phase)
Dynamics(prop::Propagator, emb::Embedding) = Dynamics(emb, prop)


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
