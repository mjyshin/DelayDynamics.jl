propagate(ρ_post::AbstractGPs.PosteriorGP, Z::AbstractMatrix{<:Real}, δ::Real=1e-12) = rand(ρ_post(Z, δ))[:]
propagate(ρ_post::AbstractGPs.PosteriorGP, z::AbstractVector{<:Real}, δ::Real=1e-12) = propagate(ρ_post, z[:, 1:1], δ)[1]
propagate(ρ_post::Vector{<:AbstractGPs.PosteriorGP}, z::AbstractVector{<:Real}, δ::Real=1e-12) = propagate.(ρ_post, Ref(z), δ)
propagate(ρ_post::Vector{<:AbstractGPs.PosteriorGP}, Z::AbstractMatrix{<:Real}, δ::Real=1e-12) = hcat(propagate.(ρ_post, Ref(Z), δ)...)'[:, :]
propagate(propagator::Propagator, Z::AbstractArray{<:Real}) = begin
    Z′ = propagate(propagator.model, Z, propagator.δ)
    propagator.magnitude ? Z′ : Z + Z′
end


# Naive sampling:
# - Dynamics ✔
# - Phase filter ✖
# - Data filter ✖
function sample_phase(
        Z0::AbstractMatrix{<:Real},
        propagator::Propagator;
        horizon::Int=1,
        n_samples::Int=1,
        δ::Real=1e-12,
        progress::Bool=true
    )
    dims = length(propagator.model)
    @assert size(Z0, 1) == dims

    Ẑ = zeros(dims, 1+horizon, n_samples)
    Ẑ[:, 1, :] = Z0[:, end] .+ δ*randn(dims, n_samples)    # add noise for stability

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # present states
        z = Ẑ[:, j, :]

        # sample future states
        z′ = propagate(propagator, z)

        # update output matrix
        Ẑ[:, j+1, :] = z′
        if progress next!(pm) end
    end

    return Ẑ
end


# Phase filtering:
# - Dynamics ✔
# - Phase filter ✔
# - Data filter ✖
function sample_phase(
        Z0::AbstractMatrix{<:Real},
        propagator::AbstractVector{<:AbstractGPs.PosteriorGP},
        filter::AbstractMatrix{<:AbstractGPs.PosteriorGP};
        horizon::Int=1,
        n_samples::Int=1,
        n_mcmc::Int=1,
        prop_mag::Bool=true,
        filt_mag::Bool=true,
        δ::Real=1e-12,
        progress::Bool=true
    )
    dims, past = size(filter)
    @assert size(Z0, 1) == dims
    @assert length(propagator) == dims

    Ẑ = zeros(dims, past+horizon, n_samples)
    Ẑ[:, 1:past, :] = Z0[:, end-(past-1):end] .+ δ*randn(dims, past, n_samples)    # add noise for stability

    pm = progress ? Progress(horizon) : nothing
    for j ∈ past:past+horizon-1
        # present states
        z = Ẑ[:, j, :]    # ∈ ℝ^(dims × n_samples)
        z_filter = Ẑ[:, j:-1:j-(past-1), :]    # ∈ ℝ^(dims × past × n_samples)

        # sample future states
        z′ = prop_mag ? propagate(propagator, z, δ) : z + propagate(propagator, z, δ)    # unfiltered samples
        for k ∈ 1:n_samples
            z_past = z[:, k]    # ∈ ℝ^dims
            z_past_filter = z_filter[:, :, k]    # ∈ ℝ^(dims × past)
            z′_latest = z′[:, k]    # inital sample ∈ ℝ^dims
            Δz_latest = prop_mag ? z′_latest : z′_latest - z_past    # ∈ ℝ^dims
            Δz_latest_filter = filt_mag ? hcat(fill(z′_latest, past)...) : z′_latest .- z_past_filter    # ∈ ℝ^(dims × past)

            ΔZ = [ρ(z_past[:, 1:1], δ) for ρ ∈ propagator]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            ΔZ_filter = hcat([[ρ(z[:, 1:1], δ) for ρ ∈ ρ_t] for (ρ_t, z) ∈ zip(eachcol(filter), eachcol(z_past_filter))]...)    # phase distributions
            logπ = [x -> logpdf(X, [x]) for X ∈ ΔZ_filter]    # phase densities ∈ ℝ^(dims × past)

            for i ∈ 1:dims
                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_propose_i = rand(ΔZ[i])[1]
                    z′_propose_i = prop_mag ? Δz_propose_i : z_past[i] + Δz_propose_i
                    Δz_propose_filter_i = filt_mag ? fill(z′_propose_i, past) : z′_propose_i .- z_past_filter[i, :]

                    logρ_propose = sum([logρ(Δz) for (logρ, Δz) ∈ zip(logπ[i, :], Δz_propose_filter_i)]) + logq[i](Δz_propose_i)
                    logρ_latest = sum([logρ(Δz) for (logρ, Δz) ∈ zip(logπ[i, :], Δz_latest_filter[i, :])]) + logq[i](Δz_latest[i])

                    α = min(1, exp(logρ_propose - logρ_latest))
                    if rand() < α
                        z′_latest[i] = z′_propose_i    # accept target
                        Δz_latest[i] = Δz_propose_i    # accept transition
                        Δz_latest_filter[i, :] = Δz_propose_filter_i
                    end
                end
            end
            z′[:, k] = z′_latest    # filtered k-th sample
        end

        # update output matrix
        Ẑ[:, j+1, :] = z′
        if progress next!(pm) end
    end

    return Ẑ[:, past:end, :]
end
sample_phase(
    Z0::AbstractMatrix{<:Real},
    propagator::AbstractVector{<:AbstractGPs.PosteriorGP},
    filter::AbstractVector{<:AbstractGPs.PosteriorGP};
    horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1,
    prop_mag::Bool=true, filt_mag::Bool=true,
    δ::Real=1e-12, progress::Bool=true
) = sample_phase(Z0, propagator, filter[:, 1:1],
    horizon=horizon, n_samples=n_samples, n_mcmc=n_mcmc, prop_mag=prop_mag, filt_mag=filt_mag, δ=δ, progress=progress
)


# Data filtering:
# - Dynamics ✔
# - Phase filter ✖
# - Data filter ✔
function sample_phase(
        Z0::AbstractMatrix{<:Real},
        propagator::Propagator,
        filter::Filter,
        embedding::Embedding;
        # idx::AbstractVector{Int}=1:size(filter, 1);
        horizon::Int=1,
        n_samples::Int=1,
        n_mcmc::Int=1,
        inv_trans::Union{Function, AbstractVector{<:Function}}=identity,
        δ::Real=1e-12,
        progress::Bool=true,
        data::AbstractMatrix{<:Real}=fill(NaN, length(filter.idx), horizon),
        ϵ::Real=1e-1
    )
    dims = length(propagator.model)    # phase dims
    @assert size(Z0, 1) == dims
    n_data, past = size(filter.model)    # data dims, filter horizon
    @assert length(filter.idx) == n_data
    inv_trans = typeof(inv_trans) <: Function ? fill(inv_trans, n_data) : inv_trans
    @assert length(inv_trans) == n_data
    @assert size(data, 1) == n_data

    Ẑ = zeros(dims, past+horizon, n_samples)
    Ẑ[:, 1:past, :] = Z0[:, end-(past-1):end] .+ δ*randn(dims, past, n_samples)    # add noise for stability
    Y = fill(NaN, n_data, horizon)
    Y[:, 1:min(size(data, 2), horizon)] = data[:, 1:min(size(data, 2), horizon)]

    pm = progress ? Progress(horizon) : nothing
    for j ∈ past:past+horizon-1
        # present states
        z = Ẑ[:, j, :]    # ∈ ℝ^(dims × n_samples)
        z_filter = Ẑ[:, j:-1:j-(past-1), :]    # ∈ ℝ^(dims × past × n_samples)

        # sample future states
        z′ = propagate(propagator, z)    # unfiltered samples
        y′ = decode(z′, embedding)    # decode to (transformed) data space
        y′ = ndims(y′) == 1 ? y′' : y′[filter.idx, :]    # ∈ ℝ^(n_data × n_samples)
        for k ∈ 1:n_samples
            z_past = z[:, k]    # ∈ ℝ^dims
            z_past_filter = z_filter[:, :, k]    # ∈ ℝ^(dims × past)
            z′_latest = z′[:, k]    # inital sample ∈ ℝ^dims
            Δz_latest = propagator.magnitude ? z′_latest : z′_latest - z_past    # ∈ ℝ^dims

            ΔZ = [ρ(z_past[:, 1:1], δ) for ρ ∈ propagator.model]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            Y_t = Y[:, j-(past-1)]
            Ŷ = hcat([
                [ρ(z[:, 1:1], δ) for ρ ∈ ρ_t]
            for (ρ_t, z) ∈ zip(eachcol(filter.model), eachcol(z_past_filter))]...)    # data distributions
            logπ = Function[x -> logpdf(X, [x]) for X ∈ Ŷ]    # data densities ∈ ℝ^(n_data × past)
            logπ[.!isnan.(Y_t), :] .= [x -> logpdf(Normal(y, abs(y)*ϵ), x) for y ∈ Y_t[.!isnan.(Y_t)]]

            logπ_latest = sum([
                sum([logρ(f(y)) for logρ ∈ logρ_n])
            for (logρ_n, f, y) ∈ zip(eachrow(logπ), inv_trans, y′[:, k])])    # ∈ ℝ^(n_data × past)

            for i ∈ 1:dims
                logq_latest_i = logq[i](Δz_latest[i])    # ∈ ℝ^dims

                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_propose_i = rand(ΔZ[i])[1]
                    z′_propose = z′_latest[:]    # ∈ ℝ^dims
                    z′_propose[i] = propagator.magnitude ? Δz_propose_i : z_past[i] + Δz_propose_i
                    y′_propose = decode(z′_propose, embedding)    # decode to data space
                    y′_propose = ndims(y′_propose) == 0 ? y′_propose : y′_propose[filter.idx]    # ∈ ℝ^n_data

                    logπ_propose = sum([
                        sum([logρ(f(y)) for logρ ∈ logρ_n])
                    for (logρ_n, f, y) ∈ zip(eachrow(logπ), inv_trans, y′_propose)])    # ∈ ℝ^(n_data × past)
                    logq_propose_i = logq[i](Δz_propose_i)

                    logρ_propose = logπ_propose + logq_propose_i
                    logρ_latest = logπ_latest + logq_latest_i

                    α = min(1, exp(logρ_propose - logρ_latest))
                    if rand() < α
                        z′_latest[i] = z′_propose[i]    # accept sample
                        logπ_latest = logπ_propose    # accept likelihood
                        logq_latest_i = logq_propose_i    # accept prior
                    end
                end
            end
            z′[:, k] = z′_latest    # filtered k-th sample
        end

        # update output matrix
        Ẑ[:, j+1, :] = z′
        if progress next!(pm) end
    end

    return Ẑ[:, past:end, :]
end
sample_phase(
    Z0::AbstractMatrix{<:Real},
    propagator::Propagator,
    filter::AbstractVector{<:AbstractGPs.PosteriorGP},
    embedding::Embedding, idx::Union{Int, AbstractVector{Int}}=1;
    horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1,
    inv_trans::Union{Function, AbstractVector{<:Function}}=identity,
    δ::Real=1e-12, progress::Bool=true,
    data::AbstractArray{<:Real}=fill(NaN, length(idx), horizon), ϵ::Real=1e-1
) = begin
    filter = typeof(idx) <: Int ? reshape(filter, 1, length(filter)) : filter[:, 1:1]
    data = typeof(data) <: AbstractVector ? typeof(idx) <: Int ? data' : data[:, 1:1] : data
    idx = typeof(idx) <: Int ? [idx] : idx
    sample_phase(Z0, propagator, filter, embedding, idx,
    horizon=horizon, n_samples=n_samples, n_mcmc=n_mcmc, inv_trans=inv_trans, δ=δ, progress=progress, data=data, ϵ=ϵ
)
end
sample_phase(
    Z0::AbstractMatrix{<:Real},
    propagator::Propagator,
    filter::AbstractGPs.PosteriorGP,
    embedding::Embedding, idx::Int=1;
    horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1,
    inv_trans::Function=identity,
    δ::Real=1e-12, progress::Bool=true,
    data::AbstractVector{<:Real}=fill(NaN, horizon), ϵ::Real=1e-1
) = sample_phase(Z0, propagator, [filter], embedding, [idx],
    horizon=horizon, n_samples=n_samples, n_mcmc=n_mcmc, inv_trans=inv_trans, δ=δ, progress=progress, data=data', ϵ=ϵ
)
