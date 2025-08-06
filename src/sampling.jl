propagate(ρ_post::AbstractGPs.PosteriorGP, Z::AbstractMatrix{<:Real}, δ::Real=1e-12) = rand(ρ_post(Z, δ))[:]
propagate(ρ_post::AbstractGPs.PosteriorGP, z::AbstractVector{<:Real}, δ::Real=1e-12) = propagate(ρ_post, z[:, 1:1], δ)[1]
propagate(ρ_post::Vector{<:AbstractGPs.PosteriorGP}, z::AbstractVector{<:Real}, δ::Real=1e-12) = propagate.(ρ_post, Ref(z), δ)
propagate(ρ_post::Vector{<:AbstractGPs.PosteriorGP}, Z::AbstractMatrix{<:Real}, δ::Real=1e-12) = hcat(propagate.(ρ_post, Ref(Z), δ)...)'[:, :]

# Naive sampling:
# - Dynamics ✔
# - Phase filter ✖
# - Data filter ✖
function sample_phase(
        Z_tr::AbstractMatrix{<:Real},
        propagator::Vector{<:AbstractGPs.PosteriorGP};
        horizon::Int=1,
        n_samples::Int=1,
        δ::Real=1e-12,
        progress::Bool=true,
        prop_mag::Bool=true
    )
    dims = length(propagator)
    @assert size(Z_tr, 1) == dims

    Ẑ = zeros(dims, 1+horizon, n_samples)
    Ẑ[:, 1, :] = Z_tr[:, end] .+ δ*randn(dims, n_samples)    # add noise for stability

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # present states
        z = Ẑ[:, j, :]

        # sample future states
        z′ = prop_mag ? propagate(propagator, z, δ) : z + propagate(propagator, z, δ)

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
        Z_tr::AbstractMatrix{<:Real},
        propagator::AbstractVector{<:AbstractGPs.PosteriorGP},
        filter::AbstractMatrix{<:AbstractGPs.PosteriorGP};
        horizon::Int=1,
        n_samples::Int=1,
        n_mcmc::Int=1,
        δ::Real=1e-12,
        progress::Bool=true,
        prop_mag::Bool=true,
        filt_mag::Bool=true
    )
    dims, τ = size(filter)
    @assert size(Z_tr, 1) == dims
    @assert length(propagator) == dims

    Ẑ = zeros(dims, τ+horizon, n_samples)
    Ẑ[:, 1:τ, :] = Z_tr[:, end-(τ-1):end] .+ δ*randn(dims, τ, n_samples)    # add noise for stability

    pm = progress ? Progress(horizon) : nothing
    for j ∈ τ:τ+horizon-1
        # present states
        z = Ẑ[:, j, :]    # ∈ ℝ^(dims × n_samples)
        z_filter = Ẑ[:, j:-1:j-(τ-1), :]    # ∈ ℝ^(dims × τ × n_samples)

        # sample future states
        z′ = prop_mag ? propagate(propagator, z, δ) : z + propagate(propagator, z, δ)    # unfiltered samples
        for k ∈ 1:n_samples
            z_past = z[:, k]    # ∈ ℝ^dims
            z_past_filter = z_filter[:, :, k]    # ∈ ℝ^(dims × τ)
            z′_latest = z′[:, k]    # inital sample ∈ ℝ^dims
            Δz_latest = prop_mag ? z′_latest : z′_latest - z_past    # ∈ ℝ^dims
            Δz_latest_filter = filt_mag ? hcat(fill(z′_latest, τ)...) : z′_latest .- z_past_filter    # ∈ ℝ^(dims × τ)

            ΔZ = [ρ(z_past[:, 1:1], δ) for ρ ∈ propagator]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            ΔZ_filter = hcat([[ρ(z[:, 1:1], δ) for ρ ∈ ρ_t] for (ρ_t, z) ∈ zip(eachcol(filter), eachcol(z_past_filter))]...)    # phase distributions
            logπ = [x -> logpdf(X, [x]) for X ∈ ΔZ_filter]    # phase densities ∈ ℝ^(dims × τ)

            for i ∈ 1:dims
                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_propose_i = rand(ΔZ[i])[1]
                    z′_propose_i = prop_mag ? Δz_propose_i : z_past[i] + Δz_propose_i
                    Δz_propose_filter_i = filt_mag ? fill(z′_propose_i, τ) : z′_propose_i .- z_past_filter[i, :]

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

    return Ẑ[:, τ:end, :]
end
sample_phase(
    Z_tr::AbstractMatrix{<:Real}, propagator::AbstractVector{<:AbstractGPs.PosteriorGP}, filter::AbstractVector{<:AbstractGPs.PosteriorGP};
    horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, δ::Real=1e-12, progress::Bool=true, prop_mag::Bool=true, filt_mag::Bool=true
) = sample_phase(Z_tr, propagator, filter[:, 1:1], horizon=horizon, n_samples=n_samples, n_mcmc=n_mcmc, δ=δ, progress=progress, prop_mag=prop_mag, filt_mag=filt_mag)

# Data filtering:
# - Dynamics ✔
# - Phase filter ✖
# - Data filter ✔
function sample_phase(
        Z_tr::AbstractMatrix{<:Real},
        propagator::AbstractVector{<:AbstractGPs.PosteriorGP},
        filter::AbstractMatrix{<:AbstractGPs.PosteriorGP},
        m::Int,
        pca::Union{PCA, AbstractVector{<:PCA}},
        idx::AbstractVector{Int}=1:size(filter, 1);
        horizon::Int=1,
        n_samples::Int=1,
        n_mcmc::Int=1,
        norm::Bool=true,
        inv_trans::Union{Function, AbstractVector{<:Function}}=identity,
        δ::Real=1e-12,
        progress::Bool=true,
        prop_mag::Bool=true
    )
    dims = length(propagator)
    @assert size(Z_tr, 1) == dims
    n_data, τ = size(filter)
    @assert length(idx) == n_data
    inv_trans = typeof(inv_trans) <: Function ? fill(inv_trans, n_data) : inv_trans
    @assert length(inv_trans) == n_data

    Ẑ = zeros(dims, τ+horizon, n_samples)
    Ẑ[:, 1:τ, :] = Z_tr[:, end-(τ-1):end] .+ δ*randn(dims, τ, n_samples)    # add noise for stability

    pm = progress ? Progress(horizon) : nothing
    for j ∈ τ:τ+horizon-1
        # present states
        z = Ẑ[:, j, :]    # ∈ ℝ^(dims × n_samples)
        z_filter = Ẑ[:, j:-1:j-(τ-1), :]    # ∈ ℝ^(dims × τ × n_samples)

        # sample future states
        z′ = prop_mag ? propagate(propagator, z, δ) : z + propagate(propagator, z, δ)    # unfiltered samples
        y′ = decode(z′, m, pca, norm=norm)    # decode to (transformed) data space
        y′ = ndims(y′) == 1 ? y′' : y′[idx, :]    # ∈ ℝ^(n_data × n_samples)
        for k ∈ 1:n_samples
            z_past = z[:, k]    # ∈ ℝ^dims
            z_past_filter = z_filter[:, :, k]    # ∈ ℝ^(dims × τ)
            z′_latest = z′[:, k]    # inital sample ∈ ℝ^dims
            Δz_latest = prop_mag ? z′_latest : z′_latest - z_past    # ∈ ℝ^dims

            ΔZ = [ρ(z_past[:, 1:1], δ) for ρ ∈ propagator]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            Y = hcat([[ρ(z[:, 1:1], δ) for ρ ∈ ρ_t] for (ρ_t, z) ∈ zip(eachcol(filter), eachcol(z_past_filter))]...)    # data distributions
            logπ = [x -> logpdf(X, [x]) for X ∈ Y]    # data densities ∈ ℝ^(n_data × τ)

            logπ_latest = sum([
                sum([logρ(f(y)) for logρ ∈ logρ_n])
            for (logρ_n, f, y) ∈ zip(eachrow(logπ), inv_trans, y′[:, k])])    # ∈ ℝ^(n_data × τ)

            for i ∈ 1:dims
                logq_latest_i = logq[i](Δz_latest[i])    # ∈ ℝ^dims

                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_propose_i = rand(ΔZ[i])[1]
                    z′_propose = z′_latest[:]    # ∈ ℝ^dims
                    z′_propose[i] = prop_mag ? Δz_propose_i : z_past[i] + Δz_propose_i
                    y′_propose = decode(z′_propose, m, pca, norm=norm)    # decode to data space
                    y′_propose = ndims(y′_propose) == 0 ? y′_propose : y′_propose[idx]    # ∈ ℝ^n_data

                    logπ_propose = sum([
                        sum([logρ(f(y)) for logρ ∈ logρ_n])
                    for (logρ_n, f, y) ∈ zip(eachrow(logπ), inv_trans, y′_propose)])    # ∈ ℝ^(n_data × τ)
                    logq_propose_i = logq[i](Δz_propose_i)

                    logρ_propose = logπ_propose + logq_propose_i
                    logρ_latest = logπ_latest + logq_latest_i

                    α = min(1, exp(logρ_propose - logρ_latest))
                    if rand() < α
                        z′_latest[i] = z′_propose[i]    # accept target
                        Δz_latest[i] = Δz_propose_i    # accept transition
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

    return Ẑ[:, τ:end, :]
end
sample_phase(
    Z_tr::AbstractMatrix{<:Real},
    propagator::AbstractVector{<:AbstractGPs.PosteriorGP},
    filter::AbstractVector{<:AbstractGPs.PosteriorGP},
    m::Int, pca::Union{PCA, AbstractVector{<:PCA}}, idx::Int=1;
    horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, norm::Bool=true, inv_trans::Function=identity,
    δ::Real=1e-12, progress::Bool=true, prop_mag::Bool=true
) = sample_phase(Z_tr, propagator, reshape(filter, 1, length(filter)), m, pca, [idx],
    horizon=horizon, n_samples=n_samples, n_mcmc=n_mcmc, norm=norm, inv_trans=inv_trans, δ=δ, progress=progress, prop_mag=prop_mag
)
# function sample_phase(
#         Z_tr::AbstractMatrix{<:Real},
#         propagator::AbstractVector{<:AbstractGPs.PosteriorGP},
#         filter::AbstractVector{<:AbstractGPs.PosteriorGP},
#         m::Int,
#         pca::PCA;
#         horizon::Int=1,
#         n_samples::Int=1,
#         n_mcmc::Int=1,
#         norm::Bool=true,
#         inv_trans::Function=identity,
#         δ::Real=1e-12,
#         progress::Bool=true,
#         prop_mag::Bool=true
#     )
#     dims, τ = length(propagator), length(filter)
#     @assert size(Z_tr, 1) == dims

#     Ẑ = zeros(dims, τ+horizon, n_samples)
#     Ẑ[:, 1:τ, :] = Z_tr[:, end-(τ-1):end] .+ δ*randn(dims, τ, n_samples)    # add noise for stability

#     pm = progress ? Progress(horizon) : nothing
#     for j ∈ τ:τ+horizon-1
#         # present states
#         z = Ẑ[:, j, :]    # ∈ ℝ^(dims × n_samples)
#         z_filter = Ẑ[:, j:-1:j-(τ-1), :]    # ∈ ℝ^(dims × τ × n_samples)

#         # sample future states
#         z′ = prop_mag ? propagate(propagator, z, δ) : z + propagate(propagator, z, δ)    # unfiltered samples
#         y′ = decode(z′, m, pca, norm=norm)    # decode to (transformed) data space
#         for k ∈ 1:n_samples
#             z_past = z[:, k]    # ∈ ℝ^dims
#             z_past_filter = z_filter[:, :, k]    # ∈ ℝ^(dims × τ)
#             z′_latest = z′[:, k]    # inital sample ∈ ℝ^dims
#             Δz_latest = prop_mag ? z′_latest : z′_latest - z_past    # ∈ ℝ^dims
#             y′_latest = y′[k]    # ∈ initial data ℝ

#             ΔZ = [ρ(z_past[:, 1:1], δ) for ρ ∈ propagator]    # transition distributions
#             logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

#             Y = [ρ(z[:, 1:1], δ) for (ρ, z) ∈ zip(filter, eachcol(z_past_filter))]    # data distributions
#             logπ = [x -> logpdf(X, [x]) for X ∈ Y]    # data densities ∈ ℝ^τ

#             for i ∈ 1:dims
#                 # run MCMC
#                 for _ ∈ 1:n_mcmc
#                     Δz_propose_i = rand(ΔZ[i])[1]
#                     z′_propose = z′_latest[:]
#                     z′_propose[i] = prop_mag ? Δz_propose_i : z_past[i] + Δz_propose_i
#                     y′_propose = decode(z′_propose, m, pca, norm=norm)    # decode to data space

#                     logρ_propose = sum([logρ(inv_trans(y′_propose)) for logρ ∈ logπ]) + logq[i](Δz_propose_i)
#                     logρ_latest = sum([logρ(inv_trans(y′_latest)) for logρ ∈ logπ]) + logq[i](Δz_latest[i])

#                     α = min(1, exp(logρ_propose - logρ_latest))
#                     if rand() < α
#                         z′_latest[i] = z′_propose[i]    # accept target
#                         Δz_latest[i] = Δz_propose_i    # accept transition
#                         y′_latest = y′_propose    # accept data
#                     end
#                 end
#             end
#             z′[:, k] = z′_latest    # filtered k-th sample
#         end

#         # update output matrix
#         Ẑ[:, j+1, :] = z′
#         if progress next!(pm) end
#     end

#     return Ẑ[:, τ:end, :]
# end
sample_phase(
    Z_tr::AbstractMatrix{<:Real}, propagator::AbstractVector{<:AbstractGPs.PosteriorGP}, filter::AbstractGPs.PosteriorGP, m::Int, pca::PCA;
    horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, norm::Bool=true, inv_trans::Function=identity, δ::Real=1e-12, progress::Bool=true, prop_mag::Bool=true
) = sample_phase(Z_tr, propagator, [filter], m, pca, horizon=horizon, n_samples=n_samples, n_mcmc=n_mcmc, norm=norm, inv_trans=inv_trans, δ=δ, progress=progress, prop_mag=prop_mag)
