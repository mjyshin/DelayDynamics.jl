propagate(ρ_post::AbstractGPs.PosteriorGP, Z::AbstractMatrix{<:Real}, δ::Real=1e-12) = rand(ρ_post(Z, δ))[:]
propagate(ρ_post::AbstractGPs.PosteriorGP, z::AbstractVector{<:Real}, δ::Real=1e-12) = propagate(ρ_post, z[:, 1:1], δ)[1]
propagate(ρ_post::Vector{<:AbstractGPs.PosteriorGP}, z::AbstractVector{<:Real}, δ::Real=1e-12) = propagate.(ρ_post, Ref(z), δ)
propagate(ρ_post::Vector{<:AbstractGPs.PosteriorGP}, Z::AbstractMatrix{<:Real}, δ::Real=1e-12) = hcat(propagate.(ρ_post, Ref(Z), δ)...)'[:, :]

# Naive sampling:
# - Dynamics ✔
# - Phase filter ✖
# - Data filter ✖
function sample_phase(
        z0::AbstractVector{<:Real}, dynamics::Vector{<:AbstractGPs.PosteriorGP};
        horizon::Int=1, n_samples::Int=1, δ::Real=1e-12, progress::Bool=true, magnitude::Bool=false
    )
    dims = length(z0)
    @assert length(dynamics) == dims

    Ẑ = zeros(dims, horizon+1, n_samples)
    Ẑ[:, 1, :] = z0 .+ δ*randn(dims, n_samples)    # add noise for stability

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # present states
        z = Ẑ[:, j, :]

        # sample future states
        z′ = magnitude ? propagate(dynamics, z, δ) : z + propagate(dynamics, z, δ)

        # update output matrix
        Ẑ[:, j+1, :] = z′
        if progress next!(pm) end
    end

    return Ẑ
end
function sample_phase(
        Z_tr::AbstractMatrix{<:Real}, dynamics::Matrix{<:AbstractGPs.PosteriorGP};
        horizon::Int=1, n_samples::Int=1, δ::Real=1e-12, progress::Bool=true, magnitude::Bool=false
    )
    dims, τ = size(dynamics)
    @assert size(Z_tr, 1) == dims

    Ẑ = zeros(dims, τ+horizon, n_samples)
    Ẑ[:, 1:τ, :] = Z_tr[:, end-(τ-1):end] .+ δ*randn(dims, τ, n_samples)    # add noise for stability

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # present states
        z = Ẑ[:, j, :]

        # sample future states
        j_τ = mod(j-1, τ) + 1
        z′ = magnitude ? propagate(dynamics[:, j_τ], z, δ) : z + propagate(dynamics[:, j_τ], z, δ)

        # update output matrix
        Ẑ[:, j+τ, :] = z′
        if progress next!(pm) end
    end

    return Ẑ[:, τ:end, :]
end
function sample_phase(
        Z_tr::AbstractMatrix{<:Real}, dynamics::Vector{<:AbstractGPs.PosteriorGP};
        horizon::Int=1, n_samples::Int=1, δ::Real=1e-12, progress::Bool=true, magnitude::Bool=false
    )
    dims = length(dynamics)
    @assert size(Z_tr, 1) == dims

    Ẑ = zeros(dims, 1+horizon, n_samples)
    Ẑ[:, 1, :] = Z_tr[:, end] .+ δ*randn(dims, n_samples)    # add noise for stability

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # present states
        z = Ẑ[:, j, :]

        # sample future states
        z′ = magnitude ? propagate(dynamics, z, δ) : z + propagate(dynamics, z, δ)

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
        z0::AbstractVector{<:Real}, dynamics::AbstractVector{<:AbstractGPs.PosteriorGP}, phase_filter::AbstractMatrix{<:AbstractGPs.PosteriorGP};
        horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, δ::Real=1e-12, progress::Bool=true
    )
    dims = length(z0)
    @assert length(dynamics) == dims
    @assert size(phase_filter, 1) == dims
    @assert size(phase_filter, 2) ≥ horizon

    Ẑ = zeros(dims, horizon+1, n_samples)
    Ẑ[:, 1, :] = z0 .+ δ*randn(dims, n_samples)    # add noise for stability
    phase_filter = [ρ(Ẑ[:, 1:1, 1], δ) for ρ ∈ phase_filter]

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # present states
        z = Ẑ[:, j, :]

        # sample future states
        z′ = z + propagate(dynamics, z, δ)    # unfiltered samples
        for i ∈ 1:dims
            Z′ = phase_filter[i, j]    # target distribution
            logπ = z′ -> logpdf(Z′, [z′])    # target density

            for k ∈ 1:n_samples
                ΔZ = dynamics[i](z[:, k:k], δ)    # transition distribution
                logq = Δz -> logpdf(ΔZ, [Δz])    # transition density

                z_past = z[i, k]
                z′_latest = z′[i, k]    # inital sample
                Δz_latest = z′_latest - z_past

                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_prop = rand(ΔZ)[1]
                    z′_prop = z_past + Δz_prop
                    α = min(1, exp(logπ(z′_prop) + logq(Δz_prop) - (logπ(z′_latest) + logq(Δz_latest))))
                    if rand() < α
                        z′_latest = z′_prop    # accept target
                        Δz_latest = Δz_prop    # accept transition
                    end
                end
                z′[i, k] = z′_latest    # filtered k-th sample for i-th variable
            end
        end

        # update output matrix
        Ẑ[:, j+1, :] = z′
        if progress next!(pm) end
    end

    return Ẑ
end
function sample_phase(
        z0::AbstractVector{<:Real}, dynamics::Vector{<:AbstractGPs.PosteriorGP}, phase_filter::Vector{<:AbstractGPs.PosteriorGP};
        horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, δ::Real=1e-12, progress::Bool=true
    )
    dims = length(z0)
    @assert length(dynamics) == dims
    @assert length(phase_filter) ≥ horizon

    Ẑ = zeros(dims, horizon+1, n_samples)
    Ẑ[:, 1, :] = z0 .+ δ*randn(dims, n_samples)    # add noise for stability

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # present states
        z = Ẑ[:, j, :]

        # sample future states
        z′ = z + propagate(dynamics, z, δ)    # unfiltered samples
        for i ∈ 1:dims
            for k ∈ 1:n_samples
                ΔZ = dynamics[i](z[:, k:k], δ)    # transition distribution
                logq = Δz -> logpdf(ΔZ, [Δz])    # transition density

                Z′ = phase_filter[i](z[:, k:k], δ)    # target distribution
                logπ = z′ -> logpdf(Z′, [z′])    # target density

                z_past = z[i, k]
                z′_latest = z′[i, k]    # inital sample
                Δz_latest = z′_latest - z_past

                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_prop = rand(ΔZ)[1]
                    z′_prop = z_past + Δz_prop
                    α = min(1, exp(logπ(z′_prop) + logq(Δz_prop) - (logπ(z′_latest) + logq(Δz_latest))))
                    if rand() < α
                        z′_latest = z′_prop    # accept target
                        Δz_latest = Δz_prop    # accept transition
                    end
                end
                z′[i, k] = z′_latest    # filtered k-th sample for i-th variable
            end
        end

        # update output matrix
        Ẑ[:, j+1, :] = z′
        if progress next!(pm) end
    end

    return Ẑ
end

# Experimental (!!!)
function sample_phase(
        Z_tr::AbstractMatrix{<:Real}, dynamics::AbstractMatrix{<:AbstractGPs.PosteriorGP}, filter::AbstractVector{<:AbstractGPs.PosteriorGP};
        horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, δ::Real=1e-12, progress::Bool=true, magnitude::Bool=false, magnitude_filter::Bool=false
    )
    dims, τ = size(dynamics)
    @assert size(Z_tr, 1) == dims
    @assert length(filter) == dims

    Ẑ = zeros(dims, τ+horizon, n_samples)
    Ẑ[:, 1:τ, :] = Z_tr[:, end-(τ-1):end] .+ δ*randn(dims, τ, n_samples)    # add noise for stability

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # present states
        z = Ẑ[:, j, :]
        z_filter = Ẑ[:, j+(τ-1), :]

        # sample future states
        j_τ = mod(j-1, τ) + 1
        z′ = magnitude ? propagate(dynamics[:, j_τ], z, δ) : z + propagate(dynamics[:, j_τ], z, δ)    # unfiltered samples
        for k ∈ 1:n_samples
            z_past = z[:, k]
            z_past_filter = z_filter[:, k]
            z′_latest = z′[:, k]    # inital sample
            Δz_latest = magnitude ? z′_latest : z′_latest - z_past
            Δz_latest_filter = magnitude_filter ? z′_latest : z′_latest - z_past_filter

            ΔZ = [ρ(z_past[:, 1:1], δ) for ρ ∈ dynamics[:, j_τ]]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            ΔZ_filter = [ρ(z_past_filter[:, 1:1], δ) for ρ ∈ filter]    # phase distributions
            logπ = [x -> logpdf(X, [x]) for X ∈ ΔZ_filter]    # phase densities

            for i ∈ 1:dims
                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_prop_i = rand(ΔZ[i])[1]
                    z′_prop_i = magnitude ? Δz_prop_i : z_past[i] + Δz_prop_i
                    Δz_prop_i_filter = magnitude_filter ? z′_prop_i : z′_prop_i - z_past_filter[i]

                    α = min(1, exp(logπ[i](Δz_prop_i_filter) + logq[i](Δz_prop_i) - (logπ[i](Δz_latest_filter[i]) + logq[i](Δz_latest[i]))))
                    if rand() < α
                        z′_latest[i] = z′_prop_i    # accept target
                        Δz_latest[i] = Δz_prop_i    # accept transition
                        Δz_latest_filter[i] = Δz_prop_i_filter
                    end
                end
            end
            z′[:, k] = z′_latest    # filtered k-th sample
        end

        # update output matrix
        Ẑ[:, j+τ, :] = z′
        if progress next!(pm) end
    end

    return Ẑ[:, τ:end, :]
end
function sample_phase(
        Z_tr::AbstractMatrix{<:Real}, dynamics::AbstractVector{<:AbstractGPs.PosteriorGP}, filter::AbstractMatrix{<:AbstractGPs.PosteriorGP};
        horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, δ::Real=1e-12, progress::Bool=true, magnitude::Bool=false, magnitude_filter::Bool=true
    )
    dims, τ = size(filter)
    @assert size(Z_tr, 1) == dims
    @assert length(dynamics) == dims

    Ẑ = zeros(dims, τ+horizon, n_samples)
    Ẑ[:, 1:τ, :] = Z_tr[:, end-(τ-1):end] .+ δ*randn(dims, τ, n_samples)    # add noise for stability

    pm = progress ? Progress(horizon) : nothing
    for j ∈ τ:τ+horizon-1
        # present states
        z = Ẑ[:, j, :]    # ∈ ℝ^(dims × n_samples)
        z_filter = Ẑ[:, j:-1:j-(τ-1), :]    # ∈ ℝ^(dims × τ × n_samples)

        # sample future states
        z′ = magnitude ? propagate(dynamics, z, δ) : z + propagate(dynamics, z, δ)    # unfiltered samples
        for k ∈ 1:n_samples
            z_past = z[:, k]    # ∈ ℝ^dims
            z_past_filter = z_filter[:, :, k]    # ∈ ℝ^(dims × τ)
            z′_latest = z′[:, k]    # inital sample ∈ ℝ^dims
            Δz_latest = magnitude ? z′_latest : z′_latest - z_past    # ∈ ℝ^dims
            Δz_latest_filter = magnitude_filter ? hcat(fill(z′_latest, τ)...) : z′_latest .- z_past_filter    # ∈ ℝ^(dims × τ)

            ΔZ = [ρ(z_past[:, 1:1], δ) for ρ ∈ dynamics]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            ΔZ_filter = hcat([[ρ(z[:, 1:1], δ) for ρ ∈ ρ_t] for (ρ_t, z) ∈ zip(eachcol(filter), eachcol(z_past_filter))]...)    # phase distributions
            logπ = [x -> logpdf(X, [x]) for X ∈ ΔZ_filter]    # phase densities ∈ ℝ^(dims × τ)

            for i ∈ 1:dims
                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_prop_i = rand(ΔZ[i])[1]
                    z′_prop_i = magnitude ? Δz_prop_i : z_past[i] + Δz_prop_i
                    Δz_prop_filter_i = magnitude_filter ? fill(z′_prop_i, τ) : z′_prop_i .- z_past_filter[i, :]

                    logρ_prop = sum([logρ(Δz) for (logρ, Δz) ∈ zip(logπ[i, :], Δz_prop_filter_i)]) + logq[i](Δz_prop_i)
                    logρ_latest = sum([logρ(Δz) for (logρ, Δz) ∈ zip(logπ[i, :], Δz_latest_filter[i, :])]) + logq[i](Δz_latest[i])

                    α = min(1, exp(logρ_prop - logρ_latest))
                    if rand() < α
                        z′_latest[i] = z′_prop_i    # accept target
                        Δz_latest[i] = Δz_prop_i    # accept transition
                        Δz_latest_filter[i, :] = Δz_prop_filter_i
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
    Z_tr::AbstractMatrix{<:Real}, dynamics::AbstractVector{<:AbstractGPs.PosteriorGP}, filter::AbstractVector{<:AbstractGPs.PosteriorGP};
    horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, δ::Real=1e-12, progress::Bool=true, magnitude::Bool=false, magnitude_filter::Bool=true
) = sample_phase(Z_tr, dynamics, filter[:, 1:1], horizon=horizon, n_samples=n_samples, n_mcmc=n_mcmc, δ=δ, progress=progress, magnitude=magnitude, magnitude_filter=magnitude_filter)

# Data filtering:
# - Dynamics ✔
# - Phase filter ✖
# - Data filter ✔
function sample_phase(
        z0::AbstractVector{<:Real}, dynamics::Vector{<:AbstractGPs.PosteriorGP}, data_filter::Vector{<:AbstractGPs.PosteriorGP}, pca::PCA;
        horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, norm::Bool=false, inv_trans::Function=identity, δ::Real=1e-12, progress::Bool=true,
        magnitude::Bool=false
    )
    dims = length(z0)
    @assert length(dynamics) == dims
    @assert length(data_filter) ≥ horizon

    Ẑ = zeros(dims, horizon+1, n_samples)
    Ẑ[:, 1, :] = z0 .+ δ*randn(dims, n_samples)    # add noise for stability
    data_filter = [ρ(Ẑ[:, 1:1, 1], δ) for ρ ∈ data_filter]

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # present states
        z = Ẑ[:, j, :]

        Y = data_filter[j]    # data distribution
        logπ_y = y -> logpdf(Y, [y])    # data density

        # sample future states
        z′ = magnitude ? propagate(dynamics, z, δ) : z + propagate(dynamics, z, δ)    # unfiltered samples
        for k ∈ 1:n_samples
            z_past = z[:, k]
            z′_latest = z′[:, k]    # inital sample
            Δz_latest = magnitude ? z′_latest : z′_latest - z_past
            y′_latest = inv_trans(decode(z′_latest, pca, norm=norm))    # decode to data space

            ΔZ = [ρ(z[:, k:k], δ) for ρ ∈ dynamics]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            for i ∈ 1:dims
                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_prop_i = rand(ΔZ[i])[1]
                    z′_prop = z′_latest[:]
                    z′_prop[i] = magnitude ? Δz_prop_i : z_past[i] + Δz_prop_i
                    y′_prop = inv_trans(decode(z′_prop, pca, norm=norm))    # decode to data space

                    α = min(1, exp(logπ_y(y′_prop) + logq[i](Δz_prop_i) - (logπ_y(y′_latest) + logq[i](Δz_latest[i]))))
                    if rand() < α
                        z′_latest[i] = z′_prop[i]    # accept target
                        Δz_latest[i] = Δz_prop_i    # accept transition
                        y′_latest = y′_prop    # accept data
                    end
                end
            end
            z′[:, k] = z′_latest    # filtered k-th sample
        end

        # update output matrix
        Ẑ[:, j+1, :] = z′
        if progress next!(pm) end
    end

    return Ẑ
end
function sample_phase(
        z0::AbstractVector{<:Real}, dynamics::Vector{<:AbstractGPs.PosteriorGP}, data_filter::AbstractGPs.PosteriorGP, pca::PCA;
        horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, norm::Bool=false, inv_trans::Function=identity, δ::Real=1e-12, progress::Bool=true,
        magnitude::Bool=false
    )
    dims = length(z0)
    @assert length(dynamics) == dims

    Ẑ = zeros(dims, horizon+1, n_samples)
    Ẑ[:, 1, :] = z0 .+ δ*randn(dims, n_samples)    # add noise for stability

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # present states
        z = Ẑ[:, j, :]

        # sample future states
        z′ = magnitude ? propagate(dynamics, z, δ) : z + propagate(dynamics, z, δ)    # unfiltered samples
        for k ∈ 1:n_samples
            z_past = z[:, k]
            z′_latest = z′[:, k]    # inital sample
            Δz_latest = magnitude ? z′_latest : z′_latest - z_past
            y′_latest = inv_trans(decode(z′_latest, pca, norm=norm))    # decode to data space

            ΔZ = [ρ(z[:, k:k], δ) for ρ ∈ dynamics]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            Y = data_filter(z[:, k:k], δ)    # data distribution
            logπ_y = y -> logpdf(Y, [y])    # data density

            for i ∈ 1:dims
                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_prop_i = rand(ΔZ[i])[1]
                    z′_prop = z′_latest[:]
                    z′_prop[i] = magnitude ? Δz_prop_i : z_past[i] + Δz_prop_i
                    y′_prop = inv_trans(decode(z′_prop, pca, norm=norm))    # decode to data space

                    α = min(1, exp(logπ_y(y′_prop) + logq[i](Δz_prop_i) - (logπ_y(y′_latest) + logq[i](Δz_latest[i]))))
                    if rand() < α
                        z′_latest[i] = z′_prop[i]    # accept target
                        Δz_latest[i] = Δz_prop_i    # accept transition
                        y′_latest = y′_prop    # accept data
                    end
                end
            end
            z′[:, k] = z′_latest    # filtered k-th sample
        end

        # update output matrix
        Ẑ[:, j+1, :] = z′
        if progress next!(pm) end
    end

    return Ẑ
end

# Experimental (!!!)
function sample_phase(
        Z_tr::AbstractMatrix{<:Real}, dynamics::Matrix{<:AbstractGPs.PosteriorGP}, data_filter::Vector{<:AbstractGPs.PosteriorGP}, pca::PCA;
        horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, norm::Bool=false, inv_trans::Function=identity, δ::Real=1e-12, progress::Bool=true,
        magnitude::Bool=false
    )
    dims, τ = size(dynamics)
    @assert size(Z_tr, 1) == dims
    @assert length(data_filter) == τ

    Ẑ = zeros(dims, τ+horizon, n_samples)
    Ẑ[:, 1:τ, :] = Z_tr[:, end-(τ-1):end] .+ δ*randn(dims, τ, n_samples)    # add noise for stability

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # present states
        z = Ẑ[:, j, :]
        z_filter = Ẑ[:, j+(τ-1), :]

        # sample future states
        j_τ = mod(j-1, τ) + 1
        jm1_τ = mod(j-1-1, τ) + 1
        z′ = magnitude ? propagate(dynamics[:, j_τ], z, δ) : z + propagate(dynamics[:, j_τ], z, δ)    # unfiltered samples
        for k ∈ 1:n_samples
            z_past = z[:, k]
            z′_latest = z′[:, k]    # inital sample
            Δz_latest = magnitude ? z′_latest : z′_latest - z_past
            y′_latest = decode(z′_latest, pca, norm=norm)    # decode to data space

            ΔZ = [ρ(z[:, k:k], δ) for ρ ∈ dynamics[:, j_τ]]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            Y = data_filter[jm1_τ](z_filter[:, k:k], δ)    # data distribution
            logπ = y -> logpdf(Y, [y])    # data density

            for i ∈ 1:dims
                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_prop_i = rand(ΔZ[i])[1]
                    z′_prop = z′_latest[:]
                    z′_prop[i] = magnitude ? Δz_prop_i : z_past[i] + Δz_prop_i
                    y′_prop = decode(z′_prop, pca, norm=norm)    # decode to data space

                    α = min(1, exp(logπ(inv_trans(y′_prop)) + logq[i](Δz_prop_i) - (logπ(inv_trans(y′_latest)) + logq[i](Δz_latest[i]))))
                    if rand() < α
                        z′_latest[i] = z′_prop[i]    # accept target
                        Δz_latest[i] = Δz_prop_i    # accept transition
                        y′_latest = y′_prop    # accept data
                    end
                end
            end
            z′[:, k] = z′_latest    # filtered k-th sample
        end

        # update output matrix
        Ẑ[:, j+τ, :] = z′
        if progress next!(pm) end
    end

    return Ẑ[:, τ:end, :]
end
function sample_phase(
        Z_tr::AbstractMatrix{<:Real}, y_tr::AbstractVector{<:Real}, dynamics::Matrix{<:AbstractGPs.PosteriorGP}, filter::Vector{<:AbstractGPs.PosteriorGP}, pca::PCA;
        horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, norm::Bool=false, δ::Real=1e-12, progress::Bool=true, magnitude::Bool=false
    )
    dims, τ = size(dynamics)
    @assert size(Z_tr, 2) == length(y_tr)
    @assert size(Z_tr, 1) == dims
    @assert length(filter) == τ

    Ẑ = zeros(dims, τ+horizon, n_samples)
    Ẑ[:, 1:τ, :] = Z_tr[:, end-(τ-1):end] .+ δ*randn(dims, τ, n_samples)    # add noise for stability

    ŷ = zeros(τ+horizon, n_samples)
    ŷ[1:τ, :] .= y_tr[1:τ]

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # present states
        z = Ẑ[:, j, :]
        z_filter = Ẑ[:, j+(τ-1), :]
        y_filter = ŷ[j+(τ-1), :]

        # sample future states
        j_τ = mod(j-1, τ) + 1
        jm1_τ = mod(j-1-1, τ) + 1
        z′ = magnitude ? propagate(dynamics[:, j_τ], z, δ) : z + propagate(dynamics[:, j_τ], z, δ)    # unfiltered samples
        y′ = decode(z′, pca, norm=norm)    # decode to data space
        for k ∈ 1:n_samples
            z_past = z[:, k]
            z′_latest = z′[:, k]    # inital sample
            Δz_latest = magnitude ? z′_latest : z′_latest - z_past

            y_past = y_filter[k]
            y′_latest = y′[k]
            Δy_latest = y′_latest - y_past

            ΔZ = [ρ(z[:, k:k], δ) for ρ ∈ dynamics[:, j_τ]]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            ΔY = filter[jm1_τ](z_filter[:, k:k], δ)    # data jump distribution
            logπ = Δy -> logpdf(ΔY, [Δy])    # data jump density

            for i ∈ 1:dims
                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_prop_i = rand(ΔZ[i])[1]
                    z′_prop = z′_latest[:]
                    z′_prop[i] = magnitude ? Δz_prop_i : z_past[i] + Δz_prop_i
                    y′_prop = decode(z′_prop, pca, norm=norm)    # decode to data space
                    Δy_prop = y′_prop - y_past

                    α = min(1, exp(logπ(Δy_prop) + logq[i](Δz_prop_i) - (logπ(Δy_latest) + logq[i](Δz_latest[i]))))
                    if rand() < α
                        z′_latest[i] = z′_prop[i]    # accept target
                        Δz_latest[i] = Δz_prop_i    # accept transition
                        y′_latest = y′_prop    # accept data
                        Δy_latest = Δy_prop    # accept data jump
                    end
                end
            end
            z′[:, k] = z′_latest    # filtered k-th sample
            y′[k] = y′_latest
        end

        # update output matrix
        Ẑ[:, j+τ, :] = z′
        ŷ[j+τ, :] = y′
        if progress next!(pm) end
    end

    return Ẑ[:, τ:end, :], ŷ[τ:end, :]
end
function sample_phase(
        z0::AbstractVector{<:Real}, dynamics::Vector{<:AbstractGPs.PosteriorGP}, data_filter::AbstractGPs.PosteriorGP, rate_filter::AbstractGPs.PosteriorGP, pca::PCA, y0::Real=nothing;
        horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, norm::Bool=false, inv_trans::Function=identity, δ::Real=1e-12, progress::Bool=true, magnitude::Bool=false
    )
    dims = length(z0)
    @assert length(dynamics) == dims

    Ẑ = zeros(dims, horizon+1, n_samples)
    Ẑ[:, 1, :] = z0 .+ δ*randn(dims, n_samples)    # add noise for stability

    Ŷ = zeros(horizon+1, n_samples)
    Ŷ[1, :] = (isnothing(y0) ? decode(z0, pca) : y0) .+ δ*randn(n_samples)

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # present states
        z = Ẑ[:, j, :]
        y = Ŷ[j, :]

        # sample future states
        z′ = magnitude ? propagate(dynamics, z, δ) : z + propagate(dynamics, z, δ)    # unfiltered samples
        y′ = decode(z′, pca, norm=norm)    # decode to (transformed) data space
        for k ∈ 1:n_samples
            z_past = z[:, k]
            z′_latest = z′[:, k]    # inital sample
            Δz_latest = magnitude ? z′_latest : z′_latest - z_past

            y_past = y[k]
            y′_latest = y′[k]
            r′_latest = y′_latest - y_past

            ΔZ = [ρ(z[:, k:k], δ) for ρ ∈ dynamics]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            Y = data_filter(z[:, k:k], δ)    # data distribution
            logπ_y = y -> logpdf(Y, [y])    # data density

            R = rate_filter(z[:, k:k], δ)    # rate distribution
            logπ_r = r -> logpdf(R, [r])    # rate density

            for i ∈ 1:dims
                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_prop_i = rand(ΔZ[i])[1]
                    z′_prop = z′_latest[:]
                    z′_prop[i] = magnitude ? Δz_prop_i : z_past[i] + Δz_prop_i

                    y′_prop = decode(z′_prop, pca, norm=norm)    # decode to (transformed) data space
                    r′_prop = y′_prop - y_past

                    α = min(1, exp(logπ_r(r′_prop) + logπ_y(inv_trans(y′_prop)) + logq[i](Δz_prop_i) - (logπ_r(r′_latest) + logπ_y(inv_trans(y′_latest)) + logq[i](Δz_latest[i]))))
                    if rand() < α
                        z′_latest[i] = z′_prop[i]    # accept target
                        Δz_latest[i] = Δz_prop_i    # accept transition
                        y′_latest = y′_prop    # accept data
                        r′_latest = r′_prop    # accept rate
                    end
                end
            end
            z′[:, k] = z′_latest    # filtered k-th sample
            y′[k] = y′_latest
        end

        # update output matrix
        Ẑ[:, j+1, :] = z′
        Ŷ[j+1, :] = y′
        if progress next!(pm) end
    end

    return Ẑ
end

function sample_phase(
        Z_tr::AbstractMatrix{<:Real}, dynamics::AbstractVector{<:AbstractGPs.PosteriorGP}, filter::AbstractVector{<:AbstractGPs.PosteriorGP}, pca::PCA;
        horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, norm::Bool=false, inv_trans::Function=identity, δ::Real=1e-12, progress::Bool=true, magnitude::Bool=false
    )
    dims, τ = length(dynamics), length(filter)
    @assert size(Z_tr, 1) == dims

    Ẑ = zeros(dims, τ+horizon, n_samples)
    Ẑ[:, 1:τ, :] = Z_tr[:, end-(τ-1):end] .+ δ*randn(dims, τ, n_samples)    # add noise for stability

    pm = progress ? Progress(horizon) : nothing
    for j ∈ τ:τ+horizon-1
        # present states
        z = Ẑ[:, j, :]    # ∈ ℝ^(dims × n_samples)
        z_filter = Ẑ[:, j:-1:j-(τ-1), :]    # ∈ ℝ^(dims × τ × n_samples)

        # sample future states
        z′ = magnitude ? propagate(dynamics, z, δ) : z + propagate(dynamics, z, δ)    # unfiltered samples
        y′ = decode(z′, pca, norm=norm)    # decode to (transformed) data space
        for k ∈ 1:n_samples
            z_past = z[:, k]    # ∈ ℝ^dims
            z_past_filter = z_filter[:, :, k]    # ∈ ℝ^(dims × τ)
            z′_latest = z′[:, k]    # inital sample ∈ ℝ^dims
            Δz_latest = magnitude ? z′_latest : z′_latest - z_past    # ∈ ℝ^dims
            y′_latest = y′[k]    # ∈ initial data ℝ

            ΔZ = [ρ(z_past[:, 1:1], δ) for ρ ∈ dynamics]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            Y = [ρ(z[:, 1:1], δ) for (ρ, z) ∈ zip(filter, eachcol(z_past_filter))]    # data distributions
            logπ = [x -> logpdf(X, [x]) for X ∈ Y]    # data densities ∈ ℝ^τ

            for i ∈ 1:dims
                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_prop_i = rand(ΔZ[i])[1]
                    z′_prop = z′_latest[:]
                    z′_prop[i] = magnitude ? Δz_prop_i : z_past[i] + Δz_prop_i
                    y′_prop = decode(z′_prop, pca, norm=norm)    # decode to data space

                    logρ_prop = sum([logρ(inv_trans(y′_prop)) for logρ ∈ logπ]) + logq[i](Δz_prop_i)
                    logρ_latest = sum([logρ(inv_trans(y′_latest)) for logρ ∈ logπ]) + logq[i](Δz_latest[i])

                    α = min(1, exp(logρ_prop - logρ_latest))
                    if rand() < α
                        z′_latest[i] = z′_prop[i]    # accept target
                        Δz_latest[i] = Δz_prop_i    # accept transition
                        y′_latest = y′_prop    # accept data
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

# Phase sampling:
# - Dynamics ✔
# - Phase filter ✔
# - Data filter ✔
function sample_phase(
        z0::AbstractVector{<:Real}, dynamics::Vector{<:AbstractGPs.PosteriorGP}, phase_filter::Matrix{<:AbstractGPs.PosteriorGP}, data_filter::Vector{<:AbstractGPs.PosteriorGP}, pca::PCA;
        horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, norm::Bool=false, inv_trans::Function=identity, δ::Real=1e-12, progress::Bool=true
    )
    dims = length(z0)
    @assert length(dynamics) == dims
    @assert size(phase_filter, 1) == dims
    @assert size(phase_filter, 2) ≥ horizon
    @assert length(data_filter) ≥ horizon

    Ẑ = zeros(dims, horizon+1, n_samples)
    Ẑ[:, 1, :] = z0 .+ δ*randn(dims, n_samples)    # add noise for stability
    z0 = Ẑ[:, 1:1, 1]
    phase_filter = [ρ(z0, δ) for ρ ∈ phase_filter]
    data_filter = [ρ(z0, δ) for ρ ∈ data_filter]

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # present states
        z = Ẑ[:, j, :]

        Y = data_filter[j]    # data distribution
        logπ_y = y -> logpdf(Y, [y])    # data density

        # sample future states
        z′ = z + propagate(dynamics, z, δ)    # unfiltered samples
        for k ∈ 1:n_samples
            z_past = z[:, k]
            z′_latest = z′[:, k]    # inital sample
            Δz_latest = z′_latest - z_past
            y′_latest = inv_trans(decode(z′_latest, pca, norm=norm))    # decode to data space

            ΔZ = [ρ(z[:, k:k], δ) for ρ ∈ dynamics]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            Z′ = phase_filter[:, j]    # target distributions
            logπ_z = [x -> logpdf(X, [x]) for X ∈ Z′]    # target densities

            for i ∈ 1:dims
                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_prop_i = rand(ΔZ[i])[1]
                    z′_prop = z′_latest[:]
                    z′_prop[i] = z_past[i] + Δz_prop_i
                    y′_prop = inv_trans(decode(z′_prop, pca, norm=norm))    # decode to data space

                    α = min(1, exp(logπ_y(y′_prop) + logπ_z[i](z′_prop[i]) + logq[i](Δz_prop_i) - (logπ_y(y′_latest) + logπ_z[i](z′_latest[i]) + logq[i](Δz_latest[i]))))
                    if rand() < α
                        z′_latest[i] = z′_prop[i]    # accept target
                        Δz_latest[i] = Δz_prop_i    # accept transition
                        y′_latest = y′_prop    # accept data
                    end
                end
            end
            z′[:, k] = z′_latest    # filtered k-th sample
        end

        # update output matrix
        Ẑ[:, j+1, :] = z′
        if progress next!(pm) end
    end

    return Ẑ
end
function sample_phase(
        z0::AbstractVector{<:Real}, dynamics::Vector{<:AbstractGPs.PosteriorGP}, phase_filter::Vector{<:AbstractGPs.PosteriorGP}, data_filter::Vector{<:AbstractGPs.PosteriorGP}, pca::PCA;
        horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, norm::Bool=false, inv_trans::Function=identity, δ::Real=1e-12, progress::Bool=true
    )
    dims = length(z0)
    @assert length(dynamics) == dims
    @assert length(phase_filter) == dims
    @assert length(data_filter) ≥ horizon

    Ẑ = zeros(dims, horizon+1, n_samples)
    Ẑ[:, 1, :] = z0 .+ δ*randn(dims, n_samples)    # add noise for stability
    data_filter = [ρ(Ẑ[:, 1:1, 1], δ) for ρ ∈ data_filter]

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # present states
        z = Ẑ[:, j, :]

        Y = data_filter[j]    # data distribution
        logπ_y = y -> logpdf(Y, [y])    # data density

        # sample future states
        z′ = z + propagate(dynamics, z, δ)    # unfiltered samples
        for k ∈ 1:n_samples
            z_past = z[:, k]
            z′_latest = z′[:, k]    # inital sample
            Δz_latest = z′_latest - z_past
            y′_latest = inv_trans(decode(z′_latest, pca, norm=norm))    # decode to data space

            ΔZ = [ρ(z[:, k:k], δ) for ρ ∈ dynamics]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            Z′ = [ρ(z[:, k:k], δ) for ρ ∈ phase_filter]    # target distributions
            logπ_z = [x -> logpdf(X, [x]) for X ∈ Z′]    # target densities

            for i ∈ 1:dims
                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_prop_i = rand(ΔZ[i])[1]
                    z′_prop = z′_latest[:]
                    z′_prop[i] = z_past[i] + Δz_prop_i
                    y′_prop = inv_trans(decode(z′_prop, pca, norm=norm))    # decode to data space

                    α = min(1, exp(logπ_y(y′_prop) + logπ_z[i](z′_prop[i]) + logq[i](Δz_prop_i) - (logπ_y(y′_latest) + logπ_z[i](z′_latest[i]) + logq[i](Δz_latest[i]))))
                    if rand() < α
                        z′_latest[i] = z′_prop[i]    # accept target
                        Δz_latest[i] = Δz_prop_i    # accept transition
                        y′_latest = y′_prop    # accept data
                    end
                end
            end
            z′[:, k] = z′_latest    # filtered k-th sample
        end

        # update output matrix
        Ẑ[:, j+1, :] = z′
        if progress next!(pm) end
    end

    return Ẑ
end
function sample_phase(
        z0::AbstractVector{<:Real}, dynamics::Vector{<:AbstractGPs.PosteriorGP}, phase_filter::Matrix{<:AbstractGPs.PosteriorGP}, data_filter::AbstractGPs.PosteriorGP, pca::PCA;
        horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, norm::Bool=false, inv_trans::Function=identity, δ::Real=1e-12, progress::Bool=true
    )
    dims = length(z0)
    @assert length(dynamics) == dims
    @assert size(phase_filter, 1) == dims
    @assert size(phase_filter, 2) ≥ horizon

    Ẑ = zeros(dims, horizon+1, n_samples)
    Ẑ[:, 1, :] = z0 .+ δ*randn(dims, n_samples)    # add noise for stability
    z0 = Ẑ[:, 1:1, 1]
    phase_filter = [ρ(z0, δ) for ρ ∈ phase_filter]

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # present states
        z = Ẑ[:, j, :]

        # sample future states
        z′ = z + propagate(dynamics, z, δ)    # unfiltered samples
        for k ∈ 1:n_samples
            z_past = z[:, k]
            z′_latest = z′[:, k]    # inital sample
            Δz_latest = z′_latest - z_past
            y′_latest = inv_trans(decode(z′_latest, pca, norm=norm))    # decode to data space

            ΔZ = [ρ(z[:, k:k], δ) for ρ ∈ dynamics]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            Z′ = phase_filter[:, j]    # target distributions
            logπ_z = [x -> logpdf(X, [x]) for X ∈ Z′]    # target densities

            Y = data_filter(z[:, k:k], δ)    # data distribution
            logπ_y = y -> logpdf(Y, [y])    # data density

            for i ∈ 1:dims
                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_prop_i = rand(ΔZ[i])[1]
                    z′_prop = z′_latest[:]
                    z′_prop[i] = z_past[i] + Δz_prop_i
                    y′_prop = inv_trans(decode(z′_prop, pca, norm=norm))    # decode to data space

                    α = min(1, exp(logπ_y(y′_prop) + logπ_z[i](z′_prop[i]) + logq[i](Δz_prop_i) - (logπ_y(y′_latest) + logπ_z[i](z′_latest[i]) + logq[i](Δz_latest[i]))))
                    if rand() < α
                        z′_latest[i] = z′_prop[i]    # accept target
                        Δz_latest[i] = Δz_prop_i    # accept transition
                        y′_latest = y′_prop    # accept data
                    end
                end
            end
            z′[:, k] = z′_latest    # filtered k-th sample
        end

        # update output matrix
        Ẑ[:, j+1, :] = z′
        if progress next!(pm) end
    end

    return Ẑ
end
function sample_phase(
        z0::AbstractVector{<:Real}, dynamics::Vector{<:AbstractGPs.PosteriorGP}, phase_filter::Vector{<:AbstractGPs.PosteriorGP}, data_filter::AbstractGPs.PosteriorGP, pca::PCA;
        horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1, norm::Bool=false, inv_trans::Function=identity, δ::Real=1e-12, progress::Bool=true
    )
    dims = length(z0)
    @assert length(dynamics) == dims
    @assert length(phase_filter) == dims

    Ẑ = zeros(dims, horizon+1, n_samples)
    Ẑ[:, 1, :] = z0 .+ δ*randn(dims, n_samples)    # add noise for stability

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # present states
        z = Ẑ[:, j, :]

        # sample future states
        z′ = z + propagate(dynamics, z, δ)    # unfiltered samples
        for k ∈ 1:n_samples
            z_past = z[:, k]
            z′_latest = z′[:, k]    # inital sample
            Δz_latest = z′_latest - z_past
            y′_latest = inv_trans(decode(z′_latest, pca, norm=norm))    # decode to data space

            ΔZ = [ρ(z[:, k:k], δ) for ρ ∈ dynamics]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            Z′ = [ρ(z[:, k:k], δ) for ρ ∈ phase_filter]    # target distributions
            logπ_z = [x -> logpdf(X, [x]) for X ∈ Z′]    # target densities

            Y = data_filter(z[:, k:k], δ)    # data distribution
            logπ_y = y -> logpdf(Y, [y])    # data density

            for i ∈ 1:dims
                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_prop_i = rand(ΔZ[i])[1]
                    z′_prop = z′_latest[:]
                    z′_prop[i] = z_past[i] + Δz_prop_i
                    y′_prop = inv_trans(decode(z′_prop, pca, norm=norm))    # decode to data space

                    α = min(1, exp(logπ_y(y′_prop) + logπ_z[i](z′_prop[i]) + logq[i](Δz_prop_i) - (logπ_y(y′_latest) + logπ_z[i](z′_latest[i]) + logq[i](Δz_latest[i]))))
                    if rand() < α
                        z′_latest[i] = z′_prop[i]    # accept target
                        Δz_latest[i] = Δz_prop_i    # accept transition
                        y′_latest = y′_prop    # accept data
                    end
                end
            end
            z′[:, k] = z′_latest    # filtered k-th sample
        end

        # update output matrix
        Ẑ[:, j+1, :] = z′
        if progress next!(pm) end
    end

    return Ẑ
end
