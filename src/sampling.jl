propagate(ρ_post::AbstractGPs.PosteriorGP, z::AbstractVector{<:Real}, ϵ::Real, δ::Real=1e-9) = rand(ρ_post(z[:, 1:1], ϵ^2 + δ))[1]
propagate(ρ_post::AbstractGPs.PosteriorGP, Z::AbstractMatrix{<:Real}, ϵ::Real, δ::Real=1e-9) = propagate.(Ref(ρ_post), ColVecs(Z), ϵ, δ)
# propagate(ρ_post::AbstractGPs.PosteriorGP, Z::AbstractMatrix{<:Real}, ϵ::Real, δ::Real=1e-9) = rand(ρ_post(ColVecs(Z), ϵ^2 + δ))
# propagate(ρ_post::AbstractGPs.PosteriorGP, z::AbstractVector{<:Real}, ϵ::Real, δ::Real=1e-9) = propagate(ρ_post, z[:, 1:1], ϵ, δ)[1]
propagate(ρ_post::Vector{<:AbstractGPs.PosteriorGP}, z::AbstractVector{<:Real}, ϵ::Union{Real, Vector{<:Real}}, δ::Real=1e-9) = begin
    propagate.(ρ_post, Ref(z), ϵ, δ)
end
propagate(ρ_post::Vector{<:AbstractGPs.PosteriorGP}, Z::AbstractMatrix{<:Real}, ϵ::Union{Real, Vector{<:Real}}, δ::Real=1e-9) = begin
    hcat(propagate.(ρ_post, Ref(Z), ϵ, δ)...)'[:, :]
end
propagate(prop::Propagator, Z::AbstractArray{<:Real}, δ::Real=1e-9) = begin
    Z′ = propagate(prop.model, Z, getindex.(prop.θ, :ϵ), δ)
    prop.diff ? Z + Z′ : Z′
end
propagate(prop::Propagator, Z::AbstractArray{<:Real}, Y::AbstractArray{<:Real}, δ::Real=1e-9) = begin
    Y′ = propagate(prop.model, Z, getindex.(prop.θ, :ϵ), δ)
    prop.diff ? Y + Y′ : Y′
end


# Naive sampling:
# - Dynamics ✔
# - Phase filt ✖
# - Data filt ✖
"""
    sample_phase(Z, prop)

Naive sampling in phase space from ``z(t) \\in \\texttt Z`` to ``z(t+1) \\in \\texttt Z`` using trained `prop`.
"""
function sample_phase(
        Z::AbstractMatrix{<:Real},
        prop::Propagator;
        horizon::Int=1,
        n_samples::Int=1,
        δ::Real=1e-9,
        progress::Bool=true
    )
    @assert prop.phase
    dims = length(prop.model)
    @assert size(Z, 1) == dims

    Ẑ = zeros(dims, 1+horizon, n_samples)
    Ẑ[:, 1, :] .= Z[:, end]

    pm = progress ? Progress(horizon) : nothing
    for j ∈ 1:horizon
        # (1) Present states
        z = Ẑ[:, j, :]

        # (2) Sample future states
        z′ = propagate(prop, z, δ)

        # (3) Update output matrix
        Ẑ[:, j+1, :] = z′
        if progress next!(pm) end
    end
    if progress finish!(pm) end

    return Ẑ
end


# Phase filting:
# - Dynamics ✔
# - Phase filt ✔
# - Data filt ✖
function sample_phase(
        Z0::AbstractMatrix{<:Real},
        prop::AbstractVector{<:AbstractGPs.PosteriorGP},
        filt::AbstractMatrix{<:AbstractGPs.PosteriorGP};
        horizon::Int=1,
        n_samples::Int=1,
        n_mcmc::Int=1,
        prop_mag::Bool=true,
        filt_mag::Bool=true,
        δ::Real=1e-12,
        progress::Bool=true
    )
    dims, past = size(filt)
    @assert size(Z0, 1) == dims
    @assert length(prop) == dims

    Ẑ = zeros(dims, past+horizon, n_samples)
    Ẑ[:, 1:past, :] = Z0[:, end-(past-1):end] .+ δ*randn(dims, past, n_samples)    # add noise for stability

    pm = progress ? Progress(horizon) : nothing
    for j ∈ past:past+horizon-1
        # present states
        z = Ẑ[:, j, :]    # ∈ ℝ^(dims × n_samples)
        z_filt = Ẑ[:, j:-1:j-(past-1), :]    # ∈ ℝ^(dims × past × n_samples)

        # sample future states
        z′ = prop_mag ? propagate(prop, z, δ) : z + propagate(prop, z, δ)    # unfilted samples
        for k ∈ 1:n_samples
            z_past = z[:, k]    # ∈ ℝ^dims
            z_past_filt = z_filt[:, :, k]    # ∈ ℝ^(dims × past)
            z′_latest = z′[:, k]    # inital sample ∈ ℝ^dims
            Δz_latest = prop_mag ? z′_latest : z′_latest - z_past    # ∈ ℝ^dims
            Δz_latest_filt = filt_mag ? hcat(fill(z′_latest, past)...) : z′_latest .- z_past_filt    # ∈ ℝ^(dims × past)

            ΔZ = [ρ(z_past[:, 1:1], δ) for ρ ∈ prop]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            ΔZ_filt = hcat([[ρ(z[:, 1:1], δ) for ρ ∈ ρ_t] for (ρ_t, z) ∈ zip(eachcol(filt), eachcol(z_past_filt))]...)    # phase distributions
            logπ = [x -> logpdf(X, [x]) for X ∈ ΔZ_filt]    # phase densities ∈ ℝ^(dims × past)

            for i ∈ 1:dims
                # run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_propose_i = rand(ΔZ[i])[1]
                    z′_propose_i = prop_mag ? Δz_propose_i : z_past[i] + Δz_propose_i
                    Δz_propose_filt_i = filt_mag ? fill(z′_propose_i, past) : z′_propose_i .- z_past_filt[i, :]

                    logρ_propose = sum([logρ(Δz) for (logρ, Δz) ∈ zip(logπ[i, :], Δz_propose_filt_i)]) + logq[i](Δz_propose_i)
                    logρ_latest = sum([logρ(Δz) for (logρ, Δz) ∈ zip(logπ[i, :], Δz_latest_filt[i, :])]) + logq[i](Δz_latest[i])

                    α = min(1, exp(logρ_propose - logρ_latest))
                    if rand() < α
                        z′_latest[i] = z′_propose_i    # accept target
                        Δz_latest[i] = Δz_propose_i    # accept transition
                        Δz_latest_filt[i, :] = Δz_propose_filt_i
                    end
                end
            end
            z′[:, k] = z′_latest    # filted k-th sample
        end

        # update output matrix
        Ẑ[:, j+1, :] = z′
        if progress next!(pm) end
    end

    return Ẑ[:, past:end, :]
end
sample_phase(
    Z0::AbstractMatrix{<:Real},
    prop::AbstractVector{<:AbstractGPs.PosteriorGP},
    filt::AbstractVector{<:AbstractGPs.PosteriorGP};
    horizon::Int=1, n_samples::Int=1, n_mcmc::Int=1,
    prop_mag::Bool=true, filt_mag::Bool=true,
    δ::Real=1e-12, progress::Bool=true
) = sample_phase(
    Z0, prop, filt[:, 1:1],
    horizon=horizon, n_samples=n_samples, n_mcmc=n_mcmc, prop_mag=prop_mag, filt_mag=filt_mag, δ=δ, progress=progress
)


# Data filting:
# - Dynamics ✔
# - Phase filter ✖
# - Data filter ✔
"""
    sample_phase(Z, prop, filt, embedding)

Filtered sampling in phase space from ``z(t) \\in \\texttt Z`` to ``z(t+1) \\in \\texttt Z`` such that the decoded ``y(t+1)``
meets the trained `filt`.
"""
function sample_phase(
        Z::AbstractMatrix{<:Real},
        prop::Propagator,
        filt::Filter,
        embedding::Embedding;
        horizon::Int=1,
        n_samples::Int=1,
        n_mcmc::Int=1,
        inv_trans::Union{Function, AbstractVector{<:Function}}=identity,
        δ::Real=1e-9,
        progress::Bool=true,
        data::AbstractMatrix{<:Real}=fill(NaN, length(filt.idx), horizon),
        ϵ::Real=1e-1
    )
    @assert prop.phase
    dims = length(prop.model)    # phase dims
    @assert size(Z, 1) == dims
    n_data, past = size(filt.model)    # data dims, filter horizon
    inv_trans = typeof(inv_trans) <: Function ? fill(inv_trans, n_data) : inv_trans
    @assert length(inv_trans) == n_data
    @assert size(data, 1) == n_data

    Ẑ = zeros(dims, past+horizon, n_samples)
    Ẑ[:, 1:past, :] .= Z[:, end-(past-1):end] #.+ δ*randn(dims, past, n_samples)    # add noise for stability
    Y = fill(NaN, n_data, horizon)
    Y[:, 1:min(size(data, 2), horizon)] = data[:, 1:min(size(data, 2), horizon)]

    pm = progress ? Progress(horizon) : nothing
    for j ∈ past:past+horizon-1
        # (1) Present states
        z = Ẑ[:, j, :]    # ∈ ℝ^(dims × n_samples)
        z_filt = Ẑ[:, j:-1:j-(past-1), :]    # ∈ ℝ^(dims × past × n_samples)

        # (2) Sample future states
        z′ = propagate(prop, z, δ)    # unfilted samples
        y′ = decode(z′, embedding)    # decode to (transformed) data space
        y′ = ndims(y′) == 1 ? y′' : y′[filt.idx, :]    # ∈ ℝ^(n_data × n_samples)
        for k ∈ 1:n_samples
            z_past = z[:, k]    # ∈ ℝ^dims
            z_past_filt = z_filt[:, :, k]    # ∈ ℝ^(dims × past)
            z′_latest = z′[:, k]    # inital sample ∈ ℝ^dims
            Δz_latest = prop.mag ? z′_latest : z′_latest - z_past    # ∈ ℝ^dims

            ΔZ = [ρ(z_past[:, 1:1], θ.ϵ^2 + δ) for (ρ, θ) ∈ zip(prop.model, prop.θ)]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ ΔZ]    # transition densities

            Y_t = Y[:, j-(past-1)]
            Ŷ = hcat([
                [ρ(z[:, 1:1], θ.ϵ^2 + δ) for (ρ, θ) ∈ zip(ρ_t, θ_t)]
            for (ρ_t, θ_t, z) ∈ zip(eachcol(filt.model), eachcol(filt.θ), eachcol(z_past_filt))]...)    # data distributions
            logπ = Function[x -> logpdf(X, [x]) for X ∈ Ŷ]    # data densities ∈ ℝ^(n_data × past)
            logπ[.!isnan.(Y_t), :] .= [x -> logpdf(Normal(y, abs(y)*ϵ), x) for y ∈ Y_t[.!isnan.(Y_t)]]

            logπ_latest = sum([
                sum([logρ(f(y)) for logρ ∈ logρ_n])
            for (logρ_n, f, y) ∈ zip(eachrow(logπ), inv_trans, y′[:, k])])    # ∈ ℝ^(n_data × past)

            for i ∈ 1:dims
                logq_latest_i = logq[i](Δz_latest[i])    # ∈ ℝ^dims

                # Run MCMC
                for _ ∈ 1:n_mcmc
                    Δz_propose_i = rand(ΔZ[i])[1]
                    z′_propose = z′_latest[:]    # ∈ ℝ^dims
                    z′_propose[i] = prop.mag ? Δz_propose_i : z_past[i] + Δz_propose_i
                    y′_propose = decode(z′_propose, embedding)    # decode to data space
                    y′_propose = ndims(y′_propose) == 0 ? y′_propose : y′_propose[filt.idx]    # ∈ ℝ^n_data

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

        # (3) Update output matrix
        Ẑ[:, j+1, :] = z′
        if progress next!(pm) end
    end
    if progress finish!(pm) end

    return Ẑ[:, past:end, :]
end


# function sample_data(
#         Y::AbstractMatrix{<:Real},
#         prop::Propagator,
#         embedding::Embedding;
#         horizon::Int=1,
#         n_samples::Int=1,
#         δ::Real=1e-9,
#         progress::Bool=true,
#         data::AbstractMatrix{<:Real}=fill(NaN, size(Y, 1), horizon)
#     )
#     @assert !prop.phase
#     dims = size(Y, 1)    # phase dims
#     @assert length(prop.model) == dims
#     @assert size(data, 1) == dims

#     # Ŷ = zeros(dims, 1+horizon, n_samples)
#     Ŷ = zeros(dims, prop.τ+horizon, n_samples)
#     # Ŷ[:, 1, :] .= Y[:, end]
#     Ŷ[:, 1:prop.τ, :] .= Y[:, end-(prop.τ-1):end]
#     z = repeat(encode(Y, embedding)[:, end], 1, n_samples)
#     Y = Y[:, end-((embedding.d-1)*embedding.τ):end]
#     data = size(data, 2) < horizon ? [data fill(NaN, dims, horizon-size(data, 2))] : data

#     pm = progress ? Progress(horizon) : nothing
#     for j ∈ 1:horizon
#         # (1) Present states
#         y = Ŷ[:, j, :]    # present data

#         # (2) Sample future states
#         y′ = propagate(prop, z, y, δ)
#         y′[.!isnan.(data[:, j]), :] .= data[.!isnan.(data[:, j]), j]

#         # (3) Update output matrix
#         Ŷ[:, j+1, :] = y′

#         # (4) Update phase
#         Y = Y[:, 2:end]    # remove first time point
#         for k ∈ 1:n_samples
#             z[:, k] = encode([Y Ŷ[:, 2:j+1, k]], embedding)[:, end]
#         end
#         if progress next!(pm) end
#     end
#     if progress finish!(pm) end

#     return Ŷ
# end
function sample_data(
        Y::AbstractMatrix{<:Real},
        prop::Propagator,
        emb::Embedding;
        horizon::Int=1,
        n_samples::Int=1,
        δ::Real=1e-9,
        progress::Bool=true,
        parallel::Bool=false,
        data::AbstractMatrix{<:Real}=fill(NaN, size(Y, 1), horizon)
    )
    @assert !prop.phase
    dims = size(Y, 1)    # phase dims
    @assert length(prop.model) == dims
    @assert size(data, 1) == dims

    Ŷ = zeros(dims, prop.τ+horizon, n_samples)
    Ŷ[:, 1:prop.τ, :] .= Y[:, end-(prop.τ-1):end]
    Ẑ = encode(Y, emb)[:, end-(prop.τ-1):end]

    n = max((emb.d-1)*emb.τ, prop.τ-1)
    Y = Y[:, end-n:end]    # drop unnecessary data for embedding

    data = size(data, 2) < horizon ? [data fill(NaN, dims, horizon-size(data, 2))] : data

    function sample(z)
        Ŷ_k = zeros(dims, prop.τ+horizon)
        Ŷ_k[:, 1:prop.τ] = Y[:, end-(prop.τ-1):end]

        for j ∈ 1:horizon
            # (1) Present states
            y = Ŷ_k[:, j]    # present data (vector)

            # (2) Sample future states
            y′ = propagate(prop, z[:, 1], y, δ)
            y′[.!isnan.(data[:, j]), :] .= data[.!isnan.(data[:, j]), j]

            # (3) Update output matrix
            Ŷ_k[:, prop.τ+j] = y′
            z[:, 1:end-1] = z[:, 2:end]    # shift phase matrix
            z[:, end] = encode([Y[:, j+1:end] Ŷ_k[:, prop.τ+1:prop.τ+j]], emb)[:, end]
        end

        return Ŷ_k
    end

    pm = progress ? Progress(n_samples) : nothing
    if parallel
        Threads.@threads for k ∈ 1:n_samples
            Ŷ[:, :, k] = sample(Ẑ[:, :])
            if progress next!(pm) end
        end
    else
        for k ∈ 1:n_samples
            Ŷ[:, :, k] = sample(Ẑ[:, :])
            if progress next!(pm) end
        end
    end
    if progress finish!(pm) end

    return Ŷ[:, prop.τ:end, :]
end
sample_data(
    y::AbstractVector{<:Real},
    prop::Propagator,
    embedding::Embedding;
    horizon::Int=1,
    n_samples::Int=1,
    δ::Real=1e-9,
    progress::Bool=true,
    parallel::Bool=false,
    data::AbstractVector{<:Real}=fill(NaN, horizon)
) = sample_data(
    y', prop, embedding,
    horizon=horizon, n_samples=n_samples, δ=δ, progress=progress, parallel=parallel, data=data'
)[1, :, :]

# function sample_data(
#         Y::AbstractMatrix{<:Real},
#         prop::Propagator,
#         filt::Filter,
#         embedding::Embedding;
#         horizon::Int=1,
#         n_samples::Int=1,
#         n_mcmc::Int=1,
#         δ::Real=1e-9,
#         progress::Bool=true,
#         data::AbstractMatrix{<:Real}=fill(NaN, size(Y, 1), horizon)
#     )
#     @assert !prop.phase
#     dims = size(Y, 1)    # phase dims
#     @assert length(prop.model) == dims
#     @assert size(data, 1) == dims
#     past = size(filt.model, 2)    # filter horizon

#     Ŷ = zeros(dims, 1+horizon, n_samples)
#     Ŷ[:, 1, :] .= Y[:, end]
#     Ẑ = repeat(encode(Y, embedding)[:, end:-1:end-(past-1)], 1, 1, n_samples)    # initial phases for filter t-1, ..., t-p (in that order)
#     Y = Y[:, end-((embedding.d-1)*embedding.τ):end]
#     data = size(data, 2) < horizon ? [data fill(NaN, dims, horizon-size(data, 2))] : data

#     pm = progress ? Progress(horizon) : nothing
#     for j ∈ 1:horizon
#         # (1) Present states
#         y = Ŷ[:, j, :]    # present data
#         z = Ẑ[:, 1, :]    # present phase

#         # (2) Sample future states
#         y′ = propagate(prop, z, y, δ)
#         for k ∈ 1:n_samples
#             # CURRENT STATES
#             z_k = Ẑ[:, :, k]    # past phases for filter
#             y_k = y[:, k]    # inital sample ∈ ℝ^dims

#             # INITIALIZE LATEST ACCEPTED FUTURE STATES
#             y′_latest = y′[:, k]    # inital sample ∈ ℝ^dims (to update)
#             y′_latest[.!isnan.(data[:, j])] = data[.!isnan.(data[:, j]), j]
#             Δy_latest = y′_latest - y_k    # ∈ ℝ^dims (to update)
#             p_latest = prop.diff ? Δy_latest : y′_latest
#             f_latest = prop.diff ? y′_latest : Δy_latest

#             # PROPAGATE DISTRIBUTION: z(t) ↦ x(t+1), i.e., y(t+1) or Δy(t)
#             𝒫 = [ρ(z_k[:, 1:1], θ.ϵ^2 + δ) for (ρ, θ) ∈ zip(prop.model, prop.θ)]    # transition distributions
#             logq = [x -> logpdf(X, [x]) for X ∈ 𝒫]    # transition densities

#             # FILTER DISTRIBUTION: z(t) ↦ x(t+1), i.e., Δy(t) or y(t+1)
#             ℱ = hcat([
#                 [ρ(z[:, 1:1], θ.ϵ^2 + δ) for (ρ, θ) ∈ zip(ρ_j, θ_j)]
#             for (ρ_j, θ_j, z) ∈ zip(eachcol(filt.model), eachcol(filt.θ), eachcol(z_k))]...)    # filt distributions
#             logπ = [x -> logpdf(X, [x]) for X ∈ ℱ]    # filt densities ∈ ℝ^(n_data × past) z(t) ↦ Δy(t)

#             for (n, i) ∈ enumerate(filt.idx)
#                 # Skip if value is given
#                 if !isnan(data[i, j]) continue end

#                 # Initialize latest transition density
#                 logq_latest_i = logq[i](p_latest[i])

#                 # Initialize latest filt density
#                 ∑logπ_latest_i = sum([logρ(f_latest[i]) for logρ ∈ logπ[n, :]])

#                 # Run MCMC
#                 for _ ∈ 1:n_mcmc
#                     p_propose_i = rand(𝒫[i])[1]    # y(t+1) or Δy(t)
#                     f_propose_i = prop.diff ? y_k[i] + p_propose_i : p_propose_i - y_k[i]    # Δy(t) or y(t+1)
#                     y′_propose_i = prop.diff ? f_propose_i : p_propose_i

#                     logq_propose_i = logq[i](p_propose_i)
#                     ∑logπ_propose_i = sum([logρ(f_propose_i) for logρ ∈ logπ[n, :]])

#                     logρ_propose = ∑logπ_propose_i + logq_propose_i
#                     logρ_latest = ∑logπ_latest_i + logq_latest_i

#                     α = min(1, exp(logρ_propose - logρ_latest))
#                     if rand() < α
#                         y′_latest[i] = y′_propose_i    # accept sample
#                         logq_latest_i = logq_propose_i    # accept prior
#                         ∑logπ_latest_i = ∑logπ_propose_i    # accept likelihood
#                     end
#                 end
#             end
#             y′[:, k] = y′_latest    # filtered k-th sample
#         end

#         # (3) Update output matrix
#         Ŷ[:, j+1, :] = y′

#         # (4) Update phase
#         Y = Y[:, 2:end]    # remove first time point from training data
#         Ẑ[:, 2:end, :] = Ẑ[:, 1:end-1, :]    # shift phase matrix
#         for k ∈ 1:n_samples
#             Ẑ[:, 1, k] = encode([Y Ŷ[:, 2:j+1, k]], embedding)[:, end]
#         end
#         if progress next!(pm) end
#     end
#     if progress finish!(pm) end

#     return Ŷ
# end
function sample_data(
        Y::AbstractMatrix{<:Real},
        prop::Propagator,
        filt::Filter,
        embedding::Embedding;
        horizon::Int=1,
        n_samples::Int=1,
        n_mcmc::Int=1,
        δ::Real=1e-9,
        progress::Bool=true,
        parallel::Bool=false,
        data::AbstractMatrix{<:Real}=fill(NaN, size(Y, 1), horizon)
    )
    @assert !prop.phase
    dims = size(Y, 1)    # phase dims
    @assert length(prop.model) == dims
    @assert size(data, 1) == dims
    past = size(filt.model, 2)    # filter horizon

    Ŷ = zeros(dims, 1+horizon, n_samples)
    # Ẑ = repeat(encode(Y, embedding)[:, end:-1:end-(past-1)], 1, 1, n_samples)    # initial phases for filter t-1, ..., t-p (in that order)
    Ẑ = encode(Y, embedding)[:, end:-1:end-(past-1)]    # initial phases for filter t-1, ..., t-p (in that order)

    n = (embedding.d-1)*embedding.τ
    Y = Y[:, end-n:end]

    data = size(data, 2) < horizon ? [data fill(NaN, dims, horizon-size(data, 2))] : data

    function sample(z)
        y = Y[:, end]    # initialize data
        y′_latest = propagate(prop, z[:, 1], y, δ)    # initial proposal
        Ŷ_k = zeros(dims, 1+horizon)
        Ŷ_k[:, 1] = y

        for j ∈ 1:horizon
            # INITIALIZE LATEST ACCEPTED FUTURE STATES
            y′_latest[.!isnan.(data[:, j])] = data[.!isnan.(data[:, j]), j]
            Δy_latest = y′_latest - y    # ∈ ℝ^dims (to update)
            p_latest = prop.diff ? Δy_latest : y′_latest
            f_latest = prop.diff ? y′_latest : Δy_latest

            # PROPAGATE DISTRIBUTION: z(t) ↦ x(t+1), i.e., y(t+1) or Δy(t)
            𝒫 = [ρ(z[:, 1:1], θ.ϵ^2) for (ρ, θ) ∈ zip(prop.model, prop.θ)]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ 𝒫]    # transition densities

            # FILTER DISTRIBUTION: z(t) ↦ x(t+1), i.e., Δy(t) or y(t+1)
            ℱ = hcat([
                [ρ(z_j[:, 1:1], θ.ϵ^2) for (ρ, θ) ∈ zip(ρ_j, θ_j)]
            for (ρ_j, θ_j, z_j) ∈ zip(eachcol(filt.model), eachcol(filt.θ), eachcol(z))]...)    # filter distributions
            logπ = [x -> logpdf(X, [x]) for X ∈ ℱ]    # filter densities ∈ ℝ^(n_data × past) z(t) ↦ Δy(t)

            for (n, i) ∈ enumerate(filt.idx)
                # Skip if value is given
                if !isnan(data[i, j]) continue end

                # Initialize latest transition density
                logq_latest_i = logq[i](p_latest[i])

                # Initialize latest filter density
                ∑logπ_latest_i = sum([logρ(f_latest[i]) for logρ ∈ logπ[n, :]])

                # Run MCMC
                for _ ∈ 1:n_mcmc
                    p_propose_i = rand(𝒫[i])[1]    # y(t+1) or Δy(t)
                    f_propose_i = prop.diff ? y[i] + p_propose_i : p_propose_i - y[i]    # Δy(t) or y(t+1)
                    y′_propose_i = prop.diff ? f_propose_i : p_propose_i

                    logq_propose_i = logq[i](p_propose_i)
                    ∑logπ_propose_i = sum([logρ(f_propose_i) for logρ ∈ logπ[n, :]])

                    logρ_propose = ∑logπ_propose_i + logq_propose_i
                    logρ_latest = ∑logπ_latest_i + logq_latest_i

                    α = min(1, exp(logρ_propose - logρ_latest))
                    if rand() < α
                        y′_latest[i] = y′_propose_i    # accept sample
                        logq_latest_i = logq_propose_i    # accept prior
                        ∑logπ_latest_i = ∑logπ_propose_i    # accept likelihood
                    end
                end
            end

            # UPDATE STATES
            Ŷ_k[:, j+1] = y′_latest    # filtered sample
            y = y′_latest[:]
            z[:, 2:end] = z[:, 1:end-1]    # shift phase matrix
            z[:, 1] = encode([Y[:, j+1:end] Ŷ_k[:, 2:j+1]], embedding)[:, end]
        end

        return Ŷ_k
    end

    pm = progress ? Progress(n_samples) : nothing
    if parallel
        Threads.@threads for k ∈ 1:n_samples
            Ŷ[:, :, k] = sample(Ẑ[:, :])
            if progress next!(pm) end
        end
    else
        for k ∈ 1:n_samples
            Ŷ[:, :, k] = sample(Ẑ[:, :])
            if progress next!(pm) end
        end
    end
    if progress finish!(pm) end

    return Ŷ
end
sample_data(
    y::AbstractVector{<:Real},
    prop::Propagator,
    filt::Filter,
    embedding::Embedding;
    horizon::Int=1,
    n_samples::Int=1,
    n_mcmc::Int=1,
    δ::Real=1e-9,
    progress::Bool=true,
    parallel::Bool=false,
    data::AbstractVector{<:Real}=fill(NaN, horizon)
) = sample_data(
    y', prop, filt, embedding,
    horizon=horizon, n_samples=n_samples, n_mcmc=n_mcmc, δ=δ, progress=progress, parallel=parallel, data=data'
)[1, :, :]
