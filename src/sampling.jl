propagate(ρ_post::AbstractGPs.PosteriorGP, z::AbstractVector{<:Real}, ϵ::Real; δ::Real=1e-9) = rand(ρ_post(z[:, 1:1], ϵ^2 + δ))[1]
propagate(ρ_post::AbstractGPs.PosteriorGP, Z::AbstractMatrix{<:Real}, ϵ::Real; δ::Real=1e-9) = propagate.(Ref(ρ_post), ColVecs(Z), ϵ, δ)
propagate(ρ_post::Vector{<:AbstractGPs.PosteriorGP}, z::AbstractVector{<:Real}, ϵ::Union{Real, Vector{<:Real}}; δ::Real=1e-9) = begin
    propagate.(ρ_post, Ref(z), ϵ, δ=δ)
end
propagate(ρ_post::Vector{<:AbstractGPs.PosteriorGP}, Z::AbstractMatrix{<:Real}, ϵ::Union{Real, Vector{<:Real}}; δ::Real=1e-9) = begin
    hcat(propagate.(ρ_post, Ref(Z), ϵ, δ=δ)...)'[:, :]
end
propagate(prop::Propagator, Z::AbstractArray{<:Real}, vars::Union{Int, AbstractVector{Int}}=1:length(prop.model); δ::Real=1e-9) = begin
    Z′ = fill(NaN, size(Z))
    Z′[vars, :] = propagate(prop.model[vars], Z, getindex.(prop.θ, :ϵ)[vars], δ=δ)
    prop.diff ? Z + Z′ : Z′
end
propagate(prop::Propagator, Z::AbstractArray{<:Real}, Y::AbstractArray{<:Real}, vars::Union{Int, AbstractVector{Int}}=1:length(prop.model); δ::Real=1e-9) = begin
    Y′ = fill(NaN, size(Y))
    Y′[vars, :] = propagate(prop.model[vars], Z, getindex.(prop.θ, :ϵ)[vars], δ=δ)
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
    dims = size(Y, 1)    # data dims
    @assert length(prop.model) == dims
    @assert size(data, 1) == dims

    Ŷ = zeros(dims, prop.Δt+horizon, n_samples)
    Ŷ[:, 1:prop.Δt, :] .= Y[:, end-(prop.Δt-1):end]
    Ẑ = encode(Y, emb)[:, end-(prop.Δt-1):end]

    n = (emb.d - 1)*emb.τ + 1
    Y = Y[:, end-(n-1):end]    # drop unnecessary data for embedding

    data = size(data, 2) < horizon ? [data fill(NaN, dims, horizon-size(data, 2))] : data

    function sample(Z)
        Ŷ_k = zeros(dims, prop.Δt+horizon)
        Ŷ_k[:, 1:prop.Δt] = Ŷ[:, 1:prop.Δt, 1]

        for j ∈ 1:horizon
            # (1) Present states
            y = Ŷ_k[:, j]    # present data (vector)
            z = Z[:, 1]    # present phase (vector)

            # (2) Sample future states
            ignore = .!isnan.(data[:, j])    # DON'T SAMPLE
            y′ = propagate(prop, z, y, (1:dims)[.!ignore], δ=δ)
            y′[ignore] .= data[ignore, j]

            # (3) Update output matrix
            Ŷ_k[:, prop.Δt+j] = y′
            Z[:, 1:end-1] = Z[:, 2:end]    # shift phase matrix to the left
            Z[:, end] = encode([Y[:, j+1:end] Ŷ_k[:, prop.Δt+1:prop.Δt+j]][:, end-(n-1):end], emb)[:, end]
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

    return Ŷ[:, prop.Δt:end, :]
end
sample_data(
    y::AbstractVector{<:Real},
    prop::Propagator,
    emb::Embedding;
    horizon::Int=1,
    n_samples::Int=1,
    δ::Real=1e-9,
    progress::Bool=true,
    parallel::Bool=false,
    data::AbstractVector{<:Real}=fill(NaN, horizon)
) = sample_data(
    y', prop, emb,
    horizon=horizon, n_samples=n_samples, δ=δ, progress=progress, parallel=parallel, data=data'
)[1, :, :]


function sample_data(
        Y::AbstractMatrix{<:Real},
        prop::Propagator,
        filt::Filter,
        emb::Embedding;
        horizon::Int=1,
        n_samples::Int=1,
        n_mcmc::Int=1,
        δ::Real=1e-9,
        progress::Bool=true,
        parallel::Bool=false,
        data::AbstractMatrix{<:Real}=fill(NaN, size(Y, 1), horizon)
    )
    @assert !prop.phase
    dims = size(Y, 1)    # data dims
    @assert length(prop.model) == dims
    @assert size(data, 1) == dims

    Δt = unique([prop.Δt; filt.Δt])
    j_prop = findfirst(x -> x == prop.Δt, Δt)    # prop index (scalar)
    j_filt = findall(x -> x ∈ filt.Δt, Δt)    # filt indices (vector)
    n_filt = length(j_filt)
    past = maximum(Δt)
    Ŷ = zeros(dims, past+horizon, n_samples)
    Ŷ[:, 1:past, :] .= Y[:, end-(past-1):end]
    Ẑ = encode(Y, emb)[:, end:-1:end-(past-1)]    # initial phases for filter t-1, ..., t-p (in that order)

    n = (emb.d-1)*emb.τ + 1
    Y = Y[:, end-(n-1):end]    # drop unnecessary data for embedding

    data = size(data, 2) < horizon ? [data fill(NaN, dims, horizon-size(data, 2))] : data

    function sample_data(Z)
        Ŷ_k = zeros(dims, past+horizon)
        Ŷ_k[:, 1:past] = Ŷ[:, 1:past, 1]

        for j ∈ 1:horizon
            # INITIALIZE LATEST ACCEPTED FUTURE STATES
            y = [Ŷ_k[:, past+j - dt] for dt ∈ Δt]    # initialize data (vector of vectors)
            z = [Z[:, dt] for dt ∈ Δt]    # initialize phase (vector of vectors)

            ignore = .!isnan.(data[:, j])    # DON'T SAMPLE, DON'T FILTER
            i_prop = (1:dims)[.!ignore]    # propagated data vars
            y′_latest = propagate(prop, z[j_prop], y[j_prop], i_prop, δ=δ)    # initial proposed data (vector)
            y′_latest[ignore] = data[ignore, j]

            p_latest = prop.diff ? y′_latest - y[j_prop] : y′_latest    # initial proposed propogation (vector)
            f_latest = filt.diff ? [y′_latest - υ for υ ∈ y[j_filt]] : fill(y′_latest, n_filt)    # ... filtration (vector of vectors)

            # FILTER DISTRIBUTION: z(t) ↦ x(t+Δt), i.e., y(t+Δt) or Δy(t)
            keep = filt.vars .∈ Ref(i_prop)    # ignore filter vars with provided data
            ℱ = hcat([
                [ρ(z_j[:, 1:1], θ.ϵ^2 + δ) for (ρ, θ) ∈ zip(ρ_j[keep], θ_j[keep])]
            for (ρ_j, θ_j, z_j) ∈ zip(eachcol(filt.model), eachcol(filt.θ), z[j_filt])]...)    # filter distributions
            logπ = [x -> logpdf(X, [x]) for X ∈ ℱ]    # matrix of filter densities (minus ignored and unfiltered)
            i_filt = filt.vars[keep]    # final filtered DATA vars
            ∑logπ_latest = sum(hcat([
                [logπ_ij(f_ij) for (logπ_ij, f_ij) ∈ zip(logπ_j, f_j[i_filt])]
            for (logπ_j, f_j) ∈ zip(eachcol(logπ), f_latest)]...), dims=2)[:]    # vector of sums (minus ignored and unfiltered)

            # PROPAGATOR DISTRIBUTION: z(t) ↦ x(t+Δt), i.e., Δy(t) or y(t+Δt)
            𝒫 = [ρ(z[j_prop][:, 1:1], θ.ϵ^2 + δ) for (ρ, θ) ∈ zip(prop.model[i_filt], prop.θ[i_filt])]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ 𝒫]    # vector of transition densities (minus ignored)
            logq_latest = [logq_i(p_i) for (logq_i, p_i) ∈ zip(logq, p_latest[i_filt])]    # vector of values (minus ignored)

            # RUN GIBBS SAMPLING
            for _ ∈ 1:n_mcmc
                for (n, i) ∈ enumerate(i_filt)    # n for {logq, logπ}; i for {y, p, f}
                    # Latest transition density
                    logq_latest_i = logq_latest[n]

                    # Latest filter density
                    ∑logπ_latest_i = ∑logπ_latest[n]

                    # Proposals
                    p_propose_i = rand(𝒫[n])[1]    # Δy(t) or y(t+Δt)
                    y′_propose_i = prop.diff ? y[j_prop][i] + p_propose_i : p_propose_i
                    f_propose_i = filt.diff ? y′_propose_i .- getindex.(y[j_filt], i) : fill(y′_propose_i, n_filt)    # y(t+Δt) or Δy(t)

                    logq_propose_i = logq[n](p_propose_i)
                    ∑logπ_propose_i = sum([logπ_ij(f_ij) for (logπ_ij, f_ij) ∈ zip(logπ[n, :], f_propose_i)])

                    # Posteriors
                    logρ_propose = ∑logπ_propose_i + logq_propose_i
                    logρ_latest = ∑logπ_latest_i + logq_latest_i

                    # Accept/reject proposal
                    α = min(1, exp(logρ_propose - logρ_latest))
                    if rand() < α
                        y′_latest[i] = y′_propose_i    # accept sample
                        logq_latest[n] = logq_propose_i    # accept prior
                        ∑logπ_latest[n] = ∑logπ_propose_i    # accept likelihood
                    end
                end
            end

            # UPDATE STATES
            Ŷ_k[:, past+j] = y′_latest    # filtered sample
            Z[:, 2:end] = Z[:, 1:end-1]    # shift phase matrix to the right
            Z[:, 1] = encode([Y[:, j+1:end] Ŷ_k[:, past+1:past+j]][:, end-(n-1):end], emb)[:, end]
        end

        return Ŷ_k
    end

    function sample_phase(Z)
        Ŷ_k = zeros(dims, past+horizon)
        Ŷ_k[:, 1:past] = Ŷ[:, 1:past, 1]

        for j ∈ 1:horizon
            # INITIALIZE LATEST ACCEPTED FUTURE STATES
            y = [Ŷ_k[:, past+j - dt] for dt ∈ Δt]    # initialize data (vector of vectors)
            z = [Z[:, dt] for dt ∈ Δt]    # initialize phase (vector of vectors)

            ignore = .!isnan.(data[:, j])    # DON'T SAMPLE, DON'T FILTER
            i_prop = (1:dims)[.!ignore]    # propagated data vars
            y′_latest = propagate(prop, z[j_prop], y[j_prop], i_prop, δ=δ)    # initial proposed data (vector)
            y′_latest[ignore] = data[ignore, j]

            Y_past = [Y[:, j+1:end] Ŷ_k[:, past+1:past+j-1]][:, end-(n-2):end]
            z′_latest = encode([Y_past y′_latest], emb)[:, end]    # initial proposed phase (vector)

            p_latest = prop.diff ? y′_latest - y[j_prop] : y′_latest    # initial proposed propogation (vector)
            f_latest = filt.diff ? [z′_latest - ζ for ζ ∈ z[j_filt]] : fill(z′_latest, n_filt)    # ... filtration (vector of vectors)

            # FILTER DISTRIBUTION: z(t) ↦ z(t+Δt) or Δz(t)
            keep = filt.vars .∈ Ref(vcat(emb.idx[i_prop]...))    # ignore filter vars with provided data
            ℱ = hcat([
                [ρ(z_j[:, 1:1], θ.ϵ^2 + δ) for (ρ, θ) ∈ zip(ρ_j[keep], θ_j[keep])]
            for (ρ_j, θ_j, z_j) ∈ zip(eachcol(filt.model), eachcol(filt.θ), z[j_filt])]...)    # filter distributions
            logπ = [x -> logpdf(X, [x]) for X ∈ ℱ]    # matrix of filter densities (minus ignored and unfiltered)
            i_filt = filt.vars[keep]    # final filtered PHASE vars
            ∑logπ_latest = sum(hcat([
                [logπ_ij(f_ij) for (logπ_ij, f_ij) ∈ zip(logπ_j, f_j[i_filt])]
            for (logπ_j, f_j) ∈ zip(eachcol(logπ), f_latest)]...), dims=2)[:]    # vector of sums (minus ignored and unfiltered)

            # PROPAGATOR DISTRIBUTION: z(t) ↦ x(t+Δt), i.e., Δy(t) or y(t+Δt)
            keep = [any(i .∈ Ref(i_filt)) for i ∈ emb.idx]
            i_prop = (1:dims)[keep]    # filtered data vars
            𝒫 = [ρ(z[j_prop][:, 1:1], θ.ϵ^2 + δ) for (ρ, θ) ∈ zip(prop.model[keep], prop.θ[keep])]    # transition distributions
            logq = [x -> logpdf(X, [x]) for X ∈ 𝒫]    # vector of transition densities (minus ignored)
            logq_latest = [logq_i(p_i) for (logq_i, p_i) ∈ zip(logq, p_latest[keep])]    # vector of values (minus ignored)

            I = [emb.idx[i] .∈ Ref(i_filt) for i ∈ i_prop]    # phase indices correspoinding to filter
            N = [(1:length(emb.idx[i]))[I[n]] for (n, i) ∈ enumerate(i_prop)]    # filter indices corresponding to propagator
            ∑logπ_latest = [sum(∑logπ_latest[n]) for n ∈ N]

            # RUN GIBBS SAMPLING
            for _ ∈ 1:n_mcmc
                for (n, i) ∈ enumerate(i_prop)    # n for logq; N for logπ; i for {y, p}; I for {z, f}
                    # Latest transition density
                    logq_latest_i = logq_latest[n]

                    # Latest filter density
                    ∑logπ_latest_i = ∑logπ_latest[n]

                    # Proposals
                    p_propose_i = rand(𝒫[n])[1]    # Δy(t) or y(t+Δt)
                    y′_propose = y′_latest[:]
                    y′_propose[i] = prop.diff ? y[j_prop][i] + p_propose_i : p_propose_i
                    z′_propose_i = encode([Y_past y′_propose], emb, i)[:, end]
                    f_propose_i = filt.diff ? [(z′_propose_i - ζ[emb.idx[i]])[I[n]] for ζ ∈ z[j_filt]] : fill(z′_propose_i[I[n]], n_filt)    # z(t+Δt) or Δz(t)

                    logq_propose_i = logq[n](p_propose_i)
                    ∑logπ_propose_i = sum([logπ_ij(f_ij) for (logπ_ij, f_ij) ∈ zip(logπ[N[n], :], hcat(f_propose_i...))])

                    # Posteriors
                    logρ_propose = ∑logπ_propose_i + logq_propose_i
                    logρ_latest = ∑logπ_latest_i + logq_latest_i

                    # Accept/reject proposal
                    α = min(1, exp(logρ_propose - logρ_latest))
                    if rand() < α
                        y′_latest[i] = y′_propose[i]    # accept data sample
                        z′_latest[emb.idx[i]] = z′_propose_i[:]    # accept phase sample
                        logq_latest[n] = logq_propose_i    # accept prior
                        ∑logπ_latest[n] = ∑logπ_propose_i    # accept likelihood
                    end
                end
            end

            # UPDATE STATES
            Ŷ_k[:, past+j] = y′_latest    # filtered sample
            Z[:, 2:end] = Z[:, 1:end-1]    # shift phase matrix to the right
            Z[:, 1] = z′_latest
        end

        return Ŷ_k
    end

    sample = filt.phase ? sample_phase : sample_data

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

    return Ŷ[:, past:end, :]
end
sample_data(
    y::AbstractVector{<:Real},
    prop::Propagator,
    filt::Filter,
    emb::Embedding;
    horizon::Int=1,
    n_samples::Int=1,
    n_mcmc::Int=1,
    δ::Real=1e-9,
    progress::Bool=true,
    parallel::Bool=false,
    data::AbstractVector{<:Real}=fill(NaN, horizon)
) = sample_data(
    y', prop, filt, emb,
    horizon=horizon, n_samples=n_samples, n_mcmc=n_mcmc, δ=δ, progress=progress, parallel=parallel, data=data'
)[1, :, :]
