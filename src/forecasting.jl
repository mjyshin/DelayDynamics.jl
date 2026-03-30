#===========================#
#= Forecast results object =#
#===========================#

struct Forecast
    samples::AbstractArray{<:Real}
    stats::Union{NamedTuple, Vector{<:NamedTuple}}
    n_samples::Int
    function Forecast(
        samples::AbstractArray{<:Real},
        stats::Union{NamedTuple, Vector{<:NamedTuple}},
        n_samples::Int
    )
        if typeof(stats) <: NamedTuple
            @assert n_samples == stats.n "Sample size mismatch."
        else
            @assert all(n_samples .== getindex.(stats, :n)) "Sample size mismatch."
        end
        @assert n_samples == size(samples)[end] "Sample size mismatch."
        new(samples, stats, n_samples)
    end
end
function Forecast(samples::AbstractArray{<:Real}, sig::AbstractVector{<:Real}=[0.5, 0.9])
    if ndims(samples) > 2
        stats = get_stats.(eachslice(samples, dims=1), Ref(sig))
    else
        stats = get_stats(samples, sig)
    end
    n_samples = size(samples)[end]
    Forecast(samples, stats, n_samples)
end
Forecast(cast::Forecast, sig::AbstractVector{<:Real}=[0.5, 0.9]) = Forecast(cast.samples, sig)

Base.length(cast::Forecast) = begin
    typeof(cast) <: NamedTuple ? 1 : length(cast.stats)
end
Base.getindex(cast::Forecast, i::Int) = begin
    typeof(cast) <: NamedTuple ? Forecast(cast.samples, cast.stats) :
    Forecast(cast.samples[i, :, :], cast.stats[i], cast.n_samples)
end


#=========================#
#= Forecasting functions =#
#=========================#

function forecast(
    dyn::PhaseDynamics,
    Y::AbstractMatrix{<:Real};
    horizon::Int=1,
    n_samples::Int=1,
    δ::Real=1e-9,
    progress::Bool=true,
    parallel::Bool=false,
    data::AbstractMatrix{<:Real}=fill(NaN, size(Y, 1), horizon),
    sig::AbstractVector{<:Real}=[0.5, 0.9]
)
    # Check dimensionality match
    M = dyn.emb.dims_in    # data dims
    @assert size(Y, 1) == M
    @assert size(data, 1) == M

    # Commonly used objects and values
    emb = dyn.emb
    d = emb.d
    τ = emb.τ
    prop = dyn.prop
    Δt_prop = prop.Δt
    Δt_max = Δt_prop

    Ŷ = zeros(M, Δt_max+horizon, n_samples)    # initialize forecast matrix
    Ŷ0 = Y[:, end-(Δt_max-1):end]    # initial values

    n = (d - 1)τ + Δt_max    # data needed to embed last Δt_max points
    Y = Y[:, end-(n-1):end]    # drop unnecessary data for embedding
    Z = cat([encode(emb, Y) for _ ∈ 1:n_samples]..., dims=3)    # Δt_max points

    data = size(data, 2) < horizon ? [data fill(NaN, M, horizon-size(data, 2))] : data
    n = (d - 1)τ + 1    # data needed to embed 1 (future) point

    function sample(Z; kwargs...)
        Ŷ_k = zeros(M, Δt_max+horizon)
        Ŷ_k[:, 1:Δt_max] = Ŷ0

        for j ∈ 1:horizon
            # (1) Present states (data and phase)
            j_y = j + (Δt_max - Δt_prop)
            y = Ŷ_k[:, j_y]    # present data to prop from
            j_z = 1 + (Δt_max - Δt_prop)
            z = Z[:, j_z]    # present phase to prop from

            # (2) Sample future data
            ignore = .!isnan.(data[:, j])    # DON'T SAMPLE THESE
            i_prop = (1:M)[.!ignore]
            y′ = propagate(prop, z, y, vars=i_prop, δ=δ)
            y′[ignore] .= data[ignore, j]    # fix values

            # (3) Compute future phase
            Y_min = [Y[:, 1+j:end] Ŷ_k[:, Δt_max .+ (1:j-1)] y′][:, end-(n-1):end]    # minimal data for embedding
            z′ = encode(emb, Y_min)[:, end]

            # (4) Update data and phase matrices
            Ŷ_k[:, Δt_max+j] = y′    # update data matrix
            Z[:, 1:end-1] = Z[:, 2:end]    # shift phase matrix to the left
            Z[:, end] = z′    # update phase matrix
        end

        return Ŷ_k
    end

    pm = progress ? Progress(n_samples) : nothing
    if parallel
        Threads.@threads for k ∈ 1:n_samples
            Ŷ[:, :, k] = sample(Z[:, :, k])
            if progress next!(pm) end
        end
    else
        for k ∈ 1:n_samples
            Ŷ[:, :, k] = sample(Z[:, :, k])
            if progress next!(pm) end
        end
    end
    if progress finish!(pm) end

    Ŷ = Ŷ[:, Δt_max:end, :]

    return Forecast(Ŷ, sig)
end
forecast(
    dyn::PhaseDynamics,
    y::AbstractVector{<:Real};
    horizon::Int=1,
    n_samples::Int=1,
    δ::Real=1e-9,
    progress::Bool=true,
    parallel::Bool=false,
    data::AbstractVector{<:Real}=fill(NaN, horizon)
) = begin
    cast = forecast(
        dyn, y',
        horizon=horizon, n_samples=n_samples, δ=δ, progress=progress, parallel=parallel, data=data'
    )
    Forecast(cast.samples[1, :, :], cast.stats[1])
end

function forecast(dyn::FilteredDynamics,
    Y::AbstractMatrix{<:Real};
    horizon::Int=1,
    n_samples::Int=1,
    n_mcmc::Int=1,
    δ::Real=1e-9,
    progress::Bool=true,
    parallel::Bool=false,
    data::AbstractMatrix{<:Real}=fill(NaN, size(Y, 1), horizon),
    sig::AbstractVector{<:Real}=[0.5, 0.9]
)
    # Special case where filtering adds no value
    if !dyn.filt.phase &&    # filter data
        dyn.phase.prop.delta == dyn.filt.delta &&    # prop/filt Δy or y
        dyn.phase.prop.Δt:dyn.phase.prop.Δt == dyn.filt.Δt    # same Δt
        return forecast(
            dyn.phase,
            Y,
            horizon=horizon,
            n_samples=n_samples,
            δ=δ,
            progress=progress,
            parallel=parallel,
            data=data,
            sig=sig
        )
    end

    # Check dimensionality match
    M = dyn.phase.emb.dims_in    # data dims
    @assert size(Y, 1) == M
    @assert size(data, 1) == M

    # Commonly used objects and values
    emb = dyn.phase.emb
    d = emb.d
    τ = emb.τ
    prop = dyn.phase.prop
    Δt_prop = prop.Δt
    filt = dyn.filt
    Δt_filt = filt.Δt
    Δt_max = maximum([Δt_prop; Δt_filt])

    Ŷ = zeros(M, Δt_max+horizon, n_samples)    # initialize forecast matrix
    Ŷ0 = Y[:, end-(Δt_max-1):end]    # initial values

    n = (d - 1)τ + Δt_max    # data needed to embed last Δt_max points
    Y = Y[:, end-(n-1):end]    # drop unnecessary data for embedding
    Z = cat([encode(emb, Y) for _ ∈ 1:n_samples]..., dims=3)    # Δt_max points

    data = size(data, 2) < horizon ? [data fill(NaN, M, horizon-size(data, 2))] : data
    n = (d - 1)τ + 1    # data needed to embed 1 (future) point

    function filter_data(Z)
        Ŷ_k = zeros(M, Δt_max+horizon)
        Ŷ_k[:, 1:Δt_max] = Ŷ0

        for j ∈ 1:horizon
            # (1) Present states (data and phase)
            j_y_prop = j + (Δt_max - Δt_prop)
            y_prop = Ŷ_k[:, j_y_prop]    # present data to prop from
            j_z_prop = 1 + (Δt_max - Δt_prop)
            z_prop = Z[:, j_z_prop]    # present phase to prop from

            # (2) Sample future data
            ignore = .!isnan.(data[:, j])    # DON'T SAMPLE THESE
            i_prop = (1:M)[.!ignore]
            y′ = propagate(prop, z_prop, y_prop, vars=i_prop, δ=δ)    # initial proposal
            y′[ignore] .= data[ignore, j]    # fix values

            # (3) Filter future data
            i_filt = intersect(i_prop, filt.vars)
            logq = [filter(prop, z_prop, y′[i], x=y_prop[i], var=i, δ=δ) for i ∈ i_filt]

            j_y_filt = j .+ (Δt_max .- Δt_filt)    # in chronological order
            Y_filt = Ŷ_k[:, j_y_filt]    # present data to filter from
            j_z_filt = 1 .+ (Δt_max .- Δt_filt)    # in chronological order
            Z_filt = Z[:, j_z_filt]    # present phase(s) to filter from
            ∑logπ = [sum(filter(filt, Z_filt, y′[i], x=Y_filt[i, :], var=i, δ=δ)) for i ∈ i_filt]
            logρ = ∑logπ + logq    # initial posterior

            # Gibbs sampler
            for _ ∈ 1:n_mcmc
                for i ∈ i_filt
                    # (3.a) Propose new sample
                    y′_i = propagate(prop, z_prop, y_prop[i], var=i, δ=δ)

                    # (3.b) Filter proposal
                    logq_i = filter(prop, z_prop, y′_i, x=y_prop[i], var=i, δ=δ)
                    ∑logπ_i = sum(filter(filt, Z_filt, y′_i, x=Y_filt[i, :], var=i, δ=δ))
                    logρ_i = ∑logπ_i + logq_i    # new i-th posterior

                    # (3.c) Accept or reject proposal
                    α = min(1, exp(logρ_i - logρ[i]))
                    if rand() < α
                        y′[i] = y′_i    # accept i-th proposal
                        logρ[i] = logρ_i    # accept i-th posterior
                    end
                end
            end

            # (4) Compute future phase
            Y_min = [Y[:, 1+j:end] Ŷ_k[:, Δt_max .+ (1:j-1)] y′][:, end-(n-1):end]    # minimal data for embedding
            z′ = encode(emb, Y_min)[:, end]

            # (5) Update data and phase matrices
            Ŷ_k[:, Δt_max+j] = y′    # update data matrix
            Z[:, 1:end-1] = Z[:, 2:end]    # shift phase matrix to the left
            Z[:, end] = z′    # update phase matrix
        end

        return Ŷ_k
    end
    function filter_phase(Z)
        Ŷ_k = zeros(M, Δt_max+horizon)
        Ŷ_k[:, 1:Δt_max] = Ŷ0

        for j ∈ 1:horizon
            # (1) Present states (data and phase)
            j_y_prop = j + (Δt_max - Δt_prop)
            y_prop = Ŷ_k[:, j_y_prop]    # present data to prop from
            j_z_prop = 1 + (Δt_max - Δt_prop)
            z_prop = Z[:, j_z_prop]    # present phase to prop from

            # (2) Sample future data
            ignore = .!isnan.(data[:, j])    # DON'T SAMPLE THESE
            i_ignore = (1:M)[ignore]
            i_prop = (1:M)[.!ignore]
            y′ = propagate(prop, z_prop, y_prop, vars=i_prop, δ=δ)    # initial proposal
            y′[ignore] .= data[ignore, j]    # fix values

            # (4) Compute future phase
            Y_min = [Y[:, 1+j:end] Ŷ_k[:, Δt_max .+ (1:j-1)] y′][:, end-(n-1):end]    # minimal data for embedding
            z′ = encode(emb, Y_min)[:, end]

            # (5) Filter future phase
            i_filt = setdiff(filt.vars, i_ignore)
            # display(1); @assert 0 == 1
            logq = [filter(prop, z_prop, y′[i], x=y_prop[i], var=i, δ=δ) for i ∈ i_prop]

            j_z_filt = 1 .+ (Δt_max .- Δt_filt)    # in chronological order
            Z_filt = Z[:, j_z_filt]    # present phase(s) to filter from
            ∑logπ = sum([sum(filter(filt, Z_filt, z′[i], x=Z_filt[i, :], var=i, δ=δ)) for i ∈ i_filt])
            logρ = ∑logπ .+ logq    # initial posterior

            # Gibbs sampler
            for _ ∈ 1:n_mcmc
                for i ∈ i_prop
                    # (3.a) Propose new sample
                    y′_i = propagate(prop, z_prop, y_prop[i], var=i, δ=δ)
                    Y_min′ = copy(Y_min)
                    Y_min′[i, end] = y′_i
                    z = encode(emb, Y_min′)[:, end]
                    # display(z); @assert 0 == 1

                    # (3.b) Filter proposal
                    logq_i = filter(prop, z_prop, y′_i, x=y_prop[i], var=i, δ=δ)
                    ∑logπ′ = sum([sum(filter(filt, Z_filt, z[k], x=Z_filt[k, :], var=k, δ=δ)) for k ∈ i_filt])
                    logρ_i = ∑logπ′ + logq_i    # new i-th posterior

                    # (3.c) Accept or reject proposal
                    α = min(1, exp(logρ_i - logρ[i]))
                    if rand() < α
                        Y_min[i, end] = y′_i    # accept i-th data proposal
                        logρ[i] = logρ_i    # accept posterior
                        z′ = z    # accept phase proposal
                    end
                end
            end

            # (5) Update data and phase matrices
            Ŷ_k[:, Δt_max+j] = y′    # update data matrix
            Z[:, 1:end-1] = Z[:, 2:end]    # shift phase matrix to the left
            Z[:, end] = z′    # update phase matrix
        end

        return Ŷ_k
    end

    sample = filt.phase ? filter_phase : filter_data

    pm = progress ? Progress(n_samples) : nothing
    if parallel
        Threads.@threads for k ∈ 1:n_samples
            Ŷ[:, :, k] = sample(Z[:, :, k])
            if progress next!(pm) end
        end
    else
        for k ∈ 1:n_samples
            Ŷ[:, :, k] = sample(Z[:, :, k])
            if progress next!(pm) end
        end
    end
    if progress finish!(pm) end

    Ŷ = Ŷ[:, Δt_max:end, :]

    return Forecast(Ŷ, sig)
end

# function sample_data(
#     Y::AbstractMatrix{<:Real},
#     emb::Embedding,
#     prop::Propagator;
#     horizon::Int=1,
#     n_samples::Int=1,
#     δ::Real=1e-9,
#     progress::Bool=true,
#     parallel::Bool=false,
#     data::AbstractMatrix{<:Real}=fill(NaN, size(Y, 1), horizon)
# )
#     M = size(Y, 1)    # data dims
#     @assert length(prop.model) == M
#     @assert size(data, 1) == M

#     Ŷ = zeros(M, prop.Δt+horizon, n_samples)    # initialize forecast matrix
#     Ŷ0 = Y[:, end-(prop.Δt-1):end]    # initial values

#     n = (emb.d - 1)*emb.τ + prop.Δt    # data needed to embed last Δt points
#     Y = Y[:, end-(n-1):end]    # drop unnecessary data for embedding
#     Z = cat([encode(Y, emb) for _ ∈ 1:n_samples]..., dims=3)

#     data = size(data, 2) < horizon ? [data fill(NaN, M, horizon-size(data, 2))] : data
#     n = (emb.d - 1)*emb.τ + 1    # data needed to embed last point

#     function sample(Z)
#         Ŷ_k = zeros(M, prop.Δt+horizon)
#         Ŷ_k[:, 1:prop.Δt] = Ŷ0

#         for j ∈ 1:horizon
#             # (1) Present states
#             y = Ŷ_k[:, j]    # present data (vector)
#             z = Z[:, 1]    # present phase (vector)

#             # (2) Sample future states
#             ignore = .!isnan.(data[:, j])    # DON'T SAMPLE THESE
#             y′ = propagate(prop, z, y, (1:M)[.!ignore], δ=δ)
#             y′[ignore] .= data[ignore, j]

#             # (3) Update output matrix
#             Ŷ_k[:, prop.Δt+j] = y′
#             Z[:, 1:end-1] = Z[:, 2:end]    # shift phase matrix to the left
#             Z[:, end] = encode([Y[:, j+1:end] Ŷ_k[:, prop.Δt+1:prop.Δt+j]][:, end-(n-1):end], emb)[:, end]
#         end

#         return Ŷ_k
#     end

#     pm = progress ? Progress(n_samples) : nothing
#     if parallel
#         Threads.@threads for k ∈ 1:n_samples
#             Ŷ[:, :, k] = sample(Z[:, :, k])
#             if progress next!(pm) end
#         end
#     else
#         for k ∈ 1:n_samples
#             Ŷ[:, :, k] = sample(Z[:, :, k])
#             if progress next!(pm) end
#         end
#     end
#     if progress finish!(pm) end

#     return Ŷ[:, prop.Δt:end, :]
# end
# sample_data(
#     y::AbstractVector{<:Real},
#     emb::Embedding,
#     prop::Propagator;
#     horizon::Int=1,
#     n_samples::Int=1,
#     δ::Real=1e-9,
#     progress::Bool=true,
#     parallel::Bool=false,
#     data::AbstractVector{<:Real}=fill(NaN, horizon)
# ) = sample_data(
#     y', emb, prop,
#     horizon=horizon, n_samples=n_samples, δ=δ, progress=progress, parallel=parallel, data=data'
# )[1, :, :]


# function sample_data(
#         Y::AbstractMatrix{<:Real},
#         prop::Propagator,
#         filt::Filter,
#         emb::Embedding;
#         horizon::Int=1,
#         n_samples::Int=1,
#         n_mcmc::Int=1,
#         δ::Real=1e-9,
#         progress::Bool=true,
#         parallel::Bool=false,
#         data::AbstractMatrix{<:Real}=fill(NaN, size(Y, 1), horizon)
#     )
#     @assert !prop.phase
#     dims = size(Y, 1)    # data dims
#     @assert length(prop.model) == dims
#     @assert size(data, 1) == dims

#     Δt = unique([prop.Δt; filt.Δt])
#     j_prop = findfirst(x -> x == prop.Δt, Δt)    # prop index (scalar)
#     j_filt = findall(x -> x ∈ filt.Δt, Δt)    # filt indices (vector)
#     n_filt = length(j_filt)
#     past = maximum(Δt)
#     Ŷ = zeros(dims, past+horizon, n_samples)
#     Ŷ[:, 1:past, :] .= Y[:, end-(past-1):end]
#     Ẑ = encode(Y, emb)[:, end:-1:end-(past-1)]    # initial phases for filter t-1, ..., t-p (in that order)

#     n = (emb.d-1)*emb.τ + 1
#     Y = Y[:, end-(n-1):end]    # drop unnecessary data for embedding

#     data = size(data, 2) < horizon ? [data fill(NaN, dims, horizon-size(data, 2))] : data

#     function sample_data(Z)
#         Ŷ_k = zeros(dims, past+horizon)
#         Ŷ_k[:, 1:past] = Ŷ[:, 1:past, 1]

#         for j ∈ 1:horizon
#             # INITIALIZE LATEST ACCEPTED FUTURE STATES
#             y = [Ŷ_k[:, past+j - dt] for dt ∈ Δt]    # initialize data (vector of vectors)
#             z = [Z[:, dt] for dt ∈ Δt]    # initialize phase (vector of vectors)

#             ignore = .!isnan.(data[:, j])    # DON'T SAMPLE, DON'T FILTER
#             i_prop = (1:dims)[.!ignore]    # propagated data vars
#             y′_latest = propagate(prop, z[j_prop], y[j_prop], i_prop, δ=δ)    # initial proposed data (vector)
#             y′_latest[ignore] = data[ignore, j]

#             p_latest = prop.diff ? y′_latest - y[j_prop] : y′_latest    # initial proposed propogation (vector)
#             f_latest = filt.diff ? [y′_latest - υ for υ ∈ y[j_filt]] : fill(y′_latest, n_filt)    # ... filtration (vector of vectors)

#             # FILTER DISTRIBUTION: i ∈ filt.vars
#             i_filt = filt.vars[filt.vars .∈ Ref(i_prop)]    # final filtered DATA vars
#             m_filt = findall(x -> x ∈ i_filt, filt.vars)    # convert from prop idx to filt idx
#             logπ = [i ∈ i_filt ?
#                 [x -> logpdf(ρ_ij(z_j[:, 1:1], θ_ij.ϵ^2 + δ), [x]) for (ρ_ij, θ_ij, z_j) ∈ zip(ρ_i, θ_i, z[j_filt])] :
#             nothing for (i, ρ_i, θ_i) ∈ zip(filt.vars, eachrow(filt.model), eachrow(filt.θ))]
#             ∑logπ_latest = [isnothing(logπ_i) ? NaN :
#                 sum([logπ_ij(f_j[i]) for (logπ_ij, f_j) ∈ zip(logπ_i, f_latest)])
#             for (i, logπ_i) ∈ zip(filt.vars, logπ)]    # vector of sums (minus ignored and unfiltered)

#             # PROPAGATOR DISTRIBUTION: i ∈ 1:dims
#             𝒫 = [i ∈ i_filt ?
#                 ρ_i(z[j_prop][:, 1:1], θ_i.ϵ^2 + δ) :
#             nothing for (i, (ρ_i, θ_i)) ∈ enumerate(zip(prop.model, prop.θ))]    # transition distributions
#             logq = [isnothing(X) ? nothing : x -> logpdf(X, [x]) for X ∈ 𝒫]    # vector of transition densities (minus ignored)
#             logq_latest = [isnothing(logq_i) ? NaN : logq_i(p_i) for (logq_i, p_i) ∈ zip(logq, p_latest)]    # vector of values (minus ignored)

#             # RUN GIBBS SAMPLING
#             for _ ∈ 1:n_mcmc
#                 for i ∈ i_filt    # n for {logq, logπ}; i for {y, p, f}
#                     # Latest transition density
#                     logq_latest_i = logq_latest[i]

#                     # Latest filter density
#                     m = m_filt[i]
#                     ∑logπ_latest_i = ∑logπ_latest[m]

#                     # Proposals
#                     p_propose_i = rand(𝒫[i])[1]    # Δy(t) or y(t+Δt)
#                     y′_propose_i = prop.diff ? y[j_prop][i] + p_propose_i : p_propose_i
#                     f_propose_i = filt.diff ? y′_propose_i .- getindex.(y[j_filt], i) : fill(y′_propose_i, n_filt)    # y(t+Δt) or Δy(t)

#                     logq_propose_i = logq[i](p_propose_i)
#                     ∑logπ_propose_i = sum([logπ_ij(f_ij) for (logπ_ij, f_ij) ∈ zip(logπ[m], f_propose_i)])

#                     # Posteriors
#                     logρ_propose = ∑logπ_propose_i + logq_propose_i
#                     logρ_latest = ∑logπ_latest_i + logq_latest_i

#                     # Accept/reject proposal
#                     α = min(1, exp(logρ_propose - logρ_latest))
#                     if rand() < α
#                         y′_latest[i] = y′_propose_i    # accept sample
#                         logq_latest[i] = logq_propose_i    # accept prior
#                         ∑logπ_latest[m] = ∑logπ_propose_i    # accept likelihood
#                     end
#                 end
#             end

#             # UPDATE STATES
#             Ŷ_k[:, past+j] = y′_latest    # filtered sample
#             Z[:, 2:end] = Z[:, 1:end-1]    # shift phase matrix to the right
#             Z[:, 1] = encode([Y[:, j+1:end] Ŷ_k[:, past+1:past+j]][:, end-(n-1):end], emb)[:, end]
#         end

#         return Ŷ_k
#     end

#     function sample_phase(Z)
#         Ŷ_k = zeros(dims, past+horizon)
#         Ŷ_k[:, 1:past] = Ŷ[:, 1:past, 1]

#         for j ∈ 1:horizon
#             # INITIALIZE LATEST ACCEPTED FUTURE STATES
#             y = [Ŷ_k[:, past+j - dt] for dt ∈ Δt]    # initialize data (vector of vectors)
#             z = [Z[:, dt] for dt ∈ Δt]    # initialize phase (vector of vectors)

#             ignore = .!isnan.(data[:, j])    # DON'T SAMPLE, DON'T FILTER
#             i_prop = (1:dims)[.!ignore]    # propagated data vars
#             y′_latest = propagate(prop, z[j_prop], y[j_prop], i_prop, δ=δ)    # initial proposed data (vector)
#             y′_latest[ignore] = data[ignore, j]

#             Y_past = [Y[:, j+1:end] Ŷ_k[:, past+1:past+j-1]][:, end-(n-2):end]
#             z′_latest = encode([Y_past y′_latest], emb)[:, end]    # initial proposed phase (vector)

#             p_latest = prop.diff ? y′_latest - y[j_prop] : y′_latest    # initial proposed propogation (vector)
#             f_latest = filt.diff ? [z′_latest - ζ for ζ ∈ z[j_filt]] : fill(z′_latest, n_filt)    # ... filtration (vector of vectors)

#             # FILTER DISTRIBUTION: z(t) ↦ z(t+Δt) or Δz(t)
#             keep = filt.vars .∈ Ref(vcat(emb.idx[i_prop]...))    # ignore filter vars with provided data
#             ℱ = hcat([
#                 [ρ(z_j[:, 1:1], θ.ϵ^2 + δ) for (ρ, θ) ∈ zip(ρ_j[keep], θ_j[keep])]
#             for (ρ_j, θ_j, z_j) ∈ zip(eachcol(filt.model), eachcol(filt.θ), z[j_filt])]...)    # filter distributions
#             logπ = [x -> logpdf(X, [x]) for X ∈ ℱ]    # matrix of filter densities (minus ignored and unfiltered)
#             i_filt = filt.vars[keep]    # final filtered PHASE vars
#             ∑logπ_latest = sum(hcat([
#                 [logπ_ij(f_ij) for (logπ_ij, f_ij) ∈ zip(logπ_j, f_j[i_filt])]
#             for (logπ_j, f_j) ∈ zip(eachcol(logπ), f_latest)]...), dims=2)[:]    # vector of sums (minus ignored and unfiltered)

#             # PROPAGATOR DISTRIBUTION: z(t) ↦ x(t+Δt), i.e., Δy(t) or y(t+Δt)
#             keep = [any(i .∈ Ref(i_filt)) for i ∈ emb.idx]
#             i_prop = (1:dims)[keep]    # filtered data vars
#             𝒫 = [ρ(z[j_prop][:, 1:1], θ.ϵ^2 + δ) for (ρ, θ) ∈ zip(prop.model[keep], prop.θ[keep])]    # transition distributions
#             logq = [x -> logpdf(X, [x]) for X ∈ 𝒫]    # vector of transition densities (minus ignored)
#             logq_latest = [logq_i(p_i) for (logq_i, p_i) ∈ zip(logq, p_latest[keep])]    # vector of values (minus ignored)

#             I = [emb.idx[i] .∈ Ref(i_filt) for i ∈ i_prop]    # phase indices correspoinding to filter
#             N = [(1:length(emb.idx[i]))[I[n]] for (n, i) ∈ enumerate(i_prop)]    # filter indices corresponding to propagator
#             ∑logπ_latest = [sum(∑logπ_latest[n]) for n ∈ N]

#             # RUN GIBBS SAMPLING
#             for _ ∈ 1:n_mcmc
#                 for (n, i) ∈ enumerate(i_prop)    # n for logq; N for logπ; i for {y, p}; I for {z, f}
#                     # Latest transition density
#                     logq_latest_i = logq_latest[n]

#                     # Latest filter density
#                     ∑logπ_latest_i = ∑logπ_latest[n]

#                     # Proposals
#                     p_propose_i = rand(𝒫[n])[1]    # Δy(t) or y(t+Δt)
#                     y′_propose = y′_latest[:]
#                     y′_propose[i] = prop.diff ? y[j_prop][i] + p_propose_i : p_propose_i
#                     z′_propose_i = encode([Y_past y′_propose], emb, i)[:, end]
#                     f_propose_i = filt.diff ? [(z′_propose_i - ζ[emb.idx[i]])[I[n]] for ζ ∈ z[j_filt]] : fill(z′_propose_i[I[n]], n_filt)    # z(t+Δt) or Δz(t)

#                     logq_propose_i = logq[n](p_propose_i)
#                     ∑logπ_propose_i = sum([logπ_ij(f_ij) for (logπ_ij, f_ij) ∈ zip(logπ[N[n], :], hcat(f_propose_i...))])

#                     # Posteriors
#                     logρ_propose = ∑logπ_propose_i + logq_propose_i
#                     logρ_latest = ∑logπ_latest_i + logq_latest_i

#                     # Accept/reject proposal
#                     α = min(1, exp(logρ_propose - logρ_latest))
#                     if rand() < α
#                         y′_latest[i] = y′_propose[i]    # accept data sample
#                         z′_latest[emb.idx[i]] = z′_propose_i[:]    # accept phase sample
#                         logq_latest[n] = logq_propose_i    # accept prior
#                         ∑logπ_latest[n] = ∑logπ_propose_i    # accept likelihood
#                     end
#                 end
#             end

#             # UPDATE STATES
#             Ŷ_k[:, past+j] = y′_latest    # filtered sample
#             Z[:, 2:end] = Z[:, 1:end-1]    # shift phase matrix to the right
#             Z[:, 1] = z′_latest
#         end

#         return Ŷ_k
#     end

#     sample = filt.phase ? sample_phase : sample_data

#     pm = progress ? Progress(n_samples) : nothing
#     if parallel
#         Threads.@threads for k ∈ 1:n_samples
#             Ŷ[:, :, k] = sample(Ẑ[:, :])
#             if progress next!(pm) end
#         end
#     else
#         for k ∈ 1:n_samples
#             Ŷ[:, :, k] = sample(Ẑ[:, :])
#             if progress next!(pm) end
#         end
#     end
#     if progress finish!(pm) end

#     return Ŷ[:, past:end, :]
# end
# sample_data(
#     y::AbstractVector{<:Real},
#     prop::Propagator,
#     filt::Filter,
#     emb::Embedding;
#     horizon::Int=1,
#     n_samples::Int=1,
#     n_mcmc::Int=1,
#     δ::Real=1e-9,
#     progress::Bool=true,
#     parallel::Bool=false,
#     data::AbstractVector{<:Real}=fill(NaN, horizon)
# ) = sample_data(
#     y', prop, filt, emb,
#     horizon=horizon, n_samples=n_samples, n_mcmc=n_mcmc, δ=δ, progress=progress, parallel=parallel, data=data'
# )[1, :, :]
