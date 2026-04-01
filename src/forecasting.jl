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
function Forecast(
    samples::AbstractArray{<:Real},
    sig::AbstractVector{<:Real},
    f::Function=identity
)
    samples = f.(samples)
    if ndims(samples) > 2
        stats = get_stats.(eachslice(samples, dims=1), Ref(sig))
    else
        stats = get_stats(samples, sig)
    end
    n_samples = size(samples)[end]
    Forecast(samples, stats, n_samples)
end
Forecast(cast::Forecast, sig::AbstractVector{<:Real}, f::Function=identity) = Forecast(cast.samples, sig, f)

Base.length(cast::Forecast) = begin
    typeof(cast.stats) <: NamedTuple ? 1 : length(cast.stats)
end
Base.getindex(cast::Forecast, i::Int) = begin
    typeof(cast.stats) <: NamedTuple ?
    Forecast(reshape(cast.samples, 1, size(cast.samples)...), [cast.stats], cast.n_samples)[i] :
    Forecast(cast.samples[i, :, :], cast.stats[i], cast.n_samples)
end
Base.iterate(cast::Forecast) = (cast[1], 2)
Base.iterate(cast::Forecast, i::Int) = i > length(cast) ? nothing : (cast[i], i+1)


#======================#
#= Simple forecasting =#
#======================#

function forecast(
    dyn::PhaseDynamics,
    Y::AbstractMatrix{<:Real};
    horizon::Int=1,
    n_samples::Int=1,
    δ::Real=1e-9,
    progress::Bool=true,
    parallel::Bool=false,
    data::AbstractMatrix{<:Real}=fill(NaN, size(Y, 1), horizon),
    sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98]
)
    parallel = !isnothing(dyn.emb.red_vars) && eltype(dyn.emb.red_vars) <: UMAP.UMAPResult ||
        !isnothing(dyn.emb.red_phase) && typeof(dyn.emb.red_phase) <: UMAP.UMAPResult ? false : parallel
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
    data::AbstractVector{<:Real}=fill(NaN, horizon),
    sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98]
) = begin
    cast = forecast(
        dyn,
        y',
        horizon=horizon,
        n_samples=n_samples,
        δ=δ,
        progress=progress,
        parallel=parallel,
        data=data',
        sig=sig
    )
    Forecast(cast.samples[1, :, :], cast.stats[1])
end


#==============================#
#= Forecasting with filtering =#
#==============================#

function forecast(dyn::FilteredDynamics,
    Y::AbstractMatrix{<:Real};
    horizon::Int=1,
    n_samples::Int=1,
    n_mcmc::Int=1,
    δ::Real=1e-9,
    progress::Bool=true,
    parallel::Bool=false,
    data::AbstractMatrix{<:Real}=fill(NaN, size(Y, 1), horizon),
    sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98]
)
    parallel = !isnothing(dyn.phase.emb.red_vars) && eltype(dyn.phase.emb.red_vars) <: UMAP.UMAPResult ||
        !isnothing(dyn.phase.emb.red_phase) && typeof(dyn.phase.emb.red_phase) <: UMAP.UMAPResult ? false : parallel
    # Special case where filtering adds no value
    if n_mcmc < 1 ||    # no MCMC = no filtering
        !dyn.filt.phase &&    # filter data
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

            j_y_filt = reverse(j .+ (Δt_max .- Δt_filt))    # in reverse chronological order
            Y_filt = Ŷ_k[:, j_y_filt]    # present data to filter from
            j_z_filt = reverse(1 .+ (Δt_max .- Δt_filt))    # in reverse chronological order
            Z_filt = Z[:, j_z_filt]    # present phase(s) to filter from
            logπ = [filter(filt, Z_filt, y′[i], x=Y_filt[i, :], var=i, δ=δ) for i ∈ i_filt]
            logρ = logπ + logq    # initial posterior

            # Gibbs sampler
            for _ ∈ 1:n_mcmc
                for i ∈ i_filt
                    # (3.a) Propose new sample
                    y′_i = propagate(prop, z_prop, y_prop[i], var=i, δ=δ)

                    # (3.b) Filter proposal
                    logq_i = filter(prop, z_prop, y′_i, x=y_prop[i], var=i, δ=δ)
                    logπ_i = filter(filt, Z_filt, y′_i, x=Y_filt[i, :], var=i, δ=δ)
                    logρ_i = logπ_i + logq_i    # new i-th posterior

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
            logq = [filter(prop, z_prop, y′[i], x=y_prop[i], var=i, δ=δ) for i ∈ i_prop]

            j_z_filt = reverse(1 .+ (Δt_max .- Δt_filt))    # in reverse chronological order
            Z_filt = Z[:, j_z_filt]    # present phase(s) to filter from
            ∑logπ = sum([filter(filt, Z_filt, z′[i], x=Z_filt[i, :], var=i, δ=δ) for i ∈ i_filt])
            logρ = ∑logπ .+ logq    # initial posterior

            # Gibbs sampler
            for _ ∈ 1:n_mcmc
                for i ∈ i_prop
                    # (3.a) Propose new sample
                    y′_i = propagate(prop, z_prop, y_prop[i], var=i, δ=δ)
                    Y_min′ = copy(Y_min)
                    Y_min′[i, end] = y′_i
                    z = encode(emb, Y_min′)[:, end]

                    # (3.b) Filter proposal
                    logq_i = filter(prop, z_prop, y′_i, x=y_prop[i], var=i, δ=δ)
                    ∑logπ′ = sum([filter(filt, Z_filt, z[k], x=Z_filt[k, :], var=k, δ=δ) for k ∈ i_filt])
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
forecast(
    dyn::FilteredDynamics,
    y::AbstractVector{<:Real};
    horizon::Int=1,
    n_samples::Int=1,
    n_mcmc::Int=1,
    δ::Real=1e-9,
    progress::Bool=true,
    parallel::Bool=false,
    data::AbstractVector{<:Real}=fill(NaN, horizon),
    sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98]
) = begin
    cast = forecast(
        dyn,
        y',
        horizon=horizon,
        n_samples=n_samples,
        n_mcmc=n_mcmc,
        δ=δ,
        progress=progress,
        parallel=parallel,
        data=data',
        sig=sig
    )
    Forecast(cast.samples[1, :, :], cast.stats[1])
end
