#===========================#
#= Forecast results object =#
#===========================#

struct Forecast
    samples::AbstractArray{<:Real}
    stats::Union{NamedTuple, Vector{<:NamedTuple}}
    n_samples::Int
    sig::AbstractVector{<:Real}
    function Forecast(
        samples::AbstractArray{<:Real},
        stats::Union{NamedTuple, Vector{<:NamedTuple}},
        n_samples::Int,
        sig::AbstractVector{<:Real}
    )
        if typeof(stats) <: NamedTuple
            @assert ndims(samples) == 2 "Data must be a matrix."
            @assert n_samples == stats.n "Sample size mismatch."
            @assert sig == stats.sig "Percentile(s) mismatch."
        else
            @assert ndims(samples) == 3 "Data must be a 3-D array."
            @assert size(samples, 1) == length(stats) "Data dimensions mismatch."
            @assert all(n_samples .== getindex.(stats, :n)) "Sample size mismatch."
            @assert all(Ref(sig) .== getindex.(stats, :sig)) "Percentile(s) mismatch."
        end
        @assert n_samples == size(samples)[end] "Sample size mismatch."
        new(samples, stats, n_samples, sig)
    end
end
function Forecast(
    samples::AbstractArray{<:Real},
    f::Function=identity;
    sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98],
)
    samples = f.(samples)
    if ndims(samples) > 2
        stats = get_stats.(eachslice(samples, dims=1), Ref(sig))
    else
        stats = get_stats(samples, sig)
    end
    n_samples = size(samples)[end]
    Forecast(samples, stats, n_samples, sig)
end
Forecast(cast::Forecast, f::Function=identity; sig::AbstractVector{<:Real}=cast.sig) = begin
    f == identity && sig == cast.sig ? cast : Forecast(cast.samples, f, sig=sig)
end

Base.length(cast::Forecast) = begin
    typeof(cast.stats) <: NamedTuple ? 1 : length(cast.stats)
end
Base.firstindex(cast::Forecast) = 1
Base.lastindex(cast::Forecast) = length(cast)
Base.getindex(cast::Forecast, i::Int) = begin
    typeof(cast.stats) <: NamedTuple ?
    Forecast(reshape(cast.samples, 1, size(cast.samples)...), [cast.stats], cast.n_samples, cast.sig)[i] :
    Forecast(cast.samples[i, :, :], cast.stats[i], cast.n_samples, cast.sig)
end
Base.getindex(cast::Forecast, i::AbstractVector{Int}) = begin
    n_samples = cast.n_samples
    sig = cast.sig
    cast = [cast[idx] for idx ∈ i]
    samples = permutedims(cat([c.samples for c ∈ cast]..., dims=3), (3, 1, 2))
    stats = [c.stats for c ∈ cast]
    Forecast(samples, stats, n_samples, sig)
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
    δ::Real=1e-12,
    progress::Bool=true,
    parallel::Bool=false,
    data::AbstractMatrix{<:Real}=fill(NaN, size(Y, 1), horizon),
    sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98]
)
    parallel = !isnothing(dyn.emb.red_vars) && eltype(dyn.emb.red_vars) <: UMAP.UMAPResult ||
        !isnothing(dyn.emb.red_phase) && typeof(dyn.emb.red_phase) <: UMAP.UMAPResult ?
        false :
    parallel    # remove when UMAP allows single threading
    # Check dimensionality match
    M = dyn.emb.dims_data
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

    function sample(Z)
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

    return Forecast(Ŷ, sig=sig)
end
forecast(
    dyn::PhaseDynamics,
    y::AbstractVector{<:Real};
    horizon::Int=1,
    n_samples::Int=1,
    δ::Real=1e-12,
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
    Forecast(cast.samples[1, :, :], cast.stats[1], sig=sig)
end


#==============================#
#= Forecasting with filtering =#
#==============================#

function forecast(dyn::FilteredDynamics,
    Y::AbstractMatrix{<:Real};
    horizon::Int=1,
    n_samples::Int=1,
    mixture::Bool=true,
    δ::Real=1e-12,
    progress::Bool=true,
    parallel::Bool=false,
    data::AbstractMatrix{<:Real}=fill(NaN, size(Y, 1), horizon),
    sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98]
)
    parallel = !isnothing(dyn.phase.emb.red_vars) && eltype(dyn.phase.emb.red_vars) <: UMAP.UMAPResult ||
        !isnothing(dyn.phase.emb.red_phase) && typeof(dyn.phase.emb.red_phase) <: UMAP.UMAPResult ?
        false :
    parallel    # remove when UMAP allows single threading
    # Special case where filtering adds no value
    if dyn.phase.prop.delta == dyn.filt.delta &&    # prop/filt Δy or y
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
    M = dyn.phase.emb.dims_data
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
    agg = mixture ? mix : mean    # aggregation method: mixture model vs mean

    Ŷ = zeros(M, Δt_max+horizon, n_samples)    # initialize forecast matrix
    Ŷ0 = Y[:, end-(Δt_max-1):end]    # initial values

    n = (d - 1)τ + Δt_max    # data needed to embed last Δt_max points
    Y = Y[:, end-(n-1):end]    # drop unnecessary data for embedding
    Z = cat([encode(emb, Y) for _ ∈ 1:n_samples]..., dims=3)    # Δt_max points

    data = size(data, 2) < horizon ? [data fill(NaN, M, horizon-size(data, 2))] : data
    n = (d - 1)τ + 1    # data needed to embed 1 (future) point

    function sample(Z)
        Ŷ_k = zeros(M, Δt_max+horizon)
        Ŷ_k[:, 1:Δt_max] = Ŷ0

        for j ∈ 1:horizon
            # (1) Present states (data and phase)
            j_y_prop = j + (Δt_max - Δt_prop)
            y_prop = Ŷ_k[:, j_y_prop]    # present data to prop from
            j_z_prop = 1 + (Δt_max - Δt_prop)
            z_prop = Z[:, j_z_prop]    # present phase to prop from

            j_y_filt = reverse(j .+ (Δt_max .- Δt_filt))    # in reverse chronological order
            Y_filt = Ŷ_k[:, j_y_filt]    # present data to filter from
            j_z_filt = reverse(1 .+ (Δt_max .- Δt_filt))    # in reverse chronological order
            Z_filt = Z[:, j_z_filt]    # present phase(s) to filter from

            # (2) Sample future data
            ignore = .!isnan.(data[:, j])    # DON'T SAMPLE THESE
            i_prop = (1:M)[.!ignore]
            y′ = propagate(
                prop, z_prop, y_prop,
                filt, Z_filt, Y_filt,
                agg=agg, vars=i_prop, δ=δ
            )    # initial proposal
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

    return Forecast(Ŷ, sig=sig)
end
forecast(
    dyn::FilteredDynamics,
    y::AbstractVector{<:Real};
    horizon::Int=1,
    n_samples::Int=1,
    mixture::Bool=true,
    δ::Real=1e-12,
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
        mixture=mixture,
        δ=δ,
        progress=progress,
        parallel=parallel,
        data=data',
        sig=sig
    )
    Forecast(cast.samples[1, :, :], cast.stats[1], sig=sig)
end
