#======================#
#= Construct forecast =#
#======================#

Base.ndims(cast::Forecast) = ndims(cast.stats)
Base.length(cast::Forecast) = ndims(cast) == 1 ? 1 : size(cast.samples, 1)
Base.firstindex(cast::Forecast) = 1
Base.lastindex(cast::Forecast) = length(cast)
Base.getindex(cast::Forecast, i::Union{Int, AbstractVector{Int}}) = begin
    ndims(cast) == 2 ?
        Forecast(cast.samples[i, :, :], cast.stats[i]) :
    Forecast(reshape(cast.samples, 1, size(cast.samples)...)[i, :, :], cast.stats)
end
Base.iterate(cast::Forecast) = (cast[1], 2)
Base.iterate(cast::Forecast, i::Int) = i > length(cast) ? nothing : (cast[i], i+1)

function Forecast(
    samples::AbstractArray{<:Real},
    f::Function=identity;
    sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98]
)
    samples = f.(samples)
    stats = Stats(samples, sig=sig)
    return Forecast(samples, stats)
end
Forecast(cast::Forecast, f::Function=identity; sig::AbstractVector{<:Real}=cast.stats.sig) = begin
    f == identity && sig == cast.stats.sig ? cast : Forecast(cast.samples, f, sig=sig)
end
function Base.:+(cast1::Forecast, cast2::Forecast)
    @assert ndims(cast1.samples) == ndims(cast2.samples) "Dimensions mismatch."
    sig = union(cast1.stats.sig, cast2.stats.sig)
    return Forecast(cat(cast1.samples, cast2.samples, dims=ndims(cast1.samples)), sig=sig)
end


#========================#
#= Forecasting function =#
#========================#

function forecast(dyn::Dynamics,
    Y::AbstractMatrix{<:Real};
    horizon::Int=1,
    n_samples::Int=1,
    mixture::Bool=true,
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
    M = dyn.dims_data
    @assert size(Y, 1) == M
    @assert size(data, 1) == M

    # Commonly used objects and values
    emb = dyn.emb
    d = emb.d
    τ = emb.τ
    prop = dyn.prop
    Δt = prop.Δt
    Δt_max = maximum(Δt)
    agg = mixture ? mix : mean    # aggregation method: mixture model vs mean

    Ŷ = zeros(M, Δt_max+horizon, n_samples)    # initialize forecast matrix
    Ŷ0 = Y[:, end-(Δt_max-1):end]    # initial values

    n = (d - 1)τ + Δt_max    # data needed to embed last Δt_max points
    Y = Y[:, end-(n-1):end]    # drop unnecessary data for embedding
    Z = zeros(emb.dims_phase, Δt_max, n_samples)    # pre-allocate to avoid stack overflow
    for k ∈ 1:n_samples Z[:, :, k] = encode(emb, Y) end
    data = size(data, 2) < horizon ? [data fill(NaN, M, horizon-size(data, 2))] : data[:, 1:horizon]
    n = (d - 1)τ + 1    # data needed to embed 1 (future) point

    function sample(Z)
        Ŷ_k = zeros(M, Δt_max+horizon)
        Ŷ_k[:, 1:Δt_max] = Ŷ0

        for j ∈ 1:horizon
            # (1) Present states (data and phase)
            j_y = reverse(j .+ (Δt_max .- Δt))    # in reverse chronological order
            Y_past = Ŷ_k[:, j_y]    # past data to filter from
            j_z = reverse(1 .+ (Δt_max .- Δt))    # in reverse chronological order
            Z_past = Z[:, j_z]    # past phase(s) to filter from

            # (2) Sample future data
            ignore = .!isnan.(data[:, j])    # DON'T SAMPLE THESE
            i_prop = (1:M)[.!ignore]
            y′ = propagate(prop, Z_past, Y_past, agg=agg, vars=i_prop)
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
    dyn::Dynamics,
    y::AbstractVector{<:Real};
    horizon::Int=1,
    n_samples::Int=1,
    mixture::Bool=true,
    progress::Bool=true,
    parallel::Bool=false,
    data::AbstractVector{<:Real}=fill(NaN, horizon),
    sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98]
) = forecast(
    dyn,
    y',
    horizon=horizon,
    n_samples=n_samples,
    mixture=mixture,
    progress=progress,
    parallel=parallel,
    data=data',
    sig=sig
)[1]
