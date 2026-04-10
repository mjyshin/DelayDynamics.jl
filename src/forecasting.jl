#======================#
#= Simple forecasting =#
#======================#

function forecast(
    dyn::PhaseDynamics,
    Y::AbstractMatrix{<:Real};
    horizon::Int=1,
    n_samples::Int=1,
    mixture::Bool=true,
    progress::Bool=true,
    parallel::Bool=false,
    data::AbstractMatrix{<:Real}=fill(NaN, size(Y, 1), horizon),
    sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98]
)
    parallel = !isnothing(dyn.emb.reduce_vars) && eltype(dyn.emb.reduce_vars) <: UMAP.UMAPResult ||
        !isnothing(dyn.emb.reduce_phase) && typeof(dyn.emb.reduce_phase) <: UMAP.UMAPResult ?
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

    n = (d - 1)τ + Δt_max    # data needed to encode last Δt_max points
    Y = Y[:, end-(n-1):end]    # drop unnecessary data for embedding
    Z = zeros(emb.dims_phase, Δt_max, n_samples)    # pre-allocate to avoid stack overflow
    for k ∈ 1:n_samples Z[:, :, k] = encode(emb, Y) end
    data = size(data, 2) < horizon ? [data fill(NaN, M, horizon-size(data, 2))] : data[:, 1:horizon]
    n = (d - 1)τ + 1    # data needed to encode 1 (future) point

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
    dyn::PhaseDynamics,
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


#=======================#
#= Chained forecasting =#
#=======================#

function forecast(
    dyn::ChainedDynamics,
    Y::AbstractMatrix{<:Real};
    horizon::Int=1,
    n_samples::Int=1,
    mixture::Bool=true,
    progress::Bool=true,
    parallel::Bool=false,
    data::AbstractMatrix{<:Real}=fill(NaN, size(Y, 1), horizon),
    sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98]
)
    n_dyn = length(dyn)
    n_samp = floor(Int, n_samples/n_dyn)
    r = n_samples - n_samp*n_dyn    # remainder
    n_samp = fill(n_samp, n_dyn)
    n_samp[1:r] = n_samp[1:r] .+ 1    # amortize remainder
    n_samp = n_samp[n_samp .> 0]    # drop zeros

    # cast = Vector{Forecast}(undef, length(n_samp))
    pm = progress ? Progress(length(n_samp)) : nothing
    casts = [begin
        cast = forecast(
            dyn[i],
            Y,
            horizon=horizon,
            n_samples=n,
            mixture=mixture,
            progress=false,
            parallel=parallel,
            data=data,
            sig=sig
        )
        if progress next!(pm) end
        cast
    end for (i, n) ∈ enumerate(n_samp)]
    if progress finish!(pm) end

    return sum(casts)
end
forecast(
    dyn::ChainedDynamics,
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
