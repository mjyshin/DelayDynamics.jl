#====================#
#= Data forecasting =#
#====================#

function forecast(
    dyn::DataDynamics{I, P, O, T},
    Y::AbstractMatrix{<:Real};
    horizon::Int=1,
    n_samples::Int=1,
    mixture::Bool=true,
    progress::Bool=true,
    parallel::Bool=false,
    data::AbstractMatrix{<:Real}=fill(NaN, size(Y, 1), horizon),
    sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98]
) where {I, P, O, T}
    parallel = uses_umap(dyn.enc) ? false : parallel    # UMAP isn't thread-safe

    # Check dimensionality match
    @assert size(Y, 1) == I
    @assert size(data, 1) == I

    # Commonly used objects and values
    enc = dyn.enc
    d = enc.d
    τ = enc.τ
    extend = dyn isa ExtendedDataDynamics
    dims_phase = extend ? I + P : P
    prop = dyn.prop
    Δt = prop.Δt
    Δt_max = maximum(Δt)
    j_z = reverse(1 .+ (Δt_max .- Δt))    # in reverse chronological order
    agg = mixture ? mix : mean    # aggregation method: mixture model vs mean

    # Initialize data and output matrices
    if size(data, 2) < horizon data = [data fill(NaN, I, horizon-size(data, 2))] end
    Ŷ = zeros(I, Δt_max+horizon, n_samples)
    Ŷ0 = Y[:, end-(Δt_max-1):end]    # initial values

    # Mutating minimal phase matrix
    n = (d - 1)τ + Δt_max    # data needed to encode last Δt_max time points
    Z = zeros(dims_phase, Δt_max, n_samples)    # pre-allocate to avoid stack overflow
    for k ∈ 1:n_samples Z[:, :, k] = encode(enc, (@view Y[:, end-(n-1):end]), extend=extend) end
    n = (d - 1)τ + 1    # data needed to encode 1 time point

    function sample!(Ŷ_k, Z_k)
        Ŷ_k[:, 1:Δt_max] .= Ŷ0
        Y_buf = copy(Y[:, end-(n-1):end])   # mutating Y buffer for encoding

        # Per-sample step-encoding state — local for thread safety. The cache holds the
        # pre-allocated scratch buffers used by `encode_step!` so the horizon loop runs
        # allocation-free at the encoder layer.
        enc_T     = eltype(enc)
        z_step    = Vector{enc_T}(undef, dims_phase)
        enc_cache = make_step_cache(enc)

        for j ∈ 1:horizon
            # (1) Present states (data and phase)
            j_y = reverse(j .+ (Δt_max .- Δt))    # in reverse chronological order
            Y_past = view(Ŷ_k, :, j_y)    # past data to propagate from
            Z_past = view(Z_k, :, j_z)    # past phase(s) to propagate from

            # (2) Sample future data
            ignore = .!isnan.(data[:, j])    # DON'T SAMPLE THESE
            i_prop = (1:I)[.!ignore]
            y′ = propagate(prop, Z_past, Y_past, i_prop, agg=agg)
            y′[ignore] .= data[ignore, j]    # fix values

            # (3) Compute future phase
            Y_buf[:, 1:end-1] .= Y_buf[:, 2:end]    # shift data buffer to the left
            Y_buf[:, end] .= y′    # update data buffer
            # Single-timestep encode: avoids re-encoding the whole buffer just to drop
            # all but the last column (the prior allocation-heavy pattern).
            if extend
                encode_step_extended!(z_step, enc, Y_buf; cache=enc_cache)
            else
                encode_step!(z_step, enc, Y_buf; cache=enc_cache)
            end

            # (4) Update data and phase matrices
            Ŷ_k[:, Δt_max+j] .= y′
            Z_k[:, 1:end-1] .= Z_k[:, 2:end]    # shift phase matrix to the left
            Z_k[:, end] .= z_step               # update phase matrix
        end

        return Ŷ_k, Z_k
    end

    pm = progress ? Progress(n_samples) : nothing
    if parallel
        Threads.@threads for k ∈ 1:n_samples
            sample!(view(Ŷ, :, :, k), view(Z, :, :, k))
            if progress next!(pm) end
        end
    else
        for k ∈ 1:n_samples
            sample!(view(Ŷ, :, :, k), view(Z, :, :, k))
            if progress next!(pm) end
        end
    end
    if progress finish!(pm) end
    Ŷ = Ŷ[:, Δt_max:end, :]
    cast = Forecast(Ŷ, sig=sig)

    return I == 1 ? cast[1] : cast
end
forecast(
    dyn::DataDynamics{1, P, 1, T},
    y::AbstractVector{<:Real};
    horizon::Int=1,
    n_samples::Int=1,
    mixture::Bool=true,
    progress::Bool=true,
    parallel::Bool=false,
    data::AbstractVector{<:Real}=fill(NaN, horizon),
    sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98]
) where {P, T} = forecast(
    dyn,
    y',
    horizon=horizon,
    n_samples=n_samples,
    mixture=mixture,
    progress=progress,
    parallel=parallel,
    data=data',
    sig=sig
)


#=====================#
#= Phase forecasting =#
#=====================#

function forecast(
    dyn::PhaseDynamics{P, D, T},
    Z::AbstractMatrix{<:Real},
    y0::Union{Real, AbstractVector{<:Real}}=fill(NaN, D);
    horizon::Int=1,
    n_samples::Int=1,
    mixture::Bool=true,
    progress::Bool=true,
    parallel::Bool=false,
    sig::AbstractVector{<:Real}=[0.1:0.1:0.9; 0.95; 0.98]
) where {P, D, T}
    # Check dimensionality match
    @assert size(Z, 1) == P
    @assert length(y0) == D
    y0 = y0 isa Real ? (y0:y0) : y0

    # Commonly used objects and values
    dec = dyn.dec
    prop = dyn.prop
    Δt = prop.Δt
    Δt_max = maximum(Δt)
    j_z = reverse(1 .+ (Δt_max .- Δt))    # in reverse chronological order
    agg = mixture ? mix : mean    # aggregation method: mixture model vs mean

    # Initialize data matrix
    Ŷ = zeros(D, 1+horizon, n_samples)

    # Mutating minimal phase matrix
    Z = repeat(Z[:, end-(Δt_max-1):end], 1, 1, n_samples)    # drop unnecessary data

    function sample!(Ŷ_k, Z_k)
        Ŷ_k[:, 1] .= y0
        resample = (1:D)[isnan.(y0)]
        Ŷ_k[resample, 1] .= decode(dec, Z_k[:, end], resample)

        for j ∈ 1:horizon
            # (1) Present states (phase)
            Z_past = view(Z_k, :, j_z)    # past phase(s) to propagate from

            # (2) Sample future phase
            z′ = propagate(prop, Z_past, agg=agg)

            # (3) Sample future data
            y′ = decode(dec, z′)

            # (4) Update data and phase matrices
            Ŷ_k[:, 1+j] .= y′    # update data matrix
            Z_k[:, 1:end-1] .= Z_k[:, 2:end]    # shift phase matrix to the left
            Z_k[:, end] .= z′    # update phase matrix
        end

        return Ŷ_k, Z_k
    end

    pm = progress ? Progress(n_samples) : nothing
    if parallel
        Threads.@threads for k ∈ 1:n_samples
            sample!(view(Ŷ, :, :, k), view(Z, :, :, k))
            if progress next!(pm) end
        end
    else
        for k ∈ 1:n_samples
            sample!(view(Ŷ, :, :, k), view(Z, :, :, k))
            if progress next!(pm) end
        end
    end
    if progress finish!(pm) end
    cast = Forecast(Ŷ, sig=sig)

    return D == 1 ? cast[1] : cast
end
