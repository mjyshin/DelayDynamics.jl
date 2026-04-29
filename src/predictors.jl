#=====================#
#= Utility functions =#
#=====================#

Base.diff(A::AbstractVector{<:Real}, n::Int=1) = A[1+n:end] - A[1:end-n]
Base.diff(A::AbstractMatrix{<:Real}, n::Int=1; dims::Int) = begin
    @assert dims ∈ [1, 2]
    isone(dims) ? A[1+n:end, :] - A[1:end-n, :] : A[:, 1+n:end] - A[:, 1:end-n]
end


#============#
#= Train GP =#
#============#

θ_default = (σ=1, l=1, ϵ=1e-1)

function train_predictor(
    X::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    kwargs...
)
    # Initial GP hyperparameters
    θ_init = (; θ_default..., θ_init...)
    θ_init = (
        σ=positive(Float64(θ_init.σ)),
        # l=positive(Float64(θ_init.l)),
        l=positive(Float64.(fill(θ_init.l, size(X, 1)))),
        ϵ=positive(Float64(θ_init.ϵ))
    )

    # Standardize data
    m = mean(y)
    s = std(y)
    scale = s > 1e-5
    ỹ = scale ? (y .- m) / s : y

    θ_opt = nothing
    while δ ≤ δ_max
        try
            θ_opt = train_post(θ_init, X, ỹ, kernel, δ; kwargs...)
            break
        catch
            δ = 10δ
        end
    end
    if scale    # de-standardize
        θ_opt = (θ_opt..., σ=θ_opt.σ * s, ϵ=θ_opt.ϵ * s)
        δ *= s^2
    end
    ρ_post = build_post(θ_opt, X, y, kernel, m, δ)
    lml = -loss(θ_opt, X, y, kernel, m, δ)

    return (ρ_post=ρ_post, θ_opt=θ_opt, lml=lml)
end
function train_predictor(
    X::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    progress::Bool=true,
    kwargs...
)
    pm = progress ? Progress(size(Y, 1)) : nothing
    preds = [begin
        pred = train_predictor(X, y, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max; kwargs...)
        if progress next!(pm) end
        pred
    end for y ∈ eachrow(Y)]
    if progress finish!(pm) end

    return (ρ_post=getindex.(preds, :ρ_post), θ_opt=getindex.(preds, :θ_opt), lml=getindex.(preds, :lml))
end


#=========================#
#= Train data propagator =#
#=========================#

"""
    train_propagator(Z::AbstractMatrix{<:Real}, Y::AbstractVecOrMat{<:Real}; method=:delta, Δt=1)

Train `DataPropagator` from `zₜ₋ₗ ∈ Z ≔ [zₜ]ₜ` to `yₜ ∈ Y ≔ [yₜ]ₜ` for lags `l ∈ Δt`, either directly (`method = :value`)
or via `Δyₜ₋ₗ` (default: `method = :delta`).
"""
function train_propagator(
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    method::Symbol=:delta,
    vars::Union{Int, AbstractVector{Int}}=1:size(Y, 1),
    Δt::Union{Int, AbstractVector{Int}}=1,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    progress::Bool=true,
    kwargs...
)
    @assert method ∈ [:delta, :value, :joint]
    if method == :joint
        args = (vars=vars, Δt=Δt, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=progress)
        delta = train_propagator(Z, Y, method=:delta; args..., kwargs...)
        value = train_propagator(Z, Y, method=:value; args..., kwargs...)
        return JointDataPropagator(delta, value)
    end

    dims_phase = size(Z, 1)    # phase dimensions
    dims_data = size(Y, 1)    # data dimensions
    @assert all(0 .< vars .≤ dims_data)
    vars = typeof(vars) == Int ? (vars:vars) : sort(unique(vars))
    Δt = typeof(Δt) == Int ? (Δt:Δt) : sort(unique(Δt))
    progress_outer = length(Δt) == 1 ? false : progress
    progress_inner = progress && !progress_outer ? true : false

    # Train GPs
    pm = progress_outer ? Progress(length(Δt)) : nothing
    preds = [begin
        X = Z[:, 1:end-l]
        y = method == :delta ? diff(Y[vars, :], l, dims=2) : Y[vars, 1+l:end]
        pred = train_predictor(X, y, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=progress_inner; kwargs...)
        if progress_outer next!(pm) end
        pred
    end for l ∈ Δt]
    if progress_outer finish!(pm) end

    args = (
        hcat(getindex.(preds, :ρ_post)...),
        hcat(getindex.(preds, :θ_opt)...),
        hcat(getindex.(preds, :lml)...),
        kernel, vars, Δt, dims_data, dims_phase
    )

    return method == :delta ? DataDeltaPropagator(args...) : DataValuePropagator(args...)
end
train_propagator(
    Z::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    method::Symbol=:delta,
    Δt::Union{Int, AbstractVector{Int}}=1,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    progress::Bool=true,
    kwargs...
) = train_propagator(Z, y', method=method, Δt=Δt, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=progress; kwargs...)


#==========================#
#= Train phase propagator =#
#==========================#

"""
    train_propagator(Z::AbstractMatrix{<:Real}; method=:delta, Δt=1)

Train `PhasePropagator` from `zₜ₋ₗ ∈ Z ≔ [zₜ]ₜ` to `zₜ ∈ Z` for lags `l ∈ Δt`, either directly (`method = :value`)
or via `Δzₜ₋ₗ` (default: `method = :delta`).
"""
function train_propagator(
    Z::AbstractMatrix{<:Real};
    method::Symbol=:delta,
    Δt::Union{Int, AbstractVector{Int}}=1,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    progress::Bool=true,
    kwargs...
)
    @assert method ∈ [:delta, :value, :joint]
    if method == :joint
        args = (Δt=Δt, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=progress)
        delta = train_propagator(Z, method=:delta; args..., kwargs...)
        value = train_propagator(Z, method=:value; args..., kwargs...)
        return JointPhasePropagator(delta, value)
    end

    dims_phase = size(Z, 1)    # phase dimensions
    Δt = typeof(Δt) == Int ? (Δt:Δt) : sort(unique(Δt))
    progress_outer = length(Δt) == 1 ? false : progress
    progress_inner = progress && !progress_outer ? true : false

    # Train GPs
    pm = progress_outer ? Progress(length(Δt)) : nothing
    preds = [begin
        X = Z[:, 1:end-l]
        y = method == :delta ? diff(Z, l, dims=2) : Z[:, 1+l:end]
        pred = train_predictor(X, y, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=progress_inner; kwargs...)
        if progress_outer next!(pm) end
        pred
    end for l ∈ Δt]
    if progress_outer finish!(pm) end

    args = (
        hcat(getindex.(preds, :ρ_post)...),
        hcat(getindex.(preds, :θ_opt)...),
        hcat(getindex.(preds, :lml)...),
        kernel, Δt, dims_phase
    )

    return method == :delta ? PhaseDeltaPropagator(args...) : PhaseValuePropagator(args...)
end


#=================#
#= Train decoder =#
#=================#

function train_decoder(
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    progress::Bool=true,
    kwargs...
)
    dims_phase = size(Z, 1)    # phase dimensions
    pred = train_predictor(Z, Y, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=progress; kwargs...)

    return Decoder(pred.ρ_post, pred.θ_opt, pred.lml, kernel, dims_phase)
end
train_decoder(
    Z::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    kwargs...
) = train_decoder(Z, y', θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=false; kwargs...)
