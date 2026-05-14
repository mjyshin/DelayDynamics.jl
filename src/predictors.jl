#=====================#
#= Utility functions =#
#=====================#

Base.diff(A::AbstractVector{<:Real}, n::Int=1) = A[1+n:end] - A[1:end-n]
Base.diff(A::AbstractMatrix{<:Real}, n::Int=1; dims::Int) = begin
    @assert dims ∈ [1, 2]
    isone(dims) ? A[1+n:end, :] .- A[1:end-n, :] : A[:, 1+n:end] .- A[:, 1:end-n]
end


#======================#
#= Train GP predictor =#
#======================#

function train_predictor(
    Z::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    het::Bool=true,
    moment::Int=2,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    kwargs...
)
    train_gp = het ? train_het_gp : train_hom_gp
    args = (θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max)
    if het args = (args..., v=moment) end

    return train_gp(Z, y; args..., kwargs...)
end
function train_predictor(
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    het::Bool=true,
    moment::Int=2,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    progress::Bool=true,
    kwargs...
)
    pm = progress ? Progress(size(Y, 1)) : nothing
    models = [begin
        model = train_predictor(Z, y, het=het, moment=moment, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max; kwargs...)
        if progress next!(pm) end
        model
    end for y ∈ eachrow(Y)]
    if progress finish!(pm) end

    return Predictor(models)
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
    het::Bool=true,
    moment::Int=2,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    progress::Bool=true,
    kwargs...
)
    @assert method ∈ [:delta, :value, :joint]
    if method == :joint
        args = (vars=vars, Δt=Δt, het=het, moment=moment, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=progress)
        delta = train_propagator(Z, Y, method=:delta; args..., kwargs...)
        value = train_propagator(Z, Y, method=:value; args..., kwargs...)

        return JointPropagator(delta, value)
    end

    dims_data, n = size(Y)    # data dimensions
    @assert all(0 .< vars .≤ dims_data)
    vars = typeof(vars) == Int ? (vars:vars) : sort(unique(vars))
    Δt = typeof(Δt) == Int ? (Δt:Δt) : sort(unique(Δt))
    progress_outer = length(Δt) == 1 ? false : progress
    progress_inner = progress && !progress_outer ? true : false

    # Train GPs
    pm = progress_outer ? Progress(length(Δt)) : nothing
    models = [begin
        X = Z[:, 1:n-l]
        y = method == :delta ? diff(Y[vars, :], l, dims=2) : Y[vars, 1+l:n]
        model = train_predictor(X, y, het=het, moment=moment, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=progress_inner; kwargs...)
        if progress_outer next!(pm) end
        model
    end for l ∈ Δt]
    if progress_outer finish!(pm) end

    Propagator = method == :delta ? DeltaPropagator : ValuePropagator
    args = (Predictor(models), vars, Δt)

    return Propagator(args...)
end
train_propagator(
    Z::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    method::Symbol=:delta,
    Δt::Union{Int, AbstractVector{Int}}=1,
    het::Bool=true,
    moment::Int=2,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    progress::Bool=true,
    kwargs...
) = train_propagator(Z, y', method=method, Δt=Δt, het=het, moment=moment, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=progress; kwargs...)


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
    het::Bool=true,
    moment::Int=2,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    progress::Bool=true,
    kwargs...
)
    @assert method ∈ [:delta, :value, :joint]
    if method == :joint
        args = (Δt=Δt, het=het, moment=moment, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=progress)
        delta = train_propagator(Z, method=:delta; args..., kwargs...)
        value = train_propagator(Z, method=:value; args..., kwargs...)

        return JointPropagator(delta, value)
    end

    Δt = typeof(Δt) == Int ? (Δt:Δt) : sort(unique(Δt))
    progress_outer = length(Δt) == 1 ? false : progress
    progress_inner = progress && !progress_outer ? true : false
    n = size(Z, 2)

    # Train GPs
    pm = progress_outer ? Progress(length(Δt)) : nothing
    models = [begin
        X = view(Z, :, 1:n-l)
        y = method == :delta ? diff(Z, l, dims=2) : view(Z, :, 1+l:n)
        model = train_predictor(X, y, het=het, moment=moment, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=progress_inner; kwargs...)
        if progress_outer next!(pm) end
        model
    end for l ∈ Δt]
    if progress_outer finish!(pm) end

    Propagator = method == :delta ? DeltaPropagator : ValuePropagator
    args = (Predictor(models), Δt)

    return Propagator(args...)
end


#=================#
#= Train decoder =#
#=================#

function train_decoder(
    Z::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    het::Bool=true,
    moment::Int=2,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    progress::Bool=true,
    kwargs...
)
    model = train_predictor(Z, Y, het=het, moment=moment, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=progress; kwargs...)

    return Decoder(model)
end
train_decoder(
    Z::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    het::Bool=true,
    moment::Int=2,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    kwargs...
) = train_decoder(Z, y', het=het, moment=moment, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=false; kwargs...)
