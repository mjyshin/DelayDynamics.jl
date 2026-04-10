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

    m = mean(y)
    s = max(std(y), 1e-5)
    θ_init = (
        σ=positive(Float64(θ_init.σ * s)),
        l=positive(Float64(θ_init.l)),
        ϵ=positive(Float64(θ_init.ϵ * s))
    )

    δ_try = δ
    ρ_post, θ_opt, lml = nothing, nothing, nothing
    while δ_try ≤ δ_max
        try
            ρ_post, θ_opt, lml = train_post(θ_init, X, y, kernel, m, δ_try; kwargs...)
            break
        catch
            δ_try = 10δ_try
        end
    end

    return (ρ_post=ρ_post, θ_opt=θ_opt, lml=lml)
end
train_predictor(
    X::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    kwargs...
) = begin
    pred = train_predictor.(Ref(X), eachrow(Y), θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max; kwargs...)
    (ρ_post=getindex.(pred, :ρ_post), θ_opt=getindex.(pred, :θ_opt), lml=getindex.(pred, :lml))
end


#===========================#
#= Train simple propagator =#
#===========================#

"""
    train_propagator(Z::AbstractMatrix{<:Real}, Y::AbstractVecOrMat{<:Real}, delta=true, Δt=1)

Train `Propagator` from `zₜ₋ₗ ∈ Z ≔ [zₜ]ₜ` to `yₜ ∈ Y ≔ [yₜ]ₜ` for lags `l ∈ Δt`, either directly (default: `delta = true`)
or via `Δyₜ₋ₗ` (`delta = true`).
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
    @assert method ∈ [:delta, :data, :joint]
    if method == :joint
        args = (vars=vars, Δt=Δt, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max)
        delta = train_propagator(Z, Y, method=:delta; args..., kwargs...)
        data = train_propagator(Z, Y, method=:data; args..., kwargs...)
        return JointPropagator(delta, data)
    end

    m = size(Z, 1)    # phase dimensions
    M = size(Y, 1)    # data dimensions
    @assert all(1 .≤ vars .≤ M)
    vars = typeof(vars) == Int ? (vars:vars) : sort(unique(vars))
    Δt = typeof(Δt) == Int ? (Δt:Δt) : sort(unique(Δt))

    # Train GPs
    pred = [begin
        X = Z[:, 1:end-l]
        y = method == :delta ? diff(Y[vars, :], l, dims=2) : Y[vars, 1+l:end]
        train_predictor(X, y, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max; kwargs...)
    end for l ∈ Δt]

    ρ_post = hcat(getindex.(pred, :ρ_post)...)
    θ_opt = hcat(getindex.(pred, :θ_opt)...)
    lml = hcat(getindex.(pred, :lml)...)
    args = (ρ_post, θ_opt, lml, kernel, M, m, vars, Δt)

    return method == :delta ? DeltaPropagator(args...) : DataPropagator(args...)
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
    progress::Bool=false,
    kwargs...
) = train_propagator(Z, y', method=method, Δt=Δt, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=progress; kwargs...)


#============================#
#= Train chained propagator =#
#============================#

train_propagator(
    Z::AbstractVector{<:AbstractMatrix{<:Real}},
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
) = begin
    args = (method=method, vars=vars, Δt=Δt, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=progress)
    if length(unique(Z)) == 1 return train_propagator(Z[1], Y; args..., kwargs...) end
    ChainedPropagator(train_propagator.(Z, Ref(Y); args..., kwargs...))
end
train_propagator(
    Z::AbstractVector{<:AbstractMatrix{<:Real}},
    y::AbstractVector{<:Real};
    method::Symbol=:delta,
    Δt::Union{Int, AbstractVector{Int}}=1,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    progress::Bool=false,
    kwargs...
) = train_propagator(Z, y', method=method, Δt=Δt, θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, progress=progress; kwargs...)
