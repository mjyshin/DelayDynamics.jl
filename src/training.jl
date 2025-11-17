struct Propagator
    model::Vector{<:AbstractGPs.PosteriorGP}
    θ::Vector{<:NamedTuple}
    lml::Vector{<:Real}
    kernel::Kernel
    diff::Bool
    phase::Bool
    τ::Int
end
struct Filter
    model::Matrix{<:AbstractGPs.PosteriorGP}
    θ::Matrix{<:NamedTuple}
    lml::Matrix{<:Real}
    kernel::Kernel
    idx::Union{Int, AbstractVector{Int}}
end


ndiff(A::AbstractVector{<:Real}, n::Int=1) = A[1+n:end] - A[1:end-n]
ndiff(A::AbstractMatrix{<:Real}, n::Int=1) = A[:, 1+n:end] - A[:, 1:end-n]


function train_prediction(
        X::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real};
        θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), δ::Real=1e-9, progress::Bool=true, kwargs...
    )
    θ_init = (    # initial GP hyperparameters
        σ=positive(Float64(θ_init.σ)),
        l=positive(Float64(θ_init.l)),
        ϵ=positive(Float64(θ_init.ϵ))
    )

    N = size(Y, 1)
    ρ_post, θ_opt = Vector{Any}(undef, N), Vector{Any}(undef, N)
    lml = zeros(N)
    pm = progress ? Progress(N) : nothing
    for (i, y) ∈ enumerate(eachrow(Y))
        J = θ -> loss(θ, X, y, kernel, δ)
        θ, _ = optimize_loss(J, θ_init; kwargs...)
        ρ = build_post(θ, X, y, kernel, δ)
        l = -loss(θ, X, y, kernel, δ)
        ρ_post[i] = ρ
        θ_opt[i] = (θ..., ϵ=sqrt(θ.ϵ^2 + δ))
        lml[i] = l
        if progress next!(pm) end
    end
    if progress finish!(pm) end

    ρ_post = [ρ for ρ ∈ ρ_post]
    θ_opt = [θ for θ ∈ θ_opt]

    return ρ_post, θ_opt, lml
end
train_prediction(
    X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
    θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), δ::Real=1e-9, progress::Bool=true, kwargs...
) = first.(train_prediction(X, y', θ_init=θ_init, kernel=kernel, δ=δ, progress=progress; kwargs...))


"""
    train_propagator(Z)

Train propagtor from ``z(t) \\in \\texttt Z`` to ``z(t+1) \\in \\texttt Z``.
"""
function train_propagator(
        Z::AbstractMatrix{<:Real}, τ::Int=1;
        θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), δ::Real=1e-9, diff::Bool=true, progress::Bool=true, kwargs...
    )
    # X = Z[:, 1:end-1]    # input matrix
    X = Z[:, 1:end-τ]    # input matrix
    # Y = diff ? Base.diff(Z, dims=2) : Z[:, 2:end]    # output matrix
    Y = diff ? ndiff(Z, τ) : Z[:, 1+τ:end]    # output matrix
    propagator = train_prediction(X, Y, θ_init=θ_init, kernel=kernel, δ=δ, progress=progress; kwargs...)
    return Propagator(propagator..., kernel, diff, true, τ)
end

"""
    train_propagator(Z, Y)

Train propagtor from ``z(t) \\in \\texttt Z`` to ``y(t+1) \\in \\texttt Y`` or to ``\\Delta y(t) \\in \\texttt Y``.
"""
function train_propagator(
        Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}, τ::Int=1;
        θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), δ::Real=1e-9, diff::Bool=true, progress::Bool=true, kwargs...
    )
    # X = Z[:, 1:end-1]    # input matrix
    X = Z[:, 1:end-τ]    # input matrix
    # Y = diff ? Base.diff(Y, dims=2) : Y[:, 2:end]    # output matrix
    Y = diff ? ndiff(Y, τ) : Y[:, 1+τ:end]    # output matrix
    propagator = train_prediction(X, Y, θ_init=θ_init, kernel=kernel, δ=δ, progress=progress; kwargs...)
    return Propagator(propagator..., kernel, diff, false, τ)
end
train_propagator(
    Z::AbstractMatrix{<:Real}, y::AbstractVector{<:Real}, τ::Int=1;
    θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), δ::Real=1e-9, diff::Bool=true, progress::Bool=true, kwargs...
) = train_propagator(Z, y', θ_init=θ_init, kernel=kernel, δ=δ, diff=diff, progress=progress; kwargs...)


"""
    train_filter(Z, Y; horizon=1)

Train filter from ``z(t) \\in \\texttt Z`` to ``y(t+h) \\in \\texttt Y`` for ``h = 1, \\dots, \\texttt{horizon}``.
"""
function train_filter(
        Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}; idx::Union{Int, AbstractVector{Int}}=1:size(Y, 1),
        horizon::Int=1, θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), δ::Real=1e-9, progress::Bool=true, kwargs...
    )
    idx = length(idx) == 1 ? idx[1] : idx
    pm = progress ? Progress(horizon) : nothing
    θ_opt, lml, ρ_post = Vector{Any}(undef, horizon), Vector{Any}(undef, horizon), Vector{Any}(undef, horizon)
    for i ∈ 1:horizon
        X = Z[:, 1:end-(i-1)]
        y = Y[idx, 1+(i-1):end]
        ρ, θ, l = train_prediction(X, y, θ_init=θ_init, kernel=kernel, δ=δ, progress=false; kwargs...)
        ρ_post[i] = ρ
        θ_opt[i] = θ
        lml[i] = l
        if progress next!(pm) end
    end
    if progress finish!(pm) end

    ρ_post = hcat([ρ for ρ ∈ ρ_post]...)
    θ_opt = hcat([θ for θ ∈ θ_opt]...)
    lml = hcat([l for l ∈ lml]...)

    return Filter(ρ_post, θ_opt, lml, kernel, idx)
end
train_filter(
    Z::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
    horizon::Int=1, θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), δ::Real=1e-9, progress::Bool=true, kwargs...
) = train_filter(Z, y', horizon=horizon, θ_init=θ_init, kernel=kernel, δ=δ, progress=progress; kwargs...)
