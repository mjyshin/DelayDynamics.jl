mutable struct Propagator
    model::Vector{<:AbstractGPs.PosteriorGP}
    θ::Vector{<:NamedTuple}
    lml::Vector{<:Real}
    kernel::Kernel
    magnitude::Bool
    δ::Real
end
mutable struct Filter
    model::Matrix{<:AbstractGPs.PosteriorGP}
    θ::Matrix{<:NamedTuple}
    lml::Matrix{<:Real}
    kernel::Kernel
    idx::Union{Int, AbstractVector{Int}}
    δ::Real
end
# Embedding(d, τ, idx) = Embedding(d, τ, idx, nothing, nothing, nothing, nothing)

function train_prediction(
        X::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real};
        θ_init::NamedTuple=(σ=1, l=1, ϵ=1, c=1), kernel::Kernel=SEKernel(), simple::Bool=true, mag::Bool=true, progress::Bool=true, δ::Real=1e-12
    )
    θ_init = simple ? (    # initial GP hyperparameters
        σ=positive(Float64(θ_init.σ)),
        l=positive(Float64(θ_init.l)),
        ϵ=positive(Float64(θ_init.ϵ))
    ) : (
        σ=positive(Float64(θ_init.σ)),
        l=positive(Float64(θ_init.l)),
        ϵ=positive(Float64(θ_init.ϵ)),
        c=positive(Float64(θ_init.c))
    )

    N = size(Y, 1)
    ρ_post, θ_opt = Vector{Any}(undef, N), Vector{Any}(undef, N)
    lml = zeros(N)
    pm = progress ? Progress(N) : nothing
    for (i, y) ∈ enumerate(eachrow(Y))
        J = θ -> loss(θ, X, y, kernel, simple=simple, mag=mag, δ=δ)
        θ, _ = optimize_loss(J, θ_init)
        ρ = build_post(θ, X, y, kernel, simple=simple, mag=mag, δ=δ)
        ρ_post[i] = ρ
        θ_opt[i] = θ
        lml[i] = -loss(θ, X, y, kernel, simple=simple, mag=mag, δ=δ)
        if progress next!(pm) end
    end
    ρ_post = [ρ for ρ ∈ ρ_post]
    θ_opt = [θ for θ ∈ θ_opt]

    return ρ_post, θ_opt, lml
end
train_prediction(
    X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
    θ_init::NamedTuple=(σ=1, l=1, ϵ=1, c=1), kernel::Kernel=SEKernel(), simple::Bool=true, mag::Bool=true, progress::Bool=true, δ::Real=1e-12
) = first.(train_prediction(X, y', θ_init=θ_init, kernel=kernel, simple=simple, mag=mag, progress=progress, δ=δ))

function train_propagator(
        Z::AbstractMatrix{<:Real}, idx::AbstractVector{Int}=1:size(Z, 1);
        θ_init::NamedTuple=(σ=1, l=1, ϵ=1, c=1), kernel::Kernel=SEKernel(), progress::Bool=true, prop_mag::Bool=true, simple::Bool=true, δ::Real=1e-12
    )
    X = Z[:, 1:end-1]    # input matrix
    Y = prop_mag ? Z[idx, 2:end] : diff(Z, dims=2)[idx, :]    # output matrix
    propagator = train_prediction(X, Y, θ_init=θ_init, kernel=kernel, simple=simple, mag=prop_mag, progress=progress, δ=δ)
    return Propagator(propagator..., kernel, prop_mag, δ)
end

function train_filter(
        Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}, idx::Union{Int, AbstractVector{Int}}=1:size(Y, 1);
        horizon::Int=1, θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), progress::Bool=true, δ::Real=1e-12
    )
    idx = length(idx) == 1 ? idx[1] : idx
    pm = progress ? Progress(horizon) : nothing
    θ_opt, lml, ρ_post = Vector{Any}(undef, horizon), Vector{Any}(undef, horizon), Vector{Any}(undef, horizon)
    for i ∈ 1:horizon
        X = Z[:, 1:end-(i-1)]
        y = Y[idx, 1+(i-1):end]
        ρ, θ, l = train_prediction(X, y, θ_init=θ_init, kernel=kernel, progress=false, δ=δ)
        ρ_post[i] = ρ
        θ_opt[i] = θ
        lml[i] = l
        if progress next!(pm) end
    end
    ρ_post = hcat([ρ for ρ ∈ ρ_post]...)
    θ_opt = hcat([θ for θ ∈ θ_opt]...)
    lml = hcat([l for l ∈ lml]...)

    return Filter(ρ_post, θ_opt, lml, kernel, idx, δ)
end
train_filter(
    Z::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
    horizon::Int=1, θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), progress::Bool=true, δ::Real=1e-12
) = train_filter(Z, y', horizon=horizon, θ_init=θ_init, kernel=kernel, progress=progress, δ=δ)
