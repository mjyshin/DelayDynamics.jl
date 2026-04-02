#=====================#
#= Utility functions =#
#=====================#

Base.diff(A::AbstractVector{<:Real}, n::Int=1) = A[1+n:end] - A[1:end-n]
Base.diff(A::AbstractMatrix{<:Real}, n::Int=1; dims::Int) = begin
    @assert dims ∈ [1, 2]
    isone(dims) ? A[1+n:end, :] - A[1:end-n, :] : A[:, 1+n:end] - A[:, 1:end-n]
end


#=============#
#= Train GPs =#
#=============#

function train_post(
    θ_init::NamedTuple,
    X::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real},
    k::Kernel,
    m::Real,
    δ::Real;
    kwargs...
)
    J = θ -> loss(θ, X, y, k, m, δ)    # objective function J
    θ_opt, _ = optimize_loss(J, θ_init; kwargs...)    # minimize J
    ρ_post = build_post(θ_opt, X, y, k, m, δ)
    lml = -loss(θ_opt, X, y, k, m, δ)

    return ρ_post, θ_opt, lml
end

θ_default = (σ=1, l=1, ϵ=1e-1)

function train_prediction(
    X::AbstractMatrix{<:Real},
    Y::AbstractMatrix{<:Real};
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-2,
    progress::Bool=true,
    kwargs...
)
    # Initial GP hyperparameters 
    θ_init = (; θ_default..., θ_init...)

    # Initialize outputs
    M = size(Y, 1)    # data dims
    ρ_post = Vector{AbstractGPs.PosteriorGP}(undef, M)
    θ_opt = Vector{NamedTuple}(undef, M)
    lml = zeros(M)

    # Train GP(s)
    pm = progress ? Progress(M) : nothing
    for (i, y) ∈ enumerate(eachrow(Y))
        m = mean(y)
        s = max(std(y), 1e-5)
        θ0 = (
            σ=positive(Float64(θ_init.σ * s)),
            l=positive(Float64(θ_init.l)),
            ϵ=positive(Float64(θ_init.ϵ * s))
        )

        δ_try = δ
        ρ, θ, l = nothing, nothing, nothing
        while δ_try ≤ δ_max
            try
                ρ, θ, l = train_post(θ0, X, y, kernel, m, δ_try; kwargs...)
                break
            catch
                δ_try = 10δ_try
            end
        end

        ρ_post[i] = ρ
        θ_opt[i] = (θ..., ϵ=sqrt(θ.ϵ^2 + δ_try))
        lml[i] = l
        if progress next!(pm) end
    end
    if progress finish!(pm) end

    ρ_post = [ρ for ρ ∈ ρ_post]
    θ_opt = [θ for θ ∈ θ_opt]

    return ρ_post, θ_opt, lml
end
train_prediction(
    X::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    progress::Bool=true,
    kwargs...
) = first.(train_prediction(X, y', θ_init=θ_init, kernel=kernel, δ=δ, progress=progress; kwargs...))
