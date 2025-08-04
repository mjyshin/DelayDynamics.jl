function train_prediction(
        X::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real};
        θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), progress::Bool=true, δ::Real=1e-12
    )
    θ_init = (    # initial GP hyperparameters
        σ=positive(Float64(θ_init.σ)),
        l=positive(Float64(θ_init.l)),
        ϵ=positive(Float64(θ_init.ϵ))
    )

    N = size(Y, 1)
    θ_opt, ρ_post = Vector{Any}(undef, N), Vector{Any}(undef, N)
    pm = progress ? Progress(N) : nothing
    for (i, y) ∈ enumerate(eachrow(Y))
        J = θ -> loss(θ, X, y, kernel, δ=δ)
        θ, _ = optimize_loss(J, θ_init)
        ρ = build_post(θ, X, y, kernel, δ=δ)
        θ_opt[i] = θ
        ρ_post[i] = ρ
        if progress next!(pm) end
    end
    θ_opt = [θ for θ ∈ θ_opt]
    ρ_post = [ρ for ρ ∈ ρ_post]

    return ρ_post, θ_opt
end
train_prediction(
    X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
    θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), progress::Bool=true, δ::Real=1e-12
) = first.(train_prediction(X, y', θ_init=θ_init, kernel=kernel, progress=progress, δ=δ))

function train_propagator(
        Z::AbstractMatrix{<:Real}, idx::AbstractVector{Int}=1:size(Z, 1);
        θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), progress::Bool=true, prop_mag::Bool=true, δ::Real=1e-12
    )
    X = Z[:, 1:end-1]    # input matrix
    Y = prop_mag ? Z[idx, 2:end] : diff(Z, dims=2)[idx, :]    # output matrix
    return train_prediction(X, Y, θ_init=θ_init, kernel=kernel, progress=progress, δ=δ)
end

function train_filter(
        Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}, horizon::Int=1;
        θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), progress::Bool=true, δ::Real=1e-12
    )
    pm = progress ? Progress(horizon) : nothing
    θ_opt, ρ_post = Vector{Any}(undef, horizon), Vector{Any}(undef, horizon)
    for i ∈ 1:horizon
        X = Z[:, 1:end-(i-1)]
        y = Y[:, 1+(i-1):end]
        ρ, θ = train_prediction(X, y, θ_init=θ_init, kernel=kernel, progress=false, δ=δ)
        θ_opt[i] = θ
        ρ_post[i] = ρ
        if progress next!(pm) end
    end
    θ_opt = horizon == 1 ? θ_opt[1] : hcat([θ for θ ∈ θ_opt]...)
    ρ_post = horizon == 1 ? ρ_post[1] : hcat([ρ for ρ ∈ ρ_post]...)

    return ρ_post, θ_opt
end
train_filter(
        Z::AbstractMatrix{<:Real}, y::AbstractVector{<:Real}, horizon::Int=1;
        θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), progress::Bool=true, δ::Real=1e-12
    ) = begin
    ρ_post, θ_opt = train_filter(Z, y', horizon, θ_init=θ_init, kernel=kernel, progress=progress, δ=δ)
    θ_opt = horizon == 1 ? θ_opt[1] : θ_opt[:]
    ρ_post = horizon == 1 ? ρ_post[1] : ρ_post[:]

    return ρ_post, θ_opt
end
