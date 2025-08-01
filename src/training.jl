# function train_prediction(
#         X::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}, idx::AbstractVector{Int}=1:size(Y, 1);
#         θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), progress=true
#     )
#     θ_init = (    # initial GP hyperparameters
#         σ=positive(Float64(θ_init.σ)),
#         l=positive(Float64(θ_init.l)),
#         ϵ=positive(Float64(θ_init.ϵ))
#     )

#     N = length(idx)
#     θ_opt, ρ_post = Vector{Any}(undef, N), Vector{Any}(undef, N)
#     pm = progress ? Progress(N) : nothing
#     for (n, i) ∈ enumerate(idx)
#         y = Y[i, :]
#         J = θ -> loss(θ, X, y, kernel)
#         θ, _ = optimize_loss(J, θ_init)
#         ρ = build_post(θ, X, y, kernel)
#         θ_opt[n] = θ
#         ρ_post[n] = ρ
#         if progress next!(pm) end
#     end
#     θ_opt = length(size(idx)) == 0 ? θ_opt[1] : [θ for θ ∈ θ_opt]
#     ρ_post = length(size(idx)) == 0 ? ρ_post[1] : [ρ for ρ ∈ ρ_post]

#     return ρ_post, θ_opt
# end
# train_prediction(
#     X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
#     θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), progress=true
# ) = train_prediction(X, y', 1, θ_init=θ_init, kernel=kernel, progress=progress)
function train_prediction(
        X::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real};
        θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), progress=true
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
        J = θ -> loss(θ, X, y, kernel)
        θ, _ = optimize_loss(J, θ_init)
        ρ = build_post(θ, X, y, kernel)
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
    θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), progress=true
) = first.(train_prediction(X, y', θ_init=θ_init, kernel=kernel, progress=progress))

# function train_dynamics(
#         Z::AbstractMatrix{<:Real}, idx::AbstractVector{Int}=1:size(Z, 1);
#         θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), progress::Bool=true
#     )
#     X = Z[:, 1:end-1]    # input matrix
#     Y = diff(Z, dims=2)    # output matrix
#     return train_prediction(X, Y, idx, θ_init=θ_init, kernel=kernel, progress=progress)
# end
function train_dynamics(
        Z::AbstractMatrix{<:Real}, τ::Int=1;
        θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), progress::Bool=true
    )
    N = size(Z, 2)

    pm = progress && τ > 1 ? Progress(τ) : nothing
    θ_opt, ρ_post = Vector{Any}(undef, τ), Vector{Any}(undef, τ)
    for i ∈ 1:τ
        delay = (i+τ-1)%τ - (τ-1)
        idx = reverse(N+delay:-τ:1)
        X = Z[:, idx[1:end-1]]    # input matrix
        Y = diff(Z[:, idx], dims=2)    # output matrix
        ρ, θ = train_prediction(X, Y, θ_init=θ_init, kernel=kernel, progress=τ == 1 ? progress : false)
        θ_opt[i] = θ
        ρ_post[i] = ρ
        if progress && τ > 1 next!(pm) end
    end
    θ_opt = τ == 1 ? θ_opt[1] : hcat([θ for θ ∈ θ_opt]...)
    ρ_post = τ == 1 ? ρ_post[1] : hcat([ρ for ρ ∈ ρ_post]...)

    return ρ_post, θ_opt
end

# function train_magnitude(
#         Z::AbstractMatrix{<:Real}, idx::AbstractVector{Int}=1:size(Z, 1);
#         θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), progress::Bool=true
#     )
#     X = Z[:, 1:end-1]    # input matrix
#     Y = Z[:, 2:end]    # output matrix
#     return train_prediction(X, Y, idx, θ_init=θ_init, kernel=kernel, progress=progress)
# end
function train_magnitude(
        Z::AbstractMatrix{<:Real}, τ::Int=1;
        θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), progress::Bool=true
    )
    N = size(Z, 2)

    pm = progress && τ > 1 ? Progress(τ) : nothing
    θ_opt, ρ_post = Vector{Any}(undef, τ), Vector{Any}(undef, τ)
    for i ∈ 1:τ
        delay = mod(i+τ-1, τ) - (τ-1)
        idx = reverse(N+delay:-τ:1)
        X = Z[:, idx[1:end-1]]    # input matrix
        Y = Z[:, idx[2:end]]    # output matrix
        ρ, θ = train_prediction(X, Y, θ_init=θ_init, kernel=kernel, progress=τ == 1 ? progress : false)
        θ_opt[i] = θ
        ρ_post[i] = ρ
        if progress && τ > 1 next!(pm) end
    end
    θ_opt = τ == 1 ? θ_opt[1] : hcat([θ for θ ∈ θ_opt]...)
    ρ_post = τ == 1 ? ρ_post[1] : hcat([ρ for ρ ∈ ρ_post]...)

    return ρ_post, θ_opt
end

function train_filter(
        Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}, horizon::Int=1;
        θ_init=(σ=1, l=1, ϵ=1), kernel=SEKernel(), progress=true
    )
    pm = progress ? Progress(horizon) : nothing
    θ_opt, ρ_post = Vector{Any}(undef, horizon), Vector{Any}(undef, horizon)
    for i ∈ 1:horizon
        X = Z[:, 1:end-(i-1)]
        y = Y[:, 1+(i-1):end]
        ρ, θ = train_prediction(X, y, θ_init=θ_init, kernel=kernel, progress=false)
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
        θ_init=(σ=1, l=1, ϵ=1), kernel=SEKernel(), progress=true
    ) = begin
    ρ_post, θ_opt = train_filter(Z, y', horizon, θ_init=θ_init, kernel=kernel, progress=progress)
    θ_opt = horizon == 1 ? θ_opt[1] : θ_opt[:]
    ρ_post = horizon == 1 ? ρ_post[1] : ρ_post[:]

    return ρ_post, θ_opt
end
# function train_filter(
#         Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}, τ::Int=1;
#         θ_init=(σ=1, l=1, ϵ=1), kernel=SEKernel(), progress=true
#     )
#     N = size(Z, 2) + 1
#     @assert size(Y, 2) + 1 == N

#     pm = progress && τ > 1 ? Progress(τ) : nothing
#     θ_opt, ρ_post = Vector{Any}(undef, τ), Vector{Any}(undef, τ)
#     for i ∈ 1:τ
#         delay = mod(i+τ-1, τ) - (τ-1)
#         idx = reverse(N+delay:-τ:1)
#         X = Z[:, idx[1:end-1]]    # input matrix
#         y = Y[:, idx[1:end-1]]    # output matrix
#         ρ, θ = train_prediction(X, y, θ_init=θ_init, kernel=kernel, progress=τ == 1 ? progress : false)
#         θ_opt[i] = θ
#         ρ_post[i] = ρ
#         if progress next!(pm) end
#     end
#     θ_opt = τ == 1 ? θ_opt[1] : hcat([θ for θ ∈ θ_opt]...)
#     ρ_post = τ == 1 ? ρ_post[1] : hcat([ρ for ρ ∈ ρ_post]...)

#     return ρ_post, θ_opt
# end
# train_filter(
#         Z::AbstractMatrix{<:Real}, y::AbstractVector{<:Real}, τ::Int=1;
#         θ_init=(σ=1, l=1, ϵ=1), kernel=SEKernel(), progress=true
#     ) = begin
#     ρ_post, θ_opt = train_filter(Z, y', τ, θ_init=θ_init, kernel=kernel, progress=progress)
#     θ_opt = τ == 1 ? θ_opt[1] : θ_opt[:]
#     ρ_post = τ == 1 ? ρ_post[1] : ρ_post[:]

#     return ρ_post, θ_opt
# end
