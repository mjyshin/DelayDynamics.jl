struct Propagator
    model::Vector{<:AbstractGPs.PosteriorGP}
    θ::Vector{<:NamedTuple}
    lml::Vector{<:Real}
    kernel::Kernel
    diff::Bool
    phase::Bool
    Δt::Int
end
struct Filter
    model::Matrix{<:AbstractGPs.PosteriorGP}
    θ::Matrix{<:NamedTuple}
    lml::Matrix{<:Real}
    kernel::Kernel
    diff::Bool
    phase::Bool
    vars::Union{Int, AbstractVector{Int}}
    Δt::Union{Int, AbstractVector{Int}}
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
        Z::AbstractMatrix{<:Real}; Δt::Int=1,
        θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), δ::Real=1e-9, diff::Bool=true, progress::Bool=true, kwargs...
    )
    X = Z[:, 1:end-τ]    # input matrix
    Y = diff ? ndiff(Z, Δt) : Z[:, 1+Δt:end]    # output matrix
    propagator = train_prediction(X, Y, θ_init=θ_init, kernel=kernel, δ=δ, progress=progress; kwargs...)
    return Propagator(propagator..., kernel, diff, true, Δt)
end

"""
    train_propagator(Z, Y, Δt=1)

Train propagtor from ``z(t) \\in \\texttt Z`` to ``y(t+\\Delta t) \\in \\texttt Y`` or to ``\\Delta y(t) \\in \\texttt Y``.
"""
function train_propagator(
        Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}; Δt::Int=1,
        θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), δ::Real=1e-9, diff::Bool=true, progress::Bool=true, kwargs...
    )
    X = Z[:, 1:end-Δt]    # input matrix
    Y = diff ? ndiff(Y, Δt) : Y[:, 1+Δt:end]    # output matrix
    propagator = train_prediction(X, Y, θ_init=θ_init, kernel=kernel, δ=δ, progress=progress; kwargs...)
    return Propagator(propagator..., kernel, diff, false, Δt)
end
train_propagator(
    Z::AbstractMatrix{<:Real}, y::AbstractVector{<:Real}; Δt::Int=1,
    θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), δ::Real=1e-9, diff::Bool=true, progress::Bool=true, kwargs...
) = train_propagator(Z, y', Δt=Δt, θ_init=θ_init, kernel=kernel, δ=δ, diff=diff, progress=progress; kwargs...)


"""
    train_filter(Z, Δt=1)

Train filter from ``z(t) \\in \\texttt Z`` to ``y(t+h) \\in \\texttt Y`` for ``h = 1, \\dots, \\texttt{horizon}``.
"""
function train_filter(
        Z::AbstractMatrix{<:Real}; Δt::Union{Int, AbstractVector{Int}}=1, vars::Union{Int, AbstractVector{Int}}=1:size(Z, 1),
        θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), δ::Real=1e-9, diff::Bool=false, progress::Bool=true, kwargs...
    )
    Δt = typeof(Δt) == Int ? (Δt:Δt) : Δt
    vars = typeof(vars) == Int ? (vars:vars) : vars
    T = length(Δt)
    θ_opt, lml, ρ_post = Vector{Any}(undef, T), Vector{Any}(undef, T), Vector{Any}(undef, T)

    pm = progress ? Progress(T) : nothing
    for (i, τ) ∈ enumerate(Δt)
        X = Z[:, 1:end-τ]
        y = diff ? ndiff(Z[vars, :], τ) : Z[vars, 1+τ:end]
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

    return Filter(ρ_post, θ_opt, lml, kernel, diff, true, vars, Δt)
end

"""
    train_filter(Z, Y, Δt=1)

Train filter from ``z(t) \\in \\texttt Z`` to ``y(t+h) \\in \\texttt Y`` for ``h = 1, \\dots, \\texttt{horizon}``.
"""
function train_filter(
        Z::AbstractMatrix{<:Real}, Y::AbstractMatrix{<:Real}; Δt::Union{Int, AbstractVector{Int}}=1, vars::Union{Int, AbstractVector{Int}}=1:size(Y, 1),
        θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), δ::Real=1e-9, diff::Bool=false, progress::Bool=true, kwargs...
    )
    Δt = typeof(Δt) == Int ? (Δt:Δt) : Δt
    vars = typeof(vars) == Int ? (vars:vars) : vars
    T = length(Δt)
    θ_opt, lml, ρ_post = Vector{Any}(undef, T), Vector{Any}(undef, T), Vector{Any}(undef, T)

    pm = progress ? Progress(T) : nothing
    for (i, τ) ∈ enumerate(Δt)
        X = Z[:, 1:end-τ]
        y = diff ? ndiff(Y[vars, :], τ) : Y[vars, 1+τ:end]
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

    return Filter(ρ_post, θ_opt, lml, kernel, diff, false, vars, Δt)
end
train_filter(
    Z::AbstractMatrix{<:Real}, y::AbstractVector{<:Real}; Δt::Union{Int, AbstractVector{Int}}=1,
    θ_init::NamedTuple=(σ=1, l=1, ϵ=1), kernel::Kernel=SEKernel(), δ::Real=1e-9, diff::Bool=false, progress::Bool=true, kwargs...
) = train_filter(Z, y', Δt=Δt, θ_init=θ_init, kernel=kernel, δ=δ, diff=diff, progress=progress; kwargs...)
