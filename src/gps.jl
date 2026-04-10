#=================#
#= Construct GPs =#
#=================#

build_prior(θ::NamedTuple, k::Kernel, m::Real) = GP(m, θ.σ^2 * with_lengthscale(k, θ.l))

build_post(θ::NamedTuple, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real}, k::Kernel, m::Real, δ::Real) = begin
    ρ_prior = build_prior(θ, k, m)
    posterior(ρ_prior(ColVecs(X), θ.ϵ^2 + δ), y)
end

loss(θ::NamedTuple, X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real}, k::Kernel, m::Real, δ::Real) = begin
    ρ_prior = build_prior(θ, k, m)
    -logpdf(ρ_prior(ColVecs(X), θ.ϵ^2 + δ), y)    # negative log marginal likelihood
end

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


#============================#
#= Optimize hyperparameters =#
#============================#

default_optimizer = LBFGS(;
    alphaguess=Optim.LineSearches.InitialStatic(; scaled=true),
    linesearch=Optim.LineSearches.BackTracking(),
)

function optimize_loss(loss, θ_init; optimizer=default_optimizer, maxiter=1_000, show_trace=false)
    options = Optim.Options(; iterations=maxiter, show_trace=show_trace)

    θ_flat_init, unflatten = ParameterHandling.value_flatten(θ_init)
    loss_packed = loss ∘ unflatten

    # https://julianlsolvers.github.io/Optim.jl/stable/#user/tipsandtricks/#avoid-repeating-computations
    function fg!(F, G, x)
        if F !== nothing && G !== nothing
            val, grad = Zygote.withgradient(loss_packed, x)
            G .= only(grad)
            return val
        elseif G !== nothing
            grad = Zygote.gradient(loss_packed, x)
            G .= only(grad)
            return nothing
        elseif F !== nothing
            return loss_packed(x)
        end
    end

    result = optimize(Optim.only_fg!(fg!), θ_flat_init, optimizer, options; inplace=false)

    return unflatten(result.minimizer), result
end
