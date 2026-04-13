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
    ỹ::AbstractVector{<:Real},
    k::Kernel,
    δ::Real;
    kwargs...
)
    J = θ -> loss(θ, X, ỹ, k, 0, δ)    # objective function J
    θ_opt, _ = optimize_loss(J, θ_init; kwargs...)    # minimize J

    return θ_opt
end


#============================#
#= Optimize hyperparameters =#
#============================#

# Optim.jl
default_optimizer = LBFGS(;
    alphaguess=Optim.LineSearches.InitialStatic(; scaled=true),
    linesearch=Optim.LineSearches.BackTracking(),
)
default_options = (iterations=1_000, g_tol=1e-4, show_trace=false)

# DifferentiationInterface.jl
default_backend = AutoZygote()
# default_backend = AutoEnzyme(; function_annotation=Enzyme.Duplicated)
# default_backend = AutoMooncake(; config=nothing)

function optimize_loss(
    loss,
    θ_init;
    optimizer=default_optimizer,
    backend=default_backend,
    iterations=default_options.iterations,
    g_tol=default_options.g_tol,
    show_trace=default_options.show_trace
)
    options = Optim.Options(; iterations=iterations, g_tol=g_tol, show_trace=show_trace)

    θ_flat_init, unflatten = ParameterHandling.value_flatten(θ_init)
    loss_packed = loss ∘ unflatten

    extras = DifferentiationInterface.prepare_gradient(loss_packed, backend, θ_flat_init)

    function fg!(F, G, x)
        if G !== nothing
            val, grad = DifferentiationInterface.value_and_gradient(loss_packed, extras, backend, x)
            G .= grad
            return F !== nothing ? val : nothing
        elseif F !== nothing
            return loss_packed(x)
        end
    end

    result = optimize(Optim.only_fg!(fg!), θ_flat_init, optimizer, options; inplace=false)
    return unflatten(result.minimizer), result
end
