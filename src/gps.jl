build_gp(θ, k::Kernel=SEKernel(); simple::Bool=true, mag::Bool=true) = begin
    f = θ.σ^2 * with_lengthscale(k, θ.l) + θ.ϵ^2 * WhiteKernel()
    if !simple f += mag ? LinearKernel(c=θ.c) : ConstantKernel(c=θ.c) end
    return GP(f)
end
build_post(θ, X, y, k::Kernel=SEKernel(); simple::Bool=true, mag::Bool=true, δ=1e-12) = begin
    f_prior = build_gp(θ, k, simple=simple, mag=mag)
    f_post = posterior(f_prior(X, δ), y)
    return f_post
end

loss(θ, X, y, k::Kernel=SEKernel(); simple::Bool=true, mag::Bool=true, δ=1e-12) = begin
    f_prior = build_gp(θ, k, simple=simple, mag=mag)
    nll = -logpdf(f_prior(X, δ), y)    # negative log (marginal) likelihood
    return nll
end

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
