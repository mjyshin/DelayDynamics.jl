# Theoretical tests for correlated heteroscedastic multi-output noise.
#
# These validate the claims in docs/src/correlated_heteroscedastic_derivation.md:
#   A. Rotating noise — PCA is provably misspecified (no fixed W diagonalizes a
#      non-commuting Σ(x) family); CholeskyHetGP tracks Σ(x). Headline metric is the
#      held-out multivariate Gaussian NLL.
#   B. Axis-aligned noise — PCA is in its valid regime; CholeskyHetGP is comparable
#      (anti-over-claiming).
#   C. Constant correlated noise — both recover it; PSD by construction.

using DelayDynamics
using Test
using LinearAlgebra
using Random
using Distributions

# Mean NLL of held-out (x, y) under each model's predictive (μ(x), Σ(x)).
function _mean_nll(gp, Xtest, Ytest)
    fgp = gp(reshape(Xtest, 1, :))
    μ = mean(fgp)
    Σ = cov(fgp)
    N = size(μ, 2)
    s = 0.0
    for n in 1:N
        Σn = Symmetric(Σ[:, :, n] + 1e-10 * I)
        s += -logpdf(MvNormal(μ[:, n], Σn), Ytest[:, n])
    end
    return s / N
end

_mean_frob(gp, Xtest, Σfun) = begin
    Σ = cov(gp(reshape(Xtest, 1, :)))
    mean(norm(Σ[:, :, i] - Σfun(x)) for (i, x) in enumerate(Xtest))
end

_all_psd(gp, Xtest) = all(
    isposdef(Symmetric(cov(gp(reshape(Xtest, 1, :)))[:, :, i]))
    for i in eachindex(Xtest)
)

_gen(rng, xs, f, Σfun) = begin
    D = length(f(xs[1]))
    Y = zeros(D, length(xs))
    for (n, x) in enumerate(xs)
        Y[:, n] = f(x) .+ cholesky(Symmetric(Σfun(x))).L * randn(rng, D)
    end
    Y
end

@testset "correlated heteroscedastic noise" begin

    @testset "A. rotating noise: Cholesky beats PCA" begin
        rng = MersenneTwister(42)
        a2, b2 = 1.0, 0.04
        Σfun = x -> (θ = (π / 2) * x; R = [cos(θ) -sin(θ); sin(θ) cos(θ)];
                     R * Diagonal([a2, b2]) * R')
        f = x -> [sin(2π * x), cos(2π * x)]

        xs = sort(rand(rng, 300))
        Y = _gen(rng, xs, f, Σfun)
        X = ColVecs(reshape(xs, 1, :))

        xt = collect(0.025:0.05:0.975)
        Yt = _gen(rng, xt, f, Σfun)

        gpC = fit(CholeskyHetGP, X, Y)
        gpP = fit(ImprovedMLHGP, ColVecs(reshape(xs, 1, :)), Y; pca = true)

        @test _all_psd(gpC, xt)                       # PSD by construction
        nllC = _mean_nll(gpC, xt, Yt)
        nllP = _mean_nll(gpP, xt, Yt)
        frC = _mean_frob(gpC, xt, Σfun)
        frP = _mean_frob(gpP, xt, Σfun)
        @info "rotating noise" nllC nllP frC frP
        @test nllC < nllP                              # headline: better held-out likelihood
        @test frC < frP                                # better covariance recovery
    end

    @testset "B. axis-aligned noise: Cholesky ≈ PCA (PCA valid regime)" begin
        rng = MersenneTwister(7)
        Σfun = x -> Diagonal([0.05 + 0.9x^2, 0.9 - 0.8x]) |> Matrix
        f = x -> [sin(2π * x), cos(2π * x)]

        xs = sort(rand(rng, 300))
        Y = _gen(rng, xs, f, Σfun)
        X = ColVecs(reshape(xs, 1, :))
        xt = collect(0.025:0.05:0.975)
        Yt = _gen(rng, xt, f, Σfun)

        gpC = fit(CholeskyHetGP, X, Y)
        gpP = fit(ImprovedMLHGP, ColVecs(reshape(xs, 1, :)), Y; pca = true)

        @test _all_psd(gpC, xt)
        nllC = _mean_nll(gpC, xt, Yt)
        nllP = _mean_nll(gpP, xt, Yt)
        @info "aligned noise" nllC nllP
        @test nllC < nllP + 0.25                        # comparable; not much worse
    end

    @testset "D. high correlation (BUG-1 regression): no PosDefException" begin
        # Strongly correlated noise (ρ≈0.98); diagonal-only trend-var correction
        # made Σ̂ indefinite before the escalating-jitter fix.
        rng = MersenneTwister(11)
        ρ = 0.98
        Σ_high = [1.0 ρ; ρ 1.0]
        f = x -> [sin(2π * x), cos(2π * x)]
        xs = sort(rand(rng, 100))
        Y = _gen(rng, xs, f, _ -> Σ_high)
        X = ColVecs(reshape(xs, 1, :))
        gpC = fit(CholeskyHetGP, X, Y)   # must not throw PosDefException
        @test _all_psd(gpC, collect(0.05:0.05:0.95))
    end

    @testset "C. constant correlated noise: recovered + PSD" begin
        rng = MersenneTwister(99)
        Σ0 = [0.6 0.3; 0.3 0.5]
        Σfun = x -> Σ0
        f = x -> [0.5x, -0.3x]

        xs = sort(rand(rng, 250))
        Y = _gen(rng, xs, f, Σfun)
        X = ColVecs(reshape(xs, 1, :))
        xt = collect(0.05:0.05:0.95)

        gpC = fit(CholeskyHetGP, X, Y)
        @test _all_psd(gpC, xt)
        @test _mean_frob(gpC, xt, Σfun) < 0.25          # recovers the constant Σ
    end

end
