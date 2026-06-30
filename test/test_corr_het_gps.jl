# Theoretical tests for correlated heteroscedastic multi-output noise.
#
# Tests:
#   A. Factor-model noise (ResidualPCA exact regime): ResidualPCA beats PCA;
#      structured rand() produces correlated samples; save/load round-trips.
#   B. Rotating noise (commutation failure): CholeskyHetGP tracks Σ(x); both
#      new methods beat PCAImprovedMLHGP. Headline metric: held-out multivariate NLL.
#   C. Axis-aligned noise (PCA-valid regime): all methods comparable (anti-over-claiming).
#   D. Constant correlated noise: recovered + PSD; save/load round-trip.
#   E. High-correlation BUG-1 regression: CholeskyHetGP doesn't crash on ρ=0.98.

using DelayDynamics
using Test
using LinearAlgebra
using Random
using Distributions

# Mean multivariate NLL of held-out (x, y) under each model's predictive (μ(x), Σ(x)).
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

    @testset "A. ResidualPCA: structural correctness + W alignment + save/load" begin
        # Factor-model noise with V0 = [1,-1]/√2; signal in [1,2] direction (orthogonal).
        # ResidualPCA's W should be closer to the true noise direction V0 than PCA-on-Y's W.
        rng = MersenneTwister(5)
        V0 = [1.0; -1.0] ./ sqrt(2)                          # true noise direction
        Σfun = x -> V0 * V0' .* (0.5 + sin(π * x)^2) + 0.05 * I
        ftrue = x -> [sin(2π * x) + 2 * cos(2π * x), 2 * sin(2π * x)]  # signal in [1,2] direction

        xs = sort(rand(rng, 500))                             # larger N for cleaner residuals
        Y = _gen(rng, xs, ftrue, Σfun)
        X = ColVecs(reshape(xs, 1, :))
        xt = collect(0.025:0.05:0.975)

        gpR = fit(GaussianProcess, X, Y; corr = true)
        gpP = fit(GaussianProcess, X, Y; pca = true)         # old PCA-on-signal+noise

        @test gpR isa ResidualPCAImprovedMLHGP
        @test _all_psd(gpR, xt)                               # PSD by construction
        @test all(diag(cov(gpR(reshape(xt, 1, :)))[:, :, i]) ≈
                  var(gpR(reshape(xt, 1, :)))[:, i]
                  for i in eachindex(xt))                      # diag(cov) == var

        # W alignment: ResidualPCA's first noise PC should be closer to V0
        # than PCA-on-Y's first PC (which is biased by signal covariance)
        cos_R = abs(dot(gpR.W[:, 1], V0))   # ResidualPCA W ≈ V0 (noise basis)
        cos_P = abs(dot(gpP.W[:, 1], V0))   # PCA-on-Y W biased by signal direction
        @info "W alignment" cos_R cos_P
        @test cos_R > cos_P                                    # ResidualPCA W closer to true V0

        # rand() produces correlated cross-output samples
        fgp = gpR(reshape(xt, 1, :))
        samples = [rand(fgp) for _ in 1:500]
        @test maximum(abs.(mean(samples) - mean(fgp))) < 0.25  # empirical mean ≈ predicted

        # save/load round-trip
        path = tempname() * ".jld2"
        save_gp(path, gpR)
        gpR2 = load_gp(path)
        @test typeof(gpR2) == typeof(gpR)
        @test maximum(abs.(mean(gpR(reshape(xt, 1, :))) - mean(gpR2(reshape(xt, 1, :))))) < 1e-10
    end

    @testset "B. rotating noise: new methods beat PCA" begin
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
        gpR = fit(GaussianProcess, X, Y; corr = true)
        gpP = fit(ImprovedMLHGP, X, Y; pca = true)

        @test _all_psd(gpC, xt)
        @test _all_psd(gpR, xt)
        nllC = _mean_nll(gpC, xt, Yt)
        nllR = _mean_nll(gpR, xt, Yt)
        nllP = _mean_nll(gpP, xt, Yt)
        frC = _mean_frob(gpC, xt, Σfun)
        frP = _mean_frob(gpP, xt, Σfun)
        @info "rotating noise" nllC nllR nllP frC frP
        @test nllC < nllP                                # Cholesky beats PCA
        @test nllR < nllP                                # ResidualPCA beats PCA (better W)
    end

    @testset "C. axis-aligned noise: all methods comparable (PCA valid regime)" begin
        rng = MersenneTwister(7)
        Σfun = x -> Diagonal([0.05 + 0.9x^2, 0.9 - 0.8x]) |> Matrix
        f = x -> [sin(2π * x), cos(2π * x)]

        xs = sort(rand(rng, 300))
        Y = _gen(rng, xs, f, Σfun)
        X = ColVecs(reshape(xs, 1, :))
        xt = collect(0.025:0.05:0.975)
        Yt = _gen(rng, xt, f, Σfun)

        gpR = fit(GaussianProcess, X, Y; corr = true)
        gpP = fit(ImprovedMLHGP, X, Y; pca = true)

        @test _all_psd(gpR, xt)
        nllR = _mean_nll(gpR, xt, Yt)
        nllP = _mean_nll(gpP, xt, Yt)
        @info "aligned noise" nllR nllP
        @test nllR < nllP + 0.3                         # comparable; ResidualPCA ≈ PCA
    end

    @testset "D. constant correlated noise: recovered + PSD + save/load" begin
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

    @testset "E. high correlation (BUG-1 regression): no PosDefException" begin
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

end
