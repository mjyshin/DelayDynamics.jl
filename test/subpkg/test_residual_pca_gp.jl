# Tests for ResidualPCAGP (corr=ResidualPCA(), scaled residuals).
#
# Two noise structures, each exact for one of the unscaled couplings:
#   E1: fixed correlation, per-output noise scales that differ in x (exact for ResidualCopula)
#   F:  one shared noise direction whose size varies in x (exact for ResidualPCA(scale=false))
# The scaled model contains both, so it should be close to the truth on each.

using DelayDynamics
using Test
using LinearAlgebra
using Random
using Statistics

@testset "ResidualPCAGP" begin
    fmean(x) = [sin(2π * x), cos(2π * x)]
    v = [1.0, -1.0] ./ sqrt(2)
    Σ_E1(x) = (e = [0.1, 0.02 + 0.3x]; e .* [1 0.8; 0.8 1] .* e')
    Σ_F(x) = 0.02 .* ((0.05 + 2sin(π * x)^2) .* (v * v') + 0.1I)
    kl(Σt, Σm) = 0.5 * (tr(Σm \ Σt) - 2 + logdet(Σm) - logdet(Σt))
    xg = collect(0.05:0.05:0.95)

    function simulate(Σt, seed)
        rng = MersenneTwister(seed)
        xs = sort(rand(rng, 400))
        Y = reduce(hcat, [fmean(x) .+ cholesky(Symmetric(Σt(x))).L * randn(rng, 2)
                          for x in xs])
        return ColVecs(reshape(xs, 1, :)), ColVecs(Y)
    end
    mean_kl(gp, Σt) = (
        Σ = cov(gp(xg)); mean(kl(Σt(x), Symmetric(Σ[:, :, n])) for (n, x) in enumerate(xg)))

    X, Y = simulate(Σ_E1, 101)
    fits = Dict(n => fit(GaussianProcess, X, Y; corr = ResidualPCA(), noise = n)
    for n in (ImprovedMLHGP(), MLHGP(), Homoscedastic()))
    gp = fits[ImprovedMLHGP()]

    @testset "fit: type and dispatch" begin
        @test gp isa ResidualPCAGP
        @test gp isa MOGaussianProcess
        @test gp.base isa IndependentImprovedMLHGP
        @test gp.W' * gp.W ≈ I
        @test fit(GaussianProcess, X, Y; corr = ResidualPCA(scale = false)) isa
              ResidualPCAImprovedMLHGP
        for g in values(fits)
            @test g isa ResidualPCAGP
            @test all(isfinite, cov(g(xg)))
        end
        g = fit(GaussianProcess, X, Y; corr = ResidualPCA(pratio = 0.5))
        @test size(g.W, 2) == 1
        @test size(g.W_res) == (2, 1)
        Z, keep, _ = DelayDynamics.HeteroscedasticGPs._loo_scores(g.base)
        @test g.W * Diagonal(g.λ_pc) * g.W' + g.W_res * g.W_res' ≈ cov(Z[:, keep]; dims = 2)
    end

    @testset "close to the truth on both noise structures" begin
        @test mean_kl(gp, Σ_E1) < 0.05
        @test mean_kl(fit(GaussianProcess, X, Y; corr = ResidualPCA(scale = false)), Σ_E1) >
              0.1
        XF, YF = simulate(Σ_F, 101)
        @test mean_kl(fit(GaussianProcess, XF, YF; corr = ResidualPCA()), Σ_F) < 0.05
        @test mean_kl(fit(GaussianProcess, XF, YF; corr = ResidualCopula()), Σ_F) > 0.1
    end

    @testset "diag(cov) == var; rand matches mean and cov" begin
        f = gp(xg)
        Σ = cov(f)
        @test stack(diag(Σ[:, :, n]) for n in axes(Σ, 3)) ≈ var(f)
        @test all(isposdef(Symmetric(Σ[:, :, n])) for n in axes(Σ, 3))
        @test mean(f) == mean(gp.base(xg))
        rng = MersenneTwister(7)
        A = reduce(hcat, [vec(rand(rng, gp([0.3]))) for _ in 1:4_000])
        @test vec(mean(A; dims = 2)) ≈ vec(mean(gp([0.3]))) atol = 0.01
        @test cov(A; dims = 2) ≈ cov(gp([0.3]))[:, :, 1] rtol = 0.15
        @test size(rand(rng, f)) == (2, length(xg))
    end

    @testset "save_gp / load_gp round trip" begin
        for g in values(fits)
            path = tempname() * ".jld2"
            save_gp(path, g)
            g2 = load_gp(path)
            @test g2 isa typeof(g)
            @test mean(g2(xg)) ≈ mean(g(xg))
            @test cov(g2(xg)) ≈ cov(g(xg))
        end
    end
end
