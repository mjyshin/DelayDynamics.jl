# Tests for ResidualCopulaGP (corr=ResidualCopula()).
#
# Synthetic 2-output data: noise correlation 0.8 everywhere, but output 2's noise sd grows
# with x while output 1's is constant. Fixed-basis PCA coupling cannot represent this
# (its noise eigenvectors rotate with x); a constant copula over the noise shocks can.

using DelayDynamics
using DelayDynamics.HeteroscedasticGPs: _point_dist   # private; imported for testing
using Test
using LinearAlgebra
using Random
using Statistics

@testset "ResidualCopulaGP" begin
    rng = MersenneTwister(11)
    ρ_true = 0.8
    ϵ_true(x) = [0.1, 0.02 + 0.3x]
    L = cholesky([1 ρ_true; ρ_true 1]).L
    xs = sort(rand(rng, 400))
    Y = reduce(hcat, [[sin(2π * x), cos(2π * x)] .+ ϵ_true(x) .* (L * randn(rng, 2))
                      for x in xs])
    X = ColVecs(reshape(xs, 1, :))
    xt = [0.1, 0.5, 0.9]

    gp = fit(GaussianProcess, X, ColVecs(Y); corr = ResidualCopula())
    gpt = fit(GaussianProcess, X, ColVecs(Y); corr = ResidualCopula(family = TCopula))

    @testset "fit: type, recovered correlation, diagnostic" begin
        @test gp isa ResidualCopulaGP
        @test gp isa MOGaussianProcess
        @test gp.base isa IndependentImprovedMLHGP
        @test gp.copula isa GaussianCopula
        @test gpt.copula isa TCopula
        @test gp.R_ns[1, 2] ≈ ρ_true atol = 0.1
        @test gpt.R_ns[1, 2] ≈ ρ_true atol = 0.1
        @test diag(gp.R_ns) ≈ ones(2)
        @test 0 < gp.mean_a ≤ 1
    end

    @testset "every noise model fits" begin
        for n in (Homoscedastic(), MLHGP())
            g = fit(GaussianProcess, X, ColVecs(Y); corr = ResidualCopula(), noise = n)
            @test g isa ResidualCopulaGP
            @test all(isfinite, cov(g(xt)))
        end
    end

    @testset "marginals equal the base GP's; diag(cov) == var" begin
        f = gp(xt)
        fb = gp.base(xt)
        @test mean(f) == mean(fb)
        @test var(f) == var(fb)
        Σ = cov(f)
        @test stack(diag(Σ[:, :, n]) for n in axes(Σ, 3)) ≈ var(f) rtol = 1e-8
        @test all(isposdef(Symmetric(Σ[:, :, n])) for n in axes(Σ, 3))
    end

    @testset "noise sd and correlation match the truth" begin
        Σ = cov(gp(xt))
        for (n, x) in enumerate(xt)
            @test sqrt.(diag(Σ[:, :, n])) ≈ ϵ_true(x) rtol = 0.2
            @test Σ[1, 2, n] / sqrt(Σ[1, 1, n] * Σ[2, 2, n]) ≈ ρ_true atol = 0.1
        end
    end

    @testset "rand and _point_dist match mean_and_cov" begin
        S = 10_000
        for g in (gp, gpt)
            μ, Σ = mean(g([0.3])), cov(g([0.3]))
            A = reduce(hcat, [vec(rand(rng, g([0.3]))) for _ in 1:S])
            d = _point_dist(g, [0.3])
            B = reduce(hcat, [rand(rng, d) for _ in 1:S])
            for M in (A, B)
                @test vec(mean(M; dims = 2)) ≈ vec(μ) atol = 0.01
                @test cov(M; dims = 2) ≈ Σ[:, :, 1] rtol = 0.1
            end
        end
        @test size(rand(rng, gp(xt))) == (2, length(xt))
    end

    @testset "t copula reproduces joint extremes a Gaussian copula cannot" begin
        rng_t = MersenneTwister(12)
        L3 = cholesky([1 0.3; 0.3 1]).L
        shock() = 0.1 .* (L3 * randn(rng_t, 2)) ./ sqrt(sum(abs2, randn(rng_t, 3)) / 3)
        Yt = reduce(hcat, [[sin(2π * x), cos(2π * x)] .+ shock() for x in xs])
        joint_q99(g) = begin
            Z = reduce(hcat, [rand(rng_t, _point_dist(g, [0.5])) for _ in 1:40_000])
            c = [quantile(Z[d, :], 0.99) for d in 1:2]
            mean((Z[1, :] .> c[1]) .& (Z[2, :] .> c[2]))
        end
        pg = joint_q99(fit(GaussianProcess, X, ColVecs(Yt); corr = ResidualCopula()))
        pt = joint_q99(fit(GaussianProcess, X, ColVecs(Yt);
            corr = ResidualCopula(family = TCopula)))
        @test pt > 2pg
    end

    @testset "ResidualCopula spec accepts only copula types" begin
        @test ResidualCopula().family === GaussianCopula
        @test ResidualCopula(family = TCopula).family === TCopula
        @test_throws MethodError ResidualCopula(family = :gauss)
    end

    @testset "_point_dist matches rand for every MO type" begin
        S = 5_000
        specs = [(false, ImprovedMLHGP()), (ResidualPCA(scale = false), ImprovedMLHGP()),
            (ResidualPCA(scale = false), MLHGP()), (
                ResidualPCA(scale = false), Homoscedastic()),
            (DualPCA(), ImprovedMLHGP()), (DualPCA(), MLHGP()), (
                DualPCA(), Homoscedastic()),
            (ResidualPCA(), ImprovedMLHGP()), (ResidualPCA(), Homoscedastic())]
        for (corr, noise) in specs
            g = fit(GaussianProcess, X, ColVecs(Y); corr = corr, noise = noise)
            A = reduce(hcat, [vec(rand(rng, g([0.3]))) for _ in 1:S])
            d = _point_dist(g, [0.3])
            B = reduce(hcat, [rand(rng, d) for _ in 1:S])
            @test vec(mean(A; dims = 2)) ≈ vec(mean(B; dims = 2)) atol = 0.02
            @test cov(A; dims = 2) ≈ cov(B; dims = 2) rtol = 0.15
        end
    end

    @testset "save_gp / load_gp round trip" begin
        for g in (gp, gpt)
            path = tempname() * ".jld2"
            save_gp(path, g)
            g2 = load_gp(path)
            @test g2 isa ResidualCopulaGP
            @test typeof(g2.copula) == typeof(g.copula)
            @test g2.R_ns == g.R_ns
            @test mean(g2(xt)) ≈ mean(g(xt))
            @test cov(g2(xt)) ≈ cov(g(xt))
        end
    end
end
