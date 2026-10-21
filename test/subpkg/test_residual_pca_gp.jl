# Tests for ResidualPCAGP (multi=ResidualPCA(), scaled residuals).
#
# Two noise structures, each exact for one of the unscaled couplings:
#   E1: fixed correlation, per-output noise scales that differ in x (exact for ResidualCopula)
#   F:  one shared noise direction whose size varies in x (correlation varies with x)
# The scaled model contains both, so it should be close to the truth on each.

using DelayDynamics
using DelayDynamics: AbstractPredictiveGP
using Test
using LinearAlgebra
using Random
using Statistics
const HG = DelayDynamics.HeteroscedasticGPs
using DelayDynamics.HeteroscedasticGPs: _point_dist   # private; imported for testing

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
    # The structural tests need no large N; only ImprovedMLHGP (the KL test) uses all 400.
    Xsub, Ysub = ColVecs(X.X[:, 1:3:end]), ColVecs(Y.X[:, 1:3:end])
    fits = Dict(n => fit(ResidualPCAGP, n == ImprovedMLHGP() ? X : Xsub,
                    n == ImprovedMLHGP() ? Y : Ysub; noise = n)
    for n in (ImprovedMLHGP(), MLHGP(maxiter = 3), Homoscedastic()))
    gp = fits[ImprovedMLHGP()]

    @testset "fit: type and dispatch" begin
        @test gp isa ResidualPCAGP
        @test gp isa AbstractPredictiveGP{Float64}
        @test gp.base isa IndependentMOGP
        @test first(gp.base.models).spec == ImprovedMLHGP()
        @test gp.W' * gp.W ≈ I
        for g in values(fits)
            @test g isa ResidualPCAGP
            @test all(isfinite, cov(g(xg)))
        end
        g = fit(ResidualPCAGP, Xsub, Ysub; multi = ResidualPCA(pratio = 0.5),
            noise = Homoscedastic())
        @test size(g.W, 2) == 1
        @test size(g.W_res) == (2, 1)
        Z, keep, _ = HG._loo_scores(g.base)
        @test g.W * Diagonal(g.λ_pc) * g.W' + g.W_res * g.W_res' ≈ cov(Z[:, keep]; dims = 2)
    end

    @testset "close to the truth on both noise structures" begin
        @test mean_kl(gp, Σ_E1) < 0.05
        XF, YF = simulate(Σ_F, 101)
        gpF = fit(ResidualPCAGP, XF, YF)
        @test mean_kl(gpF, Σ_F) < 0.05

        # rand on the input-dependent path matches cov
        @test any(gpF.varying)
        rng = MersenneTwister(7)
        A = reduce(hcat, [vec(rand(rng, gpF([0.5]))) for _ in 1:2_000])
        @test cov(A; dims = 2) ≈ cov(gpF([0.5]))[:, :, 1] rtol = 0.15
    end

    @testset "marginals equal base; diag(cov) == var" begin
        f = gp(xg)
        Σ = cov(f)
        @test stack(diag(Σ[:, :, n]) for n in axes(Σ, 3)) ≈ var(f)
        @test all(isposdef(Symmetric(Σ[:, :, n])) for n in axes(Σ, 3))
        @test mean(f) == mean(gp.base(xg))
        @test var(f) == var(gp.base(xg))
        @test size(rand(MersenneTwister(7), f)) == (2, length(xg))
    end

    @testset "no varying PC: R is the residuals' Pearson correlation" begin
        g = fits[Homoscedastic()]
        @test !any(g.varying)
        Z, keep, _ = HG._loo_scores(g.base)
        _, σ²_f, ϵ² = HG._base_parts(g(xg))
        Σ = cov(g(xg))
        for n in axes(Σ, 3)
            ϵ = sqrt.(ϵ²[:, n])
            @test (Σ[:, :, n] - Diagonal(σ²_f[:, n])) ./ (ϵ * ϵ') ≈
                  cor(Z[:, keep]; dims = 2)
        end
    end

    @testset "_point_dist matches rand" begin
        S = 3_000
        rng = MersenneTwister(5)
        for g in (gp, fits[Homoscedastic()])
            A = reduce(hcat, [vec(rand(rng, g([0.3]))) for _ in 1:S])
            d = _point_dist(g, [0.3])
            B = reduce(hcat, [rand(rng, d) for _ in 1:S])
            @test vec(mean(A; dims = 2)) ≈ vec(mean(B; dims = 2)) atol = 0.02
            @test cov(A; dims = 2) ≈ cov(B; dims = 2) rtol = 0.15
        end
    end

    @testset "LOO gate keeps x-varying PC variance only where it helps" begin
        rng = MersenneTwister(3)
        xs = sort(rand(rng, 300))
        Xs = ColVecs(reshape(xs, 1, :))
        for (S, expected) in ((randn(rng, 1, 300), false),
            (reshape((0.1 .+ 2xs) .* randn(rng, 300), 1, :), true))
            pcs = HG._fit_pc_var(ImprovedMLHGP(), Xs, S)
            @test only(HG._pc_varying(ImprovedMLHGP(), pcs, S, [var(S)])) == expected
        end
    end

    @testset "save_gp / load_gp round trip" begin
        for g in values(fits)
            path = tempname() * ".jld2"
            save_gp(path, g)
            g2 = load_gp(path)
            @test g2 isa typeof(g)
            @test g2.varying == g.varying
            @test mean(g2(xg)) ≈ mean(g(xg))
            @test cov(g2(xg)) ≈ cov(g(xg))
        end
    end

    @testset "PC noise GPs respect the ImprovedMLHGP lengthscale bound" begin
        HG = DelayDynamics.HeteroscedasticGPs
        rng = Xoshiro(11)
        Xp = randn(rng, 3, 80)
        Yp = vcat(sin.(Xp[1:1, :]), Xp[2:2, :] .^ 2) .+ 0.1 .* randn(rng, 2, 80)
        gp = fit(ResidualPCAGP, ColVecs(Xp), ColVecs(Yp))
        for m in gp.pcs
            @test all(m.θ.l .≥ 0.5 .* HG._median_spacing(m.X) .- 1e-10)
        end
    end
end
