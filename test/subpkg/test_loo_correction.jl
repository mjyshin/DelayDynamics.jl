# Tests for the leave-one-out residual correction shared by the noise fits.

using DelayDynamics
using DelayDynamics.HeteroscedasticGPs: _hat_diag, _log_target_offset,
                                        _studentize_residual   # private; imported for testing
using Test
using LinearAlgebra
using Random
using Statistics

function _gen(rng, xs, f, Σfun)
    D = length(f(xs[1]))
    Y = zeros(D, length(xs))
    for (n, x) in enumerate(xs)
        Y[:, n] = f(x) .+ cholesky(Symmetric(Σfun(x))).L * randn(rng, D)
    end
    Y
end

@testset "LOO residual correction" begin
    @testset "studentized residual matches the noise variance" begin
        # docs/src/coupled_noise.md §4: under the model, the raw in-sample residual has
        # variance ϵ²(1-H_ii) (too small), the LOO residual R/(1-H) has variance
        # ϵ² + σ²_{f,-i} (too large), and the studentized R/√(1-H) has variance ϵ².
        # Averaged over many draws, because a single draw is too noisy.
        σ²_true = 0.25
        N = 25
        n_draws = 200
        f = x -> sin(2π * x)

        mse = zeros(3)   # raw, LOO, studentized
        for i in 1:n_draws
            rng = MersenneTwister(i)
            xs = sort(rand(rng, N))
            y = f.(xs) .+ sqrt(σ²_true) .* randn(rng, N)
            X = ColVecs(reshape(xs, 1, :))

            gp = fit(AbstractHomoscedasticGP, X, y)
            R = reshape(y .- mean(gp.ρ(X)), 1, :)
            hat = reshape(_hat_diag(gp.ρ, gp.θ.ϵ^2), 1, :)
            mse .+= [mean(abs2, R), mean(abs2, R ./ (1 .- hat)),
                mean(abs2, _studentize_residual(R, hat))] ./ n_draws
        end

        err = abs.(mse .- σ²_true)
        @test mse[1] < σ²_true < mse[2]
        @test err[3] < min(err[1], err[2])
    end

    @testset "MLHGP log-target offset κ(h)" begin
        # κ(h) = E log(½[(1−h)U² + 1 + h]), U ~ N(0,1): κ(1) = 0 exactly, κ rises with h,
        # and a Monte Carlo average matches the quadrature
        @test _log_target_offset(1.0) == 0
        @test _log_target_offset(0.0) ≈ -0.1596940007 atol = 1e-8
        @test issorted(_log_target_offset.(0:0.1:1))
        u = randn(MersenneTwister(1), 10^6)
        @test mean(@. log((0.7 * u^2 + 1.3) / 2)) ≈ _log_target_offset(0.3) atol = 2e-3
    end

    @testset "coupled fit stays finite/PSD under near-duplicate points" begin
        # Near-duplicate x's push a signal GP's hat-matrix diagonal close to 1. The
        # `default_loo_hat_max` cutoff in `_loo_scores` must keep the coupled fit finite
        # and PSD in this regime.
        rng = MersenneTwister(101)
        V0 = [1.0; -1.0] ./ sqrt(2)
        Σfun = x -> V0 * V0' .* 0.3 + 0.05 * I
        ftrue = x -> [sin(2π * x), cos(2π * x)]

        xs = sort(rand(rng, 60))
        xs[1:10] .= xs[1]    # 10 near-duplicate points ⇒ near-interpolating signal GP there
        Y = _gen(rng, xs, ftrue, Σfun)
        X = ColVecs(reshape(xs, 1, :))
        xt = collect(0.05:0.1:0.95)

        gpH = fit(
            GaussianProcess, X, ColVecs(Y); multi = ResidualPCA(), noise = Homoscedastic())
        @test all(isfinite, gpH.W)
        @test all(isfinite, gpH.λ_pc)
        Σ = cov(gpH(reshape(xt, 1, :)))
        @test all(isposdef(Symmetric(Σ[:, :, n] + 1e-12I)) for n in axes(Σ, 3))
    end
end
