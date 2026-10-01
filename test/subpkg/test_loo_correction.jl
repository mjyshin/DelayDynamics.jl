# Tests for the leave-one-out residual correction shared by the noise fits.

using DelayDynamics
using DelayDynamics.HeteroscedasticGPs: _hat_diag, _loo_correct_residual   # private; imported for testing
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
    @testset "reduces noise-variance attenuation" begin
        # The raw in-sample residual R=(I-H)e of a signal GP fit to its own training data
        # systematically underestimates the true noise variance (H's diagonal "leaks" each
        # point's own target into its own posterior mean). The LOO correction
        # (_loo_correct_residual, using _hat_diag) should reduce that attenuation on
        # average. A single draw is too noisy to test directly — the corrected MSE lands
        # closer to σ²_true than the raw MSE on barely more than half of individual draws
        # — so this averages over many independent draws, where the systematic bias
        # reduction is clear.
        σ²_true = 0.25
        N = 25
        n_draws = 200
        f = x -> sin(2π * x)

        mse_raw = Vector{Float64}(undef, n_draws)
        mse_corr = Vector{Float64}(undef, n_draws)
        for i in 1:n_draws
            rng = MersenneTwister(i)
            xs = sort(rand(rng, N))
            y = f.(xs) .+ sqrt(σ²_true) .* randn(rng, N)
            X = ColVecs(reshape(xs, 1, :))

            gp = fit(AbstractHomoscedasticGP, X, y)
            μ̂ = mean(gp.ρ(X))
            R = y .- μ̂
            hat = _hat_diag(gp.ρ, gp.θ.ϵ^2)
            R_corr = vec(_loo_correct_residual(reshape(R, 1, :), reshape(hat, 1, :)))

            mse_raw[i] = mean(abs2, R)
            mse_corr[i] = mean(abs2, R_corr)
        end

        @test mean(mse_raw) < σ²_true   # sanity check: raw residual is attenuated, as expected
        @test abs(mean(mse_corr) - σ²_true) < abs(mean(mse_raw) - σ²_true)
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
            GaussianProcess, X, ColVecs(Y); corr = ResidualPCA(), noise = Homoscedastic())
        @test all(isfinite, gpH.W)
        @test all(isfinite, gpH.λ_pc)
        Σ = cov(gpH(reshape(xt, 1, :)))
        @test all(isposdef(Symmetric(Σ[:, :, n] + 1e-12I)) for n in axes(Σ, 3))
    end
end
