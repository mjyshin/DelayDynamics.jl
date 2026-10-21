using DelayDynamics
using DelayDynamics: AbstractPredictiveGP
using Distributions: logpdf
using Random
using Test
using AbstractGPs: SEKernel, ColVecs, RowVecs, marginals
using Distributions: Normal
using DelimitedFiles: readdlm
using StatsBase: mean_and_var

@testset "HeteroscedasticGPs" begin
    Random.seed!(3)
    P, n = 2, 60
    X = randn(P, n)
    f(x) = sin(2.5 * x[1]) + 0.5 * x[2]
    noise_sd(x) = 0.1 + 0.4 * abs(x[1])
    y = [f(X[:, i]) + noise_sd(X[:, i]) * randn() for i in 1:n]

    # Shared fits, reused by the type, callable, raw-matrix and save/load testsets
    gp_h = fit(HomoscedasticGP, ColVecs(X), y)
    gp_i2 = fit(HeteroscedasticGP, ColVecs(X), y; noise = ImprovedMLHGP(v = 2))
    gp_m3 = fit(HeteroscedasticGP, ColVecs(X), y; noise = MLHGP(maxiter = 3))

    @testset "HomoscedasticGP: type, eltype, indim" begin
        gp = gp_h
        @test gp isa HomoscedasticGP
        @test gp isa AbstractPredictiveGP{Float64}
        @test eltype(gp) == Float64
        @test DelayDynamics.HeteroscedasticGPs.indim(gp) == P
    end

    @testset "Callable interface: batch (ColVecs → FiniteGP)" begin
        gp = gp_h
        Xq = randn(P, 15)

        fx = gp(ColVecs(Xq))
        μ = mean(fx)
        σ² = var(fx)
        @test μ isa Vector && length(μ) == 15
        @test σ² isa Vector && length(σ²) == 15
        @test all(>=(0), σ²)
        @test all(isfinite, μ)

        s = rand(MersenneTwister(1), fx)
        @test s isa Vector && length(s) == 15

        ms = marginals(fx)
        @test length(ms) == 15
        @test all(d -> d isa Normal, ms)

        # RowVecs also accepted (same underlying data, just different wrapping)
        fx_row = gp(RowVecs(Xq'))        # Xq' is n×P → RowVecs gives ColVecs semantics
        @test mean(fx_row) ≈ μ

        xq = Xq[:, 1]
        d = gp(xq)
        @test d isa Normal
        @test mean(d) isa Real
        @test mean(d) ≈ μ[1]
        @test var(d) ≈ σ²[1]
        @test rand(MersenneTwister(2), d) isa Real
    end

    @testset "ImprovedMLHGP (Zhang & Ni 2020)" begin
        gp = gp_i2
        @test gp isa HeteroscedasticGP
        @test gp.spec == ImprovedMLHGP(v = 2)
        @test gp isa AbstractPredictiveGP{Float64}

        Xq = randn(P, n)
        fx = gp(ColVecs(Xq))
        μ = mean(fx)
        σ² = var(fx)
        @test length(μ) == n
        @test length(σ²) == n
        @test all(>=(-1e-8), σ²)   # AbstractGPs posterior can return machine-ϵ negatives
        @test all(isfinite, μ)

        # Heteroscedastic noise should vary across queries with very different |x[1]|.
        idx_lo = findall(<(0.3), abs.(Xq[1, :]))
        idx_hi = findall(>(1.5), abs.(Xq[1, :]))
        if !isempty(idx_lo) && !isempty(idx_hi)
            @test mean(σ²[idx_hi]) > mean(σ²[idx_lo])
        end
    end

    @testset "MLHGP (Kersting et al. 2007)" begin
        gp = gp_m3
        @test gp isa HeteroscedasticGP
        @test gp.spec == MLHGP(maxiter = 3)
        @test gp isa AbstractPredictiveGP{Float64}

        Xq = randn(P, n)
        fx = gp(ColVecs(Xq))
        μ = mean(fx)
        σ² = var(fx)
        @test length(μ) == n
        @test length(σ²) == n
        @test all(>=(0), σ²)
        @test all(isfinite, μ)

        idx_lo = findall(<(0.3), abs.(Xq[1, :]))
        idx_hi = findall(>(1.5), abs.(Xq[1, :]))
        if !isempty(idx_lo) && !isempty(idx_hi)
            @test mean(σ²[idx_hi]) > mean(σ²[idx_lo])
        end
    end

    @testset "LOO residual correction (single-output MLHGP/ImprovedMLHGP)" begin
        # docs/src/coupled_noise.md §4: both single-output algorithms build noise targets
        # from in-sample residuals. MLHGP applies the LOO correction
        # unconditionally; ImprovedMLHGP studentizes by default (`loo_correct`).
        σ_true = 0.5
        f1(x) = sin(2π * x)

        @testset "MLHGP: recovered noise level is close to truth" begin
            # Averaged over many draws (a single draw is too noisy). The threshold is generous
            # next to the ~3% bias measured in coupled_noise.md §4, but fails if the κ(H)
            # log-target offset (about -18% without it) or the θ.ϵ/g̃² units fix (-50%+)
            # regresses.
            N = 25
            n_draws = 20
            ϵ_hat = Vector{Float64}(undef, n_draws)
            for i in 1:n_draws
                rng = MersenneTwister(i)
                xs = sort(rand(rng, N))
                y1 = f1.(xs) .+ σ_true .* randn(rng, N)
                gp = fit(HeteroscedasticGP, ColVecs(reshape(xs, 1, :)), y1;
                    noise = MLHGP(maxiter = 10))
                ϵv = gp.signal.θ.ϵ
                ϵ_hat[i] = ϵv isa AbstractVector ? mean(ϵv) : ϵv
            end
            @test abs(mean(ϵ_hat) - σ_true) / σ_true < 0.15
        end

        @testset "ImprovedMLHGP: loo_correct reduces bias under constant noise" begin
            # The benefit is in the average (systematic) bias across draws, not the
            # per-draw estimate, so this needs many draws.
            N = 30
            n_draws = 150
            bias_off = Vector{Float64}(undef, n_draws)
            bias_on = Vector{Float64}(undef, n_draws)
            for i in 1:n_draws
                rng = MersenneTwister(i)
                xs = sort(rand(rng, N))
                y1 = f1.(xs) .+ σ_true .* randn(rng, N)
                Xso = ColVecs(reshape(xs, 1, :))
                gp_off = fit(HeteroscedasticGP, Xso, y1; noise = ImprovedMLHGP(loo_correct = false))
                gp_on = fit(HeteroscedasticGP, Xso, y1; noise = ImprovedMLHGP(loo_correct = true))
                ϵoff = gp_off.signal.θ.ϵ
                ϵon = gp_on.signal.θ.ϵ
                bias_off[i] = (ϵoff isa AbstractVector ? mean(ϵoff) : ϵoff) - σ_true
                bias_on[i] = (ϵon isa AbstractVector ? mean(ϵon) : ϵon) - σ_true
            end
            @test abs(mean(bias_on)) < abs(mean(bias_off))
            # Default (no keyword) must match the explicit loo_correct=true path exactly.
            rng = MersenneTwister(1)
            xs = sort(rand(rng, N))
            y1 = f1.(xs) .+ σ_true .* randn(rng, N)
            Xso = ColVecs(reshape(xs, 1, :))
            gp_default = fit(HeteroscedasticGP, Xso, y1)
            gp_explicit_on = fit(HeteroscedasticGP, Xso, y1;
                noise = ImprovedMLHGP(v = 1, loo_correct = true))
            @test gp_default.signal.θ.ϵ == gp_explicit_on.signal.θ.ϵ
        end
    end

    @testset "default_g_tol: grows like √n, capped" begin
        HG = DelayDynamics.HeteroscedasticGPs
        @test HG.default_g_tol(600) ≈ 4.0e-5 * sqrt(600)
        @test HG.default_g_tol(4 * 600) ≈ 2 * HG.default_g_tol(600)
        @test HG.default_g_tol(10^6) == 1.0e-2
        # An explicit g_tol overrides the rule: a loose one stops the optimizer sooner
        g_loose = fit(HomoscedasticGP, ColVecs(X), y; g_tol = 1.0)
        @test g_loose.lml ≤ gp_h.lml + 1e-8
    end

    @testset "init_params: per-dimension lengthscales" begin
        # Starting at the fitted lengthscales gives the same optimum
        gp_l = fit(HomoscedasticGP, ColVecs(X), y; init_params = (l = gp_h.θ.l,))
        @test gp_l.lml ≈ gp_h.lml rtol = 1e-4
        @test_throws DimensionMismatch fit(HomoscedasticGP, ColVecs(X), y;
            init_params = (l = [1.0, 1.0, 1.0],))
    end

    @testset "fit targets, router, latent" begin
        HG = DelayDynamics.HeteroscedasticGPs
        @test_throws ArgumentError ImprovedMLHGP(v = 0)
        gp_iml = fit(HeteroscedasticGP, ColVecs(X), y)
        gp_ml = fit(HeteroscedasticGP, ColVecs(X), y; noise = MLHGP(maxiter = 3, refit = 1))
        @test gp_iml isa HeteroscedasticGP{Float64, P, ImprovedMLHGP}
        @test gp_ml isa HeteroscedasticGP{Float64, P, MLHGP}
        @test gp_ml.signal.θ.ϵ isa Vector && gp_ml.noise.θ.ϵ isa Real

        # The router fits the same model as the matching target
        @test HG._fit_gp(ColVecs(X), y; noise = Homoscedastic()).θ == gp_h.θ
        @test HG._fit_gp(ColVecs(X), y).signal.θ == gp_iml.signal.θ

        @test_throws ArgumentError fit(HeteroscedasticGP, ColVecs(X), y; noise = Homoscedastic())
        @test_throws TypeError fit(HeteroscedasticGP, ColVecs(X), y; noise = :unknown)
        @test_throws ArgumentError fit(HeteroscedasticGP, ColVecs(X), y;
            noise = MLHGP(refit = 0))

        Xq = ColVecs(randn(P, 4))
        @test latent(gp_h) === gp_h.ρ
        @test latent(gp_iml) === gp_iml.signal.ρ
        @test var(latent(gp_h)(Xq, 1e-12)) .+ gp_h.θ.ϵ^2 ≈ var(gp_h(Xq))
    end

    @testset "Raw-matrix warning" begin
        gp = @test_warn "AbstractMatrix" fit(HomoscedasticGP, X, y)
        @test gp isa HomoscedasticGP

        @test_warn "AbstractMatrix" gp_h(randn(P, 5))
    end

    @testset "save_gp / load_gp round-trip" begin
        gp, gp_i, gp_m = gp_h, gp_i2, gp_m3

        Xq = randn(P, 8)
        μ_before = mean(gp(ColVecs(Xq)))
        μi_before = mean(gp_i(ColVecs(Xq)))
        μm_before = mean(gp_m(ColVecs(Xq)))
        σ_before = sqrt.(var(gp(ColVecs(Xq))))
        σi_before = sqrt.(max.(0, var(gp_i(ColVecs(Xq)))))   # clamp machine-ϵ negatives
        σm_before = sqrt.(max.(0, var(gp_m(ColVecs(Xq)))))

        path1 = tempname() * ".jld2"
        path2 = tempname() * ".jld2"
        path3 = tempname() * ".jld2"
        save_gp(path1, gp)
        save_gp(path2, gp_i)
        save_gp(path3, gp_m)

        gp2 = load_gp(path1)
        gp_i2 = load_gp(path2)
        gp_m2 = load_gp(path3)
        @test gp2 isa HomoscedasticGP
        @test gp_i2 isa HeteroscedasticGP && gp_i2.spec == gp_i.spec
        @test gp_m2 isa HeteroscedasticGP && gp_m2.spec == gp_m.spec

        @test mean(gp2(ColVecs(Xq))) ≈ μ_before atol = 1.0e-10
        @test mean(gp_i2(ColVecs(Xq))) ≈ μi_before atol = 1.0e-10
        @test mean(gp_m2(ColVecs(Xq))) ≈ μm_before atol = 1.0e-10
        @test sqrt.(var(gp2(ColVecs(Xq)))) ≈ σ_before atol = 1.0e-10
        @test sqrt.(max.(0, var(gp_i2(ColVecs(Xq))))) ≈ σi_before atol = 1.0e-10
        @test sqrt.(max.(0, var(gp_m2(ColVecs(Xq))))) ≈ σm_before atol = 1.0e-10

        rm(path1)
        rm(path2)
        rm(path3)
    end

    @testset "load_gp reads format 1" begin
        # Fixture and reference predictions: see fixtures/README.md, `gp_v1_*`
        fixtures = joinpath(@__DIR__, "fixtures")
        gp = load_gp(joinpath(fixtures, "gp_v1_residual_pca.jld2"))
        @test gp isa ResidualPCAGP
        @test all(m -> m isa HeteroscedasticGP && m.spec == ImprovedMLHGP(l_min = 0), gp.base.models)  # format-1 files were fit without the noise bound
        Xq = readdlm(joinpath(fixtures, "gp_v1_residual_pca_xq.csv"), ',')
        ref = readdlm(joinpath(fixtures, "gp_v1_residual_pca_ref.csv"), ',')
        μ, σ² = mean_and_var(gp(Xq))
        @test maximum(abs, vec(μ) .- ref[1, :]) ≤ 1e-12
        @test maximum(abs, vec(σ²) .- ref[2, :]) ≤ 1e-12
    end
end

@testset "HeteroscedasticGPs: non-convergence warns" begin
    rng = MersenneTwister(5)
    X = randn(rng, 1, 40)
    y = sin.(2 .* vec(X)) .+ 0.1 .* randn(rng, 40)
    @test_logs (:warn, r"LBFGS.*without converging") match_mode=:any fit(
        HomoscedasticGP, ColVecs(X), y; iterations = 1)
    @test_logs (:warn, r"maxiter = 1 without converging") match_mode=:any fit(
        HeteroscedasticGP, ColVecs(X), y; noise = MLHGP(maxiter = 1, tol = 0.0))
end

@testset "ImprovedMLHGP noise-GP bound and noise minimum" begin
    HG = DelayDynamics.HeteroscedasticGPs
    @test ImprovedMLHGP().l_min == 0.5
    @test_throws ArgumentError ImprovedMLHGP(l_min = -0.1)
    @test_throws ArgumentError ImprovedMLHGP(l_min = Inf)
    rng0 = Xoshiro(1)
    X = randn(rng0, 2, 60)
    y = sin.(X[1, :]) .+ 0.3 .* X[2, :] .+ (0.05 .+ 0.2 .* abs.(X[1, :])) .* randn(rng0, 60)
    # Each noise-GP lengthscale respects the bound; l_min = 0 leaves it free
    gp_b = fit(HeteroscedasticGP, ColVecs(X), y)
    @test all(gp_b.noise.θ.l .≥ 0.5 .* HG._median_spacing(X) .- 1e-10)
    gp_0 = fit(HeteroscedasticGP, ColVecs(X), y; noise = ImprovedMLHGP(l_min = 0))
    @test gp_0.spec.l_min == 0
    @test HG._noise_l_floor(ImprovedMLHGP(l_min = 0), X) === nothing
    # Integer inputs (e.g. a time index) fit: the bound is computed in floating point
    t = reshape(collect(1:40), 1, :)
    gp_t = fit(HeteroscedasticGP, ColVecs(t), sin.(vec(t) ./ 6) .+ 0.1 .* randn(rng0, 40))
    @test all(gp_t.noise.θ.l .≥ 0.5 .* HG._median_spacing(t) .- 1e-10)
    # Default start = per-input std (equivalent to standardized inputs): rescaling an
    # input rescales its fitted lengthscale and leaves the predictions unchanged
    Xs = X .* [1000.0, 0.001]
    g1 = fit(HomoscedasticGP, ColVecs(X), y)
    g2 = fit(HomoscedasticGP, ColVecs(Xs), y)
    @test g2.θ.l ≈ g1.θ.l .* [1000.0, 0.001] rtol = 1e-3
    @test mean(g2(ColVecs(Xs[:, 1:5]))) ≈ mean(g1(ColVecs(X[:, 1:5]))) rtol = 1e-4
    # Williams (1996) benchmark, n = 400: tiny noise (sd ≥ 0.01) made the bare max(0, ·)
    # give ~zero predictive noise (test NLPD ≈ 1e6). The minimum keeps it finite.
    rng = Xoshiro(3)
    xw = π .* rand(rng, 1400)
    yw = sin.(2.5xw) .* sin.(1.5xw) .+
         (0.01 .+ 0.25(1 .- sin.(2.5xw)) .^ 2) .* randn(rng, 1400)
    gw = fit(HeteroscedasticGP, reshape(xw[1:400], 1, :) |> ColVecs, yw[1:400];
        kernel = Matern52Kernel())
    μw, vw = mean_and_var(gw(ColVecs(reshape(xw[401:end], 1, :))))
    @test -mean(logpdf.(Normal.(μw, sqrt.(vw)), yw[401:end])) < 10
    lvl = gw.noise.θ.m * HG.correction_factor(1)
    @test minimum(HG._noise_var(gw, ColVecs(reshape(xw[401:end], 1, :)))) ≥
          (HG.default_noise_sd_min * lvl)^2 * (1 - 1e-8)
    # Saved specs keep l_min; files without it load with l_min = 0
    @test HG._spec_from_params(HG._spec_params(ImprovedMLHGP(l_min = 0.3))).l_min == 0.3
    @test HG._spec_from_params((kind = :improved_mlhgp, v = 1, loo_correct = true)).l_min ==
          0
end
