using DelayDynamics
using Random
using Test
using AbstractGPs: SEKernel, ColVecs, RowVecs, marginals
using Distributions: Normal

@testset "HeteroscedasticGPs" begin
    Random.seed!(3)
    P, n = 2, 60
    X = randn(P, n)
    f(x) = sin(2.5 * x[1]) + 0.5 * x[2]
    noise_sd(x) = 0.1 + 0.4 * abs(x[1])
    y = [f(X[:, i]) + noise_sd(X[:, i]) * randn() for i in 1:n]

    # Shared fits, reused by the type, callable, raw-matrix and save/load testsets
    gp_h = fit(AbstractHomoscedasticGP, ColVecs(X), y)
    gp_i2 = fit(AbstractImprovedMLHGP, ColVecs(X), y; v = 2)
    gp_m3 = fit(AbstractMLHGP, ColVecs(X), y; max_iter = 3)

    @testset "AbstractHomoscedasticGP: type, eltype, indim" begin
        gp = gp_h
        @test gp isa AbstractHomoscedasticGP
        @test gp isa GaussianProcess{Float64}
        @test eltype(gp) == Float64
        @test DelayDynamics.HeteroscedasticGPs.indim(gp) == P
    end

    @testset "Callable interface: batch (ColVecs → FiniteGP)" begin
        gp = gp_h
        Xq = randn(P, 15)

        # Batch via ColVecs → FiniteGP
        fx = gp(ColVecs(Xq))
        μ = mean(fx)
        σ² = var(fx)
        @test μ isa Vector && length(μ) == 15
        @test σ² isa Vector && length(σ²) == 15
        @test all(>=(0), σ²)
        @test all(isfinite, μ)

        # rand produces a length-15 sample vector
        s = rand(MersenneTwister(1), fx)
        @test s isa Vector && length(s) == 15

        # marginals → Vector{Normal}
        ms = marginals(fx)
        @test length(ms) == 15
        @test all(d -> d isa Normal, ms)

        # RowVecs also accepted (same underlying data, just different wrapping)
        fx_row = gp(RowVecs(Xq'))        # Xq' is n×P → RowVecs gives ColVecs semantics
        @test mean(fx_row) ≈ μ

        # Single point → Normal
        xq = Xq[:, 1]
        d = gp(xq)
        @test d isa Normal
        @test mean(d) isa Real
        @test mean(d) ≈ μ[1]
        @test var(d) ≈ σ²[1]
        @test rand(MersenneTwister(2), d) isa Real
    end

    @testset "AbstractImprovedMLHGP (Zhang & Ni 2020)" begin
        gp = gp_i2
        @test gp isa AbstractImprovedMLHGP
        @test gp isa AbstractHeteroscedasticGP
        @test gp isa GaussianProcess{Float64}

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

    @testset "AbstractMLHGP (Kersting et al. 2007)" begin
        gp = gp_m3
        @test gp isa AbstractMLHGP
        @test gp isa AbstractHeteroscedasticGP
        @test gp isa GaussianProcess{Float64}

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
        # from in-sample residuals. AbstractMLHGP applies the LOO correction
        # unconditionally; AbstractImprovedMLHGP studentizes by default (`loo_correct`).
        σ_true = 0.5
        f1(x) = sin(2π * x)

        @testset "AbstractMLHGP: recovered noise level is close to truth" begin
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
                gp = fit(AbstractMLHGP, ColVecs(reshape(xs, 1, :)), y1; max_iter = 10)
                ϵv = gp.signal.θ.ϵ
                ϵ_hat[i] = ϵv isa AbstractVector ? mean(ϵv) : ϵv
            end
            @test abs(mean(ϵ_hat) - σ_true) / σ_true < 0.15
        end

        @testset "AbstractImprovedMLHGP: loo_correct reduces bias under constant noise" begin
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
                gp_off = fit(AbstractImprovedMLHGP, Xso, y1; v = 1, loo_correct = false)
                gp_on = fit(AbstractImprovedMLHGP, Xso, y1; v = 1, loo_correct = true)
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
            gp_default = fit(AbstractImprovedMLHGP, Xso, y1; v = 1)
            gp_explicit_on = fit(AbstractImprovedMLHGP, Xso, y1; v = 1, loo_correct = true)
            @test gp_default.signal.θ.ϵ == gp_explicit_on.signal.θ.ϵ
        end

        @testset "spec plumbing: ImprovedMLHGP(loo_correct=...) reaches fit(GaussianProcess)" begin
            rng = MersenneTwister(1)
            xs = sort(rand(rng, 25))
            y1 = f1.(xs) .+ σ_true .* randn(rng, 25)
            Xso = ColVecs(reshape(xs, 1, :))
            gp_off = fit(GaussianProcess, Xso, y1; noise = ImprovedMLHGP(loo_correct = false))
            gp_on = fit(GaussianProcess, Xso, y1; noise = ImprovedMLHGP(loo_correct = true))
            @test gp_off.signal.θ.ϵ != gp_on.signal.θ.ϵ
        end
    end

    @testset "default_g_tol: grows like √n, capped" begin
        HG = DelayDynamics.HeteroscedasticGPs
        @test HG.default_g_tol(600) ≈ 4.0e-5 * sqrt(600)
        @test HG.default_g_tol(4 * 600) ≈ 2 * HG.default_g_tol(600)
        @test HG.default_g_tol(10^6) == 1.0e-2
        # An explicit g_tol overrides the rule: a loose one stops the optimizer sooner
        g_loose = fit(AbstractHomoscedasticGP, ColVecs(X), y; g_tol = 1.0)
        @test g_loose.lml ≤ gp_h.lml + 1e-8
    end

    @testset "init_params: per-dimension lengthscales" begin
        # Starting at the fitted lengthscales gives the same optimum
        gp_l = fit(AbstractHomoscedasticGP, ColVecs(X), y; init_params = (l = gp_h.θ.l,))
        @test gp_l.lml ≈ gp_h.lml rtol = 1e-4
        @test_throws DimensionMismatch fit(AbstractHomoscedasticGP, ColVecs(X), y;
            init_params = (l = [1.0, 1.0, 1.0],))
    end

    @testset "fit(GaussianProcess) dispatcher" begin
        @test Heteroscedastic() === ImprovedMLHGP()
        gp_iml = fit(GaussianProcess, ColVecs(X), y; noise = ImprovedMLHGP())
        gp_ml = fit(GaussianProcess, ColVecs(X), y; noise = MLHGP(max_iter = 3, refit = 1))
        gp_hom = fit(GaussianProcess, ColVecs(X), y; noise = Homoscedastic())

        @test gp_iml isa AbstractImprovedMLHGP
        @test gp_ml isa AbstractMLHGP
        @test gp_hom isa AbstractHomoscedasticGP

        @test_throws TypeError fit(GaussianProcess, ColVecs(X), y; noise = :unknown)
        @test_throws ArgumentError fit(AbstractMLHGP, ColVecs(X), y; refit = 0)
    end

    @testset "Raw-matrix warning" begin
        # fit with raw matrix emits a warning
        gp = @test_warn "AbstractMatrix" fit(AbstractHomoscedasticGP, X, y)
        @test gp isa AbstractHomoscedasticGP

        # callable with raw matrix emits a warning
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
        @test gp2 isa AbstractHomoscedasticGP
        @test gp_i2 isa AbstractImprovedMLHGP
        @test gp_m2 isa AbstractMLHGP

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
end

@testset "HeteroscedasticGPs: non-convergence warns" begin
    rng = MersenneTwister(5)
    X = randn(rng, 1, 40)
    y = sin.(2 .* vec(X)) .+ 0.1 .* randn(rng, 40)
    @test_logs (:warn, r"LBFGS.*without converging") match_mode=:any fit(
        AbstractHomoscedasticGP, ColVecs(X), y; iterations = 1)
    @test_logs (:warn, r"max_iter = 1 without converging") match_mode=:any fit(
        AbstractMLHGP, ColVecs(X), y; max_iter = 1, tol = 0.0)
end
