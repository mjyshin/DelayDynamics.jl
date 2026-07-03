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

    @testset "AbstractHomoscedasticGP: type, eltype, indim" begin
        gp = fit(AbstractHomoscedasticGP, ColVecs(X), y)
        @test gp isa AbstractHomoscedasticGP
        @test gp isa GaussianProcess{Float64}
        @test eltype(gp) == Float64
        @test DelayDynamics.HeteroscedasticGPs.indim(gp) == P
    end

    @testset "Callable interface: batch (ColVecs → FiniteGP)" begin
        gp = fit(AbstractHomoscedasticGP, ColVecs(X), y)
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
        gp = fit(AbstractImprovedMLHGP, ColVecs(X), y; v = 2)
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
        gp = fit(AbstractMLHGP, ColVecs(X), y; max_iter = 5)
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

    @testset "fit(GaussianProcess) dispatcher" begin
        gp_het = fit(GaussianProcess, ColVecs(X), y; noise = Heteroscedastic())
        gp_iml = fit(GaussianProcess, ColVecs(X), y; noise = ImprovedMLHGP())
        gp_ml = fit(GaussianProcess, ColVecs(X), y; noise = MLHGP(max_iter = 3))
        gp_hom = fit(GaussianProcess, ColVecs(X), y; noise = Homoscedastic())

        @test gp_het isa AbstractImprovedMLHGP
        @test gp_iml isa AbstractImprovedMLHGP
        @test gp_ml isa AbstractMLHGP
        @test gp_hom isa AbstractHomoscedasticGP

        @test_throws TypeError fit(GaussianProcess, ColVecs(X), y; noise = :unknown)
    end

    @testset "Raw-matrix warning" begin
        # fit with raw matrix emits a warning
        gp = @test_warn "AbstractMatrix" fit(AbstractHomoscedasticGP, X, y)
        @test gp isa AbstractHomoscedasticGP

        # callable with raw matrix emits a warning
        gp2 = fit(AbstractHomoscedasticGP, ColVecs(X), y)
        @test_warn "AbstractMatrix" gp2(randn(P, 5))
    end

    @testset "save_gp / load_gp round-trip" begin
        gp = fit(AbstractHomoscedasticGP, ColVecs(X), y)
        gp_i = fit(AbstractImprovedMLHGP, ColVecs(X), y; v = 2)
        gp_m = fit(AbstractMLHGP, ColVecs(X), y; max_iter = 3)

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

        @test mean(gp2(ColVecs(Xq))) ≈ μ_before  atol = 1.0e-10
        @test mean(gp_i2(ColVecs(Xq))) ≈ μi_before atol = 1.0e-10
        @test mean(gp_m2(ColVecs(Xq))) ≈ μm_before atol = 1.0e-10
        @test sqrt.(var(gp2(ColVecs(Xq)))) ≈ σ_before  atol = 1.0e-10
        @test sqrt.(max.(0, var(gp_i2(ColVecs(Xq))))) ≈ σi_before atol = 1.0e-10
        @test sqrt.(max.(0, var(gp_m2(ColVecs(Xq))))) ≈ σm_before atol = 1.0e-10

        rm(path1)
        rm(path2)
        rm(path3)
    end
end
