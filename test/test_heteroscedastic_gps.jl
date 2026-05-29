using DelayDynamics
using Random
using Statistics
using StatsBase
using Test
using AbstractGPs: SEKernel
using Distributions: Normal

@testset "HeteroscedasticGPs" begin
    Random.seed!(3)
    P, n = 2, 60
    X = randn(P, n)
    f(x) = sin(2.5 * x[1]) + 0.5 * x[2]
    noise_sd(x) = 0.1 + 0.4 * abs(x[1])
    y = [f(X[:, i]) + noise_sd(X[:, i]) * randn() for i ∈ 1:n]

    @testset "HomoscedasticGP: type, eltype, indim" begin
        gp = fit(HomoscedasticGP, X, y)
        @test gp isa HomoscedasticGP
        @test gp isa GaussianProcess{Float64, P}
        @test eltype(gp) == Float64
        @test DelayDynamics.HeteroscedasticGPs.indim(gp) == P
    end

    @testset "JuliaGPs-style query surface: scalar vs batch" begin
        gp = fit(HomoscedasticGP, X, y)
        x1 = X[:, 1]
        μ_scalar = mean(gp, x1)
        σ²_scalar = var(gp, x1)
        σ_scalar = std(gp, x1)
        @test μ_scalar isa Real
        @test σ²_scalar isa Real
        @test σ_scalar ≈ sqrt(σ²_scalar)

        μ_batch = mean(gp, X)
        σ²_batch = var(gp, X)
        @test length(μ_batch) == n
        @test length(σ²_batch) == n
        @test μ_batch[1] ≈ μ_scalar
        @test σ²_batch[1] ≈ σ²_scalar

        μ_jb, σ²_jb = mean_and_var(gp, X)
        @test μ_jb ≈ μ_batch
        @test σ²_jb ≈ σ²_batch

        μ_js, σ_js = mean_and_std(gp, x1)
        @test μ_js ≈ μ_scalar
        @test σ_js ≈ σ_scalar
    end

    @testset "ImprovedMLHGP (Zhang & Ni 2020)" begin
        gp = fit(ImprovedMLHGP, X, y; v=2)
        @test gp isa ImprovedMLHGP
        @test gp isa HeteroscedasticGP
        @test gp isa GaussianProcess{Float64, P}

        μ = mean(gp, X)
        σ² = var(gp, X)
        @test length(μ) == n
        @test length(σ²) == n
        @test all(>=(0), σ²)
        @test all(isfinite, μ)

        # Heteroscedastic noise should vary across queries with very different |x[1]|.
        idx_lo = findall(<(0.3), abs.(X[1, :]))
        idx_hi = findall(>(1.5), abs.(X[1, :]))
        if !isempty(idx_lo) && !isempty(idx_hi)
            @test mean(σ²[idx_hi]) > mean(σ²[idx_lo])
        end
    end

    @testset "MLHGP (Kersting et al. 2007)" begin
        gp = fit(MLHGP, X, y; max_iter=5)
        @test gp isa MLHGP
        @test gp isa HeteroscedasticGP
        @test gp isa GaussianProcess{Float64, P}

        μ = mean(gp, X)
        σ² = var(gp, X)
        @test length(μ) == n
        @test length(σ²) == n
        @test all(>=(0), σ²)
        @test all(isfinite, μ)

        # Heteroscedastic noise should vary across queries with very different |x[1]|.
        idx_lo = findall(<(0.3), abs.(X[1, :]))
        idx_hi = findall(>(1.5), abs.(X[1, :]))
        if !isempty(idx_lo) && !isempty(idx_hi)
            @test mean(σ²[idx_hi]) > mean(σ²[idx_lo])
        end
    end

    @testset "fit(GaussianProcess) dispatcher" begin
        gp_het  = fit(GaussianProcess, X, y; method=:heteroscedastic)
        gp_iml  = fit(GaussianProcess, X, y; method=:imlhgp)
        gp_ml   = fit(GaussianProcess, X, y; method=:mlhgp, max_iter=3)
        gp_hom  = fit(GaussianProcess, X, y; method=:homoscedastic)

        @test gp_het isa ImprovedMLHGP    # default het = imlhgp
        @test gp_iml isa ImprovedMLHGP
        @test gp_ml  isa MLHGP
        @test gp_hom isa HomoscedasticGP

        @test_throws ArgumentError fit(GaussianProcess, X, y; method=:unknown)
    end

    @testset "Distributions.Normal constructor" begin
        gp = fit(HomoscedasticGP, X, y)
        d_scalar = Normal(gp, X[:, 1])
        @test d_scalar isa Normal
        @test mean(d_scalar) ≈ mean(gp, X[:, 1])
        @test std(d_scalar) ≈ std(gp, X[:, 1])

        d_batch = Normal(gp, X)
        @test length(d_batch) == n
        @test all(d -> d isa Normal, d_batch)
    end

    @testset "save_gp / load_gp round-trip" begin
        gp   = fit(HomoscedasticGP, X, y)
        gp_i = fit(ImprovedMLHGP, X, y; v=2)
        gp_m = fit(MLHGP, X, y; max_iter=3)

        Xq = randn(P, 8)
        μ_before   = mean(gp,   Xq)
        μi_before  = mean(gp_i, Xq)
        μm_before  = mean(gp_m, Xq)
        σ_before   = std(gp,   Xq)
        σi_before  = std(gp_i, Xq)
        σm_before  = std(gp_m, Xq)

        path1 = tempname() * ".jld2"
        path2 = tempname() * ".jld2"
        path3 = tempname() * ".jld2"
        save_gp(path1, gp)
        save_gp(path2, gp_i)
        save_gp(path3, gp_m)

        gp2   = load_gp(path1)
        gp_i2 = load_gp(path2)
        gp_m2 = load_gp(path3)
        @test gp2   isa HomoscedasticGP
        @test gp_i2 isa ImprovedMLHGP
        @test gp_m2 isa MLHGP

        @test mean(gp2,   Xq) ≈ μ_before  atol=1e-10
        @test mean(gp_i2, Xq) ≈ μi_before atol=1e-10
        @test mean(gp_m2, Xq) ≈ μm_before atol=1e-10
        @test std(gp2,    Xq) ≈ σ_before  atol=1e-10
        @test std(gp_i2,  Xq) ≈ σi_before atol=1e-10
        @test std(gp_m2,  Xq) ≈ σm_before atol=1e-10
    end
end
