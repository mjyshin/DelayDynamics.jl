using DelayForecasts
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
        m = fit(HomoscedasticGP, X, y)
        @test m isa HomoscedasticGP
        @test m isa GPModel{Float64, P}
        @test eltype(m) == Float64
        @test DelayForecasts.HeteroscedasticGPs.indim(m) == P
    end

    @testset "JuliaGPs-style query surface: scalar vs batch" begin
        m = fit(HomoscedasticGP, X, y)
        x1 = X[:, 1]
        μ_scalar = mean(m, x1)
        σ²_scalar = var(m, x1)
        σ_scalar = std(m, x1)
        @test μ_scalar isa Real
        @test σ²_scalar isa Real
        @test σ_scalar ≈ sqrt(σ²_scalar)

        μ_batch = mean(m, X)
        σ²_batch = var(m, X)
        @test length(μ_batch) == n
        @test length(σ²_batch) == n
        @test μ_batch[1] ≈ μ_scalar
        @test σ²_batch[1] ≈ σ²_scalar

        μ_jb, σ²_jb = mean_and_var(m, X)
        @test μ_jb ≈ μ_batch
        @test σ²_jb ≈ σ²_batch

        μ_js, σ_js = mean_and_std(m, x1)
        @test μ_js ≈ μ_scalar
        @test σ_js ≈ σ_scalar
    end

    @testset "ImprovedMLHGP (Zhang & Ni 2020)" begin
        m = fit(ImprovedMLHGP, X, y; v=2)
        @test m isa ImprovedMLHGP
        @test m isa HeteroscedasticGP
        @test m isa GPModel{Float64, P}

        μ = mean(m, X)
        σ² = var(m, X)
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

    @testset "Distributions.Normal constructor" begin
        m = fit(HomoscedasticGP, X, y)
        d_scalar = Normal(m, X[:, 1])
        @test d_scalar isa Normal
        @test mean(d_scalar) ≈ mean(m, X[:, 1])
        @test std(d_scalar) ≈ std(m, X[:, 1])

        d_batch = Normal(m, X)
        @test length(d_batch) == n
        @test all(d -> d isa Normal, d_batch)
    end

    @testset "save_gp / load_gp round-trip" begin
        m  = fit(HomoscedasticGP, X, y)
        mh = fit(ImprovedMLHGP, X, y; v=2)

        Xq = randn(P, 8)
        μ_before  = mean(m, Xq)
        μh_before = mean(mh, Xq)
        σ_before  = std(m, Xq)
        σh_before = std(mh, Xq)

        path1 = tempname() * ".jld2"
        path2 = tempname() * ".jld2"
        save_gp(path1, m)
        save_gp(path2, mh)

        m2  = load_gp(path1)
        mh2 = load_gp(path2)
        @test m2 isa HomoscedasticGP
        @test mh2 isa ImprovedMLHGP

        @test mean(m2,  Xq) ≈ μ_before  atol=1e-10
        @test mean(mh2, Xq) ≈ μh_before atol=1e-10
        @test std(m2,   Xq) ≈ σ_before  atol=1e-10
        @test std(mh2,  Xq) ≈ σh_before atol=1e-10
    end
end
