using DelayDynamics
using Distributions: Normal
using Random
using Statistics
using StatsBase
using Test

@testset "Predictor" begin
    Random.seed!(4)
    P, n = 2, 40
    Xm = randn(P, n)                         # M×N: features × samples (for direct GP calls)
    X = Matrix(Xm')                          # N×M: samples × features (for Predictor calls)
    y1 = sin.(Xm[1, :]) .+ 0.1randn(n)
    y2 = cos.(Xm[2, :]) .+ 0.1randn(n)

    m1 = fit(HomoscedasticGP, Xm, y1)
    m2 = fit(HomoscedasticGP, Xm, y2)

    @testset "constructors collapse to 2D" begin
        # Scalar → (1, 1)
        p0 = Predictor(m1)
        @test size(p0) == (1, 1)

        # Vector → (D, 1)
        p1 = Predictor([m1, m2])
        @test size(p1) == (2, 1)
        @test indim(p1) == P
        @test outdim(p1) == 2

        # Matrix (D × K)
        models_mat = [m1 m1; m2 m2]            # (2 × 2)
        p2 = Predictor(models_mat)
        @test size(p2) == (2, 2)
        @test indim(p2) == P
        @test outdim(p2) == 2
    end

    @testset "Vector of Predictors → horizontal concatenation" begin
        p1 = Predictor([m1, m2])               # (2, 1)
        p2 = Predictor([m1, m2])               # (2, 1)
        pc = Predictor([p1, p2])
        @test size(pc) == (2, 2)
    end

    @testset "Statistics surface: shapes" begin
        p = Predictor([m1, m2])                # (2 × 1)
        Xq = randn(P, 5)                       # M×N format for direct GP queries

        μ = mean(p, Xq)
        σ² = var(p, Xq)
        σ = std(p, Xq)
        @test size(μ) == (2, 5)
        @test size(σ²) == (2, 5)
        @test size(σ) == (2, 5)
        @test σ ≈ sqrt.(σ²)

        μ_jv, σ²_jv = mean_and_var(p, Xq)
        @test μ_jv ≈ μ
        @test σ²_jv ≈ σ²

        # Single-point query
        μ_pt = mean(p, Xq[:, 1])
        @test size(μ_pt) == (2,)
        @test μ_pt ≈ μ[:, 1]
    end

    @testset "Normal constructor produces D × K matrix" begin
        p = Predictor([m1, m2])
        Xq = randn(P, 3)                       # M×N format for direct GP queries
        D = Normal(p, Xq)
        @test size(D) == (2, 3)
        @test all(d -> d isa Normal, D)
    end

    @testset "fit(Predictor,: scalar and vector" begin
        # Scalar target → returns a GaussianProcess (not wrapped)
        m_scalar = Predictor(X, y1; heteroscedastic = false, progress = false)
        @test m_scalar isa HomoscedasticGP

        m_scalar_het = Predictor(X, y1; heteroscedastic = true, progress = false)
        @test m_scalar_het isa ImprovedMLHGP

        # Matrix target (N×M) → returns Predictor of shape (D, 1)
        Y = hcat(y1, y2)                       # N×M: n × 2
        p = Predictor(X, Y; heteroscedastic = false, progress = false)
        @test p isa Predictor
        @test size(p) == (2, 1)
    end
end
