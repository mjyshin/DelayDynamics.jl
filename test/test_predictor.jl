using DelayDynamics
using Distributions: Normal
using Random
using Statistics
using StatsBase
using Test

@testset "Predictor" begin
    Random.seed!(4)
    P, N = 2, 40
    Xm = randn(P, N)                         # M×N: features × samples (for direct GP calls)
    X = Matrix(Xm')                          # N×M: samples × features (for Predictor calls)
    y1 = sin.(Xm[1, :]) .+ 0.1randn(N)
    y2 = cos.(Xm[2, :]) .+ 0.1randn(N)

    m1 = fit(HomoscedasticGP, Xm, y1)
    m2 = fit(HomoscedasticGP, Xm, y2)

    @testset "constructors collapse to 2D" begin
        # Scalar → (1, 1)
        p0 = Predictor([m1])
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
        p = Predictor([m1, m2])                # (D=2, K=1)
        Xq = randn(P, 5)                       # P×N query matrix

        bfp = p(Xq)                            # BatchFinitePredictor
        μ  = mean(bfp)
        σ² = var(bfp)
        σ  = std(bfp)
        @test length(μ)  == 5 && length(μ[1])  == 2    # N points of dim D
        @test length(σ²) == 5 && length(σ²[1]) == 2
        @test length(σ)  == 5 && length(σ[1])  == 2
        @test Matrix(σ) ≈ sqrt.(Matrix(σ²))

        μ_jv, σ²_jv = mean_and_var(bfp)
        @test Matrix(μ_jv) ≈ Matrix(μ)
        @test Matrix(σ²_jv) ≈ Matrix(σ²)

        # Single-point query → FinitePredictor (K=1 → 1-point StateSpaceSet)
        fp = p(Xq[:, 1])
        μ_pt = mean(fp)
        @test length(μ_pt) == 1 && length(μ_pt[1]) == 2
        @test μ_pt[1] ≈ μ[1]
    end

    @testset "Normal constructor returns D × K matrix" begin
        p = Predictor([m1, m2])                # (D=2, K=1)
        Xq = randn(P, 3)
        fp = p(Xq[:, 1])                       # FinitePredictor (single point, K=1)
        Ns = Normal(fp)
        @test size(Ns) == (2, 1)              # D × K
        @test all(d -> d isa Normal, Ns)
    end

    @testset "fit(Predictor,: scalar and vector" begin
        # Scalar target → returns a (1, 1) Predictor
        m_scalar = Predictor(StateSpaceSet(X), y1; heteroscedastic = false, progress = false)
        @test m_scalar isa Predictor
        @test size(m_scalar) == (1, 1)

        m_scalar_het = Predictor(StateSpaceSet(X), y1; heteroscedastic = true, progress = false)
        @test m_scalar_het isa Predictor
        @test size(m_scalar_het) == (1, 1)

        # Matrix target (N×D) → returns Predictor of shape (D, 1)
        y = hcat(y1, y2)                       # N×D: 40×2
        p = Predictor(StateSpaceSet(X), StateSpaceSet(y); heteroscedastic = false, progress = false)
        @test p isa Predictor
        @test size(p) == (2, 1)
    end
end
