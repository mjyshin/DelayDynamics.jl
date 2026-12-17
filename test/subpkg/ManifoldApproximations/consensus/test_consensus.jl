using DelayDynamics.ManifoldApproximations
using DelayDynamics.ManifoldApproximations: fit, predict
using LinearAlgebra
using Random
using Statistics
using Test

@testset "Consensus(PaCMAP)" begin
    Random.seed!(21)
    n_vars, n = 4, 120
    X = randn(n_vars, n)
    m = PaCMAP(; n_neighbors = 8)

    @testset "fit, size, eltype" begin
        model = fit(Consensus(m, 3), X; rng = Xoshiro(1))
        @test model isa ManifoldApproximation{Float64}
        @test model.method isa Consensus
        @test size(model) == (n_vars, 2)
        @test length(model.stability) == n
        @test length(model.diagnostics) == 3
        @test sprint(show, model) isa String
    end

    @testset "n_embeddings=1 ≡ plain fit with the same rng" begin
        model_raw = fit(m, X; rng = Xoshiro(42))
        model = fit(Consensus(m, 1), X; rng = Xoshiro(42))
        @test model.Y == model_raw.Y
        @test all(iszero, model.stability)
    end

    @testset "predict on training data, natural scale, deterministic" begin
        model = fit(Consensus(m, 3), X; rng = Xoshiro(7))
        Z = predict(model, X)
        @test size(Z) == (2, n)
        @test all(isfinite, Z)
        # PaCMAP's predict has no SGD noise, so repeated calls are bit-identical.
        @test Z == predict(model, X)
        @test predict(model, X[:, 1]) == Z[:, 1]
        @test_throws DimensionMismatch predict(model, X[1:3, :])
    end

    @testset "n_embeddings=3 preserves scale, stability well-formed" begin
        model = fit(Consensus(m, 3), X; rng = Xoshiro(11))
        @test size(model.Y) == (2, n)
        @test all(s -> 0.01 < s < 100, std(model.Y, dims = 2))
        @test all(>=(0), model.stability)
        @test all(isfinite, model.stability)
    end

    @testset "same rng, same result; threads do not change it" begin
        serial = fit(Consensus(m, 3), X; rng = Xoshiro(5))
        again = fit(Consensus(m, 3), X; rng = Xoshiro(5))
        threaded = fit(Consensus(m, 3; threaded = true), X; rng = Xoshiro(5))
        @test serial.Y == again.Y
        @test serial.Y == threaded.Y
        @test serial.stability == threaded.stability
    end

    @testset "statistic" begin
        model = fit(Consensus(m, 3; statistic = ArithmeticMean()), X; rng = Xoshiro(3))
        @test model.method.statistic isa ArithmeticMean
        @test all(isfinite, model.Y)
    end

    @testset "consensus keywords on fit" begin
        c = fit(Consensus(m, 3), X; rng = Xoshiro(4))
        k = fit(m, X; n_embeddings = 3, rng = Xoshiro(4))
        t = fit(PaCMAP, X; n_neighbors = 8, n_embeddings = 3, rng = Xoshiro(4))
        @test c.Y == k.Y == t.Y
        @test k.method isa Consensus
        @test fit(m, X; n_embeddings = 1, rng = Xoshiro(4)).method isa PaCMAP
        solo = fit(m, X; rng = Xoshiro(4))
        @test_throws ArgumentError fit(
            m, X; n_embeddings = 3, pairs = solo.diagnostics[1].pairs)
    end

    @testset "constructor checks" begin
        @test_throws ArgumentError Consensus(m, 0)
        @test_throws ArgumentError Consensus(Consensus(m, 2), 2)
    end

    @testset "n_embeddings>1 on clustered data" begin
        # PaCMAP's PCAInit starts every member from the same layout, so the
        # `_ten_berge_scale` transient guard (see procrustes.jl) should not fire here.
        Random.seed!(9)
        centers = [20.0 .* randn(4) for _ in 1:5]
        Xc = hcat([centers[((i - 1) % 5) + 1] .+ randn(4) for i in 1:200]...)
        model = fit(Consensus(m, 3), Xc; rng = Xoshiro(9))
        @test size(model.Y) == (2, 200)
        @test all(isfinite, model.Y)
        @test all(isfinite, model.stability)
    end

    @testset "members share one graph and differ in their random pairs" begin
        model = fit(Consensus(m, 3), X; rng = Xoshiro(17))
        solo = fit(m, X; rng = Xoshiro(17))
        @test model.prepared.neighbors == solo.prepared.neighbors
        @test model.prepared.σ == solo.prepared.σ
        mns = [d.pairs.mn for d in model.diagnostics]
        @test !(mns[1] == mns[2] == mns[3])
        @test all(d -> d.pairs.neighbors === model.prepared.neighbors, model.diagnostics)
    end

    @testset "consensus fields are not fit keywords of a Consensus" begin
        @test_throws ArgumentError fit(Consensus(m, 3), X; n_embeddings = 5)
        @test_throws ArgumentError fit(Consensus(m, 3), X; statistic = ArithmeticMean())
    end

    @testset "deprecated names" begin
        @test ManifoldApproximations.AbstractConsensus === AbstractConsensusStatistic
        @test ManifoldApproximations.AbstractPaCMAPInit === AbstractInit
    end

    @testset "an unknown keyword is an error, not dropped" begin
        @test_throws MethodError fit(Consensus(m, 3), X; bogus_kwarg = 1)
    end
end
