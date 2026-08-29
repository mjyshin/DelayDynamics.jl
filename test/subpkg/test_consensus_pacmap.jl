using DelayDynamics
using LinearAlgebra
using Random
using Statistics
using Test

@testset "ConsensusPaCMAP" begin
    Random.seed!(21)
    n_vars, n = 4, 120
    X = randn(n_vars, n)

    @testset "fit / indim / outdim / eltype" begin
        c = fit(ConsensusPaCMAP, X, 2; n_neighbors = 8)
        @test c isa ConsensusPaCMAP
        @test indim(c) == n_vars
        @test outdim(c) == 2
        @test eltype(c) <: AbstractFloat
        @test length(c.stability) == n
    end

    @testset "n_consensus=1 ≡ plain PaCMAP fit" begin
        Random.seed!(42)
        m_raw = fit(PaCMAP, X, 2; n_neighbors = 8)

        Random.seed!(42)
        c = fit(ConsensusPaCMAP, X, 2; n_neighbors = 8, n_consensus = 1)

        # Fast path preserves the underlying PaCMAP fit byte-for-byte.
        @test c.base.Y == m_raw.Y
        @test all(iszero, c.stability)
    end

    @testset "predict on training data, natural scale, deterministic" begin
        Random.seed!(7)
        c = fit(ConsensusPaCMAP, X, 2; n_neighbors = 8)
        Z = predict(c, X)
        @test size(Z) == (2, n)
        @test all(isfinite, Z)

        # Unlike ConsensusUMAP's predict, PaCMAPs.predict has no per-call SGD noise to
        # median away — repeated calls on the same input must be bit-identical.
        Z2 = predict(c, X)
        @test Z == Z2
    end

    @testset "n_consensus=3 preserves scale, stability well-formed" begin
        Random.seed!(11)
        c3 = fit(ConsensusPaCMAP, X, 2; n_neighbors = 8, n_consensus = 3)
        @test size(c3.base.Y) == (2, n)
        @test all(s -> 0.01 < s < 100, std(c3.base.Y, dims = 2))
        @test all(>=(0), c3.stability)
        @test all(isfinite, c3.stability)
    end

    @testset "n_consensus>1 diversity: independent fits actually differ" begin
        # With PCAInit (deterministic) and no MN/FP resampling, the ensemble would collapse
        # to n_consensus identical copies (a meaningless "consensus") if fresh randomness
        # weren't actually reaching each fit's pair sampling — regression guard for that.
        Random.seed!(15)
        models = [fit(PaCMAP, X, 2; n_neighbors = 8) for _ in 1:3]
        @test !(models[1].pairs.mn == models[2].pairs.mn == models[3].pairs.mn)
    end

    @testset "random_state + n_consensus>1 throws" begin
        @test_throws ArgumentError fit(
            ConsensusPaCMAP, X, 2; n_neighbors = 8, n_consensus = 3, random_state = 20260525)
        # Single-fit fast path is unaffected — random_state alone is fine there.
        c = fit(ConsensusPaCMAP, X, 2; n_neighbors = 8, n_consensus = 1, random_state = 1)
        @test c isa ConsensusPaCMAP
    end

    @testset "n_consensus must be ≥ 1" begin
        @test_throws ArgumentError fit(ConsensusPaCMAP, X, 2; n_consensus = 0)
    end
end
