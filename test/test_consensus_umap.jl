using DelayDynamics
using DelayDynamics.ConsensusUMAPs: spatial_median    # private utility; imported explicitly for testing
using LinearAlgebra
using Random
using Statistics
using Test
using UMAP

@testset "ConsensusUMAP" begin
    Random.seed!(2)
    n_vars, n = 4, 120
    X = randn(n_vars, n)

    @testset "fit / indim / outdim / eltype" begin
        c = fit(ConsensusUMAP, X, 2)
        @test c isa ConsensusUMAP
        @test indim(c)  == n_vars
        @test outdim(c) == 2
        @test eltype(c) <: AbstractFloat
        @test length(c.stability) == n
    end

    @testset "n_consensus=1, n_median=1 ≡ plain UMAP.fit" begin
        Random.seed!(42)
        u_raw = UMAP.fit(X, 2)
        emb_raw = reduce(hcat, u_raw.embedding)

        Random.seed!(42)
        c = fit(ConsensusUMAP, X, 2; n_consensus=1, n_median=1)
        emb_c = reduce(hcat, c.base.embedding)

        # Fast path preserves the underlying UMAP.fit embedding byte-for-byte.
        @test emb_c == emb_raw
        @test all(iszero, c.stability)
    end

    @testset "predict on training data, natural scale" begin
        Random.seed!(7)
        c = fit(ConsensusUMAP, X, 2; n_consensus=1, n_median=1)
        Z = predict(c, X)
        @test size(Z) == (2, n)
        # UMAP natural per-axis spread should be O(1) — at least not collapsed.
        @test all(s -> 0.1 < s < 100, std(Z, dims=2))
    end

    @testset "transform alias" begin
        Random.seed!(7)
        c = fit(ConsensusUMAP, X, 2; n_consensus=1, n_median=1)
        # Both calls must use the same seed — UMAP.transform is stochastic.
        Random.seed!(0); Z_t = transform(c, X)
        Random.seed!(0); Z_p = predict(c, X)
        @test Z_t == Z_p
        @test size(Z_t) == (2, n)
    end

    @testset "n_consensus=3, n_median=2 preserves scale" begin
        Random.seed!(11)
        c3 = fit(ConsensusUMAP, X, 2; n_consensus=3, n_median=2)
        emb_c3 = reduce(hcat, c3.base.embedding)
        @test size(emb_c3) == (2, n)
        @test all(s -> 0.5 < s < 20, std(emb_c3, dims=2))
        # Stability is the geomean-scaled per-point RMS — must be non-negative and finite.
        @test all(>=(0), c3.stability)
        @test all(isfinite, c3.stability)
    end

    @testset "spatial_median is rotation-equivariant of L1" begin
        # The spatial median of 5 copies of the same point is that point itself.
        v = [randn(3) for _ ∈ 1:5]
        same_point = [v[1] for _ ∈ 1:5]
        @test spatial_median(same_point) ≈ v[1]

        # Single outlier shouldn't pull the median much (breakdown 0.5).
        pts = [zeros(3) for _ ∈ 1:9]
        push!(pts, fill(1000.0, 3))
        @test norm(spatial_median(pts)) < 1.0
    end
end
