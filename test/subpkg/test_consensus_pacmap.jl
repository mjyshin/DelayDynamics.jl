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
        model = fit(ConsensusPaCMAP, X, 2; n_neighbors = 8)
        @test model isa ConsensusPaCMAP
        @test indim(model) == n_vars
        @test outdim(model) == 2
        @test eltype(model) <: AbstractFloat
        @test length(model.stability) == n
    end

    @testset "n_embeddings=1 ≡ plain PaCMAP fit" begin
        Random.seed!(42)
        model_raw = fit(PaCMAP, X, 2; n_neighbors = 8)

        Random.seed!(42)
        model = fit(ConsensusPaCMAP, X, 2; n_neighbors = 8, n_embeddings = 1)

        # Fast path preserves the underlying PaCMAP fit byte-for-byte.
        @test model.base.Y == model_raw.Y
        @test all(iszero, model.stability)
    end

    @testset "predict on training data, natural scale, deterministic" begin
        Random.seed!(7)
        model = fit(ConsensusPaCMAP, X, 2; n_neighbors = 8)
        Z = predict(model, X)
        @test size(Z) == (2, n)
        @test all(isfinite, Z)

        # Unlike ConsensusUMAP's predict, PaCMAPs.predict has no per-call SGD noise to
        # median away — repeated calls on the same input must be bit-identical.
        Z2 = predict(model, X)
        @test Z == Z2
    end

    @testset "n_embeddings=3 preserves scale, stability well-formed" begin
        Random.seed!(11)
        model = fit(ConsensusPaCMAP, X, 2; n_neighbors = 8, n_embeddings = 3)
        @test size(model.base.Y) == (2, n)
        @test all(s -> 0.01 < s < 100, std(model.base.Y, dims = 2))
        @test all(>=(0), model.stability)
        @test all(isfinite, model.stability)
    end

    @testset "n_embeddings>1 diversity: independent fits actually differ" begin
        # With PCAInit (deterministic) and no MN/FP resampling, the ensemble would collapse
        # to n_embeddings identical copies (a meaningless "consensus") if fresh randomness
        # weren't actually reaching each fit's pair sampling — regression guard for that.
        Random.seed!(15)
        models = [fit(PaCMAP, X, 2; n_neighbors = 8) for _ in 1:3]
        @test !(models[1].pairs.mn == models[2].pairs.mn == models[3].pairs.mn)
    end

    @testset "n_embeddings must be ≥ 1" begin
        @test_throws ArgumentError fit(ConsensusPaCMAP, X, 2; n_embeddings = 0)
    end

    @testset "n_embeddings>1 on genuinely clustered data" begin
        # Neither this file nor test_consensus_umap.jl previously ran n_embeddings>1 on
        # anything but unstructured Gaussian noise (X = randn(...) above) — a real coverage
        # gap regardless of how often it matters in practice. PaCMAP's deterministic
        # PCAInit() means every member starts from an identical layout, so — unlike
        # ConsensusUMAP's own version of this test — the `_ten_berge_scale` transient-guard
        # path (see procrustes.jl) is not expected to fire here; this asserts successful,
        # sane completion on realistic clustered input either way.
        Random.seed!(9)
        centers = [20.0 .* randn(4) for _ in 1:5]
        Xc = hcat([centers[((i - 1) % 5) + 1] .+ randn(4) for i in 1:200]...)
        model = fit(ConsensusPaCMAP, Xc, 2; n_neighbors = 8, n_embeddings = 3)
        @test size(model.base.Y) == (2, 200)
        @test all(isfinite, model.base.Y)
        @test all(isfinite, model.stability)
    end

    @testset "shared graph-prep dedup produces the same graph an ordinary fit would" begin
        # Regression guard for the _pacmap_graph_prep/_pacmap_optimize split: the ensemble's
        # (shared) neighbor graph and σ must be bit-identical to what an ordinary
        # fit(PaCMAP, ...) on the same X/n_neighbors computes independently — this is the one
        # property that must survive the refactor, since it's the whole premise the
        # shared-graph-prep optimization relies on (see _pacmap_graph_prep's own docstring:
        # deterministic given X/n_neighbors/apply_pca, no RNG involved).
        Random.seed!(17)
        consensus_model = fit(ConsensusPaCMAP, X, 2; n_neighbors = 8, n_embeddings = 3)
        solo_model = fit(PaCMAP, X, 2; n_neighbors = 8, num_iters = (0, 0, 0))
        @test consensus_model.base.pairs.neighbors == solo_model.pairs.neighbors
        @test consensus_model.base.σ == solo_model.σ
        # And the whole point of resampling per member: mn/fp must differ across the 3
        # members that shared this one graph (diversity survives the refactor too).
        models = [fit(PaCMAP, X, 2; n_neighbors = 8, num_iters = (0, 0, 0)) for _ in 1:3]
        @test !(models[1].pairs.mn == models[2].pairs.mn == models[3].pairs.mn)
    end

    @testset "pairs= is rejected together with n_embeddings>1" begin
        solo_model = fit(PaCMAP, X, 2; n_neighbors = 8)
        @test_throws ArgumentError fit(
            ConsensusPaCMAP, X, 2; n_neighbors = 8, n_embeddings = 3, pairs = solo_model.pairs)
        # Single-fit fast path is unaffected — pairs= alone is fine there.
        model = fit(
            ConsensusPaCMAP, X, 2; n_neighbors = 8, n_embeddings = 1, pairs = solo_model.pairs)
        @test model isa ConsensusPaCMAP
    end

    @testset "an unrecognized keyword is rejected, not silently dropped, for n_embeddings>1" begin
        @test_throws ArgumentError fit(
            ConsensusPaCMAP, X, 2; n_neighbors = 8, n_embeddings = 3, bogus_kwarg = 1)
    end
end
