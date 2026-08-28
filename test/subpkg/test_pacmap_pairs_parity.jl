using DelayDynamics
using DelayDynamics.PaCMAPs: sample_pairs, _preprocess, PaCMAPPairs, NumpyLegacyMT19937
using DelimitedFiles
using Random
using Statistics
using Test

# Structural/functional checks for graph construction (preprocessing, k-NN, and the
# mid-near/further-point samplers), plus a one-sided overlap check against the reference's
# own (approximate-ANN-backed) neighbor pairs. This is deliberately NOT a bit-exact parity
# claim — v1 uses exact k-NN (NearestNeighbors.jl), the reference uses an approximate
# backend, so index-for-index equality isn't a meaningful target. See fixtures/README.md.

const _FIXDIR = joinpath(@__DIR__, "fixtures")

@testset "PaCMAPs pairs — structural checks + reference overlap" begin
    comma = only(",")
    X_full = readdlm(joinpath(_FIXDIR, "swissroll_x_ref.csv"), comma, Float64)
    N = 300
    X = permutedims(Float32.(X_full[1:N, :]))    # 3×300

    @testset "_preprocess" begin
        Xp, center, xmin, xmax, basis = _preprocess(X, true, 2)
        @test size(Xp) == size(X)    # Branch B (D=3 ≤ 100): dimensionality unchanged
        @test length(center) == 3
        @test basis !== nothing
        @test size(basis) == (2, 3)
        @test all(isfinite, Xp)
    end

    @testset "sample_pairs — shapes and basic invariants" begin
        Xp, = _preprocess(X, true, 2)
        Random.seed!(20260525)
        pairs = sample_pairs(Xp, 10, 5, 20)

        @test size(pairs.neighbors) == (10, N)
        @test size(pairs.mn) == (5, N)
        @test size(pairs.fp) == (20, N)
        @test all(1 .≤ pairs.neighbors .≤ N)
        @test all(1 .≤ pairs.mn .≤ N)
        @test all(1 .≤ pairs.fp .≤ N)
        # No self-pairs anywhere.
        @test all(pairs.neighbors[r, i] != i for i in 1:N, r in 1:10)
        @test all(pairs.mn[r, i] != i for i in 1:N, r in 1:5)
        @test all(pairs.fp[r, i] != i for i in 1:N, r in 1:20)
        # FP excludes each point's own neighbor partners.
        @test all(!(pairs.fp[r, i] in view(pairs.neighbors, :, i)) for i in 1:N, r in 1:20)
    end

    @testset "sample_pairs — random_state gives the NumPy-legacy deterministic path" begin
        Xp, = _preprocess(X, true, 2)
        p1 = sample_pairs(Xp, 10, 5, 20; random_state = 20260525)
        p2 = sample_pairs(Xp, 10, 5, 20; random_state = 20260525)
        @test p1.neighbors == p2.neighbors    # deterministic given fixed X (no RNG involved)
        @test p1.mn == p2.mn                  # deterministic given the same random_state
        @test p1.fp == p2.fp
    end

    @testset "sample_pairs — rejects too-small n for n_MN" begin
        tiny = randn(Float32, 3, 8)    # n=8 < n_MN(5)+6=11
        @test_throws ArgumentError sample_pairs(tiny, 3, 5, 2)
    end

    @testset "neighbor-pair overlap vs. reference (one-sided: Julia is exact, reference is approximate)" begin
        Xp, = _preprocess(X, true, 2)
        Random.seed!(1)
        pairs = sample_pairs(Xp, 10, 5, 20)

        py_nbrs = Int.(readdlm(joinpath(_FIXDIR, "pacmap_pair_neighbors_ref.csv"), comma, Int))
        overlaps = Float64[]
        for i in 1:N
            py_set = Set(py_nbrs[((i - 1) * 10 + 1):(i * 10), 2] .+ 1)
            jl_set = Set(view(pairs.neighbors, :, i))
            push!(overlaps, length(intersect(py_set, jl_set)) / 10)
        end
        # Measured on this fixture: 100% overlap (small, well-separated dataset — FAISS-HNSW
        # finds the true neighbors here). Assert generously below that, since this is not a
        # guarantee for all data, just evidence the exact search and the reference's
        # approximate one broadly agree on this fixture.
        @test mean(overlaps) > 0.9
    end
end
