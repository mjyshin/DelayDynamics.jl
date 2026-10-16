using DelayDynamics
using DelayDynamics: PaCMAPPairs, sample_pairs
using DelayDynamics.PaCMAPs: sample_pairs, _preprocess, PaCMAPPairs, _sample_neighbor_pairs,
                             _sample_mn_pairs, _sample_fp_pairs
using DelimitedFiles
using Random
using Statistics
using Test

# Graph construction checks. Exact k-NN cannot match the reference's approximate k-NN in
# general, but on this fixture the shipped samplers reproduce the reference's
# `random_state=20260525` pairs bit for bit (see fixtures/README.md).

const _FIXDIR = joinpath(@__DIR__, "fixtures")
include(joinpath(@__DIR__, "support", "pacmap_python_parity_rng.jl"))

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

    @testset "shipped samplers bit-exact against the Python fixtures" begin
        # Fixtures: pacmap 0.9.1, random_state=20260525 (fixtures/README.md). The shipped
        # samplers run with the reference's per-slot reseeding (support file).
        Xp, = _preprocess(X, true, 2)
        idx, dist, _ = DelayDynamics.PaCMAPs._knn_extra(Xp, 10)
        σ = DelayDynamics.PaCMAPs._sigma(dist)
        neighbors = _sample_neighbor_pairs(idx, dist, σ, 10)    # deterministic, no RNG at all
        mn = _sample_mn_pairs(Xp, 5, NumpyReseedMN(20260525, 5))
        fp = _sample_fp_pairs(neighbors, 20, NumpyReseedFP(20260525))

        # Fixtures are 0-based (point, partner) COO, `k` consecutive rows per point in
        # point-then-slot order — the same layout `PaCMAPPairs` stores natively (see its
        # docstring's `t = (i-1)*k + r` remark).
        function _fixture_pairs(path, k)
            coo = Int.(readdlm(path, comma, Int))
            out = Matrix{Int32}(undef, k, N)
            for i in 1:N
                out[:, i] .= Int32.(coo[((i - 1) * k + 1):(i * k), 2] .+ 1)
            end
            return out
        end

        nbrs_ref = _fixture_pairs(joinpath(_FIXDIR, "pacmap_pair_neighbors_ref.csv"), 10)
        mn_ref = _fixture_pairs(joinpath(_FIXDIR, "pacmap_pair_mn_ref.csv"), 5)
        fp_ref = _fixture_pairs(joinpath(_FIXDIR, "pacmap_pair_fp_ref.csv"), 20)

        @test neighbors == nbrs_ref
        @test mn == mn_ref
        @test fp == fp_ref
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
        # Exact vs approximate search on an unrelated rng path: overlap, not equality.
        @test mean(overlaps) > 0.9
    end
end
