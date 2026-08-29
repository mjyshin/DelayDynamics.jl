using DelayDynamics
using DelayDynamics.PaCMAPs: sample_pairs, _preprocess, PaCMAPPairs, _sample_neighbor_pairs
using DelimitedFiles
using Random
using Statistics
using Test

# Structural/functional checks for graph construction (preprocessing, k-NN, and the
# mid-near/further-point samplers), plus a one-sided overlap check against the reference's
# own (approximate-ANN-backed) neighbor pairs. This is deliberately NOT a bit-exact parity
# claim in general — v1 uses exact k-NN (NearestNeighbors.jl), the reference uses an
# approximate backend, so index-for-index equality isn't a meaningful target in general (see
# fixtures/README.md) — but see the dedicated bit-exact testset below, which pins down the
# one case (this exact fixture, the reference's own `random_state=`-seeded run) where it IS a
# meaningful and met target, using the reference's own reseed-per-slot samplers ported for
# that purpose alone (`support/pacmap_python_parity_rng.jl` — see its header comment for why
# this lives in test/ rather than as a shipped `random_state=` kwarg).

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

    @testset "reference's deterministic samplers (test-only) are self-deterministic" begin
        Xp, = _preprocess(X, true, 2)
        idx, dist, _ = DelayDynamics.PaCMAPs._knn_extra(Xp, 10)
        σ = DelayDynamics.PaCMAPs._sigma(dist)
        neighbors = _sample_neighbor_pairs(idx, dist, σ, 10)
        mn1 = _sample_mn_pairs_deterministic(Xp, 5, 20260525)
        mn2 = _sample_mn_pairs_deterministic(Xp, 5, 20260525)
        fp1 = _sample_fp_pairs_deterministic(neighbors, 20, 20260525)
        fp2 = _sample_fp_pairs_deterministic(neighbors, 20, 20260525)
        @test mn1 == mn2
        @test fp1 == fp2
    end

    @testset "random_state=20260525 bit-exact against the Python fixtures" begin
        # `pacmap_pair_{neighbors,mn,fp}_ref.csv` were dumped from a real `pacmap==0.9.1`
        # fit on this exact 300-point input with `random_state=20260525` (see
        # fixtures/README.md and pacmap_meta.txt) and, until now, were read only as *inputs*
        # to the gradient-kernel parity tests (`test_pacmap_optimizer_parity.jl`) — nothing
        # compared them to what these samplers produce from the same seed, so the whole
        # reason `support/pacmap_python_parity_rng.jl` exists (bit-for-bit reproduction of
        # the reference's graph, not just of the reference's gradient given someone else's
        # graph) was unasserted. It holds: all three graphs below match the fixtures exactly,
        # element-for-element, including position.
        Xp, = _preprocess(X, true, 2)
        idx, dist, _ = DelayDynamics.PaCMAPs._knn_extra(Xp, 10)
        σ = DelayDynamics.PaCMAPs._sigma(dist)
        neighbors = _sample_neighbor_pairs(idx, dist, σ, 10)    # deterministic, no RNG at all
        mn = _sample_mn_pairs_deterministic(Xp, 5, 20260525)
        fp = _sample_fp_pairs_deterministic(neighbors, 20, 20260525)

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
        # This testset uses `Random.seed!(1)` (an *arbitrary* rng path, unrelated to the
        # fixture's own `random_state=20260525`) specifically to check overlap rather than
        # exact equality — the point here is "do exact search and the reference's
        # approximate search broadly agree on arbitrary input," not bit-parity. For the
        # bit-exact claim (same seed as the fixture, exact equality, all three pair types)
        # see "random_state=20260525 bit-exact against the Python fixtures" above; it holds
        # 100% on this data. Assert generously below that here, since 100% overlap under an
        # *unrelated* rng path is a (very good) empirical observation about this fixture, not
        # a guarantee for all data or a claim this test is designed to make.
        @test mean(overlaps) > 0.9
    end
end
