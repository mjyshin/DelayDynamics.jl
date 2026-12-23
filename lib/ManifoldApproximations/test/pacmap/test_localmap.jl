using ManifoldApproximations
using ManifoldApproximations: fit, predict, prepare, embed, AbstractPaCMAP,
                              _pacmap_grad!, _pacmap_run!, _sample_fp_nearby!,
                              _randint1
using DelimitedFiles
using LinearAlgebra: norm
using Random
using Test

include(joinpath(@__DIR__, "support", "pacmap_python_parity_rng.jl"))
include(joinpath(@__DIR__, "..", "support", "embedding_quality.jl"))

# LocalMAP against the reference `pacmap` 0.9.1 (fixtures/README.md). The reference's
# resampling runs in a numba parallel region, whose RNG state `np.random.seed` cannot reach,
# so the fixtures drive its serial per-point sampler `sample_FP_nearby` after seeding, and the
# whole loop is compared only up to its first resampling. Full fits are compared by statistics.

const _LFIX = joinpath(@__DIR__, "fixtures")
_lref(name, T = Float64) = readdlm(joinpath(_LFIX, name), ',', T)

# 0-based COO `(n·k) × 2` pairs -> `k × n`, 1-based.
_pairs_kn(name, n, k) = reshape(Int32.(_lref(name, Int)[:, 2] .+ 1), k, n)

@testset "LocalMAP — parity with pacmap" begin
    N, k_nb, k_mn, k_fp = 300, 10, 5, 20
    nbrs = _pairs_kn("pacmap_pair_neighbors_ref.csv", N, k_nb)
    mn = _pairs_kn("pacmap_pair_mn_ref.csv", N, k_mn)
    fp = _pairs_kn("pacmap_pair_fp_ref.csv", N, k_fp)
    snaps = _lref("pacmap_snapshots_ref.csv", Float32)
    Y200 = permutedims(snaps[(8N + 1):(9N), :])    # the PaCMAP snapshot at iteration 200

    @testset "numba's seeded randint is the NumPy-legacy MT stream" begin
        r = NumpyLegacyMT19937(7)
        @test [_randint1(r, N) - 1 for _ in 1:50] ==
              vec(_lref("localmap_rng_draws_ref.csv", Int))
    end

    @testset "last-phase gradient — bit-exact" begin
        ref = _lref("localmap_grad_ref.csv", Float32)
        grad = zeros(Float32, 2, N)
        loss = zeros(3)
        _pacmap_grad!(grad, loss, Y200, PaCMAPPairs(nbrs, mn, fp, N), 1.0f0, 0.0f0, 1.0f0;
            nn_coef = 5.0f0)
        @test grad == permutedims(ref[1:N, :])
        @test sum(loss) ≈ ref[N + 1, 1] rtol = 1e-3    # the reference sums in Float32
    end

    @testset "further pairs near each point, threshold $t — bit-exact" for (c, t) in enumerate((
        10.0f0, 1.0f0, 0.3f0))
        ref = reshape(Int32.(_lref("localmap_fp_nearby_ref.csv", Int)[:, c] .+ 1), k_fp, N)
        r = NumpyLegacyMT19937(11)
        out = Vector{Int}(undef, k_fp)
        got = copy(fp)
        for i in 1:N
            _sample_fp_nearby!(r, out, k_fp, N, i, view(nbrs, :, i), Y200, t)
            for s in 1:k_fp
                iszero(out[s]) || (got[s, i] = out[s])
            end
        end
        @test got == ref
        c == 3 && @test count(got .== fp) > 0    # the small threshold keeps old pairs
    end

    # The first resampling follows the Adam step of iteration 210 (> 200 and divisible by 10).
    @testset "resampling starts after iteration 210" begin
        for (n3, changed) in ((10, false), (11, true))
            pairs = PaCMAPPairs(nbrs, mn, copy(fp), N)
            Y = permutedims(snaps[1:N, :])
            m = LocalMAP(; n_components = 2, lr = 1.0, num_iters = (100, 100, n3),
                low_dist_thres = 10.0)
            _pacmap_run!(m, Y, pairs, nothing, NumpyLegacyMT19937(1))
            @test (pairs.fp != fp) == changed
        end
    end

    @testset "loop up to the first resampling" begin
        Y = permutedims(_lref("localmap_start_ref.csv", Float32))
        @test Y == permutedims(snaps[1:N, :])
        ref = _lref("localmap_snapshots_ref.csv", Float32)
        m = LocalMAP(; n_components = 2, lr = 1.0, num_iters = (100, 100, 11),
            low_dist_thres = 10.0)
        _, iters, got = _pacmap_run!(m, Y, PaCMAPPairs(nbrs, mn, copy(fp), N),
            [200, 201, 210, 211], NumpyLegacyMT19937(1))
        @test iters == [200, 201, 210, 211]
        # Adam is checked to a tolerance, as in test_optimizer_parity.jl (1e-3; the error is
        # 3e-4 here). The scaled neighbor gradient then amplifies differences: a 1e-6 change
        # of our own start grows from 3e-4 at iteration 200 to 6e-3 at 210, and we are 3e-3 from
        # the reference at 210. Without the scaling the error at 210 would be 0.3.
        for (b, tol) in enumerate((1e-3, 1e-3, 1e-2, 1e-2))
            Yref = permutedims(ref[((b - 1) * N + 1):(b * N), :])
            @test norm(got[b] - Yref) / norm(Yref) < tol
        end
    end
end

@testset "LocalMAP — structure and contract" begin
    A = readdlm(joinpath(@__DIR__, "..", "fixtures", "swissroll_x_ref.csv"), ',', Float64)
    X = permutedims(Float32.(A[1:300, :]))

    m = LocalMAP(; low_dist_thres = 5, num_iters = (100, 100, 50))
    @test m isa AbstractPaCMAP
    # LocalMAP has PaCMAP's fields, then its own (see AbstractPaCMAP).
    @test fieldnames(LocalMAP)[1:(end - 1)] == fieldnames(PaCMAP)
    @test m.low_dist_thres == 5.0 && m.num_iters == (100, 100, 50)
    @test LocalMAP().num_iters == (100, 100, 250)
    @test_throws ArgumentError LocalMAP(; low_dist_thres = 0)
    @test_throws ArgumentError LocalMAP(; lr = 0)

    model = fit(m, X; rng = Xoshiro(1))
    @test model isa ManifoldApproximation{Float32}
    @test model.method === m
    @test all(isfinite, model.Y)
    @test fit(
        LocalMAP, X; rng = Xoshiro(1), low_dist_thres = 5, num_iters = (100, 100, 50)).Y ==
          model.Y
    g = prepare(m, X)
    Y, dg = embed(m, g, Xoshiro(1))
    @test Y == model.Y
    # PaCMAP draws the same starting pairs from the same rng; LocalMAP then resamples them.
    fp_start = embed(PaCMAP(; num_iters = 0), g, Xoshiro(1))[2].pairs.fp
    @test dg.pairs.mn == model.diagnostics[1].pairs.mn
    @test dg.pairs.fp != fp_start
    @test size(predict(model, permutedims(Float32.(A[301:310, :])))) == (2, 10)

    # Given pairs are copied, not changed.
    pairs = model.diagnostics[1].pairs
    fp0 = copy(pairs.fp)
    fit(m, X; rng = Xoshiro(2), pairs)
    @test pairs.fp == fp0

    c = fit(Consensus(LocalMAP(; num_iters = (100, 100, 30)), 3), X; rng = Xoshiro(3))
    @test c.method isa Consensus{<:LocalMAP}
end

# Full fits against `LocalMAP(random_state=s).fit_transform` for seeds 1–5, with this rule,
# fixed before the first run: over the 5 seeds, our mean 10-NN trustworthiness is at least the
# reference's minimum − 0.01, and our mean 10-NN recall is at least its minimum − 0.03.
@testset "LocalMAP full fit — statistics against pacmap" begin
    A = readdlm(joinpath(@__DIR__, "..", "fixtures", "swissroll_x_ref.csv"), ',', Float64)
    Xd = permutedims(A[1:300, :])
    X = Float32.(Xd)
    k = 10
    refs = [permutedims(_lref("localmap_fit_seed$(s)_ref.csv")) for s in 1:5]
    ours = [Float64.(fit(LocalMAP, X; rng = Xoshiro(s)).Y) for s in 1:5]
    t_ref = [_trustworthiness(Xd, Y, k) for Y in refs]
    t_our = [_trustworthiness(Xd, Y, k) for Y in ours]
    r_ref = [_knn_recall(Xd, Y, k) for Y in refs]
    r_our = [_knn_recall(Xd, Y, k) for Y in ours]
    @info "LocalMAP full fit (trustworthiness, recall)" string(round.(t_ref; digits = 3)) string(round.(
        t_our; digits = 3)) string(round.(r_ref; digits = 3)) string(round.(r_our; digits = 3))
    @test sum(t_our) / 5 ≥ minimum(t_ref) - 0.01
    @test sum(r_our) / 5 ≥ minimum(r_ref) - 0.03
end
