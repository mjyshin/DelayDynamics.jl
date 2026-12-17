using DelayDynamics.ManifoldApproximations
using DelayDynamics.ManifoldApproximations: fit, predict, prepare, embed
using DelayDynamics.ManifoldApproximations: PaCMAPPairs, GivenInit, ReferenceInit, PCAInit,
                                            RandomInit
using DelayDynamics.ManifoldApproximations: _pacmap_grad_transform!, _pacmap_grad!,
                                            SerialBackend
using DelimitedFiles
using LinearAlgebra
using Random
using Statistics
using Test

# Structure/contract/dispatch tests for `fit(PaCMAP(...), X)` — no parity claims here; see
# test_optimizer_parity.jl and test_pairs_parity.jl for those.

@testset "PaCMAP — structure and contract" begin
    comma = only(",")
    X_full = readdlm(joinpath(@__DIR__, "..", "fixtures", "swissroll_x_ref.csv"), comma, Float64)
    X32 = permutedims(Float32.(X_full[1:200, :]))    # 3×200
    X64 = permutedims(X_full[1:200, :])              # 3×200, Float64

    @testset "basic fit — Float32" begin
        model = fit(PaCMAP, X32; n_components = 2)
        @test model isa ManifoldApproximation{Float32}
        @test model.method isa PaCMAP
        @test eltype(model) === Float32
        @test size(model, 1) == 3
        @test size(model, 2) == 2
        @test size(model) == (3, 2)
        @test size(model.Y) == (2, 200)
        @test all(isfinite, model.Y)
        @test sprint(show, model) isa String
    end

    @testset "basic fit — Float64" begin
        model = fit(PaCMAP, X64; n_components = 3)
        @test model isa ManifoldApproximation{Float64}
        @test size(model, 2) == 3
        @test all(isfinite, model.Y)
    end

    @testset "method, prepare and embed" begin
        m = PaCMAP(; n_neighbors = 8, num_iters = 50)
        @test m.num_iters == (100, 100, 50)
        @test_throws ArgumentError PaCMAP(; lr = 0)
        @test_throws ArgumentError PaCMAP(; n_components = 0)
        g = prepare(m, X32)
        @test g isa PaCMAPGraph{Float32}
        Y, diag = embed(m, g, MersenneTwister(3))
        model = fit(m, X32; rng = MersenneTwister(3))
        @test Y == model.Y    # fit = prepare + embed, same rng stream
        @test diag.pairs.mn == model.diagnostics[1].pairs.mn
        @test model.stability == zeros(Float32, 200)
        @test fit(PaCMAP, X32; rng = MersenneTwister(3), n_neighbors = 8, num_iters = 50).Y ==
              Y
        @test_throws ArgumentError fit(m, hcat(X32[:, 1:199], [NaN32, 0, 0]))
    end

    @testset "deprecated positional n_components" begin
        model = @test_deprecated fit(PaCMAP, X32, 2; num_iters = (0, 0, 0))
        @test model isa ManifoldApproximation{Float32}
    end

    @testset "pair-count arithmetic" begin
        model = fit(
            PaCMAP, X32; n_components = 2, n_neighbors = 10, MN_ratio = 0.5, FP_ratio = 2.0)
        @test model.prepared.n_neighbors == 10
        @test model.prepared.n_MN == 5     # round(10*0.5)
        @test model.prepared.n_FP == 20    # round(10*2.0), well under the n-1-n_neighbors clamp here
    end

    @testset "n_neighbors=nothing opts into the adaptive n>10000 rule" begin
        # Below 10000 the rule and the default both give 10 — same result either way.
        model1 = fit(PaCMAP, X32; n_components = 2, n_neighbors = 10)
        model2 = fit(PaCMAP, X32; n_components = 2, n_neighbors = nothing)
        @test model1.prepared.n_neighbors == model2.prepared.n_neighbors == 10
    end

    @testset "num_iters: Int k gives (100,100,k), total 200+k — not (100,100,k-200)" begin
        model = fit(PaCMAP, X32; n_components = 2, num_iters = 50)
        @test model.method.num_iters == (100, 100, 50)
        @test size(model.diagnostics[1].loss, 2) == 250
    end

    @testset "validation errors" begin
        @test_throws ArgumentError fit(PaCMAP, X32; n_components = 0)               # n_components < 1
        @test_throws ArgumentError fit(PaCMAP, X32; n_components = 101)              # n_components > min(100,D)
        @test_throws ArgumentError fit(PaCMAP, X32; n_components = 2, distance = :manhattan)
        @test_throws ArgumentError fit(PaCMAP, X32; n_components = 2, n_neighbors = 0)
    end

    @testset "GivenInit is used verbatim" begin
        Y0 = randn(Float32, 2, 200)
        model = fit(
            PaCMAP, X32; n_components = 2, init = GivenInit(Y0), num_iters = (0, 0, 0))    # zero optimization steps
        @test model.Y == Y0    # no iterations run, so the verbatim init survives unchanged
    end

    @testset "ReferenceInit z-scores then scales by 1e-4" begin
        n_small = 36    # smallest n with no pair-count reduction (10 + 5 + 20 < 36)
        Y0 = Float32.(reshape(1:(2 * n_small), 2, n_small))
        model = fit(
            PaCMAP, X32[:, 1:n_small]; n_components = 2,
            init = ReferenceInit(Y0), num_iters = (0, 0, 0))
        # Each row z-scored to mean 0, std 1 (population), then ×1e-4.
        for d in 1:2
            @test abs(sum(model.Y[d, :])) < 1e-6
        end
    end

    @testset "ReferenceInit maps a constant row to 0, not NaN (sklearn zero-scale rule)" begin
        Y0 = vcat(fill(1.0f0, 1, 36), Float32.(reshape(1:36, 1, 36)))
        model = fit(
            PaCMAP, X32[:, 1:36]; n_components = 2,
            init = ReferenceInit(Y0), num_iters = (0, 0, 0))
        @test all(iszero, model.Y[1, :])
        @test all(isfinite, model.Y)
    end

    @testset "snapshots" begin
        model = fit(PaCMAP, X32; n_components = 2, num_iters = 50, snapshots = [0, 20, 250])
        @test model.diagnostics[1].snapshot_iters == [0, 20, 250]
        @test length(model.diagnostics[1].snapshots) == 3
        @test model.diagnostics[1].snapshots[1] != model.Y    # snapshot 0 is the (unoptimized) init, not the final Y
        @test model.diagnostics[1].snapshots[end] == model.Y    # snapshot at the LAST iteration matches the final Y
    end

    @testset "pairs= bypasses graph construction and round-trips" begin
        model1 = fit(PaCMAP, X32; n_components = 2, rng = MersenneTwister(1))
        model2 = fit(PaCMAP, X32; n_components = 2, pairs = model1.diagnostics[1].pairs,
            init = GivenInit(zeros(Float32, 2, 200)), num_iters = (0, 0, 0))
        @test model2.diagnostics[1].pairs === model1.diagnostics[1].pairs
    end

    @testset "loss: NB/FP finite throughout, MN goes to exactly 0 once w_MN hits 0 (phase 3)" begin
        model = fit(PaCMAP, X32; n_components = 2)
        @test all(isfinite, model.diagnostics[1].loss)
        @test model.diagnostics[1].loss[2, end] == 0.0    # phase 3: w_MN = 0
        @test model.diagnostics[1].loss[2, 1] > 0.0       # phase 1: w_MN = 1000
    end

    @testset "too-small n_components is rejected before too-small n" begin
        tiny = randn(Float32, 3, 5)    # n=5 < n_MN+6=11 at default ratios
        @test_throws ArgumentError fit(PaCMAP, tiny; n_components = 2)
    end

    @testset "constant X (Branch B) is a clean error, not a silent NaN embedding" begin
        Xconst = fill(3.0f0, 3, 50)
        @test_throws ArgumentError fit(PaCMAP, Xconst; n_components = 2)
    end

    @testset "n=6 (was a silent-garbage-σ bug) is now a clean error, n=7 fits fine" begin
        # MN_ratio=0.01 gives n_MN=0, so both calls also warn.
        @test_logs (:warn, r"n_MN=0") match_mode=:any @test_throws ArgumentError fit(
            PaCMAP, randn(Float32, 2, 6); n_components = 2,
            n_neighbors = 1, MN_ratio = 0.01, FP_ratio = 0.5)
        model = @test_logs (:warn, r"n_MN=0") match_mode=:any fit(
            PaCMAP, randn(Float32, 2, 7); n_components = 2, n_neighbors = 1, MN_ratio = 0.01,
            FP_ratio = 4.0, num_iters = (0, 0, 0))    # FP_ratio=4 => n_FP=round(1*4)=4 ≥ 1
        @test all(isfinite, model.Y)
    end

    @testset "n_FP<1 is rejected (no repulsion would collapse the embedding)" begin
        # n=200: n_FP = round(100*0.001) = 0, and 100 + 50 + 0 < 200 skips the pair-count
        # reduction, so the n_FP ≥ 1 check throws.
        @test_throws ArgumentError fit(
            PaCMAP, X32; n_components = 2, n_neighbors = 100, FP_ratio = 0.001)
    end

    @testset "small n reduces all pair counts as the reference's decide_num_pairs does" begin
        # n=30: (10, 5, min(20, 19)) sums to 34 ≥ 30 → int(30/3.5·(1, 0.5, 2)) = (8, 4, 17).
        model = @test_logs (:warn, r"reducing all three pair counts") match_mode=:any fit(
            PaCMAP, X32[:, 1:30]; n_components = 2, num_iters = (0, 0, 0))
        @test (model.prepared.n_neighbors, model.prepared.n_MN, model.prepared.n_FP) ==
              (8, 4, 17)
        # n=36: 34 < 36, counts unchanged.
        model = fit(PaCMAP, X32[:, 1:36]; n_components = 2, num_iters = (0, 0, 0))
        @test (model.prepared.n_neighbors, model.prepared.n_MN, model.prepared.n_FP) ==
              (10, 5, 20)
    end

    @testset "PaCMAPPairs rejects arrays without n columns" begin
        nb = ones(Int32, 2, 10)
        @test_throws DimensionMismatch PaCMAPPairs(nb, ones(Int32, 1, 9), ones(Int32, 1, 10), 10)
        @test_throws DimensionMismatch PaCMAPPairs(ones(Int32, 2, 11), nb[1:1, :], nb, 10)
    end

    @testset "σ-floor warns on near-duplicate points" begin
        base = randn(Float32, 3, 10)
        Xdup = repeat(base, 1, 8)    # 80 points, 8 exact copies of each of 10 distinct ones
        @test_logs (:warn, r"σ floored at 1e-10") match_mode=:any fit(
            PaCMAP, Xdup; n_components = 2, n_neighbors = 5, num_iters = (0, 0, 0))
    end

    @testset "RandomInit draws from rng=, not the global RNG stream" begin
        Random.seed!(1)
        model1 = fit(
            PaCMAP, X32; n_components = 2, init = RandomInit(), rng = MersenneTwister(7),
            num_iters = (0, 0, 0))
        Random.seed!(2)    # different global RNG state before the second call
        model2 = fit(
            PaCMAP, X32; n_components = 2, init = RandomInit(), rng = MersenneTwister(7),
            num_iters = (0, 0, 0))
        @test model1.Y == model2.Y      # same rng= => bit-identical, regardless of global RNG state
        @test std(model1.Y) < 1e-3  # 1e-4-scale draws, not order-1
    end

    @testset "apply_pca=false forces Branch B even for D>100" begin
        Xwide = randn(Float32, 150, 60)
        model = fit(
            PaCMAP, Xwide; n_components = 2, apply_pca = false, num_iters = (0, 0, 0))
        @test model.prepared.basis !== nothing    # Branch B fired despite D=150>100
        @test size(model.prepared.Xp, 1) == 150    # data kept at full ambient dimensionality
        @test all(isfinite, model.Y)
    end

    @testset "_svd_reduce (Branch A) — algebraic correctness, independent of sign convention" begin
        Random.seed!(3)
        Xc = randn(Float64, 150, 300)
        Xc .-= mean(Xc, dims = 2)    # _svd_reduce expects already-centered input
        r = 20
        Xp, proj = ManifoldApproximations._svd_reduce(Xc, r)
        @test size(Xp) == (r, 300)
        @test size(proj) == (r, 150)
        @test proj * Xc≈Xp atol=1e-8    # same projection `predict` applies to new points
        # Xp = Diagonal(S)*V' for Xc's top-r {values,vectors}: its own singular values must
        # equal Xc's top r exactly (V' has orthonormal rows, so left-scaling by Diagonal(S)
        # cannot change the singular values) — a sign-convention-independent identity that
        # almost any real bug in the SVD/reduction/truncation logic would violate.
        @test svdvals(Xp)≈svdvals(Xc)[1:r] atol=1e-8
        # Rows of Xp (the r component scores) must be mutually orthogonal — another
        # sign-independent consequence of V's columns being orthonormal.
        G = Xp * Xp'
        @test G≈Diagonal(diag(G)) atol=1e-6
    end

    @testset "_pacmap_grad_transform! matches the general kernel's self-loop construction" begin
        # Direct check of the docstring's precise claim: calling the general kernel on
        # hcat(Y_train, Y_new) with one self-loop pair appended per training column produces
        # the identical grad_new values this specialized transform-only kernel computes —
        # not merely "similar", the literal same numbers (self-loops contribute exactly zero
        # gradient, per Δ=Y[:,i]-Y[:,i]=0, though NOT zero loss, so only grad is compared).
        Random.seed!(11)
        n_train, n_new, dim, k = 8, 3, 2, 3
        Y_train = randn(Float32, dim, n_train)
        Y_new = randn(Float32, dim, n_new)
        neighbors_new = Int32.(rand(1:n_train, k, n_new))
        w_NB = 2.0f0

        grad_new = zeros(Float32, dim, n_new)
        loss = zeros(Float64, 1)
        _pacmap_grad_transform!(grad_new, loss, Y_new, Y_train, neighbors_new, w_NB)

        Y_full = hcat(Y_train, Y_new)
        neighbors_full = Matrix{Int32}(undef, k, n_train + n_new)
        for i in 1:n_train
            neighbors_full[:, i] .= Int32(i)    # self-loop, k copies
        end
        for j in 1:n_new
            neighbors_full[:, n_train + j] .= neighbors_new[:, j]
        end
        pairs_full = PaCMAPPairs(
            neighbors_full, Matrix{Int32}(undef, 0, n_train + n_new),
            Matrix{Int32}(undef, 0, n_train + n_new), n_train + n_new
        )
        grad_full = zeros(Float32, dim, n_train + n_new)
        loss_full = zeros(Float64, 3)
        _pacmap_grad!(
            grad_full, loss_full, Y_full, pairs_full, w_NB, 0.0f0, 0.0f0, SerialBackend())

        @test grad_new≈grad_full[:, (n_train + 1):end] atol=1e-6
    end
end
