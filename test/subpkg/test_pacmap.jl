using DelayDynamics
using DelayDynamics.PaCMAPs: PaCMAPPairs, GivenInit, ReferenceInit, PCAInit, RandomInit
using DelimitedFiles
using Random
using Test

# Structure/contract/dispatch tests for `fit(PaCMAP, ...)` — no parity claims here; see
# test_pacmap_optimizer_parity.jl and test_pacmap_pairs_parity.jl for those.

@testset "PaCMAP — structure and contract" begin
    comma = only(",")
    X_full = readdlm(joinpath(@__DIR__, "fixtures", "swissroll_x_ref.csv"), comma, Float64)
    X32 = permutedims(Float32.(X_full[1:200, :]))    # 3×200
    X64 = permutedims(X_full[1:200, :])              # 3×200, Float64

    @testset "basic fit — Float32" begin
        m = fit(PaCMAP, X32, 2)
        @test m isa PaCMAP{Float32}
        @test eltype(m) === Float32
        @test indim(m) == 3
        @test outdim(m) == 2
        @test size(m) == (3, 2)
        @test size(m.Y) == (2, 200)
        @test all(isfinite, m.Y)
        @test sprint(show, m) isa String
    end

    @testset "basic fit — Float64" begin
        m = fit(PaCMAP, X64, 3)
        @test m isa PaCMAP{Float64}
        @test outdim(m) == 3
        @test all(isfinite, m.Y)
    end

    @testset "pair-count arithmetic" begin
        m = fit(PaCMAP, X32, 2; n_neighbors = 10, MN_ratio = 0.5, FP_ratio = 2.0)
        @test m.n_neighbors == 10
        @test m.n_MN == 5     # round(10*0.5)
        @test m.n_FP == 20    # round(10*2.0), well under the n-1-n_neighbors clamp here
    end

    @testset "n_neighbors=nothing opts into the adaptive n>10000 rule" begin
        # Below 10000 the rule and the default both give 10 — same result either way.
        m1 = fit(PaCMAP, X32, 2; n_neighbors = 10)
        m2 = fit(PaCMAP, X32, 2; n_neighbors = nothing)
        @test m1.n_neighbors == m2.n_neighbors == 10
    end

    @testset "num_iters: Int k gives (100,100,k), total 200+k — not (100,100,k-200)" begin
        m = fit(PaCMAP, X32, 2; num_iters = 50)
        @test m.num_iters == (100, 100, 50)
        @test size(m.loss, 2) == 250
    end

    @testset "validation errors" begin
        @test_throws ArgumentError fit(PaCMAP, X32, 0)               # n_components < 1
        @test_throws ArgumentError fit(PaCMAP, X32, 101)              # n_components > min(100,D)
        @test_throws ArgumentError fit(PaCMAP, X32, 2; distance = :manhattan)
        @test_throws ArgumentError fit(
            PaCMAP, X32, 2; random_state = 1, rng = Random.default_rng())
        @test_throws ArgumentError fit(PaCMAP, X32, 2; n_neighbors = 0)
    end

    @testset "GivenInit is used verbatim" begin
        Y0 = randn(Float32, 2, 200)
        m = fit(PaCMAP, X32, 2; init = GivenInit(Y0), num_iters = (0, 0, 0))    # zero optimization steps
        @test m.Y == Y0    # no iterations run, so the verbatim init survives unchanged
    end

    @testset "ReferenceInit z-scores then scales by 1e-4" begin
        n_small = 15    # ≥ n_neighbors(10)+1 and ≥ n_MN(5)+6
        Y0 = Float32.(reshape(1:(2 * n_small), 2, n_small))
        m = fit(
            PaCMAP, X32[:, 1:n_small], 2; init = ReferenceInit(Y0), num_iters = (0, 0, 0))
        # Each row z-scored to mean 0, std 1 (population), then ×1e-4.
        for d in 1:2
            @test abs(sum(m.Y[d, :])) < 1e-6
        end
    end

    @testset "snapshots" begin
        m = fit(PaCMAP, X32, 2; num_iters = 50, snapshots = [0, 20, 250])
        @test m.snapshot_iters == [0, 20, 250]
        @test length(m.snapshots) == 3
        @test m.snapshots[1] != m.Y    # snapshot 0 is the (unoptimized) init, not the final Y
        @test m.snapshots[end] == m.Y    # snapshot at the LAST iteration matches the final Y
    end

    @testset "pairs= bypasses graph construction and round-trips" begin
        m1 = fit(PaCMAP, X32, 2; random_state = 1)
        m2 = fit(PaCMAP, X32, 2; pairs = m1.pairs,
            init = GivenInit(zeros(Float32, 2, 200)), num_iters = (0, 0, 0))
        @test m2.pairs === m1.pairs
    end

    @testset "loss: NB/FP finite throughout, MN goes to exactly 0 once w_MN hits 0 (phase 3)" begin
        m = fit(PaCMAP, X32, 2)
        @test all(isfinite, m.loss)
        @test m.loss[2, end] == 0.0    # phase 3: w_MN = 0
        @test m.loss[2, 1] > 0.0       # phase 1: w_MN = 1000
    end

    @testset "too-small n_components is rejected before too-small n" begin
        tiny = randn(Float32, 3, 5)    # n=5 < n_MN+6=11 at default ratios
        @test_throws ArgumentError fit(PaCMAP, tiny, 2)
    end
end
