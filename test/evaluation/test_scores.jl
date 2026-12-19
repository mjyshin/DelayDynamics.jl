using DelayDynamics
using Distributions: NegativeBinomial
using Random
using Statistics
using Test

include("../helpers.jl")

# Reference values from ScoringRules.jl (main, 2026-12-19), whose API these functions follow
@testset "Scoring rules" begin
    @testset "interval_score and wis match ScoringRules" begin
        @test decompose(interval_score, -1.64, 1.64, 2.5, 0.9) ==
              (
            dispersion = 3.28, overprediction = 0.0, underprediction = 17.200000000000006)
        @test decompose(interval_score, -1.64, 1.64, -2.5, 0.9) ==
              (
            dispersion = 3.28, overprediction = 17.200000000000006, underprediction = 0.0)
        @test interval_score(-1.64, 1.64, 2.5, 0.9) ≈ 20.48
        @test wis([4.0, 2.0], [6.5, 8.0], 5.0, 9.0, [0.5, 0.8]) ≈ 2.69
        @test collect(decompose(wis, [4.0, 2.0], [6.5, 8.0], 5.0, 1.0, [0.5, 0.8])) ≈
              [0.49, 2.4, 0.0]
        @test wis([0.1, 0.25, 0.5, 0.75, 0.9], [2.0, 4.0, 5.0, 6.5, 8.0], 9.0) ≈ 2.69
        @test wis([0.9, 0.1, 0.5, 0.25, 0.75], [8.0, 2.0, 5.0, 4.0, 6.5], 5.7) ≈ 0.63
        @test wis(Float64[], Float64[], 3.0, 1.0, Float64[]) == 2.0   # absolute error
        # Pairs `level => (lower, upper)`, in any order, as a vector or a tuple
        iv = [0.8 => (2.0, 8.0), 0.5 => (4.0, 6.5)]
        @test wis(5.0, iv, 9.0) ≈ 2.69
        @test wis(5.0, Tuple(iv), 9.0) ≈ 2.69
        @test decompose(wis, 5.0, iv, 1.0) ==
              decompose(wis, [2.0, 4.0], [8.0, 6.5], 5.0, 1.0, [0.8, 0.5])
        @test wis(3.0, Pair[], 1.0) == 2.0
        @test wis(1.0f0, [0.5f0 => (0.5f0, 1.5f0)], 2.0f0) isa Float32
        @test_throws ArgumentError wis(0.0, [0.5 => (1.0, -1.0)], 0.0)
        @test_throws ArgumentError wis(0.0, [0.5 => (-1.0, 0.0, 1.0)], 0.0)
        @test_throws ArgumentError wis(0.0, [0.5 => (-1.0, 1.0), 0.5 => (-1.0, 1.0)], 0.0)
        @test wis(Float32[0.25, 0.5, 0.75], Float32[-1, 0, 1], 2.0f0) ≈ 5 / 3
        # Section 3.2 of Bracher et al. (2021), with discrete quantiles
        α = [0.02, 0.05, 0.1:0.1:0.9...]
        p = sort([α ./ 2; 0.5; 1 .- α ./ 2])
        nb(μ, ψ) = NegativeBinomial(ψ, ψ / (ψ + μ))
        @test wis(p, quantile.(nb(60, 4), p), 190) ≈ 105.25695652173914
        @test wis(p, quantile.(nb(80, 10), p), 190) ≈ 88.90434782608696
        @test_throws ArgumentError wis([0.25, 0.75], [-1.0, 1.0], 0.0)     # no median
        @test_throws ArgumentError wis([0.2, 0.5, 0.75], [-1.0, 0.0, 1.0], 0.0)
        @test_throws ArgumentError interval_score(1.0, -1.0, 0.0, 0.9)
        @test_throws ArgumentError interval_score(-1.0, 1.0, 0.0, 1.0)
        @test_throws ArgumentError wis(Float64[], Float64[], 0.0)            # no levels
        @test wis([0.25, 0.5, 0.75], [1.0, 1.0, 1.0], 1.0) == 0.0            # tied quantiles
        @test wis(Float32[2], Float32[3], 1.0f0, 0.5f0, Float32[0.5]) isa Float32
    end

    @testset "crps matches ScoringRules" begin
        @test crps([-1.6, -0.9, -0.3, 0.0, 0.4, 0.7, 1.1, 1.8], 0.5) ≈ 0.29375
        @test crps([3.0, -1.0, 2.0, 2.0, 0.5], 1.2) ≈ 0.5
        @test crps([0.7], -0.4) ≈ 1.1                                  # absolute error
        @test_throws ArgumentError crps(Float64[], 0.0)
        @test_throws ArgumentError crps([1.0, NaN], 0.0)
        # many intervals: the WIS approaches the CRPS (Eq. 3 of Bracher et al.)
        x = randn(Xoshiro(1), 4000)
        c = 0.02:0.02:0.98
        p = sort([(1 .- c) ./ 2; 0.5; (1 .+ c) ./ 2])
        @test isapprox(wis(p, quantile(x, p), 0.8), crps(x, 0.8); rtol = 0.02)
    end

    Random.seed!(9)
    N = 80
    t = range(0, 4π, length = N)
    y = StateSpaceSet(hcat(sin.(t) .+ 0.05randn(N), cos.(t) .+ 0.05randn(N)))
    emb = fit_emb(y, 3; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))
    prop = fit_prop(emb.z, y; mode = DeltaMode(), predict = 1:2, dt = 1,
        noise = hom(iterations = 5))
    sol = solve(EnsembleProblem(DiscreteProblem(DelayMap(emb, prop), y, 4)); trajectories = 12)
    fc = sol(1:4)                                           # the forecast steps, without t0
    truth = StateSpaceSet(zeros(4, 2))

    @testset "wis and crps of a solution" begin
        ws, cs = Matrix(wis(fc, truth; intervals = [0.5, 0.9])), Matrix(crps(fc, truth))
        @test size(ws) == size(cs) == (4, 2)
        @test all(isfinite, ws) && all(>=(0), ws) && all(>=(0), cs)
        Y = Array(fc; var = :y)
        @test ws[3, 2] ≈ wis([0.05, 0.25, 0.5, 0.75, 0.95],
            quantile(Y[2, 3, :], [0.05, 0.25, 0.5, 0.75, 0.95]), 0.0)
        @test cs[3, 2] ≈ crps(Y[2, 3, :], 0.0)
        @test Matrix(wis(fc, truth; intervals = ())) ≈
              permutedims(abs.(median(Y; dims = 3)[:, :, 1]))
        @test Matrix(wis(fc, truth, :y)) == Matrix(wis(fc, truth))
        # Unordered levels pair each interval with its own quantiles
        q = quantile(Y[1, 2, :], [0.05, 0.25, 0.5, 0.75, 0.95])
        @test Matrix(wis(fc, truth; intervals = [0.5, 0.9]))[2, 1] ≈
              wis(q[3], [0.9 => (q[1], q[5]), 0.5 => (q[2], q[4])], truth[2][1])
        @test_throws ArgumentError wis(fc, truth; intervals = [0.8, 0.8])
        Zt = StateSpaceSet(zeros(4, size(Array(fc; var = :z), 1)))
        @test all(isfinite, Matrix(wis(fc, Zt, :z))) &&
              all(isfinite, Matrix(crps(fc, Zt, :z)))
        @test Matrix(crps(fc, truth; transform = x -> 2x + 1)) ≈ 2 .* cs
        # without a predictive, the quantiles are those of the transformed trajectories, and
        # any transform works
        sq(x) = (x - 0.1)^2
        pw = [0.25, 0.5, 0.75]
        @test Matrix(wis(fc, truth; intervals = [0.5], transform = sq))[2, 1] ≈
              wis(pw, quantile(sq.(Y[1, 2, :]), pw), sq(0.0))
        @test_throws DimensionMismatch crps(fc, zeros(4))     # a vector is one variable
        @test_throws ArgumentError wis(fc, truth, :x)
        @test_throws ArgumentError crps(fc, truth, :x)
    end

    @testset "the outcomes must match the scored times" begin
        # sol includes t0: four outcomes for five times is the common slip
        err = try
            wis(sol, truth)
        catch e
            e
        end
        @test err isa DimensionMismatch && occursin("sol(1:h)", err.msg)
        @test_throws DimensionMismatch crps(sol, truth)
        @test_throws DimensionMismatch wis(fc, StateSpaceSet(zeros(4, 3)))
        @test size(Matrix(crps(fc(1:2), StateSpaceSet(zeros(2, 2))))) == (2, 2)
    end
end
