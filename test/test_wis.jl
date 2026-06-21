using DelayDynamics
using Random
using Test

@testset "WIS over Trajectories" begin
    Random.seed!(9)
    n_vars, N = 2, 80
    t = range(0, 4π, length = N)
    y = hcat(sin.(t) .+ 0.05randn(N), cos.(t) .+ 0.05randn(N))   # N×M

    y_sss = StateSpaceSet(y)
    emb = Embedding(y_sss, 3; reducer_phase = :pca, pratio = 0.99)
    prop = Propagator(
        emb.z, y_sss; prop_mode = :delta,
        vars = 1:2, Δt = 1,
        heteroscedastic = false, progress = false
    )
    dyn = Dynamics(prop, emb.encoder)
    sys = DynamicalSystem(dyn, y_sss)
    sol = trajectory(sys, 4; trajectories = 12)

    @testset "interval_score primitive" begin
        @test DelayDynamics.interval_score(0.0, -1.0, 1.0, 0.5) ≈ 2.0
        @test DelayDynamics.interval_score(2.0, -1.0, 1.0, 0.5) ≈ 2.0 + 2 / 0.5 * (2.0 - 1.0)
        @test DelayDynamics.interval_score(0.5, 1.0, 1.0, 1.0) ≈ 0.5
        @test_throws ArgumentError DelayDynamics.interval_score(0.0, 1.0, 0.0, 0.5)
        @test_throws ArgumentError DelayDynamics.interval_score(0.0, 0.0, 1.0, 1.0)
    end

    @testset "wis(y_true, sol) on a Do×T matrix of true values" begin
        y_true = zeros(2, length(sol.t))   # Do × T
        ws = wis(y_true, sol; what = :y, sig = [0.5, 0.9])
        @test size(ws) == (2, length(sol.t))   # Do × T output
        @test all(>=(0), ws)
        @test all(isfinite, ws)
    end

    @testset "wis(y_true_vec, sol) for one variable" begin
        y_true_v = zeros(length(sol.t))
        ws = wis(y_true_v, sol; what = :y, var = 1, sig = [0.5, 0.9])
        @test length(ws) == length(sol.t)
        @test all(>=(0), ws)
    end

    @testset "wis on raw quantile vectors" begin
        m = 1.0
        α = [0.2, 0.5]
        l = [0.99, 0.999]
        u = [1.01, 1.001]
        ws = wis(1.0, m, l, u, α)
        @test ws ≥ 0
        @test ws < 0.1
    end
end
