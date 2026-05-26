using DelayForecasts
using Random
using Test

@testset "WIS over Trajectories" begin
    Random.seed!(9)
    n_vars, n = 2, 80
    t = range(0, 4π, length=n)
    Y = vcat(sin.(t)' .+ 0.05randn(n)', cos.(t)' .+ 0.05randn(n)')

    emb = embed(Y, 3, 1; reduce_phase=:pca, pratio=0.99)
    prop = Propagator(emb.z, emb.y; method=:delta,
                      vars=1:2, Δt=1,
                      heteroscedastic=false, progress=false)
    dyn = Dynamics(prop, emb.encoder)
    sys = DynamicalSystem(dyn, Y)
    traj = trajectory(sys, 4; trajectories=12)

    @testset "interval_score primitive" begin
        @test DelayForecasts.interval_score(0.0, -1.0, 1.0, 0.5) ≈ 2.0
        @test DelayForecasts.interval_score(2.0, -1.0, 1.0, 0.5) ≈ 2.0 + 2/0.5 * (2.0 - 1.0)
        @test DelayForecasts.interval_score(0.5, 1.0, 1.0, 1.0) ≈ 0.5
        @test_throws ArgumentError DelayForecasts.interval_score(0.0, 1.0, 0.0, 0.5)
        @test_throws ArgumentError DelayForecasts.interval_score(0.0, 0.0, 1.0, 1.0)
    end

    @testset "wis(y_true, traj) on a matrix of true values" begin
        # y_true has shape (Do × T) where Do = 2 (data vars), T = horizon + 1 (IC + 4 steps)
        y_true = zeros(2, length(traj.t))
        ws = wis(y_true, traj; what=:y, sig=[0.5, 0.9])
        @test size(ws) == (2, length(traj.t))
        @test all(>=(0), ws)
        @test all(isfinite, ws)
    end

    @testset "wis(y_true_vec, traj) for one variable" begin
        y_true_v = zeros(length(traj.t))
        ws = wis(y_true_v, traj; what=:y, var=1, sig=[0.5, 0.9])
        @test length(ws) == length(traj.t)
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
