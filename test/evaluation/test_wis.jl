using DelayDynamics
using Random
using Test

@testset "WIS over Trajectories" begin
    Random.seed!(9)
    n_vars, N = 2, 80
    t = range(0, 4π, length = N)
    y = hcat(sin.(t) .+ 0.05randn(N), cos.(t) .+ 0.05randn(N))   # N×M

    y_sss = StateSpaceSet(y)
    emb = Embedding(y_sss, 3; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))
    prop = Propagator(
        emb.z, y_sss; prop_mode = DeltaMode(),
        propagate = 1:2, dt = 1,
        noise = Homoscedastic(), iterations = 5
    )
    dyn = Dynamics(emb, prop)
    sys = DynamicalSystem(dyn, y_sss)
    sol = trajectory(sys, 4; trajectories = 12)

    @testset "interval_score primitive" begin
        @test DelayDynamics.interval_score(0.0, -1.0, 1.0, 0.5) ≈ 2.0
        @test DelayDynamics.interval_score(2.0, -1.0, 1.0, 0.5) ≈
              2.0 + 2 / 0.5 * (2.0 - 1.0)
        @test DelayDynamics.interval_score(0.5, 1.0, 1.0, 1.0) ≈ 0.5
        @test_throws ArgumentError DelayDynamics.interval_score(0.0, 1.0, 0.0, 0.5)
        @test_throws ArgumentError DelayDynamics.interval_score(0.0, 0.0, 1.0, 1.0)
    end

    @testset "wis(x_true, sol) on a StateSpaceSet of true values" begin
        x_true = StateSpaceSet(zeros(length(sol.t), 2))   # T × Do
        ws = wis(x_true, sol; sig = [0.5, 0.9])
        @test size(Matrix(ws)) == (length(sol.t), 2)
        @test all(>=(0), Matrix(ws))
        @test all(isfinite, Matrix(ws))
        # raw 3D array dispatch produces the same result
        ws2 = wis(x_true, Array(sol; var = :y); sig = [0.5, 0.9])
        @test Matrix(ws) ≈ Matrix(ws2)
    end

    @testset "wis(x_true_vec, Array(sol; var = :y)[v,:,:]) for one variable" begin
        x_true_v = zeros(length(sol.t))
        ws = wis(x_true_v, Array(sol; var = :y)[1, :, :]; sig = [0.5, 0.9])
        @test ws isa Vector{Float64}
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
