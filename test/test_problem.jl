using DelayDynamics
using Random
using Test

@testset "DiscreteProblem + EnsembleProblem (SciML path)" begin
    Random.seed!(20260525)

    n_vars, N = 2, 80
    t = range(0, 4π, length = N)
    y = StateSpaceSet(hcat(sin.(t) .+ 0.05randn(N), cos.(t) .+ 0.05randn(N)))   # N×M → SSS

    emb = Embedding(y, 3; reducer_phase = :pca, pratio = 0.99)
    prop = Propagator(
        emb.z, y; prop_mode = :delta, vars = 1:2, Δt = 1,
        heteroscedastic = false, progress = false
    )
    dyn = Dynamics(prop, emb.encoder)

    @testset "DiscreteProblem(dyn, y0, tspan)" begin
        prob = DiscreteProblem(dyn, y, (0, 4))
        @test prob isa DiscreteProblem
        @test prob.tspan == (0, 4)
    end

    @testset "DiscreteProblem(dyn, y0, horizon::Int) accepts a single Int" begin
        prob = DiscreteProblem(dyn, y, 5)
        @test prob.tspan == (0, 5)
    end

    @testset "EnsembleProblem(prob_disc) + solve(prob_ens; trajectories=N)" begin
        prob_disc = DiscreteProblem(dyn, y, 4)
        prob_ens = EnsembleProblem(prob_disc)
        @test prob_ens isa EnsembleProblem
        sol = solve(prob_ens; trajectories = 3)
        @test sol isa EnsembleDelaySolution && sol isa DelaySolution
        @test length(sol) == 3
        @test size(sol.y, 3) == 3       # n_traj is dim 3
        @test size(sol.y, 2) == 5       # n_t is dim 2 (0:4 → 5 points)
        @test sol.t == 0:4
        @test sol.elapsedTime ≥ 0.0
        @test sol.converged == true
        # Per-trajectory slice → DiscreteDelaySolution
        s1 = sol[1]
        @test s1 isa DiscreteDelaySolution && s1 isa DelaySolution
        @test length(s1) == 5
        @test s1(2).y isa SVector
    end

    @testset "solve(prob_disc) — single trajectory" begin
        prob_disc = DiscreteProblem(dyn, y, 4)
        sol = solve(prob_disc)
        @test sol isa DiscreteDelaySolution && sol isa DelaySolution
        @test length(sol) == 5           # time steps (0:4)
        @test length(sol.t) == 5
        @test size(Matrix(sol.y)) == (2, 5)   # (D, n_t)
    end

    @testset "DynamicalSystem(prob_disc) bridge" begin
        prob_disc = DiscreteProblem(dyn, y, 3)
        sys = DynamicalSystem(prob_disc)
        @test sys isa DelayDynamicalSystem
        sol = trajectory(sys, 3; trajectories = 2)
        @test sol isa EnsembleDelaySolution && sol isa DelaySolution
    end
end
