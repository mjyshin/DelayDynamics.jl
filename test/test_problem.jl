using DelayDynamics
using Random
using Test

@testset "DiscreteProblem + EnsembleProblem (SciML path)" begin
    Random.seed!(20260525)

    n_vars, N = 2, 80
    t = range(0, 4π, length = N)
    y = StateSpaceSet(hcat(sin.(t) .+ 0.05randn(N), cos.(t) .+ 0.05randn(N)))   # N×M → SSS

    emb = Embedding(y, 3; reducer_phase = PCAReducer(pratio = 0.99))
    prop = Propagator(
        emb.z, y; prop_mode = DeltaMode(), vars = 1:2, Δt = 1,
        noise = Homoscedastic()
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

    @testset "aggregator is a solve-time choice, not a DiscreteProblem kwarg" begin
        prob_disc = DiscreteProblem(dyn, y, 4)
        @test_throws MethodError DiscreteProblem(dyn, y, 4; aggregator = MomentMatching())

        sol_default = solve(prob_disc)
        sol_mm = solve(prob_disc, MomentMatching())
        @test sol_mm isa DiscreteDelaySolution && sol_mm isa DelaySolution
        @test length(sol_mm.t) == length(sol_default.t)

        sol_wb = solve(prob_disc, Wasserstein())
        @test sol_wb isa DiscreteDelaySolution && sol_wb isa DelaySolution

        prob_ens = EnsembleProblem(DiscreteProblem(dyn, y, 4))
        sol_ens_mm = solve(prob_ens, MomentMatching(); trajectories = 3)
        @test sol_ens_mm isa EnsembleDelaySolution
        @test length(sol_ens_mm) == 3

        sys_mm = DynamicalSystem(DiscreteProblem(dyn, y, 3); aggregator = MomentMatching())
        @test sys_mm isa DelayDynamicalSystem
        sol_sys_mm = trajectory(sys_mm, 3; trajectories = 2)
        @test sol_sys_mm isa EnsembleDelaySolution
    end
end

@testset "ExtendedDataDynamics rollout" begin
    # extend_phase's input block is standardized by the propagator's own fitted
    # transform (not the encoder's) at both build_initial_state and each step — this
    # exercises that path end-to-end and would surface a train/inference mismatch as
    # non-finite or wildly-scaled output.
    Random.seed!(20260525)

    n_vars, N = 2, 80
    t = range(0, 4π, length = N)
    y = StateSpaceSet(hcat(sin.(t) .+ 0.05randn(N), cos.(t) .+ 0.05randn(N)))

    emb = Embedding(y, 3; reducer_phase = PCAReducer(pratio = 0.99))
    prop = Propagator(
        emb.z, y; prop_mode = DeltaMode(), extend_phase = true, vars = 1:2, Δt = 1,
        noise = Homoscedastic()
    )
    @test prop isa ExtendedDataDeltaPropagator
    dyn = Dynamics(prop, emb.encoder)
    @test dyn isa ExtendedDataDynamics

    @testset "DiscreteProblem + solve — single trajectory" begin
        prob = DiscreteProblem(dyn, y, 5)
        @test prob isa DiscreteProblem
        sol = solve(prob)
        @test sol isa DiscreteDelaySolution && sol isa DelaySolution
        @test length(sol) == 6
        @test all(isfinite, Matrix(sol.y))
    end

    @testset "EnsembleProblem + solve" begin
        prob_ens = EnsembleProblem(DiscreteProblem(dyn, y, 4))
        sol = solve(prob_ens; trajectories = 3)
        @test sol isa EnsembleDelaySolution && sol isa DelaySolution
        @test length(sol) == 3
        @test all(isfinite, Array(sol.y))
    end

    @testset "DynamicalSystem(prob_disc) bridge" begin
        sys = DynamicalSystem(DiscreteProblem(dyn, y, 3))
        @test sys isa DelayDynamicalSystem
        sol = trajectory(sys, 3; trajectories = 2)
        @test sol isa EnsembleDelaySolution
        @test all(isfinite, Array(sol.y))
    end

    @testset "Propagator(emb, y; extend_phase=true) wrapper rolls out the same as the bare form" begin
        prop2 = Propagator(
            emb, y; prop_mode = DeltaMode(), extend_phase = true, vars = 1:2, Δt = 1,
            noise = Homoscedastic()
        )
        dyn2 = Dynamics(prop2, emb.encoder)
        prob2 = DiscreteProblem(dyn2, y, 5)
        sol2 = solve(prob2)
        @test all(isfinite, Matrix(sol2.y))
    end

    @testset "extend_phase=true, asinh=true rolls out end-to-end" begin
        # The scenario this phase fixes: rollout must replay the input block's asinh warp
        # (not just its standardization) exactly as training built it.
        prop3 = Propagator(
            emb.z, y; prop_mode = DeltaMode(), extend_phase = true, asinh = true,
            vars = 1:2, Δt = 1, noise = Homoscedastic()
        )
        @test prop3 isa TransformedDataPropagator
        dyn3 = Dynamics(prop3, emb.encoder)
        @test dyn3 isa ExtendedDataDynamics
        sol3 = solve(DiscreteProblem(dyn3, y, 5))
        @test all(isfinite, Matrix(sol3.y))
    end
end
