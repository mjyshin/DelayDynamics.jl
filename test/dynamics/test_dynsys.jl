using DelayDynamics
using DelayDynamics: AbstractDelaySolution, JointPropagator, ModePropagator,
                     DelayDynamicalSystem
using DelayDynamics.DynamicalSystemsBase: DiscreteTimeDynamicalSystem, isdeterministic,
                                          dynamic_rule, current_parameters, set_state!,
                                          ParallelDynamicalSystem
using Random
using Test
include("../helpers.jl")

@testset "DelayDynamicalSystem + trajectory" begin
    Random.seed!(20260525)

    # Synthetic 2-D AR-ish data, N×M (samples × features) layout
    n_vars, N = 2, 100
    t = range(0, 4π, length = N)
    y = hcat(sin.(t) .+ 0.05randn(N), cos.(t) .+ 0.05randn(N))   # N×M

    # Every testset fits the same pipeline off the same `y`, differing only in `mode`
    _build(mode) = begin
        y_sss = StateSpaceSet(y)
        emb = Embedding(y_sss, 3; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))
        prop = Propagator(
            emb.z, y_sss; mode, predict = 1:2, dt = 1, noise = Homoscedastic(),
            iterations = 5)
        dyn = DelayMap(emb, prop)
        return y_sss, emb, prop, dyn
    end

    @testset "the DynamicalSystems interface: one trajectory, state z" begin
        y_sss, emb, prop, dyn = _build(JointMode())
        @test prop.core isa JointPropagator{<:Any,
            <:ModePropagator{
                <:Any, DeltaMode, DelayDynamics.DataOutput, DelayDynamics.PhaseInput}}
        P = outdim(emb.encoder)
        ds = DynamicalSystem(dyn, y_sss; rng = Xoshiro(1))
        @test ds isa DelayDynamicalSystem && ds isa DiscreteTimeDynamicalSystem
        @test current_state(ds) isa Vector{Float64} && length(current_state(ds)) == P
        @test dimension(ds) == P
        @test current_state(ds) == initial_state(ds) == Vector(emb.z[end])
        @test current_time(ds) == initial_time(ds) == 0
        @test !isdeterministic(ds) && dynamic_rule(ds) === dyn
        @test current_parameters(ds) === nothing
        @test sprint(show, MIME"text/plain"(), ds) isa String

        step!(ds)
        @test current_time(ds) == 1 && current_state(ds) != initial_state(ds)
        step!(ds, 2)
        @test current_time(ds) == 3
        reinit!(ds)
        @test current_time(ds) == 0 && current_state(ds) == initial_state(ds)

        # trajectory: phase points from the initial condition, with absolute times
        step!(ds, 4)
        Z, ts = trajectory(ds, 5)
        @test Z isa StateSpaceSet && length(Z) == 6 && dimension(Z) == P
        @test ts == 0:5 && current_time(ds) == 5
        @test Vector(Z[1]) == initial_state(ds) && Vector(Z[end]) == current_state(ds)
        Z2, ts2 = trajectory(ds, 4; Δt = 2, Ttr = 1, save_idxs = [1])
        @test ts2 == 1:2:5 && dimension(Z2) == 1 && length(Z2) == 3
        Z3, ts3 = trajectory(ds, 3; t0 = 7)
        @test ts3 == 7:10 && current_time(ds) == 10 && initial_time(ds) == 7

        # A new data history restarts it; z alone does not
        y0 = StateSpaceSet(y[1:50, :])
        reinit!(ds, y0; t0 = 0)
        @test initial_state(ds) ≈ Vector(predict(emb, y0)[end])
        @test_throws "a Vector is a phase point" reinit!(ds, randn(2))
        @test_throws "t0 must be ≥ 0" reinit!(ds; t0 = -1)
        @test_throws "t0 must be ≥ 0" DynamicalSystem(dyn, y_sss; t0 = -1)
        @test_throws "t0 must be ≥ 0" DiscreteProblem(dyn, y_sss, (-1, 3))
        @test_throws "not z alone" set_state!(ds, current_state(ds))
        @test_throws "solve(EnsembleProblem" ParallelDynamicalSystem(ds, [randn(P)])
        @test_throws "a Vector is a phase point" DynamicalSystem(dyn, randn(2))
        @test_throws "z0 starts only a filter_phase = false" DynamicalSystem(
            dyn, y_sss; z0 = Vector(emb.z[end]))
    end

    @testset "ensemble solutions" begin
        y_sss, emb, prop, dyn = _build(JointMode())
        horizon = 5
        sol = solve(EnsembleProblem(DiscreteProblem(dyn, y_sss, horizon)); trajectories = 4)
        @test sol isa EnsembleDelaySolution
        @test sol isa AbstractDelaySolution                     # abstract parent
        @test length(sol.u) == 4                                  # n_trajectories
        @test length(sol.t) == horizon + 1                      # includes IC at t=0

        # 3D-array storage: (D, n_t, n_traj) — dims × time × trajectory
        @test size(Array(sol; var = :y)) == (2, horizon + 1, 4)
        @test size(Array(sol; var = :z)) == (outdim(emb.encoder), horizon + 1, 4)
        @test sol.t == 0:horizon
        @test sol.save_idxs == [1, 2]

        # Per-trajectory solution: sol.u[k] → DelaySolution with StateSpaceSet y, z
        slice = sol.u[2]
        @test slice isa DelaySolution
        @test slice isa AbstractDelaySolution                   # abstract parent
        @test slice.y isa StateSpaceSet
        @test slice.z isa StateSpaceSet
        @test Matrix(slice.y) == permutedims(Array(sol)[:, :, 2])
        @test length(slice.y) == horizon + 1
        @test dimension(slice.y) == 2
        @test dimension(slice.z) == outdim(emb.encoder)

        # Time slice: sol(t) → ensemble of SVectors at time t
        ens = sol(0)
        @test length(ens.y) == 4                                # n_traj
        @test length(ens.y[1]) == 2                             # Ny
        @test ens.t == 0

        # Chained: sol.u[i](t) → single point at time t
        pt = sol.u[3](2)
        @test length(pt.y) == 2                                 # Ny
        @test length(pt.z) == outdim(emb.encoder)               # Nz
        @test pt.t == 2
    end

    @testset "rng: reproducibility and per-trajectory independence" begin
        y_sss, emb, prop, dyn = _build(DeltaMode())
        prob = DiscreteProblem(dyn, y_sss, 5)
        ens(rng; n = 4) = solve(EnsembleProblem(prob); trajectories = n, rng)

        @testset "same seed -> bit-identical rollouts" begin
            @test Array(ens(MersenneTwister(42))) == Array(ens(MersenneTwister(42)))
            Z1, _ = trajectory(DynamicalSystem(dyn, y_sss; rng = MersenneTwister(42)), 5)
            Z2, _ = trajectory(DynamicalSystem(dyn, y_sss; rng = MersenneTwister(42)), 5)
            @test Matrix(Z1) == Matrix(Z2)
        end

        @testset "different trajectories in one ensemble are not identical draws" begin
            Y = Array(ens(MersenneTwister(7); n = 5); var = :y)   # (D, n_t, n_traj)
            for i in 1:4, j in (i + 1):5

                @test Y[:, :, i] != Y[:, :, j]
            end
        end

        @testset "trajectory without a new rng gives a fresh realization" begin
            ds = DynamicalSystem(dyn, y_sss; rng = MersenneTwister(11))
            @test Matrix(trajectory(ds, 5)[1]) != Matrix(trajectory(ds, 5)[1])
        end

        @testset "reinit!(ds; rng) reseeds deterministically" begin
            run(seed) = begin
                ds = DynamicalSystem(dyn, y_sss; rng = MersenneTwister(1))
                trajectory(ds, 5)   # burn some draws
                reinit!(ds; rng = MersenneTwister(seed))
                step!(ds, 5)
                current_state(ds)
            end
            @test run(99) == run(99)
        end
    end

    @testset "EnsembleThreads: opt-in" begin
        dyn_t = fit_map(StateSpaceSet(y), 3, 1;
            embedding = (; reduce_phase = PCAReducer(pratio = 0.99)),
            propagator = (; dt = 1, noise = Homoscedastic(), iterations = 5))
        prob = EnsembleProblem(DiscreteProblem(dyn_t, StateSpaceSet(y), 3))
        @test_throws ArgumentError solve(
            prob, DelayDynamics.SciMLBase.EnsembleDistributed(); trajectories = 2)
    end
end
