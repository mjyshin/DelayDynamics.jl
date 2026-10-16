using DelayDynamics
using DelayDynamics: AbstractDelaySolution, JointPropagator, DelayDynamicalSystem
using DelayDynamics.DynamicalSystemsBase.StateSpaceSets: SVector
using Random
using Test

@testset "DelayDynamicalSystem + trajectory" begin
    Random.seed!(20260525)

    # Synthetic 2-D AR-ish data, N×M (samples × features) layout
    n_vars, N = 2, 100
    t = range(0, 4π, length = N)
    y = hcat(sin.(t) .+ 0.05randn(N), cos.(t) .+ 0.05randn(N))   # N×M

    # Shared Embedding→Propagator→Dynamics build — every testset below fits the same
    # pipeline off the same `y`, differing only in `prop_mode` and what it does with the
    # result afterward.
    _build(prop_mode) = begin
        y_sss = StateSpaceSet(y)
        emb = Embedding(y_sss, 3; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))
        prop = Propagator(
            emb.z, y_sss; prop_mode, propagate = 1:2, dt = 1, noise = Homoscedastic())
        dyn = Dynamics(emb, prop)
        return y_sss, emb, prop, dyn
    end

    @testset "user-stated flow with StateSpaceSet input" begin
        y_sss, emb, prop, dyn = _build(JointMode())
        @test emb isa Embedding
        @test emb.z isa StateSpaceSet
        @test length(emb.z) > 0
        @test prop isa JointPropagator{<:Any,
            <:Propagator{
                <:Any, DeltaMode, DelayDynamics.DataOutput, DelayDynamics.PhaseInput}}
        @test (dyn isa Dynamics && dyn.decoder === nothing)

        sys = DynamicalSystem(dyn, y_sss)
        @test sys isa DelayDynamicalSystem
        @test length(sys) == 1

        horizon = 5
        sol = trajectory(sys, horizon; trajectories = 4)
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

        # After trajectory, current_state returns latest per-trajectory state.
        snap = current_state(sys)
        @test length(snap.y) == 4
        @test length(snap.z) == 4
        for k in 1:4
            # (D, n_t, n_traj) layout: last time step is dim-2 end
            @test snap.z[k] ≈ Vector(Array(sol; var = :z)[:, end, k])
            @test snap.y[k] ≈ Vector(Array(sol)[:, end, k])
        end

        @test Vector(sol.u[1](horizon).z) ≈ snap.z[1]
    end

    @testset "StateSpaceSet input (samples × dims)" begin
        y_sss, emb, prop, dyn = _build(DeltaMode())   # y is N×M; SSS treats rows as samples
        @test y_sss isa StateSpaceSet
        @test prop isa Propagator{
            <:Any, DeltaMode, DelayDynamics.DataOutput, DelayDynamics.PhaseInput}

        sys = DynamicalSystem(dyn, y_sss)
        sol = trajectory(sys, 3; trajectories = 2)
        @test sol isa EnsembleDelaySolution
        @test length(sol.u) == 2
        @test length(sol.t) == 4
    end

    @testset "step! advances all trajectories" begin
        y_sss, emb, prop, dyn = _build(DeltaMode())
        sys = DynamicalSystem(dyn, y_sss; trajectories = 3)
        @test length(sys) == 3
        @test current_time(sys) == 0

        snap0 = current_state(sys)
        step!(sys)
        @test current_time(sys) == 1
        snap1 = current_state(sys)
        @test length(snap1.y) == 3
        @test length(snap1.z) == 3
        @test any(snap0.z[k] != snap1.z[k] for k in 1:3)

        reinit!(sys)
        @test current_time(sys) == 0
        snap_r = current_state(sys)
        for k in 1:3
            @test snap_r.z[k] ≈ snap0.z[k]
        end
    end

    @testset "sys.rng: reproducibility and per-trajectory independence" begin
        # Regression tests for the bug where sys.rng was accepted but never read by the
        # step path (step.jl's rand() calls fell through to Random.default_rng()).
        y_sss, emb, prop, dyn = _build(DeltaMode())

        @testset "same seed -> bit-identical trajectories, across independent constructions" begin
            sys1 = DynamicalSystem(dyn, y_sss; rng = MersenneTwister(42))
            sol1 = trajectory(sys1, 5; trajectories = 4)

            sys2 = DynamicalSystem(dyn, y_sss; rng = MersenneTwister(42))
            sol2 = trajectory(sys2, 5; trajectories = 4)

            @test Array(sol1; var = :y) == Array(sol2; var = :y)
            @test Array(sol1; var = :z) == Array(sol2; var = :z)
        end

        @testset "different trajectories in one ensemble are not identical draws" begin
            sys = DynamicalSystem(dyn, y_sss; rng = MersenneTwister(7))
            sol = trajectory(sys, 5; trajectories = 5)
            Y = Array(sol; var = :y)   # (D, n_t, n_traj)
            for i in 1:4, j in (i + 1):5

                @test Y[:, :, i] != Y[:, :, j]
            end
        end

        @testset "reinit!/trajectory without a new rng gives a fresh realization" begin
            sys = DynamicalSystem(dyn, y_sss; rng = MersenneTwister(11))
            sol_a = trajectory(sys, 5; trajectories = 3)
            sol_b = trajectory(sys, 5; trajectories = 3)   # same sys, no rng= passed
            @test Array(sol_a; var = :y) != Array(sol_b; var = :y)
        end

        @testset "reinit!(sys; rng=...) reseeds deterministically" begin
            sys = DynamicalSystem(dyn, y_sss; rng = MersenneTwister(1))
            trajectory(sys, 5; trajectories = 3)   # burn some draws
            reinit!(sys; rng = MersenneTwister(99))
            sol_a = trajectory(sys, 5; trajectories = 3)

            sys2 = DynamicalSystem(dyn, y_sss; rng = MersenneTwister(1))
            trajectory(sys2, 5; trajectories = 3)
            reinit!(sys2; rng = MersenneTwister(99))
            sol_b = trajectory(sys2, 5; trajectories = 3)

            @test Array(sol_a; var = :y) == Array(sol_b; var = :y)
        end
    end

    @testset "EnsembleThreads: opt-in, same results as EnsembleSerial" begin
        dyn_t = Dynamics(StateSpaceSet(y), 3, 1; reduce_phase = PCAReducer(pratio = 0.99),
            propagator = PropagatorOptions(; dt = 1, noise = Homoscedastic(), iterations = 5))
        sys = DynamicalSystem(dyn_t, StateSpaceSet(y))
        @test sys.ensemble isa EnsembleSerial
        @test_throws ArgumentError DynamicalSystem(dyn_t, StateSpaceSet(y);
            ensemble = DelayDynamics.SciMLBase.EnsembleDistributed())

        # Bitwise equality across thread counts needs threads, so run it with 2 of them.
        # 300 trajectories give two prediction batches (_POINT_BATCH = 256).
        script = """
        using DelayDynamics, LinearAlgebra, Random
        BLAS.set_num_threads(1)
        Threads.nthreads() == 2 || exit(2)
        t = range(0, 4π, length = 100)
        y = StateSpaceSet(hcat(sin.(t), cos.(t)) .+ 0.05 .* randn(Xoshiro(1), 100, 2))
        gp = (; noise = Homoscedastic(), iterations = 5)
        dyn = Dynamics(y, 3, 1; reduce_phase = PCAReducer(pratio = 0.99),
            propagator = PropagatorOptions(; dt = 1, correlate = ResidualCopula(), gp...))
        dyn_p = Dynamics(y, 3, 1; reduce_phase = PCAReducer(pratio = 0.99),
            prop_space = PhaseSpace(), propagator = PropagatorOptions(; dt = 1, gp...),
            decoder = DecoderOptions(; gp...))
        same = map((dyn, dyn_p)) do d
            sys = DynamicalSystem(d, y; trajectories = 300)
            function run(alg)
                sys.ensemble = alg
                reinit!(sys; rng = Xoshiro(7))
                step!(sys, 3)
                return deepcopy(current_state(sys))
            end
            run(EnsembleSerial()) == run(EnsembleThreads())
        end
        exit(all(same) ? 0 : 1)
        """
        cmd = `$(Base.julia_cmd()) --threads=2 --project=$(Base.active_project()) -e $script`
        @test success(pipeline(cmd; stderr = stdout))
    end
end
