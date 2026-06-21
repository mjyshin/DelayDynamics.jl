using DelayDynamics
using Random
using Test

@testset "DelayDynamicalSystem + trajectory" begin
    Random.seed!(20260525)

    # Synthetic 2-D AR-ish data, N×M (samples × features) layout
    n_vars, N = 2, 100
    t = range(0, 4π, length = N)
    y = hcat(sin.(t) .+ 0.05randn(N), cos.(t) .+ 0.05randn(N))   # N×M

    @testset "user-stated flow with StateSpaceSet input" begin
        y_sss = StateSpaceSet(y)
        emb = Embedding(y_sss, 3; reducer_phase = :pca, pratio = 0.99)
        @test emb isa Embedding
        @test emb.z isa StateSpaceSet
        @test length(emb.z) > 0

        prop = Propagator(
            emb.z, y_sss;
            prop_mode = :joint, vars = 1:2, Δt = 1,
            heteroscedastic = false, progress = false
        )
        @test prop isa JointDataPropagator

        dyn = Dynamics(prop, emb.encoder)
        @test dyn isa DataDynamics

        sys = DynamicalSystem(dyn, y_sss)
        @test sys isa DelayDynamicalSystem
        @test length(sys) == 1

        horizon = 5
        sol = trajectory(sys, horizon; trajectories = 4)
        @test sol isa EnsembleDelaySolution
        @test sol isa DelaySolution                             # abstract parent
        @test length(sol) == 4                                  # n_trajectories
        @test length(sol.t) == horizon + 1                      # includes IC at t=0

        # 3D-array storage: (D, n_t, n_traj) — dims × time × trajectory
        @test size(sol.y) == (2, horizon + 1, 4)
        @test size(sol.z) == (outdim(emb.encoder), horizon + 1, 4)
        @test sol.t == 0:horizon
        @test sol.vars == [1, 2]

        # Per-trajectory slice: sol[k] → DiscreteDelaySolution (zero-copy)
        slice = sol[2]
        @test slice isa DiscreteDelaySolution
        @test slice isa DelaySolution                           # abstract parent
        @test slice.y isa DiscreteDataSolution
        @test slice.y isa DataSolution                          # abstract parent
        @test slice.z isa DiscretePhaseSolution
        @test slice.z isa PhaseSolution                         # abstract parent
        @test length(slice.y) == horizon + 1
        @test dimension(slice.y) == 2
        @test dimension(slice.z) == outdim(emb.encoder)

        # Time slice: sol(t) → ensemble of SVectors at time t
        ens = sol(0)
        @test length(ens.y) == 4                                # n_traj
        @test length(ens.y[1]) == 2                             # Ny
        @test ens.t == 0

        # Chained: sol[i](t) → single point at time t
        pt = sol[3](2)
        @test length(pt.y) == 2                                 # Ny
        @test length(pt.z) == outdim(emb.encoder)               # Nz
        @test pt.t == 2

        # After trajectory, current_state returns latest per-trajectory state.
        snap = current_state(sys)
        @test length(snap.y) == 4
        @test length(snap.z) == 4
        for k in 1:4
            # (D, n_t, n_traj) layout: last time step is dim-2 end
            @test snap.z[k] ≈ Vector(getfield(sol, :_z)[:, end, k])
            @test snap.y[k] ≈ Vector(getfield(sol, :_y)[:, end, k])
        end

        @test Vector(sol[1](horizon).z) ≈ snap.z[1]
    end

    @testset "StateSpaceSet input (samples × dims)" begin
        y_sss = StateSpaceSet(y)   # y is N×M; SSS treats rows as samples
        @test y_sss isa StateSpaceSet

        emb = Embedding(y_sss, 3; reducer_phase = :pca, pratio = 0.99)

        prop = Propagator(
            emb.z, y_sss;
            prop_mode = :delta, vars = 1:2, Δt = 1,
            heteroscedastic = false, progress = false
        )
        @test prop isa DataDeltaPropagator

        sys = DynamicalSystem(Dynamics(prop, emb.encoder), y_sss)
        sol = trajectory(sys, 3; trajectories = 2)
        @test sol isa EnsembleDelaySolution && sol isa DelaySolution
        @test length(sol) == 2
        @test length(sol.t) == 4
    end

    @testset "step! advances all trajectories" begin
        y_sss2 = StateSpaceSet(y)
        emb = Embedding(y_sss2, 3; reducer_phase = :pca, pratio = 0.99)
        prop = Propagator(
            emb.z, y_sss2;
            prop_mode = :delta, vars = 1:2, Δt = 1,
            heteroscedastic = false, progress = false
        )
        sys = DynamicalSystem(Dynamics(prop, emb.encoder), y_sss2; trajectories = 3)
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
end
