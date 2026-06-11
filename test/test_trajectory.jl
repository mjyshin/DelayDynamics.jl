using DelayDynamics
using Random
using Test

@testset "DelayDynamicalSystem + trajectory" begin
    Random.seed!(20260525)

    # Synthetic 2-D AR-ish data, N×M (samples × features) layout
    n_vars, n = 2, 100
    t = range(0, 4π, length = n)
    Ymat = hcat(sin.(t) .+ 0.05randn(n), cos.(t) .+ 0.05randn(n))   # N×M

    @testset "user-stated flow with Matrix input" begin
        emb = Embedding(Ymat, 3; reduce_phase = :pca, pratio = 0.99)
        @test emb isa Embedding
        @test emb.z isa StateSpaceSet
        @test length(emb.z) > 0

        prop = Propagator(
            emb.z, Ymat;
            method = :joint, vars = 1:2, Δt = 1,
            heteroscedastic = false, progress = false
        )
        @test prop isa JointDataPropagator

        dyn = Dynamics(prop, emb.encoder)
        @test dyn isa DataDynamics

        sys = DynamicalSystem(dyn, Ymat)
        @test sys isa DelayDynamicalSystem
        @test length(sys) == 1

        horizon = 5
        sol = trajectory(sys, horizon; trajectories = 4)
        @test sol isa DelayEnsembleSolution
        @test length(sol) == 4                     # n_trajectories
        @test length(sol.t) == horizon + 1         # includes IC at t=0

        # 3D-array storage
        @test size(sol.y) == (horizon + 1, 2, 4)               # (n_t, Ny, n_traj)
        @test size(sol.z) == (horizon + 1, outdim(emb.encoder), 4)
        @test sol.t == 0:horizon
        @test sol.vars == [1, 2]

        # Per-trajectory slice: sol[i] → DelaySolution (zero-copy view)
        slice = sol[2]
        @test slice isa DelaySolution
        @test slice.y isa StateSpaceSet
        @test slice.z isa StateSpaceSet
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
            @test snap.z[k] ≈ Vector(sol.z[end, :, k])
            @test snap.y[k] ≈ Vector(sol.y[end, :, k])
        end

        @test Vector(sol[1](horizon).z) ≈ snap.z[1]
    end

    @testset "StateSpaceSet input (samples × dims)" begin
        Y_sss = StateSpaceSet(Ymat)   # Ymat is N×M; SSS treats rows as samples
        @test Y_sss isa StateSpaceSet

        emb = Embedding(Y_sss, 3; reduce_phase = :pca, pratio = 0.99)

        prop = Propagator(
            emb.z, Y_sss;
            method = :delta, vars = 1:2, Δt = 1,
            heteroscedastic = false, progress = false
        )
        @test prop isa DataDeltaPropagator

        sys = DynamicalSystem(Dynamics(prop, emb.encoder), Y_sss)
        sol = trajectory(sys, 3; trajectories = 2)
        @test length(sol) == 2
        @test length(sol.t) == 4
    end

    @testset "step! advances all trajectories" begin
        emb = Embedding(Ymat, 3; reduce_phase = :pca, pratio = 0.99)
        prop = Propagator(
            emb.z, Ymat;
            method = :delta, vars = 1:2, Δt = 1,
            heteroscedastic = false, progress = false
        )
        sys = DynamicalSystem(Dynamics(prop, emb.encoder), Ymat; trajectories = 3)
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
