using DelayDynamics
using DelayDynamics: DelayDynamicalSystem
using Random
using Test

const DD = DelayDynamics

@testset "exogenous rows must come from yt" begin
    Random.seed!(20260525)
    N = 80
    t = range(0, 4π, length = N)
    y = StateSpaceSet(hcat(sin.(t) .+ 0.05randn(N), cos.(t) .+ 0.05randn(N)))
    emb = Embedding(y, 3; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))
    gp_kw = (; noise = Homoscedastic(), iterations = 5)
    prop = Propagator(
        emb, y; prop_mode = DeltaMode(), extend_phase = false,
        propagate = [1], dt = 1, gp_kw...)
    dyn = Dynamics(emb, prop)
    @test (dyn isa Dynamics && dyn.decoder === nothing)

    h = 4
    yt_ok = fill(NaN, 2, h)              # row 1 is modelled, so NaN there is allowed
    yt_ok[2, :] = range(-0.5, 0.5, length = h)

    @testset "constructor checks" begin
        @test_throws "row(s) [2] are not modelled" DynamicalSystem(dyn, y)
        @test_throws "row(s) [2] are not modelled" DiscreteProblem(dyn, y, h)

        yt_gap = copy(yt_ok)
        yt_gap[2, 3] = NaN
        @test_throws "yt is NaN at row 2, step 3" DynamicalSystem(dyn, y; yt = ColVecs(yt_gap))

        yt_missing = Matrix{Union{Missing, Float64}}(yt_ok)
        yt_missing[2, 2] = missing
        @test_throws "yt is NaN at row 2, step 2" DynamicalSystem(
            dyn, y; yt = ColVecs(yt_missing))

        yt_inf = copy(yt_ok)
        yt_inf[2, 1] = Inf
        @test_throws "infinite entry" DynamicalSystem(dyn, y; yt = ColVecs(yt_inf))

        @test_throws DimensionMismatch DynamicalSystem(dyn, y; yt = ColVecs(yt_ok[1:1, :]))
    end

    @testset "rollout takes exogenous rows from yt" begin
        sys = DynamicalSystem(dyn, y; yt = ColVecs(yt_ok), trajectories = 3)
        Y = Array(trajectory(sys, h))
        for k in 1:3
            @test Y[2, 2:end, k] == yt_ok[2, :]
            @test all(isfinite, Y[:, :, k])
        end
        # a StateSpaceSet `yt` gives the same rollout as the ColVecs one
        rollout(yt_k) = Array(trajectory(
            DynamicalSystem(dyn, y; yt = yt_k, trajectories = 3, rng = MersenneTwister(7)), h))
        @test rollout(StateSpaceSet(permutedims(yt_ok))) == rollout(ColVecs(yt_ok))
    end

    @testset "horizon longer than yt throws" begin
        sys = DynamicalSystem(dyn, y; yt = ColVecs(yt_ok))
        @test_throws DimensionMismatch trajectory(sys, h + 1)

        step!(sys, h)
        @test_throws "at step $(h + 1), ambient row(s) [2]" step!(sys)

        prob = DiscreteProblem(dyn, y, (5, 5 + h); yt = ColVecs(yt_ok))   # needs h columns
        @test all(isfinite, Matrix(solve(prob).y))
        @test_throws DimensionMismatch solve(remake(prob; tspan = (0, h + 1)))
    end

    @testset "paths that skip the constructor check still throw" begin
        p = DD.make_step_params(dyn; root_seed = UInt64(1))   # no yt
        u = DD.build_initial_state(dyn, Matrix(DD._to_colmajor(y)))
        @test_throws "at step 1, ambient row(s) [2]" DD.data_step!(copy(u), u, p, 1)
        @test_throws "at step 0, ambient row(s) [2]" DD.data_step!(copy(u), u, p, 0)
    end

    @testset "solve(prob) with a prepared yt does not warn" begin
        prob = DiscreteProblem(dyn, y, h; yt = ColVecs(yt_ok))
        @test_logs solve(prob)
        @test_logs solve(EnsembleProblem(prob); trajectories = 3)
        @test_logs (:warn, r"ambiguous") DynamicalSystem(dyn, y; yt = yt_ok, trajectories = 4)
    end

    @testset "EnsembleThreads rethrows the step error" begin
        sys = DynamicalSystem(dyn, y; yt = ColVecs(yt_ok), trajectories = 4,
            ensemble = EnsembleThreads())
        @test_throws DimensionMismatch trajectory(sys, h + 1)
        step!(sys, h)
        @test_throws "ambient row(s) [2]" step!(sys)
    end

    @testset "batched step matches per-trajectory stepping" begin
        sys = DynamicalSystem(dyn, y; yt = ColVecs(yt_ok), trajectories = 4,
            rng = MersenneTwister(9))
        ref = deepcopy(sys)
        for _ in 1:h
            @test DD._step_batched!(sys) == 0
            for k in eachindex(ref.u)
                DD._apply_step!(ref.u_next[k], ref.u[k], ref.p[k], ref.t + 1, ref.f)
            end
            ref.u, ref.u_next = ref.u_next, ref.u
            ref.t += 1
            for k in eachindex(sys.u)
                @test sys.u[k] ≈ ref.u[k] rtol=1e-8
            end
        end
    end

    @testset "Data-space Dynamics with an extended input: an exogenous row feeds the extended phase" begin
        prop_ext = Propagator(emb, y; prop_mode = DeltaMode(), extend_phase = true,
            propagate = [1], dt = 1, gp_kw...)
        dyn_ext = Dynamics(emb, prop_ext)
        @test (dyn_ext.decoder === nothing &&
               DelayDynamics._input(dyn_ext.propagator) isa DelayDynamics.ExtendedInput)
        @test_throws "row(s) [2] are not modelled" DynamicalSystem(dyn_ext, y)
        sys = DynamicalSystem(dyn_ext, y; yt = ColVecs(yt_ok))
        Dr = length(vars_extended(prop_ext))
        for j in 1:h
            step!(sys)
            u = only(sys.u)
            @test u.Y_buf[2, end] == yt_ok[2, j]
            z_top = similar(u.Z_buf, Dr)
            DD._apply_input_transform!(
                z_top, DD._input(prop_ext),
                view(u.Y_buf, vars_extended(prop_ext), size(u.Y_buf, 2)))
            @test u.Z_buf[1:Dr, end] ≈ z_top
        end
    end

    @testset "Phase-space Dynamics" begin
        prop_z = Propagator(emb; prop_mode = DeltaMode(), dt = 1, gp_kw...)
        dec = Decoder(emb, y; decode = [1], gp_kw...)
        dyn_z = Dynamics(emb, prop_z, dec)
        @test (dyn_z isa Dynamics && dyn_z.decoder !== nothing)

        @test_throws "row(s) [2] are not modelled" DynamicalSystem(dyn_z, y)
        Y = Array(trajectory(DynamicalSystem(dyn_z, y; yt = ColVecs(yt_ok)), h))
        @test Y[2, 2:end, 1] == yt_ok[2, :]

        z0 = dyn_z.embedding.z[(end - 2):end]
        @test DynamicalSystem(dyn_z, nothing; z0, filter_phase = false) isa
              DelayDynamicalSystem
        @test_throws "not used when filter_phase=false" DynamicalSystem(
            dyn_z, nothing; z0, filter_phase = false, yt = ColVecs(yt_ok))
    end

    @testset "fully modelled rows: yt stays optional and may be short" begin
        prop_all = Propagator(emb, y; prop_mode = DeltaMode(), extend_phase = false,
            propagate = 1:2, dt = 1, gp_kw...)
        dyn_all = Dynamics(emb, prop_all)
        yt_short = fill(NaN, 2, 1)
        yt_short[2, 1] = 0.3
        Y = Array(trajectory(DynamicalSystem(dyn_all, y; yt = ColVecs(yt_short)), h))
        @test Y[2, 2, 1] == 0.3
        @test all(isfinite, Y)
    end
end
