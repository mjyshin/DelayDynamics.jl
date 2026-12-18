using DelayDynamics
using DelayDynamics: DelayDynamicalSystem
using DelayDynamics.DynamicalSystemsBase.StateSpaceSets: SVector
using Random
using Test

# Shared by the three "DynamicalSystem(prob_disc) bridge" testsets below (one per Dynamics
# variant: Data/Extended/Phase) — the bridge assertions are identical across variants; only
# the `dyn`/`prob_disc` construction (in each enclosing testset) differs.
function _test_dynamicalsystem_bridge(prob_disc)
    sys = DynamicalSystem(prob_disc)
    @test sys isa DelayDynamicalSystem
    sol = trajectory(sys, 3; trajectories = 2)
    @test sol isa EnsembleDelaySolution
    @test all(isfinite, Array(sol; var = :y))
end

# Shared fixture: noisy sin/cos data, its PCA embedding, and a Delta propagator on it
const _sincos = let
    Random.seed!(20260525)
    N = 80
    t = range(0, 4π, length = N)
    y = StateSpaceSet(hcat(sin.(t) .+ 0.05randn(N), cos.(t) .+ 0.05randn(N)))   # N×M → SSS
    emb = Embedding(y, 3; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))
    prop = Propagator(
        emb.z, y; mode = DeltaMode(), predict = 1:2, dt = 1,
        noise = Homoscedastic(), iterations = 5)
    (; y, emb, prop)
end

@testset "DiscreteProblem + EnsembleProblem (SciML path)" begin
    Random.seed!(20260525)
    (; y, emb, prop) = _sincos
    dyn = Dynamics(emb, prop)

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
        @test sol isa EnsembleDelaySolution
        @test length(sol.u) == 3
        @test size(Array(sol; var = :y), 3) == 3       # n_traj is dim 3
        @test size(Array(sol; var = :y), 2) == 5       # n_t is dim 2 (0:4 → 5 points)
        @test sol.t == 0:4
        @test sol.elapsedTime ≥ 0.0
        @test sol.converged == true
        # Per-trajectory slice → DelaySolution
        s1 = sol.u[1]
        @test s1 isa DelaySolution && s1 isa DelaySolution
        @test length(s1.t) == 5
        @test s1(2).y isa SVector
    end

    @testset "solve(prob_disc) — single trajectory" begin
        prob_disc = DiscreteProblem(dyn, y, 4)
        sol = solve(prob_disc)
        @test sol isa DelaySolution
        @test length(sol.t) == 5           # time steps (0:4)
        @test size(Matrix(sol.y)) == (5, 2)   # (n_t, D)
    end

    @testset "DynamicalSystem(prob_disc) bridge" begin
        _test_dynamicalsystem_bridge(DiscreteProblem(dyn, y, 3))
    end

    @testset "aggregator is a Propagator setting" begin
        @test prop.aggregator == Mixture()
        @test_throws MethodError DiscreteProblem(dyn, y, 4; aggregator = MomentMatching())
        # Changing it on a trained propagator shares the fitted core: no refit
        prop_mm = DelayDynamics.setproperties(prop; aggregator = MomentMatching())
        @test prop_mm.core === prop.core
        @test prop_mm(dyn.embedding.z[end]).aggregator == MomentMatching()
        z_mat = ColVecs(reshape(Vector(dyn.embedding.z[end]), :, 1))
        @test prop_mm(z_mat).aggregator == MomentMatching()
        dyn_mm = Dynamics(emb, prop_mm)
        prob_mm = DiscreteProblem(dyn_mm, y, 4)
        sol_mm = solve(prob_mm; rng = Xoshiro(2))
        @test sol_mm isa DelaySolution
        @test solve(DiscreteProblem(
            Dynamics(emb,
                DelayDynamics.setproperties(prop; aggregator = Wasserstein())),
            y, 4)) isa
              DelaySolution

        # The deprecated positional and keyword forms give the same rollout
        prob_disc = DiscreteProblem(dyn, y, 4)
        sol_old = @test_deprecated solve(prob_disc, MomentMatching(); rng = Xoshiro(2))
        @test Matrix(sol_old.y) == Matrix(sol_mm.y)
        ens = solve(EnsembleProblem(prob_mm); trajectories = 3, rng = Xoshiro(3))
        ens_old = @test_deprecated solve(EnsembleProblem(prob_disc), MomentMatching();
            trajectories = 3, rng = Xoshiro(3))
        @test length(ens_old.u) == 3
        @test all(Matrix(ens_old.u[k].y) == Matrix(ens.u[k].y) for k in 1:3)
        traj(sys) = Matrix(trajectory(sys, 4; trajectories = 2).u[2].y)
        sys_old = @test_deprecated DynamicalSystem(
            prob_disc; aggregator = MomentMatching(),
            rng = Xoshiro(4))
        @test DelayDynamics._aggregator(sys_old.f) == MomentMatching()
        @test traj(sys_old) == traj(DynamicalSystem(prob_mm; rng = Xoshiro(4)))
        sys_old2 = @test_deprecated DynamicalSystem(dyn, y; aggregator = MomentMatching(),
            rng = Xoshiro(5))
        @test DelayDynamics._aggregator(sys_old2.f) == MomentMatching()
        @test traj(sys_old2) == traj(DynamicalSystem(dyn_mm, y; rng = Xoshiro(5)))

        # The step reads the aggregator from a concrete type parameter
        sys = DynamicalSystem(dyn_mm, y)
        p, u = sys.p[1], sys.u[1]
        @test @inferred(DelayDynamics._aggregator(p)) == MomentMatching()
        @inferred DelayDynamics.window_step!(deepcopy(u), u, p, 0)
    end
end

@testset "Data-space Dynamics with an extended input rollout" begin
    # extend_phase's input block is standardized by the propagator's own fitted
    # transform (not the encoder's) at both build_initial_state and each step — this
    # exercises that path end-to-end and would surface a train/inference mismatch as
    # non-finite or wildly-scaled output.
    Random.seed!(20260525)

    n_vars, N = 2, 80
    t = range(0, 4π, length = N)
    y = StateSpaceSet(hcat(sin.(t) .+ 0.05randn(N), cos.(t) .+ 0.05randn(N)))

    emb = Embedding(y, 3; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))
    prop = Propagator(
        emb.z, y; mode = DeltaMode(), extend_phase = true, predict = 1:2, dt = 1,
        noise = Homoscedastic(), iterations = 5
    )
    @test prop.core isa DelayDynamics.ModePropagator{
        <:Any, DeltaMode, DelayDynamics.DataOutput, <:DelayDynamics.ExtendedInput}
    dyn = Dynamics(emb, prop)
    @test (dyn.decoder === nothing &&
           DelayDynamics._input(dyn.propagator) isa DelayDynamics.ExtendedInput)

    @testset "DiscreteProblem + solve — single trajectory" begin
        prob = DiscreteProblem(dyn, y, 5)
        @test prob isa DiscreteProblem
        sol = solve(prob)
        @test sol isa DelaySolution
        @test length(sol.t) == 6
        @test all(isfinite, Matrix(sol.y))
    end

    @testset "EnsembleProblem + solve" begin
        prob_ens = EnsembleProblem(DiscreteProblem(dyn, y, 4))
        sol = solve(prob_ens; trajectories = 3)
        @test sol isa EnsembleDelaySolution
        @test length(sol.u) == 3
        @test all(isfinite, Array(sol; var = :y))
    end

    @testset "DynamicalSystem(prob_disc) bridge" begin
        _test_dynamicalsystem_bridge(DiscreteProblem(dyn, y, 3))
    end

    # The extend_phase=true + transform rollout is covered in test_transform.jl
    # ("extend_phase's input transform …") and test_float32.jl ("round trip").
end

@testset "Data-space Dynamics with an extended input rollout — partially-reduced embedding (idxs_extended fix)" begin
    # Regression test for the extend_phase duplication fix: only var 1 is reduced by
    # reducer_delay (var 2 stays as raw, delayed-but-unreduced) — idxs_extended must be [1],
    # not [1,2], and the whole rollout stack (build_initial_state/data_step!/
    # _make_cache) must agree on that width end-to-end (mismatched sizing would surface as
    # a dimension error or a misaligned buffer, not just a numerically-wrong answer).
    Random.seed!(20260525)
    n_vars, N = 2, 80
    t = range(0, 4π, length = N)
    y = StateSpaceSet(hcat(sin.(t) .+ 0.05randn(N), cos.(t) .+ 0.05randn(N)))

    dyn = Dynamics(
        y, 3; embedding = (; reduce_delay = [1] => PCAReducer(), reduce_phase = nothing),
        propagator = (;
            extend_phase = true, mode = DeltaMode(), dt = 1,
            noise = Homoscedastic(), iterations = 5))
    @test (dyn.decoder === nothing &&
           DelayDynamics._input(dyn.propagator) isa DelayDynamics.ExtendedInput)
    @test idxs_extended(dyn.propagator) == [1]
    @test size(dyn.propagator)[1] == 1 + outdim(dyn.embedding.encoder)

    sol = solve(DiscreteProblem(dyn, y, 5))
    @test sol isa DelaySolution
    @test all(isfinite, Matrix(sol.y))
end

@testset "Dynamics checks its parts" begin
    Random.seed!(20260525)
    n_vars, N = 2, 80
    t = range(0, 4π, length = N)
    y = StateSpaceSet(hcat(sin.(t) .+ 0.05randn(N), cos.(t) .+ 0.05randn(N)))

    emb = Embedding(y, 3; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))
    plain_prop = Propagator(
        emb, y; mode = DeltaMode(), extend_phase = false,
        noise = Homoscedastic(), iterations = 5)
    @test Dynamics(emb, plain_prop).decoder === nothing
    phase_prop = Propagator(emb; mode = DeltaMode(), noise = Homoscedastic(), iterations = 5)
    @test_throws "needs a decoder" Dynamics(emb, phase_prop)
    emb_wide = Embedding(y, 4; reduce_delay = nothing)
    @test_throws DimensionMismatch Dynamics(emb_wide, plain_prop)
end

@testset "extend_phase default — extend when the encoder reduced something" begin
    Random.seed!(20260525)
    t = range(0, 4π, length = 80)
    y = StateSpaceSet(hcat(sin.(t) .+ 0.05randn(80), cos.(t) .+ 0.05randn(80)))
    kw = (; propagator = (; noise = Homoscedastic(), iterations = 2))

    dyn = Dynamics(
        y, 3, 1;
        embedding = (; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99)),
        kw...)
    @test (dyn.decoder === nothing &&
           DelayDynamics._input(dyn.propagator) isa DelayDynamics.ExtendedInput)

    dyn_off = Dynamics(
        y, 3, 1;
        embedding = (; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99)),
        propagator = (; extend_phase = false, noise = Homoscedastic(),
            iterations = 2))
    @test (dyn_off isa Dynamics && dyn_off.decoder === nothing)

    # Nothing reduced: the default falls back to a plain propagator without a warning.
    logger = Test.TestLogger()
    dyn_raw = Base.CoreLogging.with_logger(logger) do
        Dynamics(
            y, 3, 1; embedding = (; reduce_delay = nothing, reduce_phase = nothing), kw...)
    end
    @test (dyn_raw isa Dynamics && dyn_raw.decoder === nothing)
    @test !any(l -> occursin("extend", string(l.message)), logger.logs)
end

@testset "_lag_columns — per-lag rollout window indexing" begin
    # Regression test for the dt-indexing bug: the old `reverse(n .- (dt_max .- dt))`
    # formula only coincidentally matched the correct per-lag column for CONTIGUOUS dt
    # (dt = 1:dt_max) — non-contiguous dt fed the wrong historical column to a subset of
    # the per-lag GPs, silently (no error, no NaN).
    @test DelayDynamics._lag_columns(20, [1, 2, 3]) == [20, 19, 18]      # contiguous
    @test DelayDynamics._lag_columns(20, [1, 2, 10]) == [20, 19, 11]     # non-contiguous
    @test DelayDynamics._lag_columns(20, [1, 3]) == [20, 18]             # non-contiguous
end

@testset "Data-space Dynamics rollout with non-contiguous dt" begin
    # End-to-end smoke test exercising the fixed _lag_columns through a real multi-lag
    # rollout (data_step!) — would previously have silently fed the wrong history
    # column to the dt=3 lag's GP without erroring or producing non-finite output.
    Random.seed!(20260525)
    n_vars, N = 2, 100
    t = range(0, 4π, length = N)
    y = StateSpaceSet(hcat(sin.(t) .+ 0.05randn(N), cos.(t) .+ 0.05randn(N)))

    emb = Embedding(y, 3; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))
    prop = Propagator(
        emb.z, y; mode = JointMode(), dt = [1, 3], noise = Homoscedastic(), iterations = 5)
    dyn = Dynamics(emb, prop)
    @test (dyn isa Dynamics && dyn.decoder === nothing)

    sol = solve(DiscreteProblem(dyn, y, 6))
    @test all(isfinite, Matrix(sol.y))
end

@testset "Phase-space Dynamics: filtered vs. unfiltered" begin
    # Both sampling strategies now live on the same phase-space Dynamics — filter_phase is
    # resolved at DiscreteProblem/DynamicalSystem construction time (it determines the
    # required IC and state shape); aggregator can still be supplied later, at solve
    # time. This also exercises
    # the decode/re-encode round trip (filtered) and the plain decoupled decode (unfiltered)
    # end-to-end, and would surface a dimension mismatch or non-finite output if either
    # wiring were wrong.
    Random.seed!(20260525)

    n_vars, N = 2, 80
    t = range(0, 4π, length = N)
    y = StateSpaceSet(hcat(sin.(t) .+ 0.05randn(N), cos.(t) .+ 0.05randn(N)))

    emb = Embedding(y, 3; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))
    prop = Propagator(
        emb; mode = DeltaMode(), dt = 1, noise = Homoscedastic(), iterations = 5)
    dec = Decoder(emb, y; predict = 1:2, noise = Homoscedastic(), iterations = 5)
    dyn = Dynamics(emb, prop, dec)
    @test (dyn isa Dynamics && dyn.decoder !== nothing)

    # The exact capability gap that motivated this redesign: every Dynamics type can now
    # encode fresh ambient data into a phase point, phase space included.
    @test predict(dyn.embedding.encoder, y) isa StateSpaceSet

    @testset "the phase steps are type-stable" begin
        for filter_phase in (true, false)
            sys = filter_phase ? DynamicalSystem(dyn, y) :
                  DynamicalSystem(dyn; z0 = dyn.embedding.z[end:end], filter_phase)
            p, u = sys.p[1], sys.u[1]
            @inferred DelayDynamics._step_function(dyn, filter_phase)(deepcopy(u), u, p, 0)
            @inferred DelayDynamics._apply_step!(deepcopy(u), u, p, 0, dyn)
        end
    end

    z0_window = dyn.embedding.z[(end - 4):end]

    @testset "DiscreteProblem + solve — filtered (y0 required)" begin
        prob = DiscreteProblem(dyn, y, (0, 5); filter_phase = true)
        @test prob isa DiscreteProblem
        sol = solve(prob)
        @test sol isa DelaySolution
        @test length(sol.t) == 6
        @test all(isfinite, Matrix(sol.y))
        @test all(isfinite, Matrix(sol.z))
    end

    @testset "DiscreteProblem + solve — unfiltered (z0 required)" begin
        prob = DiscreteProblem(dyn, nothing, (0, 5); z0 = z0_window, filter_phase = false)
        @test prob isa DiscreteProblem
        sol = solve(prob)
        @test sol isa DelaySolution
        @test length(sol.t) == 6
        @test all(isfinite, Matrix(sol.y))
        @test all(isfinite, Matrix(sol.z))
    end

    @testset "ensemble solve resamples a NaN y0 per trajectory" begin
        prob = DiscreteProblem(dyn, nothing, (0, 2); z0 = z0_window, filter_phase = false)
        sol = solve(EnsembleProblem(prob); trajectories = 3, rng = MersenneTwister(1))
        y_start = Array(sol; var = :y)[:, 1, :]
        @test !(y_start[:, 1] ≈ y_start[:, 2])
    end

    @testset "missing required IC raises ArgumentError" begin
        @test_throws ArgumentError DiscreteProblem(dyn, nothing, (0, 5); filter_phase = true)
        @test_throws ArgumentError DiscreteProblem(dyn, nothing, (0, 5))
    end

    @testset "filter_phase is a no-op (not an error) for data-space Dynamics" begin
        prop_data = Propagator(
            emb, y; mode = DeltaMode(), extend_phase = false, predict = 1:2, dt = 1,
            noise = Homoscedastic(), iterations = 5)
        dyn_data = Dynamics(emb, prop_data)
        @test (dyn_data isa Dynamics && dyn_data.decoder === nothing)
        @test DiscreteProblem(dyn_data, y, (0, 5); filter_phase = true) isa DiscreteProblem
        @test DynamicalSystem(dyn_data, y; filter_phase = true) isa DelayDynamicalSystem
    end

    @testset "z0 no longer broadcasts a single point across multiple lags" begin
        prop_lags = Propagator(emb; mode = DeltaMode(), dt = [1, 2],
            noise = Homoscedastic(), iterations = 5)
        dyn_lags = Dynamics(emb, prop_lags, dec)
        @test maximum(prop_lags.dt) == 2
        @test_throws DimensionMismatch DiscreteProblem(
            dyn_lags, y, (0, 5); z0 = zeros(size(dyn_lags, 2)), filter_phase = true)
    end

    @testset "EnsembleProblem + solve" begin
        prob_ens_f = EnsembleProblem(DiscreteProblem(dyn, y, (0, 4); filter_phase = true))
        sol_f = solve(prob_ens_f; trajectories = 3)
        @test sol_f isa EnsembleDelaySolution
        @test length(sol_f.u) == 3
        @test all(isfinite, Array(sol_f; var = :y))

        prob_ens_u = EnsembleProblem(
            DiscreteProblem(dyn, nothing, (0, 4); z0 = z0_window, filter_phase = false))
        sol_u = solve(prob_ens_u; trajectories = 3)
        @test sol_u isa EnsembleDelaySolution
        @test length(sol_u.u) == 3
        @test all(isfinite, Array(sol_u; var = :y))
    end

    @testset "DynamicalSystem(prob_disc) bridge" begin
        _test_dynamicalsystem_bridge(DiscreteProblem(dyn, y, (0, 3); filter_phase = true))
    end

    @testset "from-data: Dynamics(y, d, τ; space=PhaseSpace())" begin
        dyn2 = Dynamics(
            y, 3, 1; space = PhaseSpace(),
            embedding = (;
                reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99)),
            propagator = (; noise = Homoscedastic(), iterations = 5),
            decoder = (; noise = Homoscedastic(), iterations = 5)
        )
        @test (dyn2 isa Dynamics && dyn2.decoder !== nothing)
        sol2_f = solve(DiscreteProblem(dyn2, y, (0, 5); filter_phase = true))
        @test all(isfinite, Matrix(sol2_f.y))
        sol2_u = solve(DiscreteProblem(
            dyn2, nothing, (0, 5); z0 = dyn2.embedding.z[(end - 4):end], filter_phase = false))
        @test all(isfinite, Matrix(sol2_u.y))
    end

    @testset "from-data: each part's options reach that part" begin
        kw = (;
            embedding = (;
            reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99)))
        gp = (; noise = Homoscedastic(), iterations = 5)
        po(; k...) = (; mode = DeltaMode(), gp..., k...)
        dyn_p = Dynamics(y, 3, 1; space = PhaseSpace(), kw...,
            propagator = po(; correlate = ResidualCopula()), predict = 2, decoder = gp)
        P = size(Matrix(dyn_p.embedding.z), 2)
        @test idxs_predicted(dyn_p.decoder) == [2]
        @test idxs_predicted(dyn_p) == [2]
        @test isempty(dyn_p.decoder.predictor.idxs_correlated)
        @test P ≥ 2
        @test dyn_p.propagator.core.predictor.idxs_correlated == collect(1:P)
        dyn_c = Dynamics(y, 3, 1; space = PhaseSpace(), kw..., propagator = po(),
            decoder = (; correlate = ResidualCopula(), gp...))
        @test dyn_c.decoder.predictor.idxs_correlated == [1, 2]
        @test isempty(dyn_c.propagator.core.predictor.idxs_correlated)
        dyn_d = Dynamics(y, 3, 1; kw..., predict = 1, propagator = po())
        @test idxs_predicted(dyn_d.propagator) == idxs_predicted(dyn_d) == [1]
        @test_throws "not among the decoder rows" Dynamics(
            y, 3, 1; space = PhaseSpace(),
            kw..., propagator = po(), decoder = (; correlate = [1, 9], gp...))
        @test_throws "not among the phase propagator coordinates" Dynamics(
            y, 3, 1; space = PhaseSpace(), kw..., propagator = po(;
                correlate = [1, 99]))
        @test_throws "not among the data propagator rows" Dynamics(
            y, 3, 1; kw..., propagator = po(; correlate = [1, 99]))
        @test_throws "`decoder` applies to `space = PhaseSpace()`" Dynamics(
            y, 3, 1; kw..., decoder = (; iterations = 1))
        @test_throws "`propagator` does not take predict: these keywords describe the whole model" Dynamics(
            y, 3, 1; kw..., propagator = (; predict = 1))
        @test_throws "`decoder` does not take predict" Dynamics(
            y, 3, 1; space = PhaseSpace(), kw..., decoder = (; predict = 1))
        @test_throws "set them on `Dynamics` itself" Dynamics(
            y, 3, 1; kw..., propagator = (; space = PhaseSpace()))
        @test_throws "`embedding` does not take transform" Dynamics(
            y, 3, 1; embedding = (; transform = log))
        @test_throws "`decoder` does not take bound" Dynamics(
            y, 3, 1; space = PhaseSpace(), kw..., decoder = (; bound = 0))
    end

    @testset "from-data: the key lists match the part constructors" begin
        DD = DelayDynamics
        emb = Embedding(y, 3)
        kws(f, T) = Set(Base.kwarg_decl(which(f, T)))
        fixed = Set([
            :space, :transform, :bound, :predict, :idxs_extended,
            :idxs_known, Symbol("kwargs...")])
        @test setdiff(kws(DD._fit_embedding, Tuple{Matrix{Float64}, Int, Int}), fixed) ==
              Set(DD._EMBEDDING_KEYS)
        # The descriptions hold every part setting
        @test setdiff(kws(Propagator, Tuple{}), fixed) == Set(DD._PROPAGATOR_KEYS)
        @test setdiff(kws(Decoder, Tuple{}), fixed) == Set(DD._DECODER_KEYS)
    end
end

@testset "Dynamics/DynamicalSystem/DiscreteProblem argument validation" begin
    Random.seed!(20260525)
    (; y, emb, prop) = _sincos
    N = length(y)
    t = range(0, 4π, length = N)
    dyn = Dynamics(emb, prop)

    @testset "trajectories must be ≥ 1" begin
        @test_throws ArgumentError DynamicalSystem(dyn, y; trajectories = 0)
        sys = DynamicalSystem(dyn, y)
        @test_throws ArgumentError reinit!(sys; trajectories = 0)
    end

    @testset "horizon must be non-negative" begin
        sys = DynamicalSystem(dyn, y)
        @test_throws ArgumentError trajectory(sys, -1)
    end

    @testset "z0 row-count mismatch raises DimensionMismatch" begin
        @test_throws DimensionMismatch DiscreteProblem(
            dyn, y, 3; z0 = zeros(size(dyn, 2) + 1))
    end

    @testset "Dynamics(embedding, propagator) rejects a dimension-incompatible pair" begin
        # propagator built to output more variables (Do=3) than the embedding's ambient
        # input dim (Di=2) — Dynamics's constructor must reject this combination
        # rather than silently truncating or erroring somewhere deep in a step function.
        y3 = StateSpaceSet(hcat(Matrix(y), sin.(t .+ 1) .+ 0.05randn(N)))
        prop3 = Propagator(
            emb.z, y3; mode = DeltaMode(), predict = 1:3,
            dt = 1, noise = Homoscedastic(), iterations = 5)
        @test_throws ArgumentError Dynamics(emb, prop3)
    end
end

@testset "SciML solve contract" begin
    (; y, emb, prop) = _sincos
    dyn = Dynamics(emb, prop)
    prob = DiscreteProblem(dyn, y, (10, 14))
    ens = EnsembleProblem(prob)

    @testset "tspan start and saveat are absolute times" begin
        @test solve(prob).t == 10:14
        @test solve(ens; trajectories = 2).t == 10:14
        @test solve(prob; saveat = 12:14).t == 12:14
    end

    @testset "saveat is checked" begin
        sys = DynamicalSystem(prob)
        @test_throws "must lie in" trajectory(sys, 4; saveat = 0:5)
        @test_throws "strictly increasing" trajectory(sys, 4; saveat = [2, 1])
        @test_throws "strictly increasing" trajectory(sys, 4; saveat = [1, 1])
        @test_throws "must lie in" solve(prob; saveat = 0:2)
    end

    @testset "rng seeds the rollout; unknown keywords throw" begin
        a = solve(prob; rng = MersenneTwister(3))
        b = solve(prob; rng = MersenneTwister(3))
        @test Matrix(a.y) == Matrix(b.y)
        @test_throws MethodError solve(prob; seed = 1)
        @test_throws MethodError solve(ens; trajectories = 2, seed = 1)
    end

    @testset "prob_func takes the SciMLBase 3 signature (prob, ctx)" begin
        p3 = ens.prob_func(prob, (; sim_id = 2, repeat = 1)).p
        ref = DelayDynamics.make_step_params_like(prob.p, 2)
        @test p3.root_seed == prob.p.root_seed
        @test rand(copy(p3.rng)) == rand(copy(ref.rng))
        @test p3.cache !== prob.p.cache
    end

    @testset "custom ensemble functions are rejected" begin
        @test_throws "custom prob_func" solve(
            EnsembleProblem(prob; prob_func = (p, i, r) -> p); trajectories = 2)
        @test_throws "output_func or reduction" solve(
            EnsembleProblem(prob; output_func = (s, i) -> (s, false)); trajectories = 2)
    end

    @testset "EnsembleSummary and slicing keep t and metadata" begin
        sol = solve(ens; trajectories = 4)
        @test sol(11:13).elapsedTime == sol.elapsedTime
        summ = EnsembleSummary(sol, 11:13)
        @test summ.t == 11:13
        @test length(summ.u.y) == 3
        @test_throws "2 entries" EnsembleSummary(sol; quantiles = [0.1, 0.5, 0.9])
    end

    @testset "selecting a row the propagator does not propagate throws" begin
        p1 = Propagator(emb.z, y; mode = ValueMode(), predict = 1, dt = 1,
            noise = Homoscedastic(), iterations = 5)
        @test_throws "not propagated" rand(p1(emb.z[end:end]); idxs = 2)
    end
end

@testset "Phase propagator with extended input" begin
    rng = MersenneTwister(1)
    N = 120
    t = range(0, 8π, length = N)
    y = StateSpaceSet(hcat(sin.(t) .+ 0.05randn(rng, N), cos.(t) .+ 0.05randn(rng, N),
        0.5 .* sin.(2t) .+ 0.05randn(rng, N)))
    gp = (; noise = Homoscedastic(), iterations = 5)
    emb = Embedding(y, 3; reduce_delay = PCAReducer(n_components = 2))
    prop = Propagator(emb, y; space = PhaseSpace(), extend_phase = true,
        mode = DeltaMode(), gp...)
    @test idxs_extended(prop) == [1, 2, 3]
    @test indim(prop) == 3 + outdim(emb.encoder)
    @test DelayDynamics._input(Propagator(emb, y; space = PhaseSpace(), gp...)) isa
          DelayDynamics.PhaseInput                      # PhaseSpace default: no extension
    dec = Decoder(emb, y; gp...)
    dyn = Dynamics(emb, prop, dec)
    for filter_phase in (true, false)
        kw = filter_phase ? (;) : (; z0 = emb.z[end:end])
        sys = DynamicalSystem(dyn, filter_phase ? y : nothing; filter_phase,
            rng = MersenneTwister(2), kw...)
        sol = trajectory(sys, 5; trajectories = 3)
        @test all(isfinite, Array(sol))
        @test size(Array(sol; var = :z), 1) == outdim(emb.encoder)
    end

    # unfiltered with dt = [1, 2]: the first step drops lag 2 (its extended rows are NaN,
    # no data history) and uses lag 1
    prop_dt = Propagator(emb, y; space = PhaseSpace(), extend_phase = true,
        mode = DeltaMode(), dt = [1, 2], gp...)
    sys_dt = DynamicalSystem(Dynamics(emb, prop_dt, dec), nothing; filter_phase = false,
        z0 = emb.z[(end - 1):end], rng = MersenneTwister(2))
    @test all(isfinite, Array(trajectory(sys_dt, 5; trajectories = 2)))

    # unfiltered: the extended rows must be predicted rows
    dyn_part = Dynamics(y, 3; space = PhaseSpace(),
        embedding = (; reduce_delay = PCAReducer(n_components = 2)),
        propagator = (; extend_phase = true, gp...), predict = 1:2, decoder = gp)
    @test_throws "must be predicted rows" DynamicalSystem(
        dyn_part, nothing; filter_phase = false, z0 = dyn_part.embedding.z[end:end])
    @test_throws "`predict` selects" Propagator(
        emb, y; space = PhaseSpace(), predict = 1, gp...)
end
