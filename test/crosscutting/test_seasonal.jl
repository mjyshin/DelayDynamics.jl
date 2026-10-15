using DelayDynamics
using Random
using Statistics
using Test

const DD = DelayDynamics

@testset "Seasonal" begin
    rng = MersenneTwister(7)
    gp_kw = (; noise = Homoscedastic(), iterations = 5)
    N = 160
    t = collect(1.0:N)
    x = sin.(2π .* t ./ 26) .+ 0.1 .* randn(rng, N)
    y = StateSpaceSet(hcat(x, t))
    sea = Seasonal(26)

    @testset "spec and features" begin
        @test_throws "finite and positive" Seasonal(-1)
        @test_throws "at least one period" Seasonal(Float64[])
        @test_throws "harmonics must be" Seasonal(7, harmonics = 0)
        @test_throws "increment must be" Seasonal(7, increment = 0)
        @test Seasonal([7, 365.25]) == Seasonal([7.0, 365.25])

        tt = collect(0.0:100.0)
        m = DD._fit_seasonal(Float64, Seasonal([7, 365.25], harmonics = 2), tt, 1)
        F = DD.predict(m, permutedims(tt))
        @test size(F) == (8, length(tt))
        @test F[1, :] ≈ cos.(2π .* tt ./ 7)
        @test F[2, :] ≈ cos.(4π .* tt ./ 7)
        @test F[7, :] ≈ sin.(2π .* tt ./ 365.25)
        @test DD.predict(m, [3.0]) ≈ F[:, 4]
        @test DD._reducer_outdim(m) == 8
        @test all(isnan, DD.predict(m, [NaN]))

        # Float32 phases are reduced mod the period in Float64
        m32 = DD._fit_seasonal(Float32, Seasonal(7), tt, 1)
        big = Float32[7.0f6 + 3]
        @test DD.predict(m32, big) ≈ Float32[cos(6π / 7), sin(6π / 7)] atol = 1.0f-6

        # Duplicates and aliases on the increment grid
        @test_logs (:warn, r"dropped") match_mode = :any DD._fit_seasonal(
            Float64, Seasonal([365.25, 365.25 / 2], harmonics = 2), tt, 1)
        m7 = @test_logs (:warn, r"dropped") match_mode = :any DD._fit_seasonal(
            Float64, Seasonal(7, harmonics = 4), tt, 1)
        @test m7.harmonic == [1, 2, 3]
        @test_throws "is constant" DD._fit_seasonal(Float64, Seasonal(1), tt, 1)
        @test_throws "sin is zero" DD._fit_seasonal(Float64, Seasonal(2), tt, 1)

        # Clock checks
        @test_logs (:warn, r"median step") match_mode = :any DD._fit_seasonal(
            Float64, Seasonal(365.25), collect(0.0:7.0:2000.0), 1)
        @test_logs (:warn, r"covers") match_mode = :any DD._fit_seasonal(
            Float64, Seasonal(365.25), tt, 1)
        @test_logs DD._fit_seasonal(Float64, Seasonal(52), collect(1.0:52.0), 1)
        @test_logs DD._fit_seasonal(Float64, Seasonal(365.25 / 7),
            collect(1.0:52.0), 1)
        @test_logs (:warn, r"covers") match_mode = :any DD._fit_seasonal(
            Float64, Seasonal(52), collect(1.0:51.0), 1)
        @test_logs DD._fit_seasonal(Float64,
            Seasonal(26),
            [1.0, 2.0, NaN, 4.0,
                5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0,
                19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0],
            1)
    end

    @testset "Embedding" begin
        emb = Embedding(y, 3; transform = 2 => sea)
        @test emb.encoder.d == [3, 1]
        @test DD._vars_seasonal(emb.encoder) == [2]
        @test emb.encoder.transform isa DD.NoStage
        @test predict(emb, y) == emb.z
        @test outdim(emb.encoder) == 2 + 2    # PCA floor 2, plus cos/sin

        # Seasonal without any delay reducer
        e2 = Embedding(y, 1; transform = 2 => sea)
        @test outdim(e2.encoder) == 3
        e3 = Embedding(y, 3; transform = 2 => sea, reduce_delay = nothing)
        @test outdim(e3.encoder) == 5
        @test predict(e3, y) == e3.z

        # Mixed with a function transform, pooled by reduce_phase
        yp = StateSpaceSet(hcat(exp.(x), t))
        e4 = Embedding(yp, 2; transform = [1 => log, 2 => sea],
            reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))
        @test e4.encoder.transform.vars_transformed == [1]
        @test predict(e4, yp) ≈ e4.z

        # A scalar bound skips the clock; a named one throws
        e5 = Embedding(y, 2; transform = 2 => sea, bound = (-5, 5))
        @test e5.encoder.transform.vars_transformed == [1]
        @test_throws "take no bound" Embedding(y, 2; transform = 2 => sea, bound = 2 => 0)

        @test_throws "take no delay" Embedding(y, [3, 2]; transform = 2 => sea)
        @test_throws "take no delay" Embedding(y, 2 => 3; transform = 2 => sea)
        @test_throws "no delay reducer" Embedding(y, 3; transform = 2 => sea,
            reduce_delay = [1, 2])
        @test_throws "one clock row" Embedding(y, 3; transform = sea)
        @test_throws "nothing is left" Embedding(t, 1; transform = 1 => sea)
        @test_throws "names row 2 twice" Embedding(y, 3; transform = [2 => sea, 2 => sea])
        @test_throws "names row 2 twice" Embedding(y, 3; transform = [2 => log, 2 => sea])
        @test_throws "names row 2 twice" Embedding(y, 3; transform = [1:2 => log, 2 => sea])

        # reduce_phase: one reducer for every row skips the clock; a named group throws
        y3 = StateSpaceSet(hcat(x, x .^ 2, t))
        e6 = Embedding(y3, 3; transform = 3 => sea, reduce_phase = PCAReducer())
        @test DD._clock_phase_rows(e6.encoder) == [(3, 5:6, outdim(e6.encoder) .+ (-1:0))]
        @test predict(e6, y3) == e6.z
        @test_throws "cannot be pooled" Embedding(y3, 3; transform = 3 => sea,
            reduce_phase = [1, 3])

        # Only `Embedding` takes Seasonal
        @test_throws "are set in `Embedding`" Propagator(emb.z, y; transform = 2 => sea)
    end

    @testset "propagate / decode / extend_phase" begin
        emb = Embedding(y, 3; transform = 2 => sea)
        prop = Propagator(emb, y; prop_mode = ValueMode(), gp_kw...)
        @test DelayDynamics._vars_propagated(prop) == [1]
        @test DD._vars_extended(prop) == [1]
        @test_throws "Seasonal clocks" Propagator(emb, y; propagate = [1, 2], gp_kw...)
        @test_throws "Seasonal clocks" Propagator(emb, y; extend_phase = [2], gp_kw...)
        dec = Decoder(emb, y; gp_kw...)
        @test DelayDynamics._vars_decoded(dec) == [1]
        @test_throws "Seasonal clocks" Decoder(emb, y; decode = 2, gp_kw...)

        # The clock is the only "reduced" variable: no extension
        e1 = Embedding(y, 1; transform = 2 => sea)
        p1 = Propagator(e1, y; gp_kw...)
        @test DD._vars_extended(p1) === nothing

        # A propagator fit on z directly cannot sample the clock in a Dynamics
        praw = Propagator(emb.z, y; prop_mode = ValueMode(), gp_kw...)
        @test_throws "Seasonal clock row(s) [2]" Dynamics(emb, praw)
        pext = Propagator(emb.z, y; prop_mode = ValueMode(), propagate = 1,
            extend_phase = [1, 2], gp_kw...)
        @test_throws "extended rows" Dynamics(emb, pext)
    end

    @testset "rollout clock" begin
        emb = Embedding(y, 3; transform = 2 => sea)
        dyn = Dynamics(emb, Propagator(emb, y; prop_mode = ValueMode(), gp_kw...))
        y0 = y[(end - 9):end]
        sol = trajectory(DynamicalSystem(dyn, y0; rng = MersenneTwister(1)), 5)
        @test Array(sol; var = :y)[2, :, 1] == 160.0:165.0
        @test all(isfinite, Array(sol; var = :y)[1, :, 1])

        # A yt reset, then the increment continues from it
        yt = fill(NaN, 2, 5)
        yt[2, 2] = 10.0
        sol = trajectory(DynamicalSystem(dyn, y0; yt = ColVecs(yt), rng = MersenneTwister(1)), 5)
        @test Array(sol; var = :y)[2, :, 1] == [160.0, 161.0, 10.0, 11.0, 12.0, 13.0]

        # Increment other than 1
        t7 = 7.0 .* t
        y7 = StateSpaceSet(hcat(x, t7))
        e7 = Embedding(y7, 3; transform = 2 => Seasonal(182, increment = 7))
        d7 = Dynamics(e7, Propagator(e7, y7; prop_mode = ValueMode(), gp_kw...))
        sol = trajectory(DynamicalSystem(d7, y7[(end - 9):end]; rng = MersenneTwister(1)), 3)
        @test Array(sol; var = :y)[2, :, 1] == 7.0 .* (160:163)

        # No anchor for the clock
        y0n = Matrix(y0)
        y0n[end, 2] = NaN
        @test_throws "missing in y0's last column" DynamicalSystem(
            dyn, StateSpaceSet(y0n); rng = MersenneTwister(1))

        # Several trajectories share the clock and its reset
        sol = trajectory(
            DynamicalSystem(dyn, y0; yt = ColVecs(yt), trajectories = 3,
                rng = MersenneTwister(1)),
            4)
        @test all(==([160.0, 161.0, 10.0, 11.0, 12.0]), eachcol(Array(sol; var = :y)[2, :, :]))

        # SciML path
        prob = DiscreteProblem(dyn, y0, (0, 3))
        @test Matrix(solve(prob).y)[:, 2] == 160.0:163.0
    end

    # Exact clock coordinates of z at clock values `ts`
    function clock_z(emb, ts)
        P = outdim(emb.encoder)
        rows = only(DD._clock_phase_rows(emb.encoder))[3]
        reduce(hcat, (DD._clock_phase!(zeros(P), emb.encoder, [NaN, tc])[rows]
        for tc in ts))
    end

    @testset "phase models compute the clock" begin
        emb = Embedding(y, 3; transform = 2 => sea)
        rows = only(DD._clock_phase_rows(emb.encoder))[3]
        @test clock_z(emb, [160.0]) ≈ reshape(Vector(emb.z[end])[rows], :, 1)
        dec = Decoder(emb, y; gp_kw...)
        y0 = y[(end - 9):end]
        yt = fill(NaN, 2, 4)
        yt[2, 2] = 10.0
        ts = [160.0, 161.0, 10.0, 11.0, 12.0]
        for mode in (ValueMode(), DeltaMode(), JointMode())
            prop = Propagator(emb; prop_mode = mode, gp_kw...)
            @test DelayDynamics._vars_propagated(prop) ==
                  setdiff(1:outdim(emb.encoder), rows)
            @test dimension(rand(prop(emb.z[end:end]))) == outdim(emb.encoder) - 2
            @test size(prop(emb.z[end:end])) == size(prop)
            @test outdim(prop(emb.z[end:end])) == outdim(emb.encoder) - 2
            dyn = Dynamics(emb, prop, dec)
            for filter_phase in (true, false)
                y0f = filter_phase ? y0 : [x[end], t[end]]
                kw = filter_phase ? (;) : (; z0 = emb.z[end:end])
                sol = trajectory(
                    DynamicalSystem(dyn, y0f; yt = ColVecs(yt), filter_phase,
                        rng = MersenneTwister(1), kw...),
                    4)
                @test Array(sol; var = :y)[2, :, 1] == ts
                @test Array(sol; var = :z)[rows, :, 1] ≈ clock_z(emb, ts)
            end
        end
        @test_throws "phase coordinate(s) [3] are not modelled" rand(
            Propagator(emb; prop_mode = ValueMode(), gp_kw...)(emb.z[end:end]); idxs = 3)

        # A phase propagator fit on z directly models the clock
        @test_throws "models the Seasonal clock" Dynamics(
            emb, Propagator(emb.z; gp_kw...), dec)

        # Unfiltered: the clock comes from y0; yt only resets clocks
        dyn = Dynamics(emb, Propagator(emb; prop_mode = ValueMode(), gp_kw...), dec)
        z0 = emb.z[end:end]
        @test_throws "must give the Seasonal clock" DynamicalSystem(
            dyn, nothing; z0, filter_phase = false)
        @test_throws "only resets" DynamicalSystem(dyn, [x[end], t[end]]; z0,
            filter_phase = false, yt = ColVecs(ones(2, 3)))
        sol = trajectory(
            DynamicalSystem(dyn, [NaN, t[end]]; z0, filter_phase = false,
                rng = MersenneTwister(1)),
            2)
        @test Array(sol; var = :y)[2, :, 1] == 160.0:162.0
        @test all(isfinite, Array(sol; var = :y)[1, :, 1])
        @test_throws "expected the reported rows" DynamicalSystem(
            dyn, [1.0, 2.0, 3.0]; z0, filter_phase = false)

        # z0's clock coordinates follow y0's clock
        sol = trajectory(
            DynamicalSystem(dyn, [x[end], 5.0]; z0, filter_phase = false,
                rng = MersenneTwister(1)),
            2)
        @test Array(sol; var = :z)[rows, :, 1] ≈ clock_z(emb, [5.0, 6.0, 7.0])

        pj = Propagator(emb; prop_mode = JointMode(), gp_kw...)
        @test size(pj) == (outdim(emb.encoder), outdim(emb.encoder) - 2, 1)
        @test_throws "not modelled" mean(pj(emb.z[end:end]); idxs = 3)
        @test_throws "not modelled" var(pj(emb.z[end:end]); idxs = 3)
    end

    @testset "Float32" begin
        y32 = StateSpaceSet(Float32.(hcat(x, t)))
        emb = Embedding(y32, 3; transform = 2 => sea)
        @test eltype(emb) == Float32
        @test predict(emb, y32) == emb.z
        dyn = Dynamics(emb, Propagator(emb, y32; prop_mode = ValueMode(), gp_kw...))
        sol = trajectory(DynamicalSystem(dyn, y32[(end - 9):end]; rng = MersenneTwister(1)), 3)
        @test Array(sol; var = :y)[2, :, 1] == Float32.(160:163)
    end
end
