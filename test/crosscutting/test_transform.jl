using DelayDynamics
using DelayDynamics: TransformedPropagator
using Random
using Statistics
using StatsBase
using Test

const DD = DelayDynamics

@testset "transform" begin
    Random.seed!(42)
    gp_kw = (; noise = Homoscedastic(), iterations = 5)
    data_kw = (; propagator = PropagatorOptions(; gp_kw...))
    phase_kw = (; data_kw..., decoder = DecoderOptions(; gp_kw...))
    emb_kw = (; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))

    # Positive, seasonal, 2-variable data: valid for log and asinh alike
    N = 120
    t = range(0, 6π, length = N)
    Y = hcat(exp.(sin.(t) .+ 0.1 .* randn(N)), 3 .+ cos.(t) .+ 0.1 .* randn(N))
    y = StateSpaceSet(Y)

    @testset "grammar" begin
        D2 = permutedims(Y)
        @test DD._fit_transf(D2, nothing) isa DD.NoStage
        @test DD._fit_transf(D2, identity) isa DD.NoStage
        tr = DD._fit_transf(D2, log)
        @test tr.vars_transformed == [1, 2]
        tr = DD._fit_transf(D2, 2 => log)
        @test tr.vars_transformed == [2]
        tr = DD._fit_transf(D2, [2 => log, 1 => asinh])
        @test tr.vars_transformed == [1, 2] && tr.fs[1].f === asinh && tr.fs[2].f === log
        tr = DD._fit_transf(D2, [[1] => asinh, 2 => x -> x^2])   # mixed pair types
        @test tr.vars_transformed == [1, 2] && tr.fs[1].f === asinh
        tr = DD._fit_transf(D2, [[1, 2] => sqrt])
        @test tr.vars_transformed == [1, 2]
        @test tr.s ≈ vec(std(D2; dims = 2))
        @test_throws "need a function" DD._fit_transf(D2, [1, 2])
        @test_throws "names a row twice" DD._fit_transf(D2, [1 => log, [1, 2] => asinh])
        @test_throws "names a row twice" DD._fit_transf(D2, [1, 1] => log)
        @test DD._fit_transf([1 2 3; 4 5 7], nothing) isa DD.NoStage      # integer data
        @test DD._fit_transf([1 2 3; 4 5 7], log) isa DD.RowTransform{Float64}
        @test_throws "flat list of rows" DD._fit_transf(D2, [[1 => log]])
        @test_throws "must be in 1:2" DD._fit_transf(D2, 3 => log)
        @test_throws "takes `nothing`" DD._fit_transf(D2, "log")
        @test DD._fit_transf(D2, Int[]) isa DD.NoStage        # empty spec, like reduce_delay
        @test_throws "got [3]" DD._fit_transf(D2, 3 => log)
    end

    @testset "fit-time checks" begin
        Z = permutedims(hcat(abs.(randn(50)), randn(50)))
        Z[1, 7] = 0.0
        @test_throws "use asinh instead of log" DD._fit_transf(Z, 1 => log)
        @test_throws "not defined" DD._fit_transf(Z, 2 => log)       # log of a negative
        @test_throws "not monotone" DD._fit_transf(Z, 2 => x -> x^2)
        @test_throws "not monotone" DD._fit_transf(Z, 2 =>
            setinverse(x -> x^2, sqrt))
        @test_throws "does not undo it" DD._fit_transf(Z, 2 =>
            setinverse(x -> 2x, identity))
        @test_throws "is constant" DD._fit_transf(fill(2.0, 1, 10), asinh)
        @test_throws "fewer than 2" DD._fit_transf([1.0 NaN NaN], asinh)
        # Float32 rounding ties (distinct y, equal log(y/s)) are not folds
        x32 = Float32.(1.0e4 .+ 0.5 .* randn(MersenneTwister(2), 150))
        @test DD._fit_transf(permutedims(x32), log) isa DD.RowTransform{Float32}
        # NaN (missing) entries are skipped by the fit and stay NaN through the map
        W = permutedims(Y)
        W[1, 5] = NaN
        tr = DD._fit_transf(W, log)
        U = DD._forward(tr, W)
        @test isnan(U[1, 5]) && count(isnan, U) == 1
    end

    @testset "inverses: closed form, numerical, outside the image" begin
        D2 = permutedims(Y)
        closed = DD._fit_transf(D2, log)
        @test DD.InverseFunctions.inverse(closed.fs[1]).f === exp
        for f in (x -> asinh(x), x -> sqrt(x), x -> -log(x))   # no closed form known
            tr = DD._fit_transf(D2, f)
            @test DD.InverseFunctions.inverse(tr.fs[1]).f isa DD._NumInverse
            U = DD._forward(tr, D2)
            @test DD._inverse!(copy(U), tr, 1:2) ≈ D2 rtol = 1.0e-10
            # extrapolation beyond the training range still inverts
            far = DD._forward(tr, 10 .* D2)
            @test DD._inverse!(far, tr, 1:2) ≈ 10 .* D2 rtol = 1.0e-8
        end
        # `inverse(Base.Fix2(^, 2))` throws a DomainError: the numerical fallback takes over
        @test_throws DomainError DD.InverseFunctions.inverse(Base.Fix2(^, 2))
        tr = DD._fit_transf(D2, Base.Fix2(^, 2))
        @test DD._inverse!(DD._forward(tr, D2), tr, 1:2) ≈ D2 rtol = 1.0e-10
        # bisection toward a domain edge: the root of log(x) = -300 is representable
        tr = DD._fit_transf(D2, x -> log(x))
        @test DD.InverseFunctions.inverse(tr.fs[1])(-300.0) ≈ exp(-300.0) rtol = 1.0e-10
        # `sqrt` is clamped at the edge of its domain: u < 0 maps to y = 0, with no warning
        tr = DD._fit_transf(D2, sqrt)
        @test tr.ulo == [0.0, 0.0]
        B = @test_logs DD._inverse!([-0.5 1.0; 2.0 3.0], tr, 1:2)
        @test B[1, 1] == 0 && all(>(0), B[[2, 3, 4]])
        # a lambda that folds outside the training range (x^2 at 0) is inverted on the
        # right branch, and clamped at the fold
        Ypos = permutedims(collect(range(1.0, 10.0, length = 50)))
        tr = DD._fit_transf(Ypos, x -> x^2)
        g = DD.InverseFunctions.inverse(tr.fs[1])
        x_in = 0.5 / tr.s[1]          # below the training range, inside the image
        @test g(x_in^2) ≈ x_in rtol = 1.0e-8
        @test abs(only(DD._inverse!([-1.0;;], tr, 1:1))) < 1.0e-12
        # a value outside the image of `exp` maps to NaN, with one warning
        tr = DD._fit_transf(D2, x -> exp(x))
        A = [-1.0 1.0; 2.0 3.0]
        A = @test_logs (:warn, r"outside the image") DD._inverse!(A, tr, 1:2)
        @test isnan(A[1, 1]) && all(isfinite, A[[2, 3, 4]])
        # Float32 stays Float32
        tr32 = DD._fit_transf(Float32.(D2), x -> asinh(x))
        @test DD._inverse!(DD._forward(tr32, Float32.(D2)), tr32, 1:2) isa Matrix{Float32}
    end

    @testset "Embedding: unit-free, stored, predict symmetric" begin
        emb = Embedding(y, 3; transform = asinh, emb_kw...)
        @test emb.encoder.transform isa DD.RowTransform
        @test Matrix(predict(emb.encoder, y)) ≈ Matrix(emb.z) atol = 1.0e-10
        # dividing by s makes the result independent of the data's units
        emb1000 = Embedding(StateSpaceSet(1000 .* Y), 3; transform = asinh, emb_kw...)
        @test abs.(Matrix(emb1000.z)) ≈ abs.(Matrix(emb.z)) rtol = 1.0e-8   # PCA signs
        # and it is a real change, not a no-op
        kw2 = (; reduce_delay = nothing, reduce_phase = PCAReducer(n_components = 2))
        @test !(abs.(Matrix(Embedding(y, 3; kw2...).z)) ≈
                abs.(Matrix(Embedding(y, 3; transform = asinh, kw2...).z)))
    end

    @testset "inheritance and consistency checks" begin
        emb = Embedding(y, 3; transform = log, emb_kw...)
        prop_e = Propagator(emb, y; gp_kw...)
        prop_z = Propagator(emb.z, y; transform = log, gp_kw...)
        @test prop_e isa TransformedPropagator
        @test prop_e.transform == prop_z.transform == emb.encoder.transform
        @test_throws "inherits the embedding" Propagator(emb, y; transform = log, gp_kw...)
        @test_throws "inherits the embedding" Decoder(emb, y; transform = log, gp_kw...)
        @test_throws MethodError Decoder(emb.z, y; transf = log, gp_kw...)   # no such keyword

        # A Dynamics refuses components fit with different transforms...
        prop_raw = Propagator(emb.z, y; gp_kw...)
        @test_throws "different `transform`s" Dynamics(emb, prop_raw)
        dec_raw = Decoder(emb.z, y; gp_kw...)
        @test_throws "different `transform`s" Dynamics(emb, Propagator(emb; gp_kw...), dec_raw)
        # ...and stores the one shared transform
        dyn = Dynamics(emb, prop_e)
        @test DelayDynamics._transform(dyn) == emb.encoder.transform
        # ...and keeps the parts as given, in raw units; only the rollout runs in u
        @test dyn.embedding === emb && dyn.propagator === prop_e
        @test dyn.embedding.encoder.transform == emb.encoder.transform
        @test dyn.rollout_encoder.transform isa DD.NoStage
        @test Matrix(predict(dyn.embedding, y)) ≈ Matrix(dyn.embedding.z) atol = 1.0e-10
        @test Dynamics(emb, prop_z).decoder === nothing      # same f and s: accepted

        # A fitted transform is reused as is, never refit: a truncated y or a lambda
        # embedding still gives a part that a Dynamics with `emb` accepts
        n = length(emb.z)
        y_al = StateSpaceSet(Y[(end - n + 1):end, :])
        prop_f = Propagator(emb.z, y_al; transform = emb.encoder.transform, gp_kw...)
        @test prop_f.transform === emb.encoder.transform
        @test Dynamics(emb, prop_f).decoder === nothing
        @test_throws "different `transform`s" Dynamics(
            emb, Propagator(emb.z, y_al; transform = log, gp_kw...))   # refit on fewer points
        emb_l = Embedding(y, 3; transform = x -> log(x), emb_kw...)
        dec_f = Decoder(emb_l.z, y; transform = emb_l.encoder.transform, gp_kw...)
        @test Dynamics(emb_l, Propagator(emb_l; gp_kw...), dec_f).decoder !== nothing
        # no transform (`NoStage`) passes through as no transform
        emb_0 = Embedding(y, 3; emb_kw...)
        @test !(Propagator(emb_0.z, y; transform = emb_0.encoder.transform, gp_kw...) isa
                TransformedPropagator)
        @test_throws "only 1 rows" Decoder(emb.z, StateSpaceSet(Y[:, 1:1]);
            transform = emb.encoder.transform, gp_kw...)
    end

    # A transformed rollout must equal the untransformed rollout of hand-transformed data,
    # mapped back by hand: the forward map at entry, the inverse at output, nothing else.
    s = vec(std(Y; dims = 1))
    U = log.(Y ./ s')
    yu = StateSpaceSet(U)
    back(A) = exp.(A) .* s     # u → raw, rows = variables

    @testset "Data-space Dynamics (extend_phase = $extend) rollout ≡ hand-transformed" for extend in (false, true)
        # `extend_phase` needs a delay reducer to have anything to prepend
        kw = extend ? (; reduce_delay = PCAReducer()) : emb_kw
        opts = (; propagator = PropagatorOptions(; extend_phase = extend, gp_kw...))
        dyn = Dynamics(y, 3; transform = log, kw..., opts...)
        dyn_u = Dynamics(yu, 3; kw..., opts...)
        @test ((dyn.decoder === nothing &&
                DelayDynamics._input(dyn.propagator) isa DelayDynamics.ExtendedInput)) ==
              extend
        # the user's case: the stored embedding keeps its transform and maps raw data
        @test dyn.embedding.encoder.transform isa DD.RowTransform
        @test Matrix(predict(dyn.embedding, y)) ≈ Matrix(dyn.embedding.z) atol = 1.0e-10
        A = Array(trajectory(
            DynamicalSystem(dyn, y; trajectories = 4,
                rng = MersenneTwister(1)), 6))
        sys_u = DynamicalSystem(dyn_u, yu; trajectories = 4, rng = MersenneTwister(1))
        Au = Array(trajectory(sys_u, 6))
        @test A ≈ back(Au) rtol = 1.0e-6
        @test all(>(0), A)
        # the IC column is the raw data
        @test A[:, 1, 1] ≈ Y[end, :]
        # raw data outside `f`'s domain cannot enter the model as ±Inf
        Y0 = copy(Y)
        Y0[end, 1] = 0.0
        @test_throws "not finite at y = 0.0" DynamicalSystem(dyn, StateSpaceSet(Y0))
        # current_state reports raw units too
        sys = DynamicalSystem(dyn, y; trajectories = 2, rng = MersenneTwister(2))
        sol = trajectory(sys, 3)
        @test current_state(sys).y[2] ≈ Array(sol; var = :y)[:, end, 2]
        @test current_state(sys, 1).y ≈ Array(sol; var = :y)[:, end, 1]
        # reinit! starts again from the same raw history
        reinit!(sys)
        @test current_state(sys).y[1] ≈ Y[end, :]
        # ensemble statistics of the raw solution are those of the inverted samples
        @test Matrix(quantile(sol, 0.5).y) ≈
              permutedims(median(Array(sol; var = :y); dims = 3)[:, :, 1])
    end

    @testset "Phase-space Dynamics rollouts in raw units" begin
        dyn = Dynamics(
            y, 3; prop_space = PhaseSpace(), transform = log, emb_kw..., phase_kw...)
        @test DelayDynamics._transform(dyn) ==
              Embedding(y, 3; transform = log, emb_kw...).encoder.transform
        A = Array(trajectory(DynamicalSystem(dyn, y; trajectories = 3), 5))
        @test size(A, 1) == 2 && all(>(0), A)
        dyn = Dynamics(y, 3; prop_space = PhaseSpace(), transform = log, emb_kw...,
            data_kw..., decoder = DecoderOptions(; decode = [2], gp_kw...))
        # unfiltered: z0 drives, the reported rows are `decode = [2]`, raw
        z0 = ColVecs(Matrix(Embedding(y, 3; transform = log, emb_kw...).z)[end:end, :]')
        sys = DynamicalSystem(dyn; z0, filter_phase = false, trajectories = 3)
        sol = trajectory(sys, 5)
        @test sol.save_idxs == [2]
        @test all(x -> 1 < x < 6, Array(sol; var = :y))      # row 2 lives near 3 ± 1
        # a raw y0 override is reported as given
        sys = DynamicalSystem(dyn, [3.5]; z0, filter_phase = false)
        @test current_state(sys).y[1] ≈ [3.5]
    end

    @testset "exogenous row with yt in raw units" begin
        emb = Embedding(y, 3; transform = log, emb_kw...)
        prop = Propagator(emb, y; propagate = [1], extend_phase = false, gp_kw...)
        dyn = Dynamics(emb, prop)
        h = 4
        yt = fill(NaN, 2, h)
        yt[2, :] = range(2.5, 3.5, length = h)
        sol = trajectory(DynamicalSystem(dyn, y; yt = ColVecs(yt), trajectories = 2), h)
        @test Array(sol; var = :y)[2, 2:end, 1] ≈ yt[2, :]
    end

    @testset "bound" begin
        D2 = permutedims(Y)
        tr = DD._fit_transf(D2, nothing; bound = 0)      # bound only, no transform
        @test tr.vars_transformed == [1, 2] && tr.s == [1.0, 1.0] && tr.ulo == [0.0, 0.0]
        @test all(f -> f.f === identity, tr.fs)
        tr = DD._fit_transf(D2, 1 => asinh; bound = [2 => (0, 10)])
        @test tr.vars_transformed == [1, 2] && tr.uhi == [Inf, 10.0]
        @test DD._inverse!([-1.0; 12.0;;], tr, 1:2) ≈ [sinh(-1.0) * tr.s[1]; 10.0;;]   # row 1 unbounded
        @test_throws "lower bound 1 ≥ upper bound 0" DD._fit_transf(
            D2, nothing; bound = (1, 0))
        # raw outputs never miss a bound by rounding in the round trip through `f`
        @test all(range(0.01, 10, length = 500)) do b
            trb = DD._fit_transf(reshape([b, b + 1, b + 3], 1, :), log; bound = b)
            only(DD._inverse!(fill(-50.0, 1, 1), trb, [1])) ≥ b
        end
        t0 = DD._fit_transf(D2, nothing; bound = 0.0)
        t1 = DD._fit_transf(D2, nothing; bound = -0.0)
        @test t0 == t1 && hash(t0) == hash(t1)
        @test_throws "outside its bound" DD._fit_transf(D2, nothing; bound = 2 => (0, 1))
        emb = Embedding(y, 3; transform = asinh, bound = 0, emb_kw...)
        @test_throws "already carries its bounds" Propagator(
            emb.z, y; transform = emb.encoder.transform, bound = 0, gp_kw...)
        # parts must share the bounds too
        @test_throws "different `transform`s" Dynamics(
            emb, Propagator(emb.z, y; transform = asinh, gp_kw...))

        # censoring inside the rollout: a series near 0 with no transform goes negative
        # unbounded, never with `bound = 0`
        Random.seed!(3)
        Z0 = StateSpaceSet(hcat(max.(0, sin.(t)) .+ 0.02 .* rand(N), Y[:, 2]))
        kw = (; emb_kw...,
            propagator = PropagatorOptions(; extend_phase = false, prop_mode = DeltaMode(), gp_kw...))
        A0 = Array(trajectory(
            DynamicalSystem(Dynamics(Z0, 3; kw...), Z0;
                trajectories = 50, rng = MersenneTwister(1)),
            30))
        A1 = Array(trajectory(
            DynamicalSystem(Dynamics(Z0, 3; bound = 1 => 0, kw...),
                Z0; trajectories = 50, rng = MersenneTwister(1)),
            30))
        @test minimum(A0[1, :, :]) < 0
        @test minimum(A1[1, :, :]) == 0
        # observed data outside a bound throw
        dyn = Dynamics(Z0, 3; bound = 1 => 0, kw...)
        Zneg = Matrix(Z0)
        Zneg[end, 1] = -1.0
        @test_throws "y0 has a value of row 1" DynamicalSystem(dyn, StateSpaceSet(Zneg))
        yt = fill(NaN, 2, 3)
        yt[1, 2] = -1.0
        @test_throws "yt has a value of row 1" DynamicalSystem(dyn, Z0; yt = ColVecs(yt))
    end

    @testset "Monte Carlo mean/var in raw units are accurate in Float32" begin
        # one-pass E[y²] - E[y]² cancelled here: a tiny variance on a mean near 1e4
        Random.seed!(1)
        n = 150
        τ = range(0, 8π, length = n)
        Y32 = Float32.(hcat(1.0e4 .+ 2 .* sin.(τ) .+ 0.5 .* randn(n), 50 .+ cos.(τ) .+
                                                                      0.2 .* randn(n)))
        y32 = StateSpaceSet(Y32)
        emb = Embedding(y32, 3; transform = 2 => log)
        fd = Decoder(emb, y32; gp_kw...)(emb.z[end:end])
        _, v = mean_and_var(fd; rng = MersenneTwister(1), n_samples = 1000)
        S = reduce(hcat, [Vector(rand(MersenneTwister(k), fd)[1]) for k in 1:1000])
        @test Vector(v[1]) ≈ vec(var(Float64.(S); dims = 2)) rtol = 0.2
        fp = Propagator(emb, y32; prop_mode = ValueMode(), extend_phase = false, gp_kw...)(
            emb.z[end:end])
        _, vp = mean_and_var(fp, y32; rng = MersenneTwister(1), n_samples = 1000)
        Sp = reduce(hcat, [Vector(rand(MersenneTwister(k), fp, y32)[1]) for k in 1:1000])
        @test Vector(vp[1]) ≈ vec(var(Float64.(Sp); dims = 2)) rtol = 0.2
    end

    @testset "public propagator/decoder outputs are raw" begin
        emb = Embedding(y, 3; transform = log, emb_kw...)
        z = emb.z
        n = length(z)
        zs = ColVecs(Matrix(z)[end:end, :]')
        for mode in (ValueMode(), DeltaMode(), JointMode())
            fp = Propagator(emb, y; prop_mode = mode, extend_phase = false, gp_kw...)(zs)
            smp = mode isa ValueMode ? rand(fp) :
                  rand(fp, ColVecs(permutedims(Y[end:end, :])))
            @test all(>(0), smp[1])
        end
        fd = Decoder(emb, y; gp_kw...)(Vector(z[end]))
        @test all(>(0), rand(fd)[1])
        m, v = mean_and_var(fd; n_samples = 200)
        @test all(>(0), Matrix(m)) && all(>=(0), Matrix(v))
    end
end
