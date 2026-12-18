using DelayDynamics
using Random
using Test

@testset "Embedding description and train" begin
    y = StateSpaceSet(randn(Xoshiro(1), 120, 2))
    Y = Matrix(y)

    @testset "a description holds settings only" begin
        e = Embedding(3; τ = 2, reduce_phase = PCAReducer())
        @test e isa Embedding{Nothing}
        @test e.d == 3 && e.τ == 2
        @test e.reduce_phase == PCAReducer()
        @test e.encoder === nothing && e.z === nothing
        @test Embedding([3, 1]).d == [3, 1]
        @test Embedding(2 => 3).d == (2 => 3)
        @test Embedding([1:2 => 2]).d == [1:2 => 2]
    end

    @testset "eager checks need no data" begin
        @test_throws "every entry of d must be positive" Embedding(0)
        @test_throws "every entry of d must be positive" Embedding([2, 0])
        @test_throws "d takes" Embedding(2.5)
        @test_throws "every entry of τ must be positive" Embedding(3; τ = 0)
        @test_throws "rows => value" Embedding([1:2 => 2, 3])
        @test_throws ArgumentError Embedding([true, true])
        @test Embedding(Any[3, 1, 3]).d == Any[3, 1, 3]
        # A row out of range needs the data: train checks it
        @test_throws "1:2" train(Embedding([4 => 2]), y)
        @test_throws "takes the delay, not data" Embedding(y)
        @test_throws "takes the delay, not data" Embedding(Y')
        @test_throws "takes the delay, not data" Embedding(randn(10))
    end

    @testset "train fits from the description and changes nothing" begin
        e = Embedding(3; reduce_phase = PCAReducer())
        t = train(e, y)
        @test t isa Embedding{Float64}
        @test e.encoder === nothing    # unchanged
        @test (t.d, t.τ, t.reduce_phase) == (e.d, e.τ, e.reduce_phase)
        @test length(t) == length(y) - 2
        @test Matrix(predict(t, y)) ≈ Matrix(t.z)
        # Training a trained embedding fits again from its settings
        t2 = train(t, StateSpaceSet(2 .* Y))
        @test t2.encoder !== t.encoder
        @test length(t2) == length(t)
        # Same result as the deprecated data constructors, which warn
        old = @test_deprecated Embedding(y, 3; reduce_phase = PCAReducer())
        @test Matrix(old.z) == Matrix(t.z)
        v = randn(Xoshiro(3), 40)
        old_v = @test_deprecated Embedding(v, 2, 1)
        @test Matrix(old_v.z) == Matrix(train(Embedding(2), v).z)
        # A vector `d` is copied: changing the caller's vector later changes nothing
        dv = [3, 1]
        e2 = Embedding(dv)
        dv[1] = 5
        @test e2.d == [3, 1]
        # A vector of numbers is one variable
        @test size(train(Embedding(3), randn(Xoshiro(2), 50)), 1) == 1
    end

    @testset "untrained guards" begin
        e = Embedding(3)
        @test_throws "needs a trained Embedding" size(e)
        @test_throws "needs a trained Embedding" length(e)
        @test_throws "needs a trained Embedding" predict(e, y)
        @test_throws "needs a trained Embedding" train(Propagator(; space = PhaseSpace()), e)
        @test_throws "needs a trained Embedding" train(Propagator(), e, y)
        @test_throws "needs a trained Embedding" train(Decoder(), e, y)
        t = train(Embedding(3; reduce_phase = PCAReducer()), y)
        p = train(Propagator(; space = PhaseSpace(), iterations = 5), t)
        d = train(Decoder(; iterations = 5), t, y)
        @test_throws "descriptions only or trained parts only" DelayMap(e, p, d)
        @test_throws "descriptions only or trained parts only" DelayMap(e,
            train(Propagator(; iterations = 5), t, y))
    end

    @testset "parts check the length of y" begin
        t = train(Embedding(3; reduce_phase = PCAReducer()), y)
        n = length(t)
        dec = Decoder(; iterations = 5)
        # The training data and its aligned tail both work
        @test train(dec, t, y) isa Decoder{Float64}
        @test train(dec, t, StateSpaceSet(Y[(end - n + 1):end, :])) isa Decoder{Float64}
        @test_throws "the Embedding was trained on 120" train(
            dec, t, StateSpaceSet(Y[2:end, :]))
        @test_throws "the Embedding was trained on 120" train(
            Propagator(; iterations = 5), t, StateSpaceSet(Y[1:100, :]))
        # A plain Matrix is dims × samples
        @test_throws "the Embedding was trained on 120" train(
            dec, t, permutedims(Y[1:100, :]))
    end
end

@testset "Propagator and Decoder descriptions and train" begin
    y = StateSpaceSet(randn(Xoshiro(1), 120, 2))
    Y = Matrix(y)
    t = train(Embedding(3; reduce_phase = PCAReducer()), y)
    gp = (; iterations = 5)

    @testset "a description holds settings only" begin
        p = Propagator(; mode = DeltaMode(), dt = [2, 1, 2], correlate = ResidualCopula())
        @test p isa Propagator{Nothing}
        @test p.core === nothing
        @test p.space == DataSpace() && p.mode == DeltaMode()
        @test p.dt == [1, 2]    # sorted and unique
        @test p.correlate == ResidualCopula()
        @test Propagator().extend_phase === nothing
        d = Decoder(; predict = 1, gp...)
        @test d isa Decoder{Nothing}
        @test d.predictor === nothing && d.predict == 1 && d.iterations == 5
        # A vector `predict` is copied
        rows = [1, 2]
        d2 = Decoder(; predict = rows)
        rows[1] = 2
        @test d2.predict == [1, 2]
        @test Decoder(; predict = 1:2).predict == [1, 2]    # a range becomes a Vector
        @test Propagator(; predict = 1:2).predict == [1, 2]
    end

    @testset "eager checks need no data" begin
        @test_throws "dt must be positive" Propagator(; dt = 0)
        @test_throws "dt must have at least one lag" Propagator(; dt = Int[])
        @test_throws "a PhaseSpace propagator forecasts every phase coordinate" Propagator(;
            space = PhaseSpace(), predict = 1)
        @test_throws MethodError Propagator(; transform = log)    # the Embedding's setting
        @test_throws MethodError Decoder(; bound = (0, Inf))
    end

    @testset "train fits from the description and changes nothing" begin
        p = Propagator(; mode = DeltaMode(), gp...)
        pt = train(p, t, y)
        @test pt isa Propagator{Float64, DataSpace, DeltaMode}
        @test p.core === nothing    # unchanged
        @test (pt.mode, pt.dt, pt.iterations) == (p.mode, p.dt, p.iterations)
        @test idxs_predicted(pt) == [1, 2]
        @test size(pt) == (2 + outdim(t.encoder), 2, 1)    # extended with both rows
        # Training a trained propagator fits again from its settings
        @test train(pt, t, y).core !== pt.core
        # A phase propagator needs no data, unless it is extended
        pp = train(Propagator(; space = PhaseSpace(), gp...), t)
        @test pp isa Propagator{Float64, PhaseSpace, JointMode}
        @test idxs_extended(pp) === nothing
        @test_throws "use train(prop, emb, y)" train(Propagator(; gp...), t)
        @test_throws "use train(prop, emb, y)" train(
            Propagator(; space = PhaseSpace(), extend_phase = true), t)
        # A decoder
        d = Decoder(; correlate = ResidualCopula(), gp...)
        dt = train(d, t, y)
        @test d.predictor === nothing
        @test dt.correlate == ResidualCopula() && dt.predictor !== nothing
        @test size(dt) == (outdim(t.encoder), 2)
        # Trained parts compose into a DelayMap
        @test DelayMap(t, pt) isa DelayMap
        @test DelayMap(t, pp, dt) isa DelayMap
    end

    @testset "same fit as the deprecated data constructors" begin
        pt = train(Propagator(; mode = ValueMode(), extend_phase = false, gp...), t, y)
        old = @test_deprecated Propagator(
            t, y; mode = ValueMode(), extend_phase = false, gp...)
        @test old isa Propagator{Float64}
        z_end = t.z[end]
        @test Matrix(mean(old(z_end))) ≈ Matrix(mean(pt(z_end)))
        dt = train(Decoder(; gp...), t, y)
        old_d = @test_deprecated Decoder(t, y; gp...)
        @test Matrix(mean(old_d(z_end))) ≈ Matrix(mean(dt(z_end)))
        @test_deprecated Propagator(t; gp...)
        @test_deprecated Propagator(t.z, y; gp...)
        @test_deprecated Propagator(t.z; gp...)
        @test_deprecated Decoder(t.z, y; gp...)
    end

    @testset "untrained parts" begin
        p = Propagator()
        d = Decoder()
        z = randn(4)
        for f in (size, indim, outdim, idxs_predicted)
            @test_throws "$f needs a trained Propagator: use train(prop, emb, y) first" f(p)
            @test_throws "needs a trained Decoder: use train(dec, emb, y) first" f(d)
        end
        @test_throws "idxs_extended needs a trained Propagator" idxs_extended(p)
        @test_throws "needs a trained Propagator" p(z)
        @test_throws "needs a trained Decoder" d(z)
        @test_throws "needs a trained Decoder" d(ColVecs(randn(4, 2)))
        pp = train(Propagator(; space = PhaseSpace(), gp...), t)
        mixed = "descriptions only or trained parts only"
        @test_throws mixed DelayMap(t, p)
        @test_throws mixed DelayMap(t, pp, d)
        @test_throws mixed DelayMap(t,
            Propagator(; space = PhaseSpace()), train(Decoder(; gp...), t, y))
        @test_throws mixed DelayMap(Embedding(3), pp, d)
    end

    @testset "trained parts must share one element type" begin
        t32 = train(Embedding(3; reduce_phase = PCAReducer()),
            StateSpaceSet(Float32.(Y)))
        p64 = train(Propagator(; extend_phase = false, gp...), t, y)
        @test_throws "must share one element type, got Float32, Float64" DelayMap(t32, p64)
    end

    @testset "DelayMap descriptions and train" begin
        e = Embedding(3; reduce_phase = PCAReducer())
        r = DelayMap(e, Propagator(; mode = ValueMode(), extend_phase = false, gp...))
        @test eltype(r) === Nothing && r.decoder === nothing
        @test_throws "DynamicalSystem needs a trained DelayMap: use train(rule, y) first" DynamicalSystem(r, y)
        @test_throws "DiscreteProblem needs a trained DelayMap" DiscreteProblem(r, y, 3)
        @test_throws "needs a decoder" DelayMap(e, Propagator(; space = PhaseSpace()))
        @test_throws "takes no decoder" DelayMap(e, Propagator(), Decoder())
        # train(DelayMap) is train of each part on the trained embedding
        rt = train(r, y)
        @test rt isa DelayMap{Float64} && r.embedding.encoder === nothing
        pt = train(r.propagator, t, y)
        @test Matrix(mean(rt.propagator(t.z[end]))) ≈ Matrix(mean(pt(t.z[end])))
        rp = train(
            DelayMap(e, Propagator(; space = PhaseSpace(), gp...),
                Decoder(; predict = 2, gp...)), y)
        @test idxs_predicted(rp) == [2]
        # Row and correlate settings are checked against the embedding before any GP fit
        @test_throws "not among the decoder rows" train(
            DelayMap(e, Propagator(; space = PhaseSpace(), iterations = 10^6),
                Decoder(; correlate = [1, 9])), y)
    end
end
