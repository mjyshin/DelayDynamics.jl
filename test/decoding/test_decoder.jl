using DelayDynamics
using DelayDynamics: FiniteDecoder
using DelayDynamics.DynamicalSystemsBase.StateSpaceSets: SVector
using Random
using Test

include("../helpers.jl")

@testset "Decoder" begin
    Random.seed!(7)
    n_vars, N = 2, 60
    y = randn(N, n_vars)   # N×M: samples × features

    emb = fit_emb(StateSpaceSet(y), 2, 1;
        reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))
    z = emb.z                                          # StateSpaceSet (n × P)
    n = length(emb.z)
    Yt = StateSpaceSet(y[(end - n + 1):end, :])        # aligned N×M slice → SSS

    dec = fit_dec(z, Yt; noise = Homoscedastic())
    @test dec isa Decoder
    @test indim(dec) == outdim(emb.encoder)
    @test outdim(dec) == n_vars

    @testset "selecting a row the decoder does not decode throws" begin
        fd = dec(Vector(z[end]))
        @test_throws "not decoded" mean(fd; idxs = 3)
        @test_throws "not decoded" rand(fd; idxs = [1, 3])
    end

    @testset "rand produces n_vars outputs" begin
        z_last = z[end]              # SVector{P, T}: last point
        fd_single = dec(Vector(z_last))              # pin → FiniteDecoder (1-point batch)
        y_sample = rand(fd_single)                   # → StateSpaceSet{D, T}, 1 point
        @test length(y_sample) == 1
        @test dimension(y_sample) == n_vars
        @test all(isfinite, y_sample[1])

        # Batch: last 3 points (P×3 column-major)
        Z_batch = ColVecs(transpose(Matrix(z)[(end - 2):end, :]))
        fd_batch = dec(Z_batch)
        Y_batch = rand(fd_batch)                     # → StateSpaceSet{D, T}, 3 points
        @test length(Y_batch) == 3
        @test dimension(Y_batch) == n_vars
    end

    @testset "mean/var/std/mean_and_var/mean_and_std on a plain (non-transformed) FiniteDecoder" begin
        # `rand` is exercised above; the direct-computation moment accessors (as opposed
        # to the transformed `FiniteDecoder`'s Monte-Carlo path, covered in test_transform.jl) are
        # otherwise never called on a base Decoder anywhere in the suite.
        Z_batch = ColVecs(transpose(Matrix(z)[(end - 2):end, :]))
        fd = dec(Z_batch)

        μ = mean(fd)
        @test length(μ) == 3
        @test dimension(μ) == n_vars
        @test all(isfinite, Matrix(μ))

        σ2 = var(fd)
        @test dimension(σ2) == n_vars
        # y(t) is a row of the delay window that z(t) reduces, so the decoder is almost exact
        # at these training points: the variance is about 1e-9, and roundoff below 0 is
        # floored to exactly 0.
        @test all(Matrix(σ2) .>= 0)
        @test maximum(Matrix(σ2)) < 1e-6
        # Away from the training points the variance is strictly positive.
        fd_far = dec(ColVecs(3 .* randn(MersenneTwister(1), indim(dec), 4)))
        @test all(Matrix(var(fd_far)) .> 0)

        σ = std(fd)
        @test Matrix(σ) ≈ sqrt.(Matrix(σ2))

        μ2, σ2_2 = mean_and_var(fd)
        @test Matrix(μ2) ≈ Matrix(μ)
        @test Matrix(σ2_2) ≈ Matrix(σ2)

        μ3, σ3 = mean_and_std(fd)
        @test Matrix(μ3) ≈ Matrix(μ)
        @test Matrix(σ3) ≈ Matrix(σ)
    end

    @testset "constructor validation" begin
        # fit_dec(z, y; ...) always derives disjoint/sorted/positive idxs_independent/idxs_correlated
        # internally, so these invariants can only be violated by calling the low-level
        # positional Decoder(gp_independent, gp_correlated, idxs_independent, idxs_correlated) constructor
        # directly — still worth guarding since it's public API.
        dec_corr = fit_dec(z, Yt; noise = Homoscedastic(), correlate = ResidualCopula())
        @test only(dec_corr.predictor.gps_correlated) !== nothing
        gp_i, gp_c = only(dec.predictor.gps_independent),
        only(dec_corr.predictor.gps_correlated)   # both outdim == n_vars == 2

        @test_throws ArgumentError Decoder(nothing, nothing, Int[], Int[])
        @test_throws ArgumentError Decoder(gp_i, gp_c, [1, 2], [2, 3])   # not disjoint
        @test_throws ArgumentError Decoder(gp_i, nothing, [0, 1], Int[])   # non-positive
        @test_throws ArgumentError Decoder(gp_i, nothing, [2, 1], Int[])   # unsorted
        @test_throws DimensionMismatch Decoder(gp_i, nothing, [1], Int[])   # length mismatch
        @test_throws "predict must be a subset of the rows of y, got [5]" fit_dec(
            z, Yt; predict = 5, noise = hom(iterations = 5))
    end
end

@testset "exact decoder" begin
    gp = (; noise = hom(iterations = 5))
    exact(dec) = dec.predictor isa DelayDynamics.ExactPredictor
    n = 150
    Y = cumsum(randn(Xoshiro(3), n, 2); dims = 1) .* [1 30] .+ [5 -200]
    y = StateSpaceSet(Y)
    newest(y, emb) = Matrix(y)[(end - length(emb.z) + 1):end, :]

    @testset "it returns the newest value: $name" for (name, emb) in [
        "no reduction" => Embedding(4; reduce_delay = nothing),
        "lags and unequal d" => Embedding([4, 2]; τ = [2, 3], reduce_delay = nothing),
        "no delay" => Embedding(1),
        "all components, per row" =>
            Embedding(4; reduce_delay = PCAReducer(n_components = 4)),
        "all components, pooled" => Embedding(
            3; reduce_delay = nothing, reduce_phase = PCAReducer(n_components = 6)),
        "both reducers" => Embedding(3; reduce_delay = PCAReducer(n_components = 3),
            reduce_phase = PCAReducer(n_components = 6)),
        "one row passes through" => Embedding(
            3; reduce_delay = 1 => PCAReducer(n_components = 3))]
        for T in (Float64, Float32)
            yT = StateSpaceSet(T.(Y))
            e = train(emb, yT)
            dec = @test_logs min_level=Base.CoreLogging.Info train(Decoder(), e, yT)
            @test exact(dec) && eltype(dec) === T && size(dec) == (outdim(e.encoder), 2)
            fd = dec(e.z)
            @test Matrix(mean(fd))≈newest(yT, e) rtol=(T === Float64 ? 1e-9 : 1e-3)
            @test rand(Xoshiro(1), fd) == mean(fd)
            @test all(iszero, Matrix(var(fd))) && all(iszero, Matrix(std(fd)))
            @test mean_and_var(fd) == (mean(fd), var(fd)) == mean_and_std(fd)
            # A new window, not a training one
            y_new = StateSpaceSet(T.(Y .+ 3 .* randn(Xoshiro(5), n, 2)))
            @test Matrix(mean(dec(predict(e, y_new))))≈newest(y_new, e) rtol=1e-3
        end
    end

    @testset "near-collinear lags, both reducers" begin
        tt = range(0, 12; length = 300)
        smooth = hcat(sin.(tt), cos.(0.7 .* tt))
        noise = randn(Xoshiro(8), 300, 2)
        spec = Embedding(6; reduce_delay = PCAReducer(n_components = 6),
            reduce_phase = PCAReducer(n_components = 12))
        for (T, σ, rtol) in ((Float64, 1e-3, 1e-7), (Float32, 1e-2, 1e-2))
            ys = StateSpaceSet(T.(smooth .+ σ .* noise))
            e = train(spec, ys)
            dec = train(Decoder(), e, ys)
            @test exact(dec)
            @test Matrix(mean(dec(e.z)))≈newest(ys, e) rtol=rtol
            # An error in `z` (unit variance) is not amplified
            A = dec.predictor.A ./ vec(std(Matrix(ys); dims = 1))
            @test maximum(sum(abs2, A; dims = 2)) < 4
        end
        # Below Float32's rank the PCA drops a component, so the decoder is a GP
        ys = StateSpaceSet(Float32.(smooth .+ 1e-3 .* noise))
        e = train(spec, ys)
        @test outdim(e.encoder) < 12
        @test !exact(train(Decoder(; gp...), e, ys))
    end

    @testset "a GP where the newest value is lost" begin
        for emb in (Embedding(4; reduce_delay = PCAReducer(n_components = 3)),
        # row 1 is kept, row 2 is not
            Embedding(4; reduce_delay = 2 => PCAReducer(n_components = 2)),
            Embedding(3; reduce_delay = nothing, reduce_phase = PCAReducer(n_components = 5)),
            Embedding(4; reduce_delay = DiffusionMapReducer(n_components = 4)))
            e = train(emb, y)
            @test !exact(train(Decoder(; gp...), e, y))
        end
        # Only the decoded rows count
        e = train(Embedding(4; reduce_delay = 2 => PCAReducer(n_components = 2)), y)
        dec = train(Decoder(; predict = 1), e, y)
        @test exact(dec) && idxs_predicted(dec) == [1]
        @test Matrix(mean(dec(e.z))) ≈ newest(y, e)[:, 1:1]
        @test !exact(train(Decoder(; predict = 2, gp...), e, y))
    end

    @testset "transform and Seasonal clock" begin
        yc = StateSpaceSet(hcat(exp.(Y[:, 1] ./ 10), 1:n))
        for rd in (nothing, PCAReducer(n_components = 3))
            e = train(Embedding(3; transform = [1 => log, 2 => Seasonal(20)], reduce_delay = rd), yc)
            dec = train(Decoder(), e, yc)
            @test exact(dec) && idxs_predicted(dec) == [1]
            u = DelayDynamics._forward(e.encoder.transform, permutedims(Matrix(yc)))[1, :]
            @test Matrix(mean(dec(e.z)))[:, 1] ≈ u[(end - length(e.z) + 1):end]
        end
    end

    @testset "clock with reduce_phase" begin
        yc = StateSpaceSet(hcat(Y[:, 1], 1:n, Y[:, 2]))    # the clock between the data rows
        e = train(
            Embedding(3; transform = 2 => Seasonal(20), reduce_delay = nothing,
                reduce_phase = PCAReducer(n_components = 6)), yc)
        dec = train(Decoder(), e, yc)
        @test exact(dec) && idxs_predicted(dec) == [1, 3]
        @test all(iszero, dec.predictor.A[:, DelayDynamics._clock_phase_coords(e.encoder)])
        @test Matrix(mean(dec(e.z))) ≈ newest(yc, e)[:, [1, 3]]
    end

    @testset "settings" begin
        e = train(Embedding(3; reduce_delay = nothing), y)
        for dec in (Decoder(; gp...), Decoder(; correlate = ResidualCopula()))
            t = @test_logs (:info, r"its `noise` and `correlate` are not used") train(dec, e, y)
            @test exact(t) && t.noise === dec.noise && t.correlate == dec.correlate
            @test exact(train(t, e, y))
        end
        @test_throws "not among the decoder rows" train(Decoder(; correlate = [1, 9]), e, y)
        @test_throws "predict must be a subset" train(Decoder(; predict = 5), e, y)
    end

    @testset "in a DelayMap" begin
        p = Propagator(; space = PhaseSpace(), gp...)
        rule = DelayMap(Embedding(3; reduce_delay = nothing), p)
        @test rule.decoder isa Decoder{Nothing}
        t = train(rule, y)
        @test exact(t.decoder)
        sol = rollout(t, y, 4; trajectories = 8, rng = Xoshiro(1))
        A = Array(sol; var = :y)
        @test all(isfinite, A) && all(std(A[:, 2, :]; dims = 2) .> 0)
        # The decoded value re-encodes to the newest entry of the phase point
        z = Array(sol; var = :z)
        s = t.embedding.encoder
        for v in 1:2
            @test A[v, 2:end, :] ≈
                  (z[3v, 2:end, :] .* s.std_phase.scale[3v] .+
                   s.std_phase.mean[3v]) .* s.std_data.scale[v] .+ s.std_data.mean[v]
        end
        @test_throws "needs a GP decoder" rollout(
            t, y, 4; trajectories = 8, save_predictive = true)
        # Unfiltered: `y` is read off the proposed phase point
        ds = DiscreteProblem(t, nothing, 3; z0 = t.embedding.z[end], filter_phase = false)
        @test all(isfinite, Array(solve(EnsembleProblem(ds); trajectories = 4); var = :y))
    end
end
