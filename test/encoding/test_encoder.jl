using DelayDynamics
using DelayDynamics: Encoder, predict_step, predict_step!, make_step_cache, delay_window
using DelayDynamics.ManifoldApproximations: NadarayaWatsonModel
using DelayEmbeddings: DelayEmbeddings
using Logging
using Random
using Statistics
using Test
using StatsBase: StatsBase
include("../helpers.jl")

@testset "Encoder pipeline" begin
    Random.seed!(6)
    n_vars, N = 3, 80
    y = randn(N, n_vars)   # N×M: samples × features (user-facing convention)
    Y = Matrix(y')          # M×N: features × samples (for predict! / predict_step calls)

    @testset "predict(...) ≈ embed.phase (PCA pipeline)" begin
        emb = fit_emb(StateSpaceSet(y), 3, 1;
            reduce = 1:3 => PCAReducer(pratio = 0.95))
        Z = predict(emb.encoder, StateSpaceSet(y))              # N×M input → StateSpaceSet
        @test dimension(Z) == outdim(emb.encoder)
        @test length(Z) == length(emb.z)
        @test maximum(abs.(Matrix(Z) .- Matrix(emb.z))) < 1.0e-10
    end

    @testset "predict_step(enc, Y_full) auto-slices last delay_window columns" begin
        emb = fit_emb(StateSpaceSet(y), 3, 1;
            reduce = 1:3 => PCAReducer(pratio = 0.95))
        enc = emb.encoder

        w = delay_window(enc.d, enc.τ)
        Yw = Y[:, (end - w + 1):end]   # Y is already M×N column-major

        z_auto = predict_step(enc, Y)
        z_manual = predict_step(enc, Yw)
        @test length(z_auto) == outdim(enc)
        @test z_auto ≈ z_manual atol = 1.0e-12
    end

    @testset "predict_step!(z, enc, Y_window) byte-equals predict(.)[end]" begin
        emb = fit_emb(StateSpaceSet(y), 3, 1;
            reduce = 1:3 => PCAReducer(pratio = 0.95))
        enc = emb.encoder

        w = delay_window(enc.d, enc.τ)
        Yw = Y[:, (end - w + 1):end]

        z = Vector{eltype(enc)}(undef, outdim(enc))
        cache = make_step_cache(enc)
        predict_step!(z, enc, Yw; cache = cache)

        Z = predict(enc, StateSpaceSet(y))                     # StateSpaceSet
        @test z ≈ Vector(Z[end]) atol = 1.0e-10
    end
end

@testset "UMAP / DiffusionMap phase reducers" begin
    # Everything above only ever exercises PCAReducer. These are smoke tests confirming
    # the UMAP/DiffusionMap dispatch branches in the encoder (_fit_one_reducer, and
    # predict/predict_step's non-linear out-of-sample path) actually work end-to-end.
    # Internal correctness of UMAP, PaCMAP, Consensus and DiffusionMap themselves is
    # covered in lib/ManifoldApproximations/test/ and test_diffusion_maps.jl.
    Random.seed!(13)
    n_vars3, N3 = 3, 60
    y3 = randn(N3, n_vars3)

    @testset "UMAPReducer" begin
        emb = fit_emb(StateSpaceSet(y3), 3, 1; reduce = 1:3 =>
            UMAPReducer(n_components = 2, n_neighbors = 8))
        @test outdim(emb.encoder) == 2
        @test dimension(emb.z) == 2
        @test only(emb.encoder.reducer_phase.reducers) isa NadarayaWatsonModel    # default predict

        Z = predict(emb.encoder, StateSpaceSet(y3))
        @test dimension(Z) == 2
        @test length(Z) == length(emb.z)
        @test all(isfinite, Matrix(Z))

        enc = emb.encoder
        Y3 = Matrix(y3')
        z_step = predict_step(enc, Y3)
        @test length(z_step) == outdim(enc)
        @test all(isfinite, z_step)
    end

    @testset "DiffusionMapReducer (predict = $p)" for p in (NadarayaWatson(), nothing)
        emb = fit_emb(StateSpaceSet(y3),
            3,
            1;
            reduce = 1:3 =>
                DiffusionMapReducer(n_components = 2, n_neighbors = 8, predict = p))
        @test outdim(emb.encoder) == 2
        @test dimension(emb.z) == 2

        Z = predict(emb.encoder, StateSpaceSet(y3))
        @test dimension(Z) == 2
        @test length(Z) == length(emb.z)
        @test all(isfinite, Matrix(Z))

        enc = emb.encoder
        Y3 = Matrix(y3')
        z_step = predict_step(enc, Y3)
        @test length(z_step) == outdim(enc)
        @test all(isfinite, z_step)
    end

    @testset "PaCMAPReducer (predict = $p)" for p in (NadarayaWatson(), nothing)
        emb = fit_emb(StateSpaceSet(y3), 3, 1;
            reduce = 1:3 => PaCMAPReducer(n_components = 2, n_neighbors = 8, predict = p))
        @test outdim(emb.encoder) == 2
        @test dimension(emb.z) == 2

        Z = predict(emb.encoder, StateSpaceSet(y3))
        @test dimension(Z) == 2
        @test length(Z) == length(emb.z)
        @test all(isfinite, Matrix(Z))

        enc = emb.encoder
        Y3 = Matrix(y3')
        z_step = predict_step(enc, Y3)
        @test length(z_step) == outdim(enc)
        @test all(isfinite, z_step)
    end

    @testset "LocalMAPReducer (predict = $p)" for p in (NadarayaWatson(), nothing)
        emb = fit_emb(StateSpaceSet(y3),
            3,
            1;
            reduce = 1:3 => LocalMAPReducer(n_components = 2, n_neighbors = 8, predict = p))
        @test outdim(emb.encoder) == 2
        @test dimension(emb.z) == 2
        Z = predict(emb.encoder, StateSpaceSet(y3))
        @test length(Z) == length(emb.z)
        @test all(isfinite, Matrix(Z))
        z_step = predict_step(emb.encoder, Matrix(y3'))
        @test length(z_step) == outdim(emb.encoder)
        @test all(isfinite, z_step)
    end

    @testset "PaCMAPReducer on a >100-row block (PaCMAP's D>100 branch) predicts" begin
        y1 = randn(MersenneTwister(7), 200, 1)
        emb = fit_emb(StateSpaceSet(y1),
            110,
            1;
            reduce = 1 =>
                PaCMAPReducer(n_components = 2, n_neighbors = 8, predict = nothing))
        Z = predict(emb.encoder, StateSpaceSet(y1))
        @test length(Z) == length(emb.z)
        @test all(isfinite, Matrix(Z))
    end

    @testset "n_neighbors=nothing defers to callee default, even on small N" begin
        @test UMAPReducer().n_neighbors === nothing
        @test DiffusionMapReducer().n_neighbors === nothing
        @test PaCMAPReducer().n_neighbors === nothing

        # N=24 is comfortably below the old hardcoded n_neighbors=32 default, which used
        # to throw here (n_neighbors < N required by the wrapped fits). With n_neighbors
        # unset, each reducer now defers to its callee's own size-adaptive default
        # (UMAP's 15, DiffusionMaps.fit's ceil(sqrt(N))), so this must not throw.
        Random.seed!(41)
        n_vars_small, N_small = 3, 24
        y_small = randn(N_small, n_vars_small)

        emb_umap = fit_emb(StateSpaceSet(y_small), 3, 1;
            reduce = 1:3 => UMAPReducer(n_components = 2))
        @test outdim(emb_umap.encoder) == 2
        @test all(isfinite, Matrix(emb_umap.z))

        emb_dmap = fit_emb(StateSpaceSet(y_small), 3, 1;
            reduce = 1:3 => DiffusionMapReducer(n_components = 2))
        @test outdim(emb_dmap.encoder) == 2
        @test all(isfinite, Matrix(emb_dmap.z))
    end
end

@testset "predict = NadarayaWatson()" begin
    Random.seed!(17)
    N = 60
    y = randn(N, 3)
    Y = Matrix(y')
    nw = NadarayaWatson(; n_neighbors = 10)
    _reducer(emb) = only(emb.encoder.reducer_phase.reducers)

    @testset "outputs are convex combinations of the training embedding" begin
        for spec in (UMAPReducer(n_components = 2, n_neighbors = 8, predict = nw),
            PaCMAPReducer(n_components = 2, n_neighbors = 8, predict = nw),
            DiffusionMapReducer(n_components = 2, n_neighbors = 8, predict = nw))
            emb = fit_emb(StateSpaceSet(y), 3, 1; reduce = 1:3 => spec)
            r = _reducer(emb)
            @test r isa NadarayaWatsonModel
            @test size(r) == (9, 2)
            @test r.n_neighbors == 10 && r.bandwidth > 0    # computed once at fit
            lo, hi = vec(minimum(r.Y; dims = 2)), vec(maximum(r.Y; dims = 2))
            for x in (zeros(9), 1e3 .* randn(9))    # inside and far outside
                z = predict(r, x)
                @test all(isfinite, z)
                @test all(lo .- 1e-6 .<= z .<= hi .+ 1e-6)
            end
            X = randn(9, 5)
            @test predict(r, X) ≈ reduce(hcat, [predict(r, X[:, j]) for j in 1:5])
            Z = predict(emb.encoder, StateSpaceSet(y))
            @test Matrix(Z) == Matrix(predict(emb.encoder, StateSpaceSet(y)))  # deterministic
            @test predict_step(emb.encoder, Y) ≈ Matrix(Z)[end, :]
        end
    end

    @testset "same result as fitting NadarayaWatson on the windows" begin
        emb = fit_emb(StateSpaceSet(y), 3, 1;
            reduce = 1:3 => PaCMAPReducer(n_components = 2, n_neighbors = 8, predict = nw))
        r = _reducer(emb)
        X = randn(9, 4)
        B = reduce(hcat, r.tree.data)[:, invperm(r.tree.indices)]    # the training windows
        @test predict(r, X) == predict(fit(nw, B, r.Y), X)
        @test_throws DimensionMismatch predict(r, randn(8, 2))
    end

    @testset "n_neighbors clamp; a given bandwidth is kept" begin
        emb = @test_logs (:warn, r"n_neighbors") match_mode=:any fit_emb(
            StateSpaceSet(y), 3,
            1;
            reduce = 1:3 => DiffusionMapReducer(n_components = 2, n_neighbors = 8,
                predict = NadarayaWatson(; n_neighbors = 500)))
        @test _reducer(emb).n_neighbors == N - 3
        emb = fit_emb(StateSpaceSet(y),
            3,
            1;
            reduce = 1:3 => PaCMAPReducer(n_components = 2, n_neighbors = 8,
                predict = NadarayaWatson(; bandwidth = 0.25)))
        @test _reducer(emb).bandwidth == 0.25
    end

    @testset "Float32 stays Float32; NaN windows give NaN" begin
        emb = fit_emb(StateSpaceSet(Float32.(y)), 3, 1;
            reduce = 1:3 => PaCMAPReducer(n_components = 2, n_neighbors = 8, predict = nw))
        r = _reducer(emb)
        @test eltype(r.Y) == Float32
        @test eltype(predict(r, randn(Float32, 9))) == Float32

        y_nan = copy(y)
        y_nan[30, 2] = NaN
        Z = Matrix(predict(emb.encoder, StateSpaceSet(y_nan)))
        @test any(isnan, Z)
        @test all(isfinite, Z[1:20, :])
    end

    @testset "UMAP's own stochastic predict under EnsembleThreads" begin
        dyn = fit_map(StateSpaceSet(y), 3, 1;
            embedding = (;
                reduce = UMAPReducer(
                n_components = 2, n_neighbors = 8, predict = nothing)),
            propagator = (; dt = 1, noise = hom(iterations = 5)))
        @test dyn.embedding.encoder.reducer_delay.reducers[1] isa
              DelayDynamics.ManifoldApproximation
        sol = solve(EnsembleProblem(DiscreteProblem(dyn, StateSpaceSet(y), 3)),
            EnsembleThreads(); trajectories = 4)
        @test all(isfinite, Array(sol))
    end

    @testset "rows alone; data-space rollout under EnsembleThreads" begin
        dyn = fit_map(StateSpaceSet(y), 3, 1;
            embedding = (;
                reduce = UMAPReducer(n_components = 2, n_neighbors = 8, predict = nw)),
            propagator = (; dt = 1, noise = hom(iterations = 5)))
        @test dyn.embedding.encoder.reducer_delay.reducers[1] isa
              NadarayaWatsonModel
        sol = solve(EnsembleProblem(DiscreteProblem(dyn, StateSpaceSet(y), 3)),
            EnsembleThreads(); trajectories = 4)
        @test all(isfinite, Array(sol))
    end
end

@testset "min_components floor" begin
    Random.seed!(17)
    n_vars4, N4 = 4, 60
    y4 = randn(N4, n_vars4)

    # Two near-collinear columns: the first PC explains ~100% of the variance, so an
    # aggressive pratio picks exactly 1 component without the floor — this is the exact
    # real-world trigger path for the P=1 GP dispatch bug this feature guards against.
    y_corr = randn(N4)
    y_corr2 = hcat(y_corr, y_corr .+ 1.0e-9 .* randn(N4))

    # Unrelated dependencies (MultivariateStats' `outdim`, NearestNeighborDescent's `top`)
    # emit their own @depwarn Warn-level logs with maxlog=1 — whether those fire here is an
    # accident of what ran earlier in the same process, not something this feature controls.
    # So: check our own @warn is PRESENT among the logs (match_mode=:any) rather than the
    # only log, and check it's ABSENT by capturing the structured log records with
    # `Test.collect_test_logs` (the public primitive `@test_logs` is built on) and scanning
    # their messages for ours — rather than asserting zero Warn-level logs at all.
    _captured_records(f) = ((logs, result) = Test.collect_test_logs(f); (result, logs))
    _warned_min_components(logs) = any(l -> occursin("min_components", string(l.message)), logs)

    @testset "PCAReducer: pratio collapse floored" begin
        emb = @test_logs (:warn, r"min_components") match_mode=:any fit_emb(
            StateSpaceSet(y_corr2), 3, 1;
            reduce = 1:2 => PCAReducer(pratio = 0.01))
        @test outdim(emb.encoder) == 2
    end

    @testset "PCAReducer: explicit n_components=1 floored" begin
        emb = @test_logs (:warn, r"min_components") match_mode=:any fit_emb(
            StateSpaceSet(y4), 3, 1;
            reduce = 1:4 => PCAReducer(n_components = 1))
        @test outdim(emb.encoder) == 2
    end

    @testset "PCAReducer: min_components=1 opt-out, no warning" begin
        emb, logs = _captured_records() do
            fit_emb(StateSpaceSet(y4), 3, 1; reduce = 1:4 =>
                PCAReducer(n_components = 1, min_components = 1))
        end
        @test outdim(emb.encoder) == 1
        @test !_warned_min_components(logs)
    end

    @testset "PCAReducer: user kwargs.pratio doesn't defeat the floor" begin
        # Regression guard: the degenerate-refit must not re-inject a caller-supplied
        # `pratio` (which would re-cap the output below the floor). Fails against the
        # pre-fix `merge(spec.kwargs, ...)` refit, passes once `pratio` is filtered out.
        emb = @test_logs (:warn, r"min_components") match_mode=:any fit_emb(
            StateSpaceSet(y_corr2), 3, 1; reduce = 1:2 =>
                PCAReducer(kwargs = (; pratio = 0.01)))
        @test outdim(emb.encoder) == 2
    end

    @testset "UMAPReducer floor + opt-out" begin
        emb = @test_logs (:warn, r"min_components") match_mode=:any fit_emb(
            StateSpaceSet(y4), 3, 1; reduce = 1:4 =>
                UMAPReducer(n_components = 1, n_neighbors = 8))
        @test outdim(emb.encoder) == 2

        emb2, logs = _captured_records() do
            fit_emb(StateSpaceSet(y4),
                3,
                1;
                reduce = 1:4 => UMAPReducer(
                    n_components = 1, min_components = 1, n_neighbors = 8))
        end
        @test outdim(emb2.encoder) == 1
        @test !_warned_min_components(logs)
    end

    @testset "DiffusionMapReducer floor + opt-out" begin
        emb = @test_logs (:warn, r"min_components") match_mode=:any fit_emb(
            StateSpaceSet(y4), 3, 1; reduce = 1:4 =>
                DiffusionMapReducer(n_components = 1, n_neighbors = 8))
        @test outdim(emb.encoder) == 2

        emb2, logs = _captured_records() do
            fit_emb(StateSpaceSet(y4),
                3,
                1;
                reduce = 1:4 => DiffusionMapReducer(
                    n_components = 1, min_components = 1, n_neighbors = 8))
        end
        @test outdim(emb2.encoder) == 1
        @test !_warned_min_components(logs)
    end

    @testset "min_components constructor validation" begin
        @test_throws ArgumentError PCAReducer(min_components = 0)
        @test_throws ArgumentError UMAPReducer(min_components = 0)
        @test_throws ArgumentError DiffusionMapReducer(min_components = 0)
    end
end

@testset "kwargs/field dual-route guard" begin
    # Regression guard for "two routes to the same knob, one wins silently": a named
    # field and the same key in kwargs=(...) used to resolve via Julia's
    # last-splatted-keyword-wins semantics with zero warning. Setting both must throw.
    # Single-route usage (field-only, or kwargs-only with the field left at its default)
    # must keep working.
    @testset "PCAReducer" begin
        @test_throws ArgumentError PCAReducer(pratio = 0.5, kwargs = (; pratio = 0.9))
        @test_throws ArgumentError PCAReducer(n_components = 2, kwargs = (; maxoutdim = 5))
        @test PCAReducer(kwargs = (; pratio = 0.5)).kwargs == (; pratio = 0.5)
        @test PCAReducer(pratio = 0.5).pratio == 0.5
        @test PCAReducer(n_components = 2).n_components == 2
    end

    @testset "UMAPReducer" begin
        @test_throws ArgumentError UMAPReducer(
            n_neighbors = 8, kwargs = (; n_neighbors = 99))
        @test_throws ArgumentError UMAPReducer(
            n_embeddings = 3, kwargs = (; n_embeddings = 99))
        @test UMAPReducer(n_embeddings = 5).n_embeddings == 5
    end

    @testset "DiffusionMapReducer" begin
        @test_throws ArgumentError DiffusionMapReducer(
            n_neighbors = 8, kwargs = (; n_neighbors = 99))
        @test_throws ArgumentError DiffusionMapReducer(
            bandwidth = VariableBandwidth(), kwargs = (; bandwidth = FixedBandwidth()))
        @test DiffusionMapReducer(n_neighbors = 8).n_neighbors == 8
        @test DiffusionMapReducer(bandwidth = FixedBandwidth()).bandwidth isa FixedBandwidth
        @test DiffusionMapReducer().bandwidth isa VariableBandwidth
    end

    @testset "PaCMAPReducer" begin
        @test_throws ArgumentError PaCMAPReducer(
            n_neighbors = 8, kwargs = (; n_neighbors = 99))
        @test_throws ArgumentError PaCMAPReducer(
            n_embeddings = 3, kwargs = (; n_embeddings = 99))
        @test PaCMAPReducer(n_embeddings = 5).n_embeddings == 5
    end

    @testset "LocalMAPReducer" begin
        @test_throws ArgumentError LocalMAPReducer(
            n_neighbors = 8, kwargs = (; n_neighbors = 99))
        r = LocalMAPReducer(n_embeddings = 5, kwargs = (; low_dist_thres = 5))
        @test r.n_embeddings == 5
        B = randn(MersenneTwister(1), 3, 60)
        r1 = DelayDynamics._fit_one_reducer(
            LocalMAPReducer(n_components = 2, n_neighbors = 8,
                predict = nothing, kwargs = (; low_dist_thres = 5)),
            B)
        @test r1.method isa LocalMAP
        @test r1.method.low_dist_thres == 5
        r2 = DelayDynamics._fit_one_reducer(
            LocalMAPReducer(n_components = 2, n_neighbors = 8,
                n_embeddings = 2, predict = nothing),
            B)
        @test r2.method isa Consensus{<:LocalMAP}
        @test_throws MethodError LocalMAPReducer(foo = 1)
    end
end

@testset "PCAReducer: n_components authoritative with no kwargs involved" begin
    # Regression guard: fit(PCA, B; maxoutdim=k) alone (no explicit pratio anywhere) used
    # to leave MultivariateStats' own default pratio=0.99 in effect underneath maxoutdim
    # (a ceiling, not a floor), silently capping the output below the requested
    # n_components even with zero kwargs involved. A single dominant direction (>99.9% of
    # variance) used to trip that default at k=1, well below the requested 4, despite the
    # data being full rank.
    Random.seed!(29)
    n_vars5, N5 = 5, 300
    y5 = randn(N5, n_vars5)
    y5[:, 1] .*= 1000

    emb = fit_emb(StateSpaceSet(y5), 1, 1;
        reduce = 1:5 => PCAReducer(n_components = 4))
    @test outdim(emb.encoder) == 4
end

@testset "PCAReducer: n_components above the numerical rank warns, returns the rank" begin
    # Delay windows of two incommensurate sinusoids have rank 4.
    t = 0:0.05:60
    y_q = reshape(sin.(t) .+ 0.5 .* sin.(sqrt(2) .* t), :, 1)
    emb = @test_logs (:warn, r"numerical rank only supports 4") match_mode=:any fit_emb(
        StateSpaceSet(y_q), 20, 1;
        reduce = PCAReducer(n_components = 10))
    @test dimension(emb.z) == 4
    @test dimension(predict(emb.encoder, StateSpaceSet(y_q))) == 4
end

@testset "reduce: rows alone and groups" begin
    Random.seed!(11)
    n_vars2, N2 = 5, 150
    y2 = randn(N2, n_vars2)   # N2×n_vars2, samples × features
    d2 = 4
    pca1 = PCAReducer(n_components = 1, min_components = 1)

    @testset "rows named alone" begin
        # delay-embed vars 1:3, but only reduce var 1 and 3 — var 2 stays as d2 raw rows
        emb = fit_emb(StateSpaceSet(y2), [1:3 => d2], 1; reduce = [1 => pca1, 3 => pca1])
        dr = emb.encoder.reducer_delay
        @test dr isa DelayDynamics.DelayReducer
        @test emb.encoder.d == [d2, d2, d2, 1, 1]
        @test dr.idxs_reduced_delay == [1, 3]
        @test outdim(emb.encoder) == sum(dr.outdims) + d2 * (3 - 2) + (n_vars2 - 3)

        Z = predict(emb.encoder, StateSpaceSet(y2))
        @test maximum(abs.(Matrix(Z) .- Matrix(emb.z))) < 1.0e-8

        # step path must match too — exercises the d-row passthrough branch in
        # apply_delay_reducer_step! (var 2), not just its batch counterpart.
        enc = emb.encoder
        Y2mat = Matrix(y2')
        w = delay_window(enc.d, enc.τ)
        Yw = Y2mat[:, (end - w + 1):end]
        z = Vector{eltype(enc)}(undef, outdim(enc))
        predict_step!(z, enc, Yw; cache = make_step_cache(enc))
        @test z ≈ Vector(Z[end]) atol = 1.0e-8
    end

    @testset "a contiguous prefix group (zero-copy path)" begin
        emb = fit_emb(StateSpaceSet(y2), d2, 1; reduce = 1:3 => PCAReducer(pratio = 0.5))
        pr = emb.encoder.reducer_phase
        @test pr isa DelayDynamics.PhaseReducer
        @test emb.encoder.reducer_delay isa DelayDynamics.NoStage
        @test length(only(pr.pos_reduced_phase)) == 1

        Z = predict(emb.encoder, StateSpaceSet(y2))
        @test maximum(abs.(Matrix(Z) .- Matrix(emb.z))) < 1.0e-8
    end

    @testset "a fragmented group (gather path)" begin
        emb = fit_emb(StateSpaceSet(y2), d2, 1; reduce = [1, 3] => PCAReducer(pratio = 0.5))
        pr = emb.encoder.reducer_phase
        @test length(only(pr.pos_reduced_phase)) > 1

        step_cache = make_step_cache(emb.encoder)
        @test length(step_cache.z_gather) > 0   # gather buffer actually sized

        Z = predict(emb.encoder, StateSpaceSet(y2))
        @test maximum(abs.(Matrix(Z) .- Matrix(emb.z))) < 1.0e-8

        # step path exercises apply_phase_reducer_step!'s gather branch directly
        enc = emb.encoder
        Y2mat = Matrix(y2')
        w = delay_window(enc.d, enc.τ)
        Yw = Y2mat[:, (end - w + 1):end]
        z = Vector{eltype(enc)}(undef, outdim(enc))
        predict_step!(z, enc, Yw; cache = step_cache)
        @test z ≈ Vector(Z[end]) atol = 1.0e-8
    end

    @testset "a middle group (contiguous group, fragmented passthrough)" begin
        emb = fit_emb(StateSpaceSet(y2), d2, 1; reduce = 2:3 => PCAReducer(pratio = 0.5))
        pr = emb.encoder.reducer_phase
        @test length(only(pr.pos_reduced_phase)) == 1     # vars 2 and 3 are adjacent
        @test length(pr.pos_passthrough) == 2    # {1} and {4,5} → 2 runs

        step_cache = make_step_cache(emb.encoder)
        @test length(step_cache.z_gather) == 0   # no gather buffer needed
    end

    @testset "a row alone and a group together" begin
        # delay-embed vars 1:3; var 2 alone (to 1 dim), vars 1 and 3 as one group:
        # index-contiguous once var 2 is excluded, but row-noncontiguous since var 2's
        # (differently-sized) span sits between them.
        emb = fit_emb(StateSpaceSet(y2), [1:3 => d2], 1;
            reduce = [2 => pca1, [1, 3] => PCAReducer(pratio = 0.5)])
        dr = emb.encoder.reducer_delay
        @test dr.idxs_reduced_delay == [2]
        pr = emb.encoder.reducer_phase
        @test pr.idxs_reduced_phase == [[1, 3]]
        @test length(only(pr.pos_reduced_phase)) == 2

        Z = predict(emb.encoder, StateSpaceSet(y2))
        @test maximum(abs.(Matrix(Z) .- Matrix(emb.z))) < 1.0e-8
    end

    @testset "group order-independence" begin
        emb1 = fit_emb(StateSpaceSet(y2), d2, 1; reduce = [3, 1, 2] =>
            PCAReducer(pratio = 0.5))
        emb2 = fit_emb(StateSpaceSet(y2), d2, 1; reduce = 1:3 => PCAReducer(pratio = 0.5))
        @test emb1.encoder.reducer_phase.pos_reduced_phase ==
              emb2.encoder.reducer_phase.pos_reduced_phase
        @test emb1.encoder.reducer_phase.pos_passthrough ==
              emb2.encoder.reducer_phase.pos_passthrough
        @test Matrix(emb1.z) == Matrix(emb2.z)
    end

    @testset "a bare reducer is every row alone" begin
        a = fit_emb(StateSpaceSet(y2), d2, 1)
        b = fit_emb(StateSpaceSet(y2), d2, 1; reduce = PCAReducer())
        c = fit_emb(StateSpaceSet(y2), d2, 1; reduce = [i => PCAReducer() for i in 1:5])
        @test a.encoder.reducer_delay.idxs_reduced_delay == 1:5
        @test a.encoder.reducer_phase isa DelayDynamics.NoStage
        @test Matrix(a.z) == Matrix(b.z) == Matrix(c.z)
    end

    @testset "validation errors" begin
        ys = StateSpaceSet(y2)
        # a row alone needs d > 1
        @test_throws "d > 1" fit_emb(ys, [1:3 => d2], 1; reduce = 4 => PCAReducer())
        @test_throws ArgumentError fit_emb(ys, d2, 1; reduce = [1, n_vars2 + 1] =>
            PCAReducer())
        @test_throws "names a row twice" fit_emb(
            ys, d2, 1; reduce = [1 => PCAReducer(), 1 => PCAReducer()])
        @test_throws "names a row twice" fit_emb(
            ys, d2, 1; reduce = [1:2 => PCAReducer(), 2:3 => PCAReducer()])
        @test_throws "names a row twice" Embedding(d2; reduce = [1, 1] => PCAReducer())
        @test_throws "`rows => reducer` pair" Embedding(d2; reduce = [1, 3])
        @test_throws "`rows => reducer` pair" Embedding(d2; reduce = [[1, 2] => true])
        @test_throws "`rows => reducer` pair" Embedding(
            d2; reduce = [[[1], [2]] => PCAReducer()])
        @test_throws "`reduce` takes" Embedding(d2; reduce = true)
        # an empty vector, or an empty group, reduces nothing, without a warning
        e = @test_logs min_level = Logging.Warn fit_emb(ys, d2, 1;
            reduce = Int[] => PCAReducer(pratio = 0.5))
        @test e.encoder.reducer_delay isa DelayDynamics.NoStage &&
              e.encoder.reducer_phase isa DelayDynamics.NoStage
        @test fit_emb(ys, d2, 1; reduce = Pair[]).encoder.reducer_delay isa
              DelayDynamics.NoStage
        # pairs are sorted by row, so their order does not matter
        a = fit_emb(ys, d2, 1; reduce = [1 => PCAReducer(), 3 => PCAReducer()])
        b = fit_emb(ys, d2, 1; reduce = [3 => PCAReducer(), 1 => PCAReducer()])
        @test b.encoder.reducer_delay.idxs_reduced_delay == [1, 3]
        @test Matrix(a.z) == Matrix(b.z)
        # a one-row group is a row alone
        c = fit_emb(ys, d2, 1; reduce = [3] => PCAReducer())
        @test c.encoder.reducer_delay.idxs_reduced_delay == [3]
        @test c.encoder.reducer_phase isa DelayDynamics.NoStage
    end

    @testset "d = 1 has nothing to reduce" begin
        emb = @test_logs min_level = Logging.Warn train(Embedding(1), StateSpaceSet(y2))
        @test emb.encoder.reducer_delay isa DelayDynamics.NoStage
        @test emb.encoder.d == ones(Int, n_vars2)
        # a group of undelayed rows still has one row each to reduce
        g = fit_emb(StateSpaceSet(y2), 1, 1;
            reduce = [4, 5] => PCAReducer(n_components = 1,
                min_components = 1))
        @test length(only(g.encoder.reducer_phase.pos_reduced_phase)) == 1
        @test outdim(g.encoder) == 4
    end

    @testset "d/τ pair form is the same Encoder as the per-variable vector" begin
        ys = StateSpaceSet(y2[:, 1:3])
        quiet(f) = @test_logs min_level = Logging.Warn f()
        # Field-by-field equality, recursing into fitted reducers and transforms (their
        # default `==` compares by identity).
        function deepeq(a, b)
            typeof(a) == typeof(b) || return false
            a isa AbstractFloat && return isapprox(a, b; rtol = 1.0e-12, nans = true)
            a isa AbstractArray &&
                return size(a) == size(b) && all(i -> deepeq(a[i], b[i]), eachindex(a))
            (isbits(a) || a isa Union{Symbol, String, Function, Type}) && return a == b
            fieldcount(typeof(a)) == 0 && return a == b
            return all(1:fieldcount(typeof(a))) do i
                isdefined(a, i) == isdefined(b, i) &&
                    (!isdefined(a, i) || deepeq(getfield(a, i), getfield(b, i)))
            end
        end
        # An Embedding keeps `d` and `τ` as given, so compare the fitted encoders
        function same(a, b)
            @test deepeq(a.encoder, b.encoder)
            @test Matrix(predict(a, ys[1:40])) ≈ Matrix(predict(b, ys[1:40]))
        end
        pca = PCAReducer(pratio = 0.9)

        a = quiet(() -> train(Embedding([1 => 3, 3 => 3]), ys))
        b = quiet(() -> train(Embedding([3, 1, 3]), ys))
        @test a.encoder.d == [3, 1, 3]
        same(a, b)

        same(quiet(() -> train(Embedding(2:3 => 3), ys)),
            quiet(() -> train(Embedding([1, 3, 3]), ys)))
        @test quiet(() -> train(Embedding(2 => 3), ys)).encoder.d == [1, 3, 1]
        @test quiet(() -> train(Embedding(Any[3, 1, 3]), ys)).encoder.d == [3, 1, 3]
        @test_throws ArgumentError Embedding([true, true, true])
        # τ is 1 wherever d is 1
        c = quiet(() -> train(Embedding([1 => 3, 3 => 4]; τ = [1 => 2]), ys))
        @test c.encoder.τ == [2, 1, 1]
        same(c, quiet(() -> train(Embedding([3, 1, 4]; τ = [2, 7, 1]), ys)))
        same(quiet(() -> train(Embedding([1 => 3, 3 => 3]; reduce = 1:3 => pca), ys)),
            quiet(() -> train(Embedding([3, 1, 3]; reduce = 1:3 => pca), ys)))
        same(quiet(() -> train(Embedding([1 => 3, 3 => 3]; reduce = 3 => pca), ys)),
            quiet(() -> train(Embedding([3, 1, 3]; reduce = [3 => pca]), ys)))
        @test_throws "d > 1" train(Embedding([3, 1, 3]; reduce = 2 => pca), ys)

        @test_throws ArgumentError Embedding(Int[])
        @test_throws ArgumentError Embedding([])
        @test_throws "rows => value" Embedding([1:2 => 2, 3])
        @test_throws "1:3" train(Embedding([4 => 2]), ys)
        @test_throws "positive" Embedding(3; τ = [1 => 0])

        # All d=1 is no delay stage.
        c = quiet(() -> train(Embedding([1, 1, 1]), ys))
        same(c, train(Embedding(1), ys))
        @test length(c.z) == length(ys) && c.encoder.reducer_delay isa DelayDynamics.NoStage
        prop = fit_prop(c, ys; noise = hom(iterations = 2))
        @test DelayMap(c, prop) isa DelayMap
    end

    @testset "predict_step! zero-copy path is (near-)allocation-free" begin
        # Regression guard for a type-instability bug found in review: deriving the
        # phase-reducer output width from `size(predict(...), 1)` (an `Any`-typed
        # return) instead of the cached `PhaseReducer.outdim::Int` field poisoned every
        # downstream view/range with dynamic dispatch. The measured cost before the fix
        # was ~816 B/call; only the `predict` call's own output allocation should remain.
        emb = fit_emb(StateSpaceSet(y2), d2, 1; reduce = 1:5 => PCAReducer(pratio = 0.5))
        enc = emb.encoder
        @test length(only(enc.reducer_phase.pos_reduced_phase)) == 1
        Y2mat = Matrix(y2')
        w = delay_window(enc.d, enc.τ)
        Yw = Y2mat[:, (end - w + 1):end]
        z = Vector{eltype(enc)}(undef, outdim(enc))
        cache = make_step_cache(enc)
        predict_step!(z, enc, Yw; cache = cache)   # warm up / compile
        bytes = @allocated predict_step!(z, enc, Yw; cache = cache)
        @test bytes < 800
    end
end

@testset "reduce: several groups" begin
    Random.seed!(23)
    n_vars5, N5 = 6, 150
    y5 = randn(N5, n_vars5)
    d5 = 3

    @testset "6 variables, 2 groups, 2 passed through" begin
        # vars (1,2) as one group, (3,4) as another with a lower pratio, vars 5/6 as they are
        emb = fit_emb(StateSpaceSet(y5), d5, 1;
            reduce = [
                [1, 2] => PCAReducer(pratio = 0.9), [3, 4] => PCAReducer(pratio = 0.3)])
        pr = emb.encoder.reducer_phase
        @test length(pr.pos_reduced_phase) == 2
        @test length(pr.pos_passthrough) == 1              # vars 5,6 contiguous → 1 run
        @test sum(length, pr.pos_passthrough; init = 0) == 2 * d5
        @test outdim(emb.encoder) == pr.outdims[1] + pr.outdims[2] + 2 * d5
        @test pr.outdims[1] != pr.outdims[2]            # per-group pratio actually took effect
        @test pr.reducers[1] !== pr.reducers[2]          # independently fit

        Z = predict(emb.encoder, StateSpaceSet(y5))
        @test maximum(abs.(Matrix(Z) .- Matrix(emb.z))) < 1.0e-8

        enc = emb.encoder
        Y5mat = Matrix(y5')
        w = delay_window(enc.d, enc.τ)
        Yw = Y5mat[:, (end - w + 1):end]
        z = Vector{eltype(enc)}(undef, outdim(enc))
        predict_step!(z, enc, Yw; cache = make_step_cache(enc))
        @test z ≈ Vector(Z[end]) atol = 1.0e-8
    end

    @testset "a pair and a one-pair vector are the same" begin
        emb1 = fit_emb(StateSpaceSet(y5), d5, 1; reduce = [1, 3] =>
            PCAReducer(pratio = 0.9))
        emb2 = fit_emb(StateSpaceSet(y5), d5, 1; reduce = [[1, 3] =>
            PCAReducer(pratio = 0.9)])
        @test Matrix(emb1.z) == Matrix(emb2.z)
    end

    @testset "flat rows are one group" begin
        emb = fit_emb(StateSpaceSet(y5), d5, 1; reduce = [5, 6] => PCAReducer(pratio = 0.9))
        @test length(emb.encoder.reducer_phase.reducers) == 1
        @test emb.encoder.reducer_phase.idxs_reduced_phase == [[5, 6]]
    end

    @testset "every variable claimed" begin
        emb = fit_emb(StateSpaceSet(y5), d5, 1;
            reduce = [1:2 => PCAReducer(pratio = 0.9), 3:4 => PCAReducer(pratio = 0.9),
                5 => PCAReducer(), 6 => PCAReducer()])
        pr = emb.encoder.reducer_phase
        @test length(pr.reducers) == 2
        @test emb.encoder.reducer_delay.idxs_reduced_delay == [5, 6]
    end

    @testset "out-of-range group validation" begin
        @test_throws ArgumentError fit_emb(StateSpaceSet(y5), d5, 1;
            reduce = [[1, 2] => PCAReducer(), [99, 100] => PCAReducer()])
    end
end

@testset "default: PCAReducer() for every delayed row alone" begin
    Random.seed!(29)
    N6 = 200
    t6 = range(0, 8π, length = N6)
    y_smooth = reshape(collect(sin.(t6) .+ 0.05 .* randn(N6)), :, 1)

    emb = @test_logs (:warn, r"min_components") match_mode=:any fit_emb(
        StateSpaceSet(y_smooth), 3, 1)
    @test emb.encoder.reducer_delay isa DelayDynamics.DelayReducer
    @test emb.encoder.reducer_phase isa DelayDynamics.NoStage
    @test Embedding(3).reduce == PCAReducer()
end

@testset "DelayMap accepts a plain Vector y" begin
    Random.seed!(7)
    yv = randn(60)
    dyn = fit_map(yv, 3, 1;
        embedding = (; reduce = PCAReducer(pratio = 0.5)),
        propagator = (; noise = iml(iterations = 2)))
    @test dyn isa DelayMap
    @test DelayDynamics.indim(dyn.embedding.encoder) == 1
end

@testset "rows alone, one reducer each" begin
    Random.seed!(37)
    n_vars6, N6 = 5, 150
    y6 = randn(N6, n_vars6)
    d6 = 6

    @testset "different specs per variable" begin
        emb = fit_emb(StateSpaceSet(y6), d6, 1;
            reduce = [
                1 => PCAReducer(pratio = 0.95), 2 => PCAReducer(pratio = 0.3),
                3 => PCAReducer(pratio = 0.95)])
        dr = emb.encoder.reducer_delay
        @test dr isa DelayDynamics.DelayReducer
        @test length(dr.reducers) == 3
        @test dr.outdims[2] ≤ dr.outdims[1]        # lower pratio → no more components
        @test dr.reducers[1] !== dr.reducers[3]    # independently fit despite same pratio

        Z = predict(emb.encoder, StateSpaceSet(y6))
        @test maximum(abs.(Matrix(Z) .- Matrix(emb.z))) < 1.0e-8

        enc = emb.encoder
        Y6 = Matrix(y6')
        w = delay_window(enc.d, enc.τ)
        Yw = Y6[:, (end - w + 1):end]
        z = Vector{eltype(enc)}(undef, outdim(enc))
        predict_step!(z, enc, Yw; cache = make_step_cache(enc))
        @test z ≈ Vector(Z[end]) atol = 1.0e-8
    end

    @testset "heterogeneous reducer types per variable" begin
        # Delayed variables with different reducer types: `DelayReducer{T,R}`'s `R` is a
        # small `Union`, and each variable keeps its own fitted reducer.
        emb = fit_emb(StateSpaceSet(y6), d6, 1;
            reduce = [
                1 => UMAPReducer(n_components = 2, n_neighbors = 8),
                2 => PCAReducer(pratio = 0.9)])
        dr = emb.encoder.reducer_delay
        @test dr.reducers[1] isa NadarayaWatsonModel
        @test dr.reducers[2] isa DelayDynamics.PCA
        Z = predict(emb.encoder, StateSpaceSet(y6))
        @test all(isfinite, Matrix(Z))
    end

    @testset "per-variable degeneracy: only the undelayed variable is skipped" begin
        # Per-variable d = [1,d6,d6,d6,d6]: variable 1's window is 1 row, so the default
        # skips it; naming it alone throws.
        emb = fit_emb(StateSpaceSet(y6), [1, d6, d6, d6, d6], 1)
        dr = emb.encoder.reducer_delay
        @test dr isa DelayDynamics.DelayReducer
        @test dr.idxs_reduced_delay == [2, 3, 4, 5]
        @test_throws ArgumentError fit_emb(StateSpaceSet(y6), [1, d6, d6, d6, d6], 1;
            reduce = [i => PCAReducer(pratio = 0.9) for i in 1:3])
    end
end

@testset "per-variable d/τ" begin
    Random.seed!(43)
    n_vars7, N7 = 4, 200
    y7 = randn(N7, n_vars7)

    @testset "delay_embed! generalized formula (hand-verified)" begin
        # Direct, hand-computed check of the per-variable index formula (not routed
        # through fitting/reduction, to isolate the embedding math itself). 2 variables,
        # d=[3,2], τ=[1,2]: var 1's window ((3-1)*1+1=3) is the deepest, so
        # wmax=3; var 2's own window is only 2 wide ((2-1)*2+1=3, coincidentally also 3
        # here since its lag is 2 — chosen so both variables' *windows* are equal width
        # but their *lag patterns* differ, exercising the per-variable col_start term).
        Y = Matrix{Float64}(reshape(1:20, 2, 10))    # Y[1,:] odd 1:2:19, Y[2,:] even 2:2:20
        d = [3, 2]
        τ = [1, 2]
        wmax = delay_window(d, τ)
        @test wmax == 3
        n′ = size(Y, 2) - (wmax - 1)
        @test DelayDynamics.delay_rows(d) == 5
        Z = Matrix{Float64}(undef, 5, n′)
        DelayDynamics.delay_embed!(Z, Y, d, τ)

        expected = vcat(
            reshape(Y[1, 1:8], 1, :),      # var1, j=1 (oldest): lag (d-1)τ=2
            reshape(Y[1, 2:9], 1, :),      # var1, j=2: lag τ=1
            reshape(Y[1, 3:10], 1, :),     # var1, j=3 ("now"): lag 0
            reshape(Y[2, 1:8], 1, :),      # var2, j=1 (oldest): lag τ=2
            reshape(Y[2, 3:10], 1, :)      # var2, j=2 ("now"): lag 0
        )
        @test Z == expected

        z = Vector{Float64}(undef, 5)
        Yw = Y[:, (end - wmax + 1):end]
        DelayDynamics.delay_embed_step!(z, Yw, d, τ)
        @test z == Z[:, end]
    end

    @testset "delay_embed! matches DelayEmbeddings.genembed" begin
        # DD's window for row i lists lags (d_i - 1)τ_i, …, τ_i, 0 (oldest first); in
        # `genembed` that is the delays -(d_i - j)τ_i of timeseries i, j = 1:d_i.
        Ys = randn(Xoshiro(44), 3, 120)
        for (d, τ) in (([4, 1, 3], [2, 1, 5]), ([1, 1, 1], [1, 1, 1]), (
            [6, 2, 2], [1, 7, 3]))
            τs = [-(d[i] - j) * τ[i] for i in eachindex(d) for j in 1:d[i]]
            js = [i for i in eachindex(d) for _ in 1:d[i]]
            G = Matrix(DelayEmbeddings.genembed(DelayEmbeddings.StateSpaceSet(Ys'), τs, js))
            Z = Matrix{Float64}(undef, DelayDynamics.delay_rows(d),
                size(Ys, 2) - delay_window(d, τ) + 1)
            DelayDynamics.delay_embed!(Z, Ys, d, τ)
            @test Z == G'
        end
    end

    @testset "distinct d/τ per delayed variable, end-to-end" begin
        d7 = [5, 3, 4, 1]
        τ7 = [1, 2, 1, 1]
        emb = fit_emb(
            StateSpaceSet(y7), d7, τ7; reduce = nothing)
        enc = emb.encoder
        @test enc.d == d7
        @test enc.τ == τ7
        wmax = delay_window(d7, τ7)
        @test wmax == maximum((d7 .- 1) .* τ7 .+ 1)
        @test DelayDynamics.delay_rows(enc.d) == sum(d7)

        Z = predict(enc, StateSpaceSet(y7))
        @test maximum(abs.(Matrix(Z) .- Matrix(emb.z))) < 1.0e-8

        Y7 = Matrix(y7')
        Yw = Y7[:, (end - wmax + 1):end]
        z = Vector{eltype(enc)}(undef, outdim(enc))
        predict_step!(z, enc, Yw; cache = make_step_cache(enc))
        @test z ≈ Vector(Z[end]) atol = 1.0e-8
    end

    @testset "length mismatch / non-positive entries" begin
        @test_throws DimensionMismatch fit_emb(StateSpaceSet(y7), [3, 3], 1;
            reduce = nothing)
        @test_throws ArgumentError fit_emb(StateSpaceSet(y7), [3, 0, 3, 1], 1;
            reduce = nothing)
    end

    @testset "d=1 + τ>1: no truncation" begin
        emb = fit_emb(
            StateSpaceSet(y7), 1, 5; reduce = nothing)
        @test length(emb.z) == N7
    end
end

@testset "Encoder: a constant row cannot be standardized" begin
    y = StateSpaceSet(hcat(sin.(1:40), fill(2.0, 40)))
    @test_throws "row(s) [2] are constant" fit_emb(y, 2)
    y01 = StateSpaceSet(hcat(sin.(1:1000), fill(0.1, 1000)))
    @test_throws "row(s) [2] are constant" fit_emb(y01, 2)
end
