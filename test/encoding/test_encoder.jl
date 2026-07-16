using DelayDynamics
using Logging
using Random
using Statistics
using Test

@testset "Encoder pipeline" begin
    Random.seed!(6)
    n_vars, N = 3, 80
    y = randn(N, n_vars)   # N×M: samples × features (user-facing convention)
    Y = Matrix(y')          # M×N: features × samples (for predict! / predict_step calls)

    @testset "embed(...) basic shapes" begin
        emb = Embedding(StateSpaceSet(y), 3, 1; reducer_phase = PCAReducer(pratio = 0.95))
        @test indim(emb.encoder) == n_vars
        @test outdim(emb.encoder) >= 2
        @test dimension(emb.z) == outdim(emb.encoder)
        @test length(emb.z) > 0
    end

    @testset "predict(...) ≈ embed.phase (PCA pipeline)" begin
        emb = Embedding(StateSpaceSet(y), 3, 1; reducer_phase = PCAReducer(pratio = 0.95))
        Z = predict(emb.encoder, StateSpaceSet(y))              # N×M input → StateSpaceSet
        @test dimension(Z) == outdim(emb.encoder)
        @test length(Z) == length(emb.z)
        @test maximum(abs.(Matrix(Z) .- Matrix(emb.z))) < 1.0e-10
    end

    @testset "predict_step(enc, Y_full) auto-slices last delay_window columns" begin
        emb = Embedding(StateSpaceSet(y), 3, 1; reducer_phase = PCAReducer(pratio = 0.95))
        enc = emb.encoder

        w = delay_window(enc.d, enc.τ)
        Yw = Y[:, (end - w + 1):end]   # Y is already M×N column-major

        z_auto = predict_step(enc, Y)
        z_manual = predict_step(enc, Yw)
        @test length(z_auto) == outdim(enc)
        @test z_auto ≈ z_manual atol = 1.0e-12
    end

    @testset "predict_step!(z, enc, Y_window) byte-equals predict(.)[end]" begin
        emb = Embedding(StateSpaceSet(y), 3, 1; reducer_phase = PCAReducer(pratio = 0.95))
        enc = emb.encoder

        w = delay_window(enc.d, enc.τ)
        Yw = Y[:, (end - w + 1):end]

        z = Vector{eltype(enc)}(undef, outdim(enc))
        cache = make_step_cache(enc)
        predict_step!(z, enc, Yw; cache = cache)

        Z = predict(enc, StateSpaceSet(y))                     # StateSpaceSet
        @test z ≈ Vector(Z[end]) atol = 1.0e-10
    end

    @testset "uses_umap detection" begin
        Random.seed!(99)
        emb_pca = Embedding(StateSpaceSet(y), 3, 1; reducer_phase = PCAReducer(pratio = 0.95))
        @test !uses_umap(emb_pca.encoder)
    end

    @testset "conditional std_delay stage" begin
        # Fit only when a delay reducer applied AND a phase reducer follows.
        emb_both = Embedding(StateSpaceSet(y), 3, 1;
            reducer_delay = PCAReducer(), reducer_phase = PCAReducer(pratio = 0.95))
        @test emb_both.encoder.std_delay isa StatsBase.ZScoreTransform
        # fit/predict symmetry must hold with the extra stage
        Zb = predict(emb_both.encoder, StateSpaceSet(y))
        @test maximum(abs.(Matrix(Zb) .- Matrix(emb_both.z))) < 1.0e-10

        # No phase reducer → std_phase already covers it → std_delay is NoStage.
        emb_nophase = Embedding(StateSpaceSet(y), 3, 1;
            reducer_delay = PCAReducer(), reducer_phase = nothing)
        @test emb_nophase.encoder.std_delay isa DelayDynamics.NoStage

        # No delay reducer → nothing to standardize between stages → NoStage.
        emb_nodelay = Embedding(StateSpaceSet(y), 3, 1;
            reducer_delay = nothing, reducer_phase = PCAReducer(pratio = 0.95))
        @test emb_nodelay.encoder.std_delay isa DelayDynamics.NoStage
    end
end

@testset "UMAP / DiffusionMap phase reducers" begin
    # Everything above only ever exercises PCAReducer. These are smoke tests confirming
    # the UMAP/DiffusionMap dispatch branches in the encoder (_fit_one_reducer, uses_umap,
    # and predict/predict_step's non-linear out-of-sample path) actually work end-to-end.
    # Internal correctness of ConsensusUMAP/DiffusionMap themselves is covered in
    # test/subpkg/test_consensus_umap.jl and test/subpkg/test_diffusion_maps.jl.
    Random.seed!(13)
    n_vars3, N3 = 3, 60
    y3 = randn(N3, n_vars3)

    @testset "UMAPReducer" begin
        emb = Embedding(StateSpaceSet(y3), 3, 1;
            reducer_phase = UMAPReducer(n_components = 2, n_neighbors = 8))
        @test outdim(emb.encoder) == 2
        @test dimension(emb.z) == 2
        @test uses_umap(emb.encoder)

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

    @testset "DMapReducer" begin
        emb = Embedding(StateSpaceSet(y3), 3, 1;
            reducer_phase = DMapReducer(n_components = 2, n_neighbors = 8))
        @test outdim(emb.encoder) == 2
        @test dimension(emb.z) == 2
        @test !uses_umap(emb.encoder)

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
    _warned_min_components(logs) =
        any(l -> occursin("min_components", string(l.message)), logs)

    @testset "PCAReducer: pratio collapse floored" begin
        emb = @test_logs (:warn, r"min_components") match_mode=:any Embedding(
            StateSpaceSet(y_corr2), 3, 1; reducer_phase = PCAReducer(pratio = 0.01))
        @test outdim(emb.encoder) == 2
    end

    @testset "PCAReducer: explicit n_components=1 floored" begin
        emb = @test_logs (:warn, r"min_components") match_mode=:any Embedding(
            StateSpaceSet(y4), 3, 1; reducer_phase = PCAReducer(n_components = 1))
        @test outdim(emb.encoder) == 2
    end

    @testset "PCAReducer: min_components=1 opt-out, no warning" begin
        emb, logs = _captured_records() do
            Embedding(StateSpaceSet(y4), 3, 1;
                reducer_phase = PCAReducer(n_components = 1, min_components = 1))
        end
        @test outdim(emb.encoder) == 1
        @test !_warned_min_components(logs)
    end

    @testset "PCAReducer: user kwargs.pratio doesn't defeat the floor" begin
        # Regression guard: the degenerate-refit must not re-inject a caller-supplied
        # `pratio` (which would re-cap the output below the floor). Fails against the
        # pre-fix `merge(spec.kwargs, ...)` refit, passes once `pratio` is filtered out.
        emb = @test_logs (:warn, r"min_components") match_mode=:any Embedding(
            StateSpaceSet(y_corr2), 3, 1;
            reducer_phase = PCAReducer(kwargs = (; pratio = 0.01)))
        @test outdim(emb.encoder) == 2
    end

    @testset "UMAPReducer floor + opt-out" begin
        emb = @test_logs (:warn, r"min_components") match_mode=:any Embedding(
            StateSpaceSet(y4), 3, 1;
            reducer_phase = UMAPReducer(n_components = 1, n_neighbors = 8))
        @test outdim(emb.encoder) == 2

        emb2, logs = _captured_records() do
            Embedding(StateSpaceSet(y4), 3, 1;
                reducer_phase = UMAPReducer(
                    n_components = 1, min_components = 1, n_neighbors = 8))
        end
        @test outdim(emb2.encoder) == 1
        @test !_warned_min_components(logs)
    end

    @testset "DMapReducer floor + opt-out" begin
        emb = @test_logs (:warn, r"min_components") match_mode=:any Embedding(
            StateSpaceSet(y4), 3, 1;
            reducer_phase = DMapReducer(n_components = 1, n_neighbors = 8))
        @test outdim(emb.encoder) == 2

        emb2, logs = _captured_records() do
            Embedding(StateSpaceSet(y4), 3, 1;
                reducer_phase = DMapReducer(
                    n_components = 1, min_components = 1, n_neighbors = 8))
        end
        @test outdim(emb2.encoder) == 1
        @test !_warned_min_components(logs)
    end

    @testset "min_components constructor validation" begin
        @test_throws ArgumentError PCAReducer(min_components = 0)
        @test_throws ArgumentError UMAPReducer(min_components = 0)
        @test_throws ArgumentError DMapReducer(min_components = 0)
    end
end

@testset "vars_delay / vars_phase partial reduction" begin
    Random.seed!(11)
    n_vars2, N2 = 5, 150
    y2 = randn(N2, n_vars2)   # N2×n_vars2, samples × features
    d2 = 4

    @testset "vars_delay proper subset" begin
        # delay-embed vars 1:3, but only reduce var 1 and 3 — var 2 stays as d2 raw rows
        emb = Embedding(StateSpaceSet(y2), d2, 1;
            delay = 1:3, reducer_delay = PCAReducer(n_components = 1, min_components = 1),
            vars_delay = [1, 3], reducer_phase = nothing)
        dr = emb.encoder.reducer_delay
        @test dr isa DelayDynamics.DelayReducer
        @test dr.delay == [1, 2, 3]
        @test dr.vars == [1, 3]
        @test outdim(emb.encoder) == sum(dr.outdims) + d2 * (3 - 2) + (n_vars2 - 3)

        Z = predict(emb.encoder, StateSpaceSet(y2))
        @test maximum(abs.(Matrix(Z) .- Matrix(emb.z))) < 1.0e-8

        # step path must match too — exercises the new d-row passthrough branch in
        # apply_delay_reducer_step! (var 2), not just its batch counterpart.
        enc = emb.encoder
        Y2mat = Matrix(y2')
        w = delay_window(enc.d, enc.τ)
        Yw = Y2mat[:, (end - w + 1):end]
        z = Vector{eltype(enc)}(undef, outdim(enc))
        predict_step!(z, enc, Yw; cache = make_step_cache(enc))
        @test z ≈ Vector(Z[end]) atol = 1.0e-8
    end

    @testset "vars_phase contiguous/prefix subset (zero-copy path)" begin
        emb = Embedding(StateSpaceSet(y2), d2, 1;
            delay = 1:5, reducer_delay = nothing,
            reducer_phase = PCAReducer(pratio = 0.5), vars_phase = 1:3)
        pr = emb.encoder.reducer_phase
        @test pr isa DelayDynamics.PhaseReducer
        @test length(pr.sel_ranges) == 1

        Z = predict(emb.encoder, StateSpaceSet(y2))
        @test maximum(abs.(Matrix(Z) .- Matrix(emb.z))) < 1.0e-8
    end

    @testset "vars_phase fragmented subset (gather path)" begin
        emb = Embedding(StateSpaceSet(y2), d2, 1;
            delay = 1:5, reducer_delay = nothing,
            reducer_phase = PCAReducer(pratio = 0.5), vars_phase = [1, 3])
        pr = emb.encoder.reducer_phase
        @test length(pr.sel_ranges) > 1

        step_cache = make_step_cache(emb.encoder)
        @test length(step_cache.z_phase_sel) > 0   # gather buffer actually sized

        Z = predict(emb.encoder, StateSpaceSet(y2))
        @test maximum(abs.(Matrix(Z) .- Matrix(emb.z))) < 1.0e-8

        # step path exercises apply_phase_reducer_step!'s gather branch directly (the
        # batch predict(...) above only drives the predict!/apply_phase_reducer! side).
        enc = emb.encoder
        Y2mat = Matrix(y2')
        w = delay_window(enc.d, enc.τ)
        Yw = Y2mat[:, (end - w + 1):end]
        z = Vector{eltype(enc)}(undef, outdim(enc))
        predict_step!(z, enc, Yw; cache = step_cache)
        @test z ≈ Vector(Z[end]) atol = 1.0e-8
    end

    @testset "vars_phase middle chunk (contiguous sel, fragmented rest)" begin
        emb = Embedding(StateSpaceSet(y2), d2, 1;
            delay = 1:5, reducer_delay = nothing,
            reducer_phase = PCAReducer(pratio = 0.5), vars_phase = 2:2)
        pr = emb.encoder.reducer_phase
        @test length(pr.sel_ranges) == 1     # var 2 alone
        @test length(pr.rest_ranges) == 2    # {1} and {3,4,5} (contiguous) → 2 runs

        step_cache = make_step_cache(emb.encoder)
        @test length(step_cache.z_phase_sel) == 0   # no gather buffer needed
    end

    @testset "vars_delay + vars_phase interaction" begin
        # delay-embed vars 1:3; only var 2 gets reduced (to 1 dim). vars_phase selects
        # [1,3] — index-contiguous once var 2 is excluded, but row-noncontiguous since
        # var 2's (differently-sized) span sits between them.
        emb = Embedding(StateSpaceSet(y2), d2, 1;
            delay = 1:3, reducer_delay = PCAReducer(n_components = 1, min_components = 1),
            vars_delay = [2], reducer_phase = PCAReducer(pratio = 0.5), vars_phase = [1, 3])
        dr = emb.encoder.reducer_delay
        @test dr.vars == [2]
        pr = emb.encoder.reducer_phase
        @test length(pr.sel_ranges) == 2

        Z = predict(emb.encoder, StateSpaceSet(y2))
        @test maximum(abs.(Matrix(Z) .- Matrix(emb.z))) < 1.0e-8
    end

    @testset "vars_phase order-independence" begin
        emb1 = Embedding(StateSpaceSet(y2), d2, 1;
            delay = 1:5, reducer_delay = nothing,
            reducer_phase = PCAReducer(pratio = 0.5), vars_phase = [3, 1, 2])
        emb2 = Embedding(StateSpaceSet(y2), d2, 1;
            delay = 1:5, reducer_delay = nothing,
            reducer_phase = PCAReducer(pratio = 0.5), vars_phase = 1:3)
        @test emb1.encoder.reducer_phase.sel_ranges == emb2.encoder.reducer_phase.sel_ranges
        @test emb1.encoder.reducer_phase.rest_ranges == emb2.encoder.reducer_phase.rest_ranges
        @test Matrix(emb1.z) ≈ Matrix(emb2.z)
    end

    @testset "default behavior unchanged (no vars_delay/vars_phase given)" begin
        emb_new = Embedding(StateSpaceSet(y2), d2, 1;
            delay = 1:5, reducer_delay = PCAReducer(), reducer_phase = PCAReducer(pratio = 0.9))
        emb_old = Embedding(StateSpaceSet(y2), d2, 1;
            delay = 1:5, reducer_delay = PCAReducer(), vars_delay = 1:5,
            reducer_phase = PCAReducer(pratio = 0.9), vars_phase = 1:5)
        @test emb_new.encoder.reducer_delay.vars == emb_old.encoder.reducer_delay.vars
        @test Matrix(emb_new.z) ≈ Matrix(emb_old.z)
    end

    @testset "validation errors" begin
        @test_throws ArgumentError Embedding(StateSpaceSet(y2), d2, 1;
            delay = 1:3, reducer_delay = PCAReducer(), vars_delay = [4])
        @test_throws ArgumentError Embedding(StateSpaceSet(y2), d2, 1;
            reducer_phase = PCAReducer(), vars_phase = [n_vars2 + 1])
    end

    @testset "vars given without a reducer: warns and ignores, doesn't error" begin
        emb = @test_logs (:warn, r"vars_delay") Embedding(StateSpaceSet(y2), d2, 1;
            reducer_delay = nothing, vars_delay = [1], reducer_phase = nothing)
        @test emb.encoder.reducer_delay isa DelayDynamics.NoStage

        emb2 = @test_logs (:warn, r"vars_phase") Embedding(StateSpaceSet(y2), d2, 1;
            reducer_phase = nothing, vars_phase = [1])
        @test emb2.encoder.reducer_phase isa DelayDynamics.NoStage
    end

    @testset "degenerate width-1 reducer guards" begin
        # d=1: every delayed variable's block is 1 row — nothing for reducer_delay to reduce.
        emb = @test_logs (:warn, r"reducer_delay") Embedding(StateSpaceSet(y2), 1, 1;
            delay = 1:3, reducer_delay = PCAReducer(), reducer_phase = nothing)
        @test emb.encoder.reducer_delay isa DelayDynamics.NoStage

        # vars_phase isolating a single undelayed variable pools only 1 row — nothing to
        # reduce.
        emb2 = @test_logs (:warn, r"reducer_phase") Embedding(StateSpaceSet(y2), d2, 1;
            delay = 1:2, reducer_delay = nothing,
            reducer_phase = PCAReducer(pratio = 0.5), vars_phase = [3])
        @test emb2.encoder.reducer_phase isa DelayDynamics.NoStage
    end

    @testset "explicit empty vars_phase skips silently (no warning)" begin
        # Unlike the 1-row degenerate case just above, an explicitly empty selection is
        # a deliberate "reduce nothing" request — matches the existing `delay=nothing`/
        # `vars_delay=[]` precedent of a quiet skip, not a `@warn`.
        emb = @test_logs min_level = Logging.Warn Embedding(StateSpaceSet(y2), d2, 1;
            delay = 1:5, reducer_delay = nothing,
            reducer_phase = PCAReducer(pratio = 0.5), vars_phase = Int[])
        @test emb.encoder.reducer_phase isa DelayDynamics.NoStage
    end

    @testset "predict_step! zero-copy path is (near-)allocation-free" begin
        # Regression guard for a type-instability bug found in review: deriving the
        # phase-reducer output width from `size(predict(...), 1)` (an `Any`-typed
        # return) instead of the cached `PhaseReducer.outdim::Int` field poisoned every
        # downstream view/range with dynamic dispatch, even on the default "reduce
        # everything" config that should be a plain contiguous view + one predict call.
        # The measured cost before the fix was ~816 B/call; only the `predict` call's
        # own unavoidable output allocation should remain now (well under half that).
        emb = Embedding(StateSpaceSet(y2), d2, 1;
            delay = 1:5, reducer_delay = nothing, reducer_phase = PCAReducer(pratio = 0.5))
        enc = emb.encoder
        @test length(enc.reducer_phase.sel_ranges) == 1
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

@testset "Dynamics accepts a plain Vector y" begin
    Random.seed!(7)
    yv = randn(60)
    dyn = DataDynamics(yv, 3, 1; reducer_phase = PCAReducer(pratio = 0.5), iterations = 2)
    @test dyn isa DelayDynamics.DataDynamics
    @test DelayDynamics.indim(dyn.embedding.encoder) == 1
end
