using DelayDynamics
using Distributions
using Random
using Statistics
using Test
using AbstractGPs: ColVecs, RowVecs

@testset "Missing data end-to-end" begin
    @testset "missing → NaN at ingestion" begin
        Random.seed!(1)
        X = Matrix{Union{Missing, Float64}}(randn(3, 20))
        X[2, 5] = missing

        Xc_col = DelayDynamics._to_colmajor(ColVecs(X))
        @test eltype(Xc_col) == Float64
        @test isnan(Xc_col[2, 5])
        @test count(isnan, Xc_col) == 1

        Xrow = permutedims(X)   # samples × dims
        Xc_row = DelayDynamics._to_colmajor(RowVecs(Xrow))
        @test eltype(Xc_row) == Float64
        @test isnan(Xc_row[2, 5])

        vov = [Vector{Union{Missing, Float64}}(X[:, i]) for i in 1:size(X, 2)]
        Xc_vov = DelayDynamics._to_colmajor(vov)
        @test eltype(Xc_vov) == Float64
        @test isnan(Xc_vov[2, 5])

        Xf = Matrix{Union{Missing, Float32}}(randn(Float32, 3, 10))
        Xf[1, 1] = missing
        Xc_f32 = DelayDynamics._to_colmajor(ColVecs(Xf))
        @test eltype(Xc_f32) == Float32
        @test isnan(Xc_f32[1, 1])

        Xi = Matrix{Union{Missing, Int}}(rand(1:10, 3, 5))
        Xi[1, 1] = missing
        @test_throws ArgumentError DelayDynamics._to_colmajor(ColVecs(Xi))
    end

    @testset "univariate (bare vector) missing → NaN ingestion" begin
        Random.seed!(9)
        y = Vector{Union{Missing, Float64}}(randn(60))
        y[30] = missing

        emb = Embedding(y, 3, 1; reducer_delay = nothing, reducer_phase = nothing)
        @test any(isnan, Matrix(emb.z))
        @test !all(isnan, Matrix(emb.z))

        z1 = predict(emb.encoder, y)
        z2 = predict(emb, y)
        @test isequal(Matrix(z1), Matrix(z2))
        @test any(isnan, Matrix(z1))
    end

    @testset "_fit_std ignores NaN" begin
        Random.seed!(2)
        Y = randn(3, 40)
        Ynan = copy(Y)
        Ynan[2, [3, 17, 33]] .= NaN

        std_clean, _ = DelayDynamics._fit_std(Y)
        std_nan, Ystd_nan = DelayDynamics._fit_std(Ynan)

        @test std_nan.mean[1] ≈ std_clean.mean[1]
        @test std_nan.mean[3] ≈ std_clean.mean[3]
        @test std_nan.scale[1] ≈ std_clean.scale[1]
        @test std_nan.scale[3] ≈ std_clean.scale[3]
        @test !(std_nan.mean[2] ≈ std_clean.mean[2])   # row 2's stats differ: 3 fewer samples
        @test all(isnan, Ystd_nan[2, [3, 17, 33]])
        @test all(isfinite, Ystd_nan[setdiff(1:3, [2]), :])

        Yall_nan = fill(NaN, 1, 5)
        @test_throws ArgumentError DelayDynamics._fit_std(Yall_nan)
    end

    @testset "GP call propagates NaN without throwing" begin
        Random.seed!(3)
        P, n = 2, 25
        X = randn(P, n)
        y = [sin(X[1, i]) + 0.05randn() for i in 1:n]
        gp = fit(AbstractHomoscedasticGP, ColVecs(X), y)
        z_nan = [NaN, 1.0]
        pred = gp(z_nan)
        @test isnan(mean(pred))
        @test isnan(var(pred))

        Y = randn(2, n)
        gp_mo = fit(GaussianProcess, ColVecs(X), ColVecs(Y))
        pred_mo = gp_mo(z_nan)
        @test all(isnan, mean(pred_mo))
    end

    @testset "_finite_normals drops Inf too, not just NaN" begin
        # Both NaN and Inf lags are dropped before combining: an Inf lag surviving into
        # arithmetic (mean(μs), (μs .- μ̄)) can silently cancel to a false NaN result,
        # which would misread as "every lag is missing" — a regression check for exactly
        # that failure mode.
        𝒩 = [Normal(1.0, 2.0), Normal(NaN, NaN; check_args = false),
            Normal(Inf, 3.0; check_args = false)]
        kept = DelayDynamics._finite_normals(𝒩)
        @test length(kept) == 1
        @test only(mean.(kept)) == 1.0

        @test DelayDynamics._aggregate_mean(𝒩) == 1.0
        @test DelayDynamics._aggregate_variance(Mixture(), 𝒩) == 4.0
        @test DelayDynamics._aggregate_variance(MomentMatching(), 𝒩) == 4.0
        @test DelayDynamics._aggregate_variance(Wasserstein(), 𝒩) == 4.0

        # every lag non-finite -> _finite_normals falls back to the first one, not empty
        all_bad = [
            Normal(NaN, NaN; check_args = false), Normal(Inf, 1.0; check_args = false)]
        @test only(DelayDynamics._finite_normals(all_bad)) === all_bad[1]
    end

    @testset "reducer fit/predict excludes NaN delay points" begin
        Random.seed!(4)
        d, n = 4, 60
        block = randn(d, n)
        bad = [5, 30, 55]
        keep = trues(n)
        keep[bad] .= false
        block_nan = copy(block)
        block_nan[:, bad] .= NaN

        for spec in (PCAReducer(pratio = 0.95),
            DMapsReducer(n_components = 2, n_neighbors = 8),
            PaCMAPReducer(n_components = 2, n_neighbors = 8))
            r = @test_logs (:warn,) match_mode=:any DelayDynamics._fit_one_reducer(
                spec, DelayDynamics._finite_columns(block_nan, "test block"))
            pred = DelayDynamics._predict_masked(r, block_nan)
            @test all(isnan, pred[:, bad])
            @test all(isfinite, pred[:, keep])
        end

        all_bad = fill(NaN, d, n)
        @test_throws ArgumentError DelayDynamics._finite_columns(all_bad, "all bad")
    end

    @testset "Embedding end-to-end with missing data" begin
        Random.seed!(5)
        n_vars, N = 3, 80
        y = randn(N, n_vars)
        y_missing = Matrix{Union{Missing, Float64}}(y)
        y_missing[10, 2] = missing
        y_missing[45, 1] = missing

        emb = Embedding(RowVecs(y_missing), 3, 1;
            reducer_delay = nothing, reducer_phase = PCAReducer(pratio = 0.95))
        Zm = Matrix(emb.z)
        @test any(isnan, Zm)
        @test !all(isnan, Zm)
    end

    @testset "propagator degrades gracefully across lags" begin
        Random.seed!(6)
        P, n = 2, 60
        z = randn(P, n)
        zsss = StateSpaceSet(permutedims(z))

        prop_full = Propagator(zsss; prop_mode = ValueMode(), Δt = [1, 2, 3],
            corr = false, noise = Homoscedastic(), iterations = 5)
        prop_sub = Propagator(zsss; prop_mode = ValueMode(), Δt = [1, 3],
            corr = false, noise = Homoscedastic(), iterations = 5)

        ic_col = z[:, 20]
        zs_full_nan = hcat(ic_col, fill(NaN, P), ic_col)
        zs_sub = hcat(ic_col, ic_col)

        fp_full = prop_full(zs_full_nan)
        fp_sub = prop_sub(zs_sub)

        @test Matrix(mean(fp_full)) ≈ Matrix(mean(fp_sub)) atol=1.0e-8
        @test Matrix(var(fp_full)) ≈ Matrix(var(fp_sub)) atol=1.0e-8

        draws = [rand(fp_full) for _ in 1:200]
        @test all(d -> all(isfinite, Matrix(d)), draws)

        zs_all_nan = fill(NaN, P, 3)
        fp_allnan = prop_full(zs_all_nan)
        @test all(isnan, Matrix(mean(fp_allnan)))
        @test all(isnan, Matrix(rand(fp_allnan)))
    end

    @testset "DeltaMode/JointMode (default prop_mode) doesn't crash on a NaN lag" begin
        # Regression test: a NaN z-lag poisons a per-lag Normal's *variance*, not just its
        # mean (see "GP call propagates NaN..." above). DeltaMode/JointMode's `y`-offset
        # step used to reconstruct the shifted Normal via Distributions.jl's own default,
        # throwing `+` operator -- crashing with DomainError the moment that variance was
        # NaN, for *any* aggregator, including the default Mixture. JointMode is
        # Propagator's own default prop_mode, so this was reachable with no special setup.
        Random.seed!(13)
        P, D, n = 2, 2, 40
        z = randn(P, n)
        y = randn(D, n)
        zsss = StateSpaceSet(permutedims(z))
        ysss = StateSpaceSet(permutedims(y))

        ic = hcat(z[:, 20], fill(NaN, P))   # lag 1 clean, lag 2 entirely missing
        Y_hist = hcat(y[:, 20], y[:, 20])

        for mode in (DeltaMode(), JointMode())
            prop = Propagator(zsss, ysss; prop_mode = mode, Δt = [1, 2],
                noise = Homoscedastic(), iterations = 5)
            fp = prop(ic)
            for agg in (Mixture(), MomentMatching(), Wasserstein())
                @test all(isfinite, Matrix(mean(fp, ColVecs(Y_hist))))
                @test all(isfinite, Matrix(rand(fp, ColVecs(Y_hist); aggregator = agg)))
                mv, vv = mean_and_var(fp, ColVecs(Y_hist); aggregator = agg)
                @test all(isfinite, Matrix(mv)) && all(isfinite, Matrix(vv))
            end
        end
    end

    @testset "non-default aggregator can leave one output permanently NaN — _check_informative catches it" begin
        # A structurally-permanent per-variable gap (no yt rescue, ever) is the scenario
        # `_check_informative`'s per-output (not whole-vector) check exists for: under
        # Mixture, _finite_y_lags excludes a whole lag if *any* of its vars' offset is
        # NaN, so a permanently-dead dimension poisons every lag -> a fully-NaN sample.
        # MomentMatching/Wasserstein instead combine each output dimension independently,
        # so one permanently-dead dimension can produce a genuinely partial-NaN sample —
        # exactly the case an `all(isnan, ·)` check (the pre-fix behavior) would miss.
        Random.seed!(14)
        P, D, n = 2, 2, 40
        z = randn(P, n)
        y = randn(D, n)
        zsss = StateSpaceSet(permutedims(z))
        ysss = StateSpaceSet(permutedims(y))

        prop = Propagator(zsss, ysss; prop_mode = DeltaMode(), Δt = [1, 2],
            noise = Homoscedastic(), iterations = 5)
        ic = hcat(z[:, 20], z[:, 19])   # both lags clean
        fp = prop(ic)

        Y_dead2 = hcat(y[:, 20], y[:, 20])
        Y_dead2[2, :] .= NaN   # dimension 2's offset is permanently unavailable

        rng = Random.default_rng()
        D_out = length(fp.prop.vars)

        samp_mix = DelayDynamics._rand_single(
            rng, fp.prop, fp.zs, DeltaMode, ColVecs(Y_dead2), D_out, Mixture())
        @test all(isnan, samp_mix)

        for agg in (MomentMatching(), Wasserstein())
            samp = DelayDynamics._rand_single(
                rng, fp.prop, fp.zs, DeltaMode, ColVecs(Y_dead2), D_out, agg)
            @test isfinite(samp[1])
            @test isnan(samp[2])
            @test_throws "output row(s) [2]" DelayDynamics._check_informative(
                samp, 1, fp.prop.Δt)
        end

        DelayDynamics._check_informative([1.0, 2.0], 1, fp.prop.Δt)   # fully-finite: no throw
    end

    @testset "GP training drops NaN pairs" begin
        Random.seed!(7)
        P, n = 2, 40
        z = randn(P, n)
        y = randn(P, n)
        zsss = StateSpaceSet(permutedims(z))
        ysss = StateSpaceSet(permutedims(y))

        prop_clean = Propagator(zsss, ysss; prop_mode = ValueMode(), Δt = 1,
            noise = Homoscedastic(), iterations = 5)

        # Padding both z and y with NaN at the same appended columns makes the surviving
        # (post-drop) pairs exactly equal prop_clean's training set: for the last real
        # column n, Y_raw's shifted index picks up the first (NaN) pad column, so that
        # pair gets dropped too, leaving exactly columns 1:n-1 of the original data.
        z_pad = hcat(z, fill(NaN, P, 5))
        y_pad = hcat(y, fill(NaN, P, 5))
        prop_padded = Propagator(StateSpaceSet(permutedims(z_pad)),
            StateSpaceSet(permutedims(y_pad)); prop_mode = ValueMode(), Δt = 1,
            noise = Homoscedastic(), iterations = 5)

        zq = z[:, 1]
        @test mean(prop_clean(zq)) ≈ mean(prop_padded(zq)) atol=1.0e-8

        # every column contaminated -> a clear error, not an opaque empty-data failure
        z_allnan = fill(NaN, P, n)
        @test_throws ArgumentError DelayDynamics._drop_nan_pairs(z_allnan, y, "test")

        # no columns at all (e.g. a lag >= the sample count) gets a distinct, clearer
        # message than "has a NaN entry" -- there's no data to be contaminated in the
        # first place.
        z_empty = z[:, 1:0]
        y_empty = y[:, 1:0]
        @test_throws "no columns to fit on" DelayDynamics._drop_nan_pairs(
            z_empty, y_empty, "test")

        # Decoder masks per output group (see below), so an all-NaN Z still needs to hit
        # the same zero-survivors guard for its (only, all-independent-by-default) group.
        @test_throws ArgumentError Decoder(StateSpaceSet(permutedims(z_allnan)), ysss)
    end

    @testset "Decoder masks NaN pairs per output group, not jointly" begin
        # A NaN confined to one group's outputs must not cost the other, independently-fit
        # group any training data — the two are separately-fit, separately-queried GPs
        # with no correctness reason to share training rows. This mirrors Propagator's own
        # per-group masking (`_build_gp_vectors`/`_fit_data_gps`). Verified behaviorally
        # (not via internal fields): the corr group's fit — and hence its predictions —
        # must be identical whether or not the indep group has a gap, since a joint mask
        # (the pre-fix behavior) would have dropped 2 more columns from it too.
        Random.seed!(15)
        P, D, n = 2, 4, 50
        z = randn(P, n)
        y = randn(D, n)
        y_gap = Matrix{Union{Missing, Float64}}(y)
        y_gap[1, [3, 17]] .= missing   # gaps only in an independent output (var 1)

        dec_gap = Decoder(StateSpaceSet(permutedims(z)), RowVecs(permutedims(y_gap));
            vars_corr = [3, 4], noise = Homoscedastic(), iterations = 5)
        dec_clean = Decoder(StateSpaceSet(permutedims(z)), RowVecs(permutedims(y));
            vars = [3, 4], vars_corr = [3, 4], noise = Homoscedastic(), iterations = 5)

        zq = z[:, 1]
        @test Matrix(mean(dec_gap(zq); vars = [3, 4])) ≈ Matrix(mean(dec_clean(zq))) atol=1.0e-6
    end

    @testset "nothing is not a sentinel" begin
        # `nothing` has no dedicated coalescing path (only `missing`/`NaN` are supported
        # sentinels), so it isn't silently accepted — it surfaces as an error once
        # downstream code expects a real number, e.g. fitting an Embedding.
        X = Matrix{Union{Nothing, Float64}}(randn(3, 20))
        X[1, 1] = nothing
        @test_throws Exception Embedding(
            RowVecs(permutedims(X)), 3, 1; reducer_phase = PCAReducer(pratio = 0.95))
    end

    @testset "IC setup warns, not throws, on a gappy primary y0" begin
        Random.seed!(8)
        n_vars, N = 2, 60
        y = randn(N, n_vars)
        dyn = Dynamics(
            StateSpaceSet(y), 3, 1; reducer_phase = PCAReducer(pratio = 0.95), Δt = 1)

        y0_clean = y[(end - 5):end, :]
        sys_clean = DynamicalSystem(dyn, StateSpaceSet(y0_clean))
        @test sys_clean isa DelayDynamics.DelayDynamicalSystem

        # Δt=1 means Z_buf keeps only the *last* delay-embedded point, so the gap must
        # fall inside the final delay window (the last d*τ raw samples) to contaminate it
        # — an earlier gap ages out before reaching the required window.
        y0_gap = Matrix{Union{Missing, Float64}}(y[(end - 5):end, :])
        y0_gap[end, 1] = missing
        sys_gap = @test_logs (:warn,) match_mode=:any DynamicalSystem(dyn, RowVecs(y0_gap))
        @test sys_gap isa DelayDynamics.DelayDynamicalSystem
    end

    @testset "missing y0 (z0-primary / filter_phase=false path) resamples, doesn't crash" begin
        # DynamicalSystem(dyn, y0::AbstractVector{<:Real}) was widened to accept
        # Missing/NaN like every other ingestion boundary; before the fix, a
        # missing-containing y0 here fell through to _to_colmajor with no matching method
        # and threw a raw MethodError instead of the documented decoder resample.
        Random.seed!(11)
        n_vars, N = 2, 60
        y = randn(N, n_vars)
        emb = Embedding(StateSpaceSet(y), 3, 1;
            reducer_delay = nothing, reducer_phase = PCAReducer(pratio = 0.95))
        prop = Propagator(emb; prop_mode = ValueMode(), Δt = 1, noise = Homoscedastic(), iterations = 5)
        dec = Decoder(emb, RowVecs(y); noise = Homoscedastic(), iterations = 5)
        dyn = Dynamics(emb, prop, dec)
        @test dyn isa PhaseDynamics

        z0_window = dyn.embedding.z[(end - 2):end]
        y0_clean = y[end, :]
        sys_clean = DynamicalSystem(dyn, y0_clean; z0 = z0_window, filter_phase = false)
        @test all(isfinite, only(current_state(sys_clean).y))

        y0_gap = Vector{Union{Missing, Float64}}(y[end, :])
        y0_gap[1] = missing
        sys_gap = DynamicalSystem(dyn, y0_gap; z0 = z0_window, filter_phase = false)
        @test sys_gap isa DelayDynamics.DelayDynamicalSystem
        y_gap = only(current_state(sys_gap).y)
        @test all(isfinite, y_gap)   # NaN entry resampled from the decoder
        @test y_gap[2] == y0_clean[2]   # non-NaN entry passed through untouched
    end

    @testset "rollout throws once a step has no usable lag, not silently forever" begin
        # Δt=1: a single lag, so the gap above (test above) leaves step 1 with zero
        # usable information — a NaN written into Z_buf there would otherwise persist
        # (it re-enters its own future input via the encoder), so this must throw rather
        # than silently propagate NaN indefinitely.
        Random.seed!(8)
        n_vars, N = 2, 60
        y = randn(N, n_vars)
        dyn = Dynamics(
            StateSpaceSet(y), 3, 1; reducer_phase = PCAReducer(pratio = 0.95), Δt = 1)

        y0_gap = Matrix{Union{Missing, Float64}}(y[(end - 5):end, :])
        y0_gap[end, 1] = missing

        sys_gap = DynamicalSystem(dyn, RowVecs(y0_gap))
        @test_throws "no usable lag remains at step 1" step!(sys_gap)

        # A yt override supplying real data at the affected step rescues it — the check
        # runs after the overlay, not before, so a supervised rollout over the same gap
        # must not throw.
        yt = fill(NaN, n_vars, 1)
        yt[:, 1] = randn(n_vars)
        sys_rescued = DynamicalSystem(dyn, RowVecs(y0_gap); yt = ColVecs(yt))
        @test current_time(sys_rescued) == 0
        step!(sys_rescued)
        @test current_time(sys_rescued) == 1
        @test all(isfinite, only(current_state(sys_rescued).y))

        # A *partial* yt rescue (only some output rows supplied) must still throw for the
        # rows it left unrescued, naming them — an `all(isnan, ·)` check (the pre-fix
        # behavior) would have missed this, since the rescued row alone makes the whole
        # vector not-all-NaN.
        yt_partial = fill(NaN, n_vars, 1)
        yt_partial[1, 1] = randn()   # only variable 1 rescued; variable 2 still missing
        sys_partial = DynamicalSystem(dyn, RowVecs(y0_gap); yt = ColVecs(yt_partial))
        @test_throws "output row(s) [2]" step!(sys_partial)

        # The throw is a per-step check, not an IC-time-only one: with multiple lags
        # (Δt_max - Δt_min < delay_window, so the gap is still fully absorbing
        # eventually), the first 2 steps stay informative from the surviving lags and
        # only the 3rd — once every lag's history covers the gap — has none left. A
        # regression that only checked at IC construction would pass the single-lag case
        # above but miss this one.
        dyn_multi = Dynamics(
            StateSpaceSet(y), 3, 1; reducer_phase = PCAReducer(pratio = 0.95), Δt = [
                1, 2, 3])
        sys_multi = DynamicalSystem(dyn_multi, RowVecs(y0_gap))
        step!(sys_multi)
        @test current_time(sys_multi) == 1
        step!(sys_multi)
        @test current_time(sys_multi) == 2
        @test_throws "no usable lag remains at step 3" step!(sys_multi)
    end
end
