using DelayDynamics
using DelayDynamics: delay_window
using Distributions
using Random
using Statistics
using Test
using AbstractGPs: marginals
using AbstractGPs: ColVecs, RowVecs
include("../helpers.jl")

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

        emb = fit_emb(y, 3, 1; reduce_delay = nothing, reduce_phase = nothing)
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

    @testset "a NaN query point is never given to a GP — HeteroscedasticGPs is untouched" begin
        # Confirms HeteroscedasticGPs was never patched to tolerate NaN — it's Real-only
        # by contract (preproc/missing.jl) and throws its own natural DomainError.
        Random.seed!(3)
        P, n = 2, 25
        X = randn(P, n)
        y = [sin(X[1, i]) + 0.05randn() for i in 1:n]
        gp = fit(HomoscedasticGP, ColVecs(X), y; iterations = 5)
        z_nan = [NaN, 1.0]
        @test_throws DomainError gp(z_nan)

        Y = randn(2, n)
        gp_mo = fit(IndependentMOGP, ColVecs(X), ColVecs(Y); noise = Homoscedastic(),
            iterations = 5)
        # mean() alone never builds a `Normal` (it's a raw posterior-mean computation);
        # marginals() is the path `_gp_marginals` actually calls in the propagator code.
        @test_throws DomainError marginals(gp_mo(z_nan))
    end

    @testset "_finite_mean drops a NaN-mean entry, combines the rest" begin
        # Only place a NaN can still reach the aggregators — see the comment above
        # `_finite_mean` (propagation/predict.jl).
        𝒩 = [Normal(1.0, 2.0), Normal(NaN, 3.0; check_args = false), Normal(3.0, 4.0)]
        kept = DelayDynamics._finite_mean(𝒩)
        @test length(kept) == 2
        @test mean.(kept) == [1.0, 3.0]

        @test DelayDynamics._aggregate_mean(𝒩) == 2.0
        @test DelayDynamics._aggregate_variance(Mixture(), 𝒩) ≈ 10.0 + 1.0
        @test DelayDynamics._aggregate_variance(MomentMatching(), 𝒩) ≈ 10.0 + 1.0
        @test DelayDynamics._aggregate_variance(Wasserstein(), 𝒩) == 9.0

        # every entry NaN-mean -> an honest NaN result, not an error
        all_bad = [
            Normal(NaN, 1.0; check_args = false), Normal(NaN, 2.0; check_args = false)]
        @test isempty(DelayDynamics._finite_mean(all_bad))
        @test isnan(DelayDynamics._aggregate_mean(all_bad))
        @test isnan(DelayDynamics._aggregate_variance(Mixture(), all_bad))
        @test isnan(mean(DelayDynamics._moment_matched_gaussian(all_bad)))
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
            DiffusionMapReducer(n_components = 2, n_neighbors = 8),
            DiffusionMapReducer(n_components = 2, n_neighbors = 8, predict = nothing),
            PaCMAPReducer(n_components = 2, n_neighbors = 8),
            PaCMAPReducer(n_components = 2, n_neighbors = 8, predict = nothing))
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

        emb = fit_emb(RowVecs(y_missing), 3, 1;
            reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.95))
        Zm = Matrix(emb.z)
        @test any(isnan, Zm)
        @test !all(isnan, Zm)
    end

    @testset "propagator degrades gracefully across lags" begin
        Random.seed!(6)
        P, n = 2, 60
        z = randn(P, n)
        zsss = StateSpaceSet(permutedims(z))

        prop_full = fit_prop(zsss; mode = ValueMode(), dt = [1, 2, 3],
            correlate = nothing, noise = Homoscedastic(), iterations = 5)
        prop_sub = fit_prop(zsss; mode = ValueMode(), dt = [1, 3],
            correlate = nothing, noise = Homoscedastic(), iterations = 5)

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

    @testset "DeltaMode/JointMode (default mode) doesn't crash on a NaN lag" begin
        # DeltaMode/JointMode add a y-offset after the GP call (unlike ValueMode);
        # confirms that extra step doesn't crash, across all 3 aggregators, when an
        # entire lag is NaN. JointMode is Propagator's own default mode, so this is
        # reachable with no special setup.
        Random.seed!(13)
        P, D, n = 2, 2, 40
        z = randn(P, n)
        y = randn(D, n)
        zsss = StateSpaceSet(permutedims(z))
        ysss = StateSpaceSet(permutedims(y))

        ic = hcat(z[:, 20], fill(NaN, P))   # lag 1 clean, lag 2 entirely missing
        Y_hist = hcat(y[:, 20], y[:, 20])

        for mode in (DeltaMode(), JointMode())
            prop = fit_prop(zsss, ysss; mode = mode, dt = [1, 2],
                noise = Homoscedastic(), iterations = 5)
            fp = prop(ic)
            for agg in (Mixture(), MomentMatching(), Wasserstein())
                @test all(isfinite, Matrix(mean(fp, ColVecs(Y_hist))))
                @test all(isfinite,
                    Matrix(rand(DelayDynamics.setproperties(fp; aggregator = agg), ColVecs(Y_hist))))
                mv, vv = mean_and_var(DelayDynamics.setproperties(fp; aggregator = agg), ColVecs(Y_hist))
                @test all(isfinite, Matrix(mv)) && all(isfinite, Matrix(vv))
            end
        end
    end

    @testset "non-default aggregator can leave one output permanently NaN — _check_informative catches it" begin
        # Mixture excludes a whole lag on any dead dimension (_finite_y_lags);
        # MomentMatching/Wasserstein combine dimensions independently, so only the dead
        # one goes NaN — see the comment above `_finite_mean` (propagation/predict.jl).
        # Exercised at the aggregation layer directly; the "y0 gap" testset below covers
        # the same invariant through the public rollout API.
        Random.seed!(14)
        P, D, n = 2, 2, 40
        z = randn(P, n)
        y = randn(D, n)
        zsss = StateSpaceSet(permutedims(z))
        ysss = StateSpaceSet(permutedims(y))

        prop = fit_prop(zsss, ysss; mode = DeltaMode(), dt = [1, 2],
            noise = Homoscedastic(), iterations = 5)
        ic = hcat(z[:, 20], z[:, 19])   # both lags clean
        fp = prop(ic)

        Y_dead2 = hcat(y[:, 20], y[:, 20])
        Y_dead2[2, :] .= NaN   # dimension 2's offset is permanently unavailable

        rng = Random.default_rng()

        samp_mix = DelayDynamics._rand_vec(rng, fp.propagator, fp.Z, Y_dead2, Mixture())
        @test all(isnan, samp_mix)

        for agg in (MomentMatching(), Wasserstein())
            samp = DelayDynamics._rand_vec(rng, fp.propagator, fp.Z, Y_dead2, agg)
            @test isfinite(samp[1])
            @test isnan(samp[2])
            @test_throws "output row(s) [2]" DelayDynamics._check_informative(
                samp, 1, DelayDynamics._dt(fp.propagator))
        end

        DelayDynamics._check_informative([1.0, 2.0], 1, DelayDynamics._dt(fp.propagator))   # fully-finite: no throw
    end

    @testset "GP training drops NaN pairs" begin
        Random.seed!(7)
        P, n = 2, 40
        z = randn(P, n)
        y = randn(P, n)
        zsss = StateSpaceSet(permutedims(z))
        ysss = StateSpaceSet(permutedims(y))

        prop_clean = fit_prop(zsss, ysss; mode = ValueMode(), dt = 1,
            noise = Homoscedastic(), iterations = 5)

        # Padding both z and y with NaN at the same appended columns makes the surviving
        # (post-drop) pairs exactly equal prop_clean's training set: for the last real
        # column n, Y_raw's shifted index picks up the first (NaN) pad column, so that
        # pair gets dropped too, leaving exactly columns 1:n-1 of the original data.
        z_pad = hcat(z, fill(NaN, P, 5))
        y_pad = hcat(y, fill(NaN, P, 5))
        prop_padded = fit_prop(StateSpaceSet(permutedims(z_pad)),
            StateSpaceSet(permutedims(y_pad)); mode = ValueMode(), dt = 1,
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
        @test_throws ArgumentError fit_dec(StateSpaceSet(permutedims(z_allnan)), ysss)
    end

    @testset "Decoder masks NaN pairs per output group, not jointly" begin
        # A NaN confined to one group's outputs must not cost the other, independently-fit
        # group any training data (mirrors Propagator's own per-group masking in
        # `_fit_data_gps`). Verified behaviorally: the corr group's predictions must match
        # exactly whether or not the indep group has a gap.
        Random.seed!(15)
        P, D, n = 2, 4, 50
        z = randn(P, n)
        y = randn(D, n)
        y_gap = Matrix{Union{Missing, Float64}}(y)
        y_gap[1, [3, 17]] .= missing   # gaps only in an independent output (var 1)

        dec_gap = fit_dec(StateSpaceSet(permutedims(z)), RowVecs(permutedims(y_gap));
            correlate = [3, 4], noise = Homoscedastic(), iterations = 5)
        dec_clean = fit_dec(StateSpaceSet(permutedims(z)), RowVecs(permutedims(y));
            predict = [3, 4], correlate = [3, 4], noise = Homoscedastic(), iterations = 5)

        zq = z[:, 1]
        @test Matrix(mean(dec_gap(zq); idxs = [3, 4])) ≈ Matrix(mean(dec_clean(zq))) atol=1.0e-6
    end

    @testset "nothing is not a sentinel" begin
        # `nothing` has no dedicated coalescing path (only `missing`/`NaN` are supported
        # sentinels), so it isn't silently accepted — it surfaces as an error once
        # downstream code expects a real number, e.g. fitting an Embedding.
        X = Matrix{Union{Nothing, Float64}}(randn(3, 20))
        X[1, 1] = nothing
        @test_throws Exception fit_emb(
            RowVecs(permutedims(X)), 3, 1; reduce_phase = PCAReducer(pratio = 0.95))
    end

    @testset "missing y0 (z0-primary / filter_phase=false path) resamples, doesn't crash" begin
        # DynamicalSystem(dyn, y0::AbstractVector{<:Real}) was widened to accept
        # Missing/NaN like every other ingestion boundary; before the fix, a
        # missing-containing y0 here fell through to _to_colmajor with no matching method
        # and threw a raw MethodError instead of the documented decoder resample.
        Random.seed!(11)
        n_vars, N = 2, 60
        y = randn(N, n_vars)
        emb = fit_emb(StateSpaceSet(y), 3, 1;
            reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.95))
        prop = fit_prop(
            emb; mode = ValueMode(), dt = 1, noise = Homoscedastic(), iterations = 5)
        dec = fit_dec(emb, RowVecs(y); noise = Homoscedastic(), iterations = 5)
        dyn = DelayMap(emb, prop, dec)
        @test (dyn isa DelayMap && dyn.decoder !== nothing)

        z0_window = dyn.embedding.z[(end - 2):end]
        y0_clean = y[end, :]
        # The reported y at the start, time 0
        y_ic(y0) = Vector(solve(DiscreteProblem(
            dyn, y0, 0; z0 = z0_window, filter_phase = false)).y[1])
        @test all(isfinite, y_ic(y0_clean))

        y0_gap = Vector{Union{Missing, Float64}}(y[end, :])
        y0_gap[1] = missing
        sys_gap = DynamicalSystem(dyn, y0_gap; z0 = z0_window, filter_phase = false)
        @test sys_gap isa DelayDynamics.DelayDynamicalSystem
        y_gap = y_ic(y0_gap)
        @test all(isfinite, y_gap)   # NaN entry resampled from the decoder
        @test y_gap[2] == y0_clean[2]   # non-NaN entry passed through untouched

        # filter_phase=false's rollout (phase_step!'s unfiltered branch) recurses purely
        # in phase space, so there's no `yt`-style overlay to rescue a NaN z0 lag — it
        # must throw at the first step, same as the ambient-data rollout does.
        z0_gap = Matrix{Union{Missing, Float64}}(Matrix(z0_window))
        z0_gap[end, 1] = missing
        sys_z0_gap = DynamicalSystem(dyn, nothing; z0 = RowVecs(z0_gap), filter_phase = false)
        @test_throws "no usable lag remains at time 1" step!(sys_z0_gap)
    end

    @testset "y0 gap: IC warns, rollout throws once exhausted" begin
        Random.seed!(8)
        n_vars, N = 2, 60
        y = randn(N, n_vars)
        dyn = fit_map(
            StateSpaceSet(y), 3, 1; embedding = (;
                reduce_phase = PCAReducer(pratio = 0.95)),
            propagator = (; dt = 1, noise = Homoscedastic(), iterations = 5))

        # dt=1 means Z_buf keeps only the *last* delay-embedded point, so the gap must
        # fall inside the final delay window (the last d*τ raw samples) to contaminate it
        # — an earlier gap ages out before reaching the required window.
        y0_gap = Matrix{Union{Missing, Float64}}(y[(end - 5):end, :])
        y0_gap[end, 1] = missing

        @testset "IC construction warns, not throws" begin
            y0_clean = y[(end - 5):end, :]
            sys_clean = DynamicalSystem(dyn, StateSpaceSet(y0_clean))
            @test sys_clean isa DelayDynamics.DelayDynamicalSystem

            sys_gap = @test_logs (:warn,) match_mode=:any DynamicalSystem(
                dyn, RowVecs(y0_gap))
            @test sys_gap isa DelayDynamics.DelayDynamicalSystem
        end

        @testset "single-lag gap ages into the window -> throws at the right step" begin
            Random.seed!(8)
            # A NaN written into Z_buf here would otherwise persist (it re-enters its own
            # future input via the encoder), so this must throw rather than silently
            # propagate NaN indefinitely.
            sys_gap = DynamicalSystem(dyn, RowVecs(y0_gap))
            @test_throws "no usable lag remains at time 1" step!(sys_gap)

            # A yt override supplying real data at the affected step rescues it — the
            # check runs after the overlay, not before, so a supervised rollout over the
            # same gap must not throw.
            yt = fill(NaN, n_vars, 1)
            yt[:, 1] = randn(n_vars)
            sys_rescued = DynamicalSystem(dyn, RowVecs(y0_gap); yt = ColVecs(yt))
            @test current_time(sys_rescued) == 0
            step!(sys_rescued)
            @test current_time(sys_rescued) == 1
            # the new data point is finite; z still sees the gap in the window
            @test all(isfinite, only(sys_rescued.engine.u).Y_buf[:, end])

            # A partial yt rescue (only some output rows supplied) still throws for the
            # rows left unrescued, naming them — a per-row, not whole-vector, check.
            yt_partial = fill(NaN, n_vars, 1)
            yt_partial[1, 1] = randn()   # only variable 1 rescued; variable 2 still missing
            sys_partial = DynamicalSystem(dyn, RowVecs(y0_gap); yt = ColVecs(yt_partial))
            @test_throws "output row(s) [2]" step!(sys_partial)

            # A non-default aggregator threads through the full rollout the same way,
            # without crashing (see "DeltaMode/JointMode..." above), and still throws on
            # the same gap.
            for agg in (MomentMatching(), Wasserstein())
                prop_agg = DelayDynamics.setproperties(dyn.propagator; aggregator = agg)
                dyn_agg = DelayMap(dyn.embedding, prop_agg, dyn.decoder)
                sys_agg = DynamicalSystem(dyn_agg, RowVecs(y0_gap))
                @test_throws "no usable lag remains at time 1" step!(sys_agg)
            end
        end

        @testset "multi-lag gap -> throws only once every lag is stuck" begin
            # With multiple lags (dt_max - dt_min < delay_window, so the gap is still
            # fully absorbing eventually), the first 2 steps stay informative from the
            # surviving lags and only the 3rd — once every lag's history covers the gap
            # — has none left. A check that only ran at IC construction would miss this.
            dyn_multi = fit_map(
                StateSpaceSet(y), 3, 1; embedding = (;
                    reduce_phase = PCAReducer(pratio = 0.95)),
                propagator = (;
                    dt = [1, 2, 3], noise = Homoscedastic(), iterations = 5))
            sys_multi = DynamicalSystem(dyn_multi, RowVecs(y0_gap))
            step!(sys_multi)
            @test current_time(sys_multi) == 1
            step!(sys_multi)
            @test current_time(sys_multi) == 2
            @test_throws "no usable lag remains at time 3" step!(sys_multi)
        end
    end
end
