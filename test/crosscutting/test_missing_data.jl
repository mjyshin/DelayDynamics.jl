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

        # Decoder derives its NaN mask from a row subset of Yt but applies it to the full
        # Yt, so it can't call _drop_nan_pairs directly — confirm it still gets the same
        # zero-survivors guard via the shared _finite_pair_mask.
        @test_throws ArgumentError Decoder(StateSpaceSet(permutedims(z_allnan)), ysss)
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
