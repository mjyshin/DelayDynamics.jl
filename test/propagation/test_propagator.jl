using DelayDynamics
using Distributions
using Random
using Statistics
using Test

@testset "Propagator" begin
    Random.seed!(5)
    P, D, N = 3, 4, 80
    z_sss = StateSpaceSet(randn(N, P))
    y_sss = StateSpaceSet(randn(N, D))
    Δt = [1]
    # Shared fits: Delta propagators with one lag and with two lags
    pd1 = DataDeltaPropagator(z_sss, y_sss; Δt, noise = Homoscedastic(), iterations = 5)
    pd2 = DataDeltaPropagator(
        z_sss, y_sss; Δt = [1, 2], noise = Homoscedastic(), iterations = 5)

    @testset "DataDeltaPropagator — pure indep (default)" begin
        pd = pd1
        @test pd isa DataDeltaPropagator
        @test pd isa AbstractDataPropagator
        @test pd.vars_propagated == collect(1:D)
        @test isempty(pd.vars_correlated)
        @test pd.vars_independent == collect(1:D)

        Z_past = randn(P, length(Δt))
        Y_past = randn(D, length(Δt))
        fp = pd(ColVecs(Z_past))
        @test fp isa FiniteDataPropagator
        out = rand(fp, ColVecs(Y_past))
        @test length(out) == 1
        @test dimension(out) == D
        @test all(isfinite, out[1])

        # var includes aleatoric + epistemic (positive)
        σ² = var(fp)
        @test all(Matrix(σ²) .> 0)
    end

    @testset "P=1 scalar propagator (SO GP P=1 dispatch)" begin
        # D=1 output var collapses vars_independent's group fit to a bare SOGaussianProcess
        # (HeteroscedasticGPs/multi/fit.jl's size(Y_mat,1)==1 fallback), and P=1 phase
        # dim makes that GP's indim==1 — the exact combination that used to trip the
        # SOHomoscedasticGP{T,1} shadow dispatch (gp(vector) returning a raw FiniteGP
        # instead of a Normal) and crash with a Vector{Float64}→Float64 convert error.
        P1, D1, N1 = 1, 1, 80
        z1_sss = StateSpaceSet(randn(N1, P1))
        y1_sss = StateSpaceSet(randn(N1, D1))
        Δt1 = [1]

        pd_s = DataDeltaPropagator(
            z1_sss, y1_sss; Δt = Δt1, noise = Homoscedastic(), iterations = 5)
        @test isempty(pd_s.vars_correlated)
        @test pd_s.vars_independent == [1]

        Z1_past = randn(P1, length(Δt1))
        Y1_past = randn(D1, length(Δt1))
        fp1 = pd_s(ColVecs(Z1_past))
        out = rand(fp1, ColVecs(Y1_past))
        @test length(out) == 1
        @test dimension(out) == D1
        @test all(isfinite, out[1])

        μ, σ² = mean_and_var(fp1, ColVecs(Y1_past))
        @test all(isfinite, Matrix(μ))
        @test all(Matrix(σ²) .> 0)
    end

    @testset "DataValuePropagator — pure indep" begin
        pv = DataValuePropagator(z_sss, y_sss; Δt, noise = Homoscedastic(), iterations = 5)
        @test pv isa DataValuePropagator
        @test pv isa AbstractDataPropagator
        @test isempty(pv.vars_correlated)

        fp = pv(ColVecs(randn(P, length(Δt))))
        out = rand(fp)
        @test length(out) == 1
        @test dimension(out) == D
        @test all(isfinite, out[1])

        μ, σ² = mean_and_var(fp)
        @test all(isfinite, Matrix(μ))
        @test all(Matrix(σ²) .> 0)
    end

    # "DataDeltaPropagator — corr=ResidualCopula()" (types/shapes/finiteness) lives in
    # test_propagator_correlate.jl's "JointDataPropagator corr=ResidualCopula() — types and shapes".

    @testset "DataDeltaPropagator — mixed indep+PCA" begin
        corr_sel = [1, 2]
        pd_mix = DataDeltaPropagator(
            z_sss, y_sss; Δt, correlate = corr_sel => ResidualPCA(),
            noise = Homoscedastic(), iterations = 5
        )
        @test pd_mix isa DataDeltaPropagator
        @test pd_mix.vars_correlated == corr_sel
        @test pd_mix.vars_independent == setdiff(collect(1:D), corr_sel)
        @test pd_mix.vars_propagated == collect(1:D)

        fp = pd_mix(ColVecs(randn(P, length(Δt))))
        out = rand(fp, ColVecs(randn(D, length(Δt))))
        @test length(out) == 1
        @test dimension(out) == D
        @test all(isfinite, out[1])
    end

    @testset "correlate degenerate and invalid rows" begin
        # Explicit correlate rows must be ≥2 outputs of the model
        corr_kw = (; Δt, noise = Homoscedastic(), iterations = 5)
        @test_throws "at least 2 rows" DataDeltaPropagator(
            z_sss, y_sss; correlate = [2] => ResidualPCA(), corr_kw...)
        @test_throws "not among the data propagator rows" DataDeltaPropagator(
            z_sss, y_sss; correlate = [99] => ResidualPCA(), corr_kw...)
        @test_throws "not a `Bool`" DataDeltaPropagator(z_sss, y_sss; correlate = true, corr_kw...)

        # A spec over a single-output model falls back to independent
        pd_v3 = DataDeltaPropagator(
            z_sss, y_sss; Δt, propagate = [3], correlate = ResidualCopula(),
            noise = Homoscedastic(), iterations = 5)
        @test isempty(pd_v3.vars_correlated)
        @test pd_v3.vars_independent == [3]

        # rows alone couple with ResidualCopula()
        pd_rows = DataDeltaPropagator(z_sss, y_sss; correlate = [1, 2], corr_kw...)
        @test pd_rows.vars_correlated == [1, 2]

        # Two corr entries are kept: see "DataDeltaPropagator — mixed indep+PCA"
    end

    @testset "JointDataPropagator" begin
        jp = JointDataPropagator(z_sss, y_sss; Δt, noise = Homoscedastic(), iterations = 5)
        @test jp isa JointDataPropagator
        @test jp isa AbstractDataPropagator
        @test jp.vars_propagated == collect(1:D)

        fp_j = jp(ColVecs(randn(P, length(Δt))))
        Y_past = randn(D, length(Δt))
        out = rand(fp_j, ColVecs(Y_past))
        @test length(out) == 1
        @test dimension(out) == D
        @test all(isfinite, out[1])

        μ = mean(fp_j, ColVecs(Y_past))
        @test all(isfinite, Matrix(μ))
    end

    @testset "Propagator dispatcher" begin
        p_delta = Propagator(
            z_sss, y_sss; prop_mode = DeltaMode(), noise = Homoscedastic(), iterations = 5)
        @test p_delta isa DataDeltaPropagator

        p_value = Propagator(
            z_sss, y_sss; prop_mode = ValueMode(), noise = Homoscedastic(), iterations = 5)
        @test p_value isa DataValuePropagator

        p_joint = Propagator(
            z_sss, y_sss; prop_mode = JointMode(), noise = Homoscedastic(), iterations = 5)
        @test p_joint isa JointDataPropagator

        p_corr = Propagator(
            z_sss, y_sss; correlate = ResidualCopula(), noise = Homoscedastic(), iterations = 5)
        @test p_corr isa JointDataPropagator
        @test isempty(p_corr.delta.vars_independent)
    end

    @testset "extend_phase=true — standalone (z, y), no Embedding" begin
        p_delta = Propagator(z_sss, y_sss; prop_mode = DeltaMode(),
            extend_phase = true, noise = Homoscedastic(), iterations = 5)
        @test p_delta isa ExtendedDataDeltaPropagator
        @test size(p_delta) == (P + D, D, 1)

        p_value = Propagator(z_sss, y_sss; prop_mode = ValueMode(),
            extend_phase = true, noise = Homoscedastic(), iterations = 5)
        @test p_value isa ExtendedDataValuePropagator

        p_joint = Propagator(z_sss, y_sss; prop_mode = JointMode(),
            extend_phase = true, noise = Homoscedastic(), iterations = 5)
        @test p_joint isa JointExtendedDataPropagator
        # delta/value share exactly the same fitted input transform
        @test p_joint.delta.std_extend === p_joint.value.std_extend

        p_conv = JointExtendedDataPropagator(z_sss, y_sss; noise = Homoscedastic(), iterations = 5)
        @test p_conv isa JointExtendedDataPropagator

        # rows extend with exactly those rows; an empty selection is an error
        p_rows = Propagator(z_sss, y_sss; prop_mode = DeltaMode(),
            extend_phase = [3, 1], noise = Homoscedastic(), iterations = 5)
        @test p_rows.vars_extended == [1, 3]
        @test size(p_rows) == (P + 2, D, 1)
        @test_throws "use extend_phase = false" Propagator(z_sss, y_sss; extend_phase = Int[])
        @test Propagator(z_sss, y_sss; prop_mode = DeltaMode(), extend_phase = nothing,
            noise = Homoscedastic(), iterations = 5) isa DataDeltaPropagator

        # rollout-shaped call: Z_ext = vcat(std(y), z), sized Pe = P + D
        Pe = P + D
        Z_ext_past = randn(Pe, length(Δt))
        Y_past = randn(D, length(Δt))
        fp = p_joint(ColVecs(Z_ext_past))
        out = rand(fp, ColVecs(Y_past))
        @test length(out) == 1
        @test dimension(out) == D
        @test all(isfinite, out[1])
    end

    @testset "extend_phase=true — input standardization is fit fresh on y, not on emb" begin
        emb = Embedding(
            y_sss, 2, 1; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))
        z = emb.z
        n = length(z)
        Yt = StateSpaceSet(Matrix(y_sss)[(end - n + 1):end, :])

        p_standalone = Propagator(
            z, Yt; prop_mode = DeltaMode(), extend_phase = true,
            noise = Homoscedastic(), iterations = 5)
        p_wrapped = Propagator(
            emb, Yt; prop_mode = DeltaMode(), extend_phase = true,
            noise = Homoscedastic(), iterations = 5)

        std_s = DelayDynamics._input_std(p_standalone)
        std_w = DelayDynamics._input_std(p_wrapped)
        @test std_s.mean == std_w.mean
        @test std_s.scale == std_w.scale
        # ... and not merely equal by coincidence: it must differ from emb's own std_data
        # (fit on the full, unaligned/untruncated y) whenever alignment actually truncated.
        @test std_s.mean != emb.encoder.std_data.mean || length(z) == N

        # Fully-reduced embedding: exact backward-compatible behavior
        @test DelayDynamics._vars_reduced(emb.encoder) == collect(1:D)
        @test DelayDynamics._vars_extended(p_wrapped) == collect(1:D)
        @test size(p_wrapped)[1] == D + outdim(emb.encoder)
    end

    @testset "extend_phase=true — partial variable reduction (no duplication)" begin
        # Regression test for: a variable never touched by reducer_delay/reducer_phase used
        # to get prepended a second time (once via its raw passthrough presence inside
        # emb.z, once via the unconditionally-prepended Y_std block).
        Random.seed!(12)
        n_vars3, N3 = 5, 60
        y3 = randn(N3, n_vars3)
        d3 = 4

        # Same fixture shape as test_encoder.jl's "vars_delayed proper subset": vars 1 and 3
        # are PCA-reduced (1 dim each), var 2 stays as d3 raw rows (delayed, unreduced),
        # vars 4/5 are never delayed at all (1 raw row each) — unreduced = [2,4,5].
        emb_partial = Embedding(StateSpaceSet(y3), d3, 1;
            delay = 1:3, reduce_delay = [1, 3] =>
                PCAReducer(n_components = 1, min_components = 1),
            reduce_phase = nothing)

        @testset "_vars_unreduced / _vars_reduced — reduce_delay partial subset" begin
            enc = emb_partial.encoder
            @test DelayDynamics._vars_unreduced(enc) == [2, 4, 5]
            @test DelayDynamics._vars_reduced(enc) == [1, 3]
        end

        @testset "_vars_unreduced / _vars_reduced — reduce_phase pos_passthrough subset" begin
            # No reducer_delay at all; reducer_phase only pools vars 1 and 3 — var 2 (in
            # delay but unreduced) and vars 4/5 (never delayed) fall to pos_passthrough.
            emb_phase = Embedding(StateSpaceSet(y3), d3, 1;
                delay = 1:3, reduce_delay = nothing, reduce_phase = [1, 3] =>
                    PCAReducer(pratio = 0.5))
            enc = emb_phase.encoder
            @test DelayDynamics._vars_unreduced(enc) == [2, 4, 5]
            @test DelayDynamics._vars_reduced(enc) == [1, 3]
        end

        n3 = length(emb_partial.z)
        Yt3 = StateSpaceSet(Matrix(y3)[(end - n3 + 1):end, :])

        @testset "Propagator(emb, y; extend_phase=true) prepends only the reduced subset" begin
            prop = Propagator(emb_partial, Yt3; prop_mode = JointMode(),
                extend_phase = true, noise = Homoscedastic(), iterations = 5)
            @test prop isa JointExtendedDataPropagator
            @test DelayDynamics._vars_extended(prop) == [1, 3]
            @test size(prop)[1] == 2 + outdim(emb_partial.encoder)
            # Not duplicated: strictly less than the old (buggy) dim_data + outdim total.
            @test size(prop)[1] < n_vars3 + outdim(emb_partial.encoder)
        end

        @testset "extend_phase=true + unrelated propagate= (output selection) don't interfere" begin
            prop = Propagator(emb_partial, Yt3; prop_mode = DeltaMode(),
                extend_phase = true, propagate = [2, 4], noise = Homoscedastic(), iterations = 5)
            @test DelayDynamics._vars_extended(prop) == [1, 3]
            @test prop.vars_propagated == [2, 4]
        end

        @testset "fully-unreduced embedding — extend_phase=true downgrades to a plain propagator" begin
            emb_raw = Embedding(StateSpaceSet(y3), d3, 1;
                delay = nothing, reduce_delay = nothing, reduce_phase = nothing)
            @test DelayDynamics._vars_reduced(emb_raw.encoder) == Int[]

            n_raw = length(emb_raw.z)
            Yt_raw = StateSpaceSet(Matrix(y3)[(end - n_raw + 1):end, :])

            prop = @test_logs (:warn, r"extend_phase=true has no effect") match_mode=:any Propagator(
                emb_raw, Yt_raw; prop_mode = JointMode(), extend_phase = true,
                noise = Homoscedastic(), iterations = 5)
            @test prop isa JointDataPropagator
            @test !(prop isa Union{
                ExtendedDataDeltaPropagator, ExtendedDataValuePropagator,
                JointExtendedDataPropagator})
            @test DelayDynamics._vars_extended(prop) === nothing
            @test size(prop)[1] == outdim(emb_raw.encoder)

            dyn = Dynamics(emb_raw, prop)
            @test dyn isa DataDynamics
            @test !(dyn isa ExtendedDataDynamics)
        end

        @testset "constructor-level invariant: Extended*Propagator rejects empty vars_extended" begin
            std, _ = DelayDynamics._fit_std(Matrix(y_sss)')
            @test_throws ArgumentError ExtendedDataDeltaPropagator(pd1, std, Int[])
        end

        @testset "fail-fast guard: _extended_data_propagator rejects empty vars_extended before fitting" begin
            @test_throws ArgumentError DelayDynamics._extended_data_propagator(
                z_sss, y_sss; prop_mode = JointMode(), vars_extended = Int[],
                noise = Homoscedastic(), iterations = 5)
        end
    end

    @testset "Variable selection" begin
        pd = DataDeltaPropagator(
            z_sss, y_sss; Δt, propagate = [1, 3], noise = Homoscedastic(), iterations = 5)
        @test pd.vars_propagated == [1, 3]

        fp = pd(ColVecs(randn(P, length(Δt))))
        # Y must have enough rows to cover max(prop.vars_propagated)=3; use full D=4 here
        out = rand(fp, ColVecs(randn(D, length(Δt))); idxs = 1)
        @test length(out) == 1
        @test dimension(out) == 1

        @test_throws "propagate must be a subset of the rows of y, got [5]" DataDeltaPropagator(
            z_sss, y_sss; Δt, propagate = 5, noise = Homoscedastic(), iterations = 5)
        @test_throws "extend_phase must be a subset of the rows of y, got [9]" Propagator(
            z_sss, y_sss; extend_phase = 9, noise = Homoscedastic(), iterations = 5)
    end

    @testset "PhaseDeltaPropagator — pure indep" begin
        pp = PhaseDeltaPropagator(z_sss; Δt, noise = Homoscedastic(), iterations = 5)
        @test pp isa PhaseDeltaPropagator
        @test pp isa AbstractPhasePropagator
        @test isempty(pp.vars_correlated)
        @test pp.vars_independent == collect(1:P)

        fp_p = pp(ColVecs(randn(P, length(Δt))))
        z_new = rand(fp_p)
        @test length(z_new) == 1
        @test dimension(z_new) == P
        @test all(isfinite, z_new[1])
    end

    # "PhaseValuePropagator — corr=ResidualCopula()" lives in test_propagator_correlate.jl's
    # "JointPhasePropagator corr=ResidualCopula()".

    @testset "JointPhasePropagator" begin
        jp = JointPhasePropagator(z_sss; Δt, noise = Homoscedastic(), iterations = 5)
        @test jp isa JointPhasePropagator
        @test jp isa AbstractPhasePropagator

        fp_p = jp(ColVecs(randn(P, length(Δt))))
        z_new = rand(fp_p)
        @test length(z_new) == 1
        @test dimension(z_new) == P
        @test all(isfinite, z_new[1])
    end

    @testset "Propagator phase dispatcher" begin
        pp = Propagator(z_sss; prop_mode = DeltaMode(), noise = Homoscedastic(), iterations = 5)
        @test pp isa PhaseDeltaPropagator

        pp_corr = Propagator(z_sss; correlate = ResidualCopula(), noise = Homoscedastic(), iterations = 5)
        @test pp_corr isa JointPhasePropagator
        @test isempty(pp_corr.delta.vars_independent)
    end

    @testset "mean_and_var — multiple lags" begin
        pd = DataValuePropagator(
            z_sss, y_sss; Δt = [1, 2], noise = Homoscedastic(), iterations = 5)
        fp = pd(randn(P, 2))
        μ, σ² = mean_and_var(fp)
        @test size(Matrix(μ)) == (1, D)
        @test size(Matrix(σ²)) == (1, D)
        @test all(Matrix(σ²) .> 0)
    end

    @testset "Aggregator dispatch" begin
        Δt2 = [1, 2]

        fp = pd2(ColVecs(randn(P, length(Δt2))))
        Y_past = ColVecs(randn(D, length(Δt2)))
        out_mix = rand(fp, Y_past; aggregator = Mixture())
        out_mm = rand(fp, Y_past; aggregator = MomentMatching())
        out_wb = rand(fp, Y_past; aggregator = Wasserstein())
        @test all(isfinite, out_mix[1])
        @test all(isfinite, out_mm[1])
        @test all(isfinite, out_wb[1])
        @test_throws TypeError rand(fp, Y_past; aggregator = :mixture)
        @test_throws TypeError rand(fp, Y_past; aggregator = mean)

        jp = JointDataPropagator(
            z_sss, y_sss; Δt = Δt2, noise = Homoscedastic(), iterations = 5)
        fp_j = jp(ColVecs(randn(P, length(Δt2))))
        out_j_mix = rand(fp_j, Y_past; aggregator = Mixture())
        out_j_mm = rand(fp_j, Y_past; aggregator = MomentMatching())
        out_j_wb = rand(fp_j, Y_past; aggregator = Wasserstein())
        @test all(isfinite, out_j_mix[1])
        @test all(isfinite, out_j_mm[1])
        @test all(isfinite, out_j_wb[1])

        pp = PhaseDeltaPropagator(z_sss; Δt = Δt2, noise = Homoscedastic(), iterations = 5)
        fp_p = pp(ColVecs(randn(P, length(Δt2))))
        z_mix = rand(fp_p; aggregator = Mixture())
        z_mm = rand(fp_p; aggregator = MomentMatching())
        z_wb = rand(fp_p; aggregator = Wasserstein())
        @test all(isfinite, z_mix[1])
        @test all(isfinite, z_mm[1])
        @test all(isfinite, z_wb[1])

        jpp = JointPhasePropagator(z_sss; Δt = Δt2, noise = Homoscedastic(), iterations = 5)
        fp_jp = jpp(ColVecs(randn(P, length(Δt2))))
        zj_mix = rand(fp_jp; aggregator = Mixture())
        zj_mm = rand(fp_jp; aggregator = MomentMatching())
        zj_wb = rand(fp_jp; aggregator = Wasserstein())
        @test all(isfinite, zj_mix[1])
        @test all(isfinite, zj_mm[1])
        @test all(isfinite, zj_wb[1])
    end

    @testset "Wasserstein barycenter closed-form" begin
        𝒩 = [Normal(0.0, 1.0), Normal(2.0, 3.0), Normal(-1.0, 2.0)]
        wb = DelayDynamics._wasserstein_barycenter_gaussian(𝒩)
        mm = DelayDynamics._moment_matched_gaussian(𝒩)

        @test mean(wb) ≈ mean(mean.(𝒩))
        @test mean(wb) ≈ mean(mm)  # means coincide across aggregators
        @test std(wb) ≈ mean(std.(𝒩))
        @test !isapprox(std(wb), std(mm))  # variances differ when component σᵢ differ

        # when components are literally identical, WB and MM both reduce to that Normal
        # (MM's variance formula only matches WB's when both μᵢ and σᵢ have zero spread —
        # equal σᵢ alone isn't enough, since MM also picks up var(μᵢ))
        𝒩_identical = [Normal(3.0, 2.0), Normal(3.0, 2.0)]
        wb_identical = DelayDynamics._wasserstein_barycenter_gaussian(𝒩_identical)
        mm_identical = DelayDynamics._moment_matched_gaussian(𝒩_identical)
        @test std(wb_identical) ≈ std(mm_identical) ≈ 2.0
    end

    @testset "constructor validation" begin
        # Propagator(z, y; ...) always derives a disjoint vars_independent/vars_correlated and a
        # sorted/deduped Δt internally, so these invariants can only be violated by calling
        # the 5-arg positional constructor directly — still worth guarding since it's
        # public API. (The vars/D consistency check is not independently reachable this
        # way: vars is always re-derived as sort(union(vars_independent, vars_correlated)) before it
        # gets there, so it can never be unsorted/mismatched at that point.)
        pd_c1 = DataDeltaPropagator(
            z_sss, y_sss; Δt = [1], correlate = ResidualCopula(),
            noise = Homoscedastic(), iterations = 5)
        gi1, gc1 = pd1.gps_independent, pd_c1.gps_correlated   # length-1 (K=1)
        gi2 = pd2.gps_independent                        # length-2 (K=2)

        @test_throws ArgumentError DataDeltaPropagator(nothing, nothing, Int[], Int[], [1])
        @test_throws ArgumentError DataDeltaPropagator(
            gi1, gc1, [1, 2], [2, 3, 4], [1])              # vars_independent/vars_correlated overlap
        @test_throws DimensionMismatch DataDeltaPropagator(
            gi1, nothing, collect(1:D), Int[], [1, 2])     # K=2 but only 1 gps_independent
        @test_throws ArgumentError DataDeltaPropagator(
            gi2, nothing, collect(1:D), Int[], [2, 1])     # unsorted Δt
        @test_throws ArgumentError DataDeltaPropagator(
            gi2, nothing, collect(1:D), Int[], [1, 1])     # duplicate Δt
    end

    @testset "var()/mean_and_var() aggregator consistency" begin
        Δt2 = [1, 2]
        fp = pd2(ColVecs(randn(P, length(Δt2))))
        Y_past = ColVecs(randn(D, length(Δt2)))

        σ²_gm = var(fp; aggregator = Mixture())
        σ²_mm = var(fp; aggregator = MomentMatching())
        σ²_wb = var(fp; aggregator = Wasserstein())
        @test Matrix(σ²_gm) ≈ Matrix(σ²_mm)  # Mixture ≡ MomentMatching (exact identity)
        @test !isapprox(Matrix(σ²_wb), Matrix(σ²_mm))

        μ_wb, σ²_wb_2 = mean_and_var(fp, Y_past; aggregator = Wasserstein())
        @test Matrix(μ_wb) ≈ Matrix(mean(fp, Y_past))  # mean is aggregator-invariant
        @test Matrix(σ²_wb_2) ≈ Matrix(σ²_wb)
    end
end
