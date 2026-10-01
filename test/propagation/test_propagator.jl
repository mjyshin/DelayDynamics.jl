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

    @testset "DataDeltaPropagator — pure indep (default)" begin
        pd = DataDeltaPropagator(z_sss, y_sss; Δt, noise = Homoscedastic())
        @test pd isa DataDeltaPropagator
        @test pd isa AbstractDataPropagator
        @test pd.vars == collect(1:D)
        @test isempty(pd.vars_corr)
        @test pd.vars_indep == collect(1:D)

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
        # D=1 output var collapses vars_indep's group fit to a bare SOGaussianProcess
        # (HeteroscedasticGPs/multi/fit.jl's size(Y_mat,1)==1 fallback), and P=1 phase
        # dim makes that GP's indim==1 — the exact combination that used to trip the
        # SOHomoscedasticGP{T,1} shadow dispatch (gp(vector) returning a raw FiniteGP
        # instead of a Normal) and crash with a Vector{Float64}→Float64 convert error.
        P1, D1, N1 = 1, 1, 80
        z1_sss = StateSpaceSet(randn(N1, P1))
        y1_sss = StateSpaceSet(randn(N1, D1))
        Δt1 = [1]

        pd1 = DataDeltaPropagator(z1_sss, y1_sss; Δt = Δt1, noise = Homoscedastic())
        @test isempty(pd1.vars_corr)
        @test pd1.vars_indep == [1]

        Z1_past = randn(P1, length(Δt1))
        Y1_past = randn(D1, length(Δt1))
        fp1 = pd1(ColVecs(Z1_past))
        out = rand(fp1, ColVecs(Y1_past))
        @test length(out) == 1
        @test dimension(out) == D1
        @test all(isfinite, out[1])

        μ, σ² = mean_and_var(fp1, ColVecs(Y1_past))
        @test all(isfinite, Matrix(μ))
        @test all(Matrix(σ²) .> 0)
    end

    @testset "DataValuePropagator — pure indep" begin
        pv = DataValuePropagator(z_sss, y_sss; Δt, noise = Homoscedastic())
        @test pv isa DataValuePropagator
        @test pv isa AbstractDataPropagator
        @test isempty(pv.vars_corr)

        fp = pv(ColVecs(randn(P, length(Δt))))
        out = rand(fp)
        @test length(out) == 1
        @test dimension(out) == D
        @test all(isfinite, out[1])

        μ, σ² = mean_and_var(fp)
        @test all(isfinite, Matrix(μ))
        @test all(Matrix(σ²) .> 0)
    end

    # "DataDeltaPropagator — pure PCA" (corr=true, types/shapes/finiteness) lives in
    # test_pca_propagator.jl's "DataDeltaPropagator corr=true — types and shapes" instead,
    # which covers the same construction more thoroughly (also checks PCA residual dims).

    @testset "DataDeltaPropagator — mixed indep+PCA" begin
        corr_sel = [1, 2]
        pd_mix = DataDeltaPropagator(
            z_sss, y_sss; Δt, corr = ResidualPCA(), vars_corr = corr_sel, noise = Homoscedastic()
        )
        @test pd_mix isa DataDeltaPropagator
        @test pd_mix.vars_corr == corr_sel
        @test pd_mix.vars_indep == setdiff(collect(1:D), corr_sel)
        @test pd_mix.vars == collect(1:D)

        fp = pd_mix(ColVecs(randn(P, length(Δt))))
        out = rand(fp, ColVecs(randn(D, length(Δt))))
        @test length(out) == 1
        @test dimension(out) == D
        @test all(isfinite, out[1])
    end

    @testset "corr degenerate fallback" begin
        # Single vars_corr entry → PCA on 1 output is trivial; falls back to all-indep
        pd = DataDeltaPropagator(
            z_sss, y_sss; Δt, corr = ResidualPCA(), vars_corr = [2], noise = Homoscedastic())
        @test isempty(pd.vars_corr)
        @test pd.vars_indep == collect(1:D)

        # corr=true with only 1 selected var → falls back
        pd2 = DataDeltaPropagator(
            z_sss, y_sss; Δt, vars = [3], corr = true, noise = Homoscedastic())
        @test isempty(pd2.vars_corr)
        @test pd2.vars_indep == [3]

        # corr pointing outside the model → treated as empty → falls back
        pd3 = DataDeltaPropagator(
            z_sss, y_sss; Δt, corr = ResidualPCA(), vars_corr = [99], noise = Homoscedastic())
        @test isempty(pd3.vars_corr)

        # Two corr entries → kept (not degenerate)
        pd4 = DataDeltaPropagator(
            z_sss, y_sss; Δt, corr = ResidualPCA(), vars_corr = [1, 2], noise = Homoscedastic())
        @test pd4.vars_corr == [1, 2]
        @test pd4.vars_indep == [3, 4]
    end

    @testset "JointDataPropagator" begin
        jp = JointDataPropagator(z_sss, y_sss; Δt, noise = Homoscedastic())
        @test jp isa JointDataPropagator
        @test jp isa AbstractDataPropagator
        @test jp.vars == collect(1:D)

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
        p_delta = Propagator(z_sss, y_sss; prop_mode = DeltaMode(), noise = Homoscedastic())
        @test p_delta isa DataDeltaPropagator

        p_value = Propagator(z_sss, y_sss; prop_mode = ValueMode(), noise = Homoscedastic())
        @test p_value isa DataValuePropagator

        p_joint = Propagator(z_sss, y_sss; prop_mode = JointMode(), noise = Homoscedastic())
        @test p_joint isa JointDataPropagator

        p_corr = Propagator(z_sss, y_sss; corr = true, noise = Homoscedastic())
        @test p_corr isa JointDataPropagator
        @test isempty(p_corr.delta.vars_indep)
    end

    @testset "extend_phase=true — standalone (z, y), no Embedding" begin
        p_delta = Propagator(z_sss, y_sss; prop_mode = DeltaMode(),
            extend_phase = true, noise = Homoscedastic())
        @test p_delta isa ExtendedDataDeltaPropagator
        @test size(p_delta) == (P + D, D, 1)

        p_value = Propagator(z_sss, y_sss; prop_mode = ValueMode(),
            extend_phase = true, noise = Homoscedastic())
        @test p_value isa ExtendedDataValuePropagator

        p_joint = Propagator(z_sss, y_sss; prop_mode = JointMode(),
            extend_phase = true, noise = Homoscedastic())
        @test p_joint isa JointExtendedDataPropagator
        # delta/value share exactly the same fitted input transform
        @test p_joint.delta.std === p_joint.value.std

        p_conv = JointExtendedDataPropagator(z_sss, y_sss; noise = Homoscedastic())
        @test p_conv isa JointExtendedDataPropagator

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
            y_sss, 2, 1; reducer_delay = nothing, reducer_phase = PCAReducer(pratio = 0.99))
        z = emb.z
        n = length(z)
        Yt = StateSpaceSet(Matrix(y_sss)[(end - n + 1):end, :])

        p_standalone = Propagator(
            z, Yt; prop_mode = JointMode(), extend_phase = true, noise = Homoscedastic())
        p_wrapped = Propagator(
            emb, Yt; prop_mode = JointMode(), extend_phase = true, noise = Homoscedastic())

        std_s = DelayDynamics._input_std(p_standalone)
        std_w = DelayDynamics._input_std(p_wrapped)
        @test std_s.mean == std_w.mean
        @test std_s.scale == std_w.scale
        # ... and not merely equal by coincidence: it must differ from emb's own std_data
        # (fit on the full, unaligned/untruncated y) whenever alignment actually truncated.
        @test std_s.mean != emb.encoder.std_data.mean || length(z) == N
    end

    @testset "extend_phase=true — partial variable reduction (no duplication)" begin
        # Regression test for: a variable never touched by reducer_delay/reducer_phase used
        # to get prepended a second time (once via its raw passthrough presence inside
        # emb.z, once via the unconditionally-prepended Y_std block).
        Random.seed!(12)
        n_vars3, N3 = 5, 150
        y3 = randn(N3, n_vars3)
        d3 = 4

        # Same fixture shape as test_encoder.jl's "vars_delay proper subset": vars 1 and 3
        # are PCA-reduced (1 dim each), var 2 stays as d3 raw rows (delayed, unreduced),
        # vars 4/5 are never delayed at all (1 raw row each) — unreduced = [2,4,5].
        emb_partial = Embedding(StateSpaceSet(y3), d3, 1;
            delay = 1:3, reducer_delay = PCAReducer(n_components = 1, min_components = 1),
            vars_delay = [1, 3], reducer_phase = nothing)

        @testset "_unreduced_vars / _reduced_vars — reducer_delay partial subset" begin
            enc = emb_partial.encoder
            @test DelayDynamics._unreduced_vars(enc) == [2, 4, 5]
            @test DelayDynamics._reduced_vars(enc) == [1, 3]
        end

        @testset "_unreduced_vars / _reduced_vars — reducer_phase rest_ranges subset" begin
            # No reducer_delay at all; reducer_phase only pools vars 1 and 3 — var 2 (in
            # delay but unreduced) and vars 4/5 (never delayed) fall to rest_ranges.
            emb_phase = Embedding(StateSpaceSet(y3), d3, 1;
                delay = 1:3, reducer_delay = nothing,
                reducer_phase = PCAReducer(pratio = 0.5), vars_phase = [1, 3])
            enc = emb_phase.encoder
            @test DelayDynamics._unreduced_vars(enc) == [2, 4, 5]
            @test DelayDynamics._reduced_vars(enc) == [1, 3]
        end

        n3 = length(emb_partial.z)
        Yt3 = StateSpaceSet(Matrix(y3)[(end - n3 + 1):end, :])

        @testset "Propagator(emb, y; extend_phase=true) prepends only the reduced subset" begin
            prop = Propagator(emb_partial, Yt3; prop_mode = JointMode(),
                extend_phase = true, noise = Homoscedastic())
            @test prop isa JointExtendedDataPropagator
            @test DelayDynamics._vars_extend(prop) == [1, 3]
            @test size(prop)[1] == 2 + outdim(emb_partial.encoder)
            # Not duplicated: strictly less than the old (buggy) dim_data + outdim total.
            @test size(prop)[1] < n_vars3 + outdim(emb_partial.encoder)
        end

        @testset "extend_phase=true + unrelated vars= (output selection) don't interfere" begin
            prop = Propagator(emb_partial, Yt3; prop_mode = JointMode(),
                extend_phase = true, vars = [2, 4], noise = Homoscedastic())
            @test DelayDynamics._vars_extend(prop) == [1, 3]
            @test prop.vars == [2, 4]
        end

        @testset "fully-unreduced embedding — extend_phase=true downgrades to a plain propagator" begin
            emb_raw = Embedding(StateSpaceSet(y3), d3, 1;
                delay = nothing, reducer_delay = nothing, reducer_phase = nothing)
            @test DelayDynamics._reduced_vars(emb_raw.encoder) == Int[]

            n_raw = length(emb_raw.z)
            Yt_raw = StateSpaceSet(Matrix(y3)[(end - n_raw + 1):end, :])

            prop = @test_logs (:warn, r"extend_phase=true has no effect") match_mode=:any Propagator(
                emb_raw, Yt_raw; prop_mode = JointMode(), extend_phase = true,
                noise = Homoscedastic())
            @test prop isa JointDataPropagator
            @test !(prop isa Union{
                ExtendedDataDeltaPropagator, ExtendedDataValuePropagator,
                JointExtendedDataPropagator})
            @test DelayDynamics._vars_extend(prop) === nothing
            @test size(prop)[1] == outdim(emb_raw.encoder)

            dyn = Dynamics(emb_raw, prop)
            @test dyn isa DataDynamics
            @test !(dyn isa ExtendedDataDynamics)
        end

        @testset "fully-reduced embedding — exact backward-compat behavior" begin
            emb_full = Embedding(y_sss, 2, 1;
                reducer_delay = nothing, reducer_phase = PCAReducer(pratio = 0.99))
            @test DelayDynamics._reduced_vars(emb_full.encoder) == collect(1:D)
            n_full = length(emb_full.z)
            Yt_full = StateSpaceSet(Matrix(y_sss)[(end - n_full + 1):end, :])
            prop = Propagator(emb_full, Yt_full; prop_mode = JointMode(),
                extend_phase = true, noise = Homoscedastic())
            @test DelayDynamics._vars_extend(prop) == collect(1:D)
            @test size(prop)[1] == D + outdim(emb_full.encoder)
        end

        @testset "constructor-level invariant: Extended*Propagator rejects empty vars_extend" begin
            raw_prop = DataDeltaPropagator(z_sss, y_sss; Δt, noise = Homoscedastic())
            std, _ = DelayDynamics._fit_std(Matrix(y_sss)')
            @test_throws ArgumentError ExtendedDataDeltaPropagator(raw_prop, std, Int[])
        end

        @testset "fail-fast guard: _extended_data_propagator rejects empty vars_extend before fitting" begin
            @test_throws ArgumentError DelayDynamics._extended_data_propagator(
                z_sss, y_sss; prop_mode = JointMode(), vars_extend = Int[],
                noise = Homoscedastic())
        end
    end

    @testset "Variable selection" begin
        pd = DataDeltaPropagator(z_sss, y_sss; Δt, vars = [1, 3], noise = Homoscedastic())
        @test pd.vars == [1, 3]

        fp = pd(ColVecs(randn(P, length(Δt))))
        # Y must have enough rows to cover max(prop.vars)=3; use full D=4 here
        out = rand(fp, ColVecs(randn(D, length(Δt))); vars = 1)
        @test length(out) == 1
        @test dimension(out) == 1
    end

    @testset "PhaseDeltaPropagator — pure indep" begin
        pp = PhaseDeltaPropagator(z_sss; Δt, noise = Homoscedastic())
        @test pp isa PhaseDeltaPropagator
        @test pp isa AbstractPhasePropagator
        @test isempty(pp.vars_corr)
        @test pp.vars_indep == collect(1:P)

        fp_p = pp(ColVecs(randn(P, length(Δt))))
        z_new = rand(fp_p)
        @test length(z_new) == 1
        @test dimension(z_new) == P
        @test all(isfinite, z_new[1])
    end

    # "PhaseValuePropagator — pure PCA" (corr=true) lives in test_pca_propagator.jl's
    # "PhaseValuePropagator corr=true" instead — same construction, covered there already.

    @testset "JointPhasePropagator" begin
        jp = JointPhasePropagator(z_sss; Δt, noise = Homoscedastic())
        @test jp isa JointPhasePropagator
        @test jp isa AbstractPhasePropagator

        fp_p = jp(ColVecs(randn(P, length(Δt))))
        z_new = rand(fp_p)
        @test length(z_new) == 1
        @test dimension(z_new) == P
        @test all(isfinite, z_new[1])
    end

    @testset "Propagator phase dispatcher" begin
        pp = Propagator(z_sss; prop_mode = DeltaMode(), noise = Homoscedastic())
        @test pp isa PhaseDeltaPropagator

        pp_corr = Propagator(z_sss; corr = true, noise = Homoscedastic())
        @test pp_corr isa JointPhasePropagator
        @test isempty(pp_corr.delta.vars_indep)
    end

    @testset "mean_and_var — multiple lags" begin
        pd = DataValuePropagator(z_sss, y_sss; Δt = [1, 2], noise = Homoscedastic())
        fp = pd(randn(P, 2))
        μ, σ² = mean_and_var(fp)
        @test size(Matrix(μ)) == (1, D)
        @test size(Matrix(σ²)) == (1, D)
        @test all(Matrix(σ²) .> 0)
    end

    @testset "Aggregator dispatch" begin
        Δt2 = [1, 2]

        pd = DataDeltaPropagator(z_sss, y_sss; Δt = Δt2, noise = Homoscedastic())
        fp = pd(ColVecs(randn(P, length(Δt2))))
        Y_past = ColVecs(randn(D, length(Δt2)))
        out_mix = rand(fp, Y_past; aggregator = Mixture())
        out_mm = rand(fp, Y_past; aggregator = MomentMatching())
        out_wb = rand(fp, Y_past; aggregator = Wasserstein())
        @test all(isfinite, out_mix[1])
        @test all(isfinite, out_mm[1])
        @test all(isfinite, out_wb[1])
        @test_throws TypeError rand(fp, Y_past; aggregator = :mixture)
        @test_throws TypeError rand(fp, Y_past; aggregator = mean)

        jp = JointDataPropagator(z_sss, y_sss; Δt = Δt2, noise = Homoscedastic())
        fp_j = jp(ColVecs(randn(P, length(Δt2))))
        out_j_mix = rand(fp_j, Y_past; aggregator = Mixture())
        out_j_mm = rand(fp_j, Y_past; aggregator = MomentMatching())
        out_j_wb = rand(fp_j, Y_past; aggregator = Wasserstein())
        @test all(isfinite, out_j_mix[1])
        @test all(isfinite, out_j_mm[1])
        @test all(isfinite, out_j_wb[1])

        pp = PhaseDeltaPropagator(z_sss; Δt = Δt2, noise = Homoscedastic())
        fp_p = pp(ColVecs(randn(P, length(Δt2))))
        z_mix = rand(fp_p; aggregator = Mixture())
        z_mm = rand(fp_p; aggregator = MomentMatching())
        z_wb = rand(fp_p; aggregator = Wasserstein())
        @test all(isfinite, z_mix[1])
        @test all(isfinite, z_mm[1])
        @test all(isfinite, z_wb[1])

        jpp = JointPhasePropagator(z_sss; Δt = Δt2, noise = Homoscedastic())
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
        # Propagator(z, y; ...) always derives a disjoint vars_indep/vars_corr and a
        # sorted/deduped Δt internally, so these invariants can only be violated by calling
        # the 5-arg positional constructor directly — still worth guarding since it's
        # public API. (The vars/D consistency check is not independently reachable this
        # way: vars is always re-derived as sort(union(vars_indep, vars_corr)) before it
        # gets there, so it can never be unsorted/mismatched at that point.)
        pd_i1 = DataDeltaPropagator(z_sss, y_sss; Δt = [1], noise = Homoscedastic())
        pd_c1 = DataDeltaPropagator(
            z_sss, y_sss; Δt = [1], corr = true, noise = Homoscedastic())
        pd_i2 = DataDeltaPropagator(z_sss, y_sss; Δt = [1, 2], noise = Homoscedastic())
        gi1, gc1 = pd_i1.gps_indep, pd_c1.gps_corr   # length-1 (K=1)
        gi2 = pd_i2.gps_indep                        # length-2 (K=2)

        @test_throws ArgumentError DataDeltaPropagator(nothing, nothing, Int[], Int[], [1])
        @test_throws ArgumentError DataDeltaPropagator(
            gi1, gc1, [1, 2], [2, 3, 4], [1])              # vars_indep/vars_corr overlap
        @test_throws DimensionMismatch DataDeltaPropagator(
            gi1, nothing, collect(1:D), Int[], [1, 2])     # K=2 but only 1 gps_indep
        @test_throws ArgumentError DataDeltaPropagator(
            gi2, nothing, collect(1:D), Int[], [2, 1])     # unsorted Δt
        @test_throws ArgumentError DataDeltaPropagator(
            gi2, nothing, collect(1:D), Int[], [1, 1])     # duplicate Δt
    end

    @testset "var()/mean_and_var() aggregator consistency" begin
        Δt2 = [1, 2]
        pd = DataDeltaPropagator(z_sss, y_sss; Δt = Δt2, noise = Homoscedastic())
        fp = pd(ColVecs(randn(P, length(Δt2))))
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
