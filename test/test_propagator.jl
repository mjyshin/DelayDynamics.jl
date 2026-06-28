using DelayDynamics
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
        pd = DataDeltaPropagator(z_sss, y_sss; Δt, method = :homoscedastic)
        @test pd isa DataDeltaPropagator
        @test pd isa AbstractDataPropagator
        @test pd.vars == collect(1:D)
        @test isempty(pd.vars_pca)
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

    @testset "DataValuePropagator — pure indep" begin
        pv = DataValuePropagator(z_sss, y_sss; Δt, method = :homoscedastic)
        @test pv isa DataValuePropagator
        @test pv isa AbstractDataPropagator
        @test isempty(pv.vars_pca)

        fp = pv(ColVecs(randn(P, length(Δt))))
        out = rand(fp)
        @test length(out) == 1
        @test dimension(out) == D
        @test all(isfinite, out[1])

        μ, σ² = mean_and_var(fp)
        @test all(isfinite, Matrix(μ))
        @test all(Matrix(σ²) .> 0)
    end

    @testset "DataDeltaPropagator — pure PCA" begin
        pd_pca = DataDeltaPropagator(z_sss, y_sss; Δt, vars_pca = true, method = :homoscedastic)
        @test pd_pca isa DataDeltaPropagator
        @test isempty(pd_pca.vars_indep)
        @test pd_pca.vars_pca == collect(1:D)

        fp = pd_pca(ColVecs(randn(P, length(Δt))))
        Y_past = randn(D, length(Δt))
        out = rand(fp, ColVecs(Y_past))
        @test length(out) == 1
        @test dimension(out) == D
        @test all(isfinite, out[1])

        # moment aggregator: var must be non-zero (aleatoric + epistemic)
        σ² = var(fp)
        @test all(Matrix(σ²) .> 0)

        # mean and var (moment-matched): both should be finite and var > 0
        μ_m, σ²_m = mean_and_var(fp, ColVecs(Y_past))
        @test all(isfinite, Matrix(μ_m))
        @test all(Matrix(σ²_m) .> 0)
    end

    @testset "DataDeltaPropagator — mixed indep+PCA" begin
        vars_pca_sel = [1, 2]
        pd_mix = DataDeltaPropagator(
            z_sss, y_sss; Δt, vars_pca = vars_pca_sel, method = :homoscedastic,
        )
        @test pd_mix isa DataDeltaPropagator
        @test pd_mix.vars_pca == vars_pca_sel
        @test pd_mix.vars_indep == setdiff(collect(1:D), vars_pca_sel)
        @test pd_mix.vars == collect(1:D)

        fp = pd_mix(ColVecs(randn(P, length(Δt))))
        out = rand(fp, ColVecs(randn(D, length(Δt))))
        @test length(out) == 1
        @test dimension(out) == D
        @test all(isfinite, out[1])
    end

    @testset "vars_pca degenerate fallback" begin
        # Single vars_pca entry → PCA on 1 output is trivial; falls back to all-indep
        pd = DataDeltaPropagator(z_sss, y_sss; Δt, vars_pca = [2], method = :homoscedastic)
        @test isempty(pd.vars_pca)
        @test pd.vars_indep == collect(1:D)

        # vars_pca=true with only 1 selected var → falls back
        pd2 = DataDeltaPropagator(z_sss, y_sss; Δt, vars = [3], vars_pca = true, method = :homoscedastic)
        @test isempty(pd2.vars_pca)
        @test pd2.vars_indep == [3]

        # vars_pca pointing outside the model → treated as empty → falls back
        pd3 = DataDeltaPropagator(z_sss, y_sss; Δt, vars_pca = [99], method = :homoscedastic)
        @test isempty(pd3.vars_pca)

        # Two vars_pca entries → kept (not degenerate)
        pd4 = DataDeltaPropagator(z_sss, y_sss; Δt, vars_pca = [1, 2], method = :homoscedastic)
        @test pd4.vars_pca == [1, 2]
        @test pd4.vars_indep == [3, 4]
    end

    @testset "JointDataPropagator" begin
        jp = JointDataPropagator(z_sss, y_sss; Δt, method = :homoscedastic)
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
        p_delta = Propagator(z_sss, y_sss; prop_mode = :delta, method = :homoscedastic)
        @test p_delta isa DataDeltaPropagator

        p_value = Propagator(z_sss, y_sss; prop_mode = :value, method = :homoscedastic)
        @test p_value isa DataValuePropagator

        p_joint = Propagator(z_sss, y_sss; prop_mode = :joint, method = :homoscedastic)
        @test p_joint isa JointDataPropagator

        p_pca = Propagator(z_sss, y_sss; vars_pca = true, method = :homoscedastic)
        @test p_pca isa JointDataPropagator
        @test isempty(p_pca.delta.vars_indep)
    end

    @testset "Variable selection" begin
        pd = DataDeltaPropagator(z_sss, y_sss; Δt, vars = [1, 3], method = :homoscedastic)
        @test pd.vars == [1, 3]

        fp = pd(ColVecs(randn(P, length(Δt))))
        # Y must have enough rows to cover max(prop.vars)=3; use full D=4 here
        out = rand(fp, ColVecs(randn(D, length(Δt))); vars = 1)
        @test length(out) == 1
        @test dimension(out) == 1
    end

    @testset "PhaseDeltaPropagator — pure indep" begin
        pp = PhaseDeltaPropagator(z_sss; Δt, method = :homoscedastic)
        @test pp isa PhaseDeltaPropagator
        @test pp isa AbstractPhasePropagator
        @test isempty(pp.vars_pca)
        @test pp.vars_indep == collect(1:P)

        fp_p = pp(ColVecs(randn(P, length(Δt))))
        z_new = rand(fp_p)
        @test length(z_new) == 1
        @test dimension(z_new) == P
        @test all(isfinite, z_new[1])
    end

    @testset "PhaseValuePropagator — pure PCA" begin
        pp = PhaseValuePropagator(z_sss; Δt, vars_pca = true, method = :homoscedastic)
        @test pp isa PhaseValuePropagator
        @test isempty(pp.vars_indep)
        @test pp.vars_pca == collect(1:P)

        fp_p = pp(ColVecs(randn(P, length(Δt))))
        z_new = rand(fp_p)
        @test length(z_new) == 1
        @test dimension(z_new) == P
        @test all(isfinite, z_new[1])
    end

    @testset "JointPhasePropagator" begin
        jp = JointPhasePropagator(z_sss; Δt, method = :homoscedastic)
        @test jp isa JointPhasePropagator
        @test jp isa AbstractPhasePropagator

        fp_p = jp(ColVecs(randn(P, length(Δt))))
        z_new = rand(fp_p)
        @test length(z_new) == 1
        @test dimension(z_new) == P
        @test all(isfinite, z_new[1])
    end

    @testset "Propagator phase dispatcher" begin
        pp = Propagator(z_sss; prop_mode = :delta, method = :homoscedastic)
        @test pp isa PhaseDeltaPropagator

        pp_pca = Propagator(z_sss; vars_pca = true, method = :homoscedastic)
        @test pp_pca isa JointPhasePropagator
        @test isempty(pp_pca.delta.vars_indep)
    end

    @testset "mean_and_var — multiple lags" begin
        pd = DataValuePropagator(z_sss, y_sss; Δt = [1, 2], method = :homoscedastic)
        fp = pd(randn(P, 2))
        μ, σ² = mean_and_var(fp)
        @test size(Matrix(μ)) == (1, D)
        @test size(Matrix(σ²)) == (1, D)
        @test all(Matrix(σ²) .> 0)
    end
end
