using DelayDynamics
using DelayDynamics: AbstractPropagator, JointPropagator
using Random
using Statistics
using Test

@testset "PCA propagators" begin
    Random.seed!(42)
    # 3D data: dims 1 and 2 correlated (ρ ≈ 0.9), dim 3 independent
    N = 200
    ρ = 0.9
    L = [1.0 ρ 0.0; 0.0 sqrt(1 - ρ^2) 0.0; 0.0 0.0 1.0]
    y_raw = L * randn(3, N)
    z_raw = randn(2, N)

    z_sss = StateSpaceSet(z_raw')
    y_sss = StateSpaceSet(y_raw')
    # Full iterations: the aggregator-flip test needs a well-fitted correlation
    prop_v = Propagator(
        z_sss, y_sss; prop_mode = ValueMode(), dt = 1,
        correlate = ResidualCopula(), noise = Homoscedastic())

    @testset "data ValueMode Propagator correlate=ResidualCopula() — types and shapes" begin
        prop = prop_v
        @test prop isa Propagator{
            <:Any, ValueMode, DelayDynamics.DataOutput, DelayDynamics.PhaseInput}
        @test prop isa AbstractPropagator
        @test isempty(prop.predictor.vars_independent)
        @test prop.predictor.vars_correlated == [1, 2, 3]
        @test size(prop) == (2, 3, 1)

        @test prop.predictor.gps_correlated[1] isa ResidualCopulaGP

        fp = prop(z_raw[:, end])
        @test size(fp) == (2, 3, 1)

        y_next = rand(fp)
        @test length(y_next) == 1
        @test dimension(y_next) == 3
        @test all(isfinite, y_next[1])

        μ = mean(fp)
        @test length(μ) == 1
        @test dimension(μ) == 3

        σ2 = var(fp)
        @test dimension(σ2) == 3
        @test all(σ2[1] .> 0)
    end

    @testset "data JointPropagator correlate=ResidualCopula() — types and shapes" begin
        prop = Propagator(
            z_sss, y_sss; prop_mode = JointMode(), dt = 1, correlate = ResidualCopula(),
            noise = Homoscedastic(), iterations = 5)
        @test prop isa JointPropagator{<:Any,
            <:Propagator{
                <:Any, DeltaMode, DelayDynamics.DataOutput, DelayDynamics.PhaseInput}}
        @test size(prop) == (2, 3, 1)
        @test prop.delta isa Propagator{
            <:Any, DeltaMode, DelayDynamics.DataOutput, DelayDynamics.PhaseInput}
        @test isempty(prop.delta.predictor.vars_independent)
        @test size(prop.delta) == (2, 3, 1)

        y0 = StateSpaceSet(y_raw[:, end]')
        for fp in (prop(z_raw[:, end]), prop.delta(z_raw[:, end]))
            y_next = rand(fp, y0)
            @test all(isfinite, y_next[1])
            @test all(isfinite, mean(fp, y0)[1])
        end
    end

    @testset "correlate=ResidualCopula() routes to the coupled GP via Propagator dispatcher" begin
        prop = Propagator(z_sss, y_sss;
            correlate = ResidualCopula(), prop_mode = ValueMode(),
            dt = 1, noise = Homoscedastic(), iterations = 5)
        @test prop isa Propagator{
            <:Any, ValueMode, DelayDynamics.DataOutput, DelayDynamics.PhaseInput}
        @test isempty(prop.predictor.vars_independent)
        @test size(prop) == (2, 3, 1)
    end

    @testset "correlate=nothing routes to indep via Propagator dispatcher" begin
        prop = Propagator(z_sss, y_sss;
            correlate = nothing, prop_mode = ValueMode(),
            dt = 1, noise = Homoscedastic(), iterations = 5)
        @test prop isa Propagator{
            <:Any, ValueMode, DelayDynamics.DataOutput, DelayDynamics.PhaseInput}
        @test isempty(prop.predictor.vars_correlated)
        @test !isempty(prop.predictor.vars_independent)
    end

    @testset "pratio < 1 — dropped components kept" begin
        prop = Propagator(z_sss, y_sss; prop_mode = ValueMode(),
            dt = 1, correlate = ResidualPCA(pratio = 0.8), noise = Homoscedastic(), iterations = 5)
        gp = prop.predictor.gps_correlated[1]
        @test size(gp.W, 2) < 3
        @test size(gp.W_res, 2) == 3 - size(gp.W, 2)

        fp = prop(z_raw[:, end])
        y_next = rand(fp)
        @test all(isfinite, y_next[1])
    end

    @testset "mean_and_var and mean_and_std" begin
        fp = prop_v(z_raw[:, end])
        μ, σ2 = mean_and_var(fp)
        @test dimension(μ) == 3
        @test all(σ2[1] .> 0)
        μ2, σ = mean_and_std(fp)
        @test Matrix(μ) ≈ Matrix(μ2)
        @test Matrix(σ) ≈ sqrt.(Matrix(σ2))
    end

    @testset "aggregator default flip: Mixture vs MomentMatching cross-dim correlation" begin
        # Regression guard for the aggregator default change (MomentMatching() -> Mixture()):
        # Mixture samples jointly per lag, preserving the fitted cross-dimension correlation
        # (dims 1,2 correlate at ρ≈0.9 in y-space, inherited through the coupled
        # noise); MomentMatching collapses to independent per-dimension marginals, discarding
        # it. A test that would actually fail if the default were silently reverted to
        # MomentMatching(), not just a type/length check.
        # Also checks that corr=ResidualCopula() wires a cross-output covariance into the stored GP:
        # Mixture's correlation cannot exceed 0.3 if it were not.
        fp = prop_v(z_raw[:, end])

        n_samples = 1000
        function _draw(agg)
            S = Matrix{Float64}(undef, n_samples, 3)
            for i in 1:n_samples
                S[i, :] = rand(fp; aggregator = agg)[1]
            end
            return S
        end
        function _draw_default()
            S = Matrix{Float64}(undef, n_samples, 3)
            for i in 1:n_samples
                S[i, :] = rand(fp)[1]
            end
            return S
        end

        Random.seed!(101)
        cov_mix = cov(_draw(Mixture()))
        Random.seed!(101)
        cov_mm = cov(_draw(MomentMatching()))
        Random.seed!(101)
        cov_default = cov(_draw_default())

        corr12(Σ) = Σ[1, 2] / sqrt(Σ[1, 1] * Σ[2, 2])

        @test abs(corr12(cov_mix)) > 0.3      # Mixture preserves substantial correlation
        @test abs(corr12(cov_mm)) < 0.15      # MomentMatching discards it

        # The default (no aggregator kwarg) must behave like Mixture, not MomentMatching —
        # confirms the flip is actually wired in, not just that Mixture itself works.
        @test cov_default ≈ cov_mix
        @test !isapprox(cov_default, cov_mm; rtol = 0.2)
    end

    @testset "phase JointPropagator correlate=ResidualCopula()" begin
        prop = Propagator(
            z_sss; prop_mode = JointMode(), dt = 1, correlate = ResidualCopula(),
            noise = Homoscedastic(), iterations = 5)
        @test prop isa JointPropagator{
            <:Any, <:Propagator{<:Any, DeltaMode, DelayDynamics.PhaseOutput}}
        @test prop isa AbstractPropagator
        @test size(prop) == (2, 2, 1)
        @test prop.value isa Propagator{<:Any, ValueMode, DelayDynamics.PhaseOutput}
        @test prop.delta isa Propagator{<:Any, DeltaMode, DelayDynamics.PhaseOutput}
        @test isempty(prop.value.predictor.vars_independent)
        @test isempty(prop.delta.predictor.vars_independent)

        for fp in (prop(z_raw[:, end]), prop.value(z_raw[:, end]),
            prop.delta(z_raw[:, end]))
            @test size(fp) == (2, 2, 1)
            z_next = rand(fp)
            @test dimension(z_next) == 2
            @test all(isfinite, z_next[1])
        end
        fv = prop.value(z_raw[:, end])
        @test all(isfinite, mean(fv)[1])
        @test all(var(fv)[1] .> 0)
    end
end
