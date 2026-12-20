using DelayDynamics
using DelayDynamics: AbstractPropagator, JointPropagator, ModePropagator
using Random
using Statistics
using Test

include("../helpers.jl")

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
    prop_v = fit_prop(
        z_sss, y_sss; mode = ValueMode(), dt = 1,
        correlate = ResidualCopula(), noise = Homoscedastic())

    @testset "data ValueMode Propagator correlate=ResidualCopula() — types and shapes" begin
        prop = prop_v
        @test prop.core isa ModePropagator{
            <:Any, ValueMode, DelayDynamics.DataOutput, DelayDynamics.PhaseInput}
        @test prop isa AbstractPropagator
        @test isempty(prop.core.predictor.idxs_independent)
        @test prop.core.predictor.idxs_correlated == [1, 2, 3]
        @test size(prop) == (2, 3, 1)

        @test prop.core.predictor.gps_correlated[1] isa ResidualCopulaGP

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
        prop = fit_prop(
            z_sss, y_sss; mode = JointMode(), dt = 1, correlate = ResidualCopula(),
            noise = hom(iterations = 5))
        @test prop.core isa JointPropagator{<:Any,
            <:ModePropagator{
                <:Any, DeltaMode, DelayDynamics.DataOutput, DelayDynamics.PhaseInput}}
        @test size(prop) == (2, 3, 1)
        @test prop.core.delta isa ModePropagator{
            <:Any, DeltaMode, DelayDynamics.DataOutput, DelayDynamics.PhaseInput}
        @test isempty(prop.core.delta.predictor.idxs_independent)
        @test size(prop.core.delta) == (2, 3, 1)

        y0 = StateSpaceSet(y_raw[:, end]')
        for fp in (prop(z_raw[:, end]), DelayDynamics._pin(prop.core.delta, z_raw[:, end], Mixture()))
            y_next = rand(fp, y0)
            @test all(isfinite, y_next[1])
            @test all(isfinite, mean(fp, y0)[1])
        end
    end

    @testset "pratio < 1 — dropped components kept" begin
        prop = fit_prop(z_sss, y_sss; mode = ValueMode(),
            dt = 1, correlate = ResidualPCA(pratio = 0.8), noise = hom(iterations = 5))
        gp = prop.core.predictor.gps_correlated[1]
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
                S[i, :] = rand(DelayDynamics.setproperties(fp; aggregator = agg))[1]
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
        prop = fit_prop(
            z_sss; mode = JointMode(), dt = 1, correlate = ResidualCopula(),
            noise = hom(iterations = 5))
        @test prop.core isa JointPropagator{
            <:Any, <:ModePropagator{<:Any, DeltaMode, DelayDynamics.PhaseOutput}}
        @test prop isa AbstractPropagator
        @test size(prop) == (2, 2, 1)
        @test prop.core.value isa
              ModePropagator{<:Any, ValueMode, DelayDynamics.PhaseOutput}
        @test prop.core.delta isa
              ModePropagator{<:Any, DeltaMode, DelayDynamics.PhaseOutput}
        @test isempty(prop.core.value.predictor.idxs_independent)
        @test isempty(prop.core.delta.predictor.idxs_independent)

        for fp in (prop(z_raw[:, end]),
            DelayDynamics._pin(prop.core.value, z_raw[:, end], Mixture()),
            DelayDynamics._pin(prop.core.delta, z_raw[:, end], Mixture()))
            @test size(fp) == (2, 2, 1)
            z_next = rand(fp)
            @test dimension(z_next) == 2
            @test all(isfinite, z_next[1])
        end
        fv = DelayDynamics._pin(prop.core.value, z_raw[:, end], Mixture())
        @test all(isfinite, mean(fv)[1])
        @test all(var(fv)[1] .> 0)
    end
end

@testset "a correlate spec keeps its own noise spec" begin
    rng = Xoshiro(7)
    z = StateSpaceSet(randn(rng, 60, 2))
    y = StateSpaceSet(randn(rng, 60, 2))
    y1 = StateSpaceSet(randn(rng, 60, 1))
    kw = (; mode = ValueMode(), dt = 1, noise = iml(iterations = 5))
    # Independent over every row: the rows use the spec's noise, not the part's
    p = fit_prop(z, y; kw..., correlate = Independent(; noise = hom(iterations = 5)))
    @test all(m -> m isa HomoscedasticGP, p.core.predictor.gps_independent[1].models)
    # A coupled spec over one row falls back to an independent GP with the spec's noise
    p1 = fit_prop(z, y1; kw..., correlate = ResidualCopula(; noise = hom(iterations = 5)))
    @test only(p1.core.predictor.gps_independent[1].models) isa HomoscedasticGP
    # With no noise of its own, the spec uses the part's
    p2 = fit_prop(z, y1; kw..., correlate = ResidualCopula())
    @test only(p2.core.predictor.gps_independent[1].models) isa HeteroscedasticGP
    @test_throws "cannot give some rows their own noise spec" fit_prop(
        z, y; kw..., correlate = [1, 2] => Independent(; noise = hom()))
end

@testset "coupled phase draws keep the width of the data forecast" begin
    # A random walk: the one-step sd of `y` is 1. Independent draws of the three phase
    # coordinates of the window narrow it by sqrt(Σ vₖ⁴), vₖ the newest lag's PCA loadings.
    y = StateSpaceSet(cumsum(randn(Xoshiro(4), 300)))
    emb = Embedding(3; reduce_delay = PCAReducer(n_components = 3))
    noise = hom()
    function width(; kw...)
        rule = train(
            DelayMap(emb, Propagator(; space = PhaseSpace(), mode = DeltaMode(), noise, kw...)), y)
        return std(Array(rollout(rule, y, 1; trajectories = 4096, rng = Xoshiro(1)); var = :y)[1, 2, :])
    end
    data = train(DelayMap(emb, Propagator(; mode = DeltaMode(), noise)), y)
    σ = std(Array(rollout(data, y, 1; trajectories = 4096, rng = Xoshiro(1)); var = :y)[1, 2, :])
    @test 0.85 < width() / σ < 1.15
    @test width(; correlate = nothing) / σ < 0.8
end
