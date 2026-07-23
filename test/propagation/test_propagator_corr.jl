using DelayDynamics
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

    @testset "DataValuePropagator corr=true — types and shapes" begin
        prop = DataValuePropagator(
            z_sss, y_sss; Δt = 1, corr = true, noise = Homoscedastic())
        @test prop isa DataValuePropagator
        @test prop isa AbstractDataPropagator
        @test isempty(prop.vars_indep)
        @test prop.vars_corr == [1, 2, 3]
        @test size(prop) == (2, 3, 1)

        # With pratio=1 all noise PCs retained → λ_res ≈ zeros
        @test all(iszero, prop.gps_corr[1].λ_res)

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

    @testset "DataDeltaPropagator corr=true — types and shapes" begin
        prop = DataDeltaPropagator(
            z_sss, y_sss; Δt = 1, corr = true, noise = Homoscedastic())
        @test prop isa DataDeltaPropagator
        @test isempty(prop.vars_indep)
        @test size(prop) == (2, 3, 1)

        fp = prop(z_raw[:, end])
        y0 = StateSpaceSet(y_raw[:, end]')
        y_next = rand(fp, y0)
        @test all(isfinite, y_next[1])

        μ = mean(fp, y0)
        @test all(isfinite, μ[1])
    end

    @testset "JointDataPropagator corr=true — types and shapes" begin
        prop = JointDataPropagator(
            z_sss, y_sss; Δt = 1, corr = true, noise = Homoscedastic())
        @test prop isa JointDataPropagator
        @test size(prop) == (2, 3, 1)

        fp = prop(z_raw[:, end])
        y0 = StateSpaceSet(y_raw[:, end]')
        y_next = rand(fp, y0)
        @test all(isfinite, y_next[1])
    end

    @testset "corr=true routes to PCA via Propagator dispatcher" begin
        prop = Propagator(z_sss, y_sss;
            corr = true, prop_mode = ValueMode(),
            Δt = 1, noise = Homoscedastic())
        @test prop isa DataValuePropagator
        @test isempty(prop.vars_indep)
        @test size(prop) == (2, 3, 1)
    end

    @testset "corr=false routes to indep via Propagator dispatcher" begin
        prop = Propagator(z_sss, y_sss;
            corr = false, prop_mode = ValueMode(),
            Δt = 1, noise = Homoscedastic())
        @test prop isa DataValuePropagator
        @test isempty(prop.vars_corr)
        @test !isempty(prop.vars_indep)
    end

    @testset "pratio_noise < 1 — residual dims non-zero" begin
        prop = DataValuePropagator(z_sss, y_sss;
            Δt = 1, corr = DualPCA(pratio_noise = 0.8), noise = Homoscedastic())
        gp = prop.gps_corr[1]
        @test !all(iszero, gp.λ_res)
        @test size(gp.W, 2) < 3   # K < D retained noise PCs (W is noise basis in DualPCA)

        fp = prop(z_raw[:, end])
        y_next = rand(fp)
        @test all(isfinite, y_next[1])
    end

    @testset "Correlated sampling — cross-output covariance is wired through" begin
        # Correlation-recovery correctness of the underlying DualPCA noise basis is
        # covered by test/subpkg/test_corr_het_gps.jl; here we only check that the
        # corr=true kwarg actually wires a non-diagonal predictive covariance into the
        # propagator's stored GP (not that it's numerically accurate).
        prop = DataValuePropagator(
            z_sss, y_sss; Δt = 1, corr = true, noise = Homoscedastic())
        gp = prop.gps_corr[1]
        Σ = cov(gp(z_raw[:, end]))
        @test abs(Σ[1, 2, 1]) > 0
    end

    @testset "mean_and_var and mean_and_std" begin
        prop = DataValuePropagator(
            z_sss, y_sss; Δt = 1, corr = true, noise = Homoscedastic())
        fp = prop(z_raw[:, end])
        μ, σ2 = mean_and_var(fp)
        @test dimension(μ) == 3
        @test all(σ2[1] .> 0)
        μ2, σ = mean_and_std(fp)
        @test Matrix(μ) ≈ Matrix(μ2)
        @test Matrix(σ) ≈ sqrt.(Matrix(σ2))
    end

    @testset "aggregator default flip: Mixture vs MomentMatching cross-dim correlation" begin
        # Regression guard for the aggregator default change (Mixture() -> MomentMatching()):
        # Mixture samples jointly per lag, preserving the fitted cross-dimension correlation
        # (dims 1,2 correlate at ρ≈0.9 in y-space, inherited through the DualPCA noise
        # basis); MomentMatching collapses to independent per-dimension marginals, discarding
        # it. A test that would actually fail if the default were silently reverted to
        # Mixture(), not just a type/length check.
        prop = DataValuePropagator(
            z_sss, y_sss; Δt = 1, corr = true, noise = Homoscedastic())
        fp = prop(z_raw[:, end])

        n_samples = 3000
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

        # The default (no aggregator kwarg) must behave like MomentMatching, not Mixture —
        # confirms the flip is actually wired in, not just that MomentMatching itself works.
        @test cov_default ≈ cov_mm
        @test !isapprox(cov_default, cov_mix; rtol = 0.2)
    end

    @testset "PhaseValuePropagator corr=true" begin
        prop = PhaseValuePropagator(z_sss; Δt = 1, corr = true, noise = Homoscedastic())
        @test prop isa PhaseValuePropagator
        @test prop isa AbstractPhasePropagator
        @test isempty(prop.vars_indep)
        @test size(prop) == (2, 2, 1)

        fp = prop(z_raw[:, end])
        @test size(fp) == (2, 2, 1)
        z_next = rand(fp)
        @test dimension(z_next) == 2
        @test all(isfinite, z_next[1])

        μ = mean(fp)
        @test all(isfinite, μ[1])
        σ2 = var(fp)
        @test all(σ2[1] .> 0)
    end

    @testset "PhaseDeltaPropagator corr=true" begin
        prop = PhaseDeltaPropagator(z_sss; Δt = 1, corr = true, noise = Homoscedastic())
        @test prop isa PhaseDeltaPropagator
        @test isempty(prop.vars_indep)
        fp = prop(z_raw[:, end])
        z_next = rand(fp)
        @test all(isfinite, z_next[1])
    end

    @testset "JointPhasePropagator corr=true" begin
        prop = JointPhasePropagator(z_sss; Δt = 1, corr = true, noise = Homoscedastic())
        @test prop isa JointPhasePropagator
        @test size(prop) == (2, 2, 1)
        fp = prop(z_raw[:, end])
        z_next = rand(fp)
        @test all(isfinite, z_next[1])
    end

end
