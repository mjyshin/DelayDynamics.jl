using DelayDynamics
using Random
using Statistics
using LinearAlgebra
using Test

@testset "PCA propagators" begin
    Random.seed!(42)
    # 3D data: dims 1 and 2 correlated (ρ ≈ 0.9), dim 3 independent
    N = 200
    ρ = 0.9
    L = [1.0 ρ 0.0; 0.0 sqrt(1 - ρ^2) 0.0; 0.0 0.0 1.0]
    y_raw = L * randn(3, N)
    z_raw = randn(2, N)

    @testset "PCADataValuePropagator — types and shapes" begin
        prop = PCADataValuePropagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
                                      Δt = 1, progress = false, heteroscedastic = false)
        @test prop isa PCADataValuePropagator
        @test prop isa DataValuePropagator
        @test size(prop) == (2, 3, 1)
        @test length(prop.vars_pca) == 3
        @test isempty(prop.vars_indep)
        @test isempty(prop.λ_res)           # pratio=1 → no residuals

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

    @testset "PCADataDeltaPropagator — types and shapes" begin
        prop = PCADataDeltaPropagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
                                       Δt = 1, progress = false, heteroscedastic = false)
        @test prop isa PCADataDeltaPropagator
        @test prop isa DataDeltaPropagator
        @test size(prop) == (2, 3, 1)

        fp = prop(z_raw[:, end])
        y0 = StateSpaceSet(y_raw[:, end]')
        y_next = rand(fp, y0)
        @test all(isfinite, y_next[1])

        μ = mean(fp, y0)
        @test all(isfinite, μ[1])
    end

    @testset "JointPCADataPropagator — types and shapes" begin
        prop = JointPCADataPropagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
                                       Δt = 1, progress = false, heteroscedastic = false)
        @test prop isa JointPCADataPropagator
        @test size(prop) == (2, 3, 1)

        fp = prop(z_raw[:, end])
        y0 = StateSpaceSet(y_raw[:, end]')
        y_next = rand(fp, y0)
        @test all(isfinite, y_next[1])
    end

    @testset "vars_pca subset — PCA only on dims 1,2; dim 3 independent" begin
        prop = PCADataValuePropagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
                                       vars_pca = [1, 2], Δt = 1, progress = false,
                                       heteroscedastic = false)
        @test prop.vars_pca == [1, 2]
        @test prop.vars_indep == [3]
        @test prop.vars == [1, 2, 3]
        @test size(prop) == (2, 3, 1)

        fp = prop(z_raw[:, end])
        y_next = rand(fp)
        @test dimension(y_next) == 3
        @test all(isfinite, y_next[1])
    end

    @testset "vars_pca = true (all vars) via Propagator dispatcher" begin
        prop = Propagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
                          vars_pca = true, prop_mode = :value,
                          Δt = 1, progress = false, heteroscedastic = false)
        @test prop isa PCADataValuePropagator
        @test size(prop) == (2, 3, 1)
    end

    @testset "vars_pca = false routes to IndepData via Propagator dispatcher" begin
        prop = Propagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
                          vars_pca = false, prop_mode = :value,
                          Δt = 1, progress = false, heteroscedastic = false)
        @test prop isa IndepDataValuePropagator
        @test !(prop isa PCADataValuePropagator)
    end

    @testset "vars_pca = [1] reduces to IndepData (single-var degenerate case)" begin
        prop = PCADataValuePropagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
                                       vars_pca = [1], Δt = 1, progress = false,
                                       heteroscedastic = false)
        @test !(prop isa PCADataValuePropagator)  # fell back to Indep
        @test prop isa AbstractDataPropagator
    end

    @testset "pratio < 1 — residual dims sampled from N(0,λ)" begin
        prop = PCADataValuePropagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
                                       Δt = 1, pratio = 0.8, progress = false,
                                       heteroscedastic = false)
        @test !isempty(prop.λ_res)          # some residual dims
        @test length(prop.λ_res) == 3 - size(prop.pca)[2]   # was: prop.inner_pca

        fp = prop(z_raw[:, end])
        y_next = rand(fp)
        @test all(isfinite, y_next[1])
    end

    @testset "Correlated sampling — PCA should recover training correlation" begin
        Random.seed!(123)
        prop = PCADataValuePropagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
                                       Δt = 1, progress = false, heteroscedastic = false)
        fp = prop(z_raw[:, end])
        n_samples = 2000
        samples = [rand(fp)[1] for _ in 1:n_samples]
        dim1 = [s[1] for s in samples]
        dim2 = [s[2] for s in samples]
        ρ_sample = cor(dim1, dim2)
        # Should be close to training correlation (not near zero as with independent GPs)
        @test abs(ρ_sample) > 0.5
    end

    @testset "mean_and_var and mean_and_std" begin
        prop = PCADataValuePropagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
                                       Δt = 1, progress = false, heteroscedastic = false)
        fp = prop(z_raw[:, end])
        μ, σ2 = mean_and_var(fp)
        @test dimension(μ) == 3
        @test all(σ2[1] .> 0)
        μ2, σ = mean_and_std(fp)
        @test Matrix(μ) ≈ Matrix(μ2)
        @test Matrix(σ) ≈ sqrt.(Matrix(σ2))
    end

    @testset "PCAValuePhasePropagator" begin
        prop = PCAValuePhasePropagator(StateSpaceSet(z_raw');
                                        Δt = 1, progress = false, heteroscedastic = false)
        @test prop isa PCAValuePhasePropagator
        @test prop isa PhaseValuePropagator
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

    @testset "PCADeltaPhasePropagator" begin
        prop = PCADeltaPhasePropagator(StateSpaceSet(z_raw');
                                        Δt = 1, progress = false, heteroscedastic = false)
        @test prop isa PCADeltaPhasePropagator
        @test prop isa PhaseDeltaPropagator
        fp = prop(z_raw[:, end])
        z_next = rand(fp)
        @test all(isfinite, z_next[1])
    end

    @testset "JointPCAPhasePropagator" begin
        prop = JointPCAPhasePropagator(StateSpaceSet(z_raw');
                                        Δt = 1, progress = false, heteroscedastic = false)
        @test prop isa JointPCAPhasePropagator
        @test size(prop) == (2, 2, 1)
        fp = prop(z_raw[:, end])
        z_next = rand(fp)
        @test all(isfinite, z_next[1])
    end

    @testset "PCA round-trip — W W' ≈ I at pratio=1" begin
        prop = PCADataValuePropagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
                                       Δt = 1, pratio = 1.0, progress = false,
                                       heteroscedastic = false)
        W = prop.W_full
        @test W * W' ≈ I atol=1e-10
    end
end
