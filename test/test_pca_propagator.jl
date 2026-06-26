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

    @testset "PCAValuePropagator — types and shapes" begin
        prop = PCAValuePropagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
                                  Δt = 1, progress = false, heteroscedastic = false)
        @test prop isa PCAPropagator
        @test prop isa PCAValuePropagator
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

    @testset "PCADeltaPropagator — types and shapes" begin
        prop = PCADeltaPropagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
                                   Δt = 1, progress = false, heteroscedastic = false)
        @test prop isa PCADeltaPropagator
        @test size(prop) == (2, 3, 1)

        fp = prop(z_raw[:, end])
        y0 = StateSpaceSet(y_raw[:, end]')
        y_next = rand(fp, y0)
        @test all(isfinite, y_next[1])

        μ = mean(fp, y0)
        @test all(isfinite, μ[1])
    end

    @testset "JointPCAPropagator — types and shapes" begin
        prop = JointPCAPropagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
                                   Δt = 1, progress = false, heteroscedastic = false)
        @test prop isa JointPCAPropagator
        @test size(prop) == (2, 3, 1)

        fp = prop(z_raw[:, end])
        y0 = StateSpaceSet(y_raw[:, end]')
        y_next = rand(fp, y0)
        @test all(isfinite, y_next[1])
    end

    @testset "vars_pca subset — PCA only on dims 1,2; dim 3 independent" begin
        prop = PCAValuePropagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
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

    @testset "pratio < 1 — residual dims sampled from N(0,λ)" begin
        prop = PCAValuePropagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
                                   Δt = 1, pratio = 0.8, progress = false,
                                   heteroscedastic = false)
        @test !isempty(prop.λ_res)          # some residual dims
        @test length(prop.λ_res) == 3 - size(prop.inner_pca)[2]

        fp = prop(z_raw[:, end])
        y_next = rand(fp)
        @test all(isfinite, y_next[1])
    end

    @testset "Correlated sampling — PCA should recover training correlation" begin
        Random.seed!(123)
        prop = PCAValuePropagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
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
        prop = PCAValuePropagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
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
        @test prop isa PCAPhasePropagator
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
        prop = PCAValuePropagator(StateSpaceSet(z_raw'), StateSpaceSet(y_raw');
                                   Δt = 1, pratio = 1.0, progress = false,
                                   heteroscedastic = false)
        W = prop.W_full
        @test W * W' ≈ I atol=1e-10
    end
end
