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

    z_sss = StateSpaceSet(z_raw')
    y_sss = StateSpaceSet(y_raw')

    @testset "DataValuePropagator vars_pca=true — types and shapes" begin
        prop = DataValuePropagator(z_sss, y_sss; Δt = 1, vars_pca = true, method = :homoscedastic)
        @test prop isa DataValuePropagator
        @test prop isa AbstractDataPropagator
        @test isempty(prop.vars_indep)
        @test prop.vars_pca == [1, 2, 3]
        @test size(prop) == (2, 3, 1)

        # With pratio=1 all eigenvalues retained → λ_res ≈ zeros
        @test all(iszero, prop.gps_pca[1].λ_res)
        @test variance_explained(prop.gps_pca[1]) ≈ 1.0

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

    @testset "DataDeltaPropagator vars_pca=true — types and shapes" begin
        prop = DataDeltaPropagator(z_sss, y_sss; Δt = 1, vars_pca = true, method = :homoscedastic)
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

    @testset "JointDataPropagator vars_pca=true — types and shapes" begin
        prop = JointDataPropagator(z_sss, y_sss; Δt = 1, vars_pca = true, method = :homoscedastic)
        @test prop isa JointDataPropagator
        @test size(prop) == (2, 3, 1)

        fp = prop(z_raw[:, end])
        y0 = StateSpaceSet(y_raw[:, end]')
        y_next = rand(fp, y0)
        @test all(isfinite, y_next[1])
    end

    @testset "vars_pca=true routes to PCA via Propagator dispatcher" begin
        prop = Propagator(z_sss, y_sss;
                          vars_pca = true, prop_mode = :value,
                          Δt = 1, method = :homoscedastic)
        @test prop isa DataValuePropagator
        @test isempty(prop.vars_indep)
        @test size(prop) == (2, 3, 1)
    end

    @testset "vars_pca=false routes to indep via Propagator dispatcher" begin
        prop = Propagator(z_sss, y_sss;
                          vars_pca = false, prop_mode = :value,
                          Δt = 1, method = :homoscedastic)
        @test prop isa DataValuePropagator
        @test isempty(prop.vars_pca)
        @test !isempty(prop.vars_indep)
    end

    @testset "pratio < 1 — residual dims non-zero" begin
        prop = DataValuePropagator(z_sss, y_sss;
                                   Δt = 1, vars_pca = true, pratio = 0.8, method = :homoscedastic)
        gp = prop.gps_pca[1]
        @test !all(iszero, gp.λ_res)
        @test variance_explained(gp) < 1.0
        @test length(gp.models) < 3   # R < D retained PCs

        fp = prop(z_raw[:, end])
        y_next = rand(fp)
        @test all(isfinite, y_next[1])
    end

    @testset "Correlated sampling — PCA should recover training correlation" begin
        Random.seed!(123)
        prop = DataValuePropagator(z_sss, y_sss; Δt = 1, vars_pca = true, method = :homoscedastic)
        fp = prop(z_raw[:, end])
        n_samples = 2000
        samples = [rand(fp)[1] for _ in 1:n_samples]
        dim1 = [s[1] for s in samples]
        dim2 = [s[2] for s in samples]
        ρ_sample = cor(dim1, dim2)
        @test abs(ρ_sample) > 0.5
    end

    @testset "mean_and_var and mean_and_std" begin
        prop = DataValuePropagator(z_sss, y_sss; Δt = 1, vars_pca = true, method = :homoscedastic)
        fp = prop(z_raw[:, end])
        μ, σ2 = mean_and_var(fp)
        @test dimension(μ) == 3
        @test all(σ2[1] .> 0)
        μ2, σ = mean_and_std(fp)
        @test Matrix(μ) ≈ Matrix(μ2)
        @test Matrix(σ) ≈ sqrt.(Matrix(σ2))
    end

    @testset "PhaseValuePropagator vars_pca=true" begin
        prop = PhaseValuePropagator(z_sss; Δt = 1, vars_pca = true, method = :homoscedastic)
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

    @testset "PhaseDeltaPropagator vars_pca=true" begin
        prop = PhaseDeltaPropagator(z_sss; Δt = 1, vars_pca = true, method = :homoscedastic)
        @test prop isa PhaseDeltaPropagator
        @test isempty(prop.vars_indep)
        fp = prop(z_raw[:, end])
        z_next = rand(fp)
        @test all(isfinite, z_next[1])
    end

    @testset "JointPhasePropagator vars_pca=true" begin
        prop = JointPhasePropagator(z_sss; Δt = 1, vars_pca = true, method = :homoscedastic)
        @test prop isa JointPhasePropagator
        @test size(prop) == (2, 2, 1)
        fp = prop(z_raw[:, end])
        z_next = rand(fp)
        @test all(isfinite, z_next[1])
    end

    @testset "PCA round-trip — W is orthonormal at pratio=1" begin
        prop = DataValuePropagator(z_sss, y_sss; Δt = 1, vars_pca = true, pratio = 1.0, method = :homoscedastic)
        gp = prop.gps_pca[1]
        W = gp.W   # D×R where R=D when pratio=1
        @test W' * W ≈ I atol=1e-10
    end
end
