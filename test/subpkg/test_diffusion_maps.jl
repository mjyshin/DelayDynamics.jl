using DelayDynamics
using LinearAlgebra
using Random
using Statistics
using Test

@testset "DiffusionMaps" begin
    Random.seed!(1)
    n_vars, n = 4, 80
    X = randn(n_vars, n)

    # ── FixedBandwidth (Coifman & Lafon 2006) ──────────────────────────────
    @testset "FixedBandwidth — basic" begin
        model = fit(DiffusionMap, X, 3; bandwidth = FixedBandwidth(), n_neighbors = 15)
        @test model isa DiffusionMap{Float64, FixedBandwidth}
        @test indim(model) == n_vars
        @test outdim(model) == 3
        @test eltype(model) == eltype(X)
        @test size(model) == (n_vars, 3)
    end

    @testset "FixedBandwidth — predict shapes" begin
        model = fit(DiffusionMap, X, 2; bandwidth = FixedBandwidth(), n_neighbors = 15)
        Z_train = predict(model)
        Z_oos = predict(model, X)
        @test size(Z_train) == (2, n)
        @test size(Z_oos) == (2, n)
        @test all(isfinite, Z_train)
        @test all(isfinite, Z_oos)
        @test all(>(0), std(Z_train; dims = 2))
        @test all(>(0), std(Z_oos; dims = 2))
    end

    @testset "FixedBandwidth — new points Nyström" begin
        model = fit(DiffusionMap, X, 2; bandwidth = FixedBandwidth(), n_neighbors = 15)
        X_new = randn(n_vars, 7)
        Z_new = predict(model, X_new)
        @test size(Z_new) == (2, 7)
        @test all(isfinite, Z_new)
    end

    @testset "FixedBandwidth — eigenvalue order and Markov bound" begin
        model = fit(DiffusionMap, X, 3; bandwidth = FixedBandwidth(), n_neighbors = 15)
        @test all(0 .< model.λ .< 1)
        @test issorted(model.λ; rev = true)
    end

    @testset "FixedBandwidth — alpha=0 means q_α = ones" begin
        model = fit(
            DiffusionMap, X, 2; bandwidth = FixedBandwidth(), n_neighbors = 15, alpha = 0.0)
        @test all(≈(1.0), model.q_α)
    end

    @testset "FixedBandwidth — Float32" begin
        X32 = Float32.(X)
        model = fit(DiffusionMap, X32, 3; bandwidth = FixedBandwidth(), n_neighbors = 15)
        @test eltype(model) == Float32
        Z32 = predict(model)
        @test eltype(Z32) == Float32
        @test size(Z32) == (3, n)
    end

    # ── VariableBandwidth (Berry & Harlim 2016) ────────────────────────────
    @testset "VariableBandwidth — basic" begin
        model = fit(DiffusionMap, X, 3; n_neighbors = 15)
        @test model isa DiffusionMap{Float64, <:VariableBandwidth}
        @test indim(model) == n_vars
        @test outdim(model) == 3
        @test eltype(model) == eltype(X)
        @test size(model) == (n_vars, 3)
    end

    @testset "VariableBandwidth — predict shapes" begin
        model = fit(DiffusionMap, X, 2; n_neighbors = 15)
        Z_train = predict(model)
        Z_oos = predict(model, X)
        @test size(Z_train) == (2, n)
        @test size(Z_oos) == (2, n)
        @test all(isfinite, Z_train)
        @test all(isfinite, Z_oos)
        @test all(>(0), std(Z_train; dims = 2))
    end

    @testset "VariableBandwidth — new points Nyström" begin
        model = fit(DiffusionMap, X, 2; n_neighbors = 15)
        X_new = randn(n_vars, 7)
        Z_new = predict(model, X_new)
        @test size(Z_new) == (2, 7)
        @test all(isfinite, Z_new)
    end

    @testset "VariableBandwidth — non-trivial eigenvalues in (-1,1)" begin
        model = fit(DiffusionMap, X, 3; n_neighbors = 15)
        @test all(-1 .< model.λ .< 1)
        @test issorted(model.λ; rev = true)
    end

    @testset "VariableBandwidth — Nyström reconstruction matches in-sample embedding" begin
        # Loose: (K+Kᵀ)/2 in `fit` halves one-directional edges that `predict` sees raw;
        # measured 0.097 here (k=30 of n=80), 0.0011 on the n=1000 sphere.
        model = fit(DiffusionMap, X, 2; n_neighbors = 30, alpha = 0.5)
        Z_train = predict(model)
        Z_oos = predict(model, X)
        @test norm(Z_oos .- Z_train) / norm(Z_train) < 0.1
    end

    @testset "VariableBandwidth — bandwidth ρ varies spatially" begin
        model = fit(DiffusionMap, X, 2; n_neighbors = 15)
        @test std(model.state.ρ) > 0
    end

    @testset "VariableBandwidth — explicit epsilon bypasses BGH" begin
        model = fit(DiffusionMap, X, 2; n_neighbors = 15, epsilon = 1.0)
        @test model.epsilon == 1.0
        @test all(isfinite, predict(model))
    end

    @testset "VariableBandwidth — duplicate points: warns and floors instead of erroring" begin
        Xd = copy(X)
        Xd[:, 1:6] .= X[:, 1]    # 6 exact duplicates ⇒ ≥ k0-1 dupes for k0=4
        model = @test_logs (:warn, r"pilot bandwidth") match_mode=:any fit(
            DiffusionMap, Xd, 2; bandwidth = VariableBandwidth(k0 = 4), n_neighbors = 15)
        @test all(isfinite, predict(model))
        @test all(isfinite, predict(model, Xd[:, 1:1]))    # out-of-sample duplicate query
    end

    @testset "VariableBandwidth — all-duplicate data still errors clearly" begin
        Xall = repeat(X[:, 1], 1, 20)    # every column identical ⇒ no nonzero ρ0 anywhere
        @test_throws ArgumentError fit(
            DiffusionMap, Xall, 2; bandwidth = VariableBandwidth(k0 = 4), n_neighbors = 10)
    end

    @testset "VariableBandwidth — Float32" begin
        X32 = Float32.(X)
        model = fit(DiffusionMap, X32, 2; n_neighbors = 15)
        @test eltype(model) == Float32
        @test size(predict(model)) == (2, n)
    end

    # ── Bandwidth spec ──────────────────────────────────────────────────────────
    @testset "DiffusionMap — default bandwidth" begin
        model = fit(DiffusionMap, X, 2; n_neighbors = 15)
        @test model.bandwidth isa VariableBandwidth
    end

    @testset "DiffusionMap — VariableBandwidth spec is resolved" begin
        model = fit(DiffusionMap, X, 2; bandwidth = VariableBandwidth(k0 = 6, d = 2),
            n_neighbors = 15)
        @test model.bandwidth === VariableBandwidth(6, -0.5, 2.0)
        @test model.alpha == -0.5
        @test isconcretetype(typeof(model))
        @test_throws MethodError fit(DiffusionMap, X, 2; kernel = FixedBandwidth())
        @test_throws MethodError fit(DiffusionMap, X, 2; k0 = 6)
    end

    @testset "DiffusionMap — invalid bandwidth" begin
        @test_throws TypeError fit(DiffusionMap, X, 2; bandwidth = :unknown)
    end

    # ── Argument validation ──────────────────────────────────────────────────────
    @testset "Validation — n_neighbors=0" begin
        @test_throws ArgumentError fit(DiffusionMap, X, 2; bandwidth = FixedBandwidth(),
            n_neighbors = 0)
        @test_throws ArgumentError fit(DiffusionMap, X, 2; n_neighbors = 0)
    end
end
