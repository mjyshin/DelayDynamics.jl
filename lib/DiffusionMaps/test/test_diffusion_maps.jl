using DiffusionMaps
using DiffusionMaps: DiffusionMapModel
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
        model = fit(
            DiffusionMap(; n_components = 3, bandwidth = FixedBandwidth(),
                n_neighbors = 15), X)
        @test model isa DiffusionMapModel{Float64, FixedBandwidth}
        @test size(model) == (n_vars, 3)
        @test size(model, 1) == n_vars && size(model, 2) == 3
        @test size(eigvecs(model)) == (n, 3)
        @test model.method.alpha == 0.5 && model.method.n_neighbors == 15
        @test model.method.bandwidth.epsilon > 0
        @test predict(model, X[:, 1]) == vec(predict(model, X[:, 1:1]))
        @inferred predict(model, X)
    end

    @testset "FixedBandwidth — predict shapes" begin
        model = fit(DiffusionMap(; bandwidth = FixedBandwidth(), n_neighbors = 15), X)
        Z_train = predict(model)
        Z_oos = predict(model, X)
        @test size(Z_train) == (2, n)
        @test size(Z_oos) == (2, n)
        @test all(isfinite, Z_train)
        @test all(isfinite, Z_oos)
        @test all(>(0), std(Z_train; dims = 2))
        @test all(>(0), std(Z_oos; dims = 2))
    end

    @testset "FixedBandwidth — eigenvalue order and Markov bound" begin
        model = fit(
            DiffusionMap(; n_components = 3, bandwidth = FixedBandwidth(),
                n_neighbors = 15), X)
        @test all(0 .< eigvals(model) .< 1)
        @test issorted(eigvals(model); rev = true)
    end

    @testset "FixedBandwidth — alpha=0 means q_α = ones" begin
        model = fit(
            DiffusionMap(; bandwidth = FixedBandwidth(), n_neighbors = 15, alpha = 0.0), X)
        @test all(≈(1.0), model.q_α)
    end

    @testset "FixedBandwidth — Float32" begin
        X32 = Float32.(X)
        model = fit(
            DiffusionMap(; n_components = 3, bandwidth = FixedBandwidth(),
                n_neighbors = 15), X32)
        @test model isa DiffusionMapModel{Float32}
        @test eltype(predict(model, X32)) == Float32
        Z32 = predict(model)
        @test eltype(Z32) == Float32
        @test size(Z32) == (3, n)
    end

    # ── VariableBandwidth (Berry & Harlim 2016) ────────────────────────────
    @testset "VariableBandwidth — basic" begin
        model = fit(DiffusionMap, X; n_components = 3, n_neighbors = 15)    # the type form
        @test model isa DiffusionMapModel{Float64, VariableBandwidth}
        @test isconcretetype(typeof(model))
        @test size(model) == (n_vars, 3)
        @test predict(model, X[:, 1]) == vec(predict(model, X[:, 1:1]))
        @inferred predict(model, X)
    end

    @testset "VariableBandwidth — predict shapes" begin
        model = fit(DiffusionMap(; n_neighbors = 15), X)
        Z_train = predict(model)
        Z_oos = predict(model, X)
        @test size(Z_train) == (2, n)
        @test size(Z_oos) == (2, n)
        @test all(isfinite, Z_train)
        @test all(isfinite, Z_oos)
        @test all(>(0), std(Z_train; dims = 2))
    end

    @testset "VariableBandwidth — non-trivial eigenvalues in (-1,1)" begin
        model = fit(DiffusionMap(; n_components = 3, n_neighbors = 15), X)
        @test all(-1 .< eigvals(model) .< 1)
        @test issorted(eigvals(model); rev = true)
    end

    @testset "VariableBandwidth — Nyström reconstruction matches in-sample embedding" begin
        # Loose: (K+Kᵀ)/2 in `fit` halves one-directional edges that `predict` sees raw;
        # measured 0.097 here (k=30 of n=80), 0.0011 on the n=1000 sphere.
        model = fit(DiffusionMap(; n_neighbors = 30, alpha = 0.5), X)
        Z_train = predict(model)
        Z_oos = predict(model, X)
        @test norm(Z_oos .- Z_train) / norm(Z_train) < 0.1
    end

    @testset "VariableBandwidth — bandwidth ρ varies spatially" begin
        model = fit(DiffusionMap(; n_neighbors = 15), X)
        @test std(model.pilot.ρ) > 0
    end

    @testset "VariableBandwidth — explicit epsilon bypasses BGH" begin
        model = fit(
            DiffusionMap(; bandwidth = VariableBandwidth(; epsilon = 1.0),
                n_neighbors = 15), X)
        @test model.method.bandwidth.epsilon == 1.0
        @test all(isfinite, predict(model))
    end

    @testset "VariableBandwidth — duplicate points: warns and floors instead of erroring" begin
        Xd = copy(X)
        Xd[:, 1:6] .= X[:, 1]    # 6 exact duplicates ⇒ ≥ k0-1 dupes for k0=4
        model = @test_logs (:warn, r"pilot bandwidth") match_mode=:any fit(
            DiffusionMap(; bandwidth = VariableBandwidth(k0 = 4), n_neighbors = 15), Xd)
        @test all(isfinite, predict(model))
        @test all(isfinite, predict(model, Xd[:, 1:1]))    # out-of-sample duplicate query
    end

    @testset "VariableBandwidth — all-duplicate data still errors clearly" begin
        Xall = repeat(X[:, 1], 1, 20)    # every column identical ⇒ no nonzero ρ0 anywhere
        @test_throws ArgumentError fit(
            DiffusionMap(; bandwidth = VariableBandwidth(k0 = 4), n_neighbors = 10), Xall)
    end

    @testset "VariableBandwidth — Float32" begin
        X32 = Float32.(X)
        model = fit(DiffusionMap(; n_neighbors = 15), X32)
        @test model isa DiffusionMapModel{Float32}
        @test model.method.alpha == Float32(-model.method.bandwidth.d / 4)
        @test eltype(predict(model, X32)) == Float32
        @test size(predict(model)) == (2, n)
    end

    # ── Bandwidth spec ──────────────────────────────────────────────────────────

    @testset "DiffusionMap — VariableBandwidth spec is resolved" begin
        dm = DiffusionMap(; bandwidth = VariableBandwidth(k0 = 6, d = 2), n_neighbors = 15)
        model = fit(dm, X)
        @test dm.alpha === nothing && dm.bandwidth.epsilon === nothing    # not mutated
        m = model.method
        @test (m.bandwidth.k0, m.bandwidth.beta, m.bandwidth.d) == (6, -0.5, 2.0)
        @test m.bandwidth.epsilon > 0
        @test m.alpha == -0.5
        # The same up to ARPACK's start vector, which changes between calls in one process.
        @test eigvals(fit(m, X)) ≈ eigvals(model) rtol = 1e-8
    end

    @testset "DiffusionMap — invalid bandwidth" begin
        @test_throws TypeError DiffusionMap(; bandwidth = :unknown)
    end

    # ── Argument validation ──────────────────────────────────────────────────────
    @testset "Validation" begin
        @test_throws ArgumentError DiffusionMap(; n_neighbors = 0)
        @test_throws ArgumentError DiffusionMap(; n_components = 0)
        @test_throws ArgumentError DiffusionMap(; t = -1)
        @test_throws ArgumentError DiffusionMap(; bandwidth = FixedBandwidth(), alpha = 1.5)
        @test DiffusionMap(; alpha = 1.5).alpha == 1.5    # unrestricted for VariableBandwidth
        @test_throws ArgumentError FixedBandwidth(; epsilon = 0)
        @test_throws ArgumentError VariableBandwidth(; k0 = 1)
        @test_throws ArgumentError VariableBandwidth(; d = -1)
        @test_throws ArgumentError fit(DiffusionMap(; n_neighbors = n), X)
        @test_throws ArgumentError fit(DiffusionMap(; n_components = n - 1), X)
        @test_throws DimensionMismatch predict(fit(DiffusionMap(), X), randn(n_vars + 1, 2))
    end
end
