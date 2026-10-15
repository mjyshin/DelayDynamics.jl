using DelayDynamics
using DelayDynamics.DiffusionMaps: DiffusionMap, FixedBwDiffusionMap, VariableBwDiffusionMap
using LinearAlgebra
using Random
using Statistics
using Test

@testset "DiffusionMaps" begin
    Random.seed!(1)
    n_vars, n = 4, 80
    X = randn(n_vars, n)

    # ── FixedBwDiffusionMap (Coifman & Lafon 2006) ──────────────────────────────
    @testset "FixedBwDiffusionMap — basic" begin
        model = fit(FixedBwDiffusionMap, X, 3; n_neighbors = 15)
        @test model isa FixedBwDiffusionMap
        @test model isa DiffusionMap
        @test indim(model) == n_vars
        @test outdim(model) == 3
        @test eltype(model) == eltype(X)
        @test size(model) == (n_vars, 3)
    end

    @testset "FixedBwDiffusionMap — predict shapes" begin
        model = fit(FixedBwDiffusionMap, X, 2; n_neighbors = 15)
        Z_train = predict(model)
        Z_oos = predict(model, X)
        @test size(Z_train) == (2, n)
        @test size(Z_oos) == (2, n)
        @test all(isfinite, Z_train)
        @test all(isfinite, Z_oos)
        @test all(>(0), std(Z_train; dims = 2))
        @test all(>(0), std(Z_oos; dims = 2))
    end

    @testset "FixedBwDiffusionMap — new points Nyström" begin
        model = fit(FixedBwDiffusionMap, X, 2; n_neighbors = 15)
        X_new = randn(n_vars, 7)
        Z_new = predict(model, X_new)
        @test size(Z_new) == (2, 7)
        @test all(isfinite, Z_new)
    end

    @testset "FixedBwDiffusionMap — eigenvalue order and Markov bound" begin
        model = fit(FixedBwDiffusionMap, X, 3; n_neighbors = 15)
        @test all(0 .< model.λ .< 1)
        @test issorted(model.λ; rev = true)
    end

    @testset "FixedBwDiffusionMap — alpha=0 means q_α = ones" begin
        model = fit(FixedBwDiffusionMap, X, 2; n_neighbors = 15, alpha = 0.0)
        @test all(≈(1.0), model.q_α)
    end

    @testset "FixedBwDiffusionMap — Float32" begin
        X32 = Float32.(X)
        model = fit(FixedBwDiffusionMap, X32, 3; n_neighbors = 15)
        @test eltype(model) == Float32
        Z32 = predict(model)
        @test eltype(Z32) == Float32
        @test size(Z32) == (3, n)
    end

    # ── VariableBwDiffusionMap (Berry & Harlim 2016) ────────────────────────────
    @testset "VariableBwDiffusionMap — basic" begin
        model = fit(VariableBwDiffusionMap, X, 3; n_neighbors = 15)
        @test model isa VariableBwDiffusionMap
        @test model isa DiffusionMap
        @test indim(model) == n_vars
        @test outdim(model) == 3
        @test eltype(model) == eltype(X)
        @test size(model) == (n_vars, 3)
    end

    @testset "VariableBwDiffusionMap — predict shapes" begin
        model = fit(VariableBwDiffusionMap, X, 2; n_neighbors = 15)
        Z_train = predict(model)
        Z_oos = predict(model, X)
        @test size(Z_train) == (2, n)
        @test size(Z_oos) == (2, n)
        @test all(isfinite, Z_train)
        @test all(isfinite, Z_oos)
        @test all(>(0), std(Z_train; dims = 2))
    end

    @testset "VariableBwDiffusionMap — new points Nyström" begin
        model = fit(VariableBwDiffusionMap, X, 2; n_neighbors = 15)
        X_new = randn(n_vars, 7)
        Z_new = predict(model, X_new)
        @test size(Z_new) == (2, 7)
        @test all(isfinite, Z_new)
    end

    @testset "VariableBwDiffusionMap — non-trivial eigenvalues in (-1,1)" begin
        model = fit(VariableBwDiffusionMap, X, 3; n_neighbors = 15)
        # Non-trivial eigenvalues of L̂ lie in (-1,1); sorted descending.
        @test all(-1 .< model.λ .< 1)
        @test issorted(model.λ; rev = true)
    end

    @testset "VariableBwDiffusionMap — Nyström reconstruction matches in-sample embedding" begin
        # predict(model) and predict(model, X) both use the same fitted λ/Ψ, so — absent a
        # stray self-term inflating the out-of-sample pilot density — reconstructing
        # the training points via the Nyström formula should closely track their
        # native in-sample embedding. alpha is pinned explicitly (rather than left at the
        # default) so this regression test stays focused on the self-term fix and
        # isn't sensitive to unrelated future changes to alpha's default.
        #
        # The 0.1 tolerance is loose because this configuration is deliberately extreme:
        # k=30 neighbours out of n=80 points means most k-NN edges are one-directional, and
        # `fit`'s `(K+Kᵀ)/2` halves every one of those while `predict` sees the raw kernel.
        # That asymmetry (documented on `predict(::VariableBwDiffusionMap, X)`) is inherent
        # to Nyström here and dominates the residual — measured 0.097. In a normal regime it
        # is far smaller: on the n=1000 sphere the same quantity is 0.0011.
        model = fit(VariableBwDiffusionMap, X, 2; n_neighbors = 30, alpha = 0.5)
        Z_train = predict(model)
        Z_oos = predict(model, X)
        @test norm(Z_oos .- Z_train) / norm(Z_train) < 0.1
    end

    @testset "VariableBwDiffusionMap — bandwidth ρ varies spatially" begin
        model = fit(VariableBwDiffusionMap, X, 2; n_neighbors = 15)
        @test std(model.ρ) > 0
    end

    @testset "VariableBwDiffusionMap — explicit epsilon bypasses BGH" begin
        model = fit(VariableBwDiffusionMap, X, 2; n_neighbors = 15, epsilon = 1.0)
        @test model.epsilon == 1.0
        @test all(isfinite, predict(model))
    end

    @testset "VariableBwDiffusionMap — duplicate points: warns and floors instead of erroring" begin
        Xd = copy(X)
        Xd[:, 1:6] .= X[:, 1]    # 6 exact duplicates ⇒ ≥ k0-1 dupes for k0=4
        model = @test_logs (:warn, r"pilot bandwidth") match_mode=:any fit(
            VariableBwDiffusionMap, Xd, 2; n_neighbors = 15, k0 = 4)
        @test all(isfinite, predict(model))
        @test all(isfinite, predict(model, Xd[:, 1:1]))    # out-of-sample duplicate query
    end

    @testset "VariableBwDiffusionMap — all-duplicate data still errors clearly" begin
        Xall = repeat(X[:, 1], 1, 20)    # every column identical ⇒ no nonzero ρ0 anywhere
        @test_throws ArgumentError fit(
            VariableBwDiffusionMap, Xall, 2; n_neighbors = 10, k0 = 4)
    end

    @testset "VariableBwDiffusionMap — Float32" begin
        X32 = Float32.(X)
        model = fit(VariableBwDiffusionMap, X32, 2; n_neighbors = 15)
        @test eltype(model) == Float32
        @test size(predict(model)) == (2, n)
    end

    # ── fit(DiffusionMap, ...) convenience dispatcher ───────────────────────────
    @testset "DiffusionMap dispatcher — default :variable" begin
        model = fit(DiffusionMap, X, 2; n_neighbors = 15)
        @test model isa VariableBwDiffusionMap
    end

    @testset "DiffusionMap dispatcher — kernel=:fixed" begin
        model = fit(DiffusionMap, X, 2; kernel = FixedBandwidth(), n_neighbors = 15)
        @test model isa FixedBwDiffusionMap
    end

    @testset "DiffusionMap dispatcher — invalid kernel" begin
        @test_throws TypeError fit(DiffusionMap, X, 2; kernel = :unknown)
    end

    # ── Argument validation ──────────────────────────────────────────────────────
    @testset "Validation — n_neighbors=0" begin
        @test_throws ArgumentError fit(FixedBwDiffusionMap, X, 2; n_neighbors = 0)
        @test_throws ArgumentError fit(VariableBwDiffusionMap, X, 2; n_neighbors = 0)
    end
end
