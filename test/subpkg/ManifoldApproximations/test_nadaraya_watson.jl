using DelayDynamics.ManifoldApproximations
using DelayDynamics.ManifoldApproximations: NadarayaWatson, UMAP, fit, predict
using LinearAlgebra
using Random
using Statistics
using Test

const MA = ManifoldApproximations

# Brute-force reference, independent of the k-NN tree: training points `P` and queries `Q`
# in the method's neighbor space, all in Float64, without the nearest-distance shift.
function _nw_reference(P, Q, Y, k; h = nothing)
    P, Q, Y = Float64.(P), Float64.(Q), Float64.(Y)
    n = size(P, 2)
    if isnothing(h)
        d_train = Float64[]
        for i in 1:n
            d = [norm(P[:, i] - P[:, j]) for j in 1:n if j != i]
            append!(d_train, partialsort(d, 1:k))
        end
        h = median(d_train)
    end
    out = zeros(size(Y, 1), size(Q, 2))
    for j in axes(Q, 2)
        d = [norm(Q[:, j] - P[:, i]) for i in 1:n]
        nn = partialsortperm(d, 1:k)
        w = exp.(-d[nn] .^ 2 ./ (2h^2))
        out[:, j] = Y[:, nn] * (w ./ sum(w))
    end
    return out, h
end

@testset "NadarayaWatson predict" begin
    rng = Xoshiro(3)
    X = randn(rng, 4, 150)
    X_new = randn(rng, 4, 20)

    @testset "constructor" begin
        alg = NadarayaWatson()
        @test alg.n_neighbors == 15 && alg.bandwidth === nothing
        @test NadarayaWatson(; n_neighbors = 5, bandwidth = 2).bandwidth === 2.0
        @test_throws ArgumentError NadarayaWatson(; n_neighbors = 0)
        @test_throws ArgumentError NadarayaWatson(; bandwidth = 0)
        @test_throws ArgumentError NadarayaWatson(; bandwidth = -1.0)
    end

    @testset "PaCMAP: matches the formula in the scaled space" begin
        model = fit(PaCMAP, X; rng = Xoshiro(1), n_neighbors = 8)
        g = model.prepared
        @test g.proj === nothing
        Q = (X_new .- g.xmin) ./ g.xmax .- g.center
        ref, h = _nw_reference(g.Xp, Q, model.Y, 10)
        Y_new = predict(model, X_new, NadarayaWatson(; n_neighbors = 10))
        @test size(Y_new) == (2, 20)
        @test eltype(Y_new) == eltype(model.Y)
        @test Y_new≈ref rtol=1e-10
        # A given bandwidth equals the computed one when it has the same value.
        @test predict(model, X_new, NadarayaWatson(; n_neighbors = 10, bandwidth = h))≈Y_new rtol=1e-12
        # The model form computes the same bandwidth once.
        alg = NadarayaWatson(model; n_neighbors = 10)
        @test alg.n_neighbors == 10 && alg.bandwidth ≈ h
        @test predict(model, X_new, alg)≈Y_new rtol=1e-12
        # The scaled space is a uniform scale and shift of the raw space, so the result equals
        # the raw-space surrogate of the main package.
        ref_raw, _ = _nw_reference(X, X_new, model.Y, 10)
        @test Y_new≈ref_raw rtol=1e-8
        # A different bandwidth changes the result, as the formula says.
        ref2, _ = _nw_reference(g.Xp, Q, model.Y, 10; h = 0.1)
        @test predict(model, X_new, NadarayaWatson(; n_neighbors = 10, bandwidth = 0.1))≈ref2 rtol=1e-10
        # Deterministic, and the vector form agrees.
        @test predict(model, X_new, NadarayaWatson(; n_neighbors = 10)) == Y_new
        @test predict(model, X_new[:, 3], NadarayaWatson(; n_neighbors = 10)) == Y_new[:, 3]
    end

    @testset "LocalMAP and Float32" begin
        X32 = Float32.(X)
        model = fit(LocalMAP, X32; rng = Xoshiro(2), n_neighbors = 8)
        g = model.prepared
        Q = (Float32.(X_new) .- g.xmin) ./ g.xmax .- g.center
        ref, _ = _nw_reference(g.Xp, Q, model.Y, 15)
        Y_new = predict(model, X_new, NadarayaWatson())
        @test eltype(Y_new) == Float32
        @test Y_new≈ref rtol=1e-4
    end

    @testset "PaCMAP D>100: the PCA space" begin
        Xw = randn(Xoshiro(4), 120, 80)
        Xw_new = randn(Xoshiro(5), 120, 5)
        model = fit(PaCMAP, Xw; rng = Xoshiro(6))
        g = model.prepared
        @test g.proj !== nothing
        ref, _ = _nw_reference(g.Xp, g.proj * (Xw_new .- g.center), model.Y, 7)
        @test predict(model, Xw_new, NadarayaWatson(; n_neighbors = 7))≈ref rtol=1e-8
    end

    @testset "UMAP: the raw space" begin
        model = fit(UMAP, X; rng = Xoshiro(7), n_epochs = 30)
        ref, _ = _nw_reference(X, X_new, model.Y, 12)
        @test predict(model, X_new, NadarayaWatson(; n_neighbors = 12))≈ref rtol=1e-10
    end

    @testset "Consensus: the consensus layout" begin
        model = fit(Consensus(PaCMAP(; n_neighbors = 8), 3), X; rng = Xoshiro(8))
        g = model.prepared
        Q = (X_new .- g.xmin) ./ g.xmax .- g.center
        ref, _ = _nw_reference(g.Xp, Q, model.Y, 10)
        @test predict(model, X_new, NadarayaWatson(; n_neighbors = 10))≈ref rtol=1e-10
    end

    @testset "properties" begin
        model = fit(PaCMAP, X; rng = Xoshiro(1), n_neighbors = 8)
        # Convex combinations: inside the bounding box of the training embedding.
        far = 100 .* randn(Xoshiro(9), 4, 10)
        Y_far = predict(model, far, NadarayaWatson())
        @test all(isfinite, Y_far)    # the shift prevents 0/0 far from the data
        box = extrema(model.Y; dims = 2)    # one (min, max) per row
        @test all(first.(box) .- 1e-9 .≤ Y_far .≤ last.(box) .+ 1e-9)
        # k = 1 returns the nearest training point's embedding.
        Y1 = predict(model, X[:, 1:5], NadarayaWatson(; n_neighbors = 1, bandwidth = 1.0))
        @test Y1 == model.Y[:, 1:5]
    end

    @testset "errors and clamping" begin
        model = fit(PaCMAP, X; rng = Xoshiro(1), n_neighbors = 8)
        @test_throws DimensionMismatch predict(model, randn(3, 2), NadarayaWatson())
        @test_throws ArgumentError predict(model, fill(NaN, 4, 2), NadarayaWatson())
        small = fit(PaCMAP, X[:, 1:12]; rng = Xoshiro(1), n_neighbors = 3)
        Y = @test_logs (:warn, r"n_neighbors=50") predict(small, X_new,
            NadarayaWatson(; n_neighbors = 50))
        @test all(isfinite, Y)
        alg = @test_logs (:warn, r"n_neighbors=50") NadarayaWatson(small; n_neighbors = 50)
        @test alg.n_neighbors == 11 && alg.bandwidth > 0
        @test_logs predict(small, X_new, alg)    # clamped once, no warning per call
        @test_throws ArgumentError MA._median_knn_distance(MA._build_tree(zeros(2, 5)), 2)
        # Mostly duplicate points: a zero median falls back to the positive distances.
        P = repeat([0.0 1.0 3.0; 0.0 0.0 0.0]; inner = (1, 3))    # 3 copies of 3 points
        @test MA._median_knn_distance(MA._build_tree(P), 3) == 1.0
    end
end
