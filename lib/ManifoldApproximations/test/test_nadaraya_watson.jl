using ManifoldApproximations
using ManifoldApproximations: NadarayaWatson, NadarayaWatsonModel, UMAP, fit, predict
using LinearAlgebra
using Random
using Statistics
using Test

const MA = ManifoldApproximations

# Brute-force reference, independent of the k-NN tree: training inputs `P` and queries `Q`,
# all in Float64, without the nearest-distance shift.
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

@testset "NadarayaWatson" begin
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

    @testset "fit to an embedding: matches the formula in the input space" begin
        model = fit(PaCMAP(; n_neighbors = 8), X; rng = Xoshiro(1))
        Y = predict(model)
        ref, h = _nw_reference(X, X_new, Y, 10)
        nw = fit(NadarayaWatson(; n_neighbors = 10), X, Y)
        @test nw isa NadarayaWatsonModel{Float64}
        @test size(nw) == (4, 2) && size(nw, 1) == 4
        @test nw.n_neighbors == 10 && nw.bandwidth ≈ h
        Y_new = predict(nw, X_new)
        @test size(Y_new) == (2, 20) && eltype(Y_new) == Float64
        @test Y_new≈ref rtol=1e-10
        # A given bandwidth equals the computed one when it has the same value.
        @test predict(fit(NadarayaWatson(; n_neighbors = 10, bandwidth = h), X, Y), X_new)≈Y_new rtol=1e-12
        # A different bandwidth changes the result, as the formula says.
        ref2, _ = _nw_reference(X, X_new, Y, 10; h = 0.1)
        @test predict(fit(NadarayaWatson(; n_neighbors = 10, bandwidth = 0.1), X, Y), X_new)≈ref2 rtol=1e-10
        # Deterministic, and the vector form agrees.
        @test predict(nw, X_new) == Y_new
        @test predict(nw, X_new[:, 3]) == Y_new[:, 3]
        # The model keeps its own copy of the outputs.
        Y[1, 1] = 1e6
        @test predict(nw, X_new) == Y_new
    end

    @testset "any outputs, any method, Float32" begin
        # Not tied to an embedding: any outputs, one column per input.
        V = randn(Xoshiro(10), 3, 150)
        ref, _ = _nw_reference(X, X_new, V, 12)
        @test predict(fit(NadarayaWatson(; n_neighbors = 12), X, V), X_new)≈ref rtol=1e-10
        um = fit(UMAP(; n_epochs = 30), X; rng = Xoshiro(7))
        ref, _ = _nw_reference(X, X_new, um.Y, 12)
        @test predict(fit(NadarayaWatson(; n_neighbors = 12), X, predict(um)), X_new)≈ref rtol=1e-10
        X32 = Float32.(X)
        lm = fit(LocalMAP(; n_neighbors = 8), X32; rng = Xoshiro(2))
        nw32 = fit(NadarayaWatson(), X32, predict(lm))
        ref, _ = _nw_reference(X32, Float32.(X_new), lm.Y, 15)
        Y32 = predict(nw32, X_new)
        @test eltype(Y32) == Float32
        @test Y32≈ref rtol=1e-4
        # D > 100: the input space itself
        Xw, Xw_new = randn(Xoshiro(4), 120, 80), randn(Xoshiro(5), 120, 5)
        pw = fit(PaCMAP(), Xw; rng = Xoshiro(6))
        ref, _ = _nw_reference(Xw, Xw_new, pw.Y, 7)
        @test predict(fit(NadarayaWatson(; n_neighbors = 7), Xw, predict(pw)), Xw_new)≈ref rtol=1e-8
    end

    @testset "properties" begin
        Y = predict(fit(PaCMAP(; n_neighbors = 8), X; rng = Xoshiro(1)))
        nw = fit(NadarayaWatson(), X, Y)
        # Convex combinations: inside the bounding box of the training outputs.
        Y_far = predict(nw, 100 .* randn(Xoshiro(9), 4, 10))
        @test all(isfinite, Y_far)    # the shift prevents 0/0 far from the data
        box = extrema(Y; dims = 2)    # one (min, max) per row
        @test all(first.(box) .- 1e-9 .≤ Y_far .≤ last.(box) .+ 1e-9)
        # k = 1 returns the nearest training point's output.
        nw1 = fit(NadarayaWatson(; n_neighbors = 1, bandwidth = 1.0), X, Y)
        @test predict(nw1, X[:, 1:5]) == Y[:, 1:5]
    end

    @testset "errors and clamping" begin
        Y = randn(Xoshiro(11), 2, 150)
        nw = fit(NadarayaWatson(), X, Y)
        @test_throws DimensionMismatch predict(nw, randn(3, 2))
        @test_throws ArgumentError predict(nw, fill(NaN, 4, 2))
        @test_throws DimensionMismatch fit(NadarayaWatson(), X, Y[:, 1:10])
        @test_throws ArgumentError fit(NadarayaWatson(), fill(NaN, 4, 150), Y)
        small = @test_logs (:warn, r"n_neighbors=50") fit(
            NadarayaWatson(; n_neighbors = 50), X[:, 1:12], Y[:, 1:12])
        @test small.n_neighbors == 11 && small.bandwidth > 0
        @test_logs predict(small, X_new)    # clamped once at fit, no warning per call
        @test all(isfinite, predict(small, X_new))
        @test_throws ArgumentError MA._median_knn_distance(MA._build_tree(zeros(2, 5)), 2)
        # Mostly duplicate points: a zero median falls back to the positive distances.
        P = repeat([0.0 1.0 3.0; 0.0 0.0 0.0]; inner = (1, 3))    # 3 copies of 3 points
        @test MA._median_knn_distance(MA._build_tree(P), 3) == 1.0
    end
end
