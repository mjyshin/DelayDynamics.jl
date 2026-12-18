# Inference. The fitted type holds a k-NN tree whose type depends on the input dimension, a
# run-time value, so `fit` is checked only against the abstract result type; `predict` is
# inferred exactly.
using ManifoldApproximations
using Random
using Test

@testset "inference at $T" for T in (Float32, Float64)
    X = T.(randn(Xoshiro(1), 4, 60))
    Xn = T.(randn(Xoshiro(2), 4, 5))
    for m in (PaCMAP(; num_iters = (5, 5, 5)), LocalMAP(; num_iters = (5, 5, 5)),
        UMAP(; n_epochs = 5))
        r = @inferred ManifoldApproximation fit(m, X; rng = Xoshiro(3))
        @test (@inferred predict(r, Xn)) isa Matrix{T}
    end
    nw = fit(NadarayaWatson(), X, T.(randn(Xoshiro(4), 2, 60)))
    @test (@inferred predict(nw, Xn)) isa Matrix{T}
end
