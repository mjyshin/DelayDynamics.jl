using ManifoldApproximations: align, _geometric_median
using LinearAlgebra
using Random
using Test

# Moved from the removed ConsensusUMAP tests (they do not use UMAP).
@testset "align and _geometric_median" begin
    @testset "align recovers a known rotation exactly" begin
        # With no noise, align(X_src, R0*X_src) must recover R0*X_src to float
        # precision. This pins down the *direction* of the Procrustes rotation
        # (a transposed/inverted rotation would leave a large residual instead).
        Random.seed!(5)
        for (d, n) in ((2, 20), (3, 30), (5, 15))
            X_src = randn(d, n)
            R0 = Matrix(qr(randn(d, d)).Q)
            det(R0) < 0 && (R0[:, end] .*= -1)    # ensure a proper rotation
            X_tgt = R0 * X_src
            X_aligned = align(X_src, X_tgt)
            @test X_aligned ≈ X_tgt atol=1e-10
        end
    end

    @testset "_geometric_median: repeated points and one outlier" begin
        # The median of 5 copies of one point is that point
        v = randn(3)
        @test _geometric_median([v for _ in 1:5]) ≈ v
        # One outlier barely moves it (breakdown point 0.5), for vectors and matrices
        pts = [zeros(3) for _ in 1:9]
        push!(pts, fill(1000.0, 3))
        @test norm(_geometric_median(pts)) < 1.0
        Ms = [zeros(2, 3) for _ in 1:9]
        push!(Ms, fill(1000.0, 2, 3))
        @test norm(_geometric_median(Ms)) < 1.0
    end
end
