using DelayDynamics.ManifoldApproximations: align, spatial_median
using LinearAlgebra
using Random
using Test

# Moved from the removed ConsensusUMAP tests (they do not use UMAP).
@testset "align and spatial_median" begin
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

    @testset "spatial_median : repeated points and one outlier" begin
        # The spatial median of 5 copies of the same point is that point itself.
        v = [randn(3) for _ in 1:5]
        same_point = [v[1] for _ in 1:5]
        @test spatial_median(same_point) ≈ v[1]

        # Single outlier shouldn't pull the median much (breakdown 0.5).
        pts = [zeros(3) for _ in 1:9]
        push!(pts, fill(1000.0, 3))
        @test norm(spatial_median(pts)) < 1.0
    end

    @testset "spatial_median reaches a fixed point on Float32 input" begin
        Random.seed!(6)
        pts = [randn(Float32, 3) .+ 1000.0f0 for _ in 1:20]
        m = spatial_median(pts)
        @test eltype(m) == Float32
        @test spatial_median(pts; maxiter = 150) == m
        @test spatial_median(pts; maxiter = 151) == m
        @test m ≈ spatial_median([Float64.(p) for p in pts]) rtol = 1.0e-6
    end
end
