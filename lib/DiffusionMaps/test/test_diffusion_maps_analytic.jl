using DiffusionMaps
using LinearAlgebra
using Random
using Statistics
using SpecialFunctions: erfinv
using Test

# Analytic-recovery regression tests, mirroring the validation figures in the source
# papers themselves (Coifman & Lafon 2006; Berry & Harlim 2016): fit on data whose true
# diffusion-map eigenfunctions are known in closed form, and check the fitted embedding
# recovers them (up to the usual sign/rotation ambiguity of eigenvectors). These protect
# against silent regressions in the core recipe that unit tests on random data cannot
# catch (shape/finiteness checks pass even for a wrong operator).

# Least-squares R² of the best linear map from `embedding` (N×r, r≥p) onto `target`
# (N×p): 1 means the target lies exactly in the embedding's column space (up to an
# affine map), which is the right notion of "recovered" for a set of eigenfunctions that
# are only defined up to sign, scale, and (for a degenerate eigenspace) rotation.
function _subspace_r2(target::AbstractMatrix, embedding::AbstractMatrix)
    Xd = [ones(size(embedding, 1)) embedding]
    coef = Xd \ target
    pred = Xd * coef
    ss_res = sum(abs2, target .- pred)
    ss_tot = sum(abs2, target .- mean(target; dims = 1))
    return 1 - ss_res / ss_tot
end

@testset "Analytic recovery" begin
    @testset "Non-uniform circle recovers (cos θ, sin θ)" begin
        # θ ~ q(θ) = (2+cos θ)/(4π) via inverse-CDF on a deterministic grid (Berry &
        # Harlim 2016, Fig. 6 setup) — the same dataset as the VBDM.m parity fixture.
        N = 300
        Ngrid = 20_000
        θgrid = range(0, 2π; length = Ngrid)
        qgrid = (2 .+ cos.(θgrid)) ./ (4π)
        Fgrid = cumsum(qgrid) .* step(θgrid)
        Fgrid ./= Fgrid[end]
        u = ((1:N) .- 0.5) ./ N
        θ = similar(collect(u), Float64)
        for (i, ui) in enumerate(u)
            j = clamp(searchsortedfirst(Fgrid, ui), 2, Ngrid)
            θ[i] = θgrid[j - 1] +
                   (θgrid[j] - θgrid[j - 1]) * (ui - Fgrid[j - 1]) /
                   (Fgrid[j] - Fgrid[j - 1])
        end
        X = permutedims([cos.(θ) sin.(θ)])    # 2×N
        target = [cos.(θ) sin.(θ)]              # N×2

        for bw in (FixedBandwidth(), VariableBandwidth())
            model = fit(DiffusionMap(; n_components = 2, bandwidth = bw, n_neighbors = 30), X)
            Ψ = permutedims(predict(model))
            @test _subspace_r2(target, Ψ) > 0.95
        end

        # Closed-form eigenvalue check for the FIXED-bandwidth kernel. Unlike
        # VariableBandwidth, it has no VBDM.m parity fixture (see
        # test_diffusion_maps_vbdm_parity.jl and fixtures/README.md — building one needs
        # Octave and is tracked as follow-up work), so this stands in as the only
        # quantitative check on its operator.
        #
        # At alpha=1 (Laplace-Beltrami) the limit operator is the plain Laplacian on S¹ *for
        # any sampling density*, whose eigenfunctions are cos kθ, sin kθ with eigenvalues
        # -k². C&L's Markov eigenvalues are therefore λ_k ≈ 1 - (epsilon/4)k², k = 1,1,2,2 — so
        # the *ratios* (1-λ)/(1-λ₁) are 1, 4, 4, independent of epsilon and of the density.
        # Measured 1.011 and 3.976; the tolerances below are ~4× the observed finite-N
        # discretization error, so this is a regression guard on the operator, not a
        # convergence test.
        model_fx = fit(
            DiffusionMap(; n_components = 4, bandwidth = FixedBandwidth(),
                n_neighbors = 30, alpha = 1.0),
            X)
        gaps = 1 .- eigvals(model_fx)
        @test isapprox(gaps[2] / gaps[1], 1.0; atol = 0.08)    # degenerate pair (cos θ, sin θ)
        @test isapprox(gaps[3] / gaps[1], 4.0; atol = 0.4)     # k=2 mode: (1-λ) scales as k²
    end

    @testset "Non-uniform sphere recovers (x, y, z)" begin
        # Non-isotropic Gaussian projected onto S² (Berry & Harlim 2016, Fig. 7 setup).
        # A fixed (not random) anisotropic transform, for a reproducible test.
        Random.seed!(2)
        N = 1000
        Σsqrt = [1.0 0.0 0.0; 0.3 1.4 0.0; 0.2 0.1 2.0]
        G = Σsqrt * randn(3, N)
        X = G ./ sqrt.(sum(abs2, G; dims = 1))    # 3×N, on the unit sphere
        target = permutedims(X)                    # N×3

        for bw in (FixedBandwidth(), VariableBandwidth())
            model = fit(DiffusionMap(; n_components = 3, bandwidth = bw, n_neighbors = 40), X)
            Ψ = permutedims(predict(model))
            @test _subspace_r2(target, Ψ) > 0.95
        end
    end

    @testset "Ornstein-Uhlenbeck line recovers Hermite H₃" begin
        # Berry & Harlim 2016, Fig. 1-4: the paper's headline non-compact example. Data
        # sampled from the invariant (standard normal) measure of dx=-x dt+√2 dW via a
        # deterministic "nice" grid (inverse-CDF on a uniform grid, as in the paper),
        # which keeps the test's variance low without needing a very large N.
        #
        # VariableBandwidth is expected to recover H₃(x) ∝ x³-3x noticeably better
        # than FixedBandwidth here — this is literally the paper's motivating
        # example for why variable-bandwidth kernels exist on unbounded manifolds. A much
        # larger, randomly-sampled N shows a starker contrast in the paper (their Fig. 2/4,
        # N=20000) than reproduced here; that regime pushes the BGH-selected ε small enough
        # that ARPACK needs many more iterations to converge, so it's not exercised in this
        # (CI-speed-conscious) test.
        N = 500
        u = ((1:N) .- 0.5) ./ N
        x = sqrt(2) .* erfinv.(2 .* u .- 1)
        X = reshape(x, 1, N)
        H3 = (x .^ 3 .- 3 .* x) ./ sqrt(6)

        best_corr = Dict{Any, Float64}()
        models = Dict{Any, Any}()
        for bw in (FixedBandwidth(), VariableBandwidth())
            model = fit(DiffusionMap(; n_components = 3, bandwidth = bw, n_neighbors = 50), X)
            models[bw] = model
            Ψ = permutedims(predict(model))
            cors = [cor(Ψ[:, j], H3) for j in 1:3]
            best_corr[bw] = maximum(abs, cors)
        end
        # H₃ is the 3rd nontrivial eigenfunction — recovered in the right slot by the
        # variable-bandwidth kernel only.
        model_vb = models[VariableBandwidth()]
        Ψ_vb = permutedims(predict(model_vb))
        @test argmax(abs.([cor(Ψ_vb[:, j], H3) for j in 1:3])) == 3
        @test best_corr[VariableBandwidth()] > 0.8
        @test best_corr[VariableBandwidth()] > best_corr[FixedBandwidth()]

        # WHY the fixed-bandwidth kernel fails here, asserted rather than assumed. The
        # median-heuristic epsilon is set by the dense bulk (epsilon = 8.5e-3), while the two extreme
        # samples sit x = ±3.09 with a nearest-neighbour gap of 0.34 — kernel weight
        # exp(-d²/epsilon) = 9.7e-7. Those points are effectively their own components of the
        # k-NN graph, so the leading "non-trivial" eigenpairs are component indicators
        # localized on them (λ = 1 - 9.6e-7; participation ratio 2.0 out of N=500), not
        # geometric coordinates. This is exactly the non-compact failure mode variable
        # bandwidths exist to remove (Berry & Harlim 2016, Figs. 1-4) and exactly the
        # degeneracy `spectral_decomp` warns about.
        Ψ1 = eigvecs(models[FixedBandwidth()])[:, 1]
        w = Ψ1 ./ norm(Ψ1)
        participation = 1 / sum(w .^ 4)    # ≈ number of effectively occupied samples
        @test participation < 10           # measured 2.0; a delocalized mode would be O(N)
    end
end
