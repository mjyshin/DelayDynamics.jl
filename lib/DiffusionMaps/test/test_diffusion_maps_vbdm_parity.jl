using DiffusionMaps
using DelimitedFiles
using LinearAlgebra
using Statistics
using Test

# Numerical parity against Tyrus Berry's own reference implementation (VBDM.m, run in
# Octave), independent of the paper-derivation cross-checks already in fit.jl's source
# comments. See test/fixtures/README.md for exactly how the fixture was produced
# and why no MATLAB/Octave source is vendored into this repo.
#
# METHODOLOGY (applies to every fixture in this file, and to any fixture added later):
# recreate the same example manifold in MATLAB/Octave and in Julia, run the reference and
# the port on identical inputs with **identical neighbour semantics**, and compare the
# **physically meaningful** quantity at a **stated, justified** tolerance.
#
# `epsilon` and `d` are pinned to the fixture's values rather than left to auto-BGH: this keeps
# the comparison focused on the core kernel/normalization recipe (the thing being
# validated), rather than on whether two independently-run BGH sweeps pick the exact same
# bandwidth (they should be close, but that is a separate check — see below).
#
# Eigenvalues are compared in this package's RAW matrix-eigenvalue convention
# (`1 + ε·μ`, close to 1), not VBDM.m's own returned convention, which additionally
# rescales by `^(1/ε)` (VBDM.m:118) to map to time-1 diffusion eigenvalues. That rescaling
# is numerically ill-conditioned here (`1/ε ≈ 630`, so it amplifies tiny floating-point
# differences enormously) and fit.jl deliberately does not replicate it (see its Step 13
# comment) — so the fixture stores the rescaling *inverted* back to the raw convention.
@testset "VariableBandwidth — numerical parity with reference VBDM.m (Octave)" begin
    dir = joinpath(@__DIR__, "fixtures")
    X_ref = readdlm(joinpath(dir, "circle_x_ref.csv"), ',')      # N×2, points as rows
    Ψ_ref = readdlm(joinpath(dir, "circle_psi_ref.csv"), ',')     # N×3, trivial pair dropped
    λ_ref = vec(readdlm(joinpath(dir, "circle_lambda_ref.csv"), ','))
    ϵ_ref = 0.00158643046163327
    k0, d_ref, r = 8, 1.0, 3

    # NEIGHBOUR-SEMANTICS MISMATCH, stated rather than hidden: `circle_meta.txt` records
    # `k = 30`, but `VBDM.m`'s `knnCPU(x,x,k)` returns the query point itself in column 1,
    # so its `k = 30` means **29 genuine neighbours**. This package's `n_neighbors` counts
    # non-self neighbours only (fit's `allknn` excludes self by index), so the matching
    # value here is 29, not 30. Regenerating the fixture at `k = 31` would paper over the
    # mismatch and put `circle_meta.txt` at odds with the reference's own convention.
    # Measured cost of getting this wrong: 1.1e-4 in `1-λ` — negligible next to the bug
    # below, but 10⁸× above the true parity floor, so it would mask later regressions.
    k = 29

    X = permutedims(X_ref)    # 2×N, this package's n_in × n convention

    model = fit(
        DiffusionMap(; n_components = r, n_neighbors = k,
            bandwidth = VariableBandwidth(; k0, d = d_ref, beta = -0.5, epsilon = ϵ_ref)),
        X)

    @test model.method.bandwidth.epsilon == ϵ_ref

    # Compare the GENERATOR eigenvalues μ = (λ-1)/ε, not λ itself. With ε ≈ 1.6e-3 every
    # λ ≈ 0.998, so a 17 % error in μ shows up as only 2.7e-4 in λ — inside any rtol a raw
    # λ comparison could plausibly use, which is exactly how a ~20 % operator bias survived
    # multiple review passes here. μ is also the physically meaningful quantity: λ = 1 + εμ
    # and μ is the eigenvalue of the limiting generator.
    #
    # Tolerance: a faithful port of VBDM.m reproduces this fixture to 1.2e-12 relative on μ,
    # so rtol = 1e-3 leaves ~10⁹× of headroom for k-d-tree tie-breaking and BLAS ordering
    # differences, while being 170× tighter than the ~0.17 bias it must catch.
    μ = (eigvals(model) .- 1) ./ ϵ_ref
    μ_ref = (λ_ref .- 1) ./ ϵ_ref
    @test isapprox(μ, μ_ref; rtol = 1e-3)

    # Compare the raw eigenvectors `eigvecs(model)`, not `predict(model)`. The fixture holds
    # VBDM.m's eigenvector matrix `q(:,2:end)` with no eigenvalue weighting, whereas
    # `predict` applies `λ^t` — which at t=1 rescales mode j by λⱼ and so puts a floor of
    # exactly `1-λⱼ` (here 1.6e-3 … 6.4e-3) under any relative-error comparison. Comparing
    # `predict(model)` against the fixture therefore measures the `t` convention, not
    # eigenvector parity, and cannot be tightened below ~1e-2 however correct the port is.
    # Measured against `eigvecs(model)`: 2.7e-12 (the same floor as μ above).
    for j in 1:r
        c = cor(eigvecs(model)[:, j], Ψ_ref[:, j])
        @test abs(c) > 0.995    # matches up to an overall sign (fix_signs! convention)
        rel = norm(eigvecs(model)[:, j] .- sign(c) .* Ψ_ref[:, j]) / norm(Ψ_ref[:, j])
        @test rel < 1e-3        # measured 2.7e-12 for a faithful port
    end

    # Secondary check: an independent BGH sweep on the same data (pinning neither epsilon nor d)
    # should land on the same bandwidth VBDM.m selected, and should recover the circle's
    # true intrinsic dimension. This is the only place the auto-BGH path (both stages, plus
    # the alpha = -d/4 default keyed off d̂) is checked against the reference at all.
    model_auto = fit(
        DiffusionMap(; n_components = r, n_neighbors = k,
            bandwidth = VariableBandwidth(; k0, beta = -0.5)),
        X)
    @test isapprox(model_auto.method.bandwidth.epsilon, ϵ_ref; rtol = 0.2)
    @test isapprox(model_auto.method.bandwidth.d, 1.0; atol = 0.05)    # measured d̂ = 1.0010, stable
end
