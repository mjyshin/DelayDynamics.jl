using DiffusionMaps
using DelimitedFiles
using LinearAlgebra
using Statistics
using Test

# Numerical parity on a non-uniformly sampled Swiss roll, against BOTH reference
# implementations at once: pyDiffMap 0.2.0.1 for `FixedBandwidth` and Tyrus Berry's
# `VBDM.m` (Octave) for `VariableBandwidth`. See test/fixtures/README.md for
# exactly how the fixture was produced, why no reference source is vendored into this repo,
# and the measured agreement this file's tolerances are derived from.
#
# This is the same kind of fixture as the circle in `test_diffusion_maps_vbdm_parity.jl`,
# on a harder manifold: d = 2 rather than 1, N = 1500 rather than 300, a 39× contrast in
# sampling density per unit area, and — for the variable-bandwidth case — `epsilon`, `ϵ₀` and `d`
# all chosen by the *reference's* own BGH sweep rather than pinned to a known truth.
#
# METHODOLOGY (identical to the circle fixture's): recreate the same example manifold in
# the reference language and in Julia, run both on identical inputs with **identical
# neighbour semantics**, and compare the **physically meaningful** quantity at a **stated,
# justified** tolerance. `epsilon` (and `d`, for the variable-bandwidth kernel) is pinned to the
# reference's own value on both sides, so the comparison isolates the kernel and
# normalization recipe from bandwidth-selection differences; the automatic path is then
# checked separately, at the end.
#
# WHY THIS TEST COMPARES ABSOLUTE EIGENVALUES, AND MUST NEVER BE RELAXED TO RATIOS.
# `test_diffusion_maps_analytic.jl` checks the closed-form eigenvalue *ratios*
# `(1-λ)/(1-λ₁)`. That check cannot catch the bug class this fixture exists for, and this
# was measured, not assumed. Omitting the kernel self-loop `K(xᵢ,xᵢ) = 1` biases the
# generator eigenvalues here by 45–58 % (fixed bandwidth) and 30 % (variable bandwidth),
# but it is close to a *uniform rescale* of the spectrum, so it perturbs the O(epsilon)
# finite-bandwidth bias in a way that partly cancels it at this epsilon. With the self-loop
# omitted, `FixedBandwidth` at alpha=1.0 produced μ ratios 1 : 4.12 : 9.40 : 16.90 — CLOSER to the
# roll's analytic 1 : 4 : 9 : 16 than the correct code's 1 : 3.80 : 8.42 : 14.83, while
# being 58 % wrong in absolute terms. Every ratio-, eigenvector-shape- or
# embedding-geometry-based test passes on the buggy code, and one of them prefers it. Only
# an absolute cross-implementation eigenvalue comparison discriminates.
@testset "Swiss roll — numerical parity with pyDiffMap and reference VBDM.m (Octave)" begin
    dir = joinpath(@__DIR__, "fixtures")
    X_ref = readdlm(joinpath(dir, "swissroll_x_ref.csv"), ',')    # N×3, points as rows
    X = permutedims(X_ref)                                        # 3×N, this package's n_in × n
    r = 4

    # NEIGHBOUR-SEMANTICS MISMATCH, stated rather than hidden — and here it applies to
    # *both* references. `swissroll_meta.txt` records `k = 26`, which is what was passed to
    # `VBDM.m` (whose `knnCPU(x,x,k)` returns the query point itself in column 1) and to
    # pyDiffMap (whose `kneighbors_graph(Y=self.data, ...)` likewise includes the query
    # point, at an explicit zero distance that becomes `K_ii = exp(0) = 1`). Both `k`s
    # therefore mean 25 GENUINE neighbours. This package's `n_neighbors` counts non-self
    # neighbours only (fit's `allknn` excludes self by index), so the matching value is 25.
    # Measured cost of getting this wrong on this dataset: ~4 % in μ — small enough to be
    # mistaken for tolerance, large enough to mask a later regression.
    k = 25

    # Compare the GENERATOR eigenvalues μ = (λ-1)/epsilon, not λ itself. Every λ in this fixture
    # is within 4e-3 of 1, so a relative comparison on λ would report ~1e-4 agreement even
    # for an operator that is 50 % wrong — which is exactly how the missing-self-loop bias
    # survived several review passes. μ is the eigenvalue of the limiting generator, and
    # since epsilon is pinned identically on both sides of every comparison below, relative error
    # in μ is identical to relative error in the spectral gap (1-λ).
    generator_evals(λ, epsilon) = (λ .- 1) ./ epsilon

    ## FixedBandwidth vs pyDiffMap ##
    #
    # epsilon is PINNED at 1.0 on both sides: pyDiffMap's kernel is `exp(-d²/(4·eps_py))` and
    # this package's is `exp(-d²/epsilon)`, so epsilon = 4·eps_py = 4·0.25. eps_py = 0.25 was chosen
    # (not auto-tuned) because pyDiffMap's own BGH picks a degenerate 2⁻⁴ on this dataset —
    # see fixtures/README.md for the sweep. Both alpha values the two libraries share an
    # interpretation of are covered: 0.5 (Fokker-Planck, this package's default) and 1.0
    # (Laplace-Beltrami).
    ϵ_fixed = 1.0
    @testset "FixedBandwidth vs pyDiffMap, alpha = $alpha" for alpha in (0.5, 1.0)
        λ_ref = vec(readdlm(joinpath(dir, "swissroll_py_lambda_ref_a$(alpha).csv"), ','))
        Ψ_ref = readdlm(joinpath(dir, "swissroll_py_psi_ref_a$(alpha).csv"), ',')

        model = fit(
            DiffusionMap(; n_components = r,
                bandwidth = FixedBandwidth(; epsilon = ϵ_fixed), n_neighbors = k, alpha, t = 1),
            X)
        @test model.method.bandwidth.epsilon == ϵ_fixed

        # Tolerance: this fixture is reproduced to 1.4e-11 relative on μ, so rtol = 1e-3
        # leaves ~10⁸× of headroom for k-d-tree tie-breaking and BLAS/eigensolver ordering
        # differences across platforms, while being ~450× tighter than the 0.45–0.58 bias
        # it must catch.
        μ = generator_evals(eigvals(model), ϵ_fixed)
        μ_ref = generator_evals(λ_ref, ϵ_fixed)
        @test isapprox(μ, μ_ref; rtol = 1e-3)

        # Compare the raw eigenvectors `eigvecs(model)`, not `predict(model)` — `predict` applies `λ^t`,
        # which puts a floor of exactly `1-λⱼ` under any relative-error comparison and so
        # would measure the `t` convention rather than eigenvector parity.
        #
        # Each column is scaled to unit ℓ² norm before differencing. The two libraries
        # normalize their eigenvectors differently — this package uses the `d`-weighted
        # (invariant-measure) L² norm of Coifman & Lafon Appendix A on a `√n` Monte-Carlo
        # scale, pyDiffMap returns whatever `scipy.sparse.linalg.eigs` hands back — and
        # that is a per-column scale convention, not an operator difference, so it is
        # divided out rather than asserted on. (The `VBDM.m` comparison below shares this
        # package's normalization exactly and so needs no such rescaling.) Signs are a free
        # convention on both sides (`fix_signs!` here, ARPACK's output there) and are
        # likewise matched before differencing.
        for j in 1:r
            c = cor(eigvecs(model)[:, j], Ψ_ref[:, j])
            @test abs(c) > 0.995
            u = eigvecs(model)[:, j] ./ norm(eigvecs(model)[:, j])
            v = Ψ_ref[:, j] ./ norm(Ψ_ref[:, j])
            @test norm(u .- sign(c) .* v) < 1e-3    # measured ≤ 2.4e-9
        end
    end

    ## VariableBandwidth vs VBDM.m ##
    #
    # `VBDM.m` takes no epsilon argument (its header comment claims otherwise; VBDM.m:84-88
    # always runs its own BGH sweep), and `dim` was deliberately omitted so it estimated
    # the intrinsic dimension itself. Both selected values are read OUT of the reference
    # and pinned INTO the Julia call here, which isolates the same thing pinning would.
    # Note `d_ref = 1.753`, not the roll's true 2: BGH underestimates on this sample, and
    # this testset asserts agreement with the REFERENCE, not with the truth — pinning the
    # true value would be comparing two different operators.
    @testset "VariableBandwidth vs VBDM.m" begin
        λ_ref = vec(readdlm(joinpath(dir, "swissroll_vbdm_lambda_ref.csv"), ','))
        Ψ_ref = readdlm(joinpath(dir, "swissroll_vbdm_psi_ref.csv"), ',')
        ϵ_ref = 0.20306309908905909
        d_ref = 1.7526548018523764
        k0 = 8      # VBDM.m's k2 = 8; both use k0-1 = 7 genuine pilot neighbours

        model = fit(
            DiffusionMap(; n_components = r,
                bandwidth = VariableBandwidth(; k0, d = d_ref, beta = -0.5, epsilon = ϵ_ref),
                n_neighbors = k, alpha = -d_ref / 4, t = 1),
            X)
        @test model.method.bandwidth.epsilon == ϵ_ref
        @test model.method.bandwidth.d == d_ref

        # `swissroll_vbdm_lambda_ref.csv` already stores VBDM.m:118's `^(1/epsilon)` rescaling
        # INVERTED back to the raw `1 + ϵμ` matrix-eigenvalue convention this package
        # returns; fit.jl deliberately does not replicate that rescaling (its Step 13
        # comment), which at `1/epsilon ≈ 4.9` here would only amplify floating-point noise.
        # Measured agreement on μ: 5.6e-12 relative; the bias this must catch is 0.30.
        μ = generator_evals(eigvals(model), ϵ_ref)
        μ_ref = generator_evals(λ_ref, ϵ_ref)
        @test isapprox(μ, μ_ref; rtol = 1e-3)

        # Both sides use the SAME q^(c1-1)-weighted L² normalization (VBDM.m:133-135 ↔
        # fit.jl's `w = P/mean(P)` block), so this is a direct comparison with no
        # renormalization applied — stricter than the fixed-bandwidth case above.
        for j in 1:r
            c = cor(eigvecs(model)[:, j], Ψ_ref[:, j])
            @test abs(c) > 0.995
            rel = norm(eigvecs(model)[:, j] .- sign(c) .* Ψ_ref[:, j]) / norm(Ψ_ref[:, j])
            @test rel < 1e-3    # measured ≤ 1.8e-9
        end
    end

    ## Secondary: the fully automatic path, against the reference's own choices ##
    #
    # Nothing pinned. This is the only check anywhere of the automatic BGH path on a d = 2
    # manifold, and the only check of the pilot bandwidth `ϵ₀` against a reference at all
    # (the circle fixture pins `d`, so its `alpha = -d/4` default is never exercised end to
    # end). Tolerances are loose because both sides pick `epsilon` off a discrete `2^(-30:0.1:10)`
    # grid, where landing one grid point away is a 7 % move; the measured agreement is far
    # tighter than that (≤ 1e-13 relative on all three), so a failure here means a real
    # divergence in the sweep, not grid jitter.
    @testset "auto-BGH against VBDM.m's own epsilon, ϵ₀ and d̂" begin
        model_auto = fit(
            DiffusionMap(; n_components = r, n_neighbors = k,
                bandwidth = VariableBandwidth(k0 = 8, beta = -0.5)),
            X)
        @test isapprox(model_auto.method.bandwidth.epsilon, 0.20306309908905909; rtol = 0.1)     # measured 1e-15
        @test isapprox(model_auto.pilot.ϵ0, 0.53588673126814723; rtol = 0.1)    # measured 2e-15
        @test isapprox(model_auto.method.bandwidth.d, 1.7526548018523764; rtol = 0.05)     # measured 1e-13
        @test isapprox(model_auto.method.alpha, -model_auto.method.bandwidth.d / 4)    # the alpha = -d/4 default, keyed off d̂
    end
end
