using DelayDynamics
using DelayDynamics.DiffusionMaps: DiffusionMap, VariableBwDiffusionMap
using DelimitedFiles
using LinearAlgebra
using Statistics
using Test

# Numerical parity against Tyrus Berry's own reference implementation (VBDM.m, run in
# Octave), independent of the paper-derivation cross-checks already in fit.jl's source
# comments. See test/subpkg/fixtures/README.md for exactly how the fixture was produced
# and why no MATLAB/Octave source is vendored into this repo.
#
# `ϵ` and `d` are pinned to the fixture's values rather than left to auto-BGH: this keeps
# the comparison focused on the core kernel/normalization recipe (the thing being
# validated), rather than on whether two independently-run BGH sweeps pick the exact same
# bandwidth (they should be close, but that is a separate, looser check — see below).
#
# Eigenvalues are compared in this package's RAW matrix-eigenvalue convention
# (`1 + ε·μ`, close to 1), not VBDM.m's own returned convention, which additionally
# rescales by `^(1/ε)` (VBDM.m:118) to map to time-1 diffusion eigenvalues. That rescaling
# is numerically ill-conditioned here (`1/ε ≈ 630`, so it amplifies tiny floating-point
# differences enormously) and fit.jl deliberately does not replicate it (see its Step 13
# comment) — so the fixture stores the rescaling *inverted* back to the raw convention.
@testset "VariableBwDiffusionMap — numerical parity with reference VBDM.m (Octave)" begin
    dir = joinpath(@__DIR__, "fixtures")
    X_ref = readdlm(joinpath(dir, "circle_x_ref.csv"), ',')      # N×2, points as rows
    Ψ_ref = readdlm(joinpath(dir, "circle_psi_ref.csv"), ',')     # N×3, trivial pair dropped
    λ_ref = vec(readdlm(joinpath(dir, "circle_lambda_ref.csv"), ','))
    ϵ_ref = 0.00158643046163327
    k, k0, d_ref, r = 30, 8, 1.0, 3

    X = permutedims(X_ref)    # 2×N, this package's n_in × n convention

    m = fit(VariableBwDiffusionMap, X, r; n_neighbors = k, k0 = k0, d = d_ref, β = -0.5, ϵ = ϵ_ref)

    @test m.ϵ == ϵ_ref
    @test isapprox(m.λ, λ_ref; rtol = 1e-2)

    Ψ = permutedims(predict(m))    # N×3
    for j in 1:r
        c = cor(Ψ[:, j], Ψ_ref[:, j])
        @test abs(c) > 0.995    # matches up to an overall sign (fix_signs! convention)
        rel = norm(Ψ[:, j] .- sign(c) .* Ψ_ref[:, j]) / norm(Ψ_ref[:, j])
        @test rel < 0.1
    end

    # Looser, secondary check: an independent BGH sweep on the same data (not pinning ϵ)
    # should land close to the same bandwidth VBDM.m selected, confirming the ported BGH
    # grid (test_diffusion_maps.jl's ε-selection change) agrees with the reference in
    # practice and not just in its literal grid-definition source comments.
    m_auto = fit(VariableBwDiffusionMap, X, r; n_neighbors = k, k0 = k0, d = d_ref, β = -0.5)
    @test isapprox(m_auto.ϵ, ϵ_ref; rtol = 0.2)
end
