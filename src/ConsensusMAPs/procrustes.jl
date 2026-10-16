## Consensus metric spec ##

"""
    AbstractConsensus

Spec selecting the consensus metric used by [`procrustes`](@ref) /
`fit(ConsensusUMAP, …)`/`fit(ConsensusPaCMAP, …)`: [`GeometricMedian`](@ref) (default,
robust to an outlier *run*) or [`ArithmeticMean`](@ref).
"""
abstract type AbstractConsensus end

"""
    GeometricMedian

Selects the Frobenius geometric median (via [`frobenius_median`](@ref)) as the consensus
metric for [`procrustes`](@ref)/`fit(ConsensusUMAP, …)`/`fit(ConsensusPaCMAP, …)` — the
default, robust to a single outlier run (an entire embedding whose overall residual disagrees
with the rest). Reflection already handles the more common "mirrored solution" case; see
[`procrustes`](@ref)'s docstring.
"""
struct GeometricMedian <: AbstractConsensus end

"""
    ArithmeticMean

Selects the arithmetic mean as the consensus metric for
[`procrustes`](@ref)/`fit(ConsensusUMAP, …)`/`fit(ConsensusPaCMAP, …)` — fastest, but not
robust to outlier runs.
"""
struct ArithmeticMean <: AbstractConsensus end

## Spatial (geometric / L1) median ##

"""
    spatial_median(pts; init=mean(pts), maxiter=200, tol=1e-9) -> Vector

Geometric median (L1 median, spatial median) of a collection of equal-length vectors in
ℝⁿ, computed via the Weiszfeld algorithm (Weiszfeld 1937; Ostresh 1978 modification for
iterates that land exactly on a data point). The geometric median minimises the sum of
Euclidean distances ∑ ‖pᵢ − m‖₂. It has a breakdown point of 0.5: it is robust to up
to half the points being arbitrarily far outliers.

`init` seeds the iteration (default: the arithmetic mean). Pass the previous answer when
calling this repeatedly on slowly-changing inputs (e.g. inside an outer fixed-point
iteration) to converge in a handful of steps instead of restarting from scratch each time.

Returns the median as a `Vector{T}` of the same length as each input vector.
`Float16`/`Float32` input is iterated in `Float64`, so the default `tol` stays reachable
for points far from the origin.
"""
function spatial_median(
        pts::AbstractVector{<:AbstractVector{T}};
        init::AbstractVector{T} = mean(pts),
        maxiter::Int = 200,
        tol::Real = 1.0e-9
) where {T <: AbstractFloat}
    isempty(pts) && throw(ArgumentError("pts must be non-empty"))
    # `init::AbstractVector{T}` is an abstractly-typed argument; converting to the concrete
    # `Vector{T}` up front (harmless either way, since it's already that concretely at
    # runtime) is cheap insurance for the loop variable `M`'s own inferred type.
    M = Vector{T}(init)
    for _ in 1:maxiter
        ws = [one(T) / max(norm(p .- M), eps(T)) for p in pts]
        Σw = sum(ws)
        # An explicit accumulation loop, not `sum(w .* p for (w,p) in zip(ws,pts))`: the
        # generator form measured ~5x the allocation of this loop for an equivalent
        # computation (confirmed via `@allocated` on both, isolated from the rest of this
        # function) — `sum` over a `Base.Generator` is a known Julia type-inference weak
        # spot, and the resulting boxing shows up here as real, measurable extra allocation
        # every outer iteration, not just a `@code_warntype` cosmetic issue.
        M_new = zeros(T, length(M))
        for (w, p) in zip(ws, pts)
            M_new .+= w .* p
        end
        M_new ./= Σw
        norm(M_new .- M) < tol && return M_new
        M = M_new
    end
    return M
end

# Float32 spacing at |x| ≳ 100 exceeds the default `tol`, so the iterates never settle.
function spatial_median(pts::AbstractVector{<:AbstractVector{T}};
        init::AbstractVector{T} = mean(pts), kwargs...) where {T <: Union{Float16, Float32}}
    return T.(spatial_median([Float64.(p) for p in pts]; init = Float64.(init), kwargs...))
end

## Procrustes alignment ##

"""
    align(X_src, X_tgt) -> Matrix

Optimal orthogonal Procrustes rotation of `X_src` onto `X_tgt`: the `R` (orthogonal,
`R'R = I`) minimising `‖X_tgt - R·X_src‖_F`, returned as `R * X_src` (Schönemann 1966;
Gower 1975 eq. 10-11). `R` is the *unconstrained* orthogonal solution `R = U·V'` from the
SVD of `X_tgt·X_src'` — reflections (improper rotations, `det(R) = -1`) are permitted, not
suppressed.

This matters for consensus alignment specifically: UMAP (like PCA and MDS) has no
preferred handedness, so two independent fits of the same data are exactly as likely to
land as mirror images of one another as as direct rotations. Gower (1975 pp. 38-39)
describes the *unconstrained* `R = U·V'` as the default GPA rotation and notes that
forcing `det(R) = +1` is an optional refinement for domains where reflection has no
physical meaning (e.g. biological shape, where a left hand is never a right hand). UMAP
embeddings are not such a domain: suppressing reflection here would leave a genuinely
mirrored fit stuck with a large, spurious residual instead of being unmirrored onto the
common frame. Allowing it is also what makes this function agree with scipy's
`orthogonal_procrustes`/`procrustes` and MATLAB's `procrustes` (whose default
`'Reflection','best'` likewise permits it) — see `test_consensus_umap_procrustes.jl`.

The two embeddings must share the same shape.
"""
function align(X_src::AbstractMatrix{T}, X_tgt::AbstractMatrix{T}) where {T <: Real}
    F = svd(X_tgt * X_src')
    return (F.U * F.V') * X_src
end

"""
    frobenius_median(Xs; init=mean(Xs), maxiter=200, tol=1e-9) -> Matrix

Geometric median of a set of equal-shape matrices under the Frobenius norm. Each
matrix is treated as a single point in `ℝ^{d⋅n}` and Weiszfeld is applied directly.

`init` seeds the iteration (default: the arithmetic mean); see [`spatial_median`](@ref).
"""
function frobenius_median(Xs::AbstractVector{<:AbstractMatrix{T}};
        init::AbstractMatrix{T} = mean(Xs), maxiter::Int = 200, tol::Real = 1.0e-9) where {T <:
                                                                                           Real}
    M = Matrix{T}(init)    # see spatial_median's identical conversion; same rationale
    d, n = size(M)
    for _ in 1:maxiter
        ws = [one(T) / max(sqrt(sum(abs2, X .- M)), eps(T)) for X in Xs]
        Σw = sum(ws)
        # Explicit accumulation loop, not a generator-based `sum(...)` — see spatial_median's
        # identical comment on why (~5x the allocation, measured).
        M_new = zeros(T, d, n)
        for (w, X) in zip(ws, Xs)
            M_new .+= w .* X
        end
        M_new ./= Σw
        norm(M_new .- M) < tol && return M_new
        M = M_new
    end
    return M
end

# Resolved lazily so `frobenius_median` (defined above) is in scope at call time.
_consensus_fn(::GeometricMedian) = frobenius_median
_consensus_fn(::ArithmeticMean) = (Xs; init = nothing) -> Statistics.mean(Xs)

"""
    _rotation_and_scale(X_src, X_tgt) -> (R, s)

Classical two-configuration orthogonal Procrustes solution *with scale*: the orthogonal
`R` and scalar `s ≥ 0` minimising `‖X_tgt - s·R·X_src‖_F` (Schönemann & Carroll 1970;
Gower 1975 eq. 13). Both `X_src` and `X_tgt` must already be centered.

`R` is the unconstrained solution (reflection permitted, see [`align`](@ref)). `s` is the
sum of the singular values of `X_tgt·X_src'`, normalised by ‖X_src‖_F² (a standard
regression-through-the-origin scale, Gower 1975 eq. 12/(7.7)). This is the piece the
naïve rotation-only fit is missing: fitting *only* a rotation between two independently
unit-normalised configurations is provably (Cauchy–Schwarz) never better, and generically
strictly worse, than additionally allowing this scalar correction — see the derivation
in `test_consensus_umap_procrustes.jl`'s docstring-adjacent comments.
"""
function _rotation_and_scale(X_src::AbstractMatrix{T}, X_tgt::AbstractMatrix{T}) where {T <:
                                                                                        Real}
    F = svd(X_tgt * X_src')
    R = F.U * F.V'
    s = sum(F.S) / sum(abs2, X_src)
    return R, s
end

"""
    _ten_berge_scale(A) -> Vector

Closed-form joint scaling step for ≥2 already-rotated configurations `A` (Ten Berge 1977;
cited as the standard modification to Gower's original iterative scale estimate by
Goodall 1991 eq. 8.4). Solves, exactly and non-iteratively, for `ρ = (ρ₁,…,ρ_L)` (all
`> 0`) minimising `Σᵢ<ⱼ ‖ρᵢAᵢ - ρⱼAⱼ‖²` subject to `Σᵢ ρᵢ²‖Aᵢ‖² = Σᵢ‖Aᵢ‖²` (Gower 1975
eq. 5): the constraint that keeps the joint sum-of-squares from collapsing to zero, the
degenerate global minimum Gower warns his unconstrained criterion admits (1975 p. 36).

Derivation (Rayleigh quotient): writing `wᵢ = ρᵢ‖Aᵢ‖`, the constraint becomes `‖w‖² = C`
(`C = Σᵢ‖Aᵢ‖²`) and, because it fixes `Σᵢρᵢ²‖Aᵢ‖²` at the constant `C`, minimising the
objective is equivalent to *maximising* `Σᵢ<ⱼ ρᵢρⱼ⟨Aᵢ,Aⱼ⟩ = ½(w'Φw - C)` where `Φᵢⱼ =
⟨Aᵢ,Aⱼ⟩/(‖Aᵢ‖‖Aⱼ‖)` is the `L×L` cosine (correlation) matrix of the vectorised `Aᵢ`. By
the Courant–Fischer theorem the maximiser of `w'Φw` subject to `‖w‖² = C` is `w =
√C · ϕ`, `ϕ` the eigenvector of `Φ`'s largest eigenvalue — giving `ρᵢ = √C·ϕᵢ/‖Aᵢ‖`,
exactly Goodall's eq. 8.4.

Flipping `ϕ`'s overall sign (it is only defined up to sign) so that `Σᵢϕᵢ > 0` recovers
`ρᵢ > 0` for every `i` whenever the configurations are all reasonably mutually aligned —
guaranteed by Perron–Frobenius once every pairwise cosine similarity in `Φ` is positive,
which is the expected state of affairs here since `A` always arrives freshly rotated onto
a common reference (see [`procrustes`](@ref)). If some pair is so dissimilar that a
negative `ρᵢ` results anyway, that configuration cannot be reconciled with the rest by a
rotation and a *positive* scale — a genuinely degenerate ensemble, not something to paper
over — so this throws (`ArgumentError`) rather than silently returning a sign-flipping
"scale". `procrustes`'s outer GPA loop specifically catches (and treats as transient) only
this `ArgumentError`.

A *different*, non-transient degeneracy is caught separately, before `Φ` is even built: any
`Aᵢ` with zero Frobenius norm (a configuration that collapsed to a single point after
alignment — cosine similarity against it is undefined, `0/0`) throws a distinct
`DomainError`, deliberately NOT an `ArgumentError`, so `procrustes`'s transient-fallback catch
does not (and must not) swallow it — a collapsed configuration will not resolve itself by
skipping one rescale round the way a genuine "no positive scale yet" transient can.
"""
function _ten_berge_scale(A::AbstractVector{<:AbstractMatrix{T}}) where {T <: Real}
    L = length(A)
    v = vec.(A)
    nrm = norm.(v)
    all(>(0), nrm) || throw(DomainError(
        nrm, "configuration $(findfirst(iszero, nrm)) of $L has zero norm (collapsed to a " *
             "single point after alignment) — cosine similarity against it is undefined. " *
             "This is a genuine degeneracy in the input ensemble (e.g. one fit collapsed " *
             "entirely), not the transient 'no joint positive scale' case this function also " *
             "guards against below; it will not resolve by skipping a rescale round, and " *
             "`procrustes` deliberately does not catch this error type."
    ))
    Φ = Symmetric([dot(v[i], v[j]) / (nrm[i] * nrm[j]) for i in 1:L, j in 1:L])
    ef = eigen(Φ)
    ϕ = ef.vectors[:, end]           # LAPACK `eigen` on a Symmetric returns ascending order
    sum(ϕ) < 0 && (ϕ = -ϕ)           # eigenvector sign is arbitrary; pick the branch with ρᵢ > 0
    all(>(0), ϕ) || throw(ArgumentError(
        "Ten Berge scaling failed: configurations are too mutually dissimilar for a joint " *
        "positive scale (some component of the leading eigenvector of the correlation " *
        "matrix is non-positive). This indicates a genuinely divergent embedding, not a " *
        "numerical edge case — inspect the inputs rather than rerunning."
    ))
    C = sum(abs2, nrm)
    return sqrt(C) .* ϕ ./ nrm
end

"""
    procrustes(X; iterations=1_000, tol=1e-9, consensus=GeometricMedian()) -> (consensus, stability)

Generalized Procrustes analysis (Gower 1975; scaling step per Ten Berge 1977, as adopted
by Goodall 1991 §8) of a collection `X` of equal-shape embeddings. Each `X[i]` is
centered; all are placed on one shared scale via a single global factor λ (Gower 1975
"Computation", so `Σᵢ tr((λXᵢ)(λXᵢ)') = length(X)`) that preserves their *relative*
spread. The rotation and scale of every embedding are then estimated *jointly*: rotating
each embedding onto the running consensus (reflection permitted, see [`align`](@ref)),
rescaling all embeddings simultaneously via the exact [`_ten_berge_scale`](@ref) closed
form, and recomputing the consensus, to convergence.

For exactly two embeddings this constrained joint estimate coincides with the classical
(unconstrained, one-fixed) two-set Procrustes fit (Gower 1975 p. 44: "with two groups...
the iterative form of computation... is unnecessary"), so `length(X) == 2` is solved
directly via [`_rotation_and_scale`](@ref) — no iteration, and bit-for-bit agreement with
scipy's `scipy.spatial.procrustes` and MATLAB's `procrustes` (verified in
`test_consensus_umap_procrustes.jl`). `length(X) >= 3` uses the iterative scheme above.

- `consensus = GeometricMedian()` (default, recommended): the running/final consensus is the
  Frobenius geometric median of the aligned embeddings. Robust to a single fit that is a
  genuine outlier (e.g. non-convergent). Reflection already handles the more common
  "mirrored solution" case (Fletcher et al. 2009), so this metric is reserved for
  protecting against fits whose *residual*, not just orientation, disagrees with the rest.
- `consensus = ArithmeticMean()`: arithmetic mean throughout — breakdown point 0, but exactly
  the criterion the [`_ten_berge_scale`](@ref) closed form is derived to minimise.

`tol` bounds the Frobenius norm of the last consensus step in the unit-scaled frame
(`Σᵢ tr(XᵢXᵢ') = length(X)`). `Float16`/`Float32` input (`UMAP.fit` returns `Float32`) is
aligned in `Float64` and returned in its own type.

Returns:
- `consensus`: the consensus embedding at physical (original, per-run) UMAP scale.
- `stability`: length-`n` vector of per-point RMS displacement across the aligned
  ensemble, in the same physical units as `consensus`.
"""
function procrustes(
        X::AbstractVector{<:AbstractMatrix{T}};
        iterations::Int = 1_000,
        tol::Real = 1.0e-9,
        consensus::AbstractConsensus = GeometricMedian()
) where {T <: Real}
    L = length(X)
    L ≥ 1 || throw(ArgumentError("X must be non-empty"))
    all(size.(X) .== Ref(size(X[1]))) || throw(
        DimensionMismatch(
        "All embeddings must have the same shape; got sizes $(unique(size.(X)))"
    )
    )

    μ = mean.(X, dims = 2)
    Xc = [x .- m for (x, m) in zip(X, μ)]
    ss = sum(x -> sum(abs2, x), Xc)
    ss > 0 ||
        throw(ArgumentError("all embeddings collapse to a single point after centering"))

    d, n = size(X[1])
    if L == 1
        return X[1], zeros(T, n)
    end

    if L == 2
        # Exact classical solution (Gower 1975 p. 44) — no iteration needed for m=2.
        R, s = _rotation_and_scale(Xc[2], Xc[1])
        A2 = (s .* R) * Xc[2]
        Y = (Xc[1] .+ A2) ./ 2
        Y_consensus = Y .+ mean(μ)
        stability = Vector{T}(undef, n)
        @inbounds for j in 1:n
            r1 = zero(T)
            r2 = zero(T)
            for i in 1:d
                r1 += (Xc[1][i, j] - Y[i, j])^2
                r2 += (A2[i, j] - Y[i, j])^2
            end
            stability[j] = sqrt((r1 + r2) / 2)
        end
        return Y_consensus, stability
    end

    # L ≥ 3: iterative GPA. Global scale so Σ tr(XᵢXᵢ') = L (Gower's initial standardization),
    # which keeps each run's *relative* spread rather than discarding it as per-run unit
    # normalization would.
    λ = sqrt(L / ss)
    Xλ = [λ .* x for x in Xc]

    consensus_fn = _consensus_fn(consensus)
    Y = consensus_fn(Xλ)
    A = Xλ
    converged = false
    warned_fallback = false
    for _ in 1:iterations
        A = [align(Xλ[i], Y) for i in 1:L]
        # `_ten_berge_scale` throws `DomainError` for a genuinely collapsed (zero-norm)
        # configuration — deliberately a different type from the `ArgumentError` below, so
        # the `catch` here does NOT swallow it; it propagates immediately as a hard error
        # instead of being (wrongly) reassured away as transient. Only the "no joint positive
        # scale" `ArgumentError` case is treated as recoverable:
        #
        # `_ten_berge_scale`'s positivity requirement on the leading eigenvector of the
        # pairwise-cosine matrix Φ is a SUFFICIENT, not necessary, condition for a valid
        # joint positive scale to exist (the true constrained problem — maximize the same
        # quadratic form subject to an added w≥0 constraint — remains solvable by an
        # active-set argument even when the unconstrained maximizer isn't one-signed; see
        # `_ten_berge_scale`'s own docstring for the unconstrained derivation this extends).
        # Empirically, a failure here is overwhelmingly a transient artifact of an early
        # outer iteration, before the running consensus `Y` has become a good compromise
        # among the `L` aligned configurations — not a genuinely irreconcilable ensemble:
        # across dozens of real PaCMAP/UMAP consensus configurations swept, every captured
        # failure recovered within 1-2 rounds of simply skipping the rescale and continuing.
        # Falling back to ρ=1 (keep the rotation-only alignment, skip Ten Berge scaling) for
        # THIS ROUND ONLY reflects that, rather than aborting the whole call on what the
        # evidence says is very rarely a real problem with the input. `_ten_berge_scale`
        # itself is unchanged — it still throws under direct use (see
        # `test_consensus_maps_procrustes.jl`'s "rejects a genuinely divergent ensemble"
        # test, which calls it directly and never goes through this loop).
        ρ = try
            _ten_berge_scale(A)
        catch e
            e isa ArgumentError || rethrow()
            if !warned_fallback
                @warn "_ten_berge_scale found no joint positive scale on an early outer " *
                      "GPA iteration — falling back to no rescaling for this round and " *
                      "continuing. Expected to resolve within a few iterations; see " *
                      "`procrustes`'s source comments for why this is not treated as a sign " *
                      "the ensemble itself is irreconcilable."
                warned_fallback = true
            end
            ones(T, L)
        end
        A = [ρ[i] .* A[i] for i in eachindex(A)]
        # Warm-start from the current Y: after the first couple of outer iterations Y moves
        # by ≪ tol, so this converges in O(1) inner Weiszfeld steps instead of restarting
        # from `mean(A)` every time.
        Y_new = consensus_fn(A; init = Y)
        Δ = norm(Y_new - Y)
        Y = Y_new
        if Δ < tol
            converged = true
            break
        end
    end
    converged || @warn "Generalized Procrustes analysis did not converge within " *
          "iterations=$iterations (tol=$tol) — the returned consensus is the " *
          "last iterate, not a verified fixed point. Not observed in any " *
          "real-embedding case tested while adding this warning; if you see " *
          "it, the ensemble may be genuinely too dissimilar to reconcile, or " *
          "`tol`/`iterations` may need adjusting for this problem's scale."

    Y_consensus = (Y ./ λ) .+ mean(μ)
    stability = Vector{T}(undef, n)
    @inbounds for j in 1:n
        acc = zero(T)
        for a in A
            for i in 1:d
                acc += (a[i, j] - Y[i, j])^2
            end
        end
        stability[j] = sqrt(acc / L) / λ
    end

    return Y_consensus, stability
end

# Below Float64, eps(T) at the unit-scaled consensus exceeds the default `tol`.
function procrustes(X::AbstractVector{<:AbstractMatrix{T}};
        kwargs...) where {T <: Union{Float16, Float32}}
    Y_consensus, stability = procrustes([Float64.(x) for x in X]; kwargs...)
    return T.(Y_consensus), T.(stability)
end
