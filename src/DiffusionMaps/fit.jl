## Shared utilities ##

"""
    fix_signs!(Φ) -> Φ

Resolve sign ambiguity of eigenvectors in-place. The entry with the largest absolute
value in each column is made positive. Ensures deterministic output across platforms.
"""
function fix_signs!(Φ::AbstractMatrix{T}) where {T <: AbstractFloat}
    for j in axes(Φ, 2)
        col = view(Φ, :, j)
        idx = argmax(i -> abs(col[i]), eachindex(col))
        if col[idx] < zero(T)
            col .*= -one(T)
        end
    end
    return Φ
end

"""
    spectral_decomp(A, r; maxiter, tol) -> (λ, Φ)

Compute the top `r` non-trivial eigenpairs of the symmetric PSD (or near-PSD) matrix `A`
via ARPACK. The trivial leading eigenpair (eigenvalue ≈ 1) is dropped. The remaining `r`
eigenpairs are returned sorted by descending eigenvalue. Signs are fixed via `fix_signs!`.

`tol=0.0` is ARPACK's own convention for "converge to full machine precision" (not "no
tolerance required") — combined with a small `maxiter`, this made real (as opposed to
clean synthetic) datasets prone to `Arpack.XYAUPD_Exception` whenever the requested
eigenvalues are clustered (e.g. near-disconnected components in the k-NN graph give
several eigenvalues extremely close to the trivial λ≈1). Diffusion-map eigenvectors are
used for downstream embedding/analysis, not as an ends in themselves, so demanding
double-precision (~2.2e-16) accuracy is far stricter than useful: the defaults below
target `tol=1e-10` — many orders of magnitude looser than machine precision, and looser
than the finite-sample/finite-bandwidth error already inherent to the method, but tight
enough that no realistic use case is affected — with a larger `maxiter` as a second line
of defense.
"""
function spectral_decomp(
        A::SparseMatrixCSC{T},
        r::Int;
        maxiter::Int = 1000,
        tol::Real = 1e-10
) where {T <: AbstractFloat}
    A64 = T === Float64 ? A : Float64.(A)
    local λ64, Φ64, nconv
    try
        λ64, Φ64, nconv, _, _, _ = eigs(
            A64; nev = r + 1, which = :LR, maxiter, tol = Float64(tol))
    catch e
        e isa Arpack.XYAUPD_Exception || rethrow()
        throw(ErrorException(
            "ARPACK failed to converge $(r + 1) eigenpair(s) within maxiter=$maxiter " *
            "iterations at tol=$tol. This usually means the top eigenvalues are " *
            "clustered (often from near-disconnected components in the k-NN graph — " *
            "try increasing n_neighbors) or that r is close to n. Try increasing " *
            "maxiter and/or tol. Original error: $(sprint(showerror, e))"
        ))
    end

    nconv ≥ r + 1 || @warn "ARPACK converged only $nconv / $(r + 1) eigenpairs; " *
          "embedding may be inaccurate. Consider increasing maxiter."

    λ = T.(real.(λ64))
    Φ = T.(real.(Φ64))

    # Drop the trivial leading eigenpair (eigenvalue ≈ 1 for both Coifman and Berry operators)
    perm = sortperm(λ, rev = true)[2:end]
    λ = λ[perm]
    Φ = Φ[:, perm]

    fix_signs!(Φ)
    return λ, Φ
end

## Bandwidth selection ##

"""
    _bw_median_fixed(idx, dist) -> T

Common median-distance heuristic for the fixed-bandwidth Gaussian kernel. Returns
`ϵ = median(d²ᵢⱼ)` over k-NN pairs. With kernel `exp(-d²/ϵ)` this sets `exp(-1)` at the
median distance. Coifman & Lafon (2006) do not specify this heuristic — they give only
asymptotic growth criteria for ϵ (Criteria 4 and 5, p. 17-18), not a concrete recipe.
"""
function _bw_median_fixed(
        idx::Vector{<:Vector{Int}},
        dist::Vector{<:Vector{T}}
) where {T <: AbstractFloat}
    n = length(idx)
    k = length(idx[1]) - 1
    d2 = Vector{T}(undef, n * k)
    ptr = 0
    @inbounds for i in 1:n
        @simd for r in 2:(k + 1)
            ptr += 1
            d2[ptr] = T(dist[i][r])^2
        end
    end
    return median(d2)
end

"""
    select_bandwidth_bgh(normd2, factor; ϵ_min, ϵ_max, n_ϵs) -> (ϵ_star::T, d_int::Float64)

BGH automatic bandwidth selection (Berry, Giannakis & Harlim 2015, *Phys Rev E* 91:032915).

Sweeps `ϵ` over a log-range and computes `S(ϵ) = Σ exp(-normd2/(factor·ϵ))`. The
argmax of `d(log S)/d(log ϵ)` gives `ϵ*`, taken as the maximizing grid point (left
endpoint) — not an interpolated value. The slope there estimates `d_int ≈ 2·slope_max`.

`normd2` must include n self-distances (= 0) so that `S(ϵ_min) ≥ n > 0`. Without them,
S → 0 as ϵ → 0 and the logsumexp slope is largest at ϵ_min, making the argmax degenerate.

`factor` is 2 for the pre-kernel (pilot density) and 4 for the main kernel — this split is
given explicitly in Berry, Giannakis & Harlim (2015), Appendix A, Eq. (A4) (pilot, factor 2)
and Eq. (A2) (main, factor 4), and matches `VBDM.m`.

The default sweep `ϵ_min=2^-30`, `ϵ_max=2^10`, `n_ϵs=401` (step 0.1 in log₂) reproduces
Berry, Giannakis & Harlim (2015), Appendix A, Eq. (A7) and surrounding text ("we simply
evaluate T(ϵ) for ϵ = 2^l where l = −30, −29.9, ..., 9.9, 10"), matching `VBDM.m:33`
(`epss = 2.^(-30:.1:10)`) exactly.
"""
function select_bandwidth_bgh(
        normd2::Vector{Float64},
        factor::Int;
        ϵ_min::Float64 = 2.0^-30,
        ϵ_max::Float64 = 2.0^10,
        n_ϵs::Int = 401
)
    ϵs = exp.(range(log(ϵ_min), log(ϵ_max); length = n_ϵs))
    S = Vector{Float64}(undef, n_ϵs)
    inv_f = 1.0 / factor
    for (k, ϵ) in enumerate(ϵs)
        args = -normd2 .* (inv_f / ϵ)
        m = maximum(args)
        S[k] = m + log(sum(exp(a - m) for a in args))    # logsumexp for stability
    end

    log_ϵs = log.(ϵs)
    slopes = diff(S) ./ diff(log_ϵs)
    k_star = argmax(slopes)
    ϵ_star = ϵs[k_star]    # left endpoint of the maximizing bracket (BGH 2015 Eq. (A7); VBDM.m:88)
    d_int = 2slopes[k_star]
    return ϵ_star, d_int
end

## FixedBwDiffusionMap — fit ##

"""
    fit(FixedBwDiffusionMap, X, r=2; n_neighbors, ϵ, α, t, maxiter, tol) -> FixedBwDiffusionMap

Fit a fixed-bandwidth diffusion map to the `n_in × n` data matrix `X`.

Implements Coifman & Lafon (2006), Sections 3.1 and Appendix A. Every step cites the
corresponding formula from that paper — most of §3.1 and Appendix A are unnumbered prose,
not numbered equations; each comment below says so explicitly rather than inventing an
equation number the paper doesn't use.

# Keyword arguments
- `n_neighbors::Int=ceil(√n)`: k-NN graph size. No source prescribes a fixed value; this
  default matches the data-size scaling used by the author's own driver script
  (`BuildModelVBDM.m:21`: `k = ceil(sqrt(T))`), and (unlike a fixed constant) is always
  valid regardless of dataset size.
- `ϵ::Union{Nothing,Real}=nothing`: Gaussian bandwidth. `nothing` triggers the median
  heuristic `ϵ = median(‖xᵢ-xⱼ‖²)` over k-NN pairs.
- `α::Real=0.5`: density normalization (0=graph Laplacian, 0.5=Fokker-Planck,
  1=Laplace-Beltrami). This is a package default (the Fokker-Planck case, and the value
  Berry & Harlim (2016) use for their own fixed-bandwidth comparison baseline in their
  non-compact examples) — Coifman & Lafon present all three values as equally canonical
  special cases with no single one author-prescribed.
- `t::Int=1`: diffusion time.
- `maxiter::Int=1000`, `tol::Real=1e-10`: ARPACK parameters (see `spectral_decomp`'s
  docstring for why `tol=0.0`, ARPACK's own default, is a footgun here).
"""
function fit(
        ::Type{FixedBwDiffusionMap},
        X::AbstractMatrix{<:AbstractFloat},
        r::Int = 2;
        n_neighbors::Int = ceil(Int, sqrt(size(X, 2))),
        ϵ::Union{Nothing, Real} = nothing,
        α::Real = 0.5,
        t::Int = 1,
        maxiter::Int = 1000,
        tol::Real = 1e-10
)
    T = eltype(X)
    n = size(X, 2)

    r > 0 || throw(ArgumentError("r must be positive, got $r"))
    r + 1 < n || throw(ArgumentError("r ($r) must be < n-1 = $(n - 1)"))
    n_neighbors > 0 ||
        throw(ArgumentError("n_neighbors must be positive, got $n_neighbors"))
    n_neighbors < n || throw(ArgumentError("n_neighbors ($n_neighbors) must be < n = $n"))
    zero(T) ≤ T(α) ≤ one(T) || throw(ArgumentError("α must satisfy 0 ≤ α ≤ 1, got $α"))
    t ≥ 0 || throw(ArgumentError("t must be nonneg, got $t"))

    X_mat = X isa Matrix{T} ? X : Matrix{T}(X)
    α_T = T(α)

    # Step 1: k-NN graph
    tree = KDTree(X_mat)
    idx, dist = knn(tree, X_mat, n_neighbors + 1, true)    # +1 includes self at position 1

    # Step 2: Bandwidth
    ϵ_T = isnothing(ϵ) ? _bw_median_fixed(idx, dist) : T(ϵ)
    ϵ_T > zero(T) || throw(ArgumentError("ϵ must be positive, got $ϵ_T"))

    # Step 3: Sparse Gaussian kernel
    # K_ϵ(xᵢ,xⱼ) = exp(-‖xᵢ-xⱼ‖²/ϵ)
    # Coifman & Lafon (2006), §3, unnumbered isotropic kernel (p. 13).
    rows = Vector{Int}(undef, n * n_neighbors)
    cols = Vector{Int}(undef, n * n_neighbors)
    vals = Vector{T}(undef, n * n_neighbors)
    ptr = 0
    @inbounds for i in 1:n
        for r_nb in 2:(n_neighbors + 1)
            j = idx[i][r_nb]
            d = T(dist[i][r_nb])
            ptr += 1
            rows[ptr] = i
            cols[ptr] = j
            vals[ptr] = exp(-d^2 / ϵ_T)
        end
    end
    K = sparse(rows, cols, vals, n, n)
    # Symmetrize. Coifman & Lafon require only kernel symmetry, not a specific k-NN
    # symmetrization rule; VBDM.m has no fixed-bandwidth counterpart to compare against.
    # `max` (rather than averaging) is used deliberately: on a one-directional k-NN edge
    # (only one of xᵢ∈kNN(xⱼ), xⱼ∈kNN(xᵢ) stored), it recovers the true kernel value
    # exp(-d²/ϵ), whereas (K+K')/2 would halve it. VariableBwDiffusionMap uses (K+K')/2
    # instead, to match VBDM.m:96 exactly.
    K = max.(K, K')

    # Step 4: Density estimate q_ϵ
    # q_ϵ(xᵢ) = Σⱼ K_ϵ(xᵢ,xⱼ)
    # Coifman & Lafon (2006), §3.1 "Construction of the family of diffusions", unnumbered
    # step (2) (p. 14).
    q = vec(sum(K; dims = 2))    # length n

    # Step 5: α-normalization
    # K̃_ϵ^(α)(xᵢ,xⱼ) = K_ϵ(xᵢ,xⱼ) / (q_ϵ(xᵢ)^α · q_ϵ(xⱼ)^α)
    # Coifman & Lafon (2006), §3.1 "Construction of the family of diffusions", unnumbered
    # step (2) (p. 14).
    q_α = q .^ α_T        # cached for Nyström
    Qinv = Diagonal(one(T) ./ q_α)
    K̃ = Qinv * K * Qinv

    # Step 6: Row sums d(xᵢ) of K̃
    # d(xᵢ) = Σⱼ K̃_ϵ^(α)(xᵢ,xⱼ)
    # Coifman & Lafon (2006), §3.1 "Construction of the family of diffusions", unnumbered
    # step (3) (p. 14); finite-data form also given unnumbered in §5 (p. 17-18).
    d_vec = vec(sum(K̃; dims = 2))

    # Step 7: Symmetric conjugate A = D^{-1/2} K̃ D^{-1/2}
    # Coifman & Lafon (2006), Appendix A, unnumbered conjugation a(x,y) = k(x,y)/(√π(x)√π(y))
    # (p. 21). (Eq. (A.1), just below it, is the powers-of-P spectral expansion, a different
    # formula — not this conjugation.)
    D_invsqrt = Diagonal(one(T) ./ sqrt.(d_vec))
    A = D_invsqrt * K̃ * D_invsqrt

    # Step 8: Spectral decomposition
    λ, Φ = spectral_decomp(A, r; maxiter, tol)

    # Step 9: Recover Markov eigenvectors ψₖ = D^{-1/2} ϕₖ
    # Coifman & Lafon (2006), Appendix A, unnumbered relation ψₗ(x) = φₗ(x)/π(x) (p. 21).
    Ψ = D_invsqrt * Φ    # n × r
    Ψ ./= sqrt.(sum(abs2, Ψ; dims = 1))
    fix_signs!(Ψ)

    return FixedBwDiffusionMap(X_mat, λ, Ψ, q_α, n_neighbors, ϵ_T, α_T, t)
end

## VariableBwDiffusionMap — fit ##

"""
    fit(VariableBwDiffusionMap, X, r=2; n_neighbors, k0, ϵ, d, α, β, t,
        maxiter, tol) -> VariableBwDiffusionMap

Fit a variable-bandwidth diffusion map to the `n_in × n` data matrix `X`.

Implements Berry & Harlim (2016), Section 3, following the author's MATLAB reference
code (VBDM.m in github.com/tyrusberry/Diffusion-Forecast). Every step cites the
corresponding formula from that paper — most of Section 3 is unnumbered prose, not
numbered equations; each comment below says so explicitly rather than inventing a
"§3.x" label the paper doesn't use. Bandwidth selection follows BGH (Berry, Giannakis
& Harlim 2015, *Phys Rev E* 91:032915) automatically for both stages.

# Keyword arguments
- `n_neighbors::Int=ceil(√n)`: k-NN count for kernel construction. No source prescribes a
  fixed value; this default matches the data-size scaling used by the author's own driver
  script (`BuildModelVBDM.m:21`: `k = ceil(sqrt(T))`), and (unlike a fixed constant) is
  always valid regardless of dataset size.
- `k0::Int=8`: k-NN count for pilot bandwidth. Berry & Harlim (2016), unnumbered §3 text,
  p. 6-7 ("we use k0 = 8 nearest neighbors"), independently corroborated by Berry, Giannakis
  & Harlim (2015), Appendix A ("Following [5] we used k0 = 8 in all of our examples"). The
  forecasting driver `BuildModelVBDM.m:22` itself defaults to `k2=16` for building forecast
  models, but both papers use 8 in every worked example of the underlying algorithm.
- `ϵ::Union{Nothing,Real}=nothing`: main kernel bandwidth. `nothing` runs BGH automatically.
- `d::Union{Nothing,Real}=nothing`: intrinsic dimension. `nothing` infers from BGH.
- `β::Real=-0.5`: bandwidth exponent (`ρ ∝ q₀^β`). Berry & Harlim (2016), Section 2, fix
  `β=-1/2` in every example in the paper.
- `α::Union{Nothing,Real}=nothing`: density normalization exponent. The limit operator
  depends on `α`, `β`, and `d` together (Berry & Harlim 2016, Section 2, Eq. 8:
  `c₁ = 2-2α+(d+2)β`; there is no "Table 1" in the paper — that citation was an earlier
  error). With `β=-1/2`: `α=1/2-d/4` recovers the Laplace-Beltrami operator, `α=-d/4`
  recovers the gradient-flow (Kolmogorov backward) operator. `nothing` (default) uses
  `α=-d/4` (`d` = the auto-estimated or user-supplied intrinsic dimension), matching
  Berry & Harlim's own gradient-flow default — the choice their reference MATLAB code
  (`BuildModelVBDM.m`) uses for building forecast models, and the natural match for this
  package. Pass `α=1/2-d/4` explicitly for the Laplace-Beltrami case instead.
- `t::Int=1`: diffusion time.
- `maxiter::Int=1000`, `tol::Real=1e-10`: ARPACK parameters (see `spectral_decomp`'s
  docstring for why `tol=0.0`, ARPACK's own default, is a footgun here).

Points with `≥k0-1` exact duplicates among their neighbors (e.g. from delay-embedding
periodic/quasi-periodic data) get a pilot bandwidth `ρ0` of exactly 0. Rather than
erroring, this is floored to the smallest genuinely nonzero `ρ0` in the data, with a
`@warn` reporting how many points were affected. Such points simply embed
(near-)identically to their duplicates.
"""
function fit(
        ::Type{VariableBwDiffusionMap},
        X::AbstractMatrix{<:AbstractFloat},
        r::Int = 2;
        n_neighbors::Int = ceil(Int, sqrt(size(X, 2))),
        k0::Int = 8,
        ϵ::Union{Nothing, Real} = nothing,
        d::Union{Nothing, Real} = nothing,
        α::Union{Nothing, Real} = nothing,
        β::Real = -0.5,
        t::Int = 1,
        maxiter::Int = 1000,
        tol::Real = 1e-10
)
    T = eltype(X)
    n = size(X, 2)

    r > 0 || throw(ArgumentError("r must be positive, got $r"))
    r + 1 < n || throw(ArgumentError("r ($r) must be < n-1 = $(n - 1)"))
    n_neighbors > 0 ||
        throw(ArgumentError("n_neighbors must be positive, got $n_neighbors"))
    n_neighbors < n || throw(ArgumentError("n_neighbors ($n_neighbors) must be < n = $n"))
    k0 > 1 || throw(ArgumentError("k0 must be > 1, got $k0"))
    k0 < n || throw(ArgumentError("k0 ($k0) must be < n = $n"))
    t ≥ 0 || throw(ArgumentError("t must be nonneg, got $t"))

    X_mat = X isa Matrix{T} ? X : Matrix{T}(X)
    β_T = T(β)

    tree = KDTree(X_mat)

    # Step 1: k-NN for all points
    # Single knn call covering both k0 pilot neighbors and n_neighbors main neighbors.
    k_max = max(k0, n_neighbors)
    idx, dist = knn(tree, X_mat, k_max + 1, true)    # +1 for self at position 1

    # Step 2: Pilot bandwidth
    # ρ₀(xᵢ) = sqrt( (1/(k₀-1)) Σ_{j=2}^{k₀} ‖xᵢ-xⱼ‖² )
    # Berry & Harlim (2016), unnumbered pilot-bandwidth formula, p. 6-7 (also unnumbered
    # in Berry, Giannakis & Harlim 2015, Appendix A, immediately preceding their Eq. (A4));
    # VBDM.m: rho0 = sqrt(mean(d(:,2:k2).^2, 2))
    ρ0 = Vector{T}(undef, n)
    @inbounds for i in 1:n
        s = zero(T)
        @simd for r_nb in 2:k0
            s += T(dist[i][r_nb])^2
        end
        ρ0[i] = sqrt(s / (k0 - 1))
    end

    # A point with ≥k0-1 exact-duplicate neighbors (distance 0) gets ρ0=0. This is
    # nonsensical as a local bandwidth, but not fatal. Floor it to the smallest genuinely
    # nonzero ρ0 found elsewhere in the data. Do not use a smaller, arbitrary placeholder:
    # ρ0 is later raised to the BGH-estimated dimension d, so a too-small floor risks
    # underflowing ρ0^d to exactly 0 in Float32. That trades this clear error for a much
    # more confusing NaN/Inf cascade downstream.
    n_dup = count(iszero, ρ0)
    if n_dup > 0
        ρ0_pos = filter(>(zero(T)), ρ0)
        isempty(ρ0_pos) && throw(ArgumentError(
            "All pilot bandwidths ρ0 are zero — every point has ≥k0-1=$(k0 - 1) exact " *
            "duplicates among its neighbors, leaving no nonzero scale to fall back to. " *
            "The data has fewer than k0=$k0 mutually-distinct points."
        ))
        ρ0_floor = minimum(ρ0_pos)
        @warn "$n_dup / $n pilot bandwidths ($(round(100n_dup / n; digits = 1))%) are " *
              "zero (points with ≥$(k0 - 1) exact duplicates among their k0=$k0 " *
              "nearest neighbors) — flooring to $ρ0_floor (the smallest genuinely " *
              "nonzero pilot bandwidth) so the fit can proceed; affected points will " *
              "embed (near-)identically to their duplicates."
        ρ0 = max.(ρ0, ρ0_floor)
    end

    # Step 3: Pre-kernel normalized distances (+ self-distances for BGH)
    # dt_ij = ‖xᵢ-xⱼ‖² / (ρ₀(xᵢ)·ρ₀(xⱼ)). Self-distances dt_ii = 0 are appended so that
    # T(ϵ) ≥ n > 0 for all ϵ. This prevents the BGH argmax from collapsing to ϵ_min.
    # VBDM.m: dt = d.^2 ./ (repmat(rho0,1,k) .* rho0(inds))
    normd2_pilot = Vector{Float64}(undef, n * n_neighbors + n)
    ptr = 0
    @inbounds for i in 1:n
        for r_nb in 2:(n_neighbors + 1)
            j = idx[i][r_nb]
            d2 = Float64(dist[i][r_nb])^2
            ptr += 1
            normd2_pilot[ptr] = d2 / (Float64(ρ0[i]) * Float64(ρ0[j]))
        end
    end
    @inbounds for i in 1:n    # self-distances
        ptr += 1
        normd2_pilot[ptr] = 0.0
    end

    # Step 4: BGH on pre-kernel (factor 2) → ϵ₀ and d
    # S(ϵ) = Σ exp(-dt/(2ϵ)); slope of log S vs log ϵ peaks at optimal ϵ₀.
    # Self-distances ensure S(ϵ_min) ≥ n, giving a well-defined argmax.
    # Berry, Giannakis & Harlim (2015); VBDM.m uses factor 2 for pre-kernel.
    ϵ0_F64, d_est = select_bandwidth_bgh(normd2_pilot, 2)
    d_T = !isnothing(d) ? T(d) : T(d_est)
    @info "VBDM BGH pre-kernel: ϵ₀=$(round(ϵ0_F64; sigdigits = 4)), " *
          "d≈$(round(d_T; sigdigits = 3))"
    ϵ0_T = T(ϵ0_F64)

    d_T > zero(T) || throw(ArgumentError("d must be positive, got $d_T"))

    # α defaults to Berry & Harlim's own gradient-flow choice (Section 2: β=-1/2 with
    # α=-d/4), keyed off the estimated/given intrinsic dimension d_T — see the docstring.
    α_T = !isnothing(α) ? T(α) : T(-d_T / 4)

    # Step 5: Pilot density estimate
    # q₀(xᵢ) = (2πϵ₀)^{-d/2} · Σₗ exp(-dt_il/(2ϵ₀)) / (N·ρ₀(xᵢ)^d)
    # The self-term l=i contributes exp(0)=1, included via +prefactor in row sums.
    # Berry & Harlim (2016), Eq. (10), p. 7 (a genuinely numbered equation — not "(3.3)");
    # VBDM.m: qest = sum(dt,2)./(N*rho0.^dim)
    prefactor = T((2π * ϵ0_F64)^(-d_T / 2))
    rows_p = Vector{Int}(undef, n * n_neighbors)
    cols_p = Vector{Int}(undef, n * n_neighbors)
    vals_p = Vector{T}(undef, n * n_neighbors)
    ptr = 0
    @inbounds for i in 1:n
        for r_nb in 2:(n_neighbors + 1)
            j = idx[i][r_nb]
            d2 = T(dist[i][r_nb])^2
            dt_ij = d2 / (ρ0[i] * ρ0[j])
            ptr += 1
            rows_p[ptr] = i
            cols_p[ptr] = j
            vals_p[ptr] = prefactor * exp(-dt_ij / (2 * ϵ0_T))
        end
    end
    K_pre = sparse(rows_p, cols_p, vals_p, n, n)
    K_pre = (K_pre + K_pre') / 2    # symmetrize; VBDM.m: dt = (dt+dt')/2
    # K_pre = max.(K_pre, K_pre')    # not used; keep for reference

    # Self-contribution: prefactor · exp(-0/(2ϵ₀)) = prefactor per point.
    q0 = (vec(sum(K_pre; dims = 2)) .+ prefactor) ./ (n .* ρ0 .^ d_T)

    all(>(zero(T)), q0) || throw(
        ArgumentError(
        "Some pilot density values q0 are non-positive. " *
        "Try a larger k0 or more data points. If the data has many duplicate/" *
        "near-duplicate points, this can also happen when the (auto-estimated or " *
        "user-supplied) intrinsic dimension d is large enough that ρ0^d underflows " *
        "to 0 — try a smaller d."
    )
    )

    # Step 6: Bandwidth function (normalized)
    # ρ(xᵢ) = q₀(xᵢ)^β,  then normalize by mean so ρ is O(1).
    # Berry & Harlim (2016), unnumbered §3 numerical-implementation block, p. 7;
    # VBDM.m: rho=qest.^beta; rho=rho/mean(rho)
    ρ_unnorm = q0 .^ β_T
    ρ_mean = mean(ρ_unnorm)
    ρ = ρ_unnorm ./ ρ_mean

    all(>(zero(T)), ρ) || throw(
        ArgumentError(
        "Some bandwidth values ρ are non-positive after normalization. If the data " *
        "has many duplicate/near-duplicate points, this can happen when the " *
        "(auto-estimated or user-supplied) intrinsic dimension d is large enough " *
        "that the pilot density q0 over/underflows — try a smaller d."
    )
    )

    # Step 7: Main kernel normalized distances (+ self-distances for BGH)
    # d_ij = ‖xᵢ-xⱼ‖² / (ρ(xᵢ)·ρ(xⱼ)).  Self-distances appended for BGH stability.
    # VBDM.m: d = d.^2 ./ (repmat(rho,1,k) .* rho(inds))
    normd2_main = Vector{Float64}(undef, n * n_neighbors + n)
    ptr = 0
    @inbounds for i in 1:n
        for r_nb in 2:(n_neighbors + 1)
            j = idx[i][r_nb]
            d2 = Float64(dist[i][r_nb])^2
            ptr += 1
            normd2_main[ptr] = d2 / (Float64(ρ[i]) * Float64(ρ[j]))
        end
    end
    @inbounds for i in 1:n    # self-distances
        ptr += 1
        normd2_main[ptr] = 0.0
    end

    # Step 8: BGH on main kernel (factor 4) — select ϵ
    # S(ϵ) = Σ exp(-d/(4ϵ)); VBDM.m uses factor 4 for main kernel.
    ϵ_T = if !isnothing(ϵ)
        T(ϵ)
    else
        ϵ_F64, _ = select_bandwidth_bgh(normd2_main, 4)
        @info "VBDM BGH main kernel: ϵ=$(round(ϵ_F64; sigdigits = 4))"
        T(ϵ_F64)
    end

    ϵ_T > zero(T) || throw(ArgumentError("ϵ must be positive, got $ϵ_T"))

    # Step 9: Main variable-bandwidth kernel
    # K_ϵ^S(xᵢ,xⱼ) = exp(-‖xᵢ-xⱼ‖²/(4ϵ·ρ(xᵢ)·ρ(xⱼ)))
    # Berry & Harlim (2016), unnumbered §3 numerical-implementation block, p. 7 (the
    # factor of 4 is independently confirmed by Berry, Giannakis & Harlim 2015, Eq. (A2));
    # VBDM.m: d = exp(-d./(4*epsilon))
    rows_m = Vector{Int}(undef, n * n_neighbors)
    cols_m = Vector{Int}(undef, n * n_neighbors)
    vals_m = Vector{T}(undef, n * n_neighbors)
    ptr = 0
    @inbounds for i in 1:n
        for r_nb in 2:(n_neighbors + 1)
            j = idx[i][r_nb]
            d2 = T(dist[i][r_nb])^2
            ptr += 1
            rows_m[ptr] = i
            cols_m[ptr] = j
            vals_m[ptr] = exp(-d2 / (4 * ϵ_T * ρ[i] * ρ[j]))
        end
    end
    K = sparse(rows_m, cols_m, vals_m, n, n)
    K = (K + K') / 2    # VBDM.m: d = (d+d')/2
    # K = max.(K, K')    # not used; keep for reference

    # Step 10: α-normalize with main kernel density
    # q^S(xᵢ) = Σⱼ K^S(xᵢ,xⱼ) / ρ(xᵢ)^d  (Berry & Harlim 2016, Theorem 1 / B.1)
    # K̃(xᵢ,xⱼ) = K(xᵢ,xⱼ) / (q^S(xᵢ)^α · q^S(xⱼ)^α)
    # VBDM.m: qest = sum(d,2)./rho.^dim; Dinv1*d*Dinv1 with Dinv1=qest.^(-alpha)
    q = vec(sum(K; dims = 2)) ./ (ρ .^ d_T)
    q_α = q .^ α_T
    Dinv1 = Diagonal(one(T) ./ q_α)
    K̃ = Dinv1 * K * Dinv1
    K̃ = (K̃ + K̃') / 2    # symmetrize again after normalization

    # Step 11: Scaled row sums (invariant measure proxy)
    # P(xᵢ) = ρ(xᵢ)² · Σⱼ K̃(xᵢ,xⱼ)
    # VBDM.m: peqoversample = (rho.^2).*(sum(d,2))
    K̃_rowsums = vec(sum(K̃; dims = 2))
    P = ρ .^ 2 .* K̃_rowsums    # n-vector

    all(>(zero(T)), P) || throw(
        ArgumentError(
        "Some entries of P = ρ²·rowsum(K̃) are non-positive. Data may be degenerate " *
        "— if it has many duplicate/near-duplicate points, this can happen when the " *
        "(auto-estimated or user-supplied) intrinsic dimension d is large enough " *
        "that ρ over/underflows — try a smaller d."
    )
    )

    # Step 12: Symmetrized generator L̂
    # L̂ = D_P^{-1/2} K̃ D_P^{-1/2} - diag(ρ⁻² - 1)
    # VBDM.m: Dinv2*d*Dinv2 - spdiags(rho.^(-2)-1, 0, N, N)
    # Berry & Harlim (2016), unnumbered §3 symmetric-matrix derivation, p. 8 (symmetrized
    # generator).
    # Eigenvalues of L̂ lie in (-1, 1] with the trivial eigenvalue ≈ 1. This matches VBDM.m's
    # +I-shifted construction (it subtracts ρ⁻²-1, not the bare -ρ⁻² of the paper's [page 8]
    # formula), not the un-shifted paper's own "closest to λ0=0" wording — VBDM.m is the
    # correct reference for this convention.
    D_Pinvsqrt = Diagonal(one(T) ./ sqrt.(P))
    # Subtract the diagonal correction (ρ_i^{-2} - 1 per point) in one shot. K̃ has no
    # stored diagonal entries (no self-loops in the k-NN graph), so mutating L̂[i,i] in a
    # loop would trigger a structural sparse-matrix insertion per point — O(n·nnz)
    # overall. Subtracting a Diagonal once is O(nnz) and gives a bit-identical result.
    L̂ = D_Pinvsqrt * K̃ * D_Pinvsqrt - Diagonal(one(T) ./ ρ .^ 2 .- one(T))

    # Step 13: Spectral decomposition
    # L̂ is symmetric; use ARPACK LR (largest real = closest to 1).
    # VBDM.m: [q,b] = eigs(d, nvars, 1, opts)  — shift σ=1 (eigenvalues nearest 1), not the
    # string 'LR'; our :LR is result-equivalent for this leading spectrum since the trivial
    # eigenvalue sits at the maximum ≈1.
    # VBDM.m:118 additionally rescales eigenvalues b -> b^(1/ε), mapping the one-step
    # generator-matrix eigenvalues (1+εμ) to the time-1 diffusion eigenvalues e^μ. We
    # deliberately do NOT replicate this: (i) it only rescales eigenvalues, not
    # eigenvectors, so it changes no geometry; (ii) BuildModelVBDM.m discards VBDM's
    # eigenvalues entirely (`[basis,~,epsilon,peq,qest] = VBDM(...)`), so it is unused in
    # the reference forecasting pipeline; (iii) it is numerically unsafe to port — L̂ admits
    # negative eigenvalues (see the (-1,1] note above), for which `x^(1/ε)` is complex in
    # MATLAB and throws `DomainError` in Julia for non-integer `1/ε`. We return the raw
    # matrix eigenvalues `1+εμ ∈ (0,1)`, which are exactly the discrete-diffusion
    # eigenvalues the embedding `z = λ^t ψ` scales by.
    λ, Ψ = spectral_decomp(L̂, r; maxiter, tol)
    Ψ = D_Pinvsqrt * Ψ    # recover L eigenvectors U = P^{-1}Û (VBDM.m:113)

    # q^{c₁-1}-weighted L² normalization. Berry, Giannakis & Harlim (2015), Appendix A: the
    # columns U=P^{-1}Û are orthonormal in the P²-weighted inner product, with
    # P²ᵢᵢ = q(xᵢ)^{c₁-1} + O(ε); here `P` (Step 11) ∝ q^{c₁-1}. At the default c₁=1
    # (α=-d/4), P is uniform to O(ε) and this reduces to plain L²; for c₁≠1 (e.g. the
    # Laplace-Beltrami choice α=1/2-d/4, c₁=0) the weight is required for the eigenvectors
    # to be orthonormal w.r.t. the sampling/invariant measure. Matches VBDM.m:133-135:
    # `q(:,i)/sqrt(mean(q(:,i).^2.*(peq./qest)))`, where `peq./qest ∝ P`.
    w = P ./ mean(P)
    Ψ ./= sqrt.(sum(abs2.(Ψ) .* w; dims = 1) ./ n)
    fix_signs!(Ψ)

    return VariableBwDiffusionMap(
        X_mat, λ, Ψ, ρ0, ρ, q0, q_α, T(ρ_mean), ϵ0_T, d_T,
        n_neighbors, k0, ϵ_T, α_T, β_T, t
    )
end

## DiffusionMap convenience dispatch ##

"""
    fit(DiffusionMap, X, r=2; kernel=VariableBandwidth(), kwargs...) -> DiffusionMap

Convenience dispatcher. `kernel=VariableBandwidth()` (default) →
`fit(VariableBwDiffusionMap, ...)`. `kernel=FixedBandwidth()` →
`fit(FixedBwDiffusionMap, ...)`. All other kwargs forwarded unchanged.
"""
function fit(::Type{DiffusionMap}, X::AbstractMatrix{<:AbstractFloat}, r::Int = 2;
        kernel::DiffusionKernel = VariableBandwidth(), kwargs...)
    _fit_dmap(kernel, X, r; kwargs...)
end

_fit_dmap(::FixedBandwidth, X, r; kwargs...) = fit(FixedBwDiffusionMap, X, r; kwargs...)
function _fit_dmap(::VariableBandwidth, X, r; kwargs...)
    fit(VariableBwDiffusionMap, X, r; kwargs...)
end
