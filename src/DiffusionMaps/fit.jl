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

# Promote to Float64 for the eigensolve while **preserving the matrix wrapper**.
# `Float64.(A)` on a `Symmetric{Float32,<:SparseMatrixCSC}` returns a dense `Matrix`,
# silently turning an O(nk) solve into an O(n²) one, so `Symmetric` gets its own method
# that promotes the parent and rewraps. See `spectral_decomp` for why Float64 is forced.
_promote64(A::AbstractMatrix{Float64}) = A
_promote64(A::AbstractMatrix{<:AbstractFloat}) = Float64.(A)
_promote64(A::Symmetric{Float64}) = A
_promote64(A::Symmetric{<:AbstractFloat}) = Symmetric(Float64.(parent(A)), Symbol(A.uplo))

# The shift used by the automatic retry (and the value to imitate when passing `sigma`
# manually). NOT exactly 1: 1 *is* an eigenvalue of both operators, so `A - I` is exactly
# singular, and `factorize` on the indefinite `Symmetric{<:SparseMatrixCSC}` does not
# refuse it — CHOLMOD's LDLᵀ returns a factorization whose solves are contaminated in the
# null direction, and ARPACK then "converges" (its Ritz residuals are measured in the
# *transformed* problem) to eigenvectors that are wrong in the original one. Measured on
# the circle fixture: max‖L̂v - λv‖ = 2.3e-2 at σ=1, versus 8.0e-16 at σ=1+1e-3, for the
# same 20 matvecs. Offsetting just past the spectrum's maximum makes `A - σI` negative
# definite and nonsingular while leaving "nearest σ" and "largest" the same set.
const _SHIFT_INVERT_σ = 1.0 + 1e-3

# One `eigs` call. `sigma === nothing` is regular mode with `which=:LR` (largest real);
# a numeric `sigma` is ARPACK shift-invert mode, where `which` refers to the *transformed*
# spectrum `1/(λ-σ)`, so `:LM` is what selects the eigenvalues nearest `σ`. Both operators
# here have their maximum eigenvalue exactly at 1, so `:LR` and a shift just above 1 select
# the same set — this is `VBDM.m:111`'s `eigs(d, nvars, 1, opts)` strategy.
function _eigs_call(A64::AbstractMatrix{Float64}, nev::Int;
        maxiter::Int, tol::Float64, sigma::Union{Nothing, Real})
    if isnothing(sigma)
        λ, Φ, nconv, _, _, _ = eigs(A64; nev, which = :LR, maxiter, tol)
        return λ, Φ, nconv
    end
    λ, Φ, nconv, _, _, _ = eigs(
        A64; nev, sigma = Float64(sigma), which = :LM, maxiter, tol)
    return λ, Φ, nconv
end

# `eigs` behind a function barrier, with the shift-invert fallback and the actionable
# rethrow. Keeping it out of `spectral_decomp` avoids a `local`-across-`try` binding there.
function _eigs_or_rethrow(A64::AbstractMatrix{Float64}, nev::Int;
        maxiter::Int, tol::Float64, sigma::Union{Nothing, Real})
    try
        return _eigs_call(A64, nev; maxiter, tol, sigma)
    catch e
        e isa Arpack.XYAUPD_Exception || rethrow()
        if isnothing(sigma)
            # Automatic shift-invert retry, the reference implementation's strategy.
            # Non-convergence here is almost always eigenvalue clustering at the top of the
            # spectrum, which is exactly what shift-invert cures and what regular-mode
            # Lanczos is worst at (measured: 20 matvecs vs 306). It costs one sparse
            # `factorize` of an indefinite `Symmetric{<:SparseMatrixCSC}`, which CHOLMOD's
            # LDLᵀ is entitled to refuse — hence the guard, and hence a fallback rather than
            # the default. We were about to throw regardless, so a failed retry loses
            # nothing; a *silently wrong* one would not, which is what the residual
            # post-condition in `spectral_decomp` is for.
            try
                return _eigs_call(A64, nev; maxiter, tol, sigma = _SHIFT_INVERT_σ)
            catch
            end
        end
        throw(ErrorException(
            "ARPACK failed to converge $nev eigenpair(s) within maxiter=$maxiter " *
            "iterations at tol=$tol, and the automatic shift-invert retry at " *
            "sigma=$(_SHIFT_INVERT_σ) also failed. " *
            "This usually means the top eigenvalues are " *
            "clustered (often from near-disconnected components in the k-NN graph — " *
            "try increasing n_neighbors) or that r is close to n. Try increasing " *
            "maxiter and/or tol. Original error: $(sprint(showerror, e))"
        ))
    end
end

"""
    spectral_decomp(A, r; maxiter, tol, sigma) -> (λ, Φ)

Compute the top `r` non-trivial eigenpairs of the symmetric matrix `A` via ARPACK, drop
the trivial leading eigenpair (eigenvalue exactly 1 for both the Coifman-Lafon and the
Berry-Harlim operator), and return the rest sorted by descending eigenvalue. Signs are
*not* fixed here — each caller rescales `Φ` by a positive diagonal afterwards, so
`fix_signs!` belongs at the end of the caller, not here.

Pass `A` wrapped in `Symmetric`: `Arpack` selects Lanczos vs Arnoldi with an exact
`issymmetric(A)` test, and a `Diagonal*Sparse*Diagonal` product is symmetric only up to
one ulp. `A` is promoted to `Float64` (wrapper-preservingly) because the default
`tol=1e-10` is below `eps(Float32)`, so a single-precision solve could never converge to
it; a `Float32` fit therefore still peaks at `Float64` memory here.

`tol` defaults to `1e-10` rather than ARPACK's own `0.0`, which is its convention for
"converge to full machine precision" and is far stricter than the method's own
`O(ε) + O(N^{-1/2}ε^{-d/4-1/2})` discretization error.

`sigma` selects ARPACK's shift-invert mode (eigenvalues nearest `sigma`) instead of
regular mode. It is `nothing` by default, and `$(_SHIFT_INVERT_σ)` is tried automatically
if regular mode fails to converge — it needs ~15× fewer matrix-vector products, which is
the structural cure for the eigenvalue clustering that makes regular mode fail. **Do not
pass `sigma = 1`**: 1 is exactly an eigenvalue of both operators, `A - I` is exactly
singular, and the resulting factorization yields eigenvectors that are wrong by ~1e-2
while still reporting convergence. Shift just past the spectrum's maximum instead. Every
solve is verified against a residual post-condition regardless.
"""
function spectral_decomp(
        A::AbstractMatrix{T},
        r::Int;
        maxiter::Int = 1000,
        tol::Real = 1e-10,
        sigma::Union{Nothing, Real} = nothing
) where {T <: AbstractFloat}
    A64 = _promote64(A)
    λ64, Φ64, nconv = _eigs_or_rethrow(
        A64, r + 1; maxiter, tol = Float64(tol), sigma)

    # With `A` wrapped in `Symmetric` this cannot fire — which is exactly why it is an
    # assertion rather than a silent `real.()`. On the Arnoldi path a genuinely complex
    # Ritz pair comes back as two columns with the *same* real part (Arpack.jl's
    # libarpack.jl:266-269), so discarding the imaginary part would hand back two
    # duplicated embedding coordinates with no diagnostic — and diffusion maps routinely
    # have exactly degenerate eigenvalues (circle, sphere).
    maximum(abs, imag.(λ64)) ≤ sqrt(eps(Float64)) * maximum(abs, λ64) || error(
        "Eigensolver returned complex eigenvalues for a matrix that should be symmetric. " *
        "Wrap the operator in `Symmetric` before calling `spectral_decomp`."
    )

    # Residual post-condition: `‖Av - λv‖` in the *original* problem. ARPACK measures its
    # own convergence in whatever problem it iterated on, which in shift-invert mode is the
    # transformed one — so a poorly conditioned `factorize(A - σI)` can report convergence
    # while returning eigenvectors that are badly wrong here. Costs one SpMV per mode
    # against ARPACK's 20-300, and turns a silent wrong answer into a diagnosable one.
    # The 1e4 factor is deliberately generous: a converged solve measures ~1e-11 at the
    # default tol=1e-10 (so ~5 orders of margin), while the singular-shift failure measures
    # 1e-2 to 1e0 (so ~4 orders of detection margin). It also absorbs the fact that ARPACK's
    # residual is relative to ‖A‖, which for L̂ can exceed the returned |λ| ≈ 1.
    resid = maximum(
        norm(A64 * view(Φ64, :, j) - λ64[j] * view(Φ64, :, j)) for j in eachindex(λ64))
    resid ≤ 1e4 * max(Float64(tol), eps(Float64)) * max(1.0, maximum(abs, λ64)) || error(
        "Eigensolver reported convergence but the eigenpairs do not satisfy Av = λv " *
        "(max residual $resid). If `sigma` was passed, it is probably at or extremely " *
        "close to an eigenvalue, making `A - sigma*I` singular; shift it away."
    )

    λ = T.(real.(λ64))
    Φ = T.(real.(Φ64))

    # Drop the trivial leading eigenpair (eigenvalue exactly 1 for both operators)
    perm = sortperm(λ, rev = true)[2:end]
    λ = λ[perm]
    Φ = Φ[:, perm]

    # Post-condition. ARPACK can return fewer pairs than requested (`nconv < nev`, or a
    # silent `nev` reduction when `nev > nevmax`). Previously that only warned, and the
    # model was then built with `outdim(m) < r` — a silently narrower phase space than the
    # caller asked for, which feeds the row-range arithmetic in the encoding stage.
    length(λ) == r || error(
        "ARPACK returned only $(length(λ) + 1) of the $(r + 1) requested eigenpairs " *
        "(nconv=$nconv), so fewer than r=$r components are available. This usually means " *
        "the top eigenvalues are clustered (often from near-disconnected components in " *
        "the k-NN graph — try increasing n_neighbors) or that r is close to n. Try " *
        "increasing maxiter and/or tol, or requesting fewer components."
    )

    # The eigenvalue 1 has multiplicity equal to the number of connected components, so
    # "the" trivial eigenpair is only unique when the graph is connected (Coifman & Lafon
    # 2006, Appendix A, p. 21: "The graph being connected, it is also irreducible…").
    # Otherwise `[2:end]` hands back a component indicator as the leading coordinate.
    # sklearn's SpectralEmbedding warns for the same reason.
    (one(T) - λ[1]) < 100 * max(T(tol), eps(T)) && @warn(
        "The second eigenvalue is numerically 1 (1-λ₁ = $(1 - λ[1])). The k-NN graph is " *
        "(near-)disconnected, so the leading 'non-trivial' coordinate is a component " *
        "indicator, not a geometric coordinate. Increase n_neighbors."
    )

    return λ, Φ
end

## k-NN kernel assembly ##

# Build the n×n sparse k-NN kernel from an `allknn` result, plus the K(xᵢ,xᵢ) = 1 diagonal.
#
# `idx`/`dist` come from `allknn`, so every stored neighbour is a genuine *other* point:
# self-exclusion is by index, not by an assumption about tie order. The self entry is then
# added back deliberately, exactly once, with value `exp(0) = 1` — every kernel in this
# file evaluates to 1 at zero distance regardless of its bandwidth. Both papers sum over
# j = 1…N inclusive (C&L §5; B&H Theorem 1, and Appendix B.1 explicitly), `VBDM.m:53,93`
# keep their self column, and pyDiffMap stores it as an explicit zero distance; omitting it
# biases the generator eigenvalues by 10-20 % in a way that does not vanish with k or n.
#
# `f(i, j, d2) -> T` gives the off-diagonal value. It is inlined through the function
# barrier, so this costs nothing over three hand-written copies of the loop.
function _knn_kernel(
        idx::Vector{<:Vector{Int}},
        dist::Vector{<:Vector{<:Real}},
        n::Int,
        k::Int,
        ::Type{T},
        f::F
) where {T <: AbstractFloat, F}
    rows = Vector{Int}(undef, n * k + n)
    cols = Vector{Int}(undef, n * k + n)
    vals = Vector{T}(undef, n * k + n)
    ptr = 0
    @inbounds for i in 1:n
        idx_i, dist_i = idx[i], dist[i]
        for r_nb in 1:k
            j = idx_i[r_nb]
            ptr += 1
            rows[ptr] = i
            cols[ptr] = j
            vals[ptr] = f(i, j, T(dist_i[r_nb])^2)
        end
    end
    @inbounds for i in 1:n    # K(xᵢ,xᵢ) = exp(0) = 1
        ptr += 1
        rows[ptr] = i
        cols[ptr] = i
        vals[ptr] = one(T)
    end
    return sparse(rows, cols, vals, n, n)
end

# The `normd2` vector `select_bandwidth_bgh` sweeps over: the k-NN pairs' bandwidth-scaled
# squared distances, followed by the n self-distances (all exactly 0). Always Float64 —
# the sweep is done in double precision even for a Float32 fit, which is what keeps the
# grid search from being quantized by Float32 roundoff (verified: identical grid point
# selected in both precisions). `g(i, j) -> Float64` is the pairwise bandwidth scale.
function _knn_normd2(
        idx::Vector{<:Vector{Int}},
        dist::Vector{<:Vector{<:Real}},
        n::Int,
        k::Int,
        g::G
) where {G}
    v = Vector{Float64}(undef, n * k + n)
    ptr = 0
    @inbounds for i in 1:n
        idx_i, dist_i = idx[i], dist[i]
        for r_nb in 1:k
            j = idx_i[r_nb]
            ptr += 1
            v[ptr] = Float64(dist_i[r_nb])^2 / g(i, j)
        end
    end
    @inbounds for i in 1:n    # self-distances; see `select_bandwidth_bgh`
        ptr += 1
        v[ptr] = 0.0
    end
    return v
end

## Bandwidth selection ##

"""
    _bw_median_fixed(idx, dist) -> T

Common median-distance heuristic for the fixed-bandwidth Gaussian kernel. Returns
`ϵ = median(d²ᵢⱼ)` over k-NN pairs. With kernel `exp(-d²/ϵ)` this sets `exp(-1)` at the
median distance. Coifman & Lafon (2006) do not specify this heuristic — they give only
asymptotic growth criteria for ϵ (Criteria 4 and 5, p. 19), not a concrete recipe.
"""
function _bw_median_fixed(
        idx::Vector{<:Vector{Int}},
        dist::Vector{<:Vector{T}}
) where {T <: AbstractFloat}
    n = length(idx)
    k = length(idx[1])    # neighbours exclude self by index (`allknn`), so all k are genuine
    d2 = Vector{T}(undef, n * k)
    ptr = 0
    @inbounds for i in 1:n
        @simd for r in 1:k
            ptr += 1
            d2[ptr] = T(dist[i][r])^2
        end
    end
    return median!(d2)    # `d2` is ours; `median` would defensively copy before sorting
end

# BGH's ε sweep grid, fixed for `VBDM.m` parity — it is not a tunable. Berry, Giannakis &
# Harlim (2015), Appendix A: "we simply evaluate T(ϵ) for ϵ = 2^l where l = −30, −29.9,
# ..., 9.9, 10", i.e. `VBDM.m:33`'s `epss = 2.^(-30:.1:10)`. Written as `2.0 .^ range(…)`
# rather than `exp.(range(log(2^-30), …))` so it is *exactly* that grid rather than a ulp
# away — this function's whole purpose is literal parity. Module-level constants because
# they are compile-time constants that were previously rebuilt on every call.
const _BGH_ϵs = collect(2.0 .^ range(-30, 10; length = 401))
const _BGH_Δlog_ϵs = diff(log.(_BGH_ϵs))

"""
    select_bandwidth_bgh(normd2, factor) -> (ϵ_star::Float64, d_int::Float64)

BGH automatic bandwidth selection (Berry, Giannakis & Harlim 2015, *Phys Rev E* 91:032915).

Sweeps `ϵ` over the fixed grid `_BGH_ϵs` and computes `S(ϵ) = Σ exp(-normd2/(factor·ϵ))`.
The argmax of `d(log S)/d(log ϵ)` gives `ϵ*`, taken as the maximizing grid point (left
endpoint) — not an interpolated value (BGH Eq. (A7); `VBDM.m:88` for the main kernel,
`VBDM.m:46` for the pre-kernel). The slope there estimates `d_int ≈ 2·slope_max`
(`VBDM.m:48`).

`normd2` must include n self-distances (= 0). The usual reason given is numerical
(`S(ϵ_min) ≥ n > 0`, so the argmax cannot collapse to `ϵ_min`), but the real one is
definitional: BGH define `T(ϵ) ≡ (1/N²)Σ_{i,j=1}^N K_ϵ(xᵢ,xⱼ)` including `i = j`, and note
that "when ε is too small we find T approaches 1/N" — a limit that exists *because* of
those terms. `VBDM.m` gets them for free from its self-inclusive `knnCPU` column;
`pyDiffMap` appends them explicitly, as we do.

`factor` is 2 for the pre-kernel (pilot density) and 4 for the main kernel — this split is
given explicitly in Berry, Giannakis & Harlim (2015), Appendix A, Eq. (A4) (pilot, factor 2)
and Eq. (A2) (main, factor 4), and matches `VBDM.m:44,85`.

Two deliberate divergences from the paper, both shared with `VBDM.m`:

  * BGH's `T(ϵ)` is the full `N²` double sum; we sum only the `n·k` k-NN pairs. Once `ϵ`
    grows past the k-NN radius `S(ϵ)` saturates instead of continuing toward `N²`, which
    biases `d̂` **low** relative to the full sum (measured: 3-24 % at `n_neighbors = ⌈√n⌉`,
    worse at larger `d`). Against ground truth it is not uniformly worse — the truncation
    also acts as a locality prior — but pass `d` explicitly if the intrinsic dimension is
    known. `α = -d̂/4` gives `c₁ = 1` identically for any `d̂`, so this bias does not change
    which limiting operator is estimated.
  * BGH re-estimate `d` from the main kernel as well ("a new estimate of `d`… these new
    values of ε and d can be different"). We keep the pre-kernel's `d`, as `VBDM.m` does.
"""
function select_bandwidth_bgh(normd2::Vector{Float64}, factor::Int)
    ϵs = _BGH_ϵs
    S = Vector{Float64}(undef, length(ϵs))
    inv_f = 1.0 / factor
    @inbounds for k in eachindex(ϵs)
        c = inv_f / ϵs[k]
        s = 0.0
        @simd for x in normd2
            s += exp(-x * c)
        end
        # No logsumexp shift: `normd2 ≥ 0` and `c > 0`, so every term is in (0,1] and
        # overflow is impossible; and the appended self-zeros give ≥ n terms equal to
        # exactly 1, so `s ≥ n` and the sum cannot underflow to 0 either. Bit-identical to
        # the shifted form, and ~2× faster with no temporaries.
        S[k] = log(s)
    end

    slopes = diff(S) ./ _BGH_Δlog_ϵs
    k_star = argmax(slopes)
    ϵ_star = ϵs[k_star]
    d_int = 2slopes[k_star]
    return ϵ_star, d_int
end

## FixedBwDiffusionMap — fit ##

"""
    fit(FixedBwDiffusionMap, X, r=2; n_neighbors, ϵ, α, t, maxiter, tol, sigma) -> FixedBwDiffusionMap

Fit a fixed-bandwidth diffusion map to the `n_in × n` data matrix `X`.

Implements Coifman & Lafon (2006), Sections 3.1 and Appendix A. Every step cites the
corresponding formula from that paper — most of §3.1 and Appendix A are unnumbered prose,
not numbered equations; each comment below says so explicitly rather than inventing an
equation number the paper doesn't use.

# Keyword arguments
- `n_neighbors::Int=ceil(√n)`: k-NN graph size, counting **non-self** neighbours. No
  source prescribes a fixed value; this default matches the data-size scaling used by the
  author's own driver script (`BuildModelVBDM.m:21`: `k = ceil(sqrt(T))`), and (unlike a
  fixed constant) is always valid regardless of dataset size. NB `VBDM.m`'s `k` *includes*
  the self column, so the exactly-equivalent default there is `ceil(√n) - 1`; the scaling
  claim is unaffected.
- `ϵ::Union{Nothing,Real}=nothing`: Gaussian bandwidth. `nothing` triggers the median
  heuristic `ϵ = median(‖xᵢ-xⱼ‖²)` over k-NN pairs.
- `α::Real=0.5`: density normalization (0=graph Laplacian, 0.5=Fokker-Planck,
  1=Laplace-Beltrami). This is a package default (the Fokker-Planck case, and the value
  Berry & Harlim (2016) use for their own fixed-bandwidth comparison baseline in their
  non-compact examples) — Coifman & Lafon present all three values as equally canonical
  special cases with no single one author-prescribed.
- `t::Int=1`: diffusion time. Here `λ` are genuine Markov eigenvalues, so `t` is exactly
  Coifman & Lafon §2.2's number of diffusion steps. (`VariableBwDiffusionMap`'s `t` counts
  steps of a *generator* matrix and means something different — see that method.)
- `maxiter::Int=1000`, `tol::Real=1e-10`, `sigma::Union{Nothing,Real}=nothing`: ARPACK
  parameters; see `spectral_decomp`'s docstring. `tol=0.0`, ARPACK's own default, is a
  footgun here. `sigma` opts into shift-invert mode and is tried automatically at
  `sigma=1.001` (not `1.0` — see `spectral_decomp`'s docstring for why) if regular mode
  fails to converge.

`Ψ` is normalized so that `(1/n)Σᵢ Ψⱼ(xᵢ)²·d(xᵢ)/mean(d) = 1` — the `d`-weighted
(invariant-measure) L² norm of C&L Appendix A, on the same `√n` Monte-Carlo scale as
`VariableBwDiffusionMap`, so the two kernels return embeddings of comparable magnitude.

A `Float32` fit still peaks at `Float64` memory during the eigensolve: the promotion in
`spectral_decomp` is deliberate (`tol=1e-10 < eps(Float32)`). `Float32` buys storage of
`X`, `Ψ` and the kernel assembly, not the solve.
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
        tol::Real = 1e-10,
        sigma::Union{Nothing, Real} = nothing
)
    T = eltype(X)
    n = size(X, 2)

    # These bounds are duplicated in `FixedBwDiffusionMap`'s inner constructor, which is a
    # public entry point and must stand alone. Keep both copies in sync; do not merge.
    r > 0 || throw(ArgumentError("r must be positive, got $r"))
    # r+1 eigenpairs are requested (one is the trivial pair) and ARPACK's symmetric path
    # caps nev at n-1, so r + 2 ≤ n.
    r + 2 ≤ n || throw(ArgumentError("r ($r) must satisfy r + 2 ≤ n, got n = $n"))
    n_neighbors > 0 ||
        throw(ArgumentError("n_neighbors must be positive, got $n_neighbors"))
    n_neighbors < n || throw(ArgumentError("n_neighbors ($n_neighbors) must be < n = $n"))
    # Coifman & Lafon §3.1 step (1) says only "Fix α ∈ R"; 0/½/1 are the three
    # interpretable members, not the whole family. This is a package restriction (it keeps
    # `q^α` and the Nyström α-normalization in a regime we have tested), not a theorem.
    zero(T) ≤ T(α) ≤ one(T) ||
        throw(ArgumentError("this package restricts α to 0 ≤ α ≤ 1, got $α"))
    t ≥ 0 || throw(ArgumentError("t must be nonneg, got $t"))

    X_mat = X isa Matrix{T} ? X : Matrix{T}(X)
    α_T = T(α)

    # Step 1: k-NN graph
    # `allknn` returns each training point's `n_neighbors` nearest *other* points: it
    # excludes the point itself **by index**, not by assuming the self entry sorts first.
    # That assumption is false under exact duplicates (tie order is arbitrary), which used
    # to give duplicated points a sporadic self-loop and one fewer genuine neighbour.
    # Requires NearestNeighbors ≥ 0.4.27 (the compat floor in Project.toml).
    tree = KDTree(X_mat)
    idx, dist = allknn(tree, n_neighbors, true)

    # Step 2: Bandwidth
    ϵ_T = isnothing(ϵ) ? _bw_median_fixed(idx, dist) : T(ϵ)
    ϵ_T > zero(T) || throw(ArgumentError("ϵ must be positive, got $ϵ_T"))

    # Step 3: Sparse Gaussian kernel
    # K_ϵ(xᵢ,xⱼ) = exp(-‖xᵢ-xⱼ‖²/ϵ)
    # Coifman & Lafon (2006), §3, unnumbered isotropic kernel (p. 13).
    # `_knn_kernel` supplies the K_ϵ(xᵢ,xᵢ)=1 diagonal; C&L Appendix A (p. 21) makes
    # k(x,x) > 0 the hypothesis giving the chain aperiodicity, and hence the "apart from λ₀,
    # all other eigenvalues have magnitude strictly less than 1" that the Dₜ isometry rests
    # on. Omitting it roughly doubled the depth of the negative eigenvalue tail. The
    # symmetrization below leaves an exact diagonal untouched, so assembling it here loses
    # nothing.
    K = _knn_kernel(idx, dist, n, n_neighbors, T, (i, j, d2) -> exp(-d2 / ϵ_T))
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
    # step (3) (p. 14); finite-data form also given unnumbered in §5 (p. 18). NB §5's own
    # `p̄_{ε,α} = k_ε/(d^{(α)}(xᵢ)d^{(α)}(xⱼ))` display is internally inconsistent (bare k_ε,
    # and a two-sided division); §3.1's `p_{ε,α} = k^{(α)}/d^{(α)}(x)` is the correct one and
    # is what this code implements. Do not "fix" the code toward §5's printed p̄.
    d_vec = vec(sum(K̃; dims = 2))

    # Step 7: Symmetric conjugate A = D^{-1/2} K̃ D^{-1/2}
    # Coifman & Lafon (2006), Appendix A, unnumbered conjugation a(x,y) = k(x,y)/(√π(x)√π(y))
    # (p. 21). (Eq. (A.1), just below it, is the powers-of-P spectral expansion, a different
    # formula — not this conjugation.) NB the paper's own text renders the same relation two
    # ways, `a = (√π(x)/√π(y))p(x,y)` and `a = k(x,y)√π(x)√π(y)`; only the division is
    # consistent with `A = Π^{1/2}PΠ^{-1/2}`, and that is what is implemented.
    sqrt_d = sqrt.(d_vec)
    D_invsqrt = Diagonal(inv.(sqrt_d))
    # `Diagonal * Sparse * Diagonal` is symmetric in exact arithmetic but off by up to one
    # ulp in floating point ((aᵢKᵢⱼ)aⱼ vs (aⱼKⱼᵢ)aᵢ). `Arpack` tests `issymmetric(A)`
    # exactly, so without this wrapper every solve silently runs Arnoldi on a symmetric
    # problem — complex arithmetic, ~1.7× slower, `nevmax = n-2` instead of `n-1`, and
    # duplicated coordinates for degenerate eigenvalues.
    A = Symmetric(D_invsqrt * K̃ * D_invsqrt)

    # Step 8: Spectral decomposition
    λ, Φ = spectral_decomp(A, r; maxiter, tol, sigma)

    # Step 9: Recover Markov eigenvectors ψₖ = D^{-1/2} ϕₖ
    # Coifman & Lafon (2006), Appendix A, p. 21. The paper prints ψₗ(x) = φₗ(x)/π(x), but
    # that is a typo: its own φ₀ = √π and ψ₀ ≡ 1 force ψₗ = φₗ/√π, and {ϕₗ} orthonormal in
    # L²(X, dμ/π) forces ϕₗ = φₗ√π. `D^{-1/2}Φ` implements the correct relation.
    Ψ = Φ ./ sqrt_d    # n × r; a per-row rescale, not a matmul
    # d-weighted L² normalization, the discrete form of C&L Appendix A's "{φₗ} is
    # orthonormal in L²(X,dμ), so ψₗ = φₗ/√π". That is the normalization under which
    # Proposition 1's ‖Ψₜ(x)-Ψₜ(y)‖ = Dₜ(x,y) isometry holds, and `d_vec` is the discrete
    # π up to a constant. ARPACK already returns Φ with unit Euclidean columns, so the
    # columns of Ψ arrive with Σᵢψₗ(xᵢ)²d(xᵢ) = 1 exactly; dividing by the *same* constant
    # √(n·mean(d)) for every mode therefore preserves their relative weighting (a per-mode
    # rescale to unit ℓ² does not, and broke the isometry by up to 4%) while landing on
    # the same (1/n)Σ Monte-Carlo scale as the VariableBw path (VBDM.m:134), so the two
    # model types return embeddings on one scale.
    w = d_vec ./ mean(d_vec)
    Ψ ./= sqrt.(sum(abs2.(Ψ) .* w; dims = 1) ./ n)
    fix_signs!(Ψ)

    # `tree` is passed through: the inner constructor would otherwise build a second
    # KDTree over the same data and throw this one away.
    return FixedBwDiffusionMap(X_mat, λ, Ψ, q_α, n_neighbors, ϵ_T, α_T, t, tree)
end

## VariableBwDiffusionMap — fit ##

"""
    fit(VariableBwDiffusionMap, X, r=2; n_neighbors, k0, ϵ, d, α, β, t,
        maxiter, tol, sigma) -> VariableBwDiffusionMap

Fit a variable-bandwidth diffusion map to the `n_in × n` data matrix `X`.

Implements Berry & Harlim (2016), Section 3, following the author's MATLAB reference
code (VBDM.m in github.com/tyrusberry/Diffusion-Forecast). Every step cites the
corresponding formula from that paper — most of Section 3 is unnumbered prose, not
numbered equations; each comment below says so explicitly rather than inventing a
"§3.x" label the paper doesn't use. Bandwidth selection follows BGH (Berry, Giannakis
& Harlim 2015, *Phys Rev E* 91:032915) automatically for both stages.

# Keyword arguments
- `n_neighbors::Int=ceil(√n)`: k-NN count for kernel construction, counting **non-self**
  neighbours. No source prescribes a fixed value; this default matches the data-size
  scaling used by the author's own driver script (`BuildModelVBDM.m:21`:
  `k = ceil(sqrt(T))`), and (unlike a fixed constant) is always valid regardless of
  dataset size. NB `VBDM.m`'s `k` *includes* the self column, so the exactly-equivalent
  default there is `ceil(√n) - 1`; the scaling claim is unaffected.
- `k0::Int=8`: k-NN count for pilot bandwidth. Berry & Harlim (2016), unnumbered §3 text,
  ("we use k0 = 8 nearest neighbors"), independently corroborated by Berry, Giannakis
  & Harlim (2015), Appendix A ("Following [5] we used k0 = 8 in all of our examples"). The
  forecasting driver `BuildModelVBDM.m:22` itself defaults to `k2=16` for building forecast
  models, but both papers use 8 in every worked example of the underlying algorithm.
- `ϵ::Union{Nothing,Real}=nothing`: main kernel bandwidth. `nothing` runs BGH automatically.
- `d::Union{Nothing,Real}=nothing`: intrinsic dimension. `nothing` infers from BGH. That
  estimate uses the k-NN-truncated sum rather than BGH's full `N²` double sum and is
  biased low relative to it by roughly 3-25 % at `n_neighbors = ⌈√n⌉` — see
  `select_bandwidth_bgh`. Pass `d` explicitly if the intrinsic dimension is known.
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
- `t::Int=1`: number of steps of the **discrete generator matrix** `1 + εL`, *not* a
  diffusion time in the fixed-bandwidth sense. Because `λ = 1 + εμ ≈ 1`, one step
  corresponds to diffusion time `ε` — typically `O(10⁻³)` at the BGH-selected bandwidth —
  so `t` has almost no effect unless it is `O(1/ε)`. To weight coordinates by diffusion
  time `τ`, use `λ^(τ/ε)` (equivalently `VBDM.m:118`'s `λ^(1/ε)` convention) rather than
  `t = τ`. `t::Int` also keeps `λ^t` real for the negative eigenvalues `L̂` admits.
- `maxiter::Int=1000`, `tol::Real=1e-10`, `sigma::Union{Nothing,Real}=nothing`: ARPACK
  parameters; see `spectral_decomp`'s docstring. `tol=0.0`, ARPACK's own default, is a
  footgun here. `sigma` opts into shift-invert mode (this is what `VBDM.m:111` does) and
  is tried automatically at `sigma=1.001` (not `1.0` — see `spectral_decomp`'s docstring
  for why) if regular mode fails to converge.

Berry & Harlim (2016) Corollary 1's admissibility conditions (`β < 0`, `c₂ < 0`, `c₁ ≥ 0`)
are checked and `@warn` on violation — the fit still proceeds, since it remains a
computable diagnostic object and `d` is auto-estimated. Use `@quietly` to silence.

Points with `≥k0-1` exact duplicates among their neighbors (e.g. from delay-embedding
periodic/quasi-periodic data) get a pilot bandwidth `ρ0` of exactly 0. Rather than
erroring, this is floored to the smallest genuinely nonzero `ρ0` in the data, with a
`@warn` reporting how many points were affected. Such points then embed
(near-)identically to their duplicates — but note that their `ρ0`, and hence `q₀` and
`ρ = q₀^β`, are wrong by an `O(1)` factor, whereas Corollary 1 requires `ρ = q^β + O(ε)`.
The theory's pointwise error bound therefore **does not apply at the affected points**,
and their rows still enter `q^S`, `K̃` and `P` for their neighbours; the estimate degrades
globally as the reported fraction grows.

A `Float32` fit still peaks at `Float64` memory during the eigensolve: the promotion in
`spectral_decomp` is deliberate (`tol=1e-10 < eps(Float32)`). `Float32` buys storage of
`X`, `Ψ` and the kernel assembly, not the solve.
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
        tol::Real = 1e-10,
        sigma::Union{Nothing, Real} = nothing
)
    T = eltype(X)
    n = size(X, 2)

    # These bounds are duplicated in `VariableBwDiffusionMap`'s inner constructor, which is
    # a public entry point and must stand alone. Keep both copies in sync; do not merge.
    r > 0 || throw(ArgumentError("r must be positive, got $r"))
    # r+1 eigenpairs are requested (one is the trivial pair) and ARPACK's symmetric path
    # caps nev at n-1, so r + 2 ≤ n.
    r + 2 ≤ n || throw(ArgumentError("r ($r) must satisfy r + 2 ≤ n, got n = $n"))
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
    # Single call covering both k0 pilot neighbors and n_neighbors main neighbors.
    # `allknn` returns each training point's nearest *other* points: it excludes the point
    # itself **by index**, not by assuming the self entry sorts first. That assumption is
    # false under exact duplicates (tie order is arbitrary), which used to give duplicated
    # points a sporadic self-loop and one fewer genuine neighbour.
    # Requires NearestNeighbors ≥ 0.4.27 (the compat floor in Project.toml).
    k_max = max(k0, n_neighbors)
    idx, dist = allknn(tree, k_max, true)

    # Step 2: Pilot bandwidth
    # ρ₀(xᵢ) = sqrt( (1/(k₀-1)) Σ_{j=1}^{k₀-1} ‖xᵢ-xⱼ‖² ) over the k₀-1 nearest *other*
    # points — VBDM.m's `d(:,2:k2)` skips its self column, which `allknn` never returns.
    # Berry & Harlim (2016), unnumbered §3 pilot-bandwidth formula (also unnumbered in
    # Berry, Giannakis & Harlim 2015, Appendix A, immediately preceding their Eq. (A4));
    # page numbers are omitted for B&H throughout: the author's own preprint, the journal
    # version (ACHA 40:68-96) and the arXiv rendering paginate differently.
    # VBDM.m: rho0 = sqrt(mean(d(:,2:k2).^2, 2))
    ρ0 = Vector{T}(undef, n)
    @inbounds for i in 1:n
        s = zero(T)
        @simd for r_nb in 1:(k0 - 1)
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
    # dt_ij = ‖xᵢ-xⱼ‖² / (ρ₀(xᵢ)·ρ₀(xⱼ)). The n self-distances dt_ii = 0 are appended
    # because BGH's T(ϵ) is defined over all i,j inclusive — see `select_bandwidth_bgh`.
    # VBDM.m: dt = d.^2 ./ (repmat(rho0,1,k) .* rho0(inds))
    normd2_pilot = _knn_normd2(
        idx, dist, n, n_neighbors, (i, j) -> Float64(ρ0[i]) * Float64(ρ0[j]))

    # Step 4: BGH on pre-kernel (factor 2) → ϵ₀ and d
    # S(ϵ) = Σ exp(-dt/(2ϵ)); slope of log S vs log ϵ peaks at optimal ϵ₀.
    # Berry, Giannakis & Harlim (2015), Eq. (A4); VBDM.m:44 uses factor 2 for the
    # pre-kernel. See `select_bandwidth_bgh` for the k-NN-truncation caveat on d̂.
    ϵ0_F64, d_est = select_bandwidth_bgh(normd2_pilot, 2)
    d_T = !isnothing(d) ? T(d) : T(d_est)
    # `@debug`, not `@info`: `ϵ0`, `ϵ` and `d` are stored fields (and two of the three are
    # in `Base.show`), so a caller who wants them reads them off the model — the same
    # design as pyDiffMap's `epsilon_fitted`/`d`. No peer one-shot spectral method
    # (MultivariateStats, ManifoldLearning's DiffMap, pyDiffMap, sklearn's
    # SpectralEmbedding) logs parameter selection at `@info`, and `fit` is called once per
    # variable per block inside the encoder, so `@info` here means hundreds of unasked-for
    # lines per forecast sweep. Set `JULIA_DEBUG=DelayDynamics` to see them.
    @debug "VBDM BGH pre-kernel" ϵ₀=ϵ0_F64 d=d_T
    ϵ0_T = T(ϵ0_F64)

    d_T > zero(T) || throw(ArgumentError("d must be positive, got $d_T"))

    # α defaults to Berry & Harlim's own gradient-flow choice (Section 2: β=-1/2 with
    # α=-d/4), keyed off the estimated/given intrinsic dimension d_T — see the docstring.
    α_T = !isnothing(α) ? T(α) : T(-d_T / 4)

    # Berry & Harlim (2016) Corollary 1's admissibility conditions, which nothing checked
    # before. `VBDM.m:22`'s own first comment line states the c₂ requirement, so this is
    # parity with the reference's documented contract, not an addition to it. Warn rather
    # than error: the fit is still computable and is a legitimate diagnostic object, `d` is
    # auto-estimated so an error would make `fit` fail non-deterministically, and this runs
    # inside encoder pipelines where a throw kills a whole forecast run. Use the package's
    # `@quietly` to silence.
    c₁ = 2 - 2α_T + d_T * β_T + 2β_T
    c₂ = T(0.5) - 2α_T + 2d_T * α_T + d_T * β_T / 2 + β_T
    β_T < zero(T) ||
        @warn "β=$β_T ≥ 0 inverts the variable-bandwidth construction (B&H 2016 §2)."
    c₂ < zero(T) ||
        @warn "c₂ = $c₂ ≥ 0: Berry & Harlim (2016) Corollary 1's pointwise error bound " *
              "is unbounded as q→0 for this (α=$α_T, β=$β_T, d=$d_T). VBDM.m:22 requires c₂<0."
    c₁ ≥ zero(T) ||
        @warn "c₁ = $c₁ < 0: B&H §2 — 'fundamental properties (such as the invariant " *
              "measure) are dramatically altered if c₁ < 0'."

    # Step 5: Pilot density estimate
    # q₀(xᵢ) = (2πϵ₀)^{-d/2} · Σₗ exp(-dt_il/(2ϵ₀)) / (N·ρ₀(xᵢ)^d)
    # Berry, Giannakis & Harlim (2015), Eq. (A5) is the primary source — it reads
    # `q_ε(xᵢ) = Σ K_ε / (N(2πε ρ₀(xᵢ)²)^{d/2})`, and `(2πε ρ₀²)^{d/2} = (2πε)^{d/2}ρ₀^d`,
    # which is exactly this. (Berry & Harlim (2016) Eq. (10) is the same quantity, but its
    # ε-form divides by the *rescaled* `ρ̃₀^d`, not `ρ₀^d`, so it is not the right
    # line-by-line reference for this code.) VBDM.m:52,57: qest = sum(dt,2)./(N*rho0.^dim).
    #
    # The `(2πϵ₀)^{-d/2}` prefactor is a global constant: it cancels out of
    # `ρ = q₀^β/mean(q₀^β)`, which is the only load-bearing use of `q₀`. It is therefore
    # kept OUT of the hot path and applied once, in Float64, when materializing the stored
    # diagnostic `q0` below. Evaluated in `T` it reaches `Inf` in Float32 for e.g.
    # (ϵ₀=1e-3, d=60) — and `d` is BGH-estimated, so a user cannot see it coming.
    # The self-term l=i (dt_ii = 0, contributing exp(0) = 1) comes from `_knn_kernel`'s
    # diagonal — the same rule as the other two kernels, replacing a post-hoc row-sum
    # correction that only this step used.
    K_pre = _knn_kernel(idx, dist, n, n_neighbors, T,
        (i, j, d2) -> exp(-(d2 / (ρ0[i] * ρ0[j])) / (2 * ϵ0_T)))
    K_pre = (K_pre + K_pre') / 2    # symmetrize; VBDM.m: dt = (dt+dt')/2

    # Un-prefactored pilot density: q₀ up to the global constant. This is what `ρ` is
    # built from, and what `predict` recomputes for new points.
    q0_raw = vec(sum(K_pre; dims = 2)) ./ (n .* ρ0 .^ d_T)

    all(>(zero(T)), q0_raw) || throw(
        ArgumentError(
        "Some pilot density values q0 are non-positive. " *
        "Try a larger k0 or more data points. If the data has many duplicate/" *
        "near-duplicate points, this can also happen when the (auto-estimated or " *
        "user-supplied) intrinsic dimension d is large enough that ρ0^d underflows " *
        "to 0 — try a smaller d. (The `(2πϵ₀)^{-d/2}` prefactor is deliberately kept out " *
        "of this computation, so it cannot be the cause.)"
    )
    )

    # Step 6: Bandwidth function (normalized)
    # ρ(xᵢ) = q₀(xᵢ)^β,  then normalize by mean so ρ is O(1). Scale-invariant in q₀, which
    # is why the prefactor can be omitted above.
    # Berry & Harlim (2016), unnumbered §3 numerical-implementation block;
    # VBDM.m: rho=qest.^beta; rho=rho/mean(rho)
    ρ_unnorm = q0_raw .^ β_T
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

    # The stored `q0` is the calibrated density (with units), which is what makes it usable
    # as a diagnostic at all. Materialized once, in Float64, so the prefactor's dynamic
    # range never touches `T`'s.
    q0 = T.((2π * ϵ0_F64)^(-Float64(d_T) / 2) .* Float64.(q0_raw))

    # Step 7: Main kernel normalized distances (+ self-distances for BGH)
    # d_ij = ‖xᵢ-xⱼ‖² / (ρ(xᵢ)·ρ(xⱼ)). Self-distances appended per BGH's definition of T(ϵ).
    # VBDM.m: d = d.^2 ./ (repmat(rho,1,k) .* rho(inds))
    normd2_main = _knn_normd2(
        idx, dist, n, n_neighbors, (i, j) -> Float64(ρ[i]) * Float64(ρ[j]))

    # Step 8: BGH on main kernel (factor 4) — select ϵ
    # S(ϵ) = Σ exp(-d/(4ϵ)); VBDM.m uses factor 4 for main kernel.
    ϵ_T = if !isnothing(ϵ)
        T(ϵ)
    else
        ϵ_F64, _ = select_bandwidth_bgh(normd2_main, 4)
        @debug "VBDM BGH main kernel" ϵ=ϵ_F64    # see the pre-kernel note above
        T(ϵ_F64)
    end

    ϵ_T > zero(T) || throw(ArgumentError("ϵ must be positive, got $ϵ_T"))

    # Step 9: Main variable-bandwidth kernel
    # K_ϵ^S(xᵢ,xⱼ) = exp(-‖xᵢ-xⱼ‖²/(4ϵ·ρ(xᵢ)·ρ(xⱼ)))
    # Berry & Harlim (2016), unnumbered §3 numerical-implementation block (the factor of 4
    # is independently confirmed by Berry, Giannakis & Harlim 2015, Eq. (A2)). Note BGH set
    # D̂ᵢᵢ = 2q^{2β} with "m = 2 for (A2)" while B&H §3 carries no m; B&H is the
    # self-consistent one, because for h(u) = e^{-u/4} we get m₂ = m₀, i.e. m = m₂/m₀ = 1 —
    # the factor of 4 exists precisely to make m = 1, which is why λ = 1 + εμ below is
    # right with no m in it. We follow B&H §3, as VBDM.m does;
    # VBDM.m: d = exp(-d./(4*epsilon))
    # `_knn_kernel` supplies K^S(xᵢ,xᵢ) = exp(0) = 1, which B&H Theorem 1 / Appendix B.1
    # and `VBDM.m:93` all require. Omitting it biased the generator eigenvalues
    # μ = (λ-1)/ε by ~20 %, and the bias did not vanish as k or n grew — see
    # test_diffusion_maps_vbdm_parity.jl, which exists to catch exactly that.
    K = _knn_kernel(idx, dist, n, n_neighbors, T,
        (i, j, d2) -> exp(-d2 / (4 * ϵ_T * ρ[i] * ρ[j])))
    K = (K + K') / 2    # VBDM.m: d = (d+d')/2

    # Step 10: α-normalize with main kernel density
    # q^S(xᵢ) = Σⱼ K^S(xᵢ,xⱼ) / ρ(xᵢ)^d  (Berry & Harlim 2016, Theorem 1 / B.1)
    # K̃(xᵢ,xⱼ) = K(xᵢ,xⱼ) / (q^S(xᵢ)^α · q^S(xⱼ)^α)
    # VBDM.m: qest = sum(d,2)./rho.^dim; Dinv1*d*Dinv1 with Dinv1=qest.^(-alpha)
    q = vec(sum(K; dims = 2)) ./ (ρ .^ d_T)
    q_α = q .^ α_T
    Dinv1 = Diagonal(one(T) ./ q_α)
    K̃ = Dinv1 * K * Dinv1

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
    # Berry & Harlim (2016), unnumbered §3 symmetrized-generator derivation.
    # Spectrum: L̂ is symmetric with spec(L̂) ⊆ [1 - 2·max(ρ⁻²), 1]. The trivial eigenvalue is
    # **exactly** 1 (not ≈1), with eigenvector √P — which is what makes dropping the maximum
    # sound. The top r non-trivial eigenvalues are typically just below 1 (λ = 1 + εμ with
    # μ ≤ 0 the generator eigenvalues); deep in the spectrum they can go well below -1
    # whenever max ρ⁻² > 1. This is the +I-shifted convention: VBDM.m subtracts ρ⁻²-1, not
    # the bare -ρ⁻² of the paper's own formula, so the paper's "eigenvalues closest to
    # λ0=0" becomes "closest to 1" here. VBDM.m is the reference for this convention.
    sqrt_P = sqrt.(P)
    D_Pinvsqrt = Diagonal(inv.(sqrt_P))
    # Subtract the diagonal correction (ρ_i^{-2} - 1 per point) in one shot: O(nnz), and
    # bit-identical to mutating L̂[i,i] in a loop.
    # `Symmetric`: `Diagonal * Sparse * Diagonal` is symmetric in exact arithmetic but off
    # by up to one ulp in floating point ((aᵢKᵢⱼ)aⱼ vs (aⱼKⱼᵢ)aᵢ), and `Arpack` tests
    # `issymmetric` exactly, so without the wrapper every solve silently runs Arnoldi on a
    # symmetric problem. Re-symmetrizing K̃ beforehand does *not* fix this — the asymmetry
    # is reintroduced right here — which is why that second `(K̃+K̃')/2` was removed rather
    # than moved.
    L̂ = Symmetric(D_Pinvsqrt * K̃ * D_Pinvsqrt - Diagonal(one(T) ./ ρ .^ 2 .- one(T)))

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
    # matrix eigenvalues `1+εμ`, which are exactly the discrete-diffusion eigenvalues the
    # embedding `z = λ^t ψ` scales by. `t::Int` (not `Real`) is load-bearing here: it keeps
    # `λ^t` real for the negative eigenvalues L̂ legitimately admits.
    λ, Ψ = spectral_decomp(L̂, r; maxiter, tol, sigma)
    # Recover the generator's eigenvectors U = S^{-1}Û (B&H §3; BGH's `P^{-1}`; VBDM.m:113).
    # NB the Julia variable `P` (Step 11) is BGH's `P²`, so this divides by `√P`, not `P`.
    Ψ ./= sqrt_P    # a per-row rescale, not a matmul

    # q^{c₁-1}-weighted L² normalization. Operative authority is VBDM.m:124-135, which this
    # reproduces exactly (`peq./qest = peqoversample/mean(peqoversample) = P/mean(P)`).
    # Berry, Giannakis & Harlim (2015), Appendix A states the general form: the columns
    # U = P_BGH^{-1}Û are orthonormal in the P_BGH²-weighted inner product, with
    # (P_BGH²)ᵢᵢ = q(xᵢ)^{c₁-1} + O(ε). BEWARE the notation collision: BGH's `P_BGH` is the
    # square root of the Julia variable `P` of Step 11, which is why `D_Pinvsqrt` applies
    # `P^{-1/2}` and not `P^{-1}`. The appendix only exercises c₁=1, so reading it for
    # arbitrary c₁ is an extrapolation — a well-founded one (against samples from q, the
    # Monte-Carlo estimator of ⟨f,g⟩ under the invariant measure p_eq ∝ q^{c₁} is
    # (1/N)Σ f g q^{c₁-1}), but VBDM.m is the thing being matched. At the default c₁=1
    # (α=-d/4), P is uniform to O(ε) and this reduces to plain L²; for c₁≠1 (e.g. the
    # Laplace-Beltrami choice α=1/2-d/4, c₁=0) the weight is required for the eigenvectors
    # to be orthonormal w.r.t. the sampling/invariant measure. Matches VBDM.m:133-135:
    # `q(:,i)/sqrt(mean(q(:,i).^2.*(peq./qest)))`, where `peq./qest ∝ P`.
    w = P ./ mean(P)
    Ψ ./= sqrt.(sum(abs2.(Ψ) .* w; dims = 1) ./ n)
    fix_signs!(Ψ)

    # `tree` is passed through: the inner constructor would otherwise build a second
    # KDTree over the same data and throw this one away.
    return VariableBwDiffusionMap(
        X_mat, λ, Ψ, ρ0, ρ, q0, q_α, T(ρ_mean), ϵ0_T, d_T,
        n_neighbors, k0, ϵ_T, α_T, β_T, t, tree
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
