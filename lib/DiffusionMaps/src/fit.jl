## Shared utilities ##

"""
    fix_signs!(Φ) -> Φ

Make the largest-magnitude entry of each column of `Φ` positive, in place.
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

# `Float64.(A)` on a `Symmetric{Float32,<:SparseMatrixCSC}` is dense; promote the parent.
_promote64(A::AbstractMatrix{Float64}) = A
_promote64(A::AbstractMatrix{<:AbstractFloat}) = Float64.(A)
_promote64(A::Symmetric{Float64}) = A
_promote64(A::Symmetric{<:AbstractFloat}) = Symmetric(Float64.(parent(A)), Symbol(A.uplo))

# 1 is an eigenvalue of both operators, so σ = 1 makes `A - σI` singular; see `spectral_decomp`.
const _SHIFT_INVERT_σ = 1.0 + 1e-3

# Shift-invert `which` refers to the transformed spectrum `1/(λ-σ)`, hence `:LM`.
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

function _eigs_or_rethrow(A64::AbstractMatrix{Float64}, nev::Int;
        maxiter::Int, tol::Float64, sigma::Union{Nothing, Real})
    try
        return _eigs_call(A64, nev; maxiter, tol, sigma)
    catch e
        e isa Arpack.XYAUPD_Exception || rethrow()
        if isnothing(sigma)
            # CHOLMOD may refuse to factorize the indefinite shifted operator.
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
            "try increasing n_neighbors) or that n_components is close to n. Try increasing " *
            "maxiter and/or tol. Original error: $(sprint(showerror, e))"
        ))
    end
end

"""
    spectral_decomp(A, n_components; maxiter, tol, sigma) -> (λ, Φ)

Compute the top `n_components` non-trivial eigenpairs of the symmetric matrix `A` with
ARPACK, dropping the trivial eigenvalue 1, sorted by descending eigenvalue. Signs are not
fixed.

Pass `A` wrapped in `Symmetric`: `Arpack` selects Lanczos with an exact `issymmetric`
test, and `Diagonal*Sparse*Diagonal` is symmetric only to one ulp. `A` is promoted to
`Float64`, since the default `tol = 1e-10` is below `eps(Float32)`. `sigma` selects
shift-invert mode; `$(_SHIFT_INVERT_σ)` is tried automatically if regular mode fails.
Every solve is checked against the residual `‖Av - λv‖` in the original problem.

!!! warning
    Do not pass `sigma = 1`. 1 is an eigenvalue of both operators, so `A - I` is
    singular and the factorization yields eigenvectors wrong by ~1e-2 while ARPACK
    reports convergence. Shift just past the spectrum's maximum instead.
"""
function spectral_decomp(
        A::AbstractMatrix{T},
        n_components::Int;
        maxiter::Int = 1000,
        tol::Real = 1e-10,
        sigma::Union{Nothing, Real} = nothing
) where {T <: AbstractFloat}
    A64 = _promote64(A)
    λ64, Φ64, nconv = _eigs_or_rethrow(
        A64, n_components + 1; maxiter, tol = Float64(tol), sigma)

    # Arnoldi returns a complex pair as two columns with equal real parts; never `real.()`.
    maximum(abs, imag.(λ64)) ≤ sqrt(eps(Float64)) * maximum(abs, λ64) || error(
        "Eigensolver returned complex eigenvalues for a matrix that should be symmetric. " *
        "Wrap the operator in `Symmetric` before calling `spectral_decomp`."
    )

    resid = maximum(
        norm(A64 * view(Φ64, :, j) - λ64[j] * view(Φ64, :, j)) for j in eachindex(λ64))
    resid ≤ 1e4 * max(Float64(tol), eps(Float64)) * max(1.0, maximum(abs, λ64)) || error(
        "Eigensolver reported convergence but the eigenpairs do not satisfy Av = λv " *
        "(max residual $resid). If `sigma` was passed, it is probably at or extremely " *
        "close to an eigenvalue, making `A - sigma*I` singular; shift it away."
    )

    λ = T.(real.(λ64))
    Φ = T.(real.(Φ64))

    perm = sortperm(λ, rev = true)[2:end]
    λ = λ[perm]
    Φ = Φ[:, perm]

    length(λ) == n_components || error(
        "ARPACK returned only $(length(λ) + 1) of the $(n_components + 1) requested eigenpairs " *
        "(nconv=$nconv), so fewer than n_components=$n_components components are available. This usually means " *
        "the top eigenvalues are clustered (often from near-disconnected components in " *
        "the k-NN graph — try increasing n_neighbors) or that n_components is close to n. Try " *
        "increasing maxiter and/or tol, or requesting fewer components."
    )

    # Eigenvalue 1 has the multiplicity of the connected components (C&L 2006, App. A).
    (one(T) - λ[1]) < 100 * max(T(tol), eps(T)) &&
        @warn("The second eigenvalue is numerically 1 (1-λ₁ = $(1 - λ[1])). The k-NN graph is " *
              "(near-)disconnected, so the leading 'non-trivial' coordinate is a component " *
              "indicator, not a geometric coordinate. Increase n_neighbors.")

    return λ, Φ
end

## k-NN kernel assembly ##

# Sparse k-NN kernel with off-diagonal `f(i, j, d2)` plus the K(xᵢ,xᵢ) = 1 diagonal.
# The diagonal is required; see test_diffusion_maps_vbdm_parity.jl.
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
    @inbounds for i in 1:n
        ptr += 1
        rows[ptr] = i
        cols[ptr] = i
        vals[ptr] = one(T)
    end
    return sparse(rows, cols, vals, n, n)
end

# Float64 scaled squared k-NN distances `d²/g(i, j)`, then n self-distances 0, for BGH.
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
    @inbounds for i in 1:n
        ptr += 1
        v[ptr] = 0.0
    end
    return v
end

## Bandwidth selection ##

"""
    _bw_median_fixed(idx, dist) -> T

Return `epsilon = median(d²ᵢⱼ)` over the k-NN pairs, so that `exp(-d²/epsilon) = e⁻¹` at
the median distance. Coifman & Lafon (2006) give only asymptotic criteria for `epsilon`.
"""
function _bw_median_fixed(
        idx::Vector{<:Vector{Int}},
        dist::Vector{<:Vector{T}}
) where {T <: AbstractFloat}
    n = length(idx)
    k = length(idx[1])
    d2 = Vector{T}(undef, n * k)
    ptr = 0
    @inbounds for i in 1:n
        @simd for r in 1:k
            ptr += 1
            d2[ptr] = T(dist[i][r])^2
        end
    end
    return median!(d2)
end

# The grid `epss = 2.^(-30:.1:10)` of BGH (2015) Appendix A and `VBDM.m:33`, exactly.
const _BGH_ϵs = collect(2.0 .^ range(-30, 10; length = 401))
const _BGH_Δlog_ϵs = diff(log.(_BGH_ϵs))

"""
    select_bandwidth_bgh(normd2, factor) -> (ϵ_star::Float64, d_int::Float64)

Select a bandwidth by the sweep of Berry, Giannakis & Harlim (2015) Appendix A: `ϵ*` is the
grid point maximizing `d log S/d log ϵ` with `S(ϵ) = Σ exp(-normd2/(factor·ϵ))`, and
`d_int = 2·slope_max`. `factor` is 2 for the pilot kernel (Eq. A4) and 4 for the main
kernel (Eq. A2), as in `VBDM.m:44,85`.

`normd2` must include the n self-distances 0: BGH's `T(ϵ)` sums over all `i, j`.

Like `VBDM.m`, the sum runs over the `n·k` k-NN pairs rather than all `N²`, which biases
`d_int` low (measured 3-24 % at `n_neighbors = ⌈√n⌉`), and `d` is not re-estimated from
the main kernel. Pass `d` explicitly when the intrinsic dimension is known.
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
        S[k] = log(s)    # terms in (0, 1] and s ≥ n, so no logsumexp shift is needed
    end

    slopes = diff(S) ./ _BGH_Δlog_ϵs
    k_star = argmax(slopes)
    ϵ_star = ϵs[k_star]
    d_int = 2slopes[k_star]
    return ϵ_star, d_int
end

## fit ##

"""
    fit(DiffusionMap, X, n_components=2; kwargs...) -> DiffusionMap

```julia
fit(DiffusionMap, X, n_components = 2; bandwidth = VariableBandwidth(),
    n_neighbors = ceil(Int, sqrt(size(X, 2))), epsilon = nothing, alpha = nothing, t = 1,
    maxiter = 1000, tol = 1e-10, sigma = nothing)
```

Fit a diffusion map to the `n_in × n` data matrix `X`. The kernel and the defaults of
`epsilon` and `alpha` come from `bandwidth`; see [`FixedBandwidth`](@ref) and
[`VariableBandwidth`](@ref).

- `bandwidth::AbstractBandwidth`: kernel spec.
- `n_neighbors::Int`: k-NN size, excluding self (`VBDM.m`'s `k` includes it).
- `epsilon`: main-kernel bandwidth; `nothing` selects it from the data.
- `alpha`: density-normalization exponent; `nothing` uses the bandwidth's default.
- `t::Int`: diffusion steps; the embedding is `λᵗ Ψ`.
- `maxiter`, `tol`, `sigma`: ARPACK settings; see [`spectral_decomp`](@ref).

A `Float32` fit still solves the eigenproblem in `Float64`.
"""
function fit(
        ::Type{DiffusionMap},
        X::AbstractMatrix{<:AbstractFloat},
        n_components::Int = 2;
        bandwidth::AbstractBandwidth = VariableBandwidth(),
        n_neighbors::Int = ceil(Int, sqrt(size(X, 2))),
        epsilon::Union{Nothing, Real} = nothing,
        alpha::Union{Nothing, Real} = nothing,
        t::Int = 1,
        maxiter::Int = 1000,
        tol::Real = 1e-10,
        sigma::Union{Nothing, Real} = nothing
)
    _fit(bandwidth, X, n_components;
        n_neighbors, epsilon, alpha, t, maxiter, tol, sigma)
end

function _check_fit_args(n_components, n_neighbors, n, t)
    n_components > 0 ||
        throw(ArgumentError("n_components must be positive, got $n_components"))
    # ARPACK's symmetric path caps nev = n_components + 1 at n - 1.
    n_components + 2 ≤ n ||
        throw(ArgumentError("n_components ($n_components) must satisfy n_components + 2 ≤ n, got n = $n"))
    n_neighbors > 0 ||
        throw(ArgumentError("n_neighbors must be positive, got $n_neighbors"))
    n_neighbors < n || throw(ArgumentError("n_neighbors ($n_neighbors) must be < n = $n"))
    t ≥ 0 || throw(ArgumentError("t must be nonneg, got $t"))
end

# Coifman & Lafon (2006) §3.1 and Appendix A.
function _fit(::FixedBandwidth, X::AbstractMatrix{<:AbstractFloat}, n_components::Int;
        n_neighbors, epsilon, alpha, t, maxiter, tol, sigma)
    T = eltype(X)
    n = size(X, 2)
    alpha = something(alpha, 0.5)

    _check_fit_args(n_components, n_neighbors, n, t)
    zero(T) ≤ T(alpha) ≤ one(T) ||
        throw(ArgumentError("this package restricts alpha to 0 ≤ alpha ≤ 1, got $alpha"))

    X_mat = X isa Matrix{T} ? X : Matrix{T}(X)
    α_T = T(alpha)

    # `allknn` excludes self by index, robust to exact duplicates (NearestNeighbors ≥ 0.4.27).
    tree = KDTree(X_mat)
    idx, dist = allknn(tree, n_neighbors, true)

    ϵ_T = isnothing(epsilon) ? _bw_median_fixed(idx, dist) : T(epsilon)
    ϵ_T > zero(T) || throw(ArgumentError("epsilon must be positive, got $ϵ_T"))

    K = _knn_kernel(idx, dist, n, n_neighbors, T, (i, j, d2) -> exp(-d2 / ϵ_T))
    K = max.(K, K')    # recovers the kernel value on one-directional k-NN edges

    q = vec(sum(K; dims = 2))
    q_α = q .^ α_T
    Qinv = Diagonal(one(T) ./ q_α)
    K̃ = Qinv * K * Qinv

    # §3.1's p = k⁽ᵅ⁾/d⁽ᵅ⁾ is correct; §5's printed p̄ is not.
    d_vec = vec(sum(K̃; dims = 2))

    sqrt_d = sqrt.(d_vec)
    D_invsqrt = Diagonal(inv.(sqrt_d))
    A = Symmetric(D_invsqrt * K̃ * D_invsqrt)

    λ, Φ = spectral_decomp(A, n_components; maxiter, tol, sigma)

    # ψ = φ/√π; the paper's printed φ/π is a typo.
    Ψ = Φ ./ sqrt_d
    # One constant for every mode keeps the diffusion-distance isometry of C&L Prop. 1.
    w = d_vec ./ mean(d_vec)
    Ψ ./= sqrt.(sum(abs2.(Ψ) .* w; dims = 1) ./ n)
    fix_signs!(Ψ)

    return DiffusionMap(
        X_mat, λ, Ψ, q_α, n_neighbors, ϵ_T, α_T, t, FixedBandwidth(), nothing, tree)
end

# Berry & Harlim (2016) §3, line by line against `VBDM.m`.
function _fit(bw::VariableBandwidth, X::AbstractMatrix{<:AbstractFloat}, n_components::Int;
        n_neighbors, epsilon, alpha, t, maxiter, tol, sigma)
    T = eltype(X)
    n = size(X, 2)
    k0, beta, d = bw.k0, bw.beta, bw.d

    _check_fit_args(n_components, n_neighbors, n, t)
    k0 > 1 || throw(ArgumentError("k0 must be > 1, got $k0"))
    k0 < n || throw(ArgumentError("k0 ($k0) must be < n = $n"))

    X_mat = X isa Matrix{T} ? X : Matrix{T}(X)
    β_T = T(beta)

    tree = KDTree(X_mat)

    k_max = max(k0, n_neighbors)
    idx, dist = allknn(tree, k_max, true)

    # VBDM.m: rho0 = sqrt(mean(d(:,2:k2).^2, 2))
    ρ0 = Vector{T}(undef, n)
    @inbounds for i in 1:n
        s = zero(T)
        @simd for r_nb in 1:(k0 - 1)
            s += T(dist[i][r_nb])^2
        end
        ρ0[i] = sqrt(s / (k0 - 1))
    end

    # A smaller floor would let ρ0^d underflow to 0 in Float32.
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

    normd2_pilot = _knn_normd2(
        idx, dist, n, n_neighbors, (i, j) -> Float64(ρ0[i]) * Float64(ρ0[j]))

    ϵ0_F64, d_est = select_bandwidth_bgh(normd2_pilot, 2)
    d_T = !isnothing(d) ? T(d) : T(d_est)
    @debug "VBDM BGH pre-kernel" ϵ₀=ϵ0_F64 d=d_T
    ϵ0_T = T(ϵ0_F64)

    d_T > zero(T) || throw(ArgumentError("d must be positive, got $d_T"))

    α_T = !isnothing(alpha) ? T(alpha) : T(-d_T / 4)

    c₁ = 2 - 2α_T + d_T * β_T + 2β_T
    c₂ = T(0.5) - 2α_T + 2d_T * α_T + d_T * β_T / 2 + β_T
    β_T < zero(T) ||
        @warn "beta=$β_T ≥ 0 inverts the variable-bandwidth construction (B&H 2016 §2)."
    c₂ < zero(T) ||
        @warn "c₂ = $c₂ ≥ 0: Berry & Harlim (2016) Corollary 1's pointwise error bound " *
              "is unbounded as q→0 for this (alpha=$α_T, beta=$β_T, d=$d_T). VBDM.m:22 requires c₂<0."
    c₁ ≥ zero(T) ||
        @warn "c₁ = $c₁ < 0: B&H §2 — 'fundamental properties (such as the invariant " *
              "measure) are dramatically altered if c₁ < 0'."

    # BGH Eq. (A5). The (2πϵ₀)^{-d/2} prefactor cancels from ρ and overflows Float32.
    K_pre = _knn_kernel(idx, dist, n, n_neighbors, T,
        (i, j, d2) -> exp(-(d2 / (ρ0[i] * ρ0[j])) / (2 * ϵ0_T)))
    K_pre = (K_pre + K_pre') / 2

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

    q0 = T.((2π * ϵ0_F64)^(-Float64(d_T) / 2) .* Float64.(q0_raw))

    normd2_main = _knn_normd2(
        idx, dist, n, n_neighbors, (i, j) -> Float64(ρ[i]) * Float64(ρ[j]))

    ϵ_T = if !isnothing(epsilon)
        T(epsilon)
    else
        ϵ_F64, _ = select_bandwidth_bgh(normd2_main, 4)
        @debug "VBDM BGH main kernel" epsilon=ϵ_F64
        T(ϵ_F64)
    end

    ϵ_T > zero(T) || throw(ArgumentError("epsilon must be positive, got $ϵ_T"))

    # The factor 4 makes m₂/m₀ = 1, so λ = 1 + εμ carries no m (B&H §3; BGH Eq. A2).
    K = _knn_kernel(idx, dist, n, n_neighbors, T,
        (i, j, d2) -> exp(-d2 / (4 * ϵ_T * ρ[i] * ρ[j])))
    K = (K + K') / 2

    q = vec(sum(K; dims = 2)) ./ (ρ .^ d_T)
    q_α = q .^ α_T
    Dinv1 = Diagonal(one(T) ./ q_α)
    K̃ = Dinv1 * K * Dinv1

    K̃_rowsums = vec(sum(K̃; dims = 2))
    P = ρ .^ 2 .* K̃_rowsums

    all(>(zero(T)), P) || throw(
        ArgumentError(
        "Some entries of P = ρ²·rowsum(K̃) are non-positive. Data may be degenerate " *
        "— if it has many duplicate/near-duplicate points, this can happen when the " *
        "(auto-estimated or user-supplied) intrinsic dimension d is large enough " *
        "that ρ over/underflows — try a smaller d."
    )
    )

    # VBDM.m's +I-shifted generator: trivial eigenvalue exactly 1, eigenvector √P.
    sqrt_P = sqrt.(P)
    D_Pinvsqrt = Diagonal(inv.(sqrt_P))
    L̂ = Symmetric(D_Pinvsqrt * K̃ * D_Pinvsqrt - Diagonal(one(T) ./ ρ .^ 2 .- one(T)))

    # Raw eigenvalues 1 + εμ; VBDM.m:118's λ^(1/ε) is complex for negative λ.
    λ, Ψ = spectral_decomp(L̂, n_components; maxiter, tol, sigma)
    Ψ ./= sqrt_P

    # VBDM.m:133-135: q(:,i)/sqrt(mean(q(:,i).^2.*(peq./qest))), with peq./qest ∝ P.
    w = P ./ mean(P)
    Ψ ./= sqrt.(sum(abs2.(Ψ) .* w; dims = 1) ./ n)
    fix_signs!(Ψ)

    state = (; ρ0, ρ, q0, ρ_mean = T(ρ_mean), ϵ0 = ϵ0_T)
    return DiffusionMap(X_mat, λ, Ψ, q_α, n_neighbors, ϵ_T, α_T, t,
        VariableBandwidth(k0, Float64(beta), d_T), state, tree)
end
