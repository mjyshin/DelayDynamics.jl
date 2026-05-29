#=======================#
#= Shared utilities    =#
#=======================#

"""
    fix_signs!(Φ) -> Φ

Resolve sign ambiguity of eigenvectors in-place: the entry with the largest absolute
value in each column is made positive. Ensures deterministic output across platforms.
"""
function fix_signs!(Φ::AbstractMatrix{T}) where {T<:AbstractFloat}
    for j ∈ axes(Φ, 2)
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
via ARPACK. The trivial leading eigenpair (eigenvalue ≈ 1) is dropped; the remaining `r`
eigenpairs are returned sorted by descending eigenvalue. Signs are fixed via `fix_signs!`.
"""
function spectral_decomp(
    A::SparseMatrixCSC{T},
    r::Int;
    maxiter::Int = 300,
    tol::Real    = 0.0,
) where {T<:AbstractFloat}
    A64 = T === Float64 ? A : Float64.(A)
    λ64, Φ64, nconv, _, _, _ = eigs(A64; nev=r + 1, which=:LR, maxiter, tol=Float64(tol))

    nconv ≥ r + 1 || @warn "ARPACK converged only $nconv / $(r+1) eigenpairs; " *
        "embedding may be inaccurate. Consider increasing maxiter."

    λ = T.(real.(λ64))
    Φ = T.(real.(Φ64))

    # Drop the trivial leading eigenpair (eigenvalue ≈ 1 for both Coifman and Berry operators)
    perm = sortperm(λ, rev=true)[2:end]
    λ = λ[perm]
    Φ = Φ[:, perm]

    fix_signs!(Φ)
    return λ, Φ
end

#=======================#
#= Bandwidth selection =#
#=======================#

"""
    _bw_median_fixed(idx, dist) -> T

Median heuristic for the fixed-bandwidth Gaussian kernel (Coifman & Lafon 2006).
Returns `ϵ = median(d²ᵢⱼ)` over k-NN pairs. With kernel `exp(-d²/ϵ)` this sets
`exp(-1)` at the median distance.
"""
function _bw_median_fixed(
    idx ::Vector{<:Vector{Int}},
    dist::Vector{<:Vector{T}},
) where {T<:AbstractFloat}
    n = length(idx)
    k = length(idx[1]) - 1
    d2 = Vector{T}(undef, n * k)
    ptr = 0
    @inbounds for i ∈ 1:n
        @simd for r ∈ 2:k+1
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
argmax of `d(log S)/d(log ϵ)` gives `ϵ*`; the slope there estimates `d_int ≈ 2·slope_max`.

`normd2` must include n self-distances (= 0) so that `S(ϵ_min) ≥ n > 0`. Without them,
S → 0 as ϵ → 0 and the logsumexp slope is largest at ϵ_min, making the argmax degenerate.

`factor` is 2 for the pre-kernel (pilot density) and 4 for the main kernel (VBDM.m).
"""
function select_bandwidth_bgh(
    normd2::Vector{Float64},
    factor::Int;
    ϵ_min ::Float64 = 2.0^-40,
    ϵ_max ::Float64 = 2.0^40,
    n_ϵs  ::Int     = 401,
)
    ϵs    = exp.(range(log(ϵ_min), log(ϵ_max); length=n_ϵs))
    S     = Vector{Float64}(undef, n_ϵs)
    inv_f = 1.0 / factor
    for (k, ϵ) ∈ enumerate(ϵs)
        args = -normd2 .* (inv_f / ϵ)
        m    = maximum(args)
        S[k] = m + log(sum(exp(a - m) for a ∈ args))    # logsumexp for stability
    end

    log_ϵs = log.(ϵs)
    slopes  = diff(S) ./ diff(log_ϵs)
    k_star  = argmax(slopes)
    ϵ_star  = sqrt(ϵs[k_star] * ϵs[k_star + 1])    # geometric mean of bracket
    d_int   = 2slopes[k_star]
    return ϵ_star, d_int
end

#===================================#
#= FixedBwDiffusionMap — fit       =#
#===================================#

"""
    fit(FixedBwDiffusionMap, X, r=2; n_neighbors, ϵ, α, t, maxiter, tol) -> FixedBwDiffusionMap

Fit a fixed-bandwidth diffusion map to the `n_in × n` data matrix `X`.

Implements Coifman & Lafon (2006), Sections 3.1 and Appendix A. Every step cites the
corresponding equation from that paper.

# Keyword arguments
- `n_neighbors::Int=64`: k-NN graph size.
- `ϵ::Union{Nothing,Real}=nothing`: Gaussian bandwidth. `nothing` triggers the median
  heuristic `ϵ = median(‖xᵢ-xⱼ‖²)` over k-NN pairs.
- `α::Real=0.5`: density normalization (0=graph Laplacian, 0.5=Fokker-Planck, 1=Laplace-Beltrami).
- `t::Int=1`: diffusion time.
- `maxiter::Int=300`, `tol::Real=0.0`: ARPACK parameters.
"""
function fit(
    ::Type{FixedBwDiffusionMap},
    X          ::AbstractMatrix{<:AbstractFloat},
    r          ::Int = 2;
    n_neighbors::Int = 64,
    ϵ          ::Union{Nothing, Real} = nothing,
    α          ::Real = 0.5,
    t          ::Int  = 1,
    maxiter    ::Int  = 300,
    tol        ::Real = 0.0,
)
    T   = eltype(X)
    n   = size(X, 2)

    r > 0                   || throw(ArgumentError("r must be positive, got $r"))
    r + 1 < n               || throw(ArgumentError("r ($r) must be < n-1 = $(n-1)"))
    n_neighbors > 0         || throw(ArgumentError("n_neighbors must be positive, got $n_neighbors"))
    n_neighbors < n         || throw(ArgumentError("n_neighbors ($n_neighbors) must be < n = $n"))
    zero(T) ≤ T(α) ≤ one(T) || throw(ArgumentError("α must satisfy 0 ≤ α ≤ 1, got $α"))
    t ≥ 0                   || throw(ArgumentError("t must be nonneg, got $t"))

    Xmat = X isa Matrix{T} ? X : Matrix{T}(X)
    α_T  = T(α)

    # ── Step 1: k-NN graph ──────────────────────────────────────────────────────
    tree = KDTree(Xmat)
    idx, dist = knn(tree, Xmat, n_neighbors + 1, true)    # +1 includes self at position 1

    # ── Step 2: Bandwidth ───────────────────────────────────────────────────────
    ϵ_T = isnothing(ϵ) ? _bw_median_fixed(idx, dist) : T(ϵ)
    ϵ_T > zero(T) || throw(ArgumentError("ϵ must be positive, got $ϵ_T"))

    # ── Step 3: Sparse Gaussian kernel ─────────────────────────────────────────
    # K_ϵ(xᵢ,xⱼ) = exp(-‖xᵢ-xⱼ‖²/ϵ)
    # Coifman & Lafon (2006), Definition 1 / Eq. (2).
    rows = Vector{Int}(undef, n * n_neighbors)
    cols = Vector{Int}(undef, n * n_neighbors)
    vals = Vector{T}(undef,   n * n_neighbors)
    ptr  = 0
    @inbounds for i ∈ 1:n
        for r_nb ∈ 2:n_neighbors+1
            j = idx[i][r_nb]
            d = T(dist[i][r_nb])
            ptr += 1
            rows[ptr] = i
            cols[ptr] = j
            vals[ptr] = exp(-d^2 / ϵ_T)
        end
    end
    K = sparse(rows, cols, vals, n, n)
    K = max.(K, K')    # symmetrize

    # ── Step 4: Density estimate q_ϵ ───────────────────────────────────────────
    # q_ϵ(xᵢ) = Σⱼ K_ϵ(xᵢ,xⱼ)
    # Coifman & Lafon (2006), Eq. (5).
    q = vec(sum(K; dims=2))    # length n

    # ── Step 5: α-normalization ─────────────────────────────────────────────────
    # K̃_ϵ^(α)(xᵢ,xⱼ) = K_ϵ(xᵢ,xⱼ) / (q_ϵ(xᵢ)^α · q_ϵ(xⱼ)^α)
    # Coifman & Lafon (2006), Eq. (6).
    q_α  = q .^ α_T        # cached for Nyström
    Qinv = Diagonal(one(T) ./ q_α)
    K̃    = Qinv * K * Qinv

    # ── Step 6: Row sums d(xᵢ) of K̃ ────────────────────────────────────────────
    # d(xᵢ) = Σⱼ K̃_ϵ^(α)(xᵢ,xⱼ)
    # Coifman & Lafon (2006), Eq. (7).
    d_vec = vec(sum(K̃; dims=2))

    # ── Step 7: Symmetric conjugate A = D^{-1/2} K̃ D^{-1/2} ────────────────────
    # Coifman & Lafon (2006), Appendix A, Eq. (A.1).
    D_invsqrt = Diagonal(one(T) ./ sqrt.(d_vec))
    A = D_invsqrt * K̃ * D_invsqrt

    # ── Step 8: Spectral decomposition ─────────────────────────────────────────
    λ, Φ = spectral_decomp(A, r; maxiter, tol)

    # ── Step 9: Recover Markov eigenvectors ψₖ = D^{-1/2} ϕₖ ──────────────────
    # Coifman & Lafon (2006), Appendix A, Eq. (A.2).
    Ψ = D_invsqrt * Φ    # n × r
    Ψ ./= sqrt.(sum(abs2, Ψ; dims=1))
    fix_signs!(Ψ)

    return FixedBwDiffusionMap(Xmat, λ, Ψ, q_α, n_neighbors, ϵ_T, α_T, t)
end

#====================================#
#= VariableBwDiffusionMap — fit     =#
#====================================#

"""
    fit(VariableBwDiffusionMap, X, r=2; n_neighbors, k0, ϵ, d_int, α, β, t,
        maxiter, tol) -> VariableBwDiffusionMap

Fit a variable-bandwidth diffusion map to the `n_in × n` data matrix `X`.

Implements Berry & Harlim (2016), Section 3, following the author's MATLAB reference
code (VBDM.m in github.com/tyrusberry/Diffusion-Forecast). Every step cites the
corresponding equation from that paper. Bandwidth selection follows BGH (Berry, Giannakis
& Harlim 2015, *Phys Rev E* 91:032915) automatically for both stages.

# Keyword arguments
- `n_neighbors::Int=64`: k-NN count for kernel construction.
- `k0::Int=8`: k-NN count for pilot bandwidth (Berry 2016, Eq. 3.1).
- `ϵ::Union{Nothing,Real}=nothing`: main kernel bandwidth. `nothing` runs BGH automatically.
- `d_int::Union{Nothing,Real}=nothing`: intrinsic dimension. `nothing` infers from BGH.
- `α::Real=0.5`: density normalization exponent.
- `β::Real=-0.5`: bandwidth exponent (`ρ ∝ q₀^β`). β=-0.5 recovers Laplace-Beltrami
  (Berry & Harlim 2016, Table 1).
- `t::Int=1`: diffusion time.
- `maxiter::Int=300`, `tol::Real=0.0`: ARPACK parameters.
"""
function fit(
    ::Type{VariableBwDiffusionMap},
    X          ::AbstractMatrix{<:AbstractFloat},
    r          ::Int = 2;
    n_neighbors::Int = 64,
    k0         ::Int = 8,
    ϵ          ::Union{Nothing, Real} = nothing,
    d_int      ::Union{Nothing, Real} = nothing,
    α          ::Real = 0.5,
    β          ::Real = -0.5,
    t          ::Int  = 1,
    maxiter    ::Int  = 300,
    tol        ::Real = 0.0,
)
    T   = eltype(X)
    n   = size(X, 2)

    r > 0                   || throw(ArgumentError("r must be positive, got $r"))
    r + 1 < n               || throw(ArgumentError("r ($r) must be < n-1 = $(n-1)"))
    n_neighbors > 0         || throw(ArgumentError("n_neighbors must be positive, got $n_neighbors"))
    n_neighbors < n         || throw(ArgumentError("n_neighbors ($n_neighbors) must be < n = $n"))
    k0 > 1                  || throw(ArgumentError("k0 must be > 1, got $k0"))
    k0 < n                  || throw(ArgumentError("k0 ($k0) must be < n = $n"))
    zero(T) ≤ T(α) ≤ one(T) || throw(ArgumentError("α must satisfy 0 ≤ α ≤ 1, got $α"))
    t ≥ 0                   || throw(ArgumentError("t must be nonneg, got $t"))

    Xmat = X isa Matrix{T} ? X : Matrix{T}(X)
    α_T  = T(α)
    β_T  = T(β)

    tree = KDTree(Xmat)

    # ── Step 1: k-NN for all points ─────────────────────────────────────────────
    # Single knn call covering both k0 pilot neighbors and n_neighbors main neighbors.
    k_max = max(k0, n_neighbors)
    idx, dist = knn(tree, Xmat, k_max + 1, true)    # +1 for self at position 1

    # ── Step 2: Pilot bandwidth ─────────────────────────────────────────────────
    # ρ₀(xᵢ) = sqrt( mean(‖xᵢ-xⱼ‖² for j=2..k0+1) )
    # Berry & Harlim (2016), Eq. (3.1); VBDM.m: rho0 = sqrt(mean(d(:,2:k2).^2, 2))
    ρ0 = Vector{T}(undef, n)
    @inbounds for i ∈ 1:n
        s = zero(T)
        @simd for r_nb ∈ 2:k0+1
            s += T(dist[i][r_nb])^2
        end
        ρ0[i] = sqrt(s / k0)
    end
    all(>(zero(T)), ρ0) || throw(ArgumentError(
        "Some pilot bandwidths ρ0 are zero — data may contain duplicate points."))

    # ── Step 3: Pre-kernel normalized distances (+ self-distances for BGH) ───────
    # dt_ij = ‖xᵢ-xⱼ‖² / (ρ₀(xᵢ)·ρ₀(xⱼ)).  Self-distances dt_ii = 0 are appended
    # so that T(ϵ) ≥ n > 0 for all ϵ, preventing BGH argmax from collapsing to ϵ_min.
    # VBDM.m: dt = d.^2 ./ (repmat(rho0,1,k) .* rho0(inds))
    normd2_pilot = Vector{Float64}(undef, n * n_neighbors + n)
    ptr = 0
    @inbounds for i ∈ 1:n
        for r_nb ∈ 2:n_neighbors+1
            j = idx[i][r_nb]
            d2 = Float64(dist[i][r_nb])^2
            ptr += 1
            normd2_pilot[ptr] = d2 / (Float64(ρ0[i]) * Float64(ρ0[j]))
        end
    end
    @inbounds for i ∈ 1:n    # self-distances
        ptr += 1
        normd2_pilot[ptr] = 0.0
    end

    # ── Step 4: BGH on pre-kernel (factor 2) → ϵ₀ and d_int ─────────────────────
    # S(ϵ) = Σ exp(-dt/(2ϵ)); slope of log S vs log ϵ peaks at optimal ϵ₀.
    # Self-distances ensure S(ϵ_min) ≥ n, giving a well-defined argmax.
    # Berry, Giannakis & Harlim (2015); VBDM.m uses factor 2 for pre-kernel.
    ϵ0_F64, d_int_est = select_bandwidth_bgh(normd2_pilot, 2)
    d_int_T = !isnothing(d_int) ? T(d_int) : T(d_int_est)
    @info "VBDM BGH pre-kernel: ϵ₀=$(round(ϵ0_F64; sigdigits=4)), " *
          "d_int≈$(round(d_int_T; sigdigits=3))"
    ϵ0_T = T(ϵ0_F64)

    d_int_T > zero(T) || throw(ArgumentError("d_int must be positive, got $d_int_T"))

    # ── Step 5: Pilot density estimate ──────────────────────────────────────────
    # q₀(xᵢ) = (2πϵ₀)^{-d/2} · Σₗ exp(-dt_il/(2ϵ₀)) / (N·ρ₀(xᵢ)^d)
    # The self-term l=i contributes exp(0)=1, included via +prefactor in row sums.
    # Berry & Harlim (2016), Eq. (3.3); VBDM.m: qest = sum(dt,2)./(N*rho0.^dim)
    prefactor = T((2π * ϵ0_F64)^(-d_int_T / 2))
    rows_p = Vector{Int}(undef, n * n_neighbors)
    cols_p = Vector{Int}(undef, n * n_neighbors)
    vals_p = Vector{T}(undef,   n * n_neighbors)
    ptr = 0
    @inbounds for i ∈ 1:n
        for r_nb ∈ 2:n_neighbors+1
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

    # Self-contribution: prefactor · exp(-0/(2ϵ₀)) = prefactor per point.
    q0 = (vec(sum(K_pre; dims=2)) .+ prefactor) ./ (n .* ρ0 .^ d_int_T)

    all(>(zero(T)), q0) || throw(ArgumentError(
        "Some pilot density values q0 are non-positive. " *
        "Try a larger k0 or more data points."))

    # ── Step 6: Bandwidth function (normalized) ──────────────────────────────────
    # ρ(xᵢ) = q₀(xᵢ)^β,  then normalize by mean so ρ is O(1).
    # Berry & Harlim (2016), Eq. (3.4); VBDM.m: rho=qest.^beta; rho=rho/mean(rho)
    ρ_unnorm = q0 .^ β_T
    ρ_mean   = mean(ρ_unnorm)
    ρ        = ρ_unnorm ./ ρ_mean

    all(>(zero(T)), ρ) || throw(ArgumentError(
        "Some bandwidth values ρ are non-positive after normalization."))

    # ── Step 7: Main kernel normalized distances (+ self-distances for BGH) ──────
    # d_ij = ‖xᵢ-xⱼ‖² / (ρ(xᵢ)·ρ(xⱼ)).  Self-distances appended for BGH stability.
    # VBDM.m: d = d.^2 ./ (repmat(rho,1,k) .* rho(inds))
    normd2_main = Vector{Float64}(undef, n * n_neighbors + n)
    ptr = 0
    @inbounds for i ∈ 1:n
        for r_nb ∈ 2:n_neighbors+1
            j = idx[i][r_nb]
            d2 = Float64(dist[i][r_nb])^2
            ptr += 1
            normd2_main[ptr] = d2 / (Float64(ρ[i]) * Float64(ρ[j]))
        end
    end
    @inbounds for i ∈ 1:n    # self-distances
        ptr += 1
        normd2_main[ptr] = 0.0
    end

    # ── Step 8: BGH on main kernel (factor 4) — select ϵ ────────────────────────
    # S(ϵ) = Σ exp(-d/(4ϵ)); VBDM.m uses factor 4 for main kernel.
    ϵ_T = if !isnothing(ϵ)
        T(ϵ)
    else
        ϵ_F64, _ = select_bandwidth_bgh(normd2_main, 4)
        @info "VBDM BGH main kernel: ϵ=$(round(ϵ_F64; sigdigits=4))"
        T(ϵ_F64)
    end

    ϵ_T > zero(T) || throw(ArgumentError("ϵ must be positive, got $ϵ_T"))

    # ── Step 9: Main variable-bandwidth kernel ───────────────────────────────────
    # K_ϵ^S(xᵢ,xⱼ) = exp(-‖xᵢ-xⱼ‖²/(4ϵ·ρ(xᵢ)·ρ(xⱼ)))
    # Berry & Harlim (2016), Eq. (3.5); VBDM.m: d = exp(-d./(4*epsilon))
    rows_m = Vector{Int}(undef, n * n_neighbors)
    cols_m = Vector{Int}(undef, n * n_neighbors)
    vals_m = Vector{T}(undef,   n * n_neighbors)
    ptr = 0
    @inbounds for i ∈ 1:n
        for r_nb ∈ 2:n_neighbors+1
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

    # ── Step 10: α-normalize with pilot density q₀ ──────────────────────────────
    # K̃(xᵢ,xⱼ) = K(xᵢ,xⱼ) / (q₀(xᵢ)^α · q₀(xⱼ)^α)
    # Berry & Harlim (2016), Eq. (3.7); VBDM.m: Dinv1*d*Dinv1 with Dinv1=qest.^(-alpha)
    # Note: the MATLAB uses the PILOT density q₀ for α-normalization, not the main kernel density.
    Dinv1 = Diagonal(one(T) ./ q0 .^ α_T)
    K̃ = Dinv1 * K * Dinv1
    K̃ = (K̃ + K̃') / 2    # symmetrize again after normalization

    # ── Step 11: Scaled row sums (invariant measure proxy) ───────────────────────
    # P(xᵢ) = ρ(xᵢ)² · Σⱼ K̃(xᵢ,xⱼ)
    # VBDM.m: peqoversample = (rho.^2).*(sum(d,2))
    K̃_rowsums = vec(sum(K̃; dims=2))
    P = ρ .^ 2 .* K̃_rowsums    # n-vector

    all(>(zero(T)), P) || throw(ArgumentError(
        "Some entries of P = ρ²·rowsum(K̃) are non-positive. Data may be degenerate."))

    # ── Step 12: Symmetrized generator L̂ ────────────────────────────────────────
    # L̂ = D_P^{-1/2} K̃ D_P^{-1/2} - diag(ρ⁻² - 1)
    # VBDM.m: Dinv2*d*Dinv2 - spdiags(rho.^(-2)-1, 0, N, N)
    # Berry & Harlim (2016), Eq. (3.9) (symmetrized generator).
    # Eigenvalues of L̂ lie in (-1, 1] with the trivial eigenvalue ≈ 1.
    D_Pinvsqrt = Diagonal(one(T) ./ sqrt.(P))
    L̂ = D_Pinvsqrt * K̃ * D_Pinvsqrt
    # Subtract the diagonal correction (ρ_i^{-2} - 1 per point)
    for i ∈ 1:n
        L̂[i, i] -= (one(T) / ρ[i]^2 - one(T))
    end

    # ── Step 13: Spectral decomposition ─────────────────────────────────────────
    # L̂ is symmetric; use ARPACK LR (largest real = closest to 1).
    # VBDM.m: [U,S] = eigs(L, nvars, 'LR')
    λ, Ψ = spectral_decomp(L̂, r; maxiter, tol)
    Ψ ./= sqrt.(sum(abs2, Ψ; dims=1))
    fix_signs!(Ψ)

    return VariableBwDiffusionMap(
        Xmat, λ, Ψ, ρ0, ρ, q0, T(ρ_mean), ϵ0_T, d_int_T,
        n_neighbors, k0, ϵ_T, α_T, β_T, t,
    )
end

#======================================#
#= DiffusionMap convenience dispatch  =#
#======================================#

"""
    fit(DiffusionMap, X, r=2; kernel=:fixed, kwargs...) -> DiffusionMap

Convenience dispatcher. `kernel=:fixed` (default) → `fit(FixedBwDiffusionMap, ...)`;
`kernel=:variable` → `fit(VariableBwDiffusionMap, ...)`. All other kwargs forwarded unchanged.
"""
function fit(
    ::Type{DiffusionMap},
    X     ::AbstractMatrix{<:AbstractFloat},
    r     ::Int = 2;
    kernel::Symbol = :fixed,
    kwargs...,
)
    if kernel === :fixed
        return fit(FixedBwDiffusionMap, X, r; kwargs...)
    elseif kernel === :variable
        return fit(VariableBwDiffusionMap, X, r; kwargs...)
    else
        throw(ArgumentError("kernel must be :fixed or :variable, got $kernel"))
    end
end

#=============#
#= Transform =#
#=============#

"""
    transform(m::DiffusionMap) -> Matrix{T}

Return the diffusion embedding of the training data (`n_out × n`).
Each column i: `z(xᵢ) = [λ₁ᵗΨ₁(xᵢ), …, λᵣᵗΨᵣ(xᵢ)]`.
"""
function transform(m::DiffusionMap{T}) where {T}
    return (m.λ .^ m.t) .* m.Ψ'    # n_out × n
end

"""
    transform(m::FixedBwDiffusionMap, X_new) -> Matrix{T}

Nyström out-of-sample embedding. For each new point x̃: α-normalizes the Gaussian kernel
against training neighbors, row-normalizes to Markov weights, extends via:
`ψ̃ₖ(x̃) = (1/λₖ) · Σᵢ p̃(xᵢ) · Ψₖ(xᵢ)`.
Returns `n_out × m`.
"""
function transform(
    m    ::FixedBwDiffusionMap{T},
    X_new::AbstractMatrix{<:Real},
) where {T}
    size(X_new, 1) == m.n_in || throw(DimensionMismatch(
        "X_new has $(size(X_new,1)) rows but model has n_in=$(m.n_in)"))

    Xq    = X_new isa AbstractMatrix{T} ? X_new : Matrix{T}(X_new)
    m_pts = size(Xq, 2)
    R     = m.n_out
    k     = m.n_neighbors

    idx, dist = knn(m.tree, Xq, k, true)
    Z      = zeros(T, R, m_pts)
    k_vals = Vector{T}(undef, k)

    λᵗ⁻¹ = m.λ .^ (m.t - 1)

    @inbounds for i ∈ 1:m_pts
        nb  = idx[i]
        dij = dist[i]

        # K_ϵ(x̃,xⱼ) = exp(-‖x̃-xⱼ‖²/ϵ)  — Coifman & Lafon (2006), Eq. (2).
        @simd for j ∈ 1:k
            k_vals[j] = exp(-T(dij[j])^2 / m.ϵ)
        end

        # q_ϵ(x̃) = Σⱼ k_vals[j]  — Eq. (5).
        q_new   = sum(k_vals)
        q_new_α = q_new ^ m.α
        q_new_α > zero(T) || (q_new_α = eps(T))    # prevent 0/0 when point is far from manifold

        # K̃(x̃,xⱼ) = k(x̃,xⱼ)/(q_ϵ(x̃)^α·q_ϵ(xⱼ)^α), then row-normalize  — Eq. (6)-(7).
        ksum = zero(T)
        @simd for j ∈ 1:k
            k_vals[j] /= (q_new_α * m.q_α[nb[j]])
            ksum += k_vals[j]
        end
        ksum > zero(T) || (ksum = eps(T))           # prevent divide-by-zero in row-normalization
        @simd for j ∈ 1:k
            k_vals[j] /= ksum
        end

        # Nyström: ψ̃ₖ(x̃) = (1/λₖ)·Σⱼ p̃(xⱼ)·Ψₖ(xⱼ)  — Coifman & Lafon (2006), Appendix A.
        for r_out ∈ 1:R
            acc = zero(T)
            @simd for j ∈ 1:k
                acc += m.Ψ[nb[j], r_out] * k_vals[j]
            end
            Z[r_out, i] = λᵗ⁻¹[r_out] * acc
        end
    end
    return Z
end

"""
    transform(m::VariableBwDiffusionMap, X_new) -> Matrix{T}

Nyström out-of-sample embedding following the projection formula from the author's
MATLAB code (L63Example.m): `c_r(x̃) = (1/N)·Σⱼ k(x̃,xⱼ)·Ψ_r(xⱼ)/q₀(xⱼ)`.

For each new point x̃ the pilot density is recomputed using stored `m.ρ0` to obtain
`ρ(x̃)`, then the main kernel is evaluated and projected onto the eigenfunction basis.
Returns `n_out × m`.
"""
function transform(
    m    ::VariableBwDiffusionMap{T},
    X_new::AbstractMatrix{<:Real},
) where {T}
    size(X_new, 1) == m.n_in || throw(DimensionMismatch(
        "X_new has $(size(X_new,1)) rows but model has n_in=$(m.n_in)"))

    Xq    = X_new isa AbstractMatrix{T} ? X_new : Matrix{T}(X_new)
    m_pts = size(Xq, 2)
    R     = m.n_out
    k     = m.n_neighbors
    k0    = m.k0
    N     = size(m.X, 2)

    # Separate k-NN queries: pilot (k0 neighbors) and main (n_neighbors)
    k_query = max(k0, k)
    idx_all, dist_all = knn(m.tree, Xq, k_query + 1, true)

    Z      = zeros(T, R, m_pts)
    k_vals = Vector{T}(undef, k)
    d_val  = m.d_int

    prefactor = T((2π * Float64(m.ϵ0))^(-d_val / 2))
    λᵗ      = m.λ .^ m.t

    @inbounds for i ∈ 1:m_pts
        nb_all  = idx_all[i]
        d_all   = dist_all[i]

        # ── Pilot bandwidth for x̃ ─────────────────────────────────────────────
        # ρ₀(x̃) = sqrt(mean(‖x̃-xⱼ‖² for j in 1..k0))
        # Berry & Harlim (2016), Eq. (3.1); VBDM.m: rho0 = sqrt(mean(d(:,2:k2).^2, 2))
        s = zero(T)
        @simd for r_nb ∈ 2:k0+1
            s += T(d_all[r_nb])^2
        end
        ρ0_new = sqrt(s / k0)
        ρ0_new > zero(T) || (ρ0_new = eps(T))

        # ── Pilot density for x̃ ──────────────────────────────────────────────
        # q₀(x̃) = prefactor · (1 + Σⱼ exp(-dt_j/(2ϵ₀))) / (N·ρ₀(x̃)^d)
        # Sum over n_neighbors training neighbors (matching fit); +1 for self-term.
        # Berry & Harlim (2016), Eq. (3.3); using stored m.ρ0 for training points.
        q0_new = one(T)    # self-contribution exp(-0) = 1
        for r_nb ∈ 2:k+1
            j = nb_all[r_nb]
            d2 = T(d_all[r_nb])^2
            dt_j = d2 / (ρ0_new * m.ρ0[j])
            q0_new += exp(-dt_j / (2 * m.ϵ0))
        end
        q0_new = prefactor * q0_new / (N * ρ0_new^d_val)
        q0_new > zero(T) || (q0_new = eps(T))

        # ── Bandwidth for x̃ ──────────────────────────────────────────────────
        # ρ(x̃) = q₀(x̃)^β / ρ_mean   (same normalization as training points)
        # Berry & Harlim (2016), Eq. (3.4); VBDM.m: rho=qest.^beta; rho=rho/mean(rho)
        ρ_new = q0_new^m.β / m.ρ_mean
        ρ_new > zero(T) || (ρ_new = eps(T))

        # ── Main kernel against training neighbors ────────────────────────────
        # k_j = exp(-‖x̃-xⱼ‖²/(4ϵ·ρ(x̃)·ρ(xⱼ)))
        # Berry & Harlim (2016), Eq. (3.5).
        for j ∈ 1:k
            r_nb = j + 1    # +1 because position 1 is self
            d2 = T(d_all[r_nb])^2
            nb_j = nb_all[r_nb]
            k_vals[j] = exp(-d2 / (4 * m.ϵ * ρ_new * m.ρ[nb_j]))
        end

        # ── Nyström projection ────────────────────────────────────────────────
        # c_r(x̃) = (1/N)·Σⱼ k(x̃,xⱼ)·Ψ_r(xⱼ)/q₀(xⱼ)
        # VBDM reference (L63Example.m): ctemp = basis'*(ptemp./qest)/N
        for r_out ∈ 1:R
            acc = zero(T)
            for j ∈ 1:k
                nb_j = nb_all[j + 1]
                acc += k_vals[j] * m.Ψ[nb_j, r_out] / m.q0[nb_j]
            end
            Z[r_out, i] = λᵗ[r_out] * acc / N
        end
    end
    return Z
end

#=================================#
#= MultivariateStats predict API =#
#=================================#

"""
    predict(m::DiffusionMap, X) -> Matrix{T}
    predict(m::DiffusionMap, x) -> Vector{T}

Alias for [`transform`](@ref) following the MultivariateStats `predict` convention.
"""
predict(m::DiffusionMap, X::AbstractMatrix{<:Real}) = transform(m, X)
predict(m::DiffusionMap, x::AbstractVector{<:Real}) = transform(m, reshape(x, :, 1))[:]
