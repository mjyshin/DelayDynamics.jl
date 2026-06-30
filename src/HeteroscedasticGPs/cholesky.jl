## Correlated heteroscedastic MIMO GP — Cholesky covariance regression ##
#
# Method A of docs/src/correlated_heteroscedastic_derivation.md.
#
# Models the FULL input-dependent output-noise covariance field Σ̃(x) ∈ 𝕊₊₊ᴰ in
# standardized space via the Cholesky factorization Σ̃(x) = L(x) D(x) L(x)ᵀ, with
# L(x) unit lower-triangular and D(x) diagonal > 0. Both the strictly-lower entries
# of L and log-diagonal of D are *unconstrained* functions of x (Pourahmadi 1999),
# so the reconstruction is PD by construction (no eigenvalue flooring) and the
# hypothesis class is all PD fields whose Cholesky-coordinate maps lie in the GP
# regression class — including non-commuting fields PCA cannot represent.
#
# Estimation is the fast, non-variational two-stage plug-in (IMLHGP spirit):
#   1. per-output trend GPs            → residuals r (standardized space)
#   2. kernel-smoothed local covariance Σ̂(xₙ) of the residuals (leave-one-out,
#      with the trend-posterior-variance correction subtracted from the diagonal
#      to avoid epistemic leakage — referee A, Issue 5c)
#   3. Cholesky-decompose each Σ̂(xₙ) → per-point entry targets
#   4. GP-regress each entry (lower L_ij, log D_ii) on x
# Prediction reconstructs L(x*), D(x*) from the entry GPs.
#
# This is the covariance-LDLᵀ parameterization (factoring Σ̃ directly), equivalent
# in generality to the precision-based modified Cholesky of the derivation; it is
# used here because reconstruction is a single triangular product (no inverse).

"""
    CholeskyHetGP{T, P, D}

Correlated heteroscedastic multi-output GP that regresses the Cholesky factor of the
input-dependent output covariance `Σ̃(x) = L(x) D(x) L(x)ᵀ`. See
[`fit(CholeskyHetGP, X, Y)`](@ref) and the derivation document.

# Fields (all noise quantities in *standardized* output space)
- `std`   : `ZScoreTransform` fitted row-wise on `Y` (`scale = σ_d`, `mean = μ_d`)
- `order` : length-`D` permutation; Cholesky position `i` ↔ original output `order[i]`
- `trend` : `D` per-output `MISOHomoscedasticGP`s for the mean (original-output indexed)
- `logd`  : `D` `MISOHomoscedasticGP`s for `log D_ii(x)` (ordered position `i`)
- `lower` : `D(D-1)/2` `MISOHomoscedasticGP`s for `L_ij(x)`, `i>j`, in the iteration
            order `for i in 2:D, for j in 1:i-1`
"""
struct CholeskyHetGP{T <: AbstractFloat, P, D} <: HeteroscedasticGP{T}
    std::ZScoreTransform{T, Vector{T}}
    order::Vector{Int}
    trend::Vector{MISOHomoscedasticGP{T, P}}
    logd::Vector{MISOHomoscedasticGP{T, P}}
    lower::Vector{MISOHomoscedasticGP{T, P}}

    function CholeskyHetGP{T, P, D}(
            std::ZScoreTransform{T, Vector{T}},
            order::Vector{Int},
            trend::Vector{MISOHomoscedasticGP{T, P}},
            logd::Vector{MISOHomoscedasticGP{T, P}},
            lower::Vector{MISOHomoscedasticGP{T, P}},
        ) where {T, P, D}
        length(order) == D || throw(DimensionMismatch("order must have length $D"))
        sort(order) == collect(1:D) || throw(ArgumentError("order must be a permutation of 1:$D"))
        length(trend) == D || throw(DimensionMismatch("need $D trend GPs"))
        length(logd) == D || throw(DimensionMismatch("need $D logd GPs"))
        length(lower) == D * (D - 1) ÷ 2 ||
            throw(DimensionMismatch("need $(D*(D-1)÷2) lower GPs"))
        return new{T, P, D}(std, order, trend, logd, lower)
    end
end

indim(::CholeskyHetGP{T, P, D}) where {T, P, D} = P
outdim(::CholeskyHetGP{T, P, D}) where {T, P, D} = D


## Callables → FiniteMIMOGP (mirror indep.jl / pca.jl) ##

FiniteMIMOGP(gp::CholeskyHetGP{T, P, D}, X::AbstractMatrix) where {T, P, D} =
    FiniteMIMOGP{T, P, D, typeof(gp)}(gp, Matrix{T}(X))

(gp::CholeskyHetGP)(X::AbstractMatrix{<:Real}) = FiniteMIMOGP(gp, X)
(gp::CholeskyHetGP)(x::AbstractVector{<:Real}) = FiniteMIMOGP(gp, reshape(x, :, 1))
(gp::CholeskyHetGP{T, 1})(x::Real) where {T} = FiniteMIMOGP(gp, reshape([float(x)], 1, 1))
(gp::CholeskyHetGP{T, 1})(X::AbstractVector{<:Real}) where {T} =
    FiniteMIMOGP(gp, reshape(float.(X), 1, :))


## Prediction core: assemble (μ, Σ) in ORIGINAL output units ##
#
# Returns μ :: D×N and Σ :: D×D×N. All entry GPs are evaluated once over X.

function _chol_assemble(gp::CholeskyHetGP{T, P, D}, X::ColVecs) where {T, P, D}
    N = length(X)
    scale = gp.std.scale
    shift = gp.std.mean

    # Mean (standardized) → original units.
    μ_std = stack(mean(gp.trend[d](X)) for d in 1:D; dims = 1)        # D×N
    μ = μ_std .* scale .+ shift

    # Entry GP means over all X (ordered space).
    logd_pred = stack(mean(gp.logd[i](X)) for i in 1:D; dims = 1)     # D×N
    nlow = D * (D - 1) ÷ 2
    low_pred = nlow == 0 ? zeros(T, 0, N) :
               stack(mean(gp.lower[k](X)) for k in 1:nlow; dims = 1)  # nlow×N

    Σ = Array{T}(undef, D, D, N)
    @inbounds for n in 1:N
        L = Matrix{T}(I, D, D)
        k = 0
        for i in 2:D, j in 1:(i - 1)
            k += 1
            L[i, j] = low_pred[k, n]
        end
        dv = exp.(@view logd_pred[:, n])
        Σ_ord = L * Diagonal(dv) * L'                                 # ordered, std space
        Σ_ord = (Σ_ord + Σ_ord') / 2                                  # symmetrize (referee A, 3b)
        # Un-permute to original output indexing, then de-standardize.
        Σn = @view Σ[:, :, n]
        for a in 1:D, b in 1:D
            Σn[gp.order[a], gp.order[b]] = Σ_ord[a, b]
        end
        for a in 1:D, b in 1:D
            Σn[a, b] *= scale[a] * scale[b]
        end
    end
    return μ, Σ
end


## Statistics ##

Statistics.mean(fgp::FiniteMIMOGP{T, P, D, <:CholeskyHetGP}) where {T, P, D} =
    _chol_assemble(fgp.gp, ColVecs(fgp.X))[1]

function Statistics.var(fgp::FiniteMIMOGP{T, P, D, <:CholeskyHetGP}) where {T, P, D}
    Σ = _chol_assemble(fgp.gp, ColVecs(fgp.X))[2]
    N = size(Σ, 3)
    return stack((diag(@view Σ[:, :, n]) for n in 1:N); dims = 2)     # D×N
end

"""
    cov(fgp::FiniteMIMOGP{<:CholeskyHetGP}) -> D×D×N

Per-query full predictive output covariance `Σ(x)` in original units.
"""
Statistics.cov(fgp::FiniteMIMOGP{T, P, D, <:CholeskyHetGP}) where {T, P, D} =
    _chol_assemble(fgp.gp, ColVecs(fgp.X))[2]

StatsBase.mean_and_cov(fgp::FiniteMIMOGP{T, P, D, <:CholeskyHetGP}) where {T, P, D} =
    _chol_assemble(fgp.gp, ColVecs(fgp.X))

function Random.rand(
        rng::Random.AbstractRNG,
        fgp::FiniteMIMOGP{T, P, D, <:CholeskyHetGP},
    ) where {T, P, D}
    μ, Σ = _chol_assemble(fgp.gp, ColVecs(fgp.X))
    N = size(μ, 2)
    out = similar(μ)
    @inbounds for n in 1:N
        C = cholesky(Symmetric(@view Σ[:, :, n]))
        out[:, n] = @view(μ[:, n]) .+ C.L * randn(rng, T, D)
    end
    return out
end


## Fit ##

# Median heuristic bandwidth from pairwise distances of the inputs.
function _median_bandwidth(X::ColVecs{T}) where {T}
    N = length(X)
    N < 2 && return one(T)
    ds = T[]
    @inbounds for a in 1:(N - 1), b in (a + 1):N
        push!(ds, norm(X[a] .- X[b]))
    end
    h = median(ds)
    return h > 0 ? h : one(T)
end

"""
    fit(::Type{CholeskyHetGP}, X, Y; order=1:D, bandwidth=nothing, kernel=SEKernel(),
        leaveout=true, jitter=1e-10, kwargs...) -> CholeskyHetGP

Fit a correlated heteroscedastic MIMO GP (Method A). `Y` is `D×N` (or ColVecs/RowVecs).
The noise covariance is estimated by kernel-smoothed local sample covariance of the
trend residuals (Gaussian weights, bandwidth `bandwidth` or a median heuristic;
`leaveout` excludes the query point), corrected for trend posterior variance on the
diagonal, then Cholesky-regressed. `order` sets the output ordering of the Cholesky
factorization. Extra `kwargs` flow to the inner `fit(HomoscedasticGP, …)` calls.
"""
function fit(
        ::Type{CholeskyHetGP},
        X_raw::_GPInput,
        Y_raw::_GPInput;
        order::AbstractVector{<:Integer} = Int[],
        bandwidth::Union{Nothing, Real} = nothing,
        kernel::Kernel = SEKernel(),
        leaveout::Bool = true,
        jitter::Real = 1.0e-10,
        kwargs...,
    )
    X_mat = _to_colmajor(X_raw)
    X = ColVecs(X_mat)
    Y = _to_colmajor_y(Y_raw)
    P = size(X_mat, 1)
    D, N = size(Y)
    ord = isempty(order) ? collect(1:D) : collect(Int.(order))

    std_t = StatsBase.fit(ZScoreTransform, Y; dims = 2)
    Ỹ = StatsBase.transform(std_t, Y)
    T = eltype(Ỹ)

    # Trend GPs (standardized space) + residuals + epistemic posterior variance.
    trend = [fit(HomoscedasticGP, X, Ỹ[d, :]; kernel = kernel, kwargs...) for d in 1:D]
    μ̂ = stack(mean(trend[d](X)) for d in 1:D; dims = 1)              # D×N
    vtrend = stack(var(trend[d].ρ(X)) for d in 1:D; dims = 1)         # D×N latent epistemic var
    R = Ỹ .- μ̂                                                        # D×N residuals
    Ro = R[ord, :]                                                    # ordered
    vto = vtrend[ord, :]

    # Local-covariance bandwidth and Gaussian weights.
    h = bandwidth === nothing ? _median_bandwidth(X) : T(bandwidth)
    inv2h2 = 1 / (2 * h^2)

    # Per-point Cholesky entry targets.
    logd_tgt = Array{T}(undef, D, N)
    nlow = D * (D - 1) ÷ 2
    low_tgt = Array{T}(undef, nlow, N)

    @inbounds for n in 1:N
        # Gaussian kernel weights (leave-one-out).
        w = Vector{T}(undef, N)
        wsum = zero(T)
        for m in 1:N
            if leaveout && m == n
                w[m] = zero(T)
            else
                w[m] = exp(-sum(abs2, X[n] .- X[m]) * inv2h2)
            end
            wsum += w[m]
        end
        # Degenerate fallback: if all LOO weights are zero (N=1 with leaveout, or extreme
        # bandwidth underflow), fall back to leave-one-in but exclude the diagonal self term
        # via a zero-diagonal weight matrix — keeps symmetry and avoids rank-1 self-bias.
        # If still degenerate (N=0 is impossible by construction), use uniform.
        if wsum <= 0
            for m in 1:N
                w[m] = m == n ? zero(T) : one(T)
                wsum += w[m]
            end
            wsum > 0 || (w .= one(T) / T(N); wsum = one(T))
        end

        # Weighted local covariance of residuals (ordered space).
        Σ̂ = zeros(T, D, D)
        for m in 1:N
            wm = w[m]
            wm == 0 && continue
            rm = @view Ro[:, m]
            for a in 1:D, b in 1:D
                Σ̂[a, b] += wm * rm[a] * rm[b]
            end
        end
        Σ̂ ./= wsum
        # Subtract trend posterior variance from the diagonal (epistemic leakage).
        # Cap at α·Σ̂_aa to preserve PD: subtracting more than the diagonal would make
        # the diagonal negative, which is a necessary (though not sufficient) condition for
        # indefiniteness; capping preserves at least jitter on the diagonal.
        for a in 1:D
            Σ̂[a, a] = max(Σ̂[a, a] - min(vto[a, n], max(Σ̂[a, a] - jitter, zero(T))), jitter)
        end
        # Symmetrize (guard against floating-point asymmetry; Σ̂ is already symmetric by
        # construction from the outer product sum, so this is a no-op in exact arithmetic).
        Σ̂ .= (Σ̂ .+ Σ̂') ./ 2

        # Escalating-jitter Cholesky (BUG 1 fix): a diagonal-only correction can leave
        # Σ̂ indefinite when off-diagonals are large. Apply successive diagonal loading
        # until the factor succeeds, mirroring _fit_with_jitter in homoscedastic.jl.
        δ_loc = T(jitter)
        C = let Cf = nothing
            while δ_loc <= 1
                try
                    Σ̂_try = Σ̂ + Diagonal(fill(δ_loc, D))
                    Cf = cholesky(Symmetric(Σ̂_try))
                    break
                catch e
                    e isa LinearAlgebra.PosDefException || rethrow(e)
                    δ_loc *= 10
                end
            end
            Cf === nothing && error("local covariance at point $n not PD up to δ=1.0")
            Cf.L
        end
        dv = diag(C) .^ 2
        logd_tgt[:, n] = log.(dv)
        k = 0
        for i in 2:D, j in 1:(i - 1)
            k += 1
            low_tgt[k, n] = C[i, j] / C[j, j]      # unit-lower entry L_ij
        end
    end

    # Regress entry functions on x.
    logd = [fit(HomoscedasticGP, X, logd_tgt[i, :]; kernel = kernel, kwargs...) for i in 1:D]
    lower = [fit(HomoscedasticGP, X, low_tgt[k, :]; kernel = kernel, kwargs...) for k in 1:nlow]

    return CholeskyHetGP{T, P, D}(std_t, ord, trend, logd, lower)
end


## Full-covariance accessors for the existing MIMO types (for comparison/tests) ##

"""
    cov(fgp::FiniteMIMOGP) -> D×D×N

Per-query full predictive output covariance. For `Indep*` types this is diagonal;
for `PCA*` types it is `diag(σ) (W diag(v(x)) Wᵀ + diag(λ_res)) diag(σ)`.
"""
function Statistics.cov(fgp::FiniteMIMOGP{T, P, D, <:Union{IndependentHomoscedasticGP, IndependentMLHGP, IndependentImprovedMLHGP}}) where {T, P, D}
    V = Statistics.var(fgp)                       # D×N
    N = size(V, 2)
    Σ = zeros(T, D, D, N)
    @inbounds for n in 1:N, d in 1:D
        Σ[d, d, n] = V[d, n]
    end
    return Σ
end

function Statistics.cov(fgp::FiniteMIMOGP{T, P, D, <:Union{PCAHomoscedasticGP, PCAMLHGP, PCAImprovedMLHGP}}) where {T, P, D}
    gp = fgp.gp
    X = ColVecs(fgp.X)
    V_pc = stack(var(m(X)) for m in gp.models; dims = 1)              # R×N (std space)
    N = size(V_pc, 2)
    scale = gp.std.scale
    Σ = Array{T}(undef, D, D, N)
    @inbounds for n in 1:N
        Σstd = gp.W * Diagonal(@view V_pc[:, n]) * gp.W'              # D×D (std space)
        for d in 1:D
            Σstd[d, d] += gp.λ_res[d]
        end
        Σn = @view Σ[:, :, n]
        for a in 1:D, b in 1:D
            Σn[a, b] = Σstd[a, b] * scale[a] * scale[b]
        end
    end
    return Σ
end
