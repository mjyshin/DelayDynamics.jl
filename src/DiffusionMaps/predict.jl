## predict ##

"""
    predict(model::DiffusionMap) -> Matrix{T}

Return the diffusion embedding of the training data (`n_out × n`).
Each column i: `z(xᵢ) = [λ₁ᵗΨ₁(xᵢ), …, λᵣᵗΨᵣ(xᵢ)]`.
"""
function predict(model::DiffusionMap{T}) where {T}
    # Scale in `Ψ`'s own column-major layout, then transpose once. Broadcasting straight
    # onto the lazy `model.Ψ'` would write the r×n result column-major while reading Ψ
    # row-major — an O(n·r) strided gather. `t::Int` (not `Real`) is load-bearing: `L̂`
    # legitimately admits negative eigenvalues, for which a non-integer exponent would
    # `DomainError`.
    return permutedims(model.Ψ .* (model.λ .^ model.t)')    # n_out × n
end

# Shared degeneracy floor for `predict`'s denominators. A query far off the manifold makes
# every neighbour weight underflow, and the resulting 0/0 would propagate `NaN` through the
# whole embedding; substituting `eps(T)` keeps the output finite and bounded. It is a
# *floor*, not an estimate — the coordinates it produces for such a query are not
# meaningful, only well-defined.
@inline _floor_eps(x::T) where {T} = x > zero(T) ? x : eps(T)

"""
    predict(model::FixedBwDiffusionMap, X_new) -> Matrix{T}

Nyström out-of-sample embedding. For each new point x̃: alpha-normalizes the Gaussian kernel
against training neighbors, row-normalizes to Markov weights, extends via:
`ψ̃ₖ(x̃) = (1/λₖ) · Σᵢ p̃(xᵢ) · Ψₖ(xᵢ)`.
Returns `n_out × m`.

The `1/λₖ` denominator is exact here: the trained fixed-bandwidth operator *is* row
stochastic, so `Pψ = λψ` inverts directly. (It is only an approximation for
`VariableBwDiffusionMap` — see that method's docstring.)

The query is assumed *not* to be in the training set: all `k` returned neighbours are
treated as genuine. Passing training points back in is supported and tested, but it is
approximate — see the `VariableBwDiffusionMap` method for the two structural reasons.
"""
function predict(
        model::FixedBwDiffusionMap{T},
        X_new::AbstractMatrix{<:Real}
) where {T}
    size(X_new, 1) == model.n_in || throw(
        DimensionMismatch(
        "X_new has $(size(X_new, 1)) rows but model has n_in=$(model.n_in)"
    )
    )

    Xq = X_new isa AbstractMatrix{T} ? X_new : Matrix{T}(X_new)
    m_pts = size(Xq, 2)
    R = model.n_out
    k = model.n_neighbors

    # The query is not in the tree, so all k returned neighbours are genuine — no `+1`
    # and no skip, unlike fit's `allknn`.
    idx, dist = knn(model.tree, Xq, k, true)
    Z = zeros(T, R, m_pts)
    k_vals = Vector{T}(undef, k)

    λᵗ⁻¹ = model.λ .^ (model.t - 1)

    @inbounds for i in 1:m_pts
        nb = idx[i]
        dij = dist[i]

        # K_ϵ(x̃,xⱼ) = exp(-‖x̃-xⱼ‖²/epsilon)
        # Coifman & Lafon (2006), §3, unnumbered isotropic kernel (p. 13).
        @simd for j in 1:k
            k_vals[j] = exp(-T(dij[j])^2 / model.epsilon)
        end

        # q_ϵ(x̃) = Σⱼ k_vals[j]
        # Coifman & Lafon (2006), §3.1 "Construction of the family of diffusions",
        # unnumbered step (2) (p. 14).
        q_new = sum(k_vals)
        q_new_α = _floor_eps(q_new^model.alpha)

        # K̃(x̃,xⱼ) = k(x̃,xⱼ)/(q_ϵ(x̃)^alpha·q_ϵ(xⱼ)^alpha), then row-normalize
        # Coifman & Lafon (2006), §3.1 "Construction of the family of diffusions",
        # unnumbered steps (2)-(3) (p. 14).
        ksum = zero(T)
        @simd for j in 1:k
            k_vals[j] /= (q_new_α * model.q_α[nb[j]])
            ksum += k_vals[j]
        end
        ksum = _floor_eps(ksum)
        @simd for j in 1:k
            k_vals[j] /= ksum
        end

        # Nyström: ψ̃ₖ(x̃) = (1/λₖ)·Σⱼ p̃(xⱼ)·Ψₖ(xⱼ) — the standard Nyström extension of the
        # eigen-relation Pψ=λψ (Coifman & Lafon 2006, §2.3, p. 9). An explicit statement of
        # this out-of-sample formula was not locatable in Appendix A of that paper; the
        # formula is nonetheless a direct, correct consequence of Pψ=λψ.
        for r_out in 1:R
            acc = zero(T)
            @simd for j in 1:k
                acc += model.Ψ[nb[j], r_out] * k_vals[j]
            end
            Z[r_out, i] = λᵗ⁻¹[r_out] * acc
        end
    end
    return Z
end

"""
    predict(model::VariableBwDiffusionMap, X_new) -> Matrix{T}

Nyström out-of-sample embedding. For each new point x̃:
1. Recomputes pilot density to find normalized bandwidth ρ(x̃).
2. Evaluates main kernel and main density q(x̃).
3. alpha-normalizes and row-normalizes to yield Markov weights.
4. Extends via Nyström: ψ̃ₖ(x̃) = Σⱼ p̃(xⱼ)·Ψₖ(xⱼ) / (1 + (λₖ-1)·ρ(x̃)²).
Returns `n_out × m`.

This spatial out-of-sample extension is a standard Nyström / geometric-harmonics
technique — it is NOT a method from Berry & Harlim (2016) or Berry, Giannakis & Harlim
(2015): both do forecasting entirely in eigen-coordinates via a shift operator applied to
time-consecutive training pairs (`BuildModelVBDM.m`'s `ForwardOp`), and never extend an
eigenfunction to a new spatial point.

The denominator `1 + (λₖ-1)·ρ(x̃)²` is exact, not an approximation. The trained relation is
`Mψ = λψ` with `M = I - diag(ρ⁻²)(I - Q)`, whose row `i` rearranges to
`Σⱼ Qᵢⱼψⱼ = ψᵢ·(1 + (λ-1)ρᵢ²)`. It reduces to the Markov-like `1/λₖ` exactly when `ρ(x̃)=1`
or `λₖ=1`; using `1/λₖ` unconditionally costs up to ~1 % for deeper modes or points where
`ρ` deviates far from its mean. (`FixedBwDiffusionMap` genuinely uses `1/λₖ` — its trained
operator *is* row stochastic.)

# Why `predict(model, model.X) ≠ predict(model)`

Two structural asymmetries, each individually correct, remain after the above:

  * **Symmetrization.** `fit` builds `q`, `q^S` and `K̃` from the row sums of the
    symmetrized `(K+Kᵀ)/2` (Berry & Harlim §3's explicit prescription, `VBDM.m:96`), which
    *halves* every one-directional k-NN edge. `predict` evaluates the raw kernel against
    each of the query's `k` nearest training points — an out-of-sample row cannot be
    symmetrized, since the query is in nobody's neighbour list. So the extension weights
    differ from the trained rows by a factor of 2 on precisely the asymmetric edges. This
    is inherent to Nyström against a k-NN-symmetrized operator.
  * **The `q₀` self-term.** A training point contributes its own `exp(0)=1` to the fit-time
    pilot density (BGH Eq. (A5) sums `l = 1…N` over the training set); a genuinely new
    point does not. In-sample and out-of-sample `q₀` at the *same* location therefore
    differ by a relative `≈ 1/N_eff`, hence `ρ` by `≈ 1/(2k)` at `beta = -1/2`. Small, but
    systematic and one-signed. "Fixing" it either way would break agreement with one of
    the two papers.
"""
function predict(
        model::VariableBwDiffusionMap{T},
        X_new::AbstractMatrix{<:Real}
) where {T}
    size(X_new, 1) == model.n_in ||
        throw(DimensionMismatch("X_new has $(size(X_new, 1)) rows but model has n_in=$(model.n_in)"))

    Xq = X_new isa AbstractMatrix{T} ? X_new : Matrix{T}(X_new)
    m_pts = size(Xq, 2)
    R = model.n_out
    k = model.n_neighbors
    k0 = model.k0

    # The query is not in the tree, so all `k_query` returned neighbours are genuine — no
    # `+1` and no skip, unlike fit's `allknn`. (A query that happens to *be* a training
    # point is the one exception, handled per-query below.)
    k_query = max(k0, k)
    idx_all, dist_all = knn(model.tree, Xq, k_query, true)

    Z = zeros(T, R, m_pts)
    k_vals = Vector{T}(undef, k)
    d2_buf = Vector{T}(undef, k_query)

    # `minimum(model.ρ0)` hoisted: it is O(n) and would otherwise run once per degenerate
    # query, i.e. O(m·n) for an all-duplicate query matrix.
    ρ0_floor = minimum(model.ρ0)
    # `q₀`'s `(2πϵ₀)^{-d/2}` prefactor is omitted here exactly as it is in `fit`: it
    # cancels out of `ρ = q₀^beta/ρ_mean`, and `model.ρ_mean` is stored un-prefactored to match.
    # Evaluating it in `T` was a live Float32 `Inf` hazard.
    n_train = size(model.X, 2)
    λᵗ = model.λ .^ model.t

    @inbounds for i in 1:m_pts
        nb_all = idx_all[i]
        d_all = dist_all[i]
        @simd for j in 1:k_query
            d2_buf[j] = T(d_all[j])^2    # computed once; steps 1-3 all read it
        end

        # 1. Pilot bandwidth for x̃, averaging k0-1 squared distances to *other* points.
        # The query may or may not be a training point and `knn` cannot tell us, so test
        # the distance: when it is one (`predict(model, model.X)` — a supported, tested workflow),
        # position 1 is the point itself at distance 0 and must be skipped, exactly as
        # fit's `allknn` does; averaging that self-zero in makes ρ0 ~16 % low (measured).
        # Residual ambiguity, stated rather than hidden: an out-of-sample point that is an
        # *exact duplicate* of a training point is indistinguishable from the training
        # point and is treated as the latter — the same choice as the ρ0 floor below.
        off = iszero(d2_buf[1]) ? 1 : 0
        s = zero(T)
        @simd for r_nb in (1 + off):(k0 - 1 + off)
            s += d2_buf[r_nb]
        end
        ρ0_new = sqrt(s / (k0 - 1))
        # An out-of-sample duplicate of a training point floors to the same scale fit
        # used for in-sample duplicates. `minimum(model.ρ0)` *is* that fit-time floor, once
        # applied (see the ρ0 floor in `fit(::Type{VariableBwDiffusionMap}, ...)`).
        # This is not an arbitrary smaller `eps(T)`.
        ρ0_new > zero(T) || (ρ0_new = ρ0_floor)

        # 2. Pilot density & Normalized Bandwidth for x̃
        # The `k` nearest points are summed as returned. For a genuine out-of-sample x̃
        # that means no self-term — it is not one of the training points, so it has no
        # self-distance to contribute, unlike the fit-time pilot density where a training
        # point's self-distance genuinely is 0. (For a query that *is* a training point,
        # position 1 is that point at distance 0 and does contribute its exp(0)=1, with
        # one fewer genuine neighbour behind it.) See the docstring for what this
        # in-sample/out-of-sample asymmetry costs and why neither side can be "fixed"
        # without contradicting one of the two papers.
        q0_new = zero(T)
        for r_nb in 1:k
            j = nb_all[r_nb]
            dt_j = d2_buf[r_nb] / (ρ0_new * model.ρ0[j])
            q0_new += exp(-dt_j / (2 * model.ϵ0))
        end
        q0_new = _floor_eps(q0_new / (n_train * ρ0_new^model.d))

        ρ_new = _floor_eps(q0_new^model.beta / model.ρ_mean)

        # 3. Main kernel against training neighbors
        for j in 1:k
            nb_j = nb_all[j]
            k_vals[j] = exp(-d2_buf[j] / (4 * model.epsilon * ρ_new * model.ρ[nb_j]))
        end

        # 4. Main density q(x̃) and alpha-normalization
        q_main_new_α = _floor_eps((sum(k_vals) / (ρ_new^model.d))^model.alpha)

        ksum = zero(T)
        @simd for j in 1:k
            # alpha-normalize: q(x̃)^alpha for out-of-sample, model.q_α[j] for training
            k_vals[j] /= (q_main_new_α * model.q_α[nb_all[j]])
            ksum += k_vals[j]
        end

        # Row-normalize to create Markov transition probabilities
        ksum = _floor_eps(ksum)
        @simd for j in 1:k
            k_vals[j] /= ksum
        end

        # 5. Nyström projection with the exact denominator (see the docstring). `ρ_new` is
        # already in scope, so this costs one scalar per (query, mode) over `1/λ`.
        ρ2_new = ρ_new^2
        for r_out in 1:R
            acc = zero(T)
            @simd for j in 1:k
                acc += k_vals[j] * model.Ψ[nb_all[j], r_out]
            end
            λr = model.λ[r_out]
            Z[r_out, i] = λᵗ[r_out] * acc / (one(T) + (λr - one(T)) * ρ2_new)
        end
    end
    return Z
end

"""
    predict(model::DiffusionMap, x::AbstractVector) -> Vector{T}

Single-point convenience: reshapes `x` to a column matrix, calls the matrix method,
and returns the result as a vector.
"""
# `vec` aliases; `[:]` would copy a result the matrix method already allocated fresh.
function predict(model::DiffusionMap, x::AbstractVector{<:Real})
    vec(predict(model, reshape(x, :, 1)))
end
