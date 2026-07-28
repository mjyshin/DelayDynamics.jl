## predict ##

"""
    predict(m::DiffusionMap) -> Matrix{T}

Return the diffusion embedding of the training data (`n_out × n`).
Each column i: `z(xᵢ) = [λ₁ᵗΨ₁(xᵢ), …, λᵣᵗΨᵣ(xᵢ)]`.
"""
function predict(m::DiffusionMap{T}) where {T}
    return (m.λ .^ m.t) .* m.Ψ'    # n_out × n
end

"""
    predict(m::FixedBwDiffusionMap, X_new) -> Matrix{T}

Nyström out-of-sample embedding. For each new point x̃: α-normalizes the Gaussian kernel
against training neighbors, row-normalizes to Markov weights, extends via:
`ψ̃ₖ(x̃) = (1/λₖ) · Σᵢ p̃(xᵢ) · Ψₖ(xᵢ)`.
Returns `n_out × m`.
"""
function predict(
        m::FixedBwDiffusionMap{T},
        X_new::AbstractMatrix{<:Real}
) where {T}
    size(X_new, 1) == m.n_in || throw(
        DimensionMismatch(
        "X_new has $(size(X_new, 1)) rows but model has n_in=$(m.n_in)"
    )
    )

    Xq = X_new isa AbstractMatrix{T} ? X_new : Matrix{T}(X_new)
    m_pts = size(Xq, 2)
    R = m.n_out
    k = m.n_neighbors

    idx, dist = knn(m.tree, Xq, k, true)
    Z = zeros(T, R, m_pts)
    k_vals = Vector{T}(undef, k)

    λᵗ⁻¹ = m.λ .^ (m.t - 1)

    @inbounds for i in 1:m_pts
        nb = idx[i]
        dij = dist[i]

        # K_ϵ(x̃,xⱼ) = exp(-‖x̃-xⱼ‖²/ϵ)
        # Coifman & Lafon (2006), §3, unnumbered isotropic kernel (p. 13).
        @simd for j in 1:k
            k_vals[j] = exp(-T(dij[j])^2 / m.ϵ)
        end

        # q_ϵ(x̃) = Σⱼ k_vals[j]
        # Coifman & Lafon (2006), §3.1 "Construction of the family of diffusions",
        # unnumbered step (2) (p. 14).
        q_new = sum(k_vals)
        q_new_α = q_new^m.α
        q_new_α > zero(T) || (q_new_α = eps(T))    # prevent 0/0 when point is far from manifold

        # K̃(x̃,xⱼ) = k(x̃,xⱼ)/(q_ϵ(x̃)^α·q_ϵ(xⱼ)^α), then row-normalize
        # Coifman & Lafon (2006), §3.1 "Construction of the family of diffusions",
        # unnumbered steps (2)-(3) (p. 14).
        ksum = zero(T)
        @simd for j in 1:k
            k_vals[j] /= (q_new_α * m.q_α[nb[j]])
            ksum += k_vals[j]
        end
        ksum > zero(T) || (ksum = eps(T))           # prevent divide-by-zero in row-normalization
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
                acc += m.Ψ[nb[j], r_out] * k_vals[j]
            end
            Z[r_out, i] = λᵗ⁻¹[r_out] * acc
        end
    end
    return Z
end

"""
    predict(m::VariableBwDiffusionMap, X_new) -> Matrix{T}

Nyström out-of-sample embedding. For each new point x̃:
1. Recomputes pilot density to find normalized bandwidth ρ(x̃).
2. Evaluates main kernel and main density q(x̃).
3. α-normalizes and row-normalizes to yield Markov weights.
4. Extends via Nyström: ψ̃ₖ(x̃) = (1/λₖ) · Σⱼ p̃(xⱼ) · Ψₖ(xⱼ).
Returns `n_out × m`.

This spatial out-of-sample extension is a standard Nyström / geometric-harmonics
technique — it is NOT a method from Berry & Harlim (2016) or Berry, Giannakis & Harlim
(2015): both do forecasting entirely in eigen-coordinates via a shift operator applied to
time-consecutive training pairs (`BuildModelVBDM.m`'s `ForwardOp`), and never extend an
eigenfunction to a new spatial point. The `1/λₖ` scaling treats the variable-bandwidth
generator's leading spectrum as Markov-like; the exact extension denominator is
`1 + (λₖ-1)·ρ(x̃)²`, so this approximation is precise where `λₖ≈1` or `ρ(x̃)≈1`, and is an
`O(ε)` approximation for deeper modes or points where `ρ` deviates far from its mean.
"""
function predict(
        m::VariableBwDiffusionMap{T},
        X_new::AbstractMatrix{<:Real}
) where {T}
    size(X_new, 1) == m.n_in ||
        throw(DimensionMismatch("X_new has $(size(X_new, 1)) rows but model has n_in=$(m.n_in)"))

    Xq = X_new isa AbstractMatrix{T} ? X_new : Matrix{T}(X_new)
    m_pts = size(Xq, 2)
    R = m.n_out
    k = m.n_neighbors
    k0 = m.k0

    # FIX: No "+1" needed here since out-of-sample points are not in the tree.
    k_query = max(k0, k)
    idx_all, dist_all = knn(m.tree, Xq, k_query, true)

    Z = zeros(T, R, m_pts)
    k_vals = Vector{T}(undef, k)

    prefactor = T((2π * Float64(m.ϵ0))^(-m.d / 2))
    λᵗ⁻¹ = m.λ .^ (m.t - 1) # Proper Nyström scaling for diffusion time t

    @inbounds for i in 1:m_pts
        nb_all = idx_all[i]
        d_all = dist_all[i]

        # 1. Pilot bandwidth for x̃
        s = zero(T)
        @simd for r_nb in 1:(k0 - 1)
            s += T(d_all[r_nb])^2
        end
        ρ0_new = sqrt(s / (k0 - 1))
        # An out-of-sample duplicate of a training point floors to the same scale fit
        # used for in-sample duplicates. `minimum(m.ρ0)` *is* that fit-time floor, once
        # applied (see the ρ0 floor in `fit(::Type{VariableBwDiffusionMap}, ...)`).
        # This is not an arbitrary smaller `eps(T)`.
        ρ0_new > zero(T) || (ρ0_new = minimum(m.ρ0))

        # 2. Pilot density & Normalized Bandwidth for x̃
        # No self-term here: x̃ is a new point, not one of the training points, so it
        # has no self-distance to contribute (unlike the fit-time pilot density, where
        # a training point's self-distance genuinely is 0).
        q0_new = zero(T)
        for r_nb in 1:k
            j = nb_all[r_nb]
            d2 = T(d_all[r_nb])^2
            dt_j = d2 / (ρ0_new * m.ρ0[j])
            q0_new += exp(-dt_j / (2 * m.ϵ0))
        end
        q0_new = prefactor * q0_new / (size(m.X, 2) * ρ0_new^m.d)
        q0_new > zero(T) || (q0_new = eps(T))

        ρ_new = q0_new^m.β / m.ρ_mean
        ρ_new > zero(T) || (ρ_new = eps(T))

        # 3. Main kernel against training neighbors
        for j in 1:k
            d2 = T(d_all[j])^2
            nb_j = nb_all[j]
            k_vals[j] = exp(-d2 / (4 * m.ϵ * ρ_new * m.ρ[nb_j]))
        end

        # 4. Main density q(x̃) and α-normalization
        q_main_new = sum(k_vals) / (ρ_new^m.d)
        q_main_new_α = q_main_new^m.α
        q_main_new_α > zero(T) || (q_main_new_α = eps(T))

        ksum = zero(T)
        @simd for j in 1:k
            # α-normalize: q(x̃)^α for out-of-sample, m.q_α[j] for training
            k_vals[j] /= (q_main_new_α * m.q_α[nb_all[j]])
            ksum += k_vals[j]
        end

        # Row-normalize to create Markov transition probabilities
        ksum > zero(T) || (ksum = eps(T))
        @simd for j in 1:k
            k_vals[j] /= ksum
        end

        # 5. Standard Nyström projection
        for r_out in 1:R
            acc = zero(T)
            @simd for j in 1:k
                acc += k_vals[j] * m.Ψ[nb_all[j], r_out]
            end
            Z[r_out, i] = λᵗ⁻¹[r_out] * acc
        end
    end
    return Z
end

"""
    predict(m::DiffusionMap, x::AbstractVector) -> Vector{T}

Single-point convenience: reshapes `x` to a column matrix, calls the matrix method,
and returns the result as a vector.
"""
predict(m::DiffusionMap, x::AbstractVector{<:Real}) = predict(m, reshape(x, :, 1))[:]
