## predict ##

"""
    predict(model::DiffusionMapModel) -> Matrix{T}

Return the diffusion embedding of the training data (`n_components × n`), with column `i`
equal to `[λ₁ᵗΨ₁(xᵢ), …, λᵣᵗΨᵣ(xᵢ)]`.
"""
function predict(model::DiffusionMapModel)
    return permutedims(model.Ψ .* (model.λ .^ model.method.t)')
end

function _check_rows(model, X_new)
    n_in = size(model, 1)
    size(X_new, 1) == n_in || throw(DimensionMismatch(
        "X_new has $(size(X_new, 1)) rows but the model has $n_in"))
    return nothing
end

# Floor for denominators that underflow for a query far from the data; keeps output finite.
@inline _floor_eps(x::T) where {T} = x > zero(T) ? x : eps(T)

"""
    predict(model::DiffusionMapModel{T, FixedBandwidth}, X_new) -> Matrix{T}

Embed the columns of `X_new` (`n_in × m`) as an `n_components × m` matrix by the Nyström
extension `ψ̃ₖ(x̃) = (1/λₖ) Σⱼ p̃(x̃, xⱼ) Ψₖ(xⱼ)` of `Pψ = λψ` (Coifman & Lafon 2006, §2.3),
with `p̃`
the `alpha`-normalized, row-normalized kernel against the `n_neighbors` nearest training
points. Each query is treated as a new point.
"""
function predict(
        model::DiffusionMapModel{T, FixedBandwidth},
        X_new::AbstractMatrix{<:Real}
) where {T}
    _check_rows(model, X_new)
    (; t, n_neighbors, bandwidth) = model.method
    ϵ, α = T(bandwidth.epsilon), T(model.method.alpha)

    Xq = X_new isa AbstractMatrix{T} ? X_new : Matrix{T}(X_new)
    m_pts = size(Xq, 2)
    R = size(model, 2)
    k::Int = n_neighbors

    idx, dist = knn(model.tree, Xq, k, true)
    Z = zeros(T, R, m_pts)
    k_vals = Vector{T}(undef, k)

    λᵗ⁻¹ = model.λ .^ (t - 1)

    @inbounds for i in 1:m_pts
        nb = idx[i]
        dij = dist[i]

        @simd for j in 1:k
            k_vals[j] = exp(-T(dij[j])^2 / ϵ)
        end

        q_new = sum(k_vals)
        q_new_α = _floor_eps(q_new^α)

        ksum = zero(T)
        @simd for j in 1:k
            k_vals[j] /= (q_new_α * model.q_α[nb[j]])
            ksum += k_vals[j]
        end
        ksum = _floor_eps(ksum)
        @simd for j in 1:k
            k_vals[j] /= ksum
        end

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
    predict(model::DiffusionMapModel{T, VariableBandwidth}, X_new) -> Matrix{T}

Embed the columns of `X_new` (`n_in × m`) by the Nyström extension: recompute the pilot
density and `ρ(x̃)`, evaluate the main kernel, `alpha`- and row-normalize it to `p̃`, and
return `ψ̃ₖ(x̃) = λₖᵗ Σⱼ p̃(x̃, xⱼ) Ψₖ(xⱼ) / (1 + (λₖ-1)ρ(x̃)²)`. The denominator is exact for
`M = I - diag(ρ⁻²)(I - Q)`. Berry & Harlim (2016) define no spatial out-of-sample
extension; this is the standard geometric-harmonics one.

!!! note
    `predict(model, X)` on the training data `X` differs from `predict(model)`. `fit` symmetrizes the kernel
    as `(K+Kᵀ)/2`, which halves one-directional k-NN edges, while a query row cannot be
    symmetrized. A training point also adds its own `exp(0) = 1` to its pilot density
    (BGH Eq. A5), which a new point does not.
"""
function predict(
        model::DiffusionMapModel{T, VariableBandwidth},
        X_new::AbstractMatrix{<:Real}
) where {T}
    _check_rows(model, X_new)
    (; t, n_neighbors, bandwidth) = model.method
    ϵ, α = T(bandwidth.epsilon), T(model.method.alpha)
    k0, d, beta = bandwidth.k0, T(bandwidth.d), T(bandwidth.beta)
    (; ρ0, ρ, ρ_mean, ϵ0) = model.pilot

    Xq = X_new isa AbstractMatrix{T} ? X_new : Matrix{T}(X_new)
    m_pts = size(Xq, 2)
    R = size(model, 2)
    k::Int = n_neighbors

    k_query = max(k0, k)
    idx_all, dist_all = knn(model.tree, Xq, k_query, true)

    Z = zeros(T, R, m_pts)
    k_vals = Vector{T}(undef, k)
    d2_buf = Vector{T}(undef, k_query)

    ρ0_floor = minimum(ρ0)
    n_train = length(ρ0)
    λᵗ = model.λ .^ t

    @inbounds for i in 1:m_pts
        nb_all = idx_all[i]
        d_all = dist_all[i]
        @simd for j in 1:k_query
            d2_buf[j] = T(d_all[j])^2
        end

        # A query at distance 0 is taken to be that training point and skips it, as `allknn` does.
        off = iszero(d2_buf[1]) ? 1 : 0
        s = zero(T)
        @simd for r_nb in (1 + off):(k0 - 1 + off)
            s += d2_buf[r_nb]
        end
        ρ0_new = sqrt(s / (k0 - 1))
        ρ0_new > zero(T) || (ρ0_new = ρ0_floor)    # the fit-time floor

        # No (2πϵ₀)^{-d/2} prefactor, matching `fit` and `ρ_mean`.
        q0_new = zero(T)
        for r_nb in 1:k
            j = nb_all[r_nb]
            dt_j = d2_buf[r_nb] / (ρ0_new * ρ0[j])
            q0_new += exp(-dt_j / (2 * ϵ0))
        end
        q0_new = _floor_eps(q0_new / (n_train * ρ0_new^d))

        ρ_new = _floor_eps(q0_new^beta / ρ_mean)

        for j in 1:k
            nb_j = nb_all[j]
            k_vals[j] = exp(-d2_buf[j] / (4 * ϵ * ρ_new * ρ[nb_j]))
        end

        q_main_new_α = _floor_eps((sum(k_vals) / (ρ_new^d))^α)

        ksum = zero(T)
        @simd for j in 1:k
            k_vals[j] /= (q_main_new_α * model.q_α[nb_all[j]])
            ksum += k_vals[j]
        end

        ksum = _floor_eps(ksum)
        @simd for j in 1:k
            k_vals[j] /= ksum
        end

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
    predict(model::DiffusionMapModel, x::AbstractVector) -> Vector{T}

Embed the single point `x`.
"""
function predict(model::DiffusionMapModel, x::AbstractVector{<:Real})
    vec(predict(model, reshape(x, :, 1)))
end
