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
    predict(model::DiffusionMapModel, X_new) -> Matrix{T}

Embed the columns of `X_new` (`n_in × m`) as an `n_components × m` matrix by the Nyström
extension of `Pψ = λψ` (Coifman & Lafon 2006, §2.3). Each query is treated as a new point:
its kernel row against the `n_neighbors` nearest training points is `alpha`-normalized and
row-normalized to `p̃`.

- `FixedBandwidth`: `ψ̃ₖ(x̃) = λₖᵗ⁻¹ Σⱼ p̃(x̃, xⱼ) Ψₖ(xⱼ)`.
- `VariableBandwidth`: the pilot density and `ρ(x̃)` are recomputed for the query, and
  `ψ̃ₖ(x̃) = λₖᵗ Σⱼ p̃(x̃, xⱼ) Ψₖ(xⱼ) / (1 + (λₖ-1)ρ(x̃)²)`. The denominator is exact for
  `M = I - diag(ρ⁻²)(I - Q)`. Berry & Harlim (2016) define no spatial out-of-sample
  extension; this is the standard geometric-harmonics one.

!!! note
    For `VariableBandwidth`, `predict(model, X)` on the training data `X` differs from
    `predict(model)`. `fit` symmetrizes the kernel as `(K+Kᵀ)/2`, which halves
    one-directional k-NN edges, while a query row cannot be symmetrized. A training point
    also adds its own `exp(0) = 1` to its pilot density (BGH Eq. A5), which a new point
    does not.
"""
function predict(model::DiffusionMapModel{T}, X_new::AbstractMatrix{<:Real}) where {T}
    _check_rows(model, X_new)
    (; n_neighbors) = model.method
    α = T(model.method.alpha)
    c = _query_consts(model)

    Xq = X_new isa AbstractMatrix{T} ? X_new : Matrix{T}(X_new)
    m_pts = size(Xq, 2)
    R = size(model, 2)
    k::Int = n_neighbors

    idx, dist = knn(model.tree, Xq, c.k_query, true)
    Z = zeros(T, R, m_pts)
    k_vals = Vector{T}(undef, k)
    d2 = Vector{T}(undef, c.k_query)

    @inbounds for i in 1:m_pts
        nb = idx[i]
        dist_i = dist[i]
        @simd for j in eachindex(d2)
            d2[j] = T(dist_i[j])^2
        end

        q, ρ2 = _query_row!(k_vals, model, c, nb, d2)
        q_α = _floor_eps(q^α)

        ksum = zero(T)
        @simd for j in 1:k
            k_vals[j] /= (q_α * model.q_α[nb[j]])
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
            Z[r_out, i] = _nystrom(model, c.λpow[r_out], model.λ[r_out], acc, ρ2)
        end
    end
    return Z
end

# Constants of a query row: the neighbors it reads and the eigenvalue powers.
function _query_consts(model::DiffusionMapModel{T, FixedBandwidth}) where {T}
    (; t, n_neighbors, bandwidth) = model.method
    return (;
        k_query = Int(n_neighbors), ϵ = T(bandwidth.epsilon), λpow = model.λ .^ (t - 1))
end
function _query_consts(model::DiffusionMapModel{T, VariableBandwidth}) where {T}
    (; t, n_neighbors, bandwidth) = model.method
    (; ρ0, ρ, ρ_mean, ϵ0) = model.pilot
    return (; k_query = max(bandwidth.k0, n_neighbors), bandwidth.k0,
        ϵ = T(bandwidth.epsilon), d = T(bandwidth.d), beta = T(bandwidth.beta),
        ρ0, ρ, ρ_mean, ϵ0, ρ0_floor = minimum(ρ0), n_train = length(ρ0),
        λpow = model.λ .^ t)
end

# Fill `k_vals` with the query's kernel row from the squared neighbor distances `d2`;
# return its density (before `alpha`) and `ρ(x̃)²`.
function _query_row!(k_vals::Vector{T}, ::DiffusionMapModel{T, FixedBandwidth}, c, nb,
        d2) where {T}
    @inbounds @simd for j in eachindex(k_vals)
        k_vals[j] = exp(-d2[j] / c.ϵ)
    end
    return sum(k_vals), one(T)
end
function _query_row!(k_vals::Vector{T}, ::DiffusionMapModel{T, VariableBandwidth}, c, nb,
        d2) where {T}
    (; k0, ϵ, d, beta, ρ0, ρ, ρ_mean, ϵ0, ρ0_floor, n_train) = c
    k = length(k_vals)

    # A query at distance 0 is taken to be that training point and skips it, as `allknn` does.
    @inbounds begin
        off = iszero(d2[1]) ? 1 : 0
        s = zero(T)
        for r_nb in (1 + off):(k0 - 1 + off)    # in order, as `fit`
            s += d2[r_nb]
        end
        ρ0_new = sqrt(s / (k0 - 1))
        ρ0_new > zero(T) || (ρ0_new = ρ0_floor)    # the fit-time floor

        # No (2πϵ₀)^{-d/2} prefactor, matching `fit` and `ρ_mean`.
        q0_new = zero(T)
        for r_nb in 1:k
            dt_j = d2[r_nb] / (ρ0_new * ρ0[nb[r_nb]])
            q0_new += exp(-dt_j / (2 * ϵ0))
        end
        q0_new = _floor_eps(q0_new / (n_train * ρ0_new^d))

        ρ_new = _floor_eps(q0_new^beta / ρ_mean)

        for j in 1:k
            k_vals[j] = exp(-d2[j] / (4 * ϵ * ρ_new * ρ[nb[j]]))
        end
    end
    return sum(k_vals) / (ρ_new^d), ρ_new^2
end

# The Nyström factor. Fixed has `ρ ≡ 1`, so its denominator is `λ`, folded into
# `λpow = λᵗ⁻¹`; its method does not read `λ` or `ρ2`.
_nystrom(::DiffusionMapModel{T, FixedBandwidth}, λpow, λ, acc, ρ2) where {T} = λpow * acc
function _nystrom(::DiffusionMapModel{T, VariableBandwidth}, λpow, λ, acc, ρ2) where {T}
    λpow * acc / (one(T) + (λ - one(T)) * ρ2)
end

"""
    predict(model::DiffusionMapModel, x::AbstractVector) -> Vector{T}

Embed the single point `x`.
"""
function predict(model::DiffusionMapModel, x::AbstractVector{<:Real})
    vec(predict(model, reshape(x, :, 1)))
end
