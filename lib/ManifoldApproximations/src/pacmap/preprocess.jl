## Preprocessing ##

"""
    _preprocess(X, apply_pca) -> (Xp, center, xmin, xmax, basis, proj)

Preprocess `X` (`D × n`) as the reference's `preprocess_X`. If `D > 100 && apply_pca`: center,
then reduce to `r = min(100, D, n)` dims (`proj` is `r × D`; `basis`, `xmin`, `xmax` unused).
Else: subtract the global min, divide by the global max, center (`basis` is the init PCA).
"""
function _preprocess(
        X::AbstractMatrix{T}, apply_pca::Bool, n_components::Int
) where {T <: AbstractFloat}
    D = size(X, 1)
    if D > 100 && apply_pca
        center = vec(mean(X; dims = 2))
        Xc = X .- center
        Xp, proj = _svd_reduce(Xc, min(100, D, size(Xc, 2)))
        return Xp, center, zero(T), zero(T), nothing, proj
    else
        xmin = minimum(X)
        X1 = X .- xmin
        xmax = maximum(X1)
        xmax > zero(T) || throw(ArgumentError(
            "X is constant (every entry equals $xmin) — PaCMAP has no meaningful embedding " *
            "for data with zero spread; dividing by xmax=0 would silently produce NaN"
        ))
        X2 = X1 ./ xmax
        center = vec(mean(X2; dims = 2))
        Xp = X2 .- center
        basis = _svd_reduce_basis(Xp, n_components)
        return Xp, center, xmin, xmax, basis, nothing
    end
end

# Exact SVD in place of sklearn's randomized `TruncatedSVD`. `MultivariateStats.PCA` cannot
# force exactly `r` components (`pratio=1` still truncates rank-deficient data).
function _svd_reduce(Xc::AbstractMatrix{T}, r::Int) where {T <: AbstractFloat}
    F = svd(Xc)
    U, S, V = F.U[:, 1:r], F.S[1:r], F.V[:, 1:r]
    _svd_flip!(U, V)
    return Diagonal(S) * V', Matrix(U')
end

# Component basis (`n_components × D`) for the D≤100 branch's PCA init.
function _svd_reduce_basis(Xp::AbstractMatrix{T}, n_components::Int) where {T <:
                                                                            AbstractFloat}
    F = svd(Xp)
    U, V = F.U[:, 1:n_components], F.V[:, 1:n_components]
    _svd_flip!(U, V)
    return Matrix(U')    # n_components × D
end

# sklearn `svd_flip(u, v, u_based_decision=False)`, in place.
function _svd_flip!(U::AbstractMatrix{T}, V::AbstractMatrix{T}) where {T <: AbstractFloat}
    for j in axes(U, 2)
        col = view(U, :, j)
        idx = argmax(i -> abs(col[i]), eachindex(col))
        if col[idx] < zero(T)
            U[:, j] .*= -one(T)
            V[:, j] .*= -one(T)
        end
    end
    return U, V
end
