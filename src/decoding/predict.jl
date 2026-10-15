## Decoder sampling ##
# Plain-decoder methods take `_PlainFiniteDecoder`, so a method missing for the transformed
# case is a `MethodError`, not a result in warped units.
const _PlainFiniteDecoder{T, P, D} = FiniteDecoder{T, P, D, <:Decoder}
const _TransformedFiniteDecoder{T, P, D} = FiniteDecoder{T, P, D, <:TransformedDecoder}

# _dec_finite_gp: evaluate one GP at a P×N matrix Z, giving a pinned finite GP.
# _dec_fgp_*: extract a D_gp×N Float matrix from it. _dec_fill!: scatter those rows into
# the right rows of the full D×N matrix. _dec_assemble_*: combine gp_independent + gp_correlated.

function _dec_pos(fd::FiniteDecoder, idxs::Union{Int, AbstractVector{<:Int}})
    vars_query = idxs isa Int ? [idxs] : collect(Int, idxs)
    vars_decoded = fd.decoder.vars_decoded
    vars_selected = intersect(vars_decoded, vars_query)
    return [findfirst(==(v), vars_decoded) for v in vars_selected]
end

function _dec_sss(M::AbstractMatrix{T}, idx) where {T}
    StateSpaceSet(Matrix{T}(M[idx, :]'); warn = false)    # N×D_sel
end

_dec_finite_gp(gp::MOGaussianProcess, Z::AbstractMatrix) = gp(Z)
_dec_finite_gp(gp::SOGaussianProcess, Z::AbstractMatrix) = gp(ColVecs(Z))

_dec_fgp_mean(fgp::FiniteMOGP) = mean(fgp)
_dec_fgp_mean(fgp) = reshape(mean(fgp), 1, :)
_dec_fgp_var(fgp::FiniteMOGP) = var(fgp)
# SO's diagonal `var(fgp)` formula can dip fractionally negative from roundoff (no
# Cholesky factorization to guard it, unlike the MO case in multi/predict.jl); floor it
# here so `sqrt` below never sees a negative.
function _dec_fgp_var(fgp)
    v = var(fgp)
    return reshape(max.(zero(eltype(v)), v), 1, :)
end
_dec_fgp_std(fgp::FiniteMOGP) = std(fgp)
_dec_fgp_std(fgp) = sqrt.(_dec_fgp_var(fgp))    # reuse the now-floored var; same 1×N shape
_dec_fgp_rand(rng, fgp::FiniteMOGP) = rand(rng, fgp)
_dec_fgp_rand(rng, fgp) = reshape(rand(rng, fgp), 1, :)

_dec_gp_mean(gp, Z) = _dec_fgp_mean(_dec_finite_gp(gp, Z))
_dec_gp_var(gp, Z) = _dec_fgp_var(_dec_finite_gp(gp, Z))
_dec_gp_std(gp, Z) = _dec_fgp_std(_dec_finite_gp(gp, Z))
# Each column drawn from its single-point distribution, independently across columns. Used
# for one query point, and inside a point table (Monte Carlo mean/var and batched stepping,
# which use only per-point distributions). Decoder inputs come from an earlier draw in the
# same step, so the requests are `dependent` (see `_point_dist_cached`).
function _dec_point_rand(rng, gp, Z)
    D = HeteroscedasticGPs.outdim(gp)
    return stack(eachcol(Z)) do z
        d = _point_dist_cached(gp, z; dependent = true)
        d === nothing ? zeros(eltype(gp), D) :
        (d isa Normal ? [rand(rng, d)] : rand(rng, d))
    end
end

_dec_pointwise(Z) = size(Z, 2) == 1 || _in_point_cache()

function _dec_gp_rand(rng, gp::MOGaussianProcess, Z)
    _dec_pointwise(Z) && return _dec_point_rand(rng, gp, Z)
    return _dec_fgp_rand(rng, _dec_finite_gp(gp, Z))
end
# SO jitter must be injected before `FiniteGP` construction (an already-built `fgp`'s
# noise diagonal can't be patched after the fact), so this retries here rather than in
# `_dec_fgp_rand` — same reasoning as `_indep_rand` (multi/predict.jl).
function _dec_gp_rand(rng, gp::SOGaussianProcess, Z)
    _dec_pointwise(Z) && return _dec_point_rand(rng, gp, Z)
    T = eltype(gp)
    max_jitter = T(HeteroscedasticGPs.default_sample_δmax)
    samp, δ_used = HeteroscedasticGPs._fit_with_jitter(zero(T), max_jitter) do δ_curr
        rand(rng, gp(ColVecs(Z), δ_curr))
    end
    δ_used > 0 && @debug "GP sample required jitter to avoid PosDefException" δ_used
    return reshape(samp, 1, :)
end

# m is untyped: its concrete type depends on MO/SO dispatch resolved at runtime.
function _dec_fill!(M::AbstractMatrix, vars_gp::Vector{Int}, vars_decoded::Vector{Int}, m)
    @inbounds for (j, v) in enumerate(vars_gp)
        M[searchsortedfirst(vars_decoded, v), :] .= view(m, j, :)
    end
end

function _dec_assemble_mean(fd::_PlainFiniteDecoder{T}) where {T}
    M = Matrix{T}(undef, outdim(fd), size(fd.Z, 2))
    if !isnothing(fd.decoder.gp_independent)
        _dec_fill!(M, fd.decoder.vars_independent, fd.decoder.vars_decoded,
            _dec_gp_mean(fd.decoder.gp_independent, fd.Z))
    end
    if !isnothing(fd.decoder.gp_correlated)
        _dec_fill!(M, fd.decoder.vars_correlated, fd.decoder.vars_decoded,
            _dec_gp_mean(fd.decoder.gp_correlated, fd.Z))
    end
    return M
end

function _dec_assemble_var(fd::_PlainFiniteDecoder{T}) where {T}
    M = Matrix{T}(undef, outdim(fd), size(fd.Z, 2))
    if !isnothing(fd.decoder.gp_independent)
        _dec_fill!(M, fd.decoder.vars_independent, fd.decoder.vars_decoded,
            _dec_gp_var(fd.decoder.gp_independent, fd.Z))
    end
    if !isnothing(fd.decoder.gp_correlated)
        _dec_fill!(M, fd.decoder.vars_correlated, fd.decoder.vars_decoded,
            _dec_gp_var(fd.decoder.gp_correlated, fd.Z))
    end
    return M
end

function _dec_assemble_std(fd::_PlainFiniteDecoder{T}) where {T}
    M = Matrix{T}(undef, outdim(fd), size(fd.Z, 2))
    if !isnothing(fd.decoder.gp_independent)
        _dec_fill!(M, fd.decoder.vars_independent, fd.decoder.vars_decoded,
            _dec_gp_std(fd.decoder.gp_independent, fd.Z))
    end
    if !isnothing(fd.decoder.gp_correlated)
        _dec_fill!(M, fd.decoder.vars_correlated, fd.decoder.vars_decoded,
            _dec_gp_std(fd.decoder.gp_correlated, fd.Z))
    end
    return M
end

function _dec_assemble_rand(rng, fd::_PlainFiniteDecoder{T}) where {T}
    M = Matrix{T}(undef, outdim(fd), size(fd.Z, 2))
    if !isnothing(fd.decoder.gp_independent)
        _dec_fill!(M, fd.decoder.vars_independent, fd.decoder.vars_decoded,
            _dec_gp_rand(rng, fd.decoder.gp_independent, fd.Z))
    end
    if !isnothing(fd.decoder.gp_correlated)
        _dec_fill!(M, fd.decoder.vars_correlated, fd.decoder.vars_decoded,
            _dec_gp_rand(rng, fd.decoder.gp_correlated, fd.Z))
    end
    return M
end

function _dec_assemble_mv(fd::_PlainFiniteDecoder{T}) where {T}
    D = outdim(fd)
    N = size(fd.Z, 2)
    M = Matrix{T}(undef, D, N)
    V = Matrix{T}(undef, D, N)
    if !isnothing(fd.decoder.gp_independent)
        fgp = _dec_finite_gp(fd.decoder.gp_independent, fd.Z)
        _dec_fill!(M, fd.decoder.vars_independent, fd.decoder.vars_decoded, _dec_fgp_mean(fgp))
        _dec_fill!(V, fd.decoder.vars_independent, fd.decoder.vars_decoded, _dec_fgp_var(fgp))
    end
    if !isnothing(fd.decoder.gp_correlated)
        fgp = _dec_finite_gp(fd.decoder.gp_correlated, fd.Z)
        _dec_fill!(M, fd.decoder.vars_correlated, fd.decoder.vars_decoded, _dec_fgp_mean(fgp))
        _dec_fill!(V, fd.decoder.vars_correlated, fd.decoder.vars_decoded, _dec_fgp_var(fgp))
    end
    return M, V
end

function _dec_assemble_ms(fd::_PlainFiniteDecoder{T}) where {T}
    D = outdim(fd)
    N = size(fd.Z, 2)
    M = Matrix{T}(undef, D, N)
    S = Matrix{T}(undef, D, N)
    if !isnothing(fd.decoder.gp_independent)
        fgp = _dec_finite_gp(fd.decoder.gp_independent, fd.Z)
        _dec_fill!(M, fd.decoder.vars_independent, fd.decoder.vars_decoded, _dec_fgp_mean(fgp))
        _dec_fill!(S, fd.decoder.vars_independent, fd.decoder.vars_decoded, _dec_fgp_std(fgp))
    end
    if !isnothing(fd.decoder.gp_correlated)
        fgp = _dec_finite_gp(fd.decoder.gp_correlated, fd.Z)
        _dec_fill!(M, fd.decoder.vars_correlated, fd.decoder.vars_decoded, _dec_fgp_mean(fgp))
        _dec_fill!(S, fd.decoder.vars_correlated, fd.decoder.vars_decoded, _dec_fgp_std(fgp))
    end
    return M, S
end

function Statistics.mean(fd::_PlainFiniteDecoder{T}; idxs = fd.decoder.vars_decoded) where {T}
    _dec_sss(_dec_assemble_mean(fd), _dec_pos(fd, idxs))
end

function Statistics.var(fd::_PlainFiniteDecoder{T}; idxs = fd.decoder.vars_decoded) where {T}
    _dec_sss(_dec_assemble_var(fd), _dec_pos(fd, idxs))
end

function Statistics.std(fd::_PlainFiniteDecoder{T}; idxs = fd.decoder.vars_decoded) where {T}
    _dec_sss(_dec_assemble_std(fd), _dec_pos(fd, idxs))
end

"""
    rand([rng,] fd::FiniteDecoder; idxs=fd.decoder.vars_decoded) -> StateSpaceSet

Sample from the posterior predictive distribution of `fd`.
"""
function Base.rand(rng::Random.AbstractRNG, fd::_PlainFiniteDecoder{T};
        idxs = fd.decoder.vars_decoded) where {T}
    _dec_sss(_dec_assemble_rand(rng, fd), _dec_pos(fd, idxs))
end
Base.rand(fd::_PlainFiniteDecoder; kwargs...) = rand(Random.default_rng(), fd; kwargs...)

function StatsBase.mean_and_var(fd::_PlainFiniteDecoder{T}; idxs = fd.decoder.vars_decoded) where {T}
    M, V = _dec_assemble_mv(fd)
    idx = _dec_pos(fd, idxs)
    return _dec_sss(M, idx), _dec_sss(V, idx)
end

function StatsBase.mean_and_std(fd::_PlainFiniteDecoder{T}; idxs = fd.decoder.vars_decoded) where {T}
    M, S = _dec_assemble_ms(fd)
    idx = _dec_pos(fd, idxs)
    return _dec_sss(M, idx), _dec_sss(S, idx)
end

## Transformed FiniteDecoder — u-space predictions inverted to raw y units ##
# `rand` inverts a single exact sample (deterministic, O(1)) — the only method the
# rollout machinery uses (src/dynamics/{dynsys,step}.jl). A warped Gaussian's mean/
# variance has no closed form, so `mean`/`var`/`std` come from Monte Carlo over that
# same `rand` path instead, off the rollout hot path.

# The same query points on the wrapped (u-space) decoder, without copying `Z`
function _inner_fd(fd::_TransformedFiniteDecoder{T, P, D}) where {T, P, D}
    inner = fd.decoder.decoder
    return FiniteDecoder{T, P, D, typeof(inner)}(inner, fd.Z)
end

function _dec_rand_mat(rng::Random.AbstractRNG, tfd::_TransformedFiniteDecoder, idx;
        warn::Bool = true)
    ζ = _dec_assemble_rand(rng, _inner_fd(tfd))[idx, :]
    return _inverse!(ζ, tfd.decoder.transform, tfd.decoder.vars_decoded[idx]; warn)
end

"""
    rand([rng,] tfd::FiniteDecoder{T,P,D,<:TransformedDecoder}; idxs=tfd.decoder.vars_decoded)

Sample from the posterior predictive distribution, in raw `y` units.
"""
function Base.rand(rng::Random.AbstractRNG, tfd::_TransformedFiniteDecoder; idxs = tfd.decoder.vars_decoded)
    idx = _dec_pos(tfd, idxs)
    return StateSpaceSet(Matrix{eltype(tfd)}(_dec_rand_mat(rng, tfd, idx)'); warn = false)
end
function Base.rand(tfd::_TransformedFiniteDecoder; kwargs...)
    rand(Random.default_rng(), tfd; kwargs...)
end

const _TRANSFORMED_MC_SAMPLES = 1_000

# Two-pass over stored draws: a one-pass `E[y²] - E[y]²` cancels catastrophically in
# Float32 when the variance is small relative to the mean.
function _dec_mc_mean_var(rng::Random.AbstractRNG, tfd::_TransformedFiniteDecoder, idx, n_samples::Int)
    S = _with_point_cache() do
        stack(_dec_rand_mat(rng, tfd, idx; warn = false) for _ in 1:n_samples)
    end
    n_out = count(isnan, S)
    n_out > 0 && _warn_outside_image(n_out)
    μ = dropdims(mean(S; dims = 3); dims = 3)
    return μ, dropdims(var(S; dims = 3, mean = μ, corrected = false); dims = 3)
end

"""
    mean_and_var(tfd::FiniteDecoder{T,P,D,<:TransformedDecoder}; idxs=tfd.decoder.vars_decoded, n_samples=1_000,
                 rng=Random.default_rng())

Monte Carlo mean/variance in raw `y` units. Increase `n_samples` for a
tighter estimate; pass `rng` for a reproducible draw.
"""
function StatsBase.mean_and_var(
        tfd::_TransformedFiniteDecoder; idxs = tfd.decoder.vars_decoded,
        n_samples::Int = _TRANSFORMED_MC_SAMPLES, rng::Random.AbstractRNG = Random.default_rng()
)
    idx = _dec_pos(tfd, idxs)
    μ, σ² = _dec_mc_mean_var(rng, tfd, idx, n_samples)
    T = eltype(tfd)
    return StateSpaceSet(Matrix{T}(μ'); warn = false),
    StateSpaceSet(Matrix{T}(σ²'); warn = false)
end

function StatsBase.mean_and_std(tfd::_TransformedFiniteDecoder; kwargs...)
    μ, σ² = mean_and_var(tfd; kwargs...)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end

Statistics.mean(tfd::_TransformedFiniteDecoder; kwargs...) = mean_and_var(tfd; kwargs...)[1]
Statistics.var(tfd::_TransformedFiniteDecoder; kwargs...) = mean_and_var(tfd; kwargs...)[2]
Statistics.std(tfd::_TransformedFiniteDecoder; kwargs...) = mean_and_std(tfd; kwargs...)[2]
