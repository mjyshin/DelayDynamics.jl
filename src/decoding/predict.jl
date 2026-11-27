## Decoder sampling ##
# Plain-decoder methods take `_PlainFiniteDecoder`, so a method missing for the transformed
# case is a `MethodError`, not a result in warped units.
const _PlainFiniteDecoder{T, P, D} = FiniteDecoder{T, P, D, <:Decoder}
const _TransformedFiniteDecoder{T, P, D} = FiniteDecoder{T, P, D, <:TransformedDecoder}

# `_dec_finite_gp` pins one GP at the P×N points `Z`; `_dec_fgp_*` read D_gp×N statistics

# Positions of the requested rows `idxs` among the decoded rows
function _dec_pos(fd::FiniteDecoder, idxs::Union{Int, AbstractVector{<:Int}})
    predicted = idxs_predicted(fd.decoder)
    query = idxs isa Int ? [idxs] : collect(Int, idxs)
    missed = setdiff(query, predicted)
    isempty(missed) || throw(ArgumentError(
        "data row(s) $missed are not decoded by this decoder (it decodes $predicted)"))
    return [searchsortedfirst(predicted, v) for v in query]
end

function _dec_sss(M::AbstractMatrix{T}, idx) where {T}
    StateSpaceSet(Matrix{T}(M[idx, :]'); warn = false)    # N×D_sel
end

_dec_finite_gp(gp::_MultiOutputGP, Z::AbstractMatrix) = gp(Z)
_dec_finite_gp(gp::_SingleOutputGP, Z::AbstractMatrix) = gp(ColVecs(Z))

_dec_fgp_mean(fgp::FiniteMOGP) = mean(fgp)
_dec_fgp_mean(fgp) = reshape(mean(fgp), 1, :)
_dec_fgp_var(fgp::FiniteMOGP) = var(fgp)
# SO `var(fgp)` can dip below zero from roundoff; floor it before `sqrt`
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
# One draw per column from its single-point distribution, `dependent` (`_point_dist_cached`)
function _dec_point_rand(rng, gp, Z)
    D = HeteroscedasticGPs.outdim(gp)
    return stack(eachcol(Z)) do z
        d = _point_dist_cached(gp, z; dependent = true)
        d === nothing ? zeros(eltype(gp), D) :
        (d isa Normal ? [rand(rng, d)] : rand(rng, d))
    end
end

_dec_pointwise(Z) = size(Z, 2) == 1 || _in_point_cache()

function _dec_gp_rand(rng, gp::_MultiOutputGP, Z)
    _dec_pointwise(Z) && return _dec_point_rand(rng, gp, Z)
    return _dec_fgp_rand(rng, _dec_finite_gp(gp, Z))
end
# SO jitter goes in before `FiniteGP` construction, as in `_indep_rand` (multi/predict.jl)
function _dec_gp_rand(rng, gp::_SingleOutputGP, Z)
    _dec_pointwise(Z) && return _dec_point_rand(rng, gp, Z)
    T = eltype(gp)
    max_jitter = T(HeteroscedasticGPs.default_sample_δmax)
    samp, δ_used = HeteroscedasticGPs._fit_with_jitter(zero(T), max_jitter) do δ_curr
        rand(rng, gp(ColVecs(Z), δ_curr))
    end
    δ_used > 0 && @debug "GP sample required jitter to avoid PosDefException" δ_used
    return reshape(samp, 1, :)
end

# Call `f(gp, pos)` for each GP group of the decoder's one-lag predictor
function _each_group(f, pr::Predictor)
    isnothing(pr.gps_independent) || f(only(pr.gps_independent), pr.pos_independent)
    isnothing(pr.gps_correlated) || f(only(pr.gps_correlated), pr.pos_correlated)
    return nothing
end

# The D×N matrices `stats(gp, Z)` returns, one per statistic, assembled over the GP groups
function _dec_assemble(stats, fd::_PlainFiniteDecoder{T}, n::Int) where {T}
    Ms = ntuple(_ -> Matrix{T}(undef, outdim(fd), size(fd.Z, 2)), n)
    _each_group(fd.decoder.predictor) do gp, pos
        for (M, m) in zip(Ms, stats(gp, fd.Z))
            M[pos, :] .= m
        end
    end
    return Ms
end

_dec_assemble_mean(fd) = only(_dec_assemble((gp, Z) -> (_dec_gp_mean(gp, Z),), fd, 1))
_dec_assemble_var(fd) = only(_dec_assemble((gp, Z) -> (_dec_gp_var(gp, Z),), fd, 1))
_dec_assemble_std(fd) = only(_dec_assemble((gp, Z) -> (_dec_gp_std(gp, Z),), fd, 1))
function _dec_assemble_rand(rng, fd)
    only(_dec_assemble((gp, Z) -> (_dec_gp_rand(rng, gp, Z),), fd, 1))
end
function _dec_assemble_mv(fd)
    _dec_assemble(fd, 2) do gp, Z
        fgp = _dec_finite_gp(gp, Z)
        (_dec_fgp_mean(fgp), _dec_fgp_var(fgp))
    end
end
function _dec_assemble_ms(fd)
    _dec_assemble(fd, 2) do gp, Z
        fgp = _dec_finite_gp(gp, Z)
        (_dec_fgp_mean(fgp), _dec_fgp_std(fgp))
    end
end

function Statistics.mean(fd::_PlainFiniteDecoder{T}; idxs = idxs_predicted(fd.decoder)) where {T}
    _dec_sss(_dec_assemble_mean(fd), _dec_pos(fd, idxs))
end

function Statistics.var(fd::_PlainFiniteDecoder{T}; idxs = idxs_predicted(fd.decoder)) where {T}
    _dec_sss(_dec_assemble_var(fd), _dec_pos(fd, idxs))
end

function Statistics.std(fd::_PlainFiniteDecoder{T}; idxs = idxs_predicted(fd.decoder)) where {T}
    _dec_sss(_dec_assemble_std(fd), _dec_pos(fd, idxs))
end

"""
    rand([rng,] fd::FiniteDecoder; idxs=idxs_predicted(fd.decoder)) -> StateSpaceSet

Sample from the posterior predictive distribution of `fd`.
"""
function Base.rand(rng::Random.AbstractRNG, fd::_PlainFiniteDecoder{T};
        idxs = idxs_predicted(fd.decoder)) where {T}
    _dec_sss(_dec_assemble_rand(rng, fd), _dec_pos(fd, idxs))
end
Base.rand(fd::_PlainFiniteDecoder; kwargs...) = rand(Random.default_rng(), fd; kwargs...)

# The predictive at the one query point, as decoded rows × 1; its input is the propagator's
# draw, so it is a dependent request (see `_point_dist_cached`)
function _predictive_normals(fd::_PlainFiniteDecoder{T}) where {T}
    out = Matrix{Normal{T}}(undef, outdim(fd), 1)
    z = view(fd.Z, :, 1)
    _each_group(fd.decoder.predictor) do gp, pos
        d = _point_dist_cached(gp, z; dependent = true)
        out[pos, 1] .= d === nothing ? fill(Normal(zero(T), one(T)), length(pos)) :
                       d isa Normal ? [d] : HeteroscedasticGPs._point_marginals(d)
    end
    return out
end

# One draw at a single query point as a `Vector{T}` (the rollout step's form, see the
# propagator's `_rand_point`)
function _rand_point(rng::Random.AbstractRNG, fd::_PlainFiniteDecoder{T};
        idxs = idxs_predicted(fd.decoder)) where {T}
    M = _dec_assemble_rand(rng, fd)
    size(M, 2) == 1 || throw(ArgumentError("_rand_point takes one query point"))
    return Vector{T}(view(M, _dec_pos(fd, idxs), 1))
end

function StatsBase.mean_and_var(fd::_PlainFiniteDecoder{T}; idxs = idxs_predicted(fd.decoder)) where {T}
    M, V = _dec_assemble_mv(fd)
    idx = _dec_pos(fd, idxs)
    return _dec_sss(M, idx), _dec_sss(V, idx)
end

function StatsBase.mean_and_std(fd::_PlainFiniteDecoder{T}; idxs = idxs_predicted(fd.decoder)) where {T}
    M, S = _dec_assemble_ms(fd)
    idx = _dec_pos(fd, idxs)
    return _dec_sss(M, idx), _dec_sss(S, idx)
end

## Transformed FiniteDecoder — u-space predictions inverted to raw y units ##
# `rand` inverts one exact sample; a warped Gaussian's moments have no closed form, so
# `mean`/`var`/`std` are Monte Carlo over that `rand`.

# The same query points on the wrapped (u-space) decoder, without copying `Z`
function _inner_fd(fd::_TransformedFiniteDecoder{T, P, D}) where {T, P, D}
    inner = fd.decoder.decoder
    return FiniteDecoder{T, P, D, typeof(inner)}(inner, fd.Z)
end

function _dec_rand_mat(rng::Random.AbstractRNG, tfd::_TransformedFiniteDecoder, idx;
        warn::Bool = true)
    ζ = _dec_assemble_rand(rng, _inner_fd(tfd))[idx, :]
    return _inverse!(ζ, tfd.decoder.transform, idxs_predicted(tfd.decoder)[idx]; warn)
end

"""
    rand([rng,] tfd::FiniteDecoder{T,P,D,<:TransformedDecoder}; idxs=idxs_predicted(tfd.decoder))

Sample from the posterior predictive distribution, in raw `y` units.
"""
function Base.rand(rng::Random.AbstractRNG, tfd::_TransformedFiniteDecoder; idxs = idxs_predicted(tfd.decoder))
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
    mean_and_var(tfd::FiniteDecoder{T,P,D,<:TransformedDecoder}; idxs=idxs_predicted(tfd.decoder), n_samples=1_000,
                 rng=Random.default_rng())

Monte Carlo mean/variance in raw `y` units. Increase `n_samples` for a
tighter estimate; pass `rng` for a reproducible draw.
"""
function StatsBase.mean_and_var(
        tfd::_TransformedFiniteDecoder; idxs = idxs_predicted(tfd.decoder),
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
