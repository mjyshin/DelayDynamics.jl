## Decoder sampling ##
const _PlainFiniteDecoder{T, P, D} = FiniteDecoder{T, P, D, <:Decoder}

# Every decoder GP is multi-output: `gp(ColVecs(Z))` pins it at the P×N points `Z`, and its
# statistics are D_gp×N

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

_dec_gp_mean(gp, Z) = mean(gp(ColVecs(Z)))
_dec_gp_var(gp, Z) = var(gp(ColVecs(Z)))
_dec_gp_std(gp, Z) = std(gp(ColVecs(Z)))
# One draw per column from its single-point distribution, `dependent` (`_point_dist_cached`)
function _dec_point_rand(rng, gp, Z)
    D = size(gp, 2)
    return stack(eachcol(Z)) do z
        d = _point_dist_cached(gp, z; dependent = true)
        d === nothing ? zeros(eltype(gp), D) : rand(rng, d)
    end
end

_dec_pointwise(Z) = size(Z, 2) == 1 || _in_point_cache()

function _dec_gp_rand(rng, gp, Z)
    _dec_pointwise(Z) && return _dec_point_rand(rng, gp, Z)
    return rand(rng, gp(ColVecs(Z)))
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
        fgp = gp(ColVecs(Z))
        (mean(fgp), var(fgp))
    end
end
function _dec_assemble_ms(fd)
    _dec_assemble(fd, 2) do gp, Z
        fgp = gp(ColVecs(Z))
        (mean(fgp), std(fgp))
    end
end

# An exact predictor: the mean is the value, and a draw uses no random numbers
const _ExactFiniteDecoder{T, P, D} = FiniteDecoder{
    T, P, D, <:Decoder{T, P, D, <:ExactPredictor}}

function _dec_assemble_mean(fd::_ExactFiniteDecoder)
    pr = fd.decoder.predictor
    return pr.A * fd.Z .+ pr.b
end
function _dec_assemble_var(fd::_ExactFiniteDecoder{T}) where {T}
    zeros(T, outdim(fd), size(fd.Z, 2))
end
_dec_assemble_std(fd::_ExactFiniteDecoder) = _dec_assemble_var(fd)
_dec_assemble_rand(rng, fd::_ExactFiniteDecoder) = _dec_assemble_mean(fd)
_dec_assemble_mv(fd::_ExactFiniteDecoder) = (_dec_assemble_mean(fd), _dec_assemble_var(fd))
_dec_assemble_ms(fd::_ExactFiniteDecoder) = _dec_assemble_mv(fd)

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
                       Normal.(mean(d), std(d))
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
