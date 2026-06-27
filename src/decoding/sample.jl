## Decoder sampling ##
#
# All stat methods on FiniteDecoder evaluate gp(X) (D×N Matrix) then:
#   1. Select the local output rows for the requested vars
#   2. Transpose to N×D_sel and wrap in StateSpaceSet

function _dec_idx(fd::FiniteDecoder, vars::Union{Int, AbstractVector{<:Int}})
    vars_v = vars isa Int ? [vars] : collect(Int, vars)
    sel = intersect(fd.vars, vars_v)
    return [findfirst(==(v), fd.vars) for v in sel]
end

function _dec_sss(M::AbstractMatrix{T}, idx) where {T}
    StateSpaceSet(Matrix{T}(M[idx, :]'); warn = false)    # N×D_sel
end

Statistics.mean(fd::FiniteDecoder; vars = fd.vars) =
    _dec_sss(mean(fd.gp(fd.X)), _dec_idx(fd, vars))

Statistics.var(fd::FiniteDecoder; vars = fd.vars) =
    _dec_sss(var(fd.gp(fd.X)), _dec_idx(fd, vars))

Statistics.std(fd::FiniteDecoder; vars = fd.vars) =
    _dec_sss(std(fd.gp(fd.X)), _dec_idx(fd, vars))

"""
    rand([rng,] fd::FiniteDecoder; vars=fd.vars) -> StateSpaceSet

Sample from the posterior predictive distribution of `fd`. Returns an
`N`-point `StateSpaceSet` (N = number of phase points in `fd`).
"""
Base.rand(rng::Random.AbstractRNG, fd::FiniteDecoder; vars = fd.vars) =
    _dec_sss(rand(rng, fd.gp(fd.X)), _dec_idx(fd, vars))
Base.rand(fd::FiniteDecoder; kwargs...) = rand(Random.default_rng(), fd; kwargs...)

function StatsBase.mean_and_var(fd::FiniteDecoder; vars = fd.vars)
    idx = _dec_idx(fd, vars)
    fgp = fd.gp(fd.X)
    return _dec_sss(mean(fgp), idx), _dec_sss(var(fgp), idx)
end

function StatsBase.mean_and_std(fd::FiniteDecoder; vars = fd.vars)
    idx = _dec_idx(fd, vars)
    fgp = fd.gp(fd.X)
    return _dec_sss(mean(fgp), idx), _dec_sss(std(fgp), idx)
end
