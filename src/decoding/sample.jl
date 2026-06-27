## Decoder sampling ##
#
# _dec_sss: select local output rows from a D×N matrix, transpose, wrap as StateSpaceSet.
# Two dispatch paths:
#   MIMO (G<:MIMOGaussianProcess): gp(X) → FiniteMIMOGP → mean/var return D×N Matrix
#   MISO (G<:MISOGaussianProcess, D=1): gp(ColVecs(X)) → AbstractGPs FiniteGP → mean/var return Vector

function _dec_idx(fd::FiniteDecoder, vars::Union{Int, AbstractVector{<:Int}})
    vars_v = vars isa Int ? [vars] : collect(Int, vars)
    sel = intersect(fd.vars, vars_v)
    return [findfirst(==(v), fd.vars) for v in sel]
end

function _dec_sss(M::AbstractMatrix{T}, idx) where {T}
    StateSpaceSet(Matrix{T}(M[idx, :]'); warn = false)    # N×D_sel
end


## MIMO stats (D > 1 typical; also covers D=1 MIMO GPs if they ever exist) ##

Statistics.mean(fd::FiniteDecoder{T, P, D, <:MIMOGaussianProcess{T, P, D}}; vars = fd.vars) where {T, P, D} =
    _dec_sss(mean(fd.gp(fd.X)), _dec_idx(fd, vars))

Statistics.var(fd::FiniteDecoder{T, P, D, <:MIMOGaussianProcess{T, P, D}}; vars = fd.vars) where {T, P, D} =
    _dec_sss(var(fd.gp(fd.X)), _dec_idx(fd, vars))

Statistics.std(fd::FiniteDecoder{T, P, D, <:MIMOGaussianProcess{T, P, D}}; vars = fd.vars) where {T, P, D} =
    _dec_sss(std(fd.gp(fd.X)), _dec_idx(fd, vars))

"""
    rand([rng,] fd::FiniteDecoder; vars=fd.vars) -> StateSpaceSet

Sample from the posterior predictive distribution of `fd`.
"""
Base.rand(rng::Random.AbstractRNG, fd::FiniteDecoder{T, P, D, <:MIMOGaussianProcess{T, P, D}}; vars = fd.vars) where {T, P, D} =
    _dec_sss(rand(rng, fd.gp(fd.X)), _dec_idx(fd, vars))
Base.rand(fd::FiniteDecoder{<:Any, <:Any, <:Any, <:MIMOGaussianProcess}; kwargs...) =
    rand(Random.default_rng(), fd; kwargs...)

function StatsBase.mean_and_var(fd::FiniteDecoder{T, P, D, <:MIMOGaussianProcess{T, P, D}}; vars = fd.vars) where {T, P, D}
    idx = _dec_idx(fd, vars)
    fgp = fd.gp(fd.X)
    return _dec_sss(mean(fgp), idx), _dec_sss(var(fgp), idx)
end

function StatsBase.mean_and_std(fd::FiniteDecoder{T, P, D, <:MIMOGaussianProcess{T, P, D}}; vars = fd.vars) where {T, P, D}
    idx = _dec_idx(fd, vars)
    fgp = fd.gp(fd.X)
    return _dec_sss(mean(fgp), idx), _dec_sss(std(fgp), idx)
end


## MISO stats (D=1; G<:MISOGaussianProcess) ##
#
# MISO GP callable: gp(ColVecs(X)) → AbstractGPs FiniteGP
# mean(FiniteGP) → Vector{T} (length N); var(FiniteGP) → Vector{T}; rand → Vector{T}
# Reshape to 1×N, then _dec_sss selects idx=[1] → N×1 StateSpaceSet

function Statistics.mean(fd::FiniteDecoder{T, P, 1, <:MISOGaussianProcess{T, P}}; vars = fd.vars) where {T, P}
    idx = _dec_idx(fd, vars)
    return _dec_sss(reshape(mean(fd.gp(ColVecs(fd.X))), 1, :), idx)
end

function Statistics.var(fd::FiniteDecoder{T, P, 1, <:MISOGaussianProcess{T, P}}; vars = fd.vars) where {T, P}
    idx = _dec_idx(fd, vars)
    return _dec_sss(reshape(var(fd.gp(ColVecs(fd.X))), 1, :), idx)
end

function Statistics.std(fd::FiniteDecoder{T, P, 1, <:MISOGaussianProcess{T, P}}; vars = fd.vars) where {T, P}
    idx = _dec_idx(fd, vars)
    return _dec_sss(reshape(sqrt.(var(fd.gp(ColVecs(fd.X)))), 1, :), idx)
end

function Base.rand(rng::Random.AbstractRNG, fd::FiniteDecoder{T, P, 1, <:MISOGaussianProcess{T, P}}; vars = fd.vars) where {T, P}
    idx = _dec_idx(fd, vars)
    return _dec_sss(reshape(rand(rng, fd.gp(ColVecs(fd.X))), 1, :), idx)
end
Base.rand(fd::FiniteDecoder{<:Any, <:Any, 1, <:MISOGaussianProcess}; kwargs...) =
    rand(Random.default_rng(), fd; kwargs...)

function StatsBase.mean_and_var(fd::FiniteDecoder{T, P, 1, <:MISOGaussianProcess{T, P}}; vars = fd.vars) where {T, P}
    idx = _dec_idx(fd, vars)
    fgp = fd.gp(ColVecs(fd.X))
    return _dec_sss(reshape(mean(fgp), 1, :), idx),
           _dec_sss(reshape(var(fgp), 1, :), idx)
end

function StatsBase.mean_and_std(fd::FiniteDecoder{T, P, 1, <:MISOGaussianProcess{T, P}}; vars = fd.vars) where {T, P}
    idx = _dec_idx(fd, vars)
    fgp = fd.gp(ColVecs(fd.X))
    return _dec_sss(reshape(mean(fgp), 1, :), idx),
           _dec_sss(reshape(sqrt.(var(fgp)), 1, :), idx)
end
