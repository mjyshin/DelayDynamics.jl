#=====================#
#= Decoder sampling  =#
#=====================#
#
# All stat methods on FiniteDecoder delegate to the backing BatchFinitePredictor,
# which already returns StateSpaceSet. The `vars` kwarg selects output variables
# by their global ambient data indices (stored in fd.vars). _dec_idx maps them
# to local indices 1..D before delegating to BatchFinitePredictor.

function _dec_idx(fd::FiniteDecoder, vars::Union{Int, AbstractVector{<:Int}})
    vars_v = vars isa Int ? [vars] : collect(Int, vars)
    sel    = intersect(fd.vars, vars_v)
    return [findfirst(==(v), fd.vars) for v ∈ sel]
end

Statistics.mean(fd::FiniteDecoder; vars=fd.vars)        = mean(fd.bfp; i=_dec_idx(fd, vars))
Statistics.var(fd::FiniteDecoder; vars=fd.vars)         = var(fd.bfp; i=_dec_idx(fd, vars))
Statistics.std(fd::FiniteDecoder; vars=fd.vars)         = std(fd.bfp; i=_dec_idx(fd, vars))
StatsBase.mean_and_var(fd::FiniteDecoder; vars=fd.vars) = mean_and_var(fd.bfp; i=_dec_idx(fd, vars))
StatsBase.mean_and_std(fd::FiniteDecoder; vars=fd.vars) = mean_and_std(fd.bfp; i=_dec_idx(fd, vars))

"""
    rand([rng,] fd::FiniteDecoder; vars=fd.vars) -> StateSpaceSet

Sample from the per-variable posterior predictive distributions of `fd`. `vars`
selects a subset of the decoded output variables by their global ambient data
indices (default: all of `fd.vars`). Returns an `N`-point `StateSpaceSet`
where `N` is the number of phase points in `fd`.
"""
Base.rand(rng::Random.AbstractRNG, fd::FiniteDecoder; vars=fd.vars) =
    rand(rng, fd.bfp; i=_dec_idx(fd, vars))
Base.rand(fd::FiniteDecoder; kwargs...) = rand(Random.default_rng(), fd; kwargs...)
