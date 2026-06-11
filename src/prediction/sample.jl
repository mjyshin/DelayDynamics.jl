#=================================================#
#= FinitePredictor / BatchFinitePredictor stats  =#
#=================================================#
#
# Coerce Int selectors to unit ranges so length() and enumerate() work uniformly.
_idx(s::Int) = s:s
_idx(s::AbstractVector{<:Int}) = s


#================================#
#= FinitePredictor statistics    =#
#================================#
#
# All methods return a StateSpaceSet: length(j) points of dim length(i).
# The working matrix is allocated as length(j) × length(i) so
# StateSpaceSet(out) needs no transpose.

function Statistics.mean(
        fp::FinitePredictor{T, P, D, K};
        i::Union{Int, AbstractVector{<:Int}} = 1:D,
        j::Union{Int, AbstractVector{<:Int}} = 1:K,
    ) where {T, P, D, K}
    is, js = _idx(i), _idx(j)
    out = Matrix{T}(undef, length(js), length(is))
    @inbounds for (ii, iv) in enumerate(is), (jj, jv) in enumerate(js)
        out[jj, ii] = mean(fp.predictor.models[iv, jv](view(fp.xs, :, jv)))
    end
    return StateSpaceSet(out; warn = false)
end

function Statistics.var(
        fp::FinitePredictor{T, P, D, K};
        i::Union{Int, AbstractVector{<:Int}} = 1:D,
        j::Union{Int, AbstractVector{<:Int}} = 1:K,
    ) where {T, P, D, K}
    is, js = _idx(i), _idx(j)
    out = Matrix{T}(undef, length(js), length(is))
    @inbounds for (ii, iv) in enumerate(is), (jj, jv) in enumerate(js)
        out[jj, ii] = var(fp.predictor.models[iv, jv](view(fp.xs, :, jv)))
    end
    return StateSpaceSet(out; warn = false)
end

function Statistics.std(
        fp::FinitePredictor{T, P, D, K};
        i::Union{Int, AbstractVector{<:Int}} = 1:D,
        j::Union{Int, AbstractVector{<:Int}} = 1:K,
    ) where {T, P, D, K}
    is, js = _idx(i), _idx(j)
    out = Matrix{T}(undef, length(js), length(is))
    @inbounds for (ii, iv) in enumerate(is), (jj, jv) in enumerate(js)
        out[jj, ii] = sqrt(var(fp.predictor.models[iv, jv](view(fp.xs, :, jv))))
    end
    return StateSpaceSet(out; warn = false)
end

function StatsBase.mean_and_var(
        fp::FinitePredictor{T, P, D, K};
        i::Union{Int, AbstractVector{<:Int}} = 1:D,
        j::Union{Int, AbstractVector{<:Int}} = 1:K,
    ) where {T, P, D, K}
    is, js = _idx(i), _idx(j)
    μ_out = Matrix{T}(undef, length(js), length(is))
    σ²_out = Matrix{T}(undef, length(js), length(is))
    @inbounds for (ii, iv) in enumerate(is), (jj, jv) in enumerate(js)
        d = fp.predictor.models[iv, jv](view(fp.xs, :, jv))
        μ_out[jj, ii] = mean(d)
        σ²_out[jj, ii] = var(d)
    end
    return StateSpaceSet(μ_out; warn = false), StateSpaceSet(σ²_out; warn = false)
end

function StatsBase.mean_and_std(
        fp::FinitePredictor{T, P, D, K};
        i::Union{Int, AbstractVector{<:Int}} = 1:D,
        j::Union{Int, AbstractVector{<:Int}} = 1:K,
    ) where {T, P, D, K}
    is, js = _idx(i), _idx(j)
    μ_out = Matrix{T}(undef, length(js), length(is))
    σ_out = Matrix{T}(undef, length(js), length(is))
    @inbounds for (ii, iv) in enumerate(is), (jj, jv) in enumerate(js)
        d = fp.predictor.models[iv, jv](view(fp.xs, :, jv))
        μ_out[jj, ii] = mean(d)
        σ_out[jj, ii] = sqrt(max(var(d), zero(T)))
    end
    return StateSpaceSet(μ_out; warn = false), StateSpaceSet(σ_out; warn = false)
end

function Base.rand(
        rng::Random.AbstractRNG,
        fp::FinitePredictor{T, P, D, K};
        i::Union{Int, AbstractVector{<:Int}} = 1:D,
        j::Union{Int, AbstractVector{<:Int}} = 1:K,
    ) where {T, P, D, K}
    is, js = _idx(i), _idx(j)
    out = Matrix{T}(undef, length(js), length(is))
    @inbounds for (ii, iv) in enumerate(is), (jj, jv) in enumerate(js)
        out[jj, ii] = rand(rng, fp.predictor.models[iv, jv](view(fp.xs, :, jv)))
    end
    return StateSpaceSet(out; warn = false)
end
Base.rand(fp::FinitePredictor; kwargs...) = rand(Random.default_rng(), fp; kwargs...)


#====================================#
#= FinitePredictor Normal building  =#
#====================================#
#
# Returns a (length(i) × length(j)) matrix of marginal Normal distributions.
# Core building block for propagator/decoder stats — avoids duplicating GP eval.

"""
    Distributions.Normal(fp::FinitePredictor; i, j) -> Matrix{Normal{T}}

Return a `length(i) × length(j)` matrix of marginal `Normal` distributions, one
per (output-variable row, lag column) pair.
"""
function Distributions.Normal(
        fp::FinitePredictor{T, P, D, K};
        i::Union{Int, AbstractVector{<:Int}} = 1:D,
        j::Union{Int, AbstractVector{<:Int}} = 1:K,
    ) where {T, P, D, K}
    is, js = _idx(i), _idx(j)
    out = Matrix{Normal{T}}(undef, length(is), length(js))
    @inbounds for (ii, iv) in enumerate(is), (jj, jv) in enumerate(js)
        d = fp.predictor.models[iv, jv](view(fp.xs, :, jv))
        out[ii, jj] = Normal(mean(d), sqrt(max(var(d), zero(T))))
    end
    return out
end


#==========================================#
#= BatchFinitePredictor statistics        =#
#==========================================#
#
# All methods return a StateSpaceSet: N points of dim length(i).
# Working matrix is N × length(i) so StateSpaceSet(out) needs no transpose.

function Statistics.mean(
        bfp::BatchFinitePredictor{T, P, D};
        i::Union{Int, AbstractVector{<:Int}} = 1:D,
    ) where {T, P, D}
    is = _idx(i)
    N = size(bfp.xs, 2)
    out = Matrix{T}(undef, N, length(is))
    @inbounds for (ii, iv) in enumerate(is), n in 1:N
        out[n, ii] = mean(bfp.predictor.models[iv, 1](view(bfp.xs, :, n)))
    end
    return StateSpaceSet(out; warn = false)
end

function Statistics.var(
        bfp::BatchFinitePredictor{T, P, D};
        i::Union{Int, AbstractVector{<:Int}} = 1:D,
    ) where {T, P, D}
    is = _idx(i)
    N = size(bfp.xs, 2)
    out = Matrix{T}(undef, N, length(is))
    @inbounds for (ii, iv) in enumerate(is), n in 1:N
        out[n, ii] = var(bfp.predictor.models[iv, 1](view(bfp.xs, :, n)))
    end
    return StateSpaceSet(out; warn = false)
end

function Statistics.std(
        bfp::BatchFinitePredictor{T, P, D};
        i::Union{Int, AbstractVector{<:Int}} = 1:D,
    ) where {T, P, D}
    is = _idx(i)
    N = size(bfp.xs, 2)
    out = Matrix{T}(undef, N, length(is))
    @inbounds for (ii, iv) in enumerate(is), n in 1:N
        out[n, ii] = sqrt(var(bfp.predictor.models[iv, 1](view(bfp.xs, :, n))))
    end
    return StateSpaceSet(out; warn = false)
end

function StatsBase.mean_and_var(
        bfp::BatchFinitePredictor{T, P, D};
        i::Union{Int, AbstractVector{<:Int}} = 1:D,
    ) where {T, P, D}
    is = _idx(i)
    N = size(bfp.xs, 2)
    μ_out = Matrix{T}(undef, N, length(is))
    σ²_out = Matrix{T}(undef, N, length(is))
    @inbounds for (ii, iv) in enumerate(is), n in 1:N
        d = bfp.predictor.models[iv, 1](view(bfp.xs, :, n))
        μ_out[n, ii] = mean(d)
        σ²_out[n, ii] = var(d)
    end
    return StateSpaceSet(μ_out; warn = false), StateSpaceSet(σ²_out; warn = false)
end

function StatsBase.mean_and_std(
        bfp::BatchFinitePredictor{T, P, D};
        i::Union{Int, AbstractVector{<:Int}} = 1:D,
    ) where {T, P, D}
    is = _idx(i)
    N = size(bfp.xs, 2)
    μ_out = Matrix{T}(undef, N, length(is))
    σ_out = Matrix{T}(undef, N, length(is))
    @inbounds for (ii, iv) in enumerate(is), n in 1:N
        d = bfp.predictor.models[iv, 1](view(bfp.xs, :, n))
        μ_out[n, ii] = mean(d)
        σ_out[n, ii] = sqrt(max(var(d), zero(T)))
    end
    return StateSpaceSet(μ_out; warn = false), StateSpaceSet(σ_out; warn = false)
end

function Base.rand(
        rng::Random.AbstractRNG,
        bfp::BatchFinitePredictor{T, P, D};
        i::Union{Int, AbstractVector{<:Int}} = 1:D,
    ) where {T, P, D}
    is = _idx(i)
    N = size(bfp.xs, 2)
    out = Matrix{T}(undef, N, length(is))
    @inbounds for (ii, iv) in enumerate(is), n in 1:N
        out[n, ii] = rand(rng, bfp.predictor.models[iv, 1](view(bfp.xs, :, n)))
    end
    return StateSpaceSet(out; warn = false)
end
Base.rand(bfp::BatchFinitePredictor; kwargs...) = rand(Random.default_rng(), bfp; kwargs...)
