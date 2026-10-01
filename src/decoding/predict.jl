## Decoder sampling ##
# _dec_finite_gp: evaluate one GP at a P×N matrix X, giving a pinned finite GP.
# _dec_fgp_*: extract a D_gp×N Float matrix from it. _dec_fill!: scatter those rows into
# the right rows of the full D×N matrix. _dec_assemble_*: combine gp_indep + gp_corr.

function _dec_idx(fd::FiniteDecoder, vars::Union{Int, AbstractVector{<:Int}})
    vars_v = vars isa Int ? [vars] : collect(Int, vars)
    sel = intersect(fd.vars, vars_v)
    return [findfirst(==(v), fd.vars) for v in sel]
end

function _dec_sss(M::AbstractMatrix{T}, idx) where {T}
    StateSpaceSet(Matrix{T}(M[idx, :]'); warn = false)    # N×D_sel
end

_dec_finite_gp(gp::MOGaussianProcess, X::AbstractMatrix) = gp(X)
_dec_finite_gp(gp::SOGaussianProcess, X::AbstractMatrix) = gp(ColVecs(X))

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

_dec_gp_mean(gp, X) = _dec_fgp_mean(_dec_finite_gp(gp, X))
_dec_gp_var(gp, X) = _dec_fgp_var(_dec_finite_gp(gp, X))
_dec_gp_std(gp, X) = _dec_fgp_std(_dec_finite_gp(gp, X))
# Each column drawn from its single-point distribution, independently across columns. Used
# for one query point, and inside a point table (Monte Carlo mean/var and batched stepping,
# which use only per-point distributions). Decoder inputs come from an earlier draw in the
# same step, so the requests are `dependent` (see `_point_dist_cached`).
function _dec_point_rand(rng, gp, X)
    D = HeteroscedasticGPs.outdim(gp)
    return stack(eachcol(X)) do x
        d = _point_dist_cached(gp, x; dependent = true)
        d === nothing ? zeros(eltype(gp), D) :
        (d isa Normal ? [rand(rng, d)] : rand(rng, d))
    end
end

_dec_pointwise(X) = size(X, 2) == 1 || _in_point_cache()

function _dec_gp_rand(rng, gp::MOGaussianProcess, X)
    _dec_pointwise(X) && return _dec_point_rand(rng, gp, X)
    return _dec_fgp_rand(rng, _dec_finite_gp(gp, X))
end
# SO jitter must be injected before `FiniteGP` construction (an already-built `fgp`'s
# noise diagonal can't be patched after the fact), so this retries here rather than in
# `_dec_fgp_rand` — same reasoning as `_indep_rand` (multi/predict.jl).
function _dec_gp_rand(rng, gp::SOGaussianProcess, X)
    _dec_pointwise(X) && return _dec_point_rand(rng, gp, X)
    T = eltype(gp)
    δ_max = T(HeteroscedasticGPs.default_sample_δmax)
    samp, δ_used = HeteroscedasticGPs._fit_with_jitter(zero(T), δ_max) do δ_curr
        rand(rng, gp(ColVecs(X), δ_curr))
    end
    δ_used > 0 && @debug "GP sample required jitter to avoid PosDefException" δ_used
    return reshape(samp, 1, :)
end

# m is untyped: its concrete type depends on MO/SO dispatch resolved at runtime.
function _dec_fill!(M::AbstractMatrix, gp_vars::Vector{Int}, all_vars::Vector{Int}, m)
    @inbounds for (j, v) in enumerate(gp_vars)
        M[searchsortedfirst(all_vars, v), :] .= view(m, j, :)
    end
end

function _dec_assemble_mean(fd::FiniteDecoder{T}) where {T}
    M = Matrix{T}(undef, outdim(fd), size(fd.X, 2))
    if !isnothing(fd.gp_indep)
        _dec_fill!(M, fd.vars_indep, fd.vars, _dec_gp_mean(fd.gp_indep, fd.X))
    end
    if !isnothing(fd.gp_corr)
        _dec_fill!(M, fd.vars_corr, fd.vars, _dec_gp_mean(fd.gp_corr, fd.X))
    end
    return M
end

function _dec_assemble_var(fd::FiniteDecoder{T}) where {T}
    M = Matrix{T}(undef, outdim(fd), size(fd.X, 2))
    if !isnothing(fd.gp_indep)
        _dec_fill!(M, fd.vars_indep, fd.vars, _dec_gp_var(fd.gp_indep, fd.X))
    end
    if !isnothing(fd.gp_corr)
        _dec_fill!(M, fd.vars_corr, fd.vars, _dec_gp_var(fd.gp_corr, fd.X))
    end
    return M
end

function _dec_assemble_std(fd::FiniteDecoder{T}) where {T}
    M = Matrix{T}(undef, outdim(fd), size(fd.X, 2))
    if !isnothing(fd.gp_indep)
        _dec_fill!(M, fd.vars_indep, fd.vars, _dec_gp_std(fd.gp_indep, fd.X))
    end
    if !isnothing(fd.gp_corr)
        _dec_fill!(M, fd.vars_corr, fd.vars, _dec_gp_std(fd.gp_corr, fd.X))
    end
    return M
end

function _dec_assemble_rand(rng, fd::FiniteDecoder{T}) where {T}
    M = Matrix{T}(undef, outdim(fd), size(fd.X, 2))
    if !isnothing(fd.gp_indep)
        _dec_fill!(M, fd.vars_indep, fd.vars, _dec_gp_rand(rng, fd.gp_indep, fd.X))
    end
    if !isnothing(fd.gp_corr)
        _dec_fill!(M, fd.vars_corr, fd.vars, _dec_gp_rand(rng, fd.gp_corr, fd.X))
    end
    return M
end

function _dec_assemble_mv(fd::FiniteDecoder{T}) where {T}
    D = outdim(fd)
    N = size(fd.X, 2)
    M = Matrix{T}(undef, D, N)
    V = Matrix{T}(undef, D, N)
    if !isnothing(fd.gp_indep)
        fgp = _dec_finite_gp(fd.gp_indep, fd.X)
        _dec_fill!(M, fd.vars_indep, fd.vars, _dec_fgp_mean(fgp))
        _dec_fill!(V, fd.vars_indep, fd.vars, _dec_fgp_var(fgp))
    end
    if !isnothing(fd.gp_corr)
        fgp = _dec_finite_gp(fd.gp_corr, fd.X)
        _dec_fill!(M, fd.vars_corr, fd.vars, _dec_fgp_mean(fgp))
        _dec_fill!(V, fd.vars_corr, fd.vars, _dec_fgp_var(fgp))
    end
    return M, V
end

function _dec_assemble_ms(fd::FiniteDecoder{T}) where {T}
    D = outdim(fd)
    N = size(fd.X, 2)
    M = Matrix{T}(undef, D, N)
    S = Matrix{T}(undef, D, N)
    if !isnothing(fd.gp_indep)
        fgp = _dec_finite_gp(fd.gp_indep, fd.X)
        _dec_fill!(M, fd.vars_indep, fd.vars, _dec_fgp_mean(fgp))
        _dec_fill!(S, fd.vars_indep, fd.vars, _dec_fgp_std(fgp))
    end
    if !isnothing(fd.gp_corr)
        fgp = _dec_finite_gp(fd.gp_corr, fd.X)
        _dec_fill!(M, fd.vars_corr, fd.vars, _dec_fgp_mean(fgp))
        _dec_fill!(S, fd.vars_corr, fd.vars, _dec_fgp_std(fgp))
    end
    return M, S
end

function Statistics.mean(fd::FiniteDecoder{T}; vars = fd.vars) where {T}
    _dec_sss(_dec_assemble_mean(fd), _dec_idx(fd, vars))
end

function Statistics.var(fd::FiniteDecoder{T}; vars = fd.vars) where {T}
    _dec_sss(_dec_assemble_var(fd), _dec_idx(fd, vars))
end

function Statistics.std(fd::FiniteDecoder{T}; vars = fd.vars) where {T}
    _dec_sss(_dec_assemble_std(fd), _dec_idx(fd, vars))
end

"""
    rand([rng,] fd::FiniteDecoder; vars=fd.vars) -> StateSpaceSet

Sample from the posterior predictive distribution of `fd`.
"""
function Base.rand(rng::Random.AbstractRNG, fd::FiniteDecoder{T}; vars = fd.vars) where {T}
    _dec_sss(_dec_assemble_rand(rng, fd), _dec_idx(fd, vars))
end
Base.rand(fd::FiniteDecoder; kwargs...) = rand(Random.default_rng(), fd; kwargs...)

function StatsBase.mean_and_var(fd::FiniteDecoder{T}; vars = fd.vars) where {T}
    M, V = _dec_assemble_mv(fd)
    idx = _dec_idx(fd, vars)
    return _dec_sss(M, idx), _dec_sss(V, idx)
end

function StatsBase.mean_and_std(fd::FiniteDecoder{T}; vars = fd.vars) where {T}
    M, S = _dec_assemble_ms(fd)
    idx = _dec_idx(fd, vars)
    return _dec_sss(M, idx), _dec_sss(S, idx)
end

## TransformedFiniteDecoder — ζ-space predictions inverted to native y units ##
# `rand` inverts a single exact sample (deterministic, O(1)) — the only method the
# rollout machinery uses (src/dynamics/{dynsys,step}.jl). A warped Gaussian's mean/
# variance has no closed form, so `mean`/`var`/`std` come from Monte Carlo over that
# same `rand` path instead, off the rollout hot path.

function _dec_rand_mat(rng::Random.AbstractRNG, tfd::TransformedFiniteDecoder, idx)
    ζ = _dec_assemble_rand(rng, tfd.fd)[idx, :]
    return _inverse_sample(tfd.std, ζ, idx)
end

"""
    rand([rng,] tfd::TransformedFiniteDecoder; vars=tfd.vars) -> StateSpaceSet

Sample from the posterior predictive distribution, in native `y` units.
"""
function Base.rand(rng::Random.AbstractRNG, tfd::TransformedFiniteDecoder; vars = tfd.vars)
    idx = _dec_idx(tfd.fd, vars)
    return StateSpaceSet(Matrix{eltype(tfd)}(_dec_rand_mat(rng, tfd, idx)'); warn = false)
end
function Base.rand(tfd::TransformedFiniteDecoder; kwargs...)
    rand(Random.default_rng(), tfd; kwargs...)
end

const _TRANSFORMED_MC_SAMPLES = 1_000

function _dec_mc_mean_var(rng::Random.AbstractRNG, tfd::TransformedFiniteDecoder, idx, n_samples::Int)
    T = eltype(tfd)
    s1 = zeros(T, length(idx), size(tfd.X, 2))
    s2 = zeros(T, length(idx), size(tfd.X, 2))
    _with_point_cache() do
        for _ in 1:n_samples
            M = _dec_rand_mat(rng, tfd, idx)
            s1 .+= M
            s2 .+= M .^ 2
        end
    end
    μ = s1 ./ n_samples
    return μ, s2 ./ n_samples .- μ .^ 2
end

"""
    mean_and_var(tfd::TransformedFiniteDecoder; vars=tfd.vars, n_samples=1_000,
                 rng=Random.default_rng())

Monte Carlo mean/variance in native `y` units. Increase `n_samples` for a
tighter estimate; pass `rng` for a reproducible draw.
"""
function StatsBase.mean_and_var(
        tfd::TransformedFiniteDecoder; vars = tfd.vars,
        n_samples::Int = _TRANSFORMED_MC_SAMPLES, rng::Random.AbstractRNG = Random.default_rng()
)
    idx = _dec_idx(tfd.fd, vars)
    μ, σ² = _dec_mc_mean_var(rng, tfd, idx, n_samples)
    T = eltype(tfd)
    return StateSpaceSet(Matrix{T}(μ'); warn = false),
    StateSpaceSet(Matrix{T}(σ²'); warn = false)
end

function StatsBase.mean_and_std(tfd::TransformedFiniteDecoder; kwargs...)
    μ, σ² = mean_and_var(tfd; kwargs...)
    return μ, StateSpaceSet(sqrt.(Matrix(σ²)); warn = false)
end

Statistics.mean(tfd::TransformedFiniteDecoder; kwargs...) = mean_and_var(tfd; kwargs...)[1]
Statistics.var(tfd::TransformedFiniteDecoder; kwargs...) = mean_and_var(tfd; kwargs...)[2]
Statistics.std(tfd::TransformedFiniteDecoder; kwargs...) = mean_and_std(tfd; kwargs...)[2]
