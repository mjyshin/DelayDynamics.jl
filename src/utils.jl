## StateSpaceSet arithmetic and broadcasting ##
# Type piracy on DynamicalSystemsBase.StateSpaceSet.

Base.diff(X::StateSpaceSet, n::Integer = 1) = X[(1 + n):end] - X[1:(end - n)]

Base.:+(X::StateSpaceSet, Y::StateSpaceSet) = StateSpaceSet(vec(X) .+ vec(Y))
Base.:-(X::StateSpaceSet, Y::StateSpaceSet) = StateSpaceSet(vec(X) .- vec(Y))
Base.:-(X::StateSpaceSet) = StateSpaceSet(.-vec(X))
Base.:*(a::Number, X::StateSpaceSet) = StateSpaceSet(a .* vec(X))
Base.:*(X::StateSpaceSet, a::Number) = StateSpaceSet(vec(X) .* a)
Base.:/(X::StateSpaceSet, a::Number) = StateSpaceSet(vec(X) ./ a)
Base.:\(a::Number, X::StateSpaceSet) = StateSpaceSet(a .\ vec(X))

# StateSpaceSet's default broadcast style applies `f` to each point (e.g. an SVector),
# not each scalar, so `log.(X)` fails. This style makes broadcasting act elementwise on
# the underlying Matrix instead.
struct StateSpaceSetStyle <: Broadcast.BroadcastStyle end
Base.BroadcastStyle(::Type{<:StateSpaceSet}) = StateSpaceSetStyle()
Base.BroadcastStyle(s::StateSpaceSetStyle, ::Broadcast.AbstractArrayStyle) = s

_unwrap_ssset(x::StateSpaceSet) = Matrix(x)
function _unwrap_ssset(bc::Broadcast.Broadcasted)
    Broadcast.broadcasted(bc.f, map(_unwrap_ssset, bc.args)...)
end
_unwrap_ssset(x) = x

function Base.copy(bc::Broadcast.Broadcasted{StateSpaceSetStyle})
    StateSpaceSet(copy(_unwrap_ssset(bc)))
end

## Output-coupling group resolution ##
# NOTE: loads after HeteroscedasticGPs (see DelayDynamics.jl) — the MultiOutput specs
# below need to already be in scope.

"""
    _resolve_corr(all_vars, corr, vars_corr) -> (vars_indep, vars_corr, coupling)

Resolve which of `all_vars` are coupled. `corr` is `nothing`, a `Bool`, or a coupling
strategy (a [`MultiOutput`](@ref), e.g. [`ResidualPCA`](@ref) or [`ResidualCopula`](@ref)). `vars_corr` is
`nothing` (couple all variables) or an explicit subset.

`corr === nothing` resolves to `true` if `vars_corr` is given, else `false`. A coupled
set of ≤1 variable falls back to `Independent()`.
"""
function _resolve_corr(
        all_vars::Vector{Int},
        corr::Union{Nothing, Bool, MultiOutput},
        vars_corr::Union{Nothing, AbstractVector{Int}}
)
    corr === nothing && (corr = vars_corr !== nothing)
    corr_mo = _as_multioutput(corr)
    corr_mo isa Independent && return (all_vars, Int[], Independent())
    if vars_corr === nothing
        length(all_vars) <= 1 && return (all_vars, Int[], Independent())
        return (Int[], all_vars, corr_mo)
    end
    cv = sort(unique(filter(∈(all_vars), collect(Int, vars_corr))))
    length(cv) <= 1 && return (all_vars, Int[], Independent())
    return (sort(setdiff(all_vars, cv)), cv, corr_mo)
end

## Point-distribution table ##
#
# One table of single-point predictive distributions, keyed by `(gp, z)`, serves two uses:
#   • Monte Carlo moments (`_with_point_cache`): each `(gp, z)` is predicted once, not once
#     per draw.
#   • Batched ensemble stepping (`step!` in dynamics/dynsys.jl): a recording pass collects
#     every `(gp, z)` the trajectories need, `_fill_point_table!` predicts them in one
#     batched call per GP, and the real pass then draws from the table.
# The table lives in task-local storage so the sampling code between `step!` and the GP
# leaves (`_gp_sample`, `_gp_marginals`, `_dec_point_rand`) needs no extra argument.

const _POINT_CACHE_KEY = :DelayDynamics_point_dist_cache

# Columns per batched prediction: bounds the K×N cross-kernel block in memory
const _POINT_BATCH = 2048

mutable struct _PointTable
    dists::IdDict{Any, Dict{Vector{Float64}, Any}}       # gp => z => point distribution
    pending::IdDict{Any, Vector{Vector{Float64}}}        # gp => inputs missed while recording
    recording::Bool
    missed::Bool      # a miss happened in the current trajectory's recording pass
    skipped::Bool     # a dependent request was skipped (its input may be a placeholder)
end
function _PointTable()
    _PointTable(IdDict{Any, Dict{Vector{Float64}, Any}}(),
        IdDict{Any, Vector{Vector{Float64}}}(), false, false, false)
end

"""
    _with_point_cache(f)

Run `f()` with a fresh per-task point table, so each `(gp, z)` predictive distribution
inside it is computed once by [`_point_dist_cached`](@ref) instead of once per draw.

!!! warning
    Inside this scope, decoder sampling draws each query point independently instead of
    jointly across points. Use it only around loops that consume per-point moments.
"""
_with_point_cache(f) = task_local_storage(f, _POINT_CACHE_KEY, _PointTable())

_point_table() = get(task_local_storage(), _POINT_CACHE_KEY, nothing)
_in_point_cache() = _point_table() !== nothing

"""
    _point_dist_cached(gp, z; dependent=false) -> Union{Nothing, Sampleable}

`_point_dist(gp, z)`, memoized in the current point table. Outside a table, computes it
every time. In a recording pass, a miss records `z` for [`_fill_point_table!`](@ref) and
returns `nothing`; the caller then returns a placeholder. A `dependent` request (one whose
input comes from an earlier draw in the same step, such as the decoder's) is not recorded
after a miss, since its input may itself be a placeholder.
"""
function _point_dist_cached(gp, z::AbstractVector; dependent::Bool = false)
    t = _point_table()
    t === nothing && return HeteroscedasticGPs._point_dist(gp, z)
    per_gp = get!(() -> Dict{Vector{Float64}, Any}(), t.dists, gp)
    key = Vector{Float64}(z)
    d = get(per_gp, key, nothing)
    d === nothing || return d
    if t.recording
        if dependent && t.missed
            t.skipped = true
        elseif all(isfinite, key)       # never send NaN to a GP (see _valid_lag_cols)
            push!(get!(() -> Vector{Vector{Float64}}(), t.pending, gp), key)
        end
        t.missed = true
        return nothing
    end
    return per_gp[key] = HeteroscedasticGPs._point_dist(gp, z)
end

"""
    _fill_point_table!(t::_PointTable)

Predict every pending `(gp, z)` with one [`_point_dists`](@ref) call per GP and chunk of
`_POINT_BATCH` inputs, and store the results.
"""
function _fill_point_table!(t::_PointTable)
    for (gp, zs) in t.pending
        per_gp = t.dists[gp]
        zs = unique(zs)
        T = eltype(gp)
        for chunk in Iterators.partition(zs, _POINT_BATCH)
            ds = HeteroscedasticGPs._point_dists(gp, reduce(hcat, [T.(z) for z in chunk]))
            for (z, d) in zip(chunk, ds)
                per_gp[z] = d
            end
        end
    end
    empty!(t.pending)
    return t
end
