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

## Row selection ##

"""
    _parse_vars(rows, base, name, base_name) -> Vector{Int}

Normalize a row selector (`propagate`, `decode`, `reduce_delay`, `reduce_phase`): `nothing`
means every row of `base`; otherwise sort and dedupe, and require a subset of `base`.
"""
function _parse_vars(rows, base::AbstractVector{Int}, name::AbstractString,
        base_name::AbstractString)
    isnothing(rows) && return collect(Int, base)
    vars = rows isa Int ? [rows] : sort(unique(collect(Int, rows)))
    issubset(vars, base) ||
        throw(ArgumentError("$name must be a subset of $base_name, got $vars"))
    return vars
end

## Output-coupling group resolution ##
# NOTE: loads after HeteroscedasticGPs (see DelayDynamics.jl) — the AbstractMultiOutput specs
# below need to already be in scope.

"""
    _parse_correlate(vars_out, correlate, outputs) -> (vars_independent, vars_correlated, coupling)

Split `vars_out` into independent and coupled rows. `correlate` is `nothing`, a
[`AbstractMultiOutput`](@ref) spec (couple every row), rows (with [`ResidualCopula`](@ref)`()`), or
`rows => spec`. A spec over a single row falls back to `Independent()`. `outputs` names
what `vars_out` index, for error messages.
"""
function _parse_correlate(vars_out::Vector{Int}, ::Nothing, ::String)
    (vars_out, Int[], Independent())
end
function _parse_correlate(vars_out::Vector{Int}, m::AbstractMultiOutput, ::String)
    (m isa Independent || length(vars_out) <= 1) && return (vars_out, Int[], Independent())
    return (Int[], vars_out, m)
end
function _parse_correlate(vars_out::Vector{Int}, rows::_Rows, outputs::String)
    _parse_correlate(vars_out, rows => ResidualCopula(), outputs)
end
function _parse_correlate(
        vars_out::Vector{Int}, p::Pair{<:_Rows, <:AbstractMultiOutput}, outputs::String)
    vars_correlated = sort(unique(collect(Int, p.first)))
    bad = setdiff(vars_correlated, vars_out)
    isempty(bad) || throw(ArgumentError(
        "`correlate` rows $bad are not among the $outputs $vars_out"))
    length(vars_correlated) >= 2 ||
        throw(ArgumentError("`correlate` needs at least 2 rows to couple, got $vars_correlated"))
    p.second isa Independent && return (vars_out, Int[], Independent())
    return (sort(setdiff(vars_out, vars_correlated)), vars_correlated, p.second)
end
function _parse_correlate(::Vector{Int}, ::Bool, ::String)
    throw(ArgumentError("`correlate` takes rows or a `AbstractMultiOutput` spec, not a `Bool`: use " *
                        "`ResidualCopula()` to couple every row, or `nothing` for none"))
end
function _parse_correlate(::Vector{Int}, correlate, ::String)
    throw(ArgumentError("`correlate` takes `nothing`, a `AbstractMultiOutput` spec, rows, or a " *
                        "`rows => spec` pair; got $(repr(correlate))"))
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

# Columns per batched prediction. Fixed, so the batches (and their rounding) do not depend
# on the thread count; it also bounds the K×N cross-kernel block in memory.
const _POINT_BATCH = 256

mutable struct _PointTable
    dists::IdDict{Any, Dict{Vector{Float64}, Any}}       # gp => z => point distribution
    pending::IdDict{Any, Vector{Vector{Float64}}}        # gp => inputs missed while recording
    recording::Bool
    missed::Bool      # a miss happened in the current trajectory's recording pass
    skipped::Bool     # a dependent request was skipped (its input may be a placeholder)
    frozen::Bool      # `dists` is shared with other tasks: compute misses, never store
    late_misses::Int  # finite inputs computed outside a batch after recording (should be 0)
end
function _PointTable(dists = IdDict{Any, Dict{Vector{Float64}, Any}}();
        recording = false, frozen = false)
    _PointTable(
        dists, IdDict{Any, Vector{Vector{Float64}}}(), recording, false, false, frozen, 0)
end

# Rethrow the first error (by index) caught in a threaded loop, unwrapped, so errors do not
# depend on threading; its original backtrace goes to the debug log
function _rethrow_first(errs::Vector)
    i = findfirst(!isnothing, errs)
    i === nothing && return nothing
    e, bt = errs[i]
    @debug "Error in a threaded task" exception = (e, bt)
    throw(e)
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
after a non-dependent miss, since its input may then be a placeholder.
"""
function _point_dist_cached(gp, z::AbstractVector; dependent::Bool = false)
    t = _point_table()
    t === nothing && return HeteroscedasticGPs._point_dist(gp, z)
    key = Vector{Float64}(z)
    per_gp = get(t.dists, gp, nothing)                   # lookup only: `dists` may be shared
    d = per_gp === nothing ? nothing : get(per_gp, key, nothing)
    d === nothing || return d
    if t.recording
        if dependent && t.missed
            t.skipped = true
        elseif all(isfinite, key)       # never send NaN to a GP (see _valid_lag_cols)
            push!(get!(() -> Vector{Vector{Float64}}(), t.pending, gp), key)
        end
        dependent || (t.missed = true)
        return nothing
    end
    all(isfinite, key) && (t.late_misses += 1)
    d = HeteroscedasticGPs._point_dist(gp, z)
    t.frozen || (get!(() -> Dict{Vector{Float64}, Any}(), t.dists, gp)[key] = d)
    return d
end

"""
    _fill_point_table!(t::_PointTable; threaded=false)

Predict every pending `(gp, z)` with one `HeteroscedasticGPs._point_dists` call per GP and chunk of
`_POINT_BATCH` inputs, and store the results. `threaded` spreads the chunks over Julia
threads; each chunk is a pure function of its inputs, so the results are the same.
"""
function _fill_point_table!(t::_PointTable; threaded::Bool = false)
    jobs = [(gp, chunk) for (gp, zs) in t.pending
            for chunk in Iterators.partition(unique(zs), _POINT_BATCH)]
    results = Vector{Vector}(undef, length(jobs))
    predict(i) = (gp = jobs[i][1]; T = eltype(gp);
        HeteroscedasticGPs._point_dists(gp, reduce(hcat, [T.(z) for z in jobs[i][2]])))
    if threaded
        errs = Vector{Any}(nothing, length(jobs))
        Threads.@threads :dynamic for i in eachindex(jobs)
            try
                results[i] = predict(i)
            catch e
                errs[i] = (e, catch_backtrace())
            end
        end
        _rethrow_first(errs)
    else
        for i in eachindex(jobs)
            results[i] = predict(i)
        end
    end
    for ((gp, chunk), ds) in zip(jobs, results)
        per_gp = get!(() -> Dict{Vector{Float64}, Any}(), t.dists, gp)
        for (z, d) in zip(chunk, ds)
            per_gp[z] = d
        end
    end
    empty!(t.pending)
    return t
end
