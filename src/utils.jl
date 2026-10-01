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

## Point-distribution cache for Monte Carlo loops ##

const _POINT_CACHE_KEY = :DelayDynamics_point_dist_cache

"""
    _with_point_cache(f)

Run `f()` with a fresh per-task cache, so each `(gp, z)` predictive distribution inside it
is computed once by [`_point_cached`](@ref) instead of once per draw.

!!! warning
    Inside this scope, decoder sampling draws each query point independently instead of
    jointly across points. Use it only around loops that consume per-point moments.
"""
function _with_point_cache(f)
    task_local_storage(f, _POINT_CACHE_KEY, IdDict{
        Any, Dict{Tuple{Symbol, Vector{Float64}}, Any}}())
end

_in_point_cache() = haskey(task_local_storage(), _POINT_CACHE_KEY)

"""
    _point_cached(compute, gp, z, tag::Symbol)

Return `compute()`, memoized on `(gp, z, tag)` inside [`_with_point_cache`](@ref);
outside it, call `compute()` every time.
"""
function _point_cached(compute, gp, z::AbstractVector, tag::Symbol)
    cache = get(task_local_storage(), _POINT_CACHE_KEY, nothing)
    cache === nothing && return compute()
    per_gp = get!(() -> Dict{Tuple{Symbol, Vector{Float64}}, Any}(), cache, gp)
    return get!(compute, per_gp, (tag, Vector{Float64}(z)))
end
