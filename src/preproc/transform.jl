## Row-spec grammar ##

"""
    _parse_rowspec(x, V, name, what, default, nested) -> (values, rows)

Parse the row-spec grammar of `reduce_delay`, `transform` and `d`/`τ`: `nothing`, one
`v::V` for every row (`rows === nothing`), rows, `rows => v`, or a vector of `Int` rows
and pairs (then `values::Vector{V}`, sorted by row). Bare rows take `default`, or throw if it is
`nothing`.
"""
function _parse_rowspec(x, ::Type{V}, name::String, what::String, default,
        nested::String) where {V}
    x === nothing && return (nothing, nothing)
    x isa V && return (x, nothing)
    if x isa _Rows
        isempty(x) && return (nothing, nothing)
        return (_rowspec_default(default, name, what), _unique_rows(x, name))
    end
    _isrowpair(x, V) && return (x.second, _unique_rows(x.first, name))
    if x isa AbstractVector
        isempty(x) && return (nothing, nothing)
        rows, vals = Int[], V[]
        for e in x
            if e isa Int
                push!(rows, e)
                push!(vals, _rowspec_default(default, name, what))
            elseif _isrowpair(e, V)
                for r in e.first
                    push!(rows, r)
                    push!(vals, e.second)
                end
            elseif e isa AbstractVector
                throw(ArgumentError(nested))
            else
                throw(ArgumentError("a $name entry must be an `Int` row or a " *
                                    "`rows => $what` pair, got $(repr(e))"))
            end
        end
        _unique_rows(rows, name)
        perm = sortperm(rows)
        return (vals[perm], rows[perm])
    end
    throw(ArgumentError("$name takes `nothing`, a $what, rows, a `rows => $what` pair, " *
                        "or a vector of rows and pairs; got $(repr(x))"))
end

function _unique_rows(rows, name)
    allunique(rows) || throw(ArgumentError("$name names a row twice: $rows"))
    return rows
end

# A `rows => v` pair, judged by its values: a mixed vector such as
# `[1 => log, [2, 3] => asinh]` widens its pairs' type to `Pair{Any, Function}`
_isrowpair(e, ::Type{V}) where {V} = e isa Pair && e.first isa _Rows && e.second isa V

function _rowspec_default(default, name, what)
    default === nothing && throw(ArgumentError(
        "$name rows need a $what: write `rows => $what`, not bare rows"))
    return default
end

## Per-variable data transform ##

"""
    RowTransform{T, Fs}

A fitted per-variable data transform: row `idxs_transformed[k]` maps as `y ↦ fs[k](y / s[k])`
([`_transf_scale`](@ref)); other rows pass through. `inverse(fs[k])` inverts it, in closed
form or numerically ([`_NumInverse`](@ref)). Transformed values are clamped to
`[ulo[k], uhi[k]]` (the `bound`, and `f`'s monotone domain); `ylo`/`yhi` are the raw
`bound`. `==` compares every field, functions by `===`.
"""
struct RowTransform{T <: AbstractFloat, Fs <: Tuple}
    idxs_transformed::Vector{Int}
    fs::Fs
    s::Vector{T}
    ulo::Vector{T}
    uhi::Vector{T}
    ylo::Vector{T}
    yhi::Vector{T}
end

function Base.:(==)(a::RowTransform, b::RowTransform)
    a.idxs_transformed == b.idxs_transformed && a.s == b.s && a.ulo == b.ulo &&
        a.uhi == b.uhi &&
        a.ylo == b.ylo && a.yhi == b.yhi && length(a.fs) == length(b.fs) &&
        all(k -> a.fs[k].f === b.fs[k].f, eachindex(a.fs))
end
Base.hash(t::RowTransform, h::UInt) = hash(t.idxs_transformed, h)   # `==` treats 0.0 and -0.0 alike

"""
    _NumInverse{F, T}

Numerical inverse of a monotone scalar `f` (`incr`: increasing), for a `f` that
`InverseFunctions.inverse` cannot invert (for example a plain lambda). The bracket search
starts at the training range `(lo, hi)` of `f`'s argument and stays inside the monotone
domain `[xmin, xmax]` ([`_monotone_edge`](@ref)). A value outside the image of `f` there
gives `NaN`. This runs only on output, never in the rollout loop.
"""
struct _NumInverse{F, T <: AbstractFloat}
    f::F
    lo::T
    hi::T
    xmin::T
    xmax::T
    incr::Bool
end

# `f(x) - u`, or `NaN` where `f` throws or is not finite (outside its domain)
function _numinv_gap(f, x::T, u::T) where {T}
    v = try
        T(f(x))
    catch err
        err isa Union{DomainError, InexactError} || rethrow()
        return T(NaN)
    end
    return isfinite(v) ? v - u : T(NaN)
end

function (g::_NumInverse{F, T})(u::Real) where {F, T}
    u = T(u)
    isfinite(u) || return T(NaN)
    lo, hi = g.lo, g.hi
    hlo, hhi = _numinv_gap(g.f, lo, u), _numinv_gap(g.f, hi, u)
    w = max(hi - lo, eps(max(abs(lo), abs(hi), one(T))))
    # Widen [lo, hi], doubling the step but never past the monotone domain, until `f - u`
    # changes sign. Reaching the domain's edge with no sign change means `u` is outside
    # `f`'s image.
    for _ in 1:_NUMINV_MAXEVAL
        (iszero(hlo) || iszero(hhi) || signbit(hlo) != signbit(hhi)) && break
        below = g.incr == (hlo > 0)   # the root lies below `lo`
        from = below ? lo : hi
        x = below ? max(lo - w, g.xmin) : min(hi + w, g.xmax)
        x == from && return T(NaN)
        h = _numinv_gap(g.f, x, u)
        isnan(h) && return T(NaN)
        below ? (lo = x; hlo = h) : (hi = x; hhi = h)
        w *= 2
    end
    iszero(hlo) && return lo
    iszero(hhi) && return hi
    signbit(hlo) == signbit(hhi) && return T(NaN)
    prob = SciMLBase.IntervalNonlinearProblem{false}(
        (x, p) -> T(g.f(x)) - p, (lo, hi), u)
    # `abstol = 0`: a fixed absolute tolerance loses all relative accuracy near a root at 0
    sol = SciMLBase.solve(prob, BracketingNonlinearSolve.ITP(); abstol = zero(T))
    return SciMLBase.successful_retcode(sol) ? T(sol.u) : T(NaN)
end

const _NUMINV_MAXEVAL = 2_100   # doubling reaches floatmax(Float64) in about 2_050 steps

"""
    _monotone_edge(f, x0, dir, incr) -> x

Return the point beyond which `f` stops being finite and monotone (in direction `incr`),
searched outward from `x0` in direction `dir = ±1`: where `f` throws, is not finite, or
turns back (e.g. `x -> x^2` at 0). Return `±Inf` if there is none within floating-point
range. Ties (rounding) do not end the domain. The search samples at doubling steps, so a
fold that lies wholly between two samples (an oscillating `f`) can be missed.
"""
function _monotone_edge(f, x0::T, dir::Int, incr::Bool) where {T}
    sgn = incr == (dir > 0) ? 1 : -1   # sign of the change of `f` going outward
    good, fgood = x0, T(f(x0))
    w = max(abs(x0), one(T))
    bad = good
    for _ in 1:_NUMINV_MAXEVAL
        x = good + dir * w
        isfinite(x) || return T(dir * Inf)
        if _outward_ok(f, x, fgood, sgn, dir)
            good, fgood = x, T(f(x))
            w *= 2
        else
            bad = x
            break
        end
    end
    bad == good && return T(dir * Inf)
    for _ in 1:_NUMINV_MAXEVAL   # bisect to the edge
        mid = (good + bad) / 2
        (mid == good || mid == bad) && break
        _outward_ok(f, mid, fgood, sgn, dir) ? (good = mid; fgood = T(f(mid))) : (bad = mid)
    end
    return good
end

# `f(x)` is finite, no less outward than `fref`, and not turning back just inward of `x`
function _outward_ok(f, x::T, fref::T, sgn::Int, dir::Int) where {T}
    v = _numinv_gap(f, x, zero(T))
    isfinite(v) && sgn * (v - fref) >= 0 || return false
    xin = x - dir * sqrt(eps(T)) * max(abs(x), sqrt(eps(T)))
    vin = _numinv_gap(f, xin, zero(T))
    return isfinite(vin) && sgn * (v - vin) >= 0
end

## Fitting ##

"""
    _transf_scale(x) -> s

Return the scale of one row's finite training values `x`, by which the row is divided
before its transform: the sample standard deviation.
"""
_transf_scale(x::AbstractVector{T}) where {T} = T(std(x))

"""
    _fit_transf(Y, spec; bound=nothing) -> NoStage or RowTransform

Fit the `transform` keyword's `spec` and the `bound` keyword ([`_parse_rowspec`](@ref)) on
raw training data `Y` (`dims × samples`, `NaN` = missing). A fitted `RowTransform` (e.g.
`emb.encoder.transform`) is reused as is. Throw `ArgumentError`, naming the row, unless
each transformed row has a nonzero scale, its function is finite, monotone and (if given)
correctly inverted on the training data, and the training data satisfy its `bound`.
"""
function _fit_transf(Y::AbstractMatrix, spec; bound = nothing)
    if spec isa RowTransform
        bound === nothing || throw(ArgumentError(
            "bound: a fitted transform already carries its bounds; pass `bound` where " *
            "the transform is fitted (`Embedding`)"))
        return _check_idxs_transformed(spec, size(Y, 1))
    end
    spec isa NoStage && (spec = nothing)
    _has_seasonal(spec) && throw(ArgumentError(
        "transform: Seasonal clock rows are set in `Embedding`; the parts trained on the " *
        "`Embedding` (`train(prop, emb, y)`, `train(dec, emb, y)`) inherit them"))
    spec === nothing && bound === nothing && return _NO
    return _fit_new_transf(float.(Y), spec, bound)
end

function _check_idxs_transformed(tr::RowTransform, D::Int)
    all(≤(D), tr.idxs_transformed) || throw(ArgumentError(
        "transform: the fitted transform has rows $(tr.idxs_transformed), but y has only $D rows"))
    return tr
end

# `row => value` for a `transform`/`bound` spec over `D` rows (empty for `nothing`/`[]`)
function _rowspec_map(spec, ::Type{V}, name, what, D::Int) where {V}
    vals, rows = _parse_rowspec(spec, V, name, what, nothing,
        "$name takes a flat list of rows; write `[rows => $what, …]`")
    vals === nothing && return Dict{Int, V}()
    rows = rows === nothing ? collect(1:D) : rows isa Int ? [rows] : collect(Int, rows)
    all(r -> 1 ≤ r ≤ D, rows) || throw(ArgumentError(
        "$name rows must be in 1:$D, got $rows"))
    vs = vals isa AbstractVector ? vals : fill(vals, length(rows))
    return Dict{Int, V}(zip(rows, vs))
end

# A `bound` value as `(lo, hi)`: a number is a lower bound
function _bound_pair(b, ::Type{T}, row) where {T}
    lo, hi = b === nothing ? (-Inf, Inf) : b isa Real ? (b, Inf) : b
    lo < hi || throw(ArgumentError("bound: row $row has lower bound $lo ≥ upper bound $hi"))
    return T(lo), T(hi)
end

function _fit_new_transf(Y::AbstractMatrix{T}, spec, bound) where {T <: AbstractFloat}
    D = size(Y, 1)
    fmap = _rowspec_map(spec, Function, "transform", "function", D)
    bmap = _rowspec_map(bound, Union{Real, Tuple{Real, Real}}, "bound", "bound", D)
    idxs_transformed = sort!(union([r for (r, f) in fmap if f !== identity], keys(bmap)))
    isempty(idxs_transformed) && return _NO
    K = length(idxs_transformed)
    s, ulo, uhi, ylo, yhi = (Vector{T}(undef, K) for _ in 1:5)
    fws = Vector{Any}(undef, K)
    for (k, r) in enumerate(idxs_transformed)
        ylo[k], yhi[k] = _bound_pair(get(bmap, r, nothing), T, r)
        s[k], fws[k], ulo[k], uhi[k] = _fit_transf_row(
            view(Y, r, :), get(fmap, r, identity), r, ylo[k], yhi[k])
    end
    return RowTransform{T, typeof(Tuple(fws))}(
        idxs_transformed, Tuple(fws), s, ulo, uhi, ylo, yhi)
end

function _fit_transf_row(y::AbstractVector{T}, f, row::Int, ylo::T, yhi::T) where {T}
    yf = filter(isfinite, y)
    all(v -> ylo ≤ v ≤ yhi, yf) || throw(ArgumentError(
        "bound: the training data of row $row lie outside its bound [$ylo, $yhi]"))
    if f === identity   # a bound only
        return one(T), InverseFunctions.setinverse(identity, identity), ylo, yhi
    end
    length(yf) ≥ 2 || throw(ArgumentError(
        "transform: row $row has fewer than 2 finite training values"))
    s = _transf_scale(yf)
    isfinite(s) && s > 0 || throw(ArgumentError(
        "transform: row $row is constant on the training data, so it has no scale"))
    x = sort!(unique(yf ./ s))
    u = map(x) do xi
        v = try
            f(xi)
        catch err
            err isa DomainError || rethrow()
            throw(ArgumentError("transform: the function for row $row is not defined at " *
                                "y = $(xi * s) ($(sprint(showerror, err))). For data " *
                                "with zeros, use asinh instead of log."))
        end
        isfinite(v) || throw(ArgumentError(
            "transform: the function for row $row is not finite at y = $(xi * s). For " *
            "data with zeros, use asinh instead of log."))
        T(v)
    end
    # Ties are allowed: distinct `x` can round to one `u` (e.g. Float32 `log` near 1e4)
    du = diff(u)
    incr = all(>=(0), du) && any(>(0), du)
    incr || (all(<=(0), du) && any(<(0), du)) ||
        throw(ArgumentError(
            "transform: the function for row $row is not monotone on the training data " *
            "(it folds or is constant there), so it cannot be inverted"))
    # The monotone domain around the training data, narrowed by the bound
    xl = max(_monotone_edge(f, first(x), -1, incr), ylo / s)
    xh = min(_monotone_edge(f, last(x), 1, incr), yhi / s)
    fl = _edge_value(f, xl, T(incr ? -Inf : Inf))
    fh = _edge_value(f, xh, T(incr ? Inf : -Inf))
    ulo, uhi = incr ? (fl, fh) : (fh, fl)
    finv = try
        InverseFunctions.inverse(f)
    catch err
        err isa DomainError || rethrow()
        InverseFunctions.NoInverse(f)
    end
    if finv isa InverseFunctions.NoInverse
        fw = InverseFunctions.setinverse(f, _NumInverse(f, first(x), last(x), xl, xh, incr))
        return s, fw, ulo, uhi
    end
    tol = sqrt(eps(T))
    all(i -> isapprox(T(finv(u[i])), x[i]; rtol = tol, atol = tol), eachindex(x)) ||
        throw(ArgumentError(
            "transform: the inverse of the function for row $row does not undo it on " *
            "the training data; check the inverse given to `setinverse`"))
    return s, InverseFunctions.setinverse(f, finv), ulo, uhi
end

# `f` at a domain edge `x`, or `inf` (no clamp) where the edge is infinite or `f` is not
# finite there (e.g. `log` at 0)
function _edge_value(f, x::T, inf::T) where {T}
    isfinite(x) || return inf
    v = _numinv_gap(f, x, zero(T))
    return isfinite(v) ? v : inf
end

## Forward map (raw y → u) ##

# Function barrier: `tr.fs[k]` is not inferable for a runtime `k`. Data outside `f`'s
# domain (e.g. a 0 for `log` in a forecast's `y0`) must not enter the model as ±Inf.
function _transf_row!(v::AbstractVector{T}, f, s::T, row::Int) where {T}
    @inbounds for j in eachindex(v)
        x = v[j]
        isnan(x) && continue
        u = try
            T(f(x / s))
        catch err
            err isa DomainError || rethrow()
            T(NaN)
        end
        isfinite(u) || throw(ArgumentError(
            "transform: the function for row $row is not finite at y = $x"))
        v[j] = u
    end
    return v
end

"""
    apply!(out::AbstractMatrix, tr::RowTransform, src::AbstractMatrix) -> out

Apply the forward map, raw `y` → `u`: row `tr.idxs_transformed[k]` of `src` becomes `fs[k](y / s[k])`
in `out`; other rows are copied. `NaN` (missing) entries stay `NaN`.
"""
function apply!(out::AbstractMatrix, tr::RowTransform, src::AbstractMatrix)
    out === src || copyto!(out, src)
    for k in eachindex(tr.idxs_transformed)
        _transf_row!(view(out, tr.idxs_transformed[k], :), tr.fs[k], tr.s[k], tr.idxs_transformed[k])
    end
    return out
end

function apply_step!(out::AbstractVector, tr::RowTransform, src::AbstractVector)
    out === src || copyto!(out, src)
    for k in eachindex(tr.idxs_transformed)
        _transf_row!(view(out, tr.idxs_transformed[k]:tr.idxs_transformed[k]),
            tr.fs[k], tr.s[k], tr.idxs_transformed[k])
    end
    return out
end

"""
    _forward(transform, Y) -> U

Apply the forward map out of place to a raw `dims × samples` matrix (or one
`dims`-vector). `NoStage` returns `Y` itself.
"""
_forward(::NoStage, Y::AbstractMatrix) = Y
_forward(tr::RowTransform{T}, Y::AbstractMatrix) where {T} = apply!(Matrix{T}(Y), tr, Y)
_forward(::NoStage, y::AbstractVector) = y
function _forward(tr::RowTransform{T}, y::AbstractVector) where {T}
    apply_step!(Vector{T}(y), tr, y)
end

# Forward map of a vector whose entry `r` is variable `idxs[r]` (e.g. a decoder's rows)
_forward_rows(::NoStage, y::AbstractVector, idxs) = y
function _forward_rows(tr::RowTransform{T}, y::AbstractVector, idxs) where {T}
    u = Vector{T}(y)
    for k in eachindex(tr.idxs_transformed)
        r = findfirst(==(tr.idxs_transformed[k]), idxs)
        r === nothing ||
            _transf_row!(view(u, r:r), tr.fs[k], tr.s[k], tr.idxs_transformed[k])
    end
    return u
end

## Inverse map (u → raw y) ##

# Function barrier, as `_transf_row!`. Returns how many finite `u` mapped to `NaN`.
function _untransf_row!(v::AbstractArray{T}, finv, s::T, ulo::T, uhi::T, ylo::T,
        yhi::T) where {T}
    n_out = 0
    @inbounds for j in eachindex(v)
        u = v[j]
        isnan(u) && continue
        u = clamp(u, ulo, uhi)
        y = try
            T(finv(u)) * s
        catch err   # a closed-form inverse can throw outside `f`'s image (`square` of u < 0)
            err isa DomainError || rethrow()
            T(NaN)
        end
        n_out += isnan(y)
        v[j] = clamp(y, ylo, yhi)   # the round trip can miss a raw bound by 1 ulp
    end
    return n_out
end

"""
    _inverse!(A, transform, idxs) -> A

Apply the inverse map, `u` → raw `y`, in place; row `r` of `A` is variable `idxs[r]`.
`u` is first clamped to its bounds ([`_bound!`](@ref)). A finite `u` still outside the
image of a function becomes `NaN`, with one `@warn` per call (`warn = false`: none, for a
caller that counts them itself).
"""
_inverse!(A::AbstractArray, ::NoStage, idxs; warn::Bool = true) = A
function _inverse!(A::AbstractArray, tr::RowTransform, idxs::AbstractVector{Int};
        warn::Bool = true)
    n_out = 0
    for k in eachindex(tr.idxs_transformed)
        r = findfirst(==(tr.idxs_transformed[k]), idxs)
        r === nothing && continue
        n_out += _untransf_row!(selectdim(A, 1, r), InverseFunctions.inverse(tr.fs[k]),
            tr.s[k], tr.ulo[k], tr.uhi[k], tr.ylo[k], tr.yhi[k])
    end
    warn && n_out > 0 && _warn_outside_image(n_out)
    return A
end

"""
    _bound!(A, transform, idxs) -> A

Clamp transformed values `u` in place to each row's `[ulo, uhi]`: the `bound`, and the
edge of `f`'s monotone domain. Row `r` of `A` is variable `idxs[r]`. `NaN` stays `NaN`.
Applied to every new sample in the rollout, so a bounded variable never re-enters the
delay window outside its bound.
"""
_bound!(A::AbstractArray, ::NoStage, idxs) = A
function _bound!(A::AbstractArray, tr::RowTransform, idxs::AbstractVector{Int})
    for k in eachindex(tr.idxs_transformed)
        lo, hi = tr.ulo[k], tr.uhi[k]
        isinf(lo) && isinf(hi) && continue
        r = findfirst(==(tr.idxs_transformed[k]), idxs)
        r === nothing && continue
        v = selectdim(A, 1, r)
        @inbounds for j in eachindex(v)
            v[j] = clamp(v[j], lo, hi)
        end
    end
    return A
end

# Throw if raw observed data `Y` (row `r` = variable `idxs[r]`) break a `bound`
_check_bound(::AbstractArray, ::NoStage, idxs, what) = nothing
function _check_bound(Y::AbstractArray, tr::RowTransform, idxs, what::String)
    for k in eachindex(tr.idxs_transformed)
        r = findfirst(==(tr.idxs_transformed[k]), idxs)
        r === nothing && continue
        lo, hi = tr.ylo[k], tr.yhi[k]
        all(v -> isnan(v) || lo ≤ v ≤ hi, selectdim(Y, 1, r)) || throw(ArgumentError(
            "bound: $what has a value of row $(tr.idxs_transformed[k]) outside its bound [$lo, $hi]"))
    end
    return nothing
end

function _warn_outside_image(n::Integer)
    @warn "$n value(s) fell outside the image of a `transform` function and could not " *
          "be mapped back to raw units; they are NaN. Set a `bound` on `Embedding` if the " *
          "data have one."
end

# The deprecated `(z, y)` part constructors: a transform is an `Embedding` setting
function _check_no_transform(transform, bound, name::String)
    transform === nothing && bound === nothing || throw(ArgumentError(
        "$name takes no `transform` or `bound`: they are `Embedding` settings. Use " *
        "train(Embedding(d; transform, bound), y), then train the part on it"))
    return nothing
end

# `Propagator(embedding, y)`/`Decoder(embedding, y)` inherit the embedding's transform
function _check_inherited_transform(transform, name::String)
    transform === nothing || throw(ArgumentError(
        "$name(embedding, y) inherits the embedding's fitted `transform` (see " *
        "`embedding.encoder.transform`); set `transform` on `Embedding` instead"))
    return nothing
end
