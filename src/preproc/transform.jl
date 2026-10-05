## Row-spec grammar ##

"""
    _parse_rowspec(x, V, name, what, default, nested) -> (values, rows)

Parse the row-spec grammar of `reduce_delay` and `transform`: `nothing`, one `v::V` for
every row (`rows === nothing`), rows, `rows => v`, or a vector of `Int` rows and pairs
(then `values::Vector{V}`, sorted by row). Bare rows take `default`, or throw if it is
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

A fitted per-variable data transform: row `rows[k]` maps as `y ↦ fs[k](y / s[k])`
([`_transf_scale`](@ref)); other rows pass through. `inverse(fs[k])` inverts it, in closed
form or numerically ([`_NumInverse`](@ref)). `==` compares rows, functions (`===`), scales.
"""
struct RowTransform{T <: AbstractFloat, Fs <: Tuple}
    rows::Vector{Int}
    fs::Fs
    s::Vector{T}
end

function Base.:(==)(a::RowTransform, b::RowTransform)
    a.rows == b.rows && a.s == b.s && length(a.fs) == length(b.fs) &&
        all(k -> a.fs[k].f === b.fs[k].f, eachindex(a.fs))
end
Base.hash(t::RowTransform, h::UInt) = hash(t.rows, hash(t.s, h))

"""
    _NumInverse{F, T}

Numerical inverse of a monotone scalar `f` (`incr`: increasing), for a `f` that
`InverseFunctions.inverse` cannot invert (for example a plain lambda). `(lo, hi)` is the
training range of `f`'s argument, where the bracket search starts. A value outside the
image of `f` gives `NaN`. This runs only on output, never in the rollout loop.
"""
struct _NumInverse{F, T <: AbstractFloat}
    f::F
    lo::T
    hi::T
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
    edge = T(NaN)   # nearest known point outside `f`'s domain, on the side searched
    # Widen [lo, hi] until `f - u` changes sign: double the step, or, once a step has
    # left `f`'s domain, bisect toward that edge (e.g. `log`'s 0). No sign change within
    # the evaluation budget means `u` is outside `f`'s image.
    for _ in 1:_NUMINV_MAXEVAL
        (iszero(hlo) || iszero(hhi) || signbit(hlo) != signbit(hhi)) && break
        below = g.incr == (hlo > 0)   # the root lies below `lo`
        from = below ? lo : hi
        x = isnan(edge) ? (below ? lo - w : hi + w) : (from + edge) / 2
        (x == from || x == edge) && return T(NaN)
        h = _numinv_gap(g.f, x, u)
        if isnan(h)
            edge = x
            continue
        end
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

const _NUMINV_MAXEVAL = 2_000

## Fitting ##

"""
    _transf_scale(x) -> s

Return the scale of one row's finite training values `x`, by which the row is divided
before its transform: the sample standard deviation.
"""
_transf_scale(x::AbstractVector{T}) where {T} = T(std(x))

"""
    _fit_transf(Y, spec) -> NoStage or RowTransform

Fit the `transform` keyword's `spec` ([`_parse_rowspec`](@ref)) on raw training data `Y`
(`dims × samples`, `NaN` = missing). Throw `ArgumentError`, naming the row, unless each
transformed row has a nonzero scale, and its function is finite, monotone and
(if given) correctly inverted on the training data.
"""
_fit_transf(::AbstractMatrix, ::Union{Nothing, NoStage}) = _NO
# An already-fitted transform (e.g. `emb.encoder.transform`) is reused as is, never refit
_fit_transf(Y::AbstractMatrix, tr::RowTransform) = _check_rows(tr, size(Y, 1))
_fit_transf(Y::AbstractMatrix, spec) = _fit_new_transf(float.(Y), spec)

function _check_rows(tr::RowTransform, D::Int)
    all(≤(D), tr.rows) || throw(ArgumentError(
        "transform: the fitted transform has rows $(tr.rows), but y has only $D rows"))
    return tr
end

function _fit_new_transf(Y::AbstractMatrix{T}, spec) where {T <: AbstractFloat}
    vals, rows = _parse_rowspec(spec, Function, "transform", "function", nothing,
        "transform takes a flat list of rows; write `[rows => f, …]`")
    vals === nothing && return _NO   # an empty spec, e.g. `Int[]`
    D = size(Y, 1)
    rows = rows === nothing ? collect(1:D) : rows isa Int ? [rows] : collect(Int, rows)
    all(r -> 1 ≤ r ≤ D, rows) || throw(ArgumentError(
        "transform rows must be in 1:$D, got $rows"))
    fs = vals isa AbstractVector ? vals : fill(vals, length(rows))
    keep = findall(f -> f !== identity, fs)
    isempty(keep) && return _NO
    rows, fs = rows[keep], fs[keep]
    s = Vector{T}(undef, length(rows))
    fws = Vector{Any}(undef, length(rows))
    for k in eachindex(rows)
        s[k], fws[k] = _fit_transf_row(view(Y, rows[k], :), fs[k], rows[k])
    end
    return RowTransform{T, typeof(Tuple(fws))}(rows, Tuple(fws), s)
end

function _fit_transf_row(y::AbstractVector{T}, f, row::Int) where {T}
    yf = filter(isfinite, y)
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
    finv = try
        InverseFunctions.inverse(f)
    catch err
        err isa DomainError || rethrow()
        InverseFunctions.NoInverse(f)
    end
    if finv isa InverseFunctions.NoInverse
        return s, InverseFunctions.setinverse(f, _NumInverse(f, first(x), last(x), incr))
    end
    tol = sqrt(eps(T))
    all(i -> isapprox(T(finv(u[i])), x[i]; rtol = tol, atol = tol), eachindex(x)) ||
        throw(ArgumentError(
            "transform: the inverse of the function for row $row does not undo it on " *
            "the training data; check the inverse given to `setinverse`"))
    return s, InverseFunctions.setinverse(f, finv)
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

Apply the forward map, raw `y` → `u`: row `tr.rows[k]` of `src` becomes `fs[k](y / s[k])`
in `out`; other rows are copied. `NaN` (missing) entries stay `NaN`.
"""
function apply!(out::AbstractMatrix, tr::RowTransform, src::AbstractMatrix)
    out === src || copyto!(out, src)
    for k in eachindex(tr.rows)
        _transf_row!(view(out, tr.rows[k], :), tr.fs[k], tr.s[k], tr.rows[k])
    end
    return out
end

function apply_step!(out::AbstractVector, tr::RowTransform, src::AbstractVector)
    out === src || copyto!(out, src)
    for k in eachindex(tr.rows)
        _transf_row!(view(out, tr.rows[k]:tr.rows[k]), tr.fs[k], tr.s[k], tr.rows[k])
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

# Forward map of a vector whose entry `r` is variable `vars[r]` (e.g. a decoder's rows)
_forward_rows(::NoStage, y::AbstractVector, vars) = y
function _forward_rows(tr::RowTransform{T}, y::AbstractVector, vars) where {T}
    u = Vector{T}(y)
    for k in eachindex(tr.rows)
        r = findfirst(==(tr.rows[k]), vars)
        r === nothing || _transf_row!(view(u, r:r), tr.fs[k], tr.s[k], tr.rows[k])
    end
    return u
end

## Inverse map (u → raw y) ##

# Function barrier, as `_transf_row!`. Returns how many finite `u` mapped to `NaN`.
function _untransf_row!(v::AbstractArray{T}, finv, s::T) where {T}
    n_out = 0
    @inbounds for j in eachindex(v)
        u = v[j]
        isnan(u) && continue
        y = try
            T(finv(u)) * s
        catch err   # a closed-form inverse can throw outside `f`'s image (`square` of u < 0)
            err isa DomainError || rethrow()
            T(NaN)
        end
        n_out += isnan(y)
        v[j] = y
    end
    return n_out
end

"""
    _inverse!(A, transform, vars) -> A

Apply the inverse map, `u` → raw `y`, in place; row `r` of `A` is variable `vars[r]`. A
finite `u` outside the image of a function becomes `NaN`, with one `@warn` per call
(`warn = false`: none, for a caller that counts them itself).
"""
_inverse!(A::AbstractArray, ::NoStage, vars; warn::Bool = true) = A
function _inverse!(A::AbstractArray, tr::RowTransform, vars::AbstractVector{Int};
        warn::Bool = true)
    n_out = 0
    for k in eachindex(tr.rows)
        r = findfirst(==(tr.rows[k]), vars)
        r === nothing && continue
        n_out += _untransf_row!(
            selectdim(A, 1, r), InverseFunctions.inverse(tr.fs[k]), tr.s[k])
    end
    warn && n_out > 0 && _warn_outside_image(n_out)
    return A
end

function _warn_outside_image(n::Integer)
    @warn "$n value(s) fell outside the image of a `transform` function and could not " *
          "be mapped back to raw units; they are NaN."
end

# `Propagator(embedding, y)`/`Decoder(embedding, y)` inherit the embedding's transform
function _check_inherited_transform(transform, name::String)
    transform === nothing || throw(ArgumentError(
        "$name(embedding, y) inherits the embedding's fitted `transform` (see " *
        "`embedding.encoder.transform`); set `transform` on `Embedding` instead"))
    return nothing
end
