## Plot recipes ##

const _INTERVALS = (0.5, 0.9)

"""
    plot(sol::EnsembleDelaySolution[, var]; kwargs...)
    plot(sol::DelaySolution[, var]; kwargs...)

Plot recipe for a delay solution. Requires a plotting package that reads
RecipesBase recipes (Plots.jl).

```julia
plot(sol, var=:y; idxs=nothing, t0=0, intervals=(0.5, 0.9), samples=false,
     transform=identity)
```

- `var`: `:y` (data, the default) or `:z` (phase).
- `idxs`: variables to plot. Under `:y`, entries of `sol.save_idxs` (default all); under `:z`, phase coordinates (default all).
- `t0`: offset added to the time axis; the solution is drawn at `t0 .+ sol.t`. `solve` already
  returns `sol.t` in `tspan` time.
- `intervals`: coverages of the central intervals drawn as nested quantile ribbons around a median line; `true` uses the default `(0.5, 0.9)`, `()` draws the median only, `false` neither. Under `:y`, the quantiles come from a recorded predictive where `sol` has one (see `trajectory`'s `save_predictive`); `transform` must then be monotone.
- `samples`: number of trajectories drawn as thin lines, taken from the start of the ensemble; `true` draws all, `false` none.
- `transform`: elementwise map applied to every trajectory before the median and quantiles are taken. Solutions are already in raw units (see `Embedding`'s `transform`), so this is for display only, e.g. `log10`.

Each variable gets the palette colour of its index, so the same variable has the same
colour across plots with different `idxs`. A `DelaySolution` is drawn as a
one-trajectory ensemble.
"""
@recipe f(sol::EnsembleDelaySolution) = (sol, :y)

@recipe function f(sol::EnsembleDelaySolution, var::Symbol; idxs = nothing, t0 = 0,
        intervals = _INTERVALS, samples = false, transform = identity)
    A, rows, names = _plot_vars(sol, var, idxs)
    t = t0 .+ sol.t
    k = _n_samples(samples, size(A, 3))
    intervals === true && (intervals = _INTERVALS)
    L = intervals === false ? Float64[] : sort!(Float64[intervals...]; rev = true)
    qs = [0.5; (1 .- L) ./ 2; (1 .+ L) ./ 2]
    nL = length(L)
    # Quantiles from a recorded predictive, at the ascending levels `τ`, in `qs` order
    τ = sort(unique(qs))
    Qy = var === :y && sol.predictive !== nothing && intervals !== false ?
         _map_quantiles(transform, _y_quantiles(sol, τ))[:, :, indexin(qs, τ)] : nothing

    xguide --> "\$t\$"
    yguide --> "\$\\mathbf{$var}(t)\$"

    for (r, name) in zip(rows, names)
        lab = "\$$(var)_{$name}\$"
        Y = transform.(view(A, r, :, :))
        if k > 0
            @series begin
                seriescolor --> name
                linewidth --> 0.5
                linealpha --> 1 / sqrt(k)
                label --> (intervals === false ? lab : "")
                repeat([t; NaN], k), vec([view(Y, :, 1:k); fill(NaN, 1, k)])
            end
        end
        intervals === false && continue
        # n_t × length(qs); one sort per time step
        Q = Qy === nothing ?
            stack(quantile(view(Y, j, :), qs) for j in axes(Y, 1); dims = 1) :
            Qy[r, :, :]
        m = Q[:, 1]
        for i in 1:nL
            @series begin
                seriescolor --> name
                linewidth := 0
                fillalpha --> 1 / (nL + 1)
                ribbon := (m .- Q[:, 1 + i], Q[:, 1 + nL + i] .- m)
                label := ""
                t, m
            end
        end
        @series begin
            seriescolor --> name
            linewidth --> 2
            label --> lab
            t, m
        end
    end
end

@recipe f(sol::DelaySolution) = (sol, :y)

@recipe function f(sol::DelaySolution, var::Symbol)
    as3(X) = reshape(permutedims(Matrix(X)), dimension(X), length(X), 1)
    EnsembleDelaySolution(as3(sol.y), as3(sol.z), sol.t, sol.save_idxs), var
end

"""
    plot(emb::Embedding; idxs=1:min(P, 3), t0=0, tgrad=false, talpha=false, tarrow=false)

Plot recipe for the phase-space embedding `emb.z`.

- `idxs`: one phase coordinate draws ``z_i`` against ``t``; two or three draw a 2D or 3D phase-space path.
- `t0`: time of the last sample, where `plot(sol; t0)` starts a forecast from it.
- `tgrad`: colour the line by ``t``, with a colour bar; `true` uses the default gradient, or pass one such as `:viridis` or `cgrad(:viridis, rev = true)`. A `line_z` you pass replaces ``t``.
- `talpha`: fade the line from transparent to opaque as ``t`` increases.
- `tarrow`: share of the segments of a 2D or 3D path, evenly spaced, that get an arrowhead in the direction of ``t``; `true` is all, or pass a number from 0 to 1. Each head takes its segment's colour, alpha and width. In 3D they face the `camera`.
"""
@recipe function f(emb::Embedding; idxs = nothing, t0 = 0,
        tgrad = false, talpha = false, tarrow = false)
    _check_trained(emb, "plot")
    idxs = [something(idxs, 1:min(dimension(emb.z), 3))...]
    1 ≤ length(idxs) ≤ 3 ||
        throw(ArgumentError("idxs must name 1, 2 or 3 phase coordinates, got $idxs"))
    tarrow isa Real && 0 ≤ tarrow ≤ 1 ||
        throw(ArgumentError("tarrow must be a Bool or a number from 0 to 1, got $tarrow"))
    iszero(tarrow) || length(idxs) > 1 ||
        throw(ArgumentError("tarrow needs 2 or 3 phase coordinates, got idxs = $idxs"))
    guides = ["\$z_{$i}(t)\$" for i in idxs]
    label --> ""
    t = t0 .+ ((1 - length(emb.z)):0)
    # Plots styles segment k (points k, k+1) by entry k; take each segment's midpoint time
    tmid = [t[1:(end - 1)] .+ 0.5; t[end]]
    zs = Tuple(emb.z[:, i] for i in idxs)
    n = round(Int, tarrow * (length(emb.z) - 1))
    n > 0 && ((hz, hk) = _arrowheads(zs, n, get(plotattributes, :camera, (30, 30))))
    if tgrad !== false
        if !haskey(plotattributes, :line_z)
            line_z --> tmid
            clims --> (t[1], t[end])
            colorbar_title --> "\$t\$"
        end
        tgrad === true || (seriescolor --> tgrad)
    end
    talpha && (linealpha --> (tmid .- t[1]) ./ (t[end] - t[1]))
    if length(idxs) == 1
        xguide --> "\$t\$"
        yguide --> guides[1]
        tgrad === false && (seriescolor --> idxs[1])
        t, emb.z[:, idxs[1]]
    else
        xguide --> guides[1]
        yguide --> guides[2]
        length(idxs) == 3 && (zguide --> guides[3])
        if n == 0
            zs
        else
            @series begin
                zs
            end
            # Not primary: the heads take the colour of the line drawn before them
            primary := false
            label := ""
            # Plots cycles a short per-point vector, so index it the same way
            for key in (:line_z, :linealpha, :linewidth, :linecolor, :linestyle)
                v = get(plotattributes, key, nothing)
                v isa AbstractVector && (plotattributes[key] = v[mod1.(hk, length(v))])
            end
            length(idxs) == 2 && (arrow := :closed)
            hz
        end
    end
end

# Arrowheads at the midpoints of `n` evenly spaced segments of the path `zs`, as a path and
# the index of the segment each of its points belongs to. A 2D head is a vanishing segment for the `arrow`
# attribute. GR draws no arrowheads in 3D, so a 3D head is a filled triangle in axis-range
# units, in the plane facing `camera = (azimuth, elevation)`.
function _arrowheads(zs, n, camera; len = 0.04, half = deg2rad(20), m = 9)
    D, N = length(zs), length(zs[1])
    P = reduce(hcat, zs)'
    r = [(s = maximum(x) - minimum(x); s > 0 ? s : one(s)) for x in zs]
    az, el = deg2rad.(camera)
    eye = [cos(el) * sin(az), -cos(el) * cos(az), sin(el)]
    out, ks = Vector{Float64}[], Int[]
    for k in unique(round.(Int, (1:n) .* (N - 1) ./ n))
        d = P[:, k + 1] .- P[:, k]
        iszero(d) && continue
        tip = (P[:, k] .+ P[:, k + 1]) ./ 2
        head = if D == 2
            [tip, tip .+ 1e-6 .* d]
        else
            u = LinearAlgebra.normalize(d ./ r)
            w = LinearAlgebra.cross(u, eye)
            # Head pointing along the view: any perpendicular will do
            LinearAlgebra.norm(w) < 1e-6 &&
                (w = LinearAlgebra.cross(u, 1:3 .== argmin(abs.(u))))
            w = LinearAlgebra.normalize(w)
            base(s) = tip .- len .* r .* (cos(half) .* u .+ s * sin(half) .* w)
            # Filled by a zigzag between the tip and points across the base
            reduce(vcat, [[base(s), tip] for s in range(-1, 1; length = m)])[1:(end - 1)]
        end
        append!(out, head, [fill(NaN, D)])
        append!(ks, fill(k, length(head) + 1))
    end
    H = reduce(hcat, out)
    return Tuple(H[i, :] for i in 1:D), ks
end

# Number of trajectories drawn by `samples`
function _n_samples(samples, n::Int)
    samples isa Bool && return samples ? n : 0
    0 ≤ samples ≤ n ||
        throw(ArgumentError("samples = $samples outside 0:$n (number of trajectories)"))
    return Int(samples)
end

# Backing array, its rows for `idxs`, and the variable names used for labels and colours
function _plot_vars(sol::EnsembleDelaySolution, var::Symbol, idxs)
    var in (:y, :z) || throw(ArgumentError("var must be :y or :z, got :$var"))
    if var === :y
        names = isnothing(idxs) ? sol.save_idxs : [idxs...]
        for i in names
            i in sol.save_idxs || throw(ArgumentError(
                "idxs entry $i not in sol.save_idxs = $(sol.save_idxs)"))
        end
        return _ydata(sol), [findfirst(==(i), sol.save_idxs) for i in names], names
    end
    A = _zdata(sol)
    names = isnothing(idxs) ? collect(axes(A, 1)) : [idxs...]
    for i in names
        i in axes(A, 1) ||
            throw(ArgumentError("idxs entry $i not in phase rows 1:$(size(A, 1))"))
    end
    return A, names, names
end
