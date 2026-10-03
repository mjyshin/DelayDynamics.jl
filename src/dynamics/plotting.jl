## Plot recipes ##

"""
    plot(sol::EnsembleDelaySolution; kwargs...)
    plot(sol::DiscreteDelaySolution; kwargs...)

Plot recipe for a delay solution. Requires a plotting package that reads
RecipesBase recipes (Plots.jl).

```julia
plot(sol; var=:y, idxs=nothing, t0=0, sig=(0.5, 0.9), samp=false,
     transform=identity)
```

- `var`: `:y` (data) or `:z` (phase).
- `idxs`: variables to plot. Under `:y`, entries of `sol.idxs` (default all); under `:z`, phase coordinates (default all).
- `t0`: time of the first saved step; the solution is drawn at `t0 .+ sol.t`.
- `sig`: central interval levels drawn as nested quantile ribbons around a median line; `()` draws the median only, `false` neither.
- `samp`: number of trajectories drawn as thin lines, taken from the start of the ensemble; `true` draws all, `false` none.
- `transform`: elementwise map applied before drawing, e.g. an inverse data transform.

!!! note
    `transform` is applied to the median and quantiles after they are computed, so the
    ribbons are exact only for a monotone increasing `transform`.

Each variable gets the palette colour of its index, so the same variable has the same
colour across plots with different `idxs`. A `DiscreteDelaySolution` is drawn as a
one-trajectory ensemble.
"""
@recipe function f(sol::EnsembleDelaySolution; var = :y, idxs = nothing, t0 = 0,
        sig = (0.5, 0.9), samp = false, transform = identity)
    A, rows, names = _plot_vars(sol, var, idxs)
    t = t0 .+ sol.t
    k = _n_samp(samp, size(A, 3))
    L = sig === false ? Float64[] : sort!(Float64[sig...]; rev = true)
    qs = [0.5; (1 .- L) ./ 2; (1 .+ L) ./ 2]
    nL = length(L)

    xguide --> "\$t\$"
    yguide --> "\$\\mathbf{$var}(t)\$"

    for (r, name) in zip(rows, names)
        lab = "\$$(var)_{$name}\$"
        if k > 0
            @series begin
                seriescolor --> name
                linewidth --> 0.5
                linealpha --> 1 / sqrt(k)
                label --> (sig === false ? lab : "")
                Y = [transform.(view(A, r, :, 1:k)); fill(NaN, 1, k)]
                repeat([t; NaN], k), vec(Y)
            end
        end
        sig === false && continue
        # n_t × length(qs); one sort per time step
        Q = transform.(stack(quantile(view(A, r, j, :), qs) for j in axes(A, 2); dims = 1))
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

@recipe function f(sol::DiscreteDelaySolution)
    i = getfield(sol, :_i)
    EnsembleDelaySolution(@view(getfield(sol, :_y)[:, :, i:i]),
        @view(getfield(sol, :_z)[:, :, i:i]), sol.t, sol.idxs)
end

# Number of trajectories drawn by `samp`
function _n_samp(samp, n::Int)
    samp isa Bool && return samp ? n : 0
    0 ≤ samp ≤ n ||
        throw(ArgumentError("samp = $samp outside 0:$n (number of trajectories)"))
    return Int(samp)
end

# Backing array, its rows for `idxs`, and the variable names used for labels and colours
function _plot_vars(sol::EnsembleDelaySolution, var::Symbol, idxs)
    var in (:y, :z) || throw(ArgumentError("var must be :y or :z, got :$var"))
    if var === :y
        names = isnothing(idxs) ? sol.idxs : vcat(idxs)
        for i in names
            i in sol.idxs ||
                throw(ArgumentError("idxs entry $i not in sol.idxs = $(sol.idxs)"))
        end
        return _ydata(sol), [findfirst(==(i), sol.idxs) for i in names], names
    end
    A = _zdata(sol)
    names = isnothing(idxs) ? collect(axes(A, 1)) : vcat(idxs)
    for i in names
        i in axes(A, 1) ||
            throw(ArgumentError("idxs entry $i not in phase rows 1:$(size(A, 1))"))
    end
    return A, names, names
end
