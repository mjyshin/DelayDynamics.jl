## Delay-dimension selection by GP evidence ##

"""
    DimensionSearch

Supertype for the search strategies of [`select_d`](@ref): [`DoublingSearch`](@ref) and
[`GridSearch`](@ref).
"""
abstract type DimensionSearch end

"""
    DoublingSearch(; d_max=nothing)

Search `d = 2, 4, 8, …` (capped at `d_max`) until doubling no longer improves the evidence, then bisect over the
integers inside the last doubling [1]. `d = 1` (no delay embedding) is never fitted. `d_max` caps the search and fixes the common target
set; `nothing` uses `min(24, N ÷ 10)` for `N` time points.

[1] - J. L. Bentley and A. C.-C. Yao. "An almost optimal algorithm for unbounded
searching". Information Processing Letters 5(3), 82–87. 1976.
"""
struct DoublingSearch <: DimensionSearch
    d_max::Union{Nothing, Int}
    function DoublingSearch(d_max::Union{Nothing, Int})
        isnothing(d_max) || d_max ≥ 2 ||
            throw(ArgumentError("DoublingSearch needs d_max ≥ 2, got $d_max"))
        return new(d_max)
    end
end
DoublingSearch(; d_max::Union{Nothing, Int} = nothing) = DoublingSearch(d_max)

"""
    GridSearch(ds)

Fit every `d` in `ds` and return the smallest that ties with the best.
"""
struct GridSearch <: DimensionSearch
    ds::Vector{Int}
    function GridSearch(ds)
        v = sort(unique(collect(Int, ds)))
        isempty(v) && throw(ArgumentError("GridSearch needs at least one d"))
        first(v) ≥ 1 || throw(ArgumentError("GridSearch needs every d ≥ 1, got $v"))
        return new(v)
    end
end

"""
    DimensionSelection

Result of [`select_d`](@ref). Fields:
- `d`: the selected delay dimension.
- `ds`: every fitted `d`, sorted.
- `score`: mean log predictive density per scored point for each `d` in `ds`.
- `gain`, `se`: mean per-point gain of the reference over each `d`, and its standard error.
- `reference`: the best-scoring `d`, which the others are compared with.
- `n_train`, `n_scored`: target points used to fit the hyperparameters, and points scored.
- `plateau`: `false` if the score still rose at the largest `d` allowed.
- `terms`: per-point log predictive densities for each `d` (summed over `vars`).
- `θ`: fitted hyperparameters `(σ, l, ϵ)` per `d`, one per forecast variable. A very large
  lengthscale in `l` marks a lag the GP does not use.
"""
struct DimensionSelection
    d::Int
    ds::Vector{Int}
    score::Vector{Float64}
    gain::Vector{Float64}
    se::Vector{Float64}
    reference::Int
    n_train::Int
    n_scored::Int
    plateau::Bool
    terms::Dict{Int, Vector{Float64}}
    θ::Dict{Int, Vector{NamedTuple}}
end

function Base.show(io::IO, ::MIME"text/plain", s::DimensionSelection)
    print(io, "DimensionSelection: d = $(s.d) (reference d = $(s.reference), ",
        "$(s.n_scored) scored points", s.plateau ? ")" : ", no plateau)")
    for (d, sc, g, se) in zip(s.ds, s.score, s.gain, s.se)
        print(io, "\n  d = ", lpad(d, 3), ": score/pt ", round(sc; sigdigits = 5),
            ", gain/pt of reference ", round(g; sigdigits = 3), " ± ", round(se; sigdigits = 3),
            d == s.d ? "  ←" : "")
    end
end

"""
    select_d(y, τ=1; search=DoublingSearch(), delay=all variables, vars=nothing,
             kernel=Matern52Kernel(), tie_floor=1e-4, θ_init=NamedTuple(),
             iterations=1_000, g_tol=nothing, optimizer=nothing, backend=nothing,
             δ=1e-9, δ_max=1e-3, verbose=false) -> DimensionSelection

Select the delay dimension `d` from training data alone: the smallest `d` whose one-step
predictive score ties with the best `d` within one standard error.

Each candidate is a selection model, not a forecast model: raw delay windows (no
reducer), one-step `DeltaMode` targets of `vars`, and a `Homoscedastic()` GP per variable.
Its hyperparameters are fitted on the first half of the target points. With them fixed, the
second half is scored by its one-step log predictive densities, each conditioned on every
earlier point [1]. Every candidate uses the same target points: those with a complete
window at the largest `d` allowed. Two candidates tie when the mean per-point gain is at
most `max(SE, tie_floor)`, with a Bartlett-kernel long-run SE and the bandwidth of [2].

- `search`: [`DoublingSearch`](@ref) (default) or [`GridSearch`](@ref).
- `delay`, `vars`: which variables are delay embedded, and which are forecast targets
  (`nothing` = all). Other variables enter as one undelayed input each, as in
  [`Embedding`](@ref).
- `kernel`, `θ_init`, `iterations`, `g_tol`, `optimizer`, `backend`, `δ`, `δ_max`: GP
  training, as in [`Propagator`](@ref).

!!! note
    This is an exploratory heuristic. Its selection model differs from a deployed model
    (reducer, heteroscedastic noise, several lags, rollouts), and on short or
    non-stationary series the selected `d` can change with the training window. For a
    thorough choice, run a time-series cross-validation that fits the context, for
    example expanding windows with weights for distribution shift and [`wis`](@ref)
    averaged over several horizons.

!!! warning
    Target points with a `NaN` anywhere in their window at the largest allowed `d` are
    left out for every candidate. If the score still rises at the largest `d` allowed,
    `select_d` warns (`plateau = false`).

[1] - A. P. Dawid. "Statistical theory: the prequential approach". Journal of the Royal
Statistical Society A 147(2), 278–292. 1984.

[2] - D. W. K. Andrews. "Heteroskedasticity and autocorrelation consistent covariance
matrix estimation". Econometrica 59(3), 817–858. 1991.
"""
function select_d(
        y::_Target,
        τ::Int = 1;
        search::DimensionSearch = DoublingSearch(),
        delay::Union{Nothing, Int, AbstractVector{Int}} = 1:_target_dim(y),
        vars::Union{Nothing, Int, AbstractVector{Int}} = nothing,
        kernel::Kernel = Matern52Kernel(),
        tie_floor::Real = 1.0e-4,
        θ_init::NamedTuple = NamedTuple(),
        iterations::Int = 1_000,
        g_tol::Union{Nothing, Real} = nothing,
        optimizer = nothing,
        backend = nothing,
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        verbose::Bool = false
)
    τ ≥ 1 || throw(ArgumentError("select_d needs τ ≥ 1, got $τ"))
    Y = _targets_to_colmajor(y)
    I, N = size(Y)
    all_vars = _resolve_vars(Y, vars)
    all(1 .≤ all_vars .≤ I) ||
        throw(ArgumentError("each vars index must satisfy 1 ≤ v ≤ $I, got $all_vars"))
    delay_v = _normalise_delay(delay, I)
    isempty(delay_v) && throw(ArgumentError("select_d needs at least one delayed variable"))
    d_max = _search_d_max(search, N)
    d_max ≥ 2 || throw(ArgumentError(
        "select_d needs d_max ≥ 2; the series ($N points) is too short for the default"))

    # One embedding at d_max: every candidate's window is a row subset of it
    emb = Embedding(ColVecs(Y), d_max, τ; delay = delay_v, reducer_delay = nothing)
    Z = Matrix(Matrix(emb.z)')
    n′ = size(Z, 2)
    Ya = Y[:, (N - n′ + 1):N]
    targets = _lag_target(DeltaMode(), Ya, all_vars, 1, n′)
    keep = findall(_finite_pair_mask(Z[:, 1:(n′ - 1)], targets, "select_d target points"))
    n_fit = length(keep)
    n_train = n_fit ÷ 2
    n_scored = n_fit - n_train
    n_scored ≥ 30 || throw(ArgumentError(
        "select_d needs ≥ 30 scored points (half of $n_fit complete target points)"))

    fit_kw = (; kernel, iterations, g_tol, δ, δ_max)
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(backend) || (fit_kw = merge(fit_kw, (; backend)))
    rows(d) = _window_rows(I, delay_v, d, d_max)
    fits = Dict{Int, Any}()

    function fit!(d)
        haskey(fits, d) && return fits[d]
        X = Z[rows(d), keep]
        Xtr = ColVecs(X[:, 1:n_train])
        smaller = filter(<(d), collect(keys(fits)))
        gps = map(eachindex(all_vars)) do v
            t = targets[v, keep]
            gp = fit(AbstractHomoscedasticGP, Xtr, t[1:n_train]; θ_init, fit_kw...)
            if !isempty(smaller)
                prev = fits[maximum(smaller)].gps[v]
                if gp.lml < prev.lml + n_train * tie_floor
                    warm = fit(AbstractHomoscedasticGP, Xtr, t[1:n_train];
                        θ_init = _warm_θ(prev, t[1:n_train], rows(d), rows(maximum(smaller))),
                        fit_kw...)
                    warm.lml > gp.lml && (gp = warm)
                end
            end
            gp
        end
        terms = sum(eachindex(all_vars)) do v
            _frozen_terms(kernel, gps[v].θ, ColVecs(X), targets[v, keep], δ_max)[(n_train + 1):end]
        end
        verbose && @info "select_d: d = $d, score/pt = $(round(mean(terms); sigdigits = 5))"
        return fits[d] = (; terms = Vector{Float64}(terms), gps)
    end

    tie(a, b) = _tie(fits[a].terms, fits[b].terms, tie_floor)
    d, reference, plateau = _search(search, fit!, tie, fits, d_max)
    plateau || @warn "select_d: the score still rises at d_max = $d_max; raise d_max " *
          "to search further."
    _check_monotone(fits)
    verbose && @info "select_d: d = $d (reference d = $reference)"

    ds = sort(collect(keys(fits)))
    cmp = [_gain_se(fits[k].terms, fits[reference].terms) for k in ds]
    return DimensionSelection(d, ds, [mean(fits[k].terms) for k in ds], first.(cmp),
        last.(cmp), reference, n_train, n_scored, plateau,
        Dict(k => fits[k].terms for k in ds),
        Dict(k => NamedTuple[(σ = gp.θ.σ, l = gp.θ.l, ϵ = gp.θ.ϵ) for gp in fits[k].gps]
        for k in ds))
end

_target_dim(y::AbstractVector{<:Union{Missing, Real}}) = 1
_target_dim(y) = dimension(y)

_search_d_max(s::DoublingSearch, N::Int) = something(s.d_max, min(24, N ÷ 10))
_search_d_max(s::GridSearch, ::Int) = maximum(s.ds)

# Rows of the d_max delay embedding that form the d embedding (most recent d lags of each
# delayed block, oldest first, as written by `delay_embed!`; undelayed rows pass through)
function _window_rows(dim_data::Int, delay::Vector{Int}, d::Int, d_max::Int)
    out = Int[]
    row = 0
    for i in 1:dim_data
        if i in delay
            append!(out, (row + d_max - d + 1):(row + d_max))
            row += d_max
        else
            push!(out, row + 1)
            row += 1
        end
    end
    return out
end

# Start from a smaller fit: copy its lengthscales, with the added lags switched off
function _warm_θ(gp, t, rows_new, rows_old)
    s = std(t)
    s = iszero(s) ? one(s) : s
    l = [(k = findfirst(==(r), rows_old); isnothing(k) ? 1.0e4 : gp.θ.l[k])
         for r in rows_new]
    return (σ = gp.θ.σ / s, l = l, ϵ = gp.θ.ϵ / s)
end

# One-step log predictive densities of all targets, in time order, at fixed θ
function _frozen_terms(kernel, θ, X, t, δ_max)
    ρ, _ = HeteroscedasticGPs._fit_with_jitter(zero(δ_max), δ_max) do δ
        HeteroscedasticGPs.build_post(kernel, θ, X, t, δ)
    end
    return HeteroscedasticGPs._prequential_terms(ρ, t, θ.m)
end

# Mean per-point gain of `b` over `a`, and its long-run standard error
function _gain_se(a::AbstractVector, b::AbstractVector)
    Δ = b .- a
    allequal(Δ) && return first(Δ), 0.0           # Andrews' bandwidth is 0/0 here
    Ω = only(aVar(Bartlett{Andrews}(), reshape(Δ, :, 1)))
    return mean(Δ), sqrt(max(Ω, 0.0) / length(Δ))
end

function _tie(a::AbstractVector, b::AbstractVector, tie_floor::Real)
    g, se = _gain_se(a, b)
    return g ≤ max(se, tie_floor)
end

_best(fits) = argmax(k -> mean(fits[k].terms), collect(keys(fits)))

function _search(s::GridSearch, fit!, tie, fits, _)
    foreach(fit!, s.ds)
    ref = _best(fits)
    d = first(k for k in s.ds if tie(k, ref))
    return d, ref, ref < maximum(s.ds) || tie(s.ds[max(end - 1, 1)], ref)
end

function _search(::DoublingSearch, fit!, tie, fits, d_max)
    d = 2
    fit!(d)
    while d < d_max
        u = min(2d, d_max)
        fit!(u)
        tie(d, u) && break
        d = u
    end
    ref = _best(fits)
    fitted = sort(collect(keys(fits)))
    hi = first(k for k in fitted if tie(k, ref))
    below = filter(<(hi), fitted)
    lo = isempty(below) ? 1 : maximum(below)    # lo = 1 is never fitted: it counts as "below"
    while hi - lo > 1
        mid = (lo + hi) ÷ 2
        fit!(mid)
        tie(mid, ref) ? (hi = mid) : (lo = mid)
    end
    below_max = filter(<(d_max), fitted)
    plateau = ref < d_max || (!isempty(below_max) && tie(maximum(below_max), ref))
    return hi, ref, plateau
end

# The training evidence should not fall as d grows (nested models)
function _check_monotone(fits)
    ks = sort(collect(keys(fits)))
    lml(k) = sum(gp.lml for gp in fits[k].gps)
    for (i, a) in enumerate(ks), b in ks[(i + 1):end]

        lml(b) < lml(a) - 1 &&
            @warn "select_d: the d = $b fit has a lower training evidence than d = $a; " *
                  "the larger fit may be a poor local optimum." maxlog=1
    end
end
