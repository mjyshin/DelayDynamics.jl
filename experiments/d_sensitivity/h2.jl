# H2: continuous window length. Replace (PC1, PC2) by the level and the slope of a box window
# of continuous length L_w (weights 1 on lags 0..⌊L_w⌋−1 and L_w − ⌊L_w⌋ on lag ⌊L_w⌋;
# level = weighted mean, slope = weighted least-squares slope). GP inputs
# [u, level, slope, week], each z-scored on the training rows; training rows t ≥ 8 for every
# L_w (fixed n). Arms: every GP frozen at θ̂ of the production fit at d_ref (lengthscales
# mapped u→u, PC1→level, PC2→slope, week→week), and a free refit per L_w.
# Rollout: own code with the package's Mixture rule (delta or value GP with probability 1/2
# per step and trajectory; draw from HGP._point_dists). Check: the same rollout on the
# production GPs with the production inputs (an affine map of the window, fit by least
# squares) must give the E0 L.
# Run: julia --project=experiments/d_sensitivity experiments/d_sensitivity/h2.jl YEAR dref...

include(joinpath(@__DIR__, "common.jl"))

gpleaf(dyn, part, role) = getfield(getfield(dyn.propagator, part).propagator.gps_independent[1], role)
gpso(dyn, part) = getfield(dyn.propagator, part).propagator.gps_independent[1]
const TMIN = 8

function boxfeat(u, t, Lw)
    m = floor(Int, Lw)
    a = [j < m ? 1.0 : Lw - m for j in 0:m]
    a[end] == 0 && pop!(a)
    x = -(0:(length(a) - 1))
    v = [u[t - j] for j in 0:(length(a) - 1)]
    W = sum(a)
    lev = sum(a .* v) / W
    xm = sum(a .* x) / W
    slope = sum(a .* (x .- xm) .* (v .- lev)) / sum(a .* (x .- xm) .^ 2)
    return lev, slope
end

# Raw feature function t ↦ inputs (before z-scoring), on a u history and week series
struct Feat
    f::Function                  # (u, w, t) -> Vector{Float64}
    μ::Vector{Float64}
    s::Vector{Float64}
end
function Feat(f, data, rows)
    F = reduce(hcat, f(data.u, data.w, t) for t in rows)
    return Feat(f, vec(mean(F; dims = 2)), vec(std(F; dims = 2)))
end
(φ::Feat)(u, w, t) = (φ.f(u, w, t) .- φ.μ) ./ φ.s

box(Lw, week) = (u, w, t) -> (b = boxfeat(u, t, Lw); [u[t], b[1], b[2], weekcov(w[t], week)])

function rollout(gd, gv, φ, data, k, N; rng)
    U = zeros(k + H, N)
    U[1:k, :] .= data.u[1:k]
    for j in 1:H
        t = k + j - 1
        X = Float32.(reduce(hcat, φ(view(U, :, n), data.w, t) for n in 1:N))
        dd = HGP._point_dists(gd, X)
        dv = HGP._point_dists(gv, X)
        for n in 1:N
            U[t + 1, n] = rand(rng) < 0.5 ? U[t, n] + rand(rng, dd[n]) : rand(rng, dv[n])
        end
    end
    return U[(k + 1):(k + H), :]
end

function score_L(gd, gv, φ, data, year; N)
    w = Float64[]
    for k in flu_origins(data, season_name(year))
        U = rollout(gd, gv, φ, data, k, N; rng = Xoshiro(hash(k)))
        append!(w, DelayDynamics.wis(exp.(data.u[(k + 1):(k + H)]), exp.(U)))
    end
    return mean(w)
end

function fit_pair(φ, data, rows; θ = nothing)
    X = Float32.(reduce(hcat, φ(data.u, data.w, t) for t in rows))
    yd = Float32.(data.u[rows .+ 1] .- data.u[rows])
    yv = Float32.(data.u[rows .+ 1])
    it = θ === nothing ? 1000 : 0
    st(p, r) = θ === nothing ? [NamedTuple()] : [θ[(p, r)]]
    gd, _ = fit_imlhgp(X, yd; starts1 = st(:delta, :signal), starts2 = st(:delta, :noise), iterations = it)
    gv, _ = fit_imlhgp(X, yv; starts1 = st(:value, :signal), starts2 = st(:value, :noise), iterations = it)
    return gd, gv
end

fmt(v) = join(round.(v; sigdigits = 3), "/")

function main(year, drefs; N = 1000, grid = 2.0:0.5:8.0)
    data = flu_data()
    n_tr = findfirst(==(season_name(year)), data.season) - 1
    rows = TMIN:(n_tr - 1)
    out = DataFrame()
    for dr in drefs
        dyn = fit_dyn(data, year, dr)
        # check: production GPs, production inputs as an affine map of (window, week)
        g = gpleaf(dyn, :delta, :signal)
        ts = dr .+ (0:(size(g.X, 2) - 1))
        A = reduce(hcat, [data.u[t - j] for j in 0:(dr - 1)] for t in ts)'
        B = hcat(A, data.w[ts], ones(length(ts)))
        M = B \ Float64.(g.X')
        res = maximum(abs, B * M .- g.X')
        φp = Feat((u, w, t) -> vec([[u[t - j] for j in 0:(dr - 1)]; w[t]; 1.0]' * M), zeros(4), ones(4))
        Lc = score_L(gpso(dyn, :delta), gpso(dyn, :value), φp, data, year; N)
        push!(out, (; year, dref = dr, arm = "check", Lw = Float64(dr), L = Lc, l_delta = "affine residual $(round(res; sigdigits = 2))"))
        println(out[end, :]); flush(stdout)
        θ = Dict((p, r) => θstd(gpleaf(dyn, p, r)) for p in (:delta, :value), r in (:signal, :noise))
        for Lw in grid
            φ = Feat(box(Lw, :raw), data, rows)
            gd, gv = fit_pair(φ, data, rows; θ)
            push!(out, (; year, dref = dr, arm = "frozen", Lw, L = score_L(gd, gv, φ, data, year; N), l_delta = fmt(gd.signal.θ.l)))
            println(out[end, :]); flush(stdout)
        end
    end
    for Lw in grid
        φ = Feat(box(Lw, :raw), data, rows)
        gd, gv = fit_pair(φ, data, rows)
        push!(out, (; year, dref = 0, arm = "free", Lw, L = score_L(gd, gv, φ, data, year; N),
            l_delta = fmt(gd.signal.θ.l) * " | v " * fmt(gv.signal.θ.l)))
        println(out[end, :]); flush(stdout)
    end
    CSV.write(joinpath(RESULTS, "h2_$(year).csv"), out)
end

main(parse(Int, ARGS[1]), parse.(Int, ARGS[2:end]))
