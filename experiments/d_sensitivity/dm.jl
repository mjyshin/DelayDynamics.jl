# DMaps diagnostics. Production config with DMapsReducer() (VariableBandwidth, BGH bandwidth
# selection, k = ⌈√n⌉, component count from a preliminary PCA at pratio 0.9, floor 2).
# Per d: ϵ0 (pilot), ϵ (main), d̂ (BGH intrinsic dimension), k, the kept eigenvalues, the
# leading 6 eigenvalues and gaps (refit with r = 6 on the same input, same defaults), the
# |corr| of each kept eigenvector with each kept eigenvector at d − 1 on the shared training
# times, the GP lengthscales and L. Then the same fits with ϵ fixed at its d = DFIX value.
# Run: julia --project=experiments/d_sensitivity experiments/d_sensitivity/dm.jl YEAR DFIX d...

include(joinpath(@__DIR__, "common.jl"))
using MultivariateStats

const DM = DelayDynamics.DiffusionMaps
gpleaf(dyn, part, role) = getfield(getfield(dyn.propagator, part).propagator.gps_independent[1], role)
fmt(v) = join(round.(v; sigdigits = 3), "/")

function find_dmap(x, depth = 0)
    x isa DM.DiffusionMap && return x
    depth > 6 && return nothing
    if x isa AbstractVector
        for e in x
            r = find_dmap(e, depth + 1)
            r === nothing || return r
        end
    elseif isstructtype(typeof(x)) && parentmodule(typeof(x)) in (DelayDynamics, DM)
        for f in fieldnames(typeof(x))
            isdefined(x, f) || continue
            r = find_dmap(getfield(x, f), depth + 1)
            r === nothing || return r
        end
    end
    return nothing
end

function main(year, dfix, ds; N = 1000)
    data = flu_data()
    out = DataFrame()
    prevΨ = nothing
    ϵfix = nothing
    for arm in ("auto", "fixed_eps")
        prevΨ = nothing
        for d in ds
            red = arm == "auto" ? DMapsReducer() : DMapsReducer(kwargs = (ϵ = ϵfix,))
            t = @elapsed dyn = fit_dyn(data, year, d; reduce_delay = red)
            m = find_dmap(dyn.embedding)
            arm == "auto" && d == dfix && (ϵfix = Float64(m.ϵ))
            m6 = MultivariateStats.fit(DM.VariableBwDiffusionMap, m.X, 6; ϵ = arm == "auto" ? nothing : ϵfix)
            λ6 = m6.λ
            corrs = ""
            if prevΨ !== nothing
                n = size(m.Ψ, 1)
                A, B = m.Ψ, prevΨ[(end - n + 1):end, :]          # shared times t = d..n_tr
                C = [cor(A[:, i], B[:, j]) for i in axes(A, 2), j in axes(B, 2)]
                corrs = join([join(round.(C[i, :]; digits = 2), ",") for i in axes(C, 1)], " ; ")
            end
            prevΨ = m.Ψ
            r, _ = season_scores(dyn, data, year; N)
            push!(out, (; year, arm, d, L = mean(r.wis), ϵ0 = m.ϵ0, ϵ = m.ϵ, d_hat = m.d, k = m.n_neighbors,
                n_out = m.n_out, λ = fmt(m.λ), λ6 = fmt(λ6), gaps = fmt(λ6[1:(end - 1)] .- λ6[2:end]),
                corr_prev = corrs, l_delta = fmt(gpleaf(dyn, :delta, :signal).θ.l),
                l_value = fmt(gpleaf(dyn, :value, :signal).θ.l), t_fit = t))
            println(out[end, :]); flush(stdout)
        end
    end
    CSV.write(joinpath(RESULTS, "dm_$(year).csv"), out)
end


main(parse(Int, ARGS[1]), parse(Int, ARGS[2]), parse.(Int, ARGS[3:end]))
