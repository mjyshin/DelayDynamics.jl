include(joinpath(pwd(), "experiments/forecast_calibration/phase0.jl"))
using DelayDynamics: build_initial_state, _untransformed
const HG = DelayDynamics.HeteroscedasticGPs
data = paper_data()
full = [s for s in unique(data.season) if count(==(s), data.season) == 52]
q = epidemic_threshold(data, full)
for d in (2, 4, 12)
    train = findall(<(20), data.season)
    Ytr = Float32.(hcat(data.y_obs[train], data.w[train]))
    dyn = Dynamics(StateSpaceSet(Ytr), d; delay = 1, reduce_delay = PCAReducer(pratio = 0.9),
        transform = 1 => log, prop_space = DataSpace(propagate = 1))
    prop = _untransformed(dyn.propagator)
    d == 2 && println(typeof(prop).name, " ", typeof(prop.value.propagator.gps_independent))
    origins = [i for i in eachindex(data.t) if data.season[i] ≥ 20 && data.y_true[i] ≥ q && i + 4 ≤ length(data.t)]
    sh = Float64[]; shmix = Float64[]; vf = Float64[]; ve = Float64[]; vb = Float64[]
    Ytest = Float32[0.01 0.01*ℯ; 1 1]; Ut = DelayDynamics._forward(dyn.transform, Ytest); sc = (Ut[1,2]-Ut[1,1])^2
    println("var scale (u per log) = ", sc)
    for k in origins
        Yu = DelayDynamics._forward(dyn.transform, Float32.(vcat(data.y_obs[1:k]', data.w[1:k]')))
        u = build_initial_state(dyn, Yu)
        x = u.Z_buf[:, end]
        X = ColVecs(reshape(x, :, 1))
        mus = Float64[]; fs = Float64[]; es = Float64[]
        for (name, sub) in ((:v, prop.value), (:d, prop.delta))
            gp = only(sub.propagator.gps_independent)
            gp = hasproperty(gp, :models) ? only(gp.models) : gp
            fvar = only(var(gp.signal.ρ(X, 1f-10)))
            evar = only(HG._noise_var(gp, X))
            m = only(mean(gp.signal.ρ(X, 1f-10)))
            push!(mus, name == :d ? m + Yu[1, end] : m); push!(fs, fvar); push!(es, evar)
        end
        bvar = (mus[1] - mus[2])^2 / 4
        fs ./= sc; es ./= sc; bvar /= sc
        push!(sh, mean(fs) / (mean(fs) + mean(es))); push!(vf, mean(fs)); push!(ve, mean(es)); push!(vb, bvar)
        push!(shmix, (mean(fs) + bvar) / (mean(fs) + mean(es) + bvar))
    end
    println("d=$d n=$(length(origins)) sd_f=$(round(sqrt(mean(vf));digits=3)) sd_eps=$(round(sqrt(mean(ve));digits=3)) sd_between=$(round(sqrt(mean(vb));digits=3)) share_f=$(round(mean(sh);digits=2)) share_f+between=$(round(mean(shmix);digits=2))")
    flush(stdout)
end
