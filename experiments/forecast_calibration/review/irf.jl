include(joinpath(pwd(), "experiments/forecast_calibration/phase0.jl"))
using DelayDynamics: build_initial_state, _untransformed
const HG = DelayDynamics.HeteroscedasticGPs
data = paper_data()
full = [s for s in unique(data.season) if count(==(s), data.season) == 52]
q = epidemic_threshold(data, full)
function means(dyn, k; nudge = 0.0, seed = 1, N = 300)
    y = copy(data.y_obs[1:k]); y[end] *= exp(nudge)
    Y0 = Float32.(hcat(y, data.w[1:k])); Yt = fill(Float32(NaN), 4, 2); Yt[:, 2] .= data.w[(k+1):(k+4)]
    sys = DynamicalSystem(dyn, StateSpaceSet(Y0); yt = StateSpaceSet(Yt), rng = Xoshiro(seed))
    A = Array(trajectory(sys, 4; trajectories = N).y)
    return log.(A[1, 2:5, :])
end
function fshare(dyn, prop, hist)
    Yu = DelayDynamics._forward(dyn.transform, Float32.(hist))
    x = build_initial_state(dyn, Yu).Z_buf[:, end]; X = ColVecs(reshape(x, :, 1))
    fs = 0.0; es = 0.0
    for sub in (prop.value, prop.delta)
        gp = only(sub.propagator.gps_independent)
        fs += only(var(gp.signal.ρ(X, 1f-10))) / 2; es += only(HG._noise_var(gp, X)) / 2
    end
    return fs, es
end
for d in (2, 4, 12)
    train = findall(<(20), data.season)
    Ytr = Float32.(hcat(data.y_obs[train], data.w[train]))
    dyn = Dynamics(StateSpaceSet(Ytr), d; delay = 1, reduce_delay = PCAReducer(pratio = 0.9),
        transform = 1 => log, prop_space = DataSpace(propagate = 1))
    prop = _untransformed(dyn.propagator)
    origins = [i for i in eachindex(data.t) if data.season[i] ≥ 20 && data.y_true[i] ≥ q && i + 4 ≤ length(data.t)]
    G = zeros(4); F3 = Float64[]; E3 = Float64[]; sdh = zeros(4)
    for (j, k) in enumerate(origins)
        mp = vec(mean(means(dyn, k; nudge = 0.05, seed = j); dims = 2))
        mm = vec(mean(means(dyn, k; nudge = -0.05, seed = j); dims = 2))
        G .+= (mp .- mm) ./ 0.1 ./ length(origins)
        L = means(dyn, k; seed = 10^6 + j, N = 200)
        sdh .+= vec(std(L; dims = 2)) .^ 2 ./ length(origins)
        for n in 1:10   # function variance at the step-3 rollout state (input for h = 4)
            hist = vcat(hcat(data.y_obs[1:k], data.w[1:k]), hcat(exp.(L[1:3, n]), data.w[(k+1):(k+3)]))
            f, e = fshare(dyn, prop, permutedims(hist)); push!(F3, f); push!(E3, e)
        end
    end
    println("d=$d impulse response h=1..4: $(round.(G; digits = 2)); forecast sd h=1..4: $(round.(sqrt.(sdh); digits = 3)); at rollout step 3: sd_f=$(round(sqrt(mean(F3)); digits = 3)) sd_eps=$(round(sqrt(mean(E3)); digits = 3)) share_f=$(round(mean(F3 ./ (F3 .+ E3)); digits = 2))")
    flush(stdout)
end
