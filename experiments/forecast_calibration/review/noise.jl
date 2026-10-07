include(joinpath(pwd(), "experiments/forecast_calibration/phase0.jl"))
for nsd in (0.0, 0.05), d in (2, 12)
    data = paper_data(; noise_sd = nsd)
    full = [s for s in unique(data.season) if count(==(s), data.season) == 52]
    q = epidemic_threshold(data, full)
    means(dyn, k; nudge = 0.0, seed = 1, N = 200) = begin
        y = copy(data.y_obs[1:k]); y[end] *= exp(nudge)
        Y0 = Float32.(hcat(y, data.w[1:k])); Yt = fill(Float32(NaN), 4, 2); Yt[:, 2] .= data.w[(k+1):(k+4)]
        sys = DynamicalSystem(dyn, StateSpaceSet(Y0); yt = StateSpaceSet(Yt), rng = Xoshiro(seed))
        log.(Array(trajectory(sys, 4; trajectories = N).y)[1, 2:5, :])
    end
    train = findall(<(20), data.season)
    Ytr = Float32.(hcat(data.y_obs[train], data.w[train]))
    dyn = Dynamics(StateSpaceSet(Ytr), d; delay = 1, reduce_delay = PCAReducer(pratio = 0.9),
        transform = 1 => log, prop_space = DataSpace(propagate = 1))
    origins = [i for i in eachindex(data.t) if data.season[i] ≥ 20 && data.y_true[i] ≥ q && i + 4 ≤ length(data.t)]
    G = zeros(4); V = zeros(4); E = zeros(length(origins), 4)
    for (j, k) in enumerate(origins)
        mp = vec(mean(means(dyn, k; nudge = 0.05, seed = j); dims = 2)); mm = vec(mean(means(dyn, k; nudge = -0.05, seed = j); dims = 2))
        G .+= (mp .- mm) ./ 0.1 ./ length(origins)
        L = means(dyn, k; seed = 10^6 + j)
        V .+= vec(var(L; dims = 2)) ./ length(origins)
        E[j, :] = vec(median(L; dims = 2)) .- log.(data.y_obs[(k+1):(k+4)])
    end
    println("noise=$nsd d=$d IRF $(round.(G; digits = 2)) | forecast sd $(round.(sqrt.(V); digits = 3)) | actual sd $(round.(vec(std(E; dims = 1)); digits = 3))")
    flush(stdout)
end
