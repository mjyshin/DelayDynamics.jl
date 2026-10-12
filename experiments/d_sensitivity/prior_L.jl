# L at 2022 PCA d = 6, 7 with the week as undelayed cos/sin (cluster run: 26.8 / 32.0 ×1e-4),
# default fit vs. all 4 GPs refit with the log-lengthscale prior (s = 2). N = 1000.
# Stop check: the default fit must reproduce the cluster values within 5%.
include(joinpath(@__DIR__, "common.jl"))
const YEAR, DS, S = 2022, (6, 7), 2.0
cs(w) = (2π * w / (365.25 / 7)) |> φ -> (cos(φ), sin(φ))
Y3(data, r) = Float32.(hcat(data.u[r], first.(cs.(data.w[r])), last.(cs.(data.w[r]))))

function L3(dyn, data; N = 1000)
    v = Float64[]
    for k in flu_origins(data, season_name(YEAR))
        Yt = fill(Float32(NaN), H, 3)
        Yt[:, 2:3] .= Float32.(reduce(vcat, [collect(cs(w))' for w in data.w[(k + 1):(k + H)]]))
        sys = DynamicalSystem(dyn, StateSpaceSet(Y3(data, 1:k)); yt = StateSpaceSet(Yt),
            aggregator = Mixture(), rng = Xoshiro(hash(k)))
        U = Float64.(Array(trajectory(sys, H; trajectories = N).y)[1, 2:(H + 1), :])
        append!(v, DelayDynamics.wis(exp.(data.u[(k + 1):(k + H)]), exp.(U)))
    end
    return 1e4 * mean(v)
end

# Prior-penalised homoscedastic fit, then the package GP at that θ (θ_init, iterations = 0)
function best_homo(X::AbstractMatrix{T}, y, starts; iterations, kernel) where {T}
    ỹ = (y .- mean(y)) ./ std(y)
    θi = (σ = positive(one(T)), l = positive(ones(T, size(X, 1))), ϵ = positive(T(0.1)), m = fixed(zero(T)))
    pen(θ) = sum(abs2, log.(θ.l)) / (2 * T(S)^2)
    θ, _ = HGP.optimize_loss(θ -> HGP.loss(kernel, θ, ColVecs(X), ỹ, T(1e-9)) + pen(θ), θi;
        iterations, g_tol = HGP.default_g_tol(size(X, 2)))
    return HGP.fit(HGP.AbstractHomoscedasticGP, ColVecs(X), y; θ_init = (σ = θ.σ, l = θ.l, ϵ = θ.ϵ), kernel, iterations = 0)
end

function main()
    BLAS.set_num_threads(1)
    data = flu_data()
    n = findfirst(==(season_name(YEAR)), data.season) - 1
    ref = (26.8, 32.0)
    for (i, d) in enumerate(DS)
        dyn = Dynamics(StateSpaceSet(Y3(data, 1:n)), d; delay = 1, reduce_delay = PCAReducer(pratio = 0.9),
            prop_space = DataSpace(propagate = 1, extend_phase = true))
        L0 = L3(dyn, data)
        println("d = $d default: L = $(round(L0; digits = 1)) (cluster $(ref[i]))"); flush(stdout)
        abs(L0 - ref[i]) / ref[i] > 0.05 && (println("STOP: no reproduction"); return)
        Lp = L3(rebuild(dyn, (p, r) -> [NamedTuple()]), data)
        println("d = $d prior s = $S: L = $(round(Lp; digits = 1))"); flush(stdout)
    end
end

main()
