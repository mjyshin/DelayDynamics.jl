# Week encoding vs. optima of the value-signal GP, 2025 PCA d = 2 (raw | cos,sin | delay-embedded cos).
# reach different optima without a prior (h3: start 0 → lml 392.73, start 1 → 397.52). Penalty
# Σ (log lᵢ)² / (2s²) on standardized inputs (log-normal prior, median 1).
# Stop checks: (1) s = Inf must reproduce the two h3 optima; else stop. (2) For each s, the
# prior removes the switch if both starts end at the same lengthscales (max |Δ log l| < 0.1).
# Run: julia --project=experiments/d_sensitivity experiments/d_sensitivity/prior.jl

include(joinpath(@__DIR__, "common.jl"))

gpleaf(dyn, part, role) = getfield(getfield(dyn.propagator, part).propagator.gps_independent[1], role)

function fit_prior(X::AbstractMatrix{T}, y, θ0, s; kernel = Matern52Kernel()) where {T}
    P, n = size(X)
    Xc = ColVecs(X)
    ỹ = (y .- mean(y)) ./ std(y)
    l0 = θ0.l isa Real ? fill(T(θ0.l), P) : T.(θ0.l)
    θi = (σ = positive(T(θ0.σ)), l = positive(l0), ϵ = positive(T(θ0.ϵ)), m = fixed(zero(T)))
    δ = T(1.0e-9)
    pen(θ) = isinf(s) ? zero(T) : sum(abs2, log.(θ.l)) / (2 * T(s)^2)
    θ, res = HGP.optimize_loss(θ -> HGP.loss(kernel, θ, Xc, ỹ, δ) + pen(θ), θi;
        iterations = 1000, g_tol = HGP.default_g_tol(n))
    return (l = θ.l, lml = -HGP.loss(kernel, θ, Xc, ỹ, δ), iters = Optim.iterations(res))
end

function main()
    BLAS.set_num_threads(1)
    data = flu_data()
    n = findfirst(==(season_name(2025)), data.season) - 1
    c = cos.(2π .* data.w[1:n] ./ (365.25 / 7))
    enc = ("raw" => (hcat(data.u[1:n], data.w[1:n]), 1),
        "cossin" => (hcat(data.u[1:n], c, sin.(2π .* data.w[1:n] ./ (365.25 / 7))), 1),
        "cosdelay" => (hcat(data.u[1:n], c), [1, 2]))
    for (name, (Y, del)) in enc
        dyn = Dynamics(StateSpaceSet(Float32.(Y)), 2; delay = del, reduce_delay = PCAReducer(pratio = 0.9),
            prop_space = DataSpace(propagate = 1, extend_phase = true))
        g = gpleaf(dyn, :value, :signal)
        P = size(g.X, 1)
        st = [(σ = 1, l = 1, ϵ = 0.1); random_starts(3; P)]
        r = [fit_prior(g.X, g.y, θ0, Inf) for θ0 in st]
        lml = round.([x.lml for x in r]; digits = 2)
        println("$name (P = $P): lml = $lml; default reaches best: $(lml[1] ≥ maximum(lml) - 0.2); l = ",
            join([string(round.(x.l; sigdigits = 2)) for x in r], " "))
        flush(stdout)
        if name == "raw" && !(any(isapprox.(lml, 392.73; atol = 0.3)) && any(isapprox.(lml, 397.52; atol = 0.3)))
            println("STOP: raw does not reproduce the two optima"); return
        end
    end
end

main()
