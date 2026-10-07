# Stage 1d: the potential U and the seasonal-transport potential ψ, by a GP observed only
# through its gradient (gradgp.jl), on top of the time-reversal split.
#
#   U, route (a):  ∇U = −𝐃̂⁻¹[(μ̂ + μ̄)/2 − ∇·𝐃̂]                 (uses the noise GP's slope)
#   U, route (b):  ∇U_eff = −(μ̂ + μ̄)/(2d̂),  Û = U_eff + log d̂    (scalar 𝐃 = d·I; no slope)
#   ψ:             ∇ψ = the gradient part of the flux (μ̂ − μ̄)/2 at the data points
#
# Tests (plan, Stage 1d): Û against the exact U (up to a constant); the landscape pull from
# −𝐃̂∇Û against the raw pull; leftover curl; ∇ψ̂ against m′(w) (forced) and against 0.
#
# Run: julia --project=experiments/quasipotential experiments/quasipotential/stage1d.jl

include(joinpath(@__DIR__, "stage1_noise.jl"))   # systems, VaryingNoise, stage1/1c helpers
include(joinpath(@__DIR__, "gradgp.jl"))

exact_U(sys::TestSystem, x) = sys.name == "rotating OU" ? sum(abs2, x) / (2sys.D) :
                              (-sum(abs2, x) / 2 + sum(abs2, x)^2 / 4) / sys.D   # a = 1
exact_U(sys::Forced, x) = sum(abs2, x[1:2] - centre(sys, x[3])[1]) / (2sys.D)
exact_U(::VaryingNoise, x) = sum(abs2, x) / 2

exact_pull(sys::TestSystem, x) = sys.D * sys.score(x)
exact_pull(sys::Forced, x) = true_landscape(sys, x[1:2], x[3])
exact_pull(sys::VaryingNoise, x) = true_pull(sys, x)

exact_flux(sys::TestSystem, x) = true_flux(sys, x)
exact_flux(sys::Forced, x) = true_flux(sys, x[1:2], x[3])
exact_flux(sys::VaryingNoise, x) = true_flux(sys, x)

exact_transport(::Any, x) = zeros(2)
exact_transport(sys::Forced, x) = centre(sys, x[3])[2]

label(sys::TestSystem) = sys.name
label(::Forced) = "forced (raw w)"
label(::VaryingNoise) = "varying noise"

# Reversal fields at the points `pts` (rows 1:2 are the noisy rows in every system here)
function fields_at(fwd, bwd, pts, Δt)
    μ̂ = [drift(fwd, x, Δt) for x in pts]
    μ̄ = [drift(bwd, x, Δt) for x in pts]
    ∇D̂ = [((div_diffusion(fwd, x, Δt) + div_diffusion(bwd, x, Δt)) / 2)[1:2] for x in pts]
    D̂ = [[(diffusion(f, x, Δt) + diffusion(b, x, Δt)) / 2 for (f, b) in zip(fwd, bwd)] for x in pts]
    even = [(f + b) / 2 for (f, b) in zip(μ̂, μ̄)]
    flux = [(f - b) / 2 for (f, b) in zip(μ̂, μ̄)]
    return (; even, flux, ∇D̂, D̂)
end

function run_d(sys, Δt, n; rng, noise, n_sub = 400, n_eval = 500)
    Z = simulate(sys, Δt, n; rng)
    pts_eval = collect(eachcol(simulate(sys, Δt, n_eval; rng)))
    fwd = row_gps(Propagator(ColVecs(Z); prop_mode = DeltaMode(), Δt = 1, noise))[1:2]
    bwd = row_gps(Propagator(ColVecs(reverse(Z; dims = 2)); prop_mode = DeltaMode(), Δt = 1, noise))[1:2]

    idx = sort(randperm(rng, n)[1:n_sub])
    X = Z[:, idx]
    T = fields_at(fwd, bwd, collect(eachcol(X)), Δt)
    E = fields_at(fwd, bwd, pts_eval, Δt)

    # U, route (a)
    Ga = reduce(hcat, [-(e - v) ./ d for (e, v, d) in zip(T.even, T.∇D̂, T.D̂)])
    gpa = fit_gradgp(X, Ga; dims = [1, 2])
    # U, route (b): scalar d̂ = mean of the diagonal
    Gb = reduce(hcat, [-e ./ mean(d) for (e, d) in zip(T.even, T.D̂)])
    gpb = fit_gradgp(X, Gb; dims = [1, 2])
    # ψ
    Gψ = reduce(hcat, T.flux)
    gpψ = fit_gradgp(X, Gψ; dims = [1, 2])
    gpψ_fix = fit_gradgp(X, Gψ; dims = [1, 2], fixed_l = gpa.l)      # ψ as smooth as U

    Uex = [exact_U(sys, x) for x in pts_eval]
    # U(z̃ | w) is fixed only up to a constant per week: one group per week for the forced system
    weeks = sys isa Forced ? [round(Int, x[3] / Δt) % 52 for x in pts_eval] : fill(1, length(pts_eval))
    Ua = [gp_predict(gpa, x) for x in pts_eval]
    Ub = [gp_predict(gpb, x) + log(mean(d)) for (x, d) in zip(pts_eval, E.D̂)]

    L = [exact_pull(sys, x) for x in pts_eval]
    pull_raw = [e - v for (e, v) in zip(E.even, E.∇D̂)]
    pull_a = [-d .* gp_predict_grad(gpa, x) for (x, d) in zip(pts_eval, E.D̂)]
    # Route (b) is judged on U itself: its pull needs ∇d̂, the slope it is meant to avoid

    curl_a = sqrt(sum(abs2, Ga - reduce(hcat, [gp_predict_grad(gpa, x) for x in eachcol(X)])) / sum(abs2, Ga))

    ∇ψ = [gp_predict_grad(gpψ, x) for x in pts_eval]
    Jtr = [exact_transport(sys, x) for x in pts_eval]
    J = [exact_flux(sys, x) for x in pts_eval]
    rms(v) = sqrt(mean(sum(abs2, x) for x in v))
    ∇ψf = [gp_predict_grad(gpψ_fix, x) for x in pts_eval]
    # Relative error against m′(w); relative size when the truth is 0
    tr_err(v) = sys isa Forced ? relerr(v, Jtr) : rms(v) / rms(J)
    circ(v) = relerr([f - g for (f, g) in zip(E.flux, v)], [j - t for (j, t) in zip(J, Jtr)])
    transport_err, circ_err = tr_err(∇ψ), circ(∇ψ)
    transport_fix, circ_fix = tr_err(∇ψf), circ(∇ψf)

    return (; system = label(sys), noise = string(nameof(typeof(noise))), n,
        U_a = relerr_upto_const(Ua, Uex; groups = weeks), U_b = relerr_upto_const(Ub, Uex; groups = weeks),
        pull_raw = relerr(pull_raw, L), pull_from_Ua = relerr(pull_a, L),
        curl_a, transport = transport_err, circulation = circ_err,
        transport_fixl = transport_fix, circulation_fixl = circ_fix,
        l_U = round.(gpa.l; digits = 2), l_ψ = round.(gpψ.l; digits = 2))
end

if abspath(PROGRAM_FILE) == @__FILE__
    # Usage: stage1d.jl [k ...] runs only cases k (1 OU, 2 Stuart–Landau, 3 forced, 4 varying)
    cases = [(rotating_ou(), Homoscedastic()), (stuart_landau(), Homoscedastic()),
        (Forced(), Homoscedastic()), (VaryingNoise(), ImprovedMLHGP())]
    which = isempty(ARGS) ? eachindex(cases) : parse.(Int, ARGS)
    results = []
    for k in which
        sys, noise = cases[k]
        r = run_d(sys, 0.12, 1000; rng = Xoshiro(5000 + k), noise)
        push!(results, r)
        println(r)
        flush(stdout)
    end
    out = isempty(ARGS) ? "stage1d.tsv" : "stage1d_cases_$(join(which, '_')).tsv"
    open(joinpath(@__DIR__, "results", out), "w") do io
        println(io, join(keys(first(results)), '\t'))
        for r in results
            println(io, join((v isa AbstractFloat ? round(v; sigdigits = 3) : v for v in r), '\t'))
        end
    end
end
