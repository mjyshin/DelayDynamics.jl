# Stage 1c, clock variant: the season enters as cos(2πw/P), delay-embedded and reduced by
# its own reduce_delay PCA to two rows (one cos-like, one sin-like). The generic
# time-reversal split then runs on every row of emb.z; no row is dropped or special-cased.
#
# Compare with stage1c.jl (raw w as a row, its GP discarded). Checks in the clock plane:
# flux ≈ the clock's own velocity, landscape pull ≈ 0, diffusion ≈ 0.
#
# Run: julia --project=experiments/quasipotential experiments/quasipotential/stage1c_clock.jl

include(joinpath(@__DIR__, "stage1c.jl"))   # Forced, centre, true_flux, true_landscape, P

const D_CLOCK = 4                            # delays of the cos clock

function run_clock(sys, Δt, n; n_eval = 1000, rng, noise = ImprovedMLHGP())
    X = simulate(sys, Δt, n + n_eval + D_CLOCK - 1; rng)      # rows z̃₁, z̃₂, w
    y = vcat(X[1:2, :], cos.(2π .* X[3:3, :] ./ P))
    emb = Embedding(ColVecs(y), D_CLOCK; delay = [3],
        reduce_delay = 3 => PCAReducer(n_components = 2))
    Z = Matrix(emb.z)'                                        # 4 × n′
    keep = D_CLOCK:size(X, 2)                                 # time points that have a window
    Xk = X[:, keep]

    # Which rows of emb.z are z̃₁, z̃₂ (affine copies of them), and which are the clock
    c = [abs(cor(Z[i, :], Xk[j, :])) for i in axes(Z, 1), j in 1:2]
    rows_z = [argmax(c[:, j]) for j in 1:2]
    rows_clock = setdiff(axes(Z, 1), rows_z)
    # Affine map z̃ = a + s·z (std_data then std_phase): recover a, s per row
    s = [std(Xk[j, :]) / std(Z[rows_z[j], :]) * sign(cor(Z[rows_z[j], :], Xk[j, :])) for j in 1:2]

    fit_idx, eval_idx = 1:n, (n + 1):size(Z, 2)
    Zf = Z[:, fit_idx]
    t_fit = @elapsed begin
        fwd = row_gps(Propagator(ColVecs(Zf); prop_mode = DeltaMode(), Δt = 1, noise))
        bwd = row_gps(Propagator(ColVecs(reverse(Zf; dims = 2)); prop_mode = DeltaMode(), Δt = 1, noise))
    end

    pts = [Z[:, k] for k in eval_idx]
    μ̂ = [drift(fwd, x, Δt) for x in pts]
    μ̄ = [drift(bwd, x, Δt) for x in pts]
    ∇D̂ = [(div_diffusion(fwd, x, Δt) + div_diffusion(bwd, x, Δt)) / 2 for x in pts]
    flux = [(f - b) / 2 for (f, b) in zip(μ̂, μ̄)]
    land = [(f + b) / 2 - v for (f, b, v) in zip(μ̂, μ̄, ∇D̂)]
    D̂ = [[diffusion(gp, x, Δt) for gp in fwd] for x in pts]

    # z̃ rows, mapped back to original units, against the exact fields
    flux_z = [s .* f[rows_z] for f in flux]
    land_z = [s .* l[rows_z] for l in land]
    J = [true_flux(sys, Xk[1:2, k], Xk[3, k]) for k in eval_idx]
    L = [true_landscape(sys, Xk[1:2, k], Xk[3, k]) for k in eval_idx]

    # Clock rows: the true velocity is the centred difference of the noise-free clock
    vel = [(Z[rows_clock, k + 1] - Z[rows_clock, k - 1]) / (2Δt) for k in eval_idx[2:(end - 1)]]
    inner = 2:(length(eval_idx) - 1)
    flux_c = [flux[k][rows_clock] for k in inner]
    land_c = [land[k][rows_clock] for k in inner]
    rms(v) = sqrt(mean(sum(abs2, x) for x in v))

    return (; Δt, n, seasons = n * Δt / P, t_fit,
        flux = relerr(flux_z, J), land = relerr(land_z, L),
        clock_flux = relerr(flux_c, vel),
        clock_pull_ratio = rms(land_c) / rms(vel),
        clock_D_ratio = mean(mean(d[rows_clock]) for d in D̂) / mean(mean(d[rows_z]) for d in D̂))
end

if abspath(PROGRAM_FILE) == @__FILE__
    # Usage: stage1c_clock.jl [homoscedastic]
    homo = "homoscedastic" in ARGS
    noise = homo ? Homoscedastic() : ImprovedMLHGP()
    sys = Forced()
    results = []
    for seed in (1, 2), n in (500, 1000)
        r = (; seed, run_clock(sys, 0.12, n; rng = Xoshiro(2000seed + n), noise)...)
        push!(results, r)
        println(r)
        flush(stdout)
    end
    out = homo ? "stage1c_clock_homo.tsv" : "stage1c_clock.tsv"
    open(joinpath(@__DIR__, "results", out), "w") do io
        println(io, join(keys(first(results)), '\t'))
        for r in results
            println(io, join((v isa AbstractFloat ? round(v; sigdigits = 3) : v for v in r), '\t'))
        end
    end
end
