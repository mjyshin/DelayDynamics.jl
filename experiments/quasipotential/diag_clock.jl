# Diagnose the clock-encoding landscape error: split it into the (μ̂ + μ̄)/2 part and ∇·𝐃̂
include(joinpath(@__DIR__, "stage1c_clock.jl"))
function diag(seed, n; Δt = 0.12, n_eval = 1000)
    sys = Forced(); rng = Xoshiro(2000seed + n)
    X = simulate(sys, Δt, n + n_eval + D_CLOCK - 1; rng)
    y = vcat(X[1:2, :], cos.(2π .* X[3:3, :] ./ P))
    emb = Embedding(ColVecs(y), D_CLOCK; delay = [3], reduce_delay = 3 => PCAReducer(n_components = 2))
    Z = Matrix(emb.z)'; Xk = X[:, D_CLOCK:end]
    s = [std(Xk[j, :]) / std(Z[j, :]) * sign(cor(Z[j, :], Xk[j, :])) for j in 1:2]
    fwd = row_gps(Propagator(ColVecs(Z[:, 1:n]); prop_mode = DeltaMode(), Δt = 1))
    bwd = row_gps(Propagator(ColVecs(reverse(Z[:, 1:n]; dims = 2)); prop_mode = DeltaMode(), Δt = 1))
    ev = (n + 1):size(Z, 2); pts = [Z[:, k] for k in ev]
    sym = [s .* ((drift(fwd, x, Δt) + drift(bwd, x, Δt)) / 2)[1:2] for x in pts]
    dD = [s .* ((div_diffusion(fwd, x, Δt) + div_diffusion(bwd, x, Δt)) / 2)[1:2] for x in pts]
    L = [true_landscape(sys, Xk[1:2, k], Xk[3, k]) for k in ev]
    rms(v) = sqrt(mean(sum(abs2, x) for x in v))
    println((; seed, n, land_full = round(relerr(sym .- dD, L); digits = 2),
        land_without_divD = round(relerr(sym, L); digits = 2),
        rms_divD_over_rms_truth = round(rms(dD) / rms(L); digits = 2)))
    for (name, g) in (("fwd", fwd), ("bwd", bwd)), i in 1:2
        println("  $name row $i noise-GP lengthscales: ", round.(g[i].noise.θ.l; sigdigits = 3),
            "   signal: ", round.(g[i].signal.θ.l; sigdigits = 3))
    end
    flush(stdout)
end
diag(1, 500); diag(2, 500)
