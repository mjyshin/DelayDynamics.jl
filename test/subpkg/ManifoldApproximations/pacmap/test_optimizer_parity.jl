using DelayDynamics.ManifoldApproximations
using DelayDynamics.ManifoldApproximations: fit, predict
using DelayDynamics.ManifoldApproximations: PaCMAPPairs, SerialBackend,
                                            _pacmap_grad!, _phase_weights, _adam_state,
                                            _adam_step!
using DelimitedFiles
using LinearAlgebra: norm
using Test

# Tier 1: bit-exact parity of the loss/gradient kernel and the 3-phase weight schedule
# against the reference `pacmap` package, GIVEN IDENTICAL pair arrays and Y0 — i.e. bypassing
# graph construction entirely (that's Tier 3, tested separately, and cannot be bit-exact
# since Julia uses exact k-NN and the reference uses an approximate ANN backend). This is
# what proves the loss/gradient math itself is a faithful port, independent of the optimizer
# and of the (unavoidably non-bit-portable) k-NN backend.
#
# The Adam trajectory is checked to a tolerance, not bit for bit: `Optimisers.Adam` with
# ε̂ = ε/√(1-β2^t) set by `adjust!` is the reference's algorithm, but not its Numba
# floating-point promotion pattern.
#
# See fixtures/README.md for the exact regeneration recipe (pacmap 0.9.1, random_state=
# 20260525, NUMBA_NUM_THREADS=1, first 300 rows of swissroll_x_ref.csv).

const _FIXDIR = joinpath(@__DIR__, "fixtures")

# 0-based -> 1-based; COO (n·k)×2 dump -> k×n column-major adjacency (no permutedims: the
# reference's own row order t = i*k+r is already Julia's k×n column-major vec order).
function _load_pairs_coo(path::AbstractString, n::Int, k::Int)
    ref = readdlm(path, ',', Int)
    @assert ref[:, 1] == repeat(0:(n - 1); inner = k) "$(path): unexpected row order"
    return reshape(Int32.(ref[:, 2] .+ 1), k, n)
end

@testset "ManifoldApproximations PaCMAP optimizer — gradient/weight-schedule/Adam parity with reference pacmap" begin
    N = 300
    n_neighbors, n_MN, n_FP = 10, 5, 20

    nbrs = _load_pairs_coo(joinpath(_FIXDIR, "pacmap_pair_neighbors_ref.csv"), N, n_neighbors)
    mn = _load_pairs_coo(joinpath(_FIXDIR, "pacmap_pair_mn_ref.csv"), N, n_MN)
    fp = _load_pairs_coo(joinpath(_FIXDIR, "pacmap_pair_fp_ref.csv"), N, n_FP)
    pairs = PaCMAPPairs(nbrs, mn, fp, N)

    # 13 stacked N×2 blocks, one per iteration in `snap_iters`; block 1 is Y0 (0.01-scaled).
    snap_iters = [0, 10, 30, 60, 100, 120, 140, 170, 200, 250, 300, 350, 450]
    snaps_flat = readdlm(joinpath(_FIXDIR, "pacmap_snapshots_ref.csv"), ',', Float32)
    snaps_ref = [permutedims(snaps_flat[((b - 1) * N + 1):(b * N), :]) for b in 1:13]
    Y0 = snaps_ref[1]    # -> 2×N

    @testset "_phase_weights matches find_weight at the phase boundaries" begin
        num_iters = (100, 100, 250)
        # Literal values, not derived from the code under test.
        @test _phase_weights(0, num_iters) == (2.0f0, 1000.0f0, 1.0f0)
        # NOT (2.0f0, 3.0f0, 1.0f0): the phase-1 w_MN ramp `t = itr/phase1` never reaches
        # `t=1` (itr only runs 0..phase1-1), so the *last* phase-1 iteration's w_MN is
        # 1000*(1/100) + 3*(99/100) = 12.97, not the phase-2 value 3.0 — see `_phase_weights`'
        # own docstring for the full derivation.
        @test _phase_weights(99, num_iters) == (2.0f0, 12.97f0, 1.0f0)
        @test _phase_weights(100, num_iters) == (3.0f0, 3.0f0, 1.0f0)
        @test _phase_weights(199, num_iters) == (3.0f0, 3.0f0, 1.0f0)
        @test _phase_weights(200, num_iters) == (1.0f0, 0.0f0, 1.0f0)
        @test _phase_weights(449, num_iters) == (1.0f0, 0.0f0, 1.0f0)
    end

    @testset "_pacmap_grad! at Y0, one phase at a time — bit-exact vs. reference pacmap_grad" begin
        # Blocks stacked in pacmap_grad_ref.csv: (w_NB,w_MN,w_FP) = (2,1000,1), (3,3,1), (1,0,1),
        # each an (N+1)×2 block — row N+1 is the reference's loss-hijacked row; drop it.
        grad_flat = readdlm(joinpath(_FIXDIR, "pacmap_grad_ref.csv"), ',', Float32)
        phase_weights = [
            (2.0f0, 1000.0f0, 1.0f0), (3.0f0, 3.0f0, 1.0f0), (1.0f0, 0.0f0, 1.0f0)]

        grad = zeros(Float32, 2, N)
        loss = zeros(Float64, 3)
        for (b, (w_NB, w_MN, w_FP)) in enumerate(phase_weights)
            block = grad_flat[((b - 1) * (N + 1) + 1):(b * (N + 1)), :]    # (N+1)×2
            grad_ref = permutedims(block[1:N, :])                          # 2×N

            _pacmap_grad!(grad, loss, Y0, pairs, w_NB, w_MN, w_FP)

            @test grad == grad_ref    # bit-exact
            # Julia accumulates loss in Float64 (deliberately — the reference's own Float32
            # accumulator loses precision at this scale; see gradient.jl); the two therefore
            # need not (and do not) match bit-for-bit. Sanity-check magnitude instead.
            @test sum(loss) ≈ block[N + 1, 1] rtol=1e-3
        end
    end

    @testset "Adam trajectory matches the reference snapshots" begin
        num_iters = (100, 100, 250)
        Y = copy(Y0)
        state = _adam_state(Y, 1.0f0)
        grad = zeros(Float32, 2, N)
        loss = zeros(Float64, 3)

        rel_err = Float64[]
        for itr in 0:(sum(num_iters) - 1)
            w_NB, w_MN, w_FP = _phase_weights(itr, num_iters)
            _pacmap_grad!(grad, loss, Y, pairs, w_NB, w_MN, w_FP)
            state = _adam_step!(Y, grad, state, itr + 1)
            b = findfirst(==(itr + 1), snap_iters)
            isnothing(b) || push!(rel_err, norm(Y - snaps_ref[b]) / norm(snaps_ref[b]))
        end

        @test length(rel_err) == 12
        # Observed max ≈ 2e-4; a bare-ε `Optimisers.Adam` gives ≈ 2e-2 here.
        @test maximum(rel_err) < 1e-3
    end
end
