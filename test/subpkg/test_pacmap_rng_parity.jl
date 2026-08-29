using DelayDynamics
using DelimitedFiles
using Test

include(joinpath(@__DIR__, "support", "pacmap_python_parity_rng.jl"))

# Numerical parity of the from-scratch NumPy-legacy MT19937 port against live
# `numpy.random.RandomState` output. See test/subpkg/fixtures/README.md for the exact
# regeneration recipe, and support/pacmap_python_parity_rng.jl's header comment for why this
# port lives in test/ rather than in `src/PaCMAPs/`. This file gates every other PaCMAPs
# parity test that reaches for it (test_pacmap_pairs_parity.jl): those tests assume this RNG
# is bit-exact, and must not be trusted before this one passes.
#
# SEEDS/BOUNDS and the column order (bounds outer, seeds inner) must match
# scripts/gen_rng_fixtures.py exactly — see fixtures/README.md.
const _SEEDS = [0, 1, 42, 12345, 2^31 - 1]
const _BOUNDS = [6, 15, 16, 17, 255, 256, 257, 300, 1500, 65537]

@testset "NumpyLegacyMT19937 — numerical parity with numpy.random.RandomState" begin
    dir = joinpath(@__DIR__, "fixtures")

    @testset "random_sample (doubles)" begin
        ref = readdlm(joinpath(dir, "pacmap_rng_double_ref.csv"), ',')    # 1000 × 5
        K = size(ref, 1)
        for (c, seed) in enumerate(_SEEDS)
            rng = NumpyLegacyMT19937(seed)
            draws = [next_double!(rng) for _ in 1:K]
            @test draws == ref[:, c]    # bit-exact: same algorithm, same arithmetic
        end
    end

    @testset "randint (bounded integers)" begin
        ref = readdlm(joinpath(dir, "pacmap_rng_randint_ref.csv"), ',')    # 2000 × 50
        K = size(ref, 1)
        col = 0
        for high in _BOUNDS
            for seed in _SEEDS
                col += 1
                rng = NumpyLegacyMT19937(seed)
                draws = [next_bounded!(rng, high) for _ in 1:K]
                @test draws == ref[:, col]
                @test all(0 .≤ draws .< high)    # sanity: bound respected regardless
            end
        end
    end

    @testset "high == 1 is rejected, not silently handled" begin
        rng = NumpyLegacyMT19937(0)
        @test_throws ArgumentError next_bounded!(rng, 1)
    end

    @testset "reseeding is deterministic and independent of prior state" begin
        rng = NumpyLegacyMT19937(0)
        # burn some state, then reseed — the reseeded stream must match a fresh instance,
        # not be perturbed by what came before. This is what the per-(i,j)/per-i reseeding
        # in the reference's deterministic pair samplers relies on.
        for _ in 1:1000
            next_uint32!(rng)
        end
        _mt_seed!(rng, 42)
        fresh = NumpyLegacyMT19937(42)
        @test [next_double!(rng) for _ in 1:100] == [next_double!(fresh) for _ in 1:100]
    end
end
