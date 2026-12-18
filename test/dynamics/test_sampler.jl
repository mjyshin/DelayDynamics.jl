using DelayDynamics
using DelayDynamics: _QMCStream
using QuasiMonteCarlo: GridSample, LatinHypercubeSample
using Logging
using Random
using Statistics
using Test
include("../helpers.jl")

@testset "sampler" begin
    @testset "_QMCStream" begin
        s = _QMCStream([0.1, 0.5, 0.9, 0.25], Xoshiro(1))
        @test rand(s) == 0.1
        @test abs(randn(s)) < 1e-12                       # Φ⁻¹(0.5)
        @test rand(s, [:a, :b, :c]) === :c                # ⌊0.9 · 3⌋ + 1
        c = copy(s)
        rand(c)
        @test (s.pos, c.pos) == (3, 4)
        @test randn(s, Float32) isa Float32
        @test rand(s) == rand(Xoshiro(1))                 # past the point: the fallback
        @test s.pos == 5
        @test rand(_QMCStream([1 - 1e-12], Xoshiro(1)), Float32) < 1.0f0
        f = copy(s.fallback)                              # raw bits: the fallback
        @test (rand(s, UInt64), rand(s, Bool)) == (rand(f, UInt64), rand(f, Bool))
        @test s.pos == 5
        @test rand(_QMCStream([0.7], Xoshiro(1)), 1:3) == 3
        @test randexp(s) > 0                              # raw bits: the fallback
        @test_throws ArgumentError rand(s, 1:0)
    end

    t = range(0, 4π, length = 100)
    y = StateSpaceSet(hcat(sin.(t), cos.(t)) .+ 0.05 .* randn(Xoshiro(1), 100, 2))
    gp = (; noise = Homoscedastic(), iterations = 5)
    dyn = fit_map(y, 3, 1; embedding = (; reduce_phase = PCAReducer(pratio = 0.99)),
        propagator = (; dt = 1, gp...))
    sobol(seed) = SobolSample(R = OwenScramble(base = 2, pad = 32, rng = Xoshiro(seed)))

    @testset "rollout" begin
        run(seed) = trajectory(
            DynamicalSystem(dyn, y; trajectories = 64,
                sampler = sobol(seed), rng = Xoshiro(2)),
            3)
        @test Array(run(3); var = :y) == Array(run(3); var = :y)
        @test Array(run(3); var = :y) != Array(run(4); var = :y)

        sys = DynamicalSystem(dyn, y; trajectories = 64, sampler = sobol(3))
        trajectory(sys, 3)
        @test all(q -> q.rng isa _QMCStream && 0 < q.rng.pos ≤ length(q.rng.u), sys.p)
        @test any(q -> q.rng.pos == length(q.rng.u), sys.p)
        @test Array(trajectory(sys, 3); var = :y) != Array(trajectory(sys, 3); var = :y)

        y32 = StateSpaceSet(Float32.(Matrix(y)))
        dyn32 = fit_map(
            y32, 3, 1; embedding = (; reduce_phase = PCAReducer(pratio = 0.99)),
            propagator = (; dt = 1, gp...))
        Y32 = Array(
            trajectory(
                DynamicalSystem(dyn32, y32; trajectories = 32, sampler = sobol(3)), 3); var = :y)
        @test eltype(Y32) == Float32 && all(isfinite, Y32)

        @test_logs min_level=Logging.Warn trajectory(
            DynamicalSystem(dyn, y; trajectories = 48, sampler = sobol(3)), 1)
        @test_logs min_level=Logging.Warn trajectory(
            DynamicalSystem(dyn, y; trajectories = 48, sampler = LatinHypercubeSample()), 1)
        @test_throws ArgumentError DynamicalSystem(dyn, y; sampler = SobolSample())
        @test_throws ArgumentError DynamicalSystem(dyn, y; sampler = GridSample())
        @test_throws ArgumentError DynamicalSystem(
            dyn, y; sampler = RandomSample(rng = Xoshiro(1)))
        @test_throws TypeError DynamicalSystem(dyn, y; sampler = 3)
    end

    @testset "defaults, one rng, per-call sampler" begin
        roll(n = 16; kw...) = Array(
            trajectory(
                DynamicalSystem(dyn, y; trajectories = n, rng = Xoshiro(2), kw...), 3);
            var = :y)
        free = SobolSample(R = OwenScramble(base = 2, pad = 32))
        @test DynamicalSystem(dyn, y).sampler == free
        @test roll() == roll(; sampler = free)

        # A randomization at its default rng takes its seed from `rng`
        @test roll() == roll()
        @test roll() != roll(; sampler = RandomSample())
        @test roll(1) == roll(1; sampler = RandomSample())     # one point: i.i.d. law

        # The point set stops at 2^18 entries and at Sobol.jl's 21201 dimensions
        @test DelayDynamics._max_dimension(free, 2^14) == 16
        @test DelayDynamics._max_dimension(free, 2) == 21201
        @test DelayDynamics._max_dimension(LatinHypercubeSample(), 2^20) == 1
        sys_c = DynamicalSystem(dyn, y; trajectories = 2^15, rng = Xoshiro(2))
        @test DelayDynamics._sampler_dimension(sys_c, 6) > 8
        DelayDynamics._apply_sampler!(sys_c, free, 6)
        @test all(q -> length(q.rng.u) == 8, sys_c.p)
        lhs = DynamicalSystem(dyn, y; trajectories = 16, sampler = LatinHypercubeSample())
        @test all(isfinite, Array(trajectory(lhs, 0); var = :y))   # no draws: no point set
        sys_f = DynamicalSystem(dyn, y; trajectories = 16, sampler = free)
        @test Array(trajectory(sys_f, 3); var = :y) != Array(trajectory(sys_f, 3); var = :y)

        sys = DynamicalSystem(dyn, y; trajectories = 64, rng = Xoshiro(2))
        sys_q = DynamicalSystem(
            dyn, y; trajectories = 64, sampler = sobol(3), rng = Xoshiro(2))
        @test Array(trajectory(sys, 3; sampler = sobol(3)); var = :y) ==
              Array(trajectory(sys_q, 3); var = :y)
        @test sys.sampler == free
    end

    @testset "fewer trajectories for one accuracy" begin
        # The one-step forecast mean over randomizations: RQMC agrees with i.i.d. (no bias)
        # and spreads far less
        m(sampler, seed) = mean(Array(
            trajectory(
                DynamicalSystem(dyn, y; trajectories = 256,
                    sampler, rng = Xoshiro(seed)), 1);
            var = :y)[1, 2, :])
        m_qmc = [m(sobol(r), r) for r in 1:8]
        m_iid = [m(RandomSample(), r) for r in 1:8]
        @test abs(mean(m_qmc) - mean(m_iid)) < 4 * sqrt((var(m_qmc) + var(m_iid)) / 8)
        @test var(m_qmc) < var(m_iid) / 10
    end

    @testset "solve and phase space" begin
        prob = EnsembleProblem(DiscreteProblem(dyn, y, (0, 3)))
        run(seed) = solve(prob; trajectories = 32, sampler = sobol(seed), rng = Xoshiro(5))
        @test Array(run(1); var = :y) == Array(run(1); var = :y)

        dyn_p = fit_map(y, 3, 1; embedding = (; reduce_phase = PCAReducer(pratio = 0.99)),
            space = PhaseSpace(), propagator = (; dt = 1, gp...), decoder = gp)
        sys = DynamicalSystem(dyn_p, y; trajectories = 32, sampler = sobol(1))
        @test all(isfinite, Array(trajectory(sys, 3); var = :y))
        @test all(q -> q.rng.pos ≤ length(q.rng.u), sys.p)
    end
end
