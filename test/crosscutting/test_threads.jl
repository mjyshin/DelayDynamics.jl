using DelayDynamics
using Test
include("../helpers.jl")

@testset "EnsembleThreads: same results as EnsembleSerial" begin
    # Bitwise equality across thread counts needs threads, so run it with 2 of them.
    # 300 trajectories give two prediction batches (_POINT_BATCH = 256).
    script = """
    using DelayDynamics, LinearAlgebra, Random
    include($(repr(joinpath(@__DIR__, "..", "helpers.jl"))))
    BLAS.set_num_threads(1)
    Threads.nthreads() == 2 || exit(2)
    t = range(0, 4π, length = 100)
    y = StateSpaceSet(hcat(sin.(t), cos.(t)) .+ 0.05 .* randn(Xoshiro(1), 100, 2))
    gp = (; noise = Homoscedastic(), iterations = 5)
    dyn = fit_map(y, 3, 1; embedding = (; reduce_phase = PCAReducer(pratio = 0.99)),
        propagator = (; dt = 1, correlate = ResidualCopula(), gp...))
    dyn_p = fit_map(y, 3, 1; embedding = (; reduce_phase = PCAReducer(pratio = 0.99)),
        space = PhaseSpace(), propagator = (; dt = 1, gp...),
        decoder = (; gp...))
    same = map((dyn, dyn_p)) do d
        sys = DynamicalSystem(d, y; trajectories = 300)
        function run(alg)
            sys.ensemble = alg
            reinit!(sys; rng = Xoshiro(7))
            step!(sys, 3)
            return deepcopy(current_state(sys))
        end
        run(EnsembleSerial()) == run(EnsembleThreads())
    end
    # Under a sampler the batched recording pass copies each trajectory's stream
    using QuasiMonteCarlo: OwenScramble, SobolSample
    qrun(alg) = Array(trajectory(DynamicalSystem(dyn, y; trajectories = 512, ensemble = alg,
            rng = Xoshiro(7), sampler = SobolSample(R = OwenScramble(base = 2, pad = 32,
                rng = Xoshiro(3)))), 3); var = :y)
    same_qmc = qrun(EnsembleSerial()) == qrun(EnsembleThreads())
    # Each trajectory records its predictive into its own cache
    prun(alg) = trajectory(DynamicalSystem(dyn, y; trajectories = 300, ensemble = alg,
            rng = Xoshiro(7)), 3; save_predictive = true).predictive.μ
    same_pred = isequal(prun(EnsembleSerial()), prun(EnsembleThreads()))
    exit(all(same) && same_qmc && same_pred ? 0 : 1)
    """
    cmd = `$(Base.julia_cmd()) --threads=2 --project=$(Base.active_project()) -e $script`
    @test success(pipeline(cmd; stderr = stdout))
end
