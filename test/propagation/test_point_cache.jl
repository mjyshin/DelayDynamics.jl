# Tests for the point-distribution table: Monte Carlo moments and batched stepping.

using DelayDynamics
using Random
using Statistics
using Test
using Logging
include("../helpers.jl")
const DD = DelayDynamics

@testset "point-distribution cache" begin
    @testset "point table: scope and memoization" begin
        rng = MersenneTwister(1)
        gp = fit(HomoscedasticGP, ColVecs(rand(rng, 1, 30)), randn(rng, 30);
            iterations = 5)
        @test !DD._in_point_cache()
        DD._with_point_cache() do
            @test DD._in_point_cache()
            d = DD._point_dist_cached(gp, [0.5])
            @test DD._point_dist_cached(gp, [0.5]) === d
            @test DD._point_dist_cached(gp, [0.6]) !== d
        end
        @test !DD._in_point_cache()

        # Recording misses, then one batched fill, gives the single-point distributions
        DD._with_point_cache() do
            t = DD._point_table()
            t.recording = true
            @test DD._point_dist_cached(gp, [0.5]) === nothing
            @test DD._point_dist_cached(gp, [NaN]) === nothing
            @test length(t.pending[gp]) == 1          # NaN input is never sent to the GP
            DD._fill_point_table!(t)
            t.recording = false
            d = DD.HeteroscedasticGPs._point_dist(gp, [0.5])
            @test mean(DD._point_dist_cached(gp, [0.5])) ≈ mean(d)
            @test std(DD._point_dist_cached(gp, [0.5])) ≈ std(d)
        end
    end

    @testset "batched step! matches per-trajectory stepping" begin
        rng = MersenneTwister(3)
        t = range(0, 6π, length = 120)
        y = StateSpaceSet(hcat(sin.(t), cos.(t), sin.(2t)) .+ 0.05 .* randn(rng, 120, 3))
        gp = (; noise = Homoscedastic(), iterations = 5)
        kw = (; embedding = (; reduce_phase = PCAReducer(pratio = 0.99)))
        dyn_data = fit_map(y, 3, 1; kw...,                                             # Joint propagator
            propagator = (; dt = [1, 2], correlate = ResidualCopula(), gp...))
        dyn_phase = fit_map(y, 3, 1; space = PhaseSpace(), kw...,
            propagator = (; dt = [1, 2], gp...), decoder = (;
                gp...))
        y0 = y[(end - 10):end]
        y0_gap = Matrix{Union{Missing, Float64}}(Matrix(y0))
        y0_gap[end, 1] = missing
        yt = fill(NaN, 3, 3)                 # rescues output 1 at step 1, then every output
        yt[1, 1] = 0.0                       # once the gap leaves no usable lag
        yt[:, 2:3] .= 0.1
        sys_kw = (; trajectories = 4, rng = MersenneTwister(9))
        systems = with_logger(NullLogger()) do                     # the gap IC warns
            [DynamicalSystem(dyn_data, y0; sys_kw...),
                DynamicalSystem(DD._with_aggregator(dyn_data, MomentMatching()), y0; sys_kw...),
                DynamicalSystem(dyn_data, RowVecs(y0_gap); yt = ColVecs(yt), sys_kw...),
                DynamicalSystem(dyn_phase, y0; sys_kw...),
                DynamicalSystem(
                    dyn_phase, nothing; z0 = dyn_phase.embedding.z[(end - 4):end],
                    filter_phase = false, sys_kw...)]
        end
        for sys in systems
            ref = deepcopy(sys)
            for _ in 1:3
                @test DD._step_batched!(sys) == 0         # every prediction was batched
                for k in eachindex(ref.u)                 # the same step, one at a time
                    DD._apply_step!(ref.u_next[k], ref.u[k], ref.p[k], ref.t + 1, ref.f)
                end
                ref.u, ref.u_next = ref.u_next, ref.u
                ref.t += 1
            end
            for k in eachindex(sys.u)
                @test isapprox(sys.u[k], ref.u[k]; rtol = 1e-8, nans = true)   # gap stays NaN
            end
        end
    end
end
