# Tests for the point-distribution table: Monte Carlo moments and batched stepping.

using DelayDynamics
using Random
using Statistics
using Test
using Logging
const DD = DelayDynamics

@testset "point-distribution cache" begin
    @testset "point table: scope and memoization" begin
        rng = MersenneTwister(1)
        gp = fit(GaussianProcess, ColVecs(rand(rng, 1, 30)), randn(rng, 30);
            noise = Homoscedastic(), iterations = 5)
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
        kw = (; reduce_phase = PCAReducer(pratio = 0.99))
        dyn_data = Dynamics(y, 3, 1; kw...,                                             # Joint propagator
            propagator = PropagatorOptions(; dt = [1, 2], correlate = ResidualCopula(), gp...))
        dyn_phase = Dynamics(y, 3, 1; prop_space = PhaseSpace(), kw...,
            propagator = PropagatorOptions(; dt = [1, 2], gp...), decoder = DecoderOptions(;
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
                DynamicalSystem(dyn_data, y0; aggregator = MomentMatching(), sys_kw...),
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

    @testset "cached Monte Carlo mean_and_var matches per-draw sampling" begin
        # `atol`: on Julia 1.10 the decoder fit here can collapse to near-zero noise. Both
        # paths then return only their Cholesky jitter (~1e-12 vs ~1e-10), which says
        # nothing about the cache.
        atol = 1.0e-8
        rng = MersenneTwister(5)
        N, n_vars = 150, 2
        y = cumsum(randn(rng, N, n_vars) .* 0.3; dims = 1) .+ randn(rng, N, n_vars) .* 0.1
        emb = Embedding(StateSpaceSet(y), 2, 1; reduce_delay = nothing,
            reduce_phase = PCAReducer(pratio = 0.99))
        z = emb.z
        Yt = StateSpaceSet(y[(end - length(z) + 1):end, :])
        zs = ColVecs(Matrix(z)[end:end, :]')
        y_hist = Matrix(Yt)'[:, end:end]
        fps = Dict(corr => Propagator(z, Yt; prop_mode = DeltaMode(), transform = asinh,
                       correlate = corr)(zs) for corr in (nothing, ResidualCopula()))
        for corr in (nothing, ResidualCopula())
            fp = fps[corr]
            yζ = DD._forward_y(fp, y_hist)
            V = reduce(hcat,
                [DD._prop_rand_vec(
                     rng, fp, yζ, DelayDynamics._vars_propagated(fp.propagator), Mixture())
                 for _ in 1:4000])
            m, v = mean_and_var(fp, y_hist; n_samples = 4000, rng = rng)
            @test all(abs.(vec(Matrix(m)) .- vec(mean(V; dims = 2))) .<
                      0.1 .* vec(std(V; dims = 2)))
            @test vec(Matrix(v))≈vec(var(V; dims = 2)) rtol=0.25 atol=atol
        end

        fp = fps[ResidualCopula()]
        yζ = DD._forward_y(fp, y_hist)
        V = reduce(hcat,
            [DD._prop_rand_vec(
                 rng, fp, yζ, DelayDynamics._vars_propagated(fp.propagator), MomentMatching())
             for _ in 1:4000])
        m, v = mean_and_var(fp, y_hist; aggregator = MomentMatching(), n_samples = 4000,
            rng = rng)
        @test all(abs.(vec(Matrix(m)) .- vec(mean(V; dims = 2))) .<
                  0.1 .* vec(std(V; dims = 2)))
        @test vec(Matrix(v))≈vec(var(V; dims = 2)) rtol=0.25 atol=atol

        dec = Decoder(z, Yt; transform = asinh, correlate = ResidualCopula())
        fd = dec(ColVecs(Matrix(Matrix(z)[(end - 2):end, :]')))
        idx = DD._dec_pos(fd, DelayDynamics._vars_decoded(fd.decoder))
        M = [DD._dec_rand_mat(rng, fd, idx) for _ in 1:4000]
        m, v = mean_and_var(fd; n_samples = 4000, rng = rng)
        @test all(abs.(Matrix(m)' .- mean(M)) .< 0.1 .* sqrt.(var(M)))
        @test Matrix(v)'≈var(M) rtol=0.25 atol=atol
    end
end
