using DelayDynamics
using Random
using Statistics
using StatsBase
using Test

@testset "asinh transform" begin
    Random.seed!(42)

    @testset "round trip: sinh(asinh(zscore(y))) recovers y" begin
        y = randn(5, 40) .* 3 .+ 10
        vars = [1, 3, 5]
        std, _ = DelayDynamics._fit_std(y[vars, :])
        ζ = DelayDynamics._apply_target_transform(std, y, vars)
        y_back = DelayDynamics._inverse_sample(std, ζ[vars, :], eachindex(vars))
        @test y_back ≈ y[vars, :] atol = 1.0e-8

        # The property the whole "fit once, slice for everyone" design leans on: fitting
        # directly on a row subset must give identical stats to fitting on everything and
        # slicing afterward — this is what lets `extend_phase` and `asinh` share one fit.
        std_full, _ = DelayDynamics._fit_std(y)
        std_sliced = DelayDynamics._slice_std(std_full, vars)
        @test std_sliced.mean == std.mean
        @test std_sliced.scale == std.scale
    end

    @testset "Embedding asinh=true changes z, preserves fit/apply symmetry" begin
        n_vars, N = 3, 100
        y = randn(N, n_vars) .* 2
        emb0 = Embedding(StateSpaceSet(y), 3, 1;
            reducer_delay = nothing, reducer_phase = PCAReducer(pratio = 0.95), asinh = false)
        emb1 = Embedding(
            StateSpaceSet(y), 3, 1; reducer_delay = nothing,
            reducer_phase = PCAReducer(pratio = 0.95), asinh = true)
        @test !has_asinh(emb0.encoder)
        @test has_asinh(emb1.encoder)
        @test size(Matrix(emb0.z)) == size(Matrix(emb1.z))
        @test maximum(abs.(Matrix(emb0.z) .- Matrix(emb1.z))) > 1.0e-6

        Z1 = predict(emb1.encoder, StateSpaceSet(y))
        @test maximum(abs.(Matrix(Z1) .- Matrix(emb1.z))) < 1.0e-10
    end

    @testset "Decoder(z, y; asinh=true) standalone (no Embedding)" begin
        n_vars, N = 2, 60
        y = randn(N, n_vars) .* 5 .+ 2
        emb = Embedding(StateSpaceSet(y), 2, 1; reducer_delay = nothing,
            reducer_phase = PCAReducer(pratio = 0.99))
        z = emb.z
        n = length(z)
        Yt = StateSpaceSet(y[(end - n + 1):end, :])

        dec = Decoder(z, Yt; noise = Homoscedastic(), iterations = 5, asinh = true)
        @test dec isa TransformedDecoder
        @test outdim(dec) == n_vars

        z_last = Vector(z[end])
        fd = dec(z_last)
        @test fd isa FiniteDecoder && fd.decoder isa TransformedDecoder
        ysamp = rand(fd)
        @test dimension(ysamp) == n_vars
        @test all(isfinite, ysamp[1])
        @test abs(ysamp[1][1]) < 100   # native y scale (mean~2, std~5), not O(1) zscore/asinh scale

        m, v = mean_and_var(fd; n_samples = 300)
        @test all(isfinite, Matrix(m))
        @test all(x -> x >= 0, Matrix(v))

        # Every query method takes the transformed path, never the plain ζ-space one.
        DD = DelayDynamics
        @test !hasmethod(DD._dec_assemble_mean, Tuple{typeof(fd)})
        rng = MersenneTwister(4)
        @test abs(only(rand(rng, fd; idxs = 1)[1])) < 100
        for f in (mean, var, std)
            @test all(isfinite, Matrix(f(fd; n_samples = 50)))
        end
        μ, σ = mean_and_std(fd; n_samples = 50)
        @test all(isfinite, Matrix(μ)) && all(>=(0), Matrix(σ))
    end

    @testset "Propagator(z, y; asinh=true) standalone (no Embedding), Delta/Value/Joint" begin
        n_vars, N = 2, 80
        y = randn(N, n_vars) .* 4 .+ 1
        emb = Embedding(StateSpaceSet(y), 2, 1; reducer_delay = nothing,
            reducer_phase = PCAReducer(pratio = 0.99))
        z = emb.z
        n = length(z)
        Yt = StateSpaceSet(y[(end - n + 1):end, :])

        for mode in (ValueMode(), DeltaMode(), JointMode())
            prop = Propagator(
                z, Yt; prop_mode = mode, noise = Homoscedastic(),
                iterations = 5, asinh = true)
            @test prop isa TransformedDataPropagator
            zs = ColVecs(Matrix(z)[end:end, :]')   # last point, K=1
            fp = prop(zs)
            s = if mode isa DeltaMode || mode isa JointMode
                y_hist = Matrix(Yt)'[:, end:end]
                rand(fp, y_hist)
            else
                rand(fp)
            end
            @test dimension(s) == n_vars
            @test all(isfinite, s[1])
        end
    end

    @testset "extend_phase's input transform is the Propagator's own, and asinh shares it" begin
        n_vars, N = 2, 80
        y = randn(N, n_vars) .* 3

        # Same y, two embeddings differing only in `asinh` — the extended propagator's own
        # input-block transform depends only on y (aligned to z's length), never on emb.
        # (The base "standalone z,y matches emb-wrapped" equivalence lives in
        # test_propagator.jl, next to the ExtendedData*Propagator types themselves — this
        # file only covers what's specific to the asinh interaction.)
        emb_a = Embedding(
            StateSpaceSet(y), 2, 1; reducer_delay = nothing,
            reducer_phase = PCAReducer(pratio = 0.99), asinh = true)
        emb_b = Embedding(StateSpaceSet(y), 2, 1;
            reducer_delay = nothing, reducer_phase = PCAReducer(pratio = 0.99), asinh = false)

        prop1 = Propagator(emb_a, StateSpaceSet(y); extend_phase = true,
            asinh = false, noise = Homoscedastic(), iterations = 5)
        prop2 = Propagator(emb_b, StateSpaceSet(y); extend_phase = true,
            asinh = false, noise = Homoscedastic(), iterations = 5)
        @test !(prop1 isa TransformedDataPropagator)
        @test prop1 isa JointExtendedDataPropagator
        std1 = DelayDynamics._input_std(prop1)
        std2 = DelayDynamics._input_std(prop2)
        @test std1.mean == std2.mean
        @test std1.scale == std2.scale

        # asinh=true: the input block warps too, from the SAME fit that backs the target
        # inversion transform (`.transform`) — sliced, never independently re-fit.
        prop3 = Propagator(emb_b, StateSpaceSet(y); extend_phase = true,
            asinh = true, noise = Homoscedastic(), iterations = 5)
        @test prop3 isa TransformedDataPropagator
        @test prop3.propagator isa JointExtendedDataPropagator
        sliced = DelayDynamics._slice_std(DelayDynamics._input_std(prop3), prop3.vars_prop)
        @test sliced.mean == prop3.transform.mean
        @test sliced.scale == prop3.transform.scale

        # And the warp is real, not a no-op: roll the whole thing out end-to-end.
        dyn = DataDynamics(
            StateSpaceSet(y), 2, 1; extend_phase = true, asinh = true,
            reducer_delay = nothing, reducer_phase = PCAReducer(pratio = 0.99),
            noise = Homoscedastic(), iterations = 5
        )
        # DataDynamics(...; asinh=true) turns on asinh for both encoder and propagator
        @test dyn isa ExtendedDataDynamics
        @test has_asinh(dyn.embedding.encoder)
        @test dyn.propagator isa TransformedDataPropagator
        sol = solve(DiscreteProblem(dyn, StateSpaceSet(y), 4))
        @test all(isfinite, Matrix(sol.y))
    end

    @testset "Propagator(emb, y; ...) mirrors emb's asinh by default" begin
        n_vars, N = 2, 80
        y = randn(N, n_vars) .* 3

        emb_a = Embedding(
            StateSpaceSet(y), 2, 1; reducer_delay = nothing,
            reducer_phase = PCAReducer(pratio = 0.99), asinh = true)
        for extend_phase in (false, true)
            prop = Propagator(emb_a, StateSpaceSet(y); extend_phase,
                noise = Homoscedastic(), iterations = 5)
            @test prop isa TransformedDataPropagator
        end
        # explicit override still wins over the mirrored default
        prop_override = Propagator(emb_a, StateSpaceSet(y); extend_phase = true,
            asinh = false, noise = Homoscedastic(), iterations = 5)
        @test !(prop_override isa TransformedDataPropagator)

        emb_b = Embedding(StateSpaceSet(y), 2, 1;
            reducer_delay = nothing, reducer_phase = PCAReducer(pratio = 0.99), asinh = false)
        for extend_phase in (false, true)
            prop = Propagator(emb_b, StateSpaceSet(y); extend_phase,
                noise = Homoscedastic(), iterations = 5)
            @test !(prop isa TransformedDataPropagator)
        end
    end

    @testset "End-to-end Dynamics(y, d; asinh=true)" begin
        n_vars, N = 2, 100
        y = randn(N, n_vars) .* 2 .+ 1

        dyn_data = Dynamics(
            StateSpaceSet(y), 2, 1; asinh = true, prop_space = DataSpace(extend_phase = false),
            reducer_delay = nothing, reducer_phase = PCAReducer(pratio = 0.99),
            noise = Homoscedastic(), iterations = 5
        )
        @test dyn_data isa DataDynamics
        @test has_asinh(dyn_data.embedding.encoder)
        @test dyn_data.propagator isa TransformedDataPropagator

        dyn_ext = Dynamics(
            StateSpaceSet(y), 2, 1; asinh = true, prop_space = DataSpace(extend_phase = true),
            reducer_delay = nothing, reducer_phase = PCAReducer(pratio = 0.99),
            noise = Homoscedastic(), iterations = 5
        )
        @test dyn_ext isa ExtendedDataDynamics
        @test dyn_ext.propagator isa TransformedDataPropagator

        dyn_phase = Dynamics(
            StateSpaceSet(y), 2, 1; asinh = true, prop_space = PhaseSpace(),
            reducer_delay = nothing, reducer_phase = PCAReducer(pratio = 0.99),
            noise = Homoscedastic(), iterations = 5
        )
        @test dyn_phase isa PhaseDynamics
        @test dyn_phase.decoder isa TransformedDecoder
    end
end
