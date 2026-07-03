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
        tr = DelayDynamics._fit_target_transform(y, vars)
        ζ = DelayDynamics._apply_target_transform(tr, y, vars)
        y_back = DelayDynamics._inverse_sample(tr, ζ[vars, :], eachindex(vars))
        @test y_back ≈ y[vars, :] atol = 1.0e-8
    end

    @testset "Embedding asinh=true changes z, preserves fit/apply symmetry" begin
        n_vars, N = 3, 100
        y = randn(N, n_vars) .* 2
        emb0 = Embedding(StateSpaceSet(y), 3, 1; reducer_phase = PCAReducer(pratio = 0.95), asinh = false)
        emb1 = Embedding(StateSpaceSet(y), 3, 1; reducer_phase = PCAReducer(pratio = 0.95), asinh = true)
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
        emb = Embedding(StateSpaceSet(y), 2, 1; reducer_phase = PCAReducer(pratio = 0.99))
        z = emb.z
        n = length(z)
        Yt = StateSpaceSet(y[(end - n + 1):end, :])

        dec = Decoder(z, Yt; noise = Homoscedastic(), asinh = true)
        @test dec isa TransformedDecoder
        @test outdim(dec) == n_vars

        z_last = Vector(z[end])
        fd = dec(z_last)
        @test fd isa TransformedFiniteDecoder
        ysamp = rand(fd)
        @test dimension(ysamp) == n_vars
        @test all(isfinite, ysamp[1])
        @test abs(ysamp[1][1]) < 100   # native y scale (mean~2, std~5), not O(1) zscore/asinh scale

        m, v = mean_and_var(fd; n_samples = 300)
        @test all(isfinite, Matrix(m))
        @test all(x -> x >= 0, Matrix(v))
    end

    @testset "Propagator(z, y; asinh=true) standalone (no Embedding), Delta/Value/Joint" begin
        n_vars, N = 2, 80
        y = randn(N, n_vars) .* 4 .+ 1
        emb = Embedding(StateSpaceSet(y), 2, 1; reducer_phase = PCAReducer(pratio = 0.99))
        z = emb.z
        n = length(z)
        Yt = StateSpaceSet(y[(end - n + 1):end, :])

        for mode in (ValueMode(), DeltaMode(), JointMode())
            prop = Propagator(z, Yt; prop_mode = mode, noise = Homoscedastic(), asinh = true)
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

    @testset "extend_phase's input standardization is the Propagator's own, not emb's" begin
        n_vars, N = 2, 80
        y = randn(N, n_vars) .* 3

        # Same y, two embeddings differing only in `asinh` — the extended propagator's own
        # input-block z-score transform depends only on y (aligned to z's length), so it
        # must come out identical regardless of which emb.z it's paired with.
        emb_a = Embedding(StateSpaceSet(y), 2, 1; reducer_phase = PCAReducer(pratio = 0.99), asinh = true)
        emb_b = Embedding(StateSpaceSet(y), 2, 1; reducer_phase = PCAReducer(pratio = 0.99), asinh = false)

        prop1 = Propagator(emb_a, StateSpaceSet(y); extend_phase = true, asinh = false, noise = Homoscedastic())
        prop2 = Propagator(emb_b, StateSpaceSet(y); extend_phase = true, asinh = false, noise = Homoscedastic())
        @test !(prop1 isa TransformedDataPropagator)
        @test prop1 isa JointExtendedDataPropagator
        std1 = DelayDynamics._input_std(prop1)
        std2 = DelayDynamics._input_std(prop2)
        @test std1.mean == std2.mean
        @test std1.scale == std2.scale

        # asinh=true still only wraps the target (Phase 1: the extend_phase input block is
        # never asinh'd, regardless of emb's own asinh setting or the propagator's own).
        prop3 = Propagator(emb_b, StateSpaceSet(y); extend_phase = true, asinh = true, noise = Homoscedastic())
        @test prop3 isa TransformedDataPropagator
        @test prop3.prop isa JointExtendedDataPropagator
    end

    @testset "Propagator(z, y; extend_phase=true) matches Propagator(emb, y; extend_phase=true)" begin
        n_vars, N = 2, 80
        y = randn(N, n_vars) .* 3 .+ 1

        emb = Embedding(StateSpaceSet(y), 2, 1; reducer_phase = PCAReducer(pratio = 0.99))
        z = emb.z

        p_standalone = Propagator(z, StateSpaceSet(y); prop_mode = JointMode(), extend_phase = true, noise = Homoscedastic())
        p_wrapped = Propagator(emb, StateSpaceSet(y); prop_mode = JointMode(), extend_phase = true, noise = Homoscedastic())

        std_s = DelayDynamics._input_std(p_standalone)
        std_w = DelayDynamics._input_std(p_wrapped)
        @test std_s.mean == std_w.mean
        @test std_s.scale == std_w.scale

        # Standalone form needs no Embedding in scope at all.
        p_bare = Propagator(z, StateSpaceSet(y); prop_mode = JointMode(), extend_phase = true, noise = Homoscedastic())
        @test p_bare isa JointExtendedDataPropagator
    end

    @testset "Propagator(emb, y; ...) mirrors emb's asinh by default" begin
        n_vars, N = 2, 80
        y = randn(N, n_vars) .* 3

        emb_a = Embedding(StateSpaceSet(y), 2, 1; reducer_phase = PCAReducer(pratio = 0.99), asinh = true)
        for extend_phase in (false, true)
            prop = Propagator(emb_a, StateSpaceSet(y); extend_phase, noise = Homoscedastic())
            @test prop isa TransformedDataPropagator
        end
        # explicit override still wins over the mirrored default
        prop_override = Propagator(emb_a, StateSpaceSet(y); extend_phase = true, asinh = false, noise = Homoscedastic())
        @test !(prop_override isa TransformedDataPropagator)

        emb_b = Embedding(StateSpaceSet(y), 2, 1; reducer_phase = PCAReducer(pratio = 0.99), asinh = false)
        for extend_phase in (false, true)
            prop = Propagator(emb_b, StateSpaceSet(y); extend_phase, noise = Homoscedastic())
            @test !(prop isa TransformedDataPropagator)
        end
    end

    @testset "DataDynamics mirrors asinh set via kwargs_embedding (not just the top-level flag)" begin
        n_vars, N = 2, 100
        y = randn(N, n_vars) .* 2 .+ 1

        dyn = DataDynamics(
            StateSpaceSet(y), 2, 1;
            kwargs_embedding = (; reducer_phase = PCAReducer(pratio = 0.99), asinh = true),
            kwargs_propagator = (; noise = Homoscedastic()),
        )
        @test has_asinh(dyn.encoder)
        @test dyn.propagator isa TransformedDataPropagator
    end

    @testset "End-to-end Dynamics(y, d; asinh=true)" begin
        n_vars, N = 2, 100
        y = randn(N, n_vars) .* 2 .+ 1

        dyn_data = Dynamics(
            StateSpaceSet(y), 2, 1; asinh = true,
            kwargs_embedding = (; reducer_phase = PCAReducer(pratio = 0.99)),
            kwargs_propagator = (; noise = Homoscedastic()),
        )
        @test dyn_data isa DataDynamics
        @test has_asinh(dyn_data.encoder)
        @test dyn_data.propagator isa TransformedDataPropagator

        dyn_ext = Dynamics(
            StateSpaceSet(y), 2, 1; asinh = true, extend_phase = true,
            kwargs_embedding = (; reducer_phase = PCAReducer(pratio = 0.99)),
            kwargs_propagator = (; noise = Homoscedastic()),
        )
        @test dyn_ext isa ExtendedDataDynamics
        @test dyn_ext.propagator isa TransformedDataPropagator

        dyn_phase = Dynamics(
            StateSpaceSet(y), 2, 1; asinh = true, prop_space = PhaseSpace(),
            kwargs_embedding = (; reducer_phase = PCAReducer(pratio = 0.99)),
            kwargs_propagator = (; noise = Homoscedastic()),
            kwargs_decoder = (; noise = Homoscedastic()),
        )
        @test dyn_phase isa PhaseDynamics
        @test dyn_phase.decoder isa TransformedDecoder
    end
end
