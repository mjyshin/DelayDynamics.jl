using DelayDynamics
using Random
using Statistics
using Test

@testset "Encoder pipeline" begin
    Random.seed!(6)
    n_vars, N = 3, 80
    y = randn(N, n_vars)   # N×M: samples × features (user-facing convention)
    Y = Matrix(y')          # M×N: features × samples (for predict! / predict_step calls)

    @testset "embed(...) basic shapes" begin
        emb = Embedding(StateSpaceSet(y), 3, 1; reducer_phase = PCAReducer(pratio = 0.95))
        @test indim(emb.encoder) == n_vars
        @test outdim(emb.encoder) >= 1
        @test dimension(emb.z) == outdim(emb.encoder)
        @test length(emb.z) > 0
    end

    @testset "predict(...) ≈ embed.phase (PCA pipeline)" begin
        emb = Embedding(StateSpaceSet(y), 3, 1; reducer_phase = PCAReducer(pratio = 0.95))
        Z = predict(emb.encoder, StateSpaceSet(y))              # N×M input → StateSpaceSet
        @test dimension(Z) == outdim(emb.encoder)
        @test length(Z) == length(emb.z)
        @test maximum(abs.(Matrix(Z) .- Matrix(emb.z))) < 1.0e-10
    end

    @testset "predict_step(enc, Y_full) auto-slices last delay_window columns" begin
        emb = Embedding(StateSpaceSet(y), 3, 1; reducer_phase = PCAReducer(pratio = 0.95))
        enc = emb.encoder

        w = delay_window(enc.d, enc.τ)
        Yw = Y[:, (end - w + 1):end]   # Y is already M×N column-major

        z_auto = predict_step(enc, Y)
        z_manual = predict_step(enc, Yw)
        @test length(z_auto) == outdim(enc)
        @test z_auto ≈ z_manual atol = 1.0e-12
    end

    @testset "predict_step!(z, enc, Y_window) byte-equals predict(.)[end]" begin
        emb = Embedding(StateSpaceSet(y), 3, 1; reducer_phase = PCAReducer(pratio = 0.95))
        enc = emb.encoder

        w = delay_window(enc.d, enc.τ)
        Yw = Y[:, (end - w + 1):end]

        z = Vector{eltype(enc)}(undef, outdim(enc))
        cache = make_step_cache(enc)
        predict_step!(z, enc, Yw; cache = cache)

        Z = predict(enc, StateSpaceSet(y))                     # StateSpaceSet
        @test z ≈ Vector(Z[end]) atol = 1.0e-10
    end

    @testset "uses_umap detection" begin
        Random.seed!(99)
        emb_pca = Embedding(StateSpaceSet(y), 3, 1; reducer_phase = PCAReducer(pratio = 0.95))
        @test !uses_umap(emb_pca.encoder)
    end

    @testset "conditional std_delay stage" begin
        # Fit only when a delay reducer applied AND a phase reducer follows.
        emb_both = Embedding(StateSpaceSet(y), 3, 1;
            reducer_delay = PCAReducer(), reducer_phase = PCAReducer(pratio = 0.95))
        @test emb_both.encoder.std_delay isa StatsBase.ZScoreTransform
        # fit/predict symmetry must hold with the extra stage
        Zb = predict(emb_both.encoder, StateSpaceSet(y))
        @test maximum(abs.(Matrix(Zb) .- Matrix(emb_both.z))) < 1.0e-10

        # No phase reducer → std_phase already covers it → std_delay is NoStage.
        emb_nophase = Embedding(StateSpaceSet(y), 3, 1;
            reducer_delay = PCAReducer(), reducer_phase = nothing)
        @test emb_nophase.encoder.std_delay isa DelayDynamics.NoStage

        # No delay reducer → nothing to standardize between stages → NoStage.
        emb_nodelay = Embedding(StateSpaceSet(y), 3, 1;
            reducer_delay = nothing, reducer_phase = PCAReducer(pratio = 0.95))
        @test emb_nodelay.encoder.std_delay isa DelayDynamics.NoStage
    end
end
