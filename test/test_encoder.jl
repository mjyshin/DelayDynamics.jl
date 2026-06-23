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
        emb = Embedding(StateSpaceSet(y), 3, 1; reducer_phase = :pca, pratio = 0.95)
        @test indim(emb.encoder) == n_vars
        @test outdim(emb.encoder) >= 1
        @test dimension(emb.z) == outdim(emb.encoder)
        @test length(emb.z) > 0
    end

    @testset "predict(...) ≈ embed.phase (PCA pipeline)" begin
        emb = Embedding(StateSpaceSet(y), 3, 1; reducer_phase = :pca, pratio = 0.95)
        Z = predict(emb.encoder, StateSpaceSet(y))              # N×M input → StateSpaceSet
        @test dimension(Z) == outdim(emb.encoder)
        @test length(Z) == length(emb.z)
        @test maximum(abs.(Matrix(Z) .- Matrix(emb.z))) < 1.0e-10
    end

    @testset "predict_step(enc, Y_full) auto-slices last delay_window columns" begin
        emb = Embedding(StateSpaceSet(y), 3, 1; reducer_phase = :pca, pratio = 0.95)
        enc = emb.encoder

        w = delay_window(enc.d, enc.τ)
        Yw = Y[:, (end - w + 1):end]   # Y is already M×N column-major

        z_auto = predict_step(enc, Y)
        z_manual = predict_step(enc, Yw)
        @test length(z_auto) == outdim(enc)
        @test z_auto ≈ z_manual atol = 1.0e-12
    end

    @testset "predict_step!(z, enc, Y_window) byte-equals predict(.)[end]" begin
        emb = Embedding(StateSpaceSet(y), 3, 1; reducer_phase = :pca, pratio = 0.95)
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
        emb_pca = Embedding(StateSpaceSet(y), 3, 1; reducer_phase = :pca, pratio = 0.95)
        @test !uses_umap(emb_pca.encoder)
    end
end
