using DelayDynamics
using Random
using Statistics
using Test

@testset "Encoder pipeline" begin
    Random.seed!(6)
    n_vars, n = 3, 80
    Y = randn(n, n_vars)   # N×M: samples × features (user-facing convention)
    Ym = Matrix(Y')          # M×N: features × samples (for predict calls)

    @testset "embed(...) basic shapes" begin
        emb = embed(Y, 3, 1; reduce_phase = :pca, pratio = 0.95)
        @test indim(emb.encoder) == n_vars
        @test outdim(emb.encoder) >= 1
        @test dimension(emb.z) == outdim(emb.encoder)
        @test length(emb.z) > 0
    end

    @testset "predict(...) ≈ embed.phase (PCA pipeline)" begin
        emb = embed(Y, 3, 1; reduce_phase = :pca, pratio = 0.95)
        Z = predict(emb.encoder, Y)                         # N×M input → StateSpaceSet
        @test dimension(Z) == outdim(emb.encoder)
        @test length(Z) == length(emb.z)
        @test maximum(abs.(Matrix(Z) .- Matrix(emb.z))) < 1.0e-10
    end

    @testset "predict_step(enc, Y_full) auto-slices last delay_window columns" begin
        emb = embed(Y, 3, 1; reduce_phase = :pca, pratio = 0.95)
        enc = emb.encoder

        w = delay_window(enc.d, enc.τ)
        Yw = Ym[:, (end - w + 1):end]

        z_auto = predict_step(enc, Ym)
        z_manual = predict_step(enc, Yw)
        @test length(z_auto) == outdim(enc)
        @test z_auto ≈ z_manual atol = 1.0e-12
    end

    @testset "predict_step!(z, enc, Y_window) byte-equals predict(.)[end]" begin
        emb = embed(Y, 3, 1; reduce_phase = :pca, pratio = 0.95)
        enc = emb.encoder

        w = delay_window(enc.d, enc.τ)
        Yw = Ym[:, (end - w + 1):end]

        z = Vector{eltype(enc)}(undef, outdim(enc))
        cache = make_step_cache(enc)
        predict_step!(z, enc, Yw; cache = cache)

        Z = predict(enc, Y)                                    # StateSpaceSet
        @test z ≈ Vector(Z[end]) atol = 1.0e-10
    end

    @testset "uses_umap detection" begin
        Random.seed!(99)
        emb_pca = embed(Y, 3, 1; reduce_phase = :pca, pratio = 0.95)
        @test !uses_umap(emb_pca.encoder)
    end
end
