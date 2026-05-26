using DelayForecasts
using Random
using Statistics
using Test

@testset "Encoder pipeline" begin
    Random.seed!(6)
    n_vars, n = 3, 80
    Y  = randn(n, n_vars)   # N×M: samples × features (user-facing convention)
    Ym = Matrix(Y')          # M×N: features × samples (for transform calls)

    @testset "embed(...) basic shapes" begin
        emb = embed(Y, 3, 1; reduce_phase=:pca, pratio=0.95)
        @test indim(emb.encoder)  == n_vars
        @test outdim(emb.encoder) >= 1
        @test dimension(emb.z) == outdim(emb.encoder)
        @test length(emb.z) > 0
    end

    @testset "transform(...) ≈ embed.phase (PCA pipeline)" begin
        emb = embed(Y, 3, 1; reduce_phase=:pca, pratio=0.95)
        Z   = transform(emb.encoder, Y)                       # N×M input → StateSpaceSet
        @test dimension(Z) == outdim(emb.encoder)
        @test length(Z)    == length(emb.z)
        @test maximum(abs.(Matrix(Z) .- Matrix(emb.z))) < 1e-10
    end

    @testset "transform_step(enc, Y_full) auto-slices last delay_window columns" begin
        emb = embed(Y, 3, 1; reduce_phase=:pca, pratio=0.95)
        enc = emb.encoder

        w  = delay_window(enc.d, enc.τ)
        Yw = Ym[:, end - w + 1 : end]

        z_auto   = transform_step(enc, Ym)
        z_manual = transform_step(enc, Yw)
        @test length(z_auto) == outdim(enc)
        @test z_auto ≈ z_manual atol=1e-12
    end

    @testset "transform_step!(z, enc, Y_window) byte-equals transform(.)[:, end]" begin
        emb = embed(Y, 3, 1; reduce_phase=:pca, pratio=0.95)
        enc = emb.encoder

        w  = delay_window(enc.d, enc.τ)
        Yw = Ym[:, end - w + 1 : end]

        z = Vector{eltype(enc)}(undef, outdim(enc))
        cache = make_step_cache(enc)
        transform_step!(z, enc, Yw; cache=cache)

        Z = transform(enc, Y)                                  # StateSpaceSet
        @test z ≈ Vector(Z[end]) atol=1e-10
    end

    @testset "uses_umap detection" begin
        Random.seed!(99)
        emb_pca  = embed(Y, 3, 1; reduce_phase=:pca, pratio=0.95)
        @test !uses_umap(emb_pca.encoder)
    end
end
