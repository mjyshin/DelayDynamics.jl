using DelayForecasts
using Random
using Test

@testset "Decoder" begin
    Random.seed!(7)
    n_vars, n = 2, 60
    Y = randn(n_vars, n)

    emb = embed(Y, 2, 1; reduce_phase=:pca, pratio=0.99)
    Z   = emb.z     # StateSpaceSet (samples × dims)
    Yt  = emb.y      # StateSpaceSet (samples × dims)

    # New constructor: pass SSS directly.
    dec = Decoder(Z, Yt; heteroscedastic=false, progress=false)
    @test dec isa Decoder
    @test indim(dec)  == outdim(emb.encoder)
    @test outdim(dec) == n_vars

    @testset "rand produces n_vars outputs" begin
        z = Z[end]              # SVector{P, T}: last point
        y_sample = rand(dec, Vector(z))
        @test length(y_sample) == n_vars
        @test all(isfinite, y_sample)

        # Batch: last 3 points
        Z_batch = transpose(Matrix(Z)[end-2:end, :])    # (P × 3)
        Y_batch = rand(dec, Z_batch)
        @test size(Y_batch) == (n_vars, 3)
    end
end
