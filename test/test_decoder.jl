using DelayDynamics
using Random
using Test

@testset "Decoder" begin
    Random.seed!(7)
    n_vars, N = 2, 60
    y = randn(N, n_vars)   # N×M: samples × features

    emb = embed(y, 2, 1; reduce_phase = :pca, pratio = 0.99)
    z = emb.z                                          # StateSpaceSet (n × P)
    n = length(emb.z)
    Yt = StateSpaceSet(y[(end - n + 1):end, :])              # aligned N×M slice → SSS

    dec = Decoder(z, Yt; heteroscedastic = false, progress = false)
    @test dec isa Decoder
    @test indim(dec) == outdim(emb.encoder)
    @test outdim(dec) == n_vars

    @testset "rand produces n_vars outputs" begin
        z_last = z[end]              # SVector{P, T}: last point
        y_sample = rand(dec, Vector(z_last))
        @test length(y_sample) == n_vars
        @test all(isfinite, y_sample)

        # Batch: last 3 points
        Z_batch = transpose(Matrix(z)[(end - 2):end, :])    # (P × 3)
        Y_batch = rand(dec, Z_batch)
        @test size(Y_batch) == (n_vars, 3)
    end
end
