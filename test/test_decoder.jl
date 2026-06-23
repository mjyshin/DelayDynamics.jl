using DelayDynamics
using Random
using Test

@testset "Decoder" begin
    Random.seed!(7)
    n_vars, N = 2, 60
    y = randn(N, n_vars)   # N×M: samples × features

    emb = Embedding(StateSpaceSet(y), 2, 1; reducer_phase = :pca, pratio = 0.99)
    z = emb.z                                          # StateSpaceSet (n × P)
    n = length(emb.z)
    Yt = StateSpaceSet(y[(end - n + 1):end, :])        # aligned N×M slice → SSS

    dec = Decoder(z, Yt; heteroscedastic = false, progress = false)
    @test dec isa Decoder
    @test indim(dec) == outdim(emb.encoder)
    @test outdim(dec) == n_vars

    @testset "rand produces n_vars outputs" begin
        z_last = z[end]              # SVector{P, T}: last point
        fd_single = dec(Vector(z_last))              # pin → FiniteDecoder (1-point batch)
        y_sample = rand(fd_single)                   # → StateSpaceSet{D, T}, 1 point
        @test length(y_sample) == 1
        @test dimension(y_sample) == n_vars
        @test all(isfinite, y_sample[1])

        # Batch: last 3 points (P×3 column-major)
        Z_batch = ColVecs(transpose(Matrix(z)[(end - 2):end, :]))
        fd_batch = dec(Z_batch)
        Y_batch = rand(fd_batch)                     # → StateSpaceSet{D, T}, 3 points
        @test length(Y_batch) == 3
        @test dimension(Y_batch) == n_vars
    end
end
