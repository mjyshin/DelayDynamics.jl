using DelayDynamics
using DelayDynamics: FiniteDecoder
using DelayDynamics.DynamicalSystemsBase.StateSpaceSets: SVector
using Random
using Test

include("../helpers.jl")

@testset "Decoder" begin
    Random.seed!(7)
    n_vars, N = 2, 60
    y = randn(N, n_vars)   # N×M: samples × features

    emb = fit_emb(StateSpaceSet(y), 2, 1;
        reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))
    z = emb.z                                          # StateSpaceSet (n × P)
    n = length(emb.z)
    Yt = StateSpaceSet(y[(end - n + 1):end, :])        # aligned N×M slice → SSS

    dec = fit_dec(z, Yt; noise = Homoscedastic())
    @test dec isa Decoder
    @test indim(dec) == outdim(emb.encoder)
    @test outdim(dec) == n_vars

    @testset "selecting a row the decoder does not decode throws" begin
        fd = dec(Vector(z[end]))
        @test_throws "not decoded" mean(fd; idxs = 3)
        @test_throws "not decoded" rand(fd; idxs = [1, 3])
    end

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

    @testset "mean/var/std/mean_and_var/mean_and_std on a plain (non-transformed) FiniteDecoder" begin
        # `rand` is exercised above; the direct-computation moment accessors (as opposed
        # to the transformed `FiniteDecoder`'s Monte-Carlo path, covered in test_transform.jl) are
        # otherwise never called on a base Decoder anywhere in the suite.
        Z_batch = ColVecs(transpose(Matrix(z)[(end - 2):end, :]))
        fd = dec(Z_batch)

        μ = mean(fd)
        @test length(μ) == 3
        @test dimension(μ) == n_vars
        @test all(isfinite, Matrix(μ))

        σ2 = var(fd)
        @test dimension(σ2) == n_vars
        # y(t) is a row of the delay window that z(t) reduces, so the decoder is almost exact
        # at these training points: the variance is about 1e-9, and roundoff below 0 is
        # floored to exactly 0.
        @test all(Matrix(σ2) .>= 0)
        @test maximum(Matrix(σ2)) < 1e-6
        # Away from the training points the variance is strictly positive.
        fd_far = dec(ColVecs(3 .* randn(MersenneTwister(1), indim(dec), 4)))
        @test all(Matrix(var(fd_far)) .> 0)

        σ = std(fd)
        @test Matrix(σ) ≈ sqrt.(Matrix(σ2))

        μ2, σ2_2 = mean_and_var(fd)
        @test Matrix(μ2) ≈ Matrix(μ)
        @test Matrix(σ2_2) ≈ Matrix(σ2)

        μ3, σ3 = mean_and_std(fd)
        @test Matrix(μ3) ≈ Matrix(μ)
        @test Matrix(σ3) ≈ Matrix(σ)
    end

    @testset "constructor validation" begin
        # fit_dec(z, y; ...) always derives disjoint/sorted/positive idxs_independent/idxs_correlated
        # internally, so these invariants can only be violated by calling the low-level
        # positional Decoder(gp_independent, gp_correlated, idxs_independent, idxs_correlated) constructor
        # directly — still worth guarding since it's public API.
        dec_corr = fit_dec(z, Yt; noise = Homoscedastic(), correlate = ResidualCopula())
        @test only(dec_corr.predictor.gps_correlated) !== nothing
        gp_i, gp_c = only(dec.predictor.gps_independent),
        only(dec_corr.predictor.gps_correlated)   # both outdim == n_vars == 2

        @test_throws ArgumentError Decoder(nothing, nothing, Int[], Int[])
        @test_throws ArgumentError Decoder(gp_i, gp_c, [1, 2], [2, 3])   # not disjoint
        @test_throws ArgumentError Decoder(gp_i, nothing, [0, 1], Int[])   # non-positive
        @test_throws ArgumentError Decoder(gp_i, nothing, [2, 1], Int[])   # unsorted
        @test_throws DimensionMismatch Decoder(gp_i, nothing, [1], Int[])   # length mismatch
        @test_throws "predict must be a subset of the rows of y, got [5]" fit_dec(
            z, Yt; predict = 5, noise = Homoscedastic(), iterations = 5)
    end
end
