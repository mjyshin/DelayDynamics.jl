using DelayForecasts
using DelayForecasts.DiffusionMaps: DiffusionMap, transform
using LinearAlgebra
using Random
using Statistics
using Test

@testset "DiffusionMaps" begin
    Random.seed!(1)
    n_vars, n = 4, 80
    X = randn(n_vars, n)

    @testset "fit / indim / outdim / eltype" begin
        dmap = fit(DiffusionMap, X; n_components=3, n_neighbors=15)
        @test dmap isa DiffusionMap
        @test indim(dmap)  == n_vars
        @test outdim(dmap) == 3
        @test eltype(dmap) == eltype(X)
        @test size(dmap)   == (n_vars, 3)
    end

    @testset "Float32 precision" begin
        X32 = Float32.(X)
        dmap32 = fit(DiffusionMap, X32; n_components=3, n_neighbors=15)
        @test eltype(dmap32) == Float32
        Z32 = transform(dmap32, X32)
        @test eltype(Z32) == Float32
        @test size(Z32) == (3, n)
    end

    @testset "transform on training data" begin
        dmap = fit(DiffusionMap, X; n_components=2, n_neighbors=15)
        Z_train = transform(dmap)                  # diffusion coordinates of training data
        Z_oos   = transform(dmap, X)               # Nyström extension on the same points

        @test size(Z_train) == (2, n)
        @test size(Z_oos)   == (2, n)
        # Each component should have non-zero spread
        @test all(>(0), std(Z_train, dims=2))
        @test all(>(0), std(Z_oos,   dims=2))
    end

    @testset "transform on new points" begin
        dmap = fit(DiffusionMap, X; n_components=2, n_neighbors=15)
        Xnew = randn(n_vars, 7)
        Znew = transform(dmap, Xnew)
        @test size(Znew) == (2, 7)
        @test all(isfinite, Znew)
    end

    @testset "argument validation" begin
        @test_throws ArgumentError fit(DiffusionMap, X; n_components=2, n_neighbors=0)
    end
end
