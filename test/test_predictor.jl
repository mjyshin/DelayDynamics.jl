## Tests for MO Gaussian Process types (replaces the old Predictor tests)

using DelayDynamics
using Random
using Statistics
using StatsBase
using Test

@testset "MO GaussianProcess" begin
    Random.seed!(7)
    P, D, N = 3, 2, 60
    X = randn(P, N)           # P×N inputs
    Y = randn(D, N)           # D×N outputs

    @testset "IndependentImprovedMLHGP via fit(GaussianProcess, X, Y)" begin
        gp = fit(GaussianProcess, X, Y; noise = Homoscedastic())
        @test gp isa IndependentHomoscedasticGP
        @test indim(gp) == P
        @test outdim(gp) == D

        Xq = randn(P, 5)
        fgp = gp(Xq)
        @test fgp isa FiniteMOGP
        @test indim(fgp) == P
        @test outdim(fgp) == D

        μ  = mean(fgp)
        σ² = var(fgp)
        @test size(μ)  == (D, 5)
        @test size(σ²) == (D, 5)
        @test all(σ² .> 0)
        @test size(std(fgp)) == (D, 5)
        @test std(fgp) ≈ sqrt.(σ²)

        s = rand(fgp)
        @test size(s) == (D, 5)

        μ2, σ²2 = mean_and_var(fgp)
        @test μ2 ≈ μ
        @test σ²2 ≈ σ²
        @test mean_and_std(fgp)[1] ≈ μ
    end

    @testset "1-row Y reduces to SO GP" begin
        gp = fit(GaussianProcess, X, Y[1:1, :]; noise = Homoscedastic())
        @test gp isa AbstractHomoscedasticGP
    end

    @testset "IndependentMLHGP" begin
        gp = fit(GaussianProcess, X, Y; noise = MLHGP())
        @test gp isa IndependentMLHGP
        @test size(mean(gp(randn(P, 3)))) == (D, 3)
    end

    @testset "IndependentImprovedMLHGP (default)" begin
        gp = fit(GaussianProcess, X, Y)
        @test gp isa IndependentImprovedMLHGP
        @test outdim(gp) == D
    end

    @testset "save_gp / load_gp roundtrip — IndependentHomoscedasticGP" begin
        gp = fit(GaussianProcess, X, Y; noise = Homoscedastic())
        path = tempname() * ".jld2"
        save_gp(path, gp)
        gp2 = load_gp(path)
        @test gp2 isa IndependentHomoscedasticGP
        @test outdim(gp2) == D
        Xq = randn(P, 3)
        @test mean(gp(Xq)) ≈ mean(gp2(Xq))
        rm(path)
    end

end
