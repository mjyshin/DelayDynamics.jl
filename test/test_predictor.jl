## Tests for MIMO Gaussian Process types (replaces the old Predictor tests)

using DelayDynamics
using Random
using Statistics
using StatsBase
using Test

@testset "MIMO GaussianProcess" begin
    Random.seed!(7)
    P, D, N = 3, 2, 60
    X = randn(P, N)           # P×N inputs
    Y = randn(D, N)           # D×N outputs

    @testset "IndepImprovedMLHGP via fit(GaussianProcess, X, Y)" begin
        gp = fit(GaussianProcess, X, Y; method = :homoscedastic)
        @test gp isa IndepHomoscedasticGP
        @test indim(gp) == P
        @test outdim(gp) == D

        Xq = randn(P, 5)
        fgp = gp(Xq)
        @test fgp isa FiniteMIMOGP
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

    @testset "1-row Y reduces to MISO GP" begin
        gp = fit(GaussianProcess, X, Y[1:1, :]; method = :homoscedastic)
        @test gp isa HomoscedasticGP
    end

    @testset "IndepMLHGP" begin
        gp = fit(GaussianProcess, X, Y; method = :mlhgp)
        @test gp isa IndepMLHGP
        @test size(mean(gp(randn(P, 3)))) == (D, 3)
    end

    @testset "IndepImprovedMLHGP (default)" begin
        gp = fit(GaussianProcess, X, Y)
        @test gp isa IndepImprovedMLHGP
        @test outdim(gp) == D
    end

    @testset "save_gp / load_gp roundtrip — IndepHomoscedasticGP" begin
        gp = fit(GaussianProcess, X, Y; method = :homoscedastic)
        path = tempname() * ".jld2"
        save_gp(path, gp)
        gp2 = load_gp(path)
        @test gp2 isa IndepHomoscedasticGP
        @test outdim(gp2) == D
        Xq = randn(P, 3)
        @test mean(gp(Xq)) ≈ mean(gp2(Xq))
        rm(path)
    end

end
