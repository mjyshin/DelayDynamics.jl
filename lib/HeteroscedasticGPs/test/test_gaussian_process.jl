## Tests for multi-output GP types

using HeteroscedasticGPs
using KernelFunctions
using Statistics: mean, var, std, cov
using HeteroscedasticGPs: FiniteMOGP
using Random
using Statistics
using StatsBase
using Test

@testset "IndependentMOGP" begin
    Random.seed!(7)
    P, D, N = 3, 2, 60
    X = randn(P, N)           # P×N inputs
    Y = randn(D, N)           # D×N outputs
    fit_kw = (; iterations = 5)
    gp_hom = fit(IndependentMOGP, X, Y; noise = Homoscedastic(), fit_kw...)

    @testset "fit(IndependentMOGP, X, Y; noise = Homoscedastic())" begin
        gp = gp_hom
        @test gp isa IndependentMOGP
        @test all(m -> m isa HomoscedasticGP, gp.models)
        @test indim(gp) == P
        @test outdim(gp) == D

        Xq = randn(P, 5)
        fgp = gp(Xq)
        @test fgp isa FiniteMOGP
        @test indim(fgp) == P
        @test outdim(fgp) == D

        μ = mean(fgp)
        σ² = var(fgp)
        @test size(μ) == (D, 5)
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

    @testset "1-row Y: router gives a single-output GP, fit target an IndependentMOGP" begin
        gp = HeteroscedasticGPs._fit_gp(
            X, Y[1:1, :]; noise = Homoscedastic(), fit_kw...)
        @test gp isa HomoscedasticGP
        gp1 = fit(IndependentMOGP, X, Y[1:1, :]; noise = Homoscedastic(), fit_kw...)
        @test gp1 isa IndependentMOGP && outdim(gp1) == 1
        @test mean(gp1(X[:, 1:4])) == reshape(mean(gp(ColVecs(X[:, 1:4]))), 1, :)
        @test_throws ArgumentError fit(ResidualCopulaGP, X, Y[1:1, :])
    end

    @testset "MLHGP models" begin
        gp = fit(IndependentMOGP, X, Y; noise = MLHGP(maxiter = 1), fit_kw...)
        @test all(m -> m isa HeteroscedasticGP && m.spec == MLHGP(maxiter = 1), gp.models)
        @test size(mean(gp(randn(P, 3)))) == (D, 3)
    end

    @testset "ImprovedMLHGP models (default)" begin
        gp = fit(IndependentMOGP, X, Y; fit_kw...)
        @test all(m -> m isa HeteroscedasticGP && m.spec == ImprovedMLHGP(), gp.models)
        @test outdim(gp) == D
    end

    @testset "save_gp / load_gp roundtrip — homoscedastic IndependentMOGP" begin
        gp = gp_hom
        path = tempname() * ".jld2"
        save_gp(path, gp)
        gp2 = load_gp(path)
        @test gp2 isa IndependentMOGP
        @test outdim(gp2) == D
        Xq = randn(P, 3)
        @test mean(gp(Xq)) ≈ mean(gp2(Xq))
        rm(path)
    end
end
