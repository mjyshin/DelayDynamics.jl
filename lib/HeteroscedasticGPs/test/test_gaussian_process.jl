## Tests for multi-output GP types

using HeteroscedasticGPs
using JLD2: JLD2
using KernelFunctions
using LinearAlgebra: Diagonal
using Statistics: mean, var, std, cov
using Distributions: MvNormal
using Random
using Statistics
using StatsBase
using Test

@testset "IndependentMOGP" begin
    Random.seed!(7)
    P, D, N = 3, 2, 60
    Xm = randn(P, N)
    X = ColVecs(Xm)           # N points of length P
    Y = ColVecs(randn(D, N))  # N points of length D
    hom = Homoscedastic(; iterations = 5)
    gp_hom = fit(Independent(; noise = hom), X, Y)

    @testset "fit(Independent(; noise = Homoscedastic()), X, Y)" begin
        gp = gp_hom
        @test gp isa IndependentMOGP
        @test all(m -> m isa HomoscedasticGP, gp.models)
        @test size(gp) == (P, D)

        Xq = ColVecs(randn(P, 5))
        fgp = gp(Xq)
        @test fgp isa FiniteMOGP
        @test size(fgp.gp) == (P, D)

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

        # One diagonal MvNormal per point, with the moments of the batch
        ms = marginals(fgp)
        @test length(ms) == 5 && all(m -> m isa MvNormal, ms)
        @test all(mean(ms[n]) ≈ μ[:, n] && var(ms[n]) ≈ σ²[:, n] for n in 1:5)
        @test cov(ms[2]) == Diagonal(σ²[:, 2])
        @test only(marginals(gp([Xq[3]]))) == ms[3]
        # One input form only: no raw matrix, and no `cov` of the whole batch
        @test_throws MethodError gp(Xm[:, 1:5])
        @test_throws "one point" gp(Xm[:, 1])    # P reals are P one-dimensional points
        @test_throws MethodError cov(fgp)
    end

    @testset "1-row Y: a one-model IndependentMOGP, the same as the single-output GP" begin
        y = Y.X[1, :]
        gp = fit(hom, X, y)
        @test gp isa HomoscedasticGP
        gp1 = fit(Independent(; noise = hom), X, y)    # a vector of reals: D = 1
        @test gp1 isa IndependentMOGP && size(gp1, 2) == 1
        Xq = ColVecs(Xm[:, 1:4])
        @test mean(gp1(Xq)) == reshape(mean(gp(Xq)), 1, :)
        @test_throws ArgumentError fit(ResidualCopula(), X, y)
    end

    @testset "MLHGP models" begin
        ml = MLHGP(; maxiter = 1, iterations = 5)
        gp = fit(Independent(; noise = ml), X, Y)
        @test all(m -> m isa HeteroscedasticGP && m.spec === ml, gp.models)
        @test size(mean(gp(ColVecs(randn(P, 3))))) == (D, 3)
    end

    @testset "ImprovedMLHGP models (default)" begin
        gp = fit(Independent(; noise = ImprovedMLHGP(; iterations = 5)), X, Y)
        @test all(m -> m isa HeteroscedasticGP && m.spec isa ImprovedMLHGP, gp.models)
        @test HeteroscedasticGPs._noise(Independent()) == ImprovedMLHGP()    # noise = nothing
        @test size(gp, 2) == D
    end

    @testset "save_gp / load_gp roundtrip — homoscedastic IndependentMOGP" begin
        gp = gp_hom
        path = tempname() * ".jld2"
        save_gp(path, gp)
        gp2 = load_gp(path)
        @test gp2 isa IndependentMOGP
        @test size(gp2, 2) == D
        Xq = RowVecs(randn(3, P))
        @test mean(gp(Xq)) ≈ mean(gp2(Xq))
        rm(path)
    end
end
