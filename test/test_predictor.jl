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

    @testset "PCAImprovedMLHGP via pca=true" begin
        gp = fit(GaussianProcess, X, Y; pca = true, pratio = 1.0, method = :homoscedastic)
        @test gp isa PCAHomoscedasticGP
        @test indim(gp) == P
        @test outdim(gp) == D

        ve = variance_explained(gp)
        @test 0 < ve ≤ 1.0
        @test isapprox(ve, 1.0, atol = 1e-6)   # pratio=1 → all variance captured

        Xq = randn(P, 5)
        fgp = gp(Xq)
        μ  = mean(fgp)
        σ² = var(fgp)
        @test size(μ)  == (D, 5)
        @test size(σ²) == (D, 5)
        @test all(σ² .>= 0)
    end

    @testset "PCAImprovedMLHGP with pratio < 1" begin
        # Use correlated Y so PCA actually reduces dimensions.
        # 0.3-scale perturbation keeps the second eigenvalue clearly non-zero after ZScoring.
        Ycorr = [randn(N); randn(N)]
        Ycorr = hcat(Ycorr[1:N], Ycorr[1:N] .+ 0.3 .* randn(N))'
        gp = fit(GaussianProcess, X, Ycorr; pca = true, pratio = 0.5, method = :homoscedastic)
        @test gp isa PCAHomoscedasticGP
        @test length(gp.models) < D          # fewer PCs than outputs
        @test variance_explained(gp) < 1.0
        @test sum(gp.λ_res) > 0             # non-zero residual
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

    @testset "save_gp / load_gp roundtrip — PCAHomoscedasticGP" begin
        gp = fit(GaussianProcess, X, Y; pca = true, pratio = 1.0, method = :homoscedastic)
        path = tempname() * ".jld2"
        save_gp(path, gp)
        gp2 = load_gp(path)
        @test gp2 isa PCAHomoscedasticGP
        Xq = randn(P, 3)
        @test mean(gp(Xq)) ≈ mean(gp2(Xq)) atol=1e-10
        rm(path)
    end
end
