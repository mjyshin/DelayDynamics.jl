using DelayDynamics
using HeteroscedasticGPs: HeteroscedasticGPs
using Random
using Test
using AbstractGPs: ColVecs, marginals

include("../helpers.jl")

@testset "Float32 end-to-end" begin
    Random.seed!(2026)

    @testset "fit(Homoscedastic()) stays Float32 (no silent Float64 promotion)" begin
        P, n = 2, 30
        X = randn(Float32, P, n)
        y = Float32[sin(2.5f0 * X[1, i]) + 0.1f0 * randn(Float32) for i in 1:n]
        gp = fit(Homoscedastic(; iterations = 5), ColVecs(X), y)
        @test eltype(gp) == Float32

        gp_i = fit(ImprovedMLHGP(; v = 2, iterations = 5), ColVecs(X), y)
        @test eltype(gp_i) == Float32

        gp_m = fit(MLHGP(; maxiter = 3, iterations = 5), ColVecs(X), y)
        @test eltype(gp_m) == Float32
    end

    @testset "Propagator/DelayMap/solve round trip in Float32 across noise × correlate" begin
        N = 60
        t = range(0.0f0, 4.0f0 * Float32(pi), length = N)
        y = hcat(sin.(t) .+ 0.05f0 .* randn(Float32, N), cos.(t) .+
                                                         0.05f0 .* randn(Float32, N))
        y_sss = StateSpaceSet(Float32.(y))

        emb = fit_emb(y_sss, 3; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))
        @test eltype(eltype(emb.z)) == Float32

        # One pass covers every noise and corr value once: eltype leaks are per axis
        noises = (hom(iterations = 5),
            MLHGP(; maxiter = 3, kernel = Matern52Kernel(), iterations = 5),
            iml(iterations = 5))
        corrs = (nothing, ResidualCopula(), ResidualPCA())
        # `x -> asinh(x)` has no closed-form inverse known to InverseFunctions, so this
        # also covers the numerical inverse in Float32.
        emb_t = fit_emb(y_sss, 3; transform = x -> asinh(x), reduce_delay = nothing,
            reduce_phase = PCAReducer(pratio = 0.99))
        for (noise, corr) in zip(noises, corrs)
            propagator = fit_prop(
                emb_t, y_sss; mode = JointMode(), extend_phase = true,
                predict = 1:2, dt = 1, noise = noise, correlate = corr
            )
            dyn = DelayMap(emb_t, propagator)
            sol = solve(DiscreteProblem(dyn, y_sss, 4))
            @test eltype(Matrix(sol.y)) == Float32
            @test all(isfinite, Matrix(sol.y))
        end
    end

    @testset "Decoder stays Float32" begin
        N = 60
        t = range(0.0f0, 4.0f0 * Float32(pi), length = N)
        y = hcat(sin.(t) .+ 0.05f0 .* randn(Float32, N), cos.(t) .+
                                                         0.05f0 .* randn(Float32, N))
        y_sss = StateSpaceSet(Float32.(y))
        emb = fit_emb(y_sss, 3; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))

        dec = fit_dec(emb.z, y_sss; predict = 1:2, noise = iml(iterations = 5))
        zq = emb.z[1]
        @test eltype(eltype(mean(dec(zq)))) == Float32
        @test eltype(eltype(var(dec(zq)))) == Float32
        @test eltype(eltype(rand(dec(zq)))) == Float32
    end

    @testset "MO GP statistics stay Float32 for every noise model × coupling" begin
        rng = MersenneTwister(1)
        X = ColVecs(rand(rng, Float32, 2, 60))
        Y = ColVecs(randn(rng, Float32, 2, 60))
        Xq = rand(rng, Float32, 2, 3)
        # Latin square over the kernels: each (kernel, noise) and (kernel, coupling) pair
        # appears once, with no extra fits
        kernels = (SEKernel(), Matern32Kernel(), Matern52Kernel())
        noises = ((; kw...) -> Homoscedastic(; kw...), (; kw...) -> ImprovedMLHGP(; kw...),
            (; kw...) -> MLHGP(; maxiter = 3, kw...))
        multis = (Independent, ResidualPCA, ResidualCopula)
        for (i, noise) in enumerate(noises), (j, multi) in enumerate(multis)

            kernel = kernels[mod1(i + j, 3)]
            gp = fit(multi(; noise = noise(; kernel, iterations = 5)), X, Y)
            @test eltype(gp) == Float32
            f = gp(ColVecs(Xq))
            Σs = cov.(marginals(f))
            @test all(Σ -> all(isfinite, Σ), Σs)
            @test eltype(mean(f)) == Float32
            @test eltype(var(f)) == Float32
            @test eltype(first(Σs)) == Float32
            @test eltype(rand(rng, f)) == Float32
        end
    end

    @testset "a Float64 kernel parameter on Float32 data throws" begin
        X = ColVecs(rand(MersenneTwister(2), Float32, 2, 10))
        y = randn(MersenneTwister(3), Float32, 10)
        @test_throws "give its parameters as Float32" fit(
            Homoscedastic(; kernel = MaternKernel()), X, y)
        gp = fit(Homoscedastic(; kernel = MaternKernel(; ν = 1.5f0), iterations = 5), X, y)
        @test eltype(mean(gp(X))) == Float32
    end
end
