using DelayDynamics
using Random
using Test
using AbstractGPs: ColVecs

@testset "Float32 end-to-end" begin
    Random.seed!(2026)

    @testset "fit(HomoscedasticGP) stays Float32 (no silent Float64 promotion)" begin
        P, n = 2, 30
        X = randn(Float32, P, n)
        y = Float32[sin(2.5f0 * X[1, i]) + 0.1f0 * randn(Float32) for i in 1:n]
        gp = fit(HomoscedasticGP, ColVecs(X), y)
        @test eltype(gp) == Float32

        gp_i = fit(HeteroscedasticGP, ColVecs(X), y; noise = ImprovedMLHGP(v = 2))
        @test eltype(gp_i) == Float32

        gp_m = fit(HeteroscedasticGP, ColVecs(X), y; noise = MLHGP(maxiter = 3))
        @test eltype(gp_m) == Float32
    end

    @testset "Propagator/Dynamics/solve round trip in Float32 across noise × correlate" begin
        N = 60
        t = range(0.0f0, 4.0f0 * Float32(pi), length = N)
        y = hcat(sin.(t) .+ 0.05f0 .* randn(Float32, N), cos.(t) .+
                                                         0.05f0 .* randn(Float32, N))
        y_sss = StateSpaceSet(Float32.(y))

        emb = Embedding(y_sss, 3; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))
        @test eltype(eltype(emb.z)) == Float32

        # One pass covers every noise and corr value once: eltype leaks are per axis
        noises = (Homoscedastic(), MLHGP(maxiter = 3), ImprovedMLHGP())
        corrs = (nothing, ResidualCopula(), ResidualPCA())
        # `x -> asinh(x)` has no closed-form inverse known to InverseFunctions, so this
        # also covers the numerical inverse in Float32.
        emb_t = Embedding(y_sss, 3; transform = x -> asinh(x), reduce_delay = nothing,
            reduce_phase = PCAReducer(pratio = 0.99))
        for (noise, corr) in zip(noises, corrs)
            propagator = Propagator(
                emb_t, y_sss; prop_mode = JointMode(), extend_phase = true,
                propagate = 1:2, dt = 1, noise = noise, correlate = corr
            )
            dyn = Dynamics(emb_t, propagator)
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
        emb = Embedding(y_sss, 3; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))

        dec = Decoder(emb.z, y_sss; transform = asinh, decode = 1:2)
        zq = emb.z[1]
        @test eltype(eltype(mean(dec(zq)))) == Float32
        @test eltype(eltype(var(dec(zq)))) == Float32
        @test eltype(eltype(rand(dec(zq)))) == Float32
    end

    @testset "Matern kernels stay Float32 (kappa doesn't preserve eltype, e.g. bare sqrt(3))" begin
        # Matern kernels leak Float64 from `mean(gp.ρ(X))`; the dependent noise fit must still be Float32
        P, n = 2, 30
        X = randn(Float32, P, n)
        y = Float32[sin(2.5f0 * X[1, i]) + 0.1f0 * randn(Float32) for i in 1:n]

        for kernel in (Matern32Kernel(), Matern52Kernel())
            gp_m = fit(HeteroscedasticGP, ColVecs(X), y; noise = MLHGP(maxiter = 3), kernel)
            @test eltype(gp_m) == Float32

            gp_i = fit(
                HeteroscedasticGP, ColVecs(X), y; noise = ImprovedMLHGP(v = 2), kernel)
            @test eltype(gp_i) == Float32
        end
    end

    @testset "MO GP statistics stay Float32 for every noise model × coupling" begin
        rng = MersenneTwister(1)
        X = ColVecs(rand(rng, Float32, 2, 60))
        Y = ColVecs(randn(rng, Float32, 2, 60))
        Xq = rand(rng, Float32, 2, 3)
        # Latin square over the kernels: each (kernel, noise) and (kernel, coupling) pair
        # appears once, with no extra fits
        kernels = (SEKernel(), Matern32Kernel(), Matern52Kernel())
        noises = (Homoscedastic(), ImprovedMLHGP(), MLHGP(maxiter = 3))
        multis = (Independent(), ResidualPCA(), ResidualCopula())
        for (i, noise) in enumerate(noises), (j, multi) in enumerate(multis)

            kernel = kernels[mod1(i + j, 3)]
            gp = DelayDynamics.HeteroscedasticGPs._fit_gp(X, Y; noise, multi, kernel)
            @test eltype(gp) == Float32
            f = gp(Xq)
            @test all(isfinite, cov(f))
            @test eltype(mean(f)) == Float32
            @test eltype(var(f)) == Float32
            @test eltype(cov(f)) == Float32
            @test eltype(rand(rng, f)) == Float32
        end
    end

    @testset "a Float64 kernel parameter on Float32 data throws" begin
        X = ColVecs(rand(MersenneTwister(2), Float32, 2, 10))
        y = randn(MersenneTwister(3), Float32, 10)
        fit_gp = DelayDynamics.HeteroscedasticGPs._fit_gp
        @test_throws "give its parameters as Float32" fit_gp(
            X, y; noise = Homoscedastic(), kernel = MaternKernel())
        gp = fit_gp(X, y; noise = Homoscedastic(), kernel = MaternKernel(; ν = 1.5f0),
            iterations = 5)
        @test eltype(mean(gp(X))) == Float32
    end
end
