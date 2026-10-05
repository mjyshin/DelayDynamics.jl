using DelayDynamics
using Random
using Test
using AbstractGPs: ColVecs

@testset "Float32 end-to-end" begin
    Random.seed!(2026)

    @testset "fit(AbstractHomoscedasticGP) stays Float32 (no silent Float64 promotion)" begin
        P, n = 2, 30
        X = randn(Float32, P, n)
        y = Float32[sin(2.5f0 * X[1, i]) + 0.1f0 * randn(Float32) for i in 1:n]
        gp = fit(AbstractHomoscedasticGP, ColVecs(X), y)
        @test eltype(gp) == Float32

        gp_i = fit(AbstractImprovedMLHGP, ColVecs(X), y; v = 2)
        @test eltype(gp_i) == Float32

        gp_m = fit(AbstractMLHGP, ColVecs(X), y; max_iter = 3)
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

        # Eltype leakage is a per-axis property (each noise model's own fit path, each
        # corr basis's own fit path) rather than an interaction between the two, so a
        # full 3×3 cross product is unnecessary — one pass covering every noise/corr
        # value at least once is equivalent coverage at a third of the cost.
        noises = (Homoscedastic(), MLHGP(max_iter = 3), ImprovedMLHGP())
        corrs = (nothing, ResidualCopula(), ResidualPCA())
        # `x -> asinh(x)` has no closed-form inverse known to InverseFunctions, so this
        # also covers the numerical inverse in Float32.
        emb_t = Embedding(y_sss, 3; transform = x -> asinh(x), reduce_delay = nothing,
            reduce_phase = PCAReducer(pratio = 0.99))
        for (noise, corr) in zip(noises, corrs)
            propagator = Propagator(
                emb_t, y_sss; prop_mode = JointMode(), extend_phase = true,
                propagate = 1:2, Δt = 1, noise = noise, correlate = corr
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
        # A kernel whose `kappa` re-evaluates with an un-typed literal (Matern's sqrt(3)/
        # sqrt(5)) can leak Float64 out of `mean(gp.ρ(X))` even when `gp` is nominally
        # Float32 — this silently poisons a *second*, dependent fit (e.g. the noise GP
        # built from the signal GP's residuals), producing two GPs at different T that
        # can't be combined into one struct. Exercise both SO composite fits (which chain
        # a residual/pseudo-target fit off a prior GP's mean) and the MO correlated fits
        # (in "MO GP statistics" below, which also covers the Matern kernels).
        P, n = 2, 30
        X = randn(Float32, P, n)
        y = Float32[sin(2.5f0 * X[1, i]) + 0.1f0 * randn(Float32) for i in 1:n]

        for kernel in (Matern32Kernel(), Matern52Kernel())
            gp_m = fit(AbstractMLHGP, ColVecs(X), y; max_iter = 3, kernel = kernel)
            @test eltype(gp_m) == Float32

            gp_i = fit(AbstractImprovedMLHGP, ColVecs(X), y; v = 2, kernel = kernel)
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
        noises = (Homoscedastic(), ImprovedMLHGP(), MLHGP(max_iter = 3))
        multis = (Independent(), ResidualPCA(), ResidualCopula())
        for (i, noise) in enumerate(noises), (j, multi) in enumerate(multis)

            kernel = kernels[mod1(i + j, 3)]
            gp = fit(GaussianProcess, X, Y; noise, multi, kernel)
            @test eltype(gp) == Float32
            f = gp(Xq)
            @test all(isfinite, cov(f))
            if kernel isa SEKernel
                @test eltype(mean(f)) == Float32
                @test eltype(var(f)) == Float32
                @test eltype(cov(f)) == Float32
                @test eltype(rand(rng, f)) == Float32
            else
                # Known leak: KernelFunctions' Matern kappa uses bare sqrt(3)/sqrt(5), so
                # predictions come back Float64 although the fitted GP is Float32
                @test_broken eltype(mean(f)) == Float32
            end
        end
    end
end
