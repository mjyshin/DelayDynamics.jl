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

    @testset "Propagator/Dynamics/solve round trip in Float32 across noise × corr" begin
        N = 60
        t = range(0.0f0, 4.0f0 * Float32(pi), length = N)
        y = hcat(sin.(t) .+ 0.05f0 .* randn(Float32, N), cos.(t) .+
                                                         0.05f0 .* randn(Float32, N))
        y_sss = StateSpaceSet(Float32.(y))

        emb = Embedding(y_sss, 3; reducer_delay = nothing, reducer_phase = PCAReducer(pratio = 0.99))
        @test eltype(eltype(emb.z)) == Float32

        # Eltype leakage is a per-axis property (each noise model's own fit path, each
        # corr basis's own fit path) rather than an interaction between the two, so a
        # full 3×3 cross product is unnecessary — one pass covering every noise/corr
        # value at least once is equivalent coverage at a third of the cost.
        noises = (Homoscedastic(), MLHGP(max_iter = 3), ImprovedMLHGP())
        corrs = (false, ResidualCopula(), ResidualPCA())
        for (noise, corr) in zip(noises, corrs)
            prop = Propagator(
                emb, y_sss; prop_mode = JointMode(), extend_phase = true, asinh = true,
                vars = 1:2, Δt = 1, noise = noise, corr = corr
            )
            dyn = Dynamics(emb, prop)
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
        emb = Embedding(y_sss, 3; reducer_delay = nothing, reducer_phase = PCAReducer(pratio = 0.99))

        dec = Decoder(emb.z, y_sss; asinh = true, vars = 1:2)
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
        # (which do the same via PCA residuals).
        P, n = 2, 30
        X = randn(Float32, P, n)
        y = Float32[sin(2.5f0 * X[1, i]) + 0.1f0 * randn(Float32) for i in 1:n]

        for kernel in (Matern32Kernel(), Matern52Kernel())
            gp_m = fit(AbstractMLHGP, ColVecs(X), y; max_iter = 3, kernel = kernel)
            @test eltype(gp_m) == Float32

            gp_i = fit(AbstractImprovedMLHGP, ColVecs(X), y; v = 2, kernel = kernel)
            @test eltype(gp_i) == Float32
        end

        N = 60
        t = range(0.0f0, 4.0f0 * Float32(pi), length = N)
        y2 = hcat(sin.(t) .+ 0.05f0 .* randn(Float32, N), cos.(t) .+
                                                          0.05f0 .* randn(Float32, N))
        y2_sss = StateSpaceSet(Float32.(y2))
        emb2 = Embedding(y2_sss, 3; reducer_delay = nothing, reducer_phase = PCAReducer(pratio = 0.99))

        # 4-row pairwise covering design over (kernel, corr, noise) instead of the full
        # 2×2×2=8 cross product: every (kernel,corr), (kernel,noise) and (corr,noise) pair
        # is still exercised at least once.
        kernels = (Matern32Kernel(), Matern52Kernel())
        corrs = (ResidualCopula(), ResidualPCA())
        noises = (MLHGP(max_iter = 3), ImprovedMLHGP())
        combos = (
            (kernels[1], corrs[1], noises[1]),
            (kernels[1], corrs[2], noises[2]),
            (kernels[2], corrs[1], noises[2]),
            (kernels[2], corrs[2], noises[1])
        )
        for (kernel, corr, noise) in combos
            prop = Propagator(
                emb2.z, y2_sss; prop_mode = DeltaMode(), vars = 1:2, Δt = 1,
                noise = noise, corr = corr, kernel = kernel
            )
            dyn = Dynamics(emb2, prop)
            sol = solve(DiscreteProblem(dyn, y2_sss, 4))
            @test eltype(Matrix(sol.y)) == Float32
            @test all(isfinite, Matrix(sol.y))
        end
    end

    @testset "MO GP statistics stay Float32 for every noise model × coupling" begin
        rng = MersenneTwister(1)
        X = ColVecs(rand(rng, Float32, 2, 60))
        Y = ColVecs(randn(rng, Float32, 2, 60))
        Xq = rand(rng, Float32, 2, 3)
        for noise in (Homoscedastic(), ImprovedMLHGP(), MLHGP(max_iter = 3)),
            corr in (false, ResidualPCA(), ResidualCopula())

            f = fit(GaussianProcess, X, Y; noise, corr)(Xq)
            @test eltype(mean(f)) == Float32
            @test eltype(var(f)) == Float32
            @test eltype(cov(f)) == Float32
            @test eltype(rand(rng, f)) == Float32
        end
    end
end
