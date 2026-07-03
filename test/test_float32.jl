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
        y = hcat(sin.(t) .+ 0.05f0 .* randn(Float32, N), cos.(t) .+ 0.05f0 .* randn(Float32, N))
        y_sss = StateSpaceSet(Float32.(y))

        emb = Embedding(y_sss, 3; reducer_phase = PCAReducer(pratio = 0.99))
        @test eltype(eltype(emb.z)) == Float32

        for noise in (Homoscedastic(), MLHGP(max_iter = 3), ImprovedMLHGP())
            for corr in (false, DualPCA(), ResidualPCA())
                prop = Propagator(
                    emb, y_sss; prop_mode = JointMode(), extend_phase = true, asinh = true,
                    vars = 1:2, Δt = 1, noise = noise, corr = corr
                )
                dyn = Dynamics(prop, emb.encoder)
                sol = solve(DiscreteProblem(dyn, y_sss, 4))
                @test eltype(Matrix(sol.y)) == Float32
                @test all(isfinite, Matrix(sol.y))
            end
        end
    end

    @testset "Decoder stays Float32" begin
        N = 60
        t = range(0.0f0, 4.0f0 * Float32(pi), length = N)
        y = hcat(sin.(t) .+ 0.05f0 .* randn(Float32, N), cos.(t) .+ 0.05f0 .* randn(Float32, N))
        y_sss = StateSpaceSet(Float32.(y))
        emb = Embedding(y_sss, 3; reducer_phase = PCAReducer(pratio = 0.99))

        dec = Decoder(emb.z, y_sss; asinh = true, vars = 1:2)
        zq = emb.z[1]
        @test eltype(eltype(mean(dec(zq)))) == Float32
        @test eltype(eltype(var(dec(zq)))) == Float32
        @test eltype(eltype(rand(dec(zq)))) == Float32
    end
end
