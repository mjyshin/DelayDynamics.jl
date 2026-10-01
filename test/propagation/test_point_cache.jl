# Tests for the Monte Carlo point-distribution cache (`_with_point_cache`).

using DelayDynamics
using Random
using Statistics
using Test
const DD = DelayDynamics

@testset "point-distribution cache" begin
    @testset "scope: active only inside _with_point_cache" begin
        @test !DD._in_point_cache()
        calls = Ref(0)
        compute() = (calls[] += 1; calls[])
        gp = :gp_stub
        DD._with_point_cache() do
            @test DD._in_point_cache()
            @test DD._point_cached(compute, gp, [1.0, 2.0], :dist) == 1
            @test DD._point_cached(compute, gp, [1.0, 2.0], :dist) == 1
            @test DD._point_cached(compute, gp, [1.0, 3.0], :dist) == 2
            @test DD._point_cached(compute, gp, [1.0, 2.0], :marginals) == 3
        end
        @test !DD._in_point_cache()
        @test DD._point_cached(compute, gp, [1.0, 2.0], :dist) == 4
    end

    @testset "cached Monte Carlo mean_and_var matches per-draw sampling" begin
        # `atol`: on Julia 1.10 the decoder fit here can collapse to near-zero noise. Both
        # paths then return only their Cholesky jitter (~1e-12 vs ~1e-10), which says
        # nothing about the cache.
        atol = 1.0e-8
        rng = MersenneTwister(5)
        N, n_vars = 150, 2
        y = cumsum(randn(rng, N, n_vars) .* 0.3; dims = 1) .+ randn(rng, N, n_vars) .* 0.1
        emb = Embedding(StateSpaceSet(y), 2, 1; reducer_delay = nothing,
            reducer_phase = PCAReducer(pratio = 0.99))
        z = emb.z
        Yt = StateSpaceSet(y[(end - length(z) + 1):end, :])
        zs = ColVecs(Matrix(z)[end:end, :]')
        y_hist = Matrix(Yt)'[:, end:end]
        fps = Dict(corr => Propagator(z, Yt; prop_mode = DeltaMode(), asinh = true,
                       corr = corr)(zs) for corr in (false, ResidualCopula()))
        for corr in (false, ResidualCopula())
            fp = fps[corr]
            yζ = DD._forward_y(fp, y_hist)
            V = reduce(hcat,
                [DD._prop_rand_vec(rng, fp, yζ, fp.prop.vars, Mixture()) for _ in 1:4000])
            m, v = mean_and_var(fp, y_hist; n_samples = 4000, rng = rng)
            @test all(abs.(vec(Matrix(m)) .- vec(mean(V; dims = 2))) .<
                      0.1 .* vec(std(V; dims = 2)))
            @test vec(Matrix(v))≈vec(var(V; dims = 2)) rtol=0.25 atol=atol
        end

        fp = fps[ResidualCopula()]
        yζ = DD._forward_y(fp, y_hist)
        V = reduce(hcat,
            [DD._prop_rand_vec(rng, fp, yζ, fp.prop.vars, MomentMatching()) for _ in 1:4000])
        m, v = mean_and_var(fp, y_hist; aggregator = MomentMatching(), n_samples = 4000,
            rng = rng)
        @test all(abs.(vec(Matrix(m)) .- vec(mean(V; dims = 2))) .<
                  0.1 .* vec(std(V; dims = 2)))
        @test vec(Matrix(v))≈vec(var(V; dims = 2)) rtol=0.25 atol=atol

        dec = Decoder(z, Yt; asinh = true, corr = ResidualCopula())
        fd = dec(ColVecs(Matrix(Matrix(z)[(end - 2):end, :]')))
        idx = DD._dec_idx(fd.fd, fd.vars)
        M = [DD._dec_rand_mat(rng, fd, idx) for _ in 1:4000]
        m, v = mean_and_var(fd; n_samples = 4000, rng = rng)
        @test all(abs.(Matrix(m)' .- mean(M)) .< 0.1 .* sqrt.(var(M)))
        @test Matrix(v)'≈var(M) rtol=0.25 atol=atol
    end
end
