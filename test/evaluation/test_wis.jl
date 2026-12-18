using DelayDynamics
using Random
using Statistics
using Test

include("../helpers.jl")

@testset "WIS over Trajectories" begin
    Random.seed!(9)
    n_vars, N = 2, 80
    t = range(0, 4π, length = N)
    y = hcat(sin.(t) .+ 0.05randn(N), cos.(t) .+ 0.05randn(N))   # N×M

    y_sss = StateSpaceSet(y)
    emb = fit_emb(y_sss, 3; reduce_delay = nothing, reduce_phase = PCAReducer(pratio = 0.99))
    prop = fit_prop(
        emb.z, y_sss; mode = DeltaMode(),
        predict = 1:2, dt = 1,
        noise = Homoscedastic(), iterations = 5
    )
    dyn = DelayMap(emb, prop)
    sol = solve(EnsembleProblem(DiscreteProblem(dyn, y_sss, 4)); trajectories = 12)

    @testset "quantile form equals the interval form" begin
        # Eq. 1 of Bracher et al. (2021), with wₖ = αₖ/2 and w₀ = 1/2
        IS(y, l, u, α) = (u - l) + 2 / α * ((l - y) * (y < l) + (y - u) * (y > u))
        function wis_interval(y, m, l, u, α)
            (abs(y - m) / 2 + sum(α ./ 2 .* IS.(y, l, u, α); init = 0.0)) /
            (length(α) + 1 / 2)
        end
        p3 = [0.25, 0.5, 0.75]
        @test wis(p3 .=> [-1.0, 0.0, 1.0], 2.0) ≈ 5 / 3          # by hand
        @test wis(Float32.(p3) .=> Float32[-1, 0, 1], 2.0f0) ≈ 5 / 3
        @test_throws ArgumentError wis(Pair{Float64, Float64}[], 0.0)
        @test wis(p3 .=> [-1.0, 0.0, 1.0], 2.0) ≈
              wis_interval(2.0, 0.0, [-1.0], [1.0], [0.5])
        rng = MersenneTwister(3)
        for _ in 1:200
            c = unique(rand(rng, [0.1:0.1:0.9; 0.95; 0.98], rand(rng, 0:5)))
            p = DelayDynamics._wis_levels(c)
            q = sort(randn(rng, length(p)))
            y = 2randn(rng)
            K = length(c)
            α = 1 .- sort(c; rev = true)                       # matches q[1:K] ascending
            @test wis(p .=> q, y) ≈
                  wis_interval(y, q[K + 1], q[1:K], reverse(q[(K + 2):end]), α)
        end
        @test_throws ArgumentError DelayDynamics._wis_levels((0.5, 1.0))
        @test_throws ArgumentError DelayDynamics._wis_levels((0.5, 0.5))
    end

    @testset "wis(sol, x_true) on a StateSpaceSet of true values" begin
        x_true = StateSpaceSet(zeros(length(sol.t), 2))   # T × Do
        ws = wis(sol, x_true; intervals = [0.5, 0.9])
        @test size(Matrix(ws)) == (length(sol.t), 2)
        @test all(>=(0), Matrix(ws))
        @test all(isfinite, Matrix(ws))
        # raw 3D array dispatch produces the same result
        ws2 = wis(Array(sol; var = :y), x_true; intervals = [0.5, 0.9])
        @test Matrix(ws) ≈ Matrix(ws2)
    end

    @testset "wis(Array(sol; var = :y)[v,:,:], x_true_vec) for one variable" begin
        x_true_v = zeros(length(sol.t))
        ws = wis(Array(sol; var = :y)[1, :, :], x_true_v; intervals = [0.5, 0.9])
        @test ws isa Vector{Float64}
        @test length(ws) == length(sol.t)
        @test all(>=(0), ws)
    end

    @testset "median only, and var" begin
        x_true = StateSpaceSet(zeros(length(sol.t), 2))
        Y = Array(sol; var = :y)
        @test Matrix(wis(sol, x_true; intervals = ())) ≈
              permutedims(abs.(median(Y; dims = 3)[:, :, 1]))
        @test Matrix(wis(sol, x_true, :y)) == Matrix(wis(sol, x_true))
        Zt = StateSpaceSet(zeros(length(sol.t), size(Array(sol; var = :z), 1)))
        @test Matrix(wis(sol, Zt, :z)) == Matrix(wis(Array(sol; var = :z), Zt))
        @test_throws ArgumentError wis(sol, x_true, :x)
    end
end
