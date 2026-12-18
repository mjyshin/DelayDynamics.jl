using DelayDynamics
using Random
using Statistics
using Test
include("../helpers.jl")

const RB = DelayDynamics.RecipesBase
RB.is_key_supported(::Symbol) = true

@testset "save_predictive" begin
    t = range(0, 4π, length = 100)
    y = StateSpaceSet(hcat(sin.(t), cos.(t)) .+ 0.05 .* randn(Xoshiro(1), 100, 2))
    gp = (; noise = Homoscedastic(), iterations = 5)
    dyn = fit_map(y, 3, 1; embedding = (; reduce_phase = PCAReducer(pratio = 0.99)),
        propagator = (; dt = 1, gp...))
    with_agg(d, agg) = DelayMap(d.embedding,
        DelayDynamics.setproperties(d.propagator; aggregator = agg), d.decoder)
    run(n, seed; dyn = dyn, kw...) = trajectory(
        DynamicalSystem(dyn, y; trajectories = n, rng = Xoshiro(seed), kw...), 3;
        save_predictive = true)
    q(sol, p) = Matrix(quantile(sol, p).y)              # times × rows

    @testset "exact at the first step; agrees with many values later" begin
        a, b = run(16, 1), run(16, 2)
        @test q(a, 0.05)[2, :] ≈ q(b, 0.05)[2, :]       # one shared state at step 0
        @test size(a.predictive.μ) == (2, 2, 4, 16)     # value and delta candidates
        @test all(isnan, a.predictive.μ[:, :, 1, :])    # nothing recorded at time 0
        @test trajectory(DynamicalSystem(dyn, y; trajectories = 4), 3).predictive ===
              nothing

        s = run(1024, 3)
        big = trajectory(DynamicalSystem(dyn, y; trajectories = 50_000, rng = Xoshiro(4)), 3)
        sd = Matrix(std(big).y)
        for p in (0.05, 0.5, 0.95)
            @test all(abs.(q(s, p) .- q(big, p))[2:end, :] .< 0.2 .* sd[2:end, :])
        end
        @test Matrix(median(s).y) == q(s, 0.5)
    end

    @testset "wis, transforms and plot" begin
        s = run(256, 5)
        X = zeros(4, 2)
        w = Matrix(wis(s, StateSpaceSet(X)))
        @test all(isfinite, w)
        # `transform` scales forecast and observation alike: an affine map scales the WIS,
        # and a decreasing one reverses the levels
        @test Matrix(wis(s, StateSpaceSet(X); transform = x -> 2x + 1)) ≈ 2 .* w
        @test Matrix(wis(s, StateSpaceSet(X); transform = -)) ≈ w
        A = Array(s; var = :y)
        @test Matrix(wis(A, StateSpaceSet(X); transform = x -> 2x + 1)) ≈
              2 .* Matrix(wis(A, StateSpaceSet(X)))
        @test_throws ArgumentError wis(s, StateSpaceSet(X); transform = x -> (x - 0.12)^2)

        rd = RB.apply_recipe(Dict{Symbol, Any}(), s, :y)
        band90 = rd[1]
        lo, hi = band90.plotattributes[:ribbon]
        m = rd[3].args[2]
        @test m ≈ q(s, 0.5)[:, 1]
        @test m .- lo ≈ q(s, 0.05)[:, 1]
        @test m .+ hi ≈ q(s, 0.95)[:, 1]

        sub = s(1:3)
        @test size(sub.predictive.μ, 3) == 3
        @test q(sub, 0.05) ≈ q(s, 0.05)[2:4, :]
    end

    @testset "aggregators, phase space, solve, sampler" begin
        s = run(16, 6; dyn = with_agg(dyn, MomentMatching()))
        @test size(s.predictive.μ, 1) == 1
        @test all(isfinite, s.predictive.μ[:, :, 2:end, :])

        dyn_p = fit_map(y, 3, 1; embedding = (; reduce_phase = PCAReducer(pratio = 0.99)),
            space = PhaseSpace(), propagator = (; dt = 1, gp...), decoder = gp)
        sp = trajectory(DynamicalSystem(dyn_p, y; trajectories = 16), 3; save_predictive = true)
        @test size(sp.predictive.μ) == (1, 2, 4, 16)
        @test all(isfinite, Matrix(median(sp).y))

        prob = EnsembleProblem(DiscreteProblem(dyn, y, (10, 13)))
        sol = solve(prob; trajectories = 16, save_predictive = true)
        @test sol.t == 10:13 && size(sol.predictive.μ, 3) == 4

        sampler = SobolSample(R = OwenScramble(base = 2, pad = 32, rng = Xoshiro(1)))
        sq = run(64, 7; sampler)
        @test all(isfinite, q(sq, 0.05))
    end

    @testset "values unchanged; transforms; yt; weights" begin
        vals(save) = Array(
            trajectory(
                DynamicalSystem(dyn, y; trajectories = 8,
                    rng = Xoshiro(9)), 3; save_predictive = save);
            var = :y)
        @test vals(true) == vals(false)

        yp = StateSpaceSet(exp.(Matrix(y)))
        for f in (log, -)
            dyn_f = fit_map(yp, 3, 1; transform = f,
                embedding = (; reduce_phase = PCAReducer(pratio = 0.99)),
                propagator = (; dt = 1, gp...))
            s = trajectory(
                DynamicalSystem(dyn_f, yp; trajectories = 1024, rng = Xoshiro(1)),
                3; save_predictive = true)
            big = trajectory(
                DynamicalSystem(dyn_f, yp; trajectories = 50_000, rng = Xoshiro(2)), 3)
            sd = Matrix(std(big).y)
            for p in (0.05, 0.95)
                @test all(abs.(q(s, p) .- q(big, p))[2:end, :] .< 0.2 .* sd[2:end, :])
            end
        end

        Yt = fill(NaN, 2, 3)
        Yt[1, 2] = 0.3
        s = trajectory(DynamicalSystem(dyn, y; trajectories = 8, yt = Yt), 3;
            save_predictive = true)
        @test all(isnan, s.predictive.μ[:, 1, 3, :])
        @test q(s, 0.05)[3, 1] ≈ 0.3

        # Each trajectory weighs 1/n, shared by its components
        μ = [1.0 3.0; 2.0 NaN]
        d = DelayDynamics._mixture(μ, ones(2, 2))
        @test d.prior.p ≈ [0.25, 0.25, 0.5]
    end
end
