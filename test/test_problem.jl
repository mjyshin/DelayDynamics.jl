using DelayForecasts
using Random
using Test

@testset "DiscreteProblem + EnsembleProblem (SciML path)" begin
    Random.seed!(20260525)

    n_vars, n = 2, 80
    t = range(0, 4π, length=n)
    Y = vcat(sin.(t)' .+ 0.05randn(n)',
             cos.(t)' .+ 0.05randn(n)')

    emb = Embedding(Y, 3; reduce_phase=:pca, pratio=0.99)
    prop = Propagator(emb.z, emb.y;
                      method=:delta, vars=1:2, Δt=1,
                      heteroscedastic=false, progress=false)
    dyn = Dynamics(prop, emb.encoder)

    @testset "DiscreteProblem(dyn, y0, tspan)" begin
        prob = DiscreteProblem(dyn, Y, (0, 4))
        @test prob isa DiscreteProblem
        @test prob.tspan == (0, 4)
    end

    @testset "DiscreteProblem(dyn, y0, horizon::Int) accepts a single Int" begin
        prob = DiscreteProblem(dyn, Y, 5)
        @test prob.tspan == (0, 5)
    end

    @testset "EnsembleProblem(prob_disc) + solve(prob_ens; trajectories=N)" begin
        prob_disc = DiscreteProblem(dyn, Y, 4)
        prob_ens  = EnsembleProblem(prob_disc)
        @test prob_ens isa EnsembleProblem
        sol = solve(prob_ens; trajectories=3)
        @test sol isa EnsembleSolution
        @test length(sol.u) == 3
    end

    @testset "DynamicalSystem(prob_disc) bridge" begin
        prob_disc = DiscreteProblem(dyn, Y, 3)
        sys = DynamicalSystem(prob_disc)
        @test sys isa DelayDynamicalSystem
        traj = trajectory(sys, 3; trajectories=2)
        @test traj isa Trajectories
    end
end
