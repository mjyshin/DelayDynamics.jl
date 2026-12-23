using DelayDynamics
using DelayEmbeddings: DelayEmbeddings, dimension, optimal_separated_de
using DynamicalSystemsBase: CoupledODEs, SVector, trajectory
using Logging
using Test
include("../helpers.jl")

# The example series of DelayEmbeddings.jl's own tests
# (test/separated/embedding_dimension_test.jl, v2.9.0)
diffeq = (atol = 1e-9, rtol = 1e-9)
function roessler_rule(u, p, t)
    a, b, c = p
    return SVector{3}(-u[2] - u[3], u[1] + a * u[2], b + u[3] * (u[1] - c))
end
struct Lorenz96{N} end
function (obj::Lorenz96{N})(dx, x, p, t) where {N}
    F = p[1]
    dx[1] = (x[2] - x[N - 1]) * x[N] - x[1] + F
    dx[2] = (x[3] - x[N]) * x[1] - x[2] + F
    dx[N] = (x[1] - x[N - 2]) * x[N - 1] - x[N] + F
    for n in 3:(N - 1)
        dx[n] = (x[n + 1] - x[n - 2]) * x[n - 1] - x[n] + F
    end
    return nothing
end
s_sin = sin.(0:0.1:1000)
s_ro = trajectory(CoupledODEs(roessler_rule, ones(3), [0.2, 0.2, 5.7]; diffeq), 1000;
    Δt = 0.1)[1][:, 1]
s_lo = trajectory(CoupledODEs(Lorenz96{4}(), [0.1, 0.2, 0.5, 0.1], [32.0]; diffeq),
    1000.0; Δt = 0.05, Ttr = 100.0)[1][:, 1]

# The reference: DelayEmbeddings' own routine, its prints silenced
function reference(s)
    Y, τ, _ = redirect_stdout(devnull) do
        optimal_separated_de(s, "fnn", "mi_min")
    end
    return dimension(Y), τ
end
estimate(s, d, τ) = with_logger(NullLogger()) do
    train(Embedding(d; τ, reduce = nothing), s).encoder
end

@testset "d = nothing, τ = nothing: DelayEmbeddings.optimal_separated_de" begin
    for s in (s_sin, s_ro, s_lo)
        d, τ = reference(s)
        enc = estimate(s, nothing, nothing)
        @test enc.d == [d] && enc.τ == [τ]
        # One of the two given: the other is the same as in the reference
        @test estimate(s, nothing, τ).d == [d]
        @test estimate(s, d, nothing).τ == [τ]
    end

    # Each row on its own
    n = min(length(s_sin), length(s_ro))
    enc = estimate(StateSpaceSet(hcat(s_sin[1:n], s_ro[1:n])), nothing, nothing)
    (d1, τ1), (d2, τ2) = reference(s_sin[1:n]), reference(s_ro[1:n])
    @test enc.d == [d1, d2] && enc.τ == [τ1, τ2]

    # A row with d = 1 needs no τ
    enc = estimate(StateSpaceSet(hcat(s_sin[1:n], s_ro[1:n])), [1, 4], nothing)
    @test enc.τ == [1, τ2]

    # The estimate reads the transformed series
    y = exp.(s_ro ./ 2)    # on this series the raw and the log estimates differ
    e = with_logger(NullLogger()) do
        train(Embedding(nothing; τ = nothing, transform = log, reduce = nothing), y)
    end
    u = vec(DelayDynamics._forward(e.encoder.transform, permutedims(y)))
    @test (only(e.encoder.d), only(e.encoder.τ)) == reference(u)
    @test reference(u) != reference(y)
end

@testset "d = nothing, τ = nothing: settings and messages" begin
    spec = Embedding(nothing; τ = nothing, reduce = nothing)
    e = with_logger(NullLogger()) do
        train(spec, s_sin)
    end
    @test e.d === nothing && e.τ === nothing    # the settings, not the estimates
    @test spec.encoder === nothing

    # DelayEmbeddings' verdict becomes a warning unless it is a success
    @test_logs (:warn, r"increasing FNNs") match_mode = :any train(spec, s_lo)
    @test_logs min_level = Logging.Warn train(spec, s_sin)

    # A Seasonal clock row is not estimated
    tt = collect(0.0:(length(s_ro) - 1))
    e = with_logger(NullLogger()) do
        train(
            Embedding(nothing; τ = nothing, transform = 2 => Seasonal(26),
                reduce = nothing),
            StateSpaceSet(hcat(s_ro, tt)))
    end
    @test e.encoder.d[2] == 1 && e.encoder.τ[2] == 1
    @test (e.encoder.d[1], e.encoder.τ[1]) == reference(s_ro)

    # Gaps and DelayEmbeddings' failure on exactly repeating windows
    y = copy(s_sin)
    y[10] = NaN
    @test_throws "splice" train(spec, y)
    @test_throws "DelayEmbeddings failed on row 1" train(
        Embedding(nothing; reduce = nothing),
        repeat([1.0, 2, 3, 4, 5, 3, 1], 200))
    @test_throws "longer series" train(spec, s_sin[1:60])
end
