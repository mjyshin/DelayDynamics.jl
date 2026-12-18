using DelayDynamics
using Random
using Test

@testset "Embedding description and train" begin
    y = StateSpaceSet(randn(Xoshiro(1), 120, 2))
    Y = Matrix(y)

    @testset "a description holds settings only" begin
        e = Embedding(3; τ = 2, reduce_phase = PCAReducer())
        @test e isa Embedding{Nothing}
        @test e.d == 3 && e.τ == 2
        @test e.reduce_phase == PCAReducer()
        @test e.encoder === nothing && e.z === nothing
        @test Embedding([3, 1]).d == [3, 1]
        @test Embedding(2 => 3).d == (2 => 3)
        @test Embedding([1:2 => 2]).d == [1:2 => 2]
    end

    @testset "eager checks need no data" begin
        @test_throws "every entry of d must be positive" Embedding(0)
        @test_throws "every entry of d must be positive" Embedding([2, 0])
        @test_throws "d takes" Embedding(2.5)
        @test_throws "every entry of τ must be positive" Embedding(3; τ = 0)
        @test_throws "rows => value" Embedding([1:2 => 2, 3])
        @test_throws ArgumentError Embedding([true, true])
        @test Embedding(Any[3, 1, 3]).d == Any[3, 1, 3]
        # A row out of range needs the data: train checks it
        @test_throws "1:2" train(Embedding([4 => 2]), y)
        @test_throws "takes the delay, not data" Embedding(y)
        @test_throws "takes the delay, not data" Embedding(Y')
        @test_throws "takes the delay, not data" Embedding(randn(10))
    end

    @testset "train fits from the description and changes nothing" begin
        e = Embedding(3; reduce_phase = PCAReducer())
        t = train(e, y)
        @test t isa Embedding{Float64}
        @test e.encoder === nothing    # unchanged
        @test (t.d, t.τ, t.reduce_phase) == (e.d, e.τ, e.reduce_phase)
        @test length(t) == length(y) - 2
        @test Matrix(predict(t, y)) ≈ Matrix(t.z)
        # Training a trained embedding fits again from its settings
        t2 = train(t, StateSpaceSet(2 .* Y))
        @test t2.encoder !== t.encoder
        @test length(t2) == length(t)
        # Same result as the deprecated data constructors, which warn
        old = @test_deprecated Embedding(y, 3; reduce_phase = PCAReducer())
        @test Matrix(old.z) == Matrix(t.z)
        v = randn(Xoshiro(3), 40)
        old_v = @test_deprecated Embedding(v, 2, 1)
        @test Matrix(old_v.z) == Matrix(train(Embedding(2), v).z)
        # A vector `d` is copied: changing the caller's vector later changes nothing
        dv = [3, 1]
        e2 = Embedding(dv)
        dv[1] = 5
        @test e2.d == [3, 1]
        # A vector of numbers is one variable
        @test size(train(Embedding(3), randn(Xoshiro(2), 50)), 1) == 1
    end

    @testset "untrained guards" begin
        e = Embedding(3)
        @test_throws "needs a trained Embedding" size(e)
        @test_throws "needs a trained Embedding" length(e)
        @test_throws "needs a trained Embedding" predict(e, y)
        @test_throws "needs a trained Embedding" Propagator(e)
        @test_throws "needs a trained Embedding" Propagator(e, y)
        @test_throws "needs a trained Embedding" Decoder(e, y)
        t = train(Embedding(3; reduce_phase = PCAReducer()), y)
        p = Propagator(t; iterations = 5)
        d = Decoder(t, y; iterations = 5)
        @test_throws "needs a trained Embedding" Dynamics(e, p, d)
        @test_throws "needs a trained Embedding" Dynamics(e, Propagator(t, y; iterations = 5))
    end

    @testset "parts check the length of y" begin
        t = train(Embedding(3; reduce_phase = PCAReducer()), y)
        n = length(t)
        # The training data and its aligned tail both work
        @test Decoder(t, y; iterations = 5) isa Decoder
        @test Decoder(t, StateSpaceSet(Y[(end - n + 1):end, :]); iterations = 5) isa Decoder
        @test_throws "the Embedding was trained on 120" Decoder(
            t, StateSpaceSet(Y[2:end, :]); iterations = 5)
        @test_throws "the Embedding was trained on 120" Propagator(
            t, StateSpaceSet(Y[1:100, :]); iterations = 5)
        # A plain Matrix is dims × samples
        @test_throws "the Embedding was trained on 120" Decoder(
            t, permutedims(Y[1:100, :]); iterations = 5)
    end
end
