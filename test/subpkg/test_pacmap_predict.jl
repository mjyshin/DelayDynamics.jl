using DelayDynamics
using DelimitedFiles
using Random
using Statistics
using Test

@testset "PaCMAP — predict" begin
    comma = only(",")
    X_full = readdlm(joinpath(@__DIR__, "fixtures", "swissroll_x_ref.csv"), comma, Float64)
    X = permutedims(Float32.(X_full[1:250, :]))
    Xtrain, Xnew = X[:, 1:200], X[:, 201:250]

    m = fit(PaCMAP, Xtrain, 2; rng = MersenneTwister(20260525))

    @testset "predict(m) returns the training embedding" begin
        @test predict(m) == m.Y
        @test predict(m) !== m.Y    # a copy, not an alias
    end

    @testset "predict(m, X_new) — shape and finiteness" begin
        Y_new = predict(m, Xnew)
        @test size(Y_new) == (2, 50)
        @test all(isfinite, Y_new)
    end

    @testset "predict(m, x::AbstractVector) matches the single-column matrix form" begin
        y1 = predict(m, Xnew[:, 1])
        y2 = vec(predict(m, Xnew[:, 1:1]))
        @test y1 isa Vector{Float32}
        @test length(y1) == 2
        @test y1 == y2
    end

    @testset "predict(m, X_new) is deterministic (bit-identical across repeated calls)" begin
        # No RNG touched, fixed accumulation order (see predict's docstring) — unlike the
        # reference package's own `transform`, repeated calls are not just "similar", they're
        # bit-identical.
        @test predict(m, Xnew) == predict(m, Xnew)
    end

    @testset "predict(m, X_new) allocation is independent of training-set size" begin
        # Regression guard for the self-loop-sweep performance bug: the old implementation
        # allocated O(n_train) memory every call (a k×(n_train+n_new) pairs array, a
        # hcat(m.Y, Y_new_init) copy of the WHOLE training embedding, and Adam/grad buffers
        # sized n_train+n_new) on top of doing O(n_train) wasted gradient work. `@allocated`
        # is a deterministic proxy for that — no timing noise, and it directly targets the
        # mechanism of the bug rather than its downstream wall-clock symptom.
        # Jittered, not an exact `repeat`, so every point stays distinct — an exact repeat
        # gives every point ≥6 zero-distance "neighbors", which floors σ (see `_sigma`) and
        # fires its near-duplicate `@warn` on all 1600 points, an accident of this test's
        # fixture rather than a signal worth testing here.
        Xtrain_big = repeat(Xtrain, 1, 8) .+
                     1.0f-3 .* randn(MersenneTwister(0), Float32, size(Xtrain, 1), 1600)
        m_big = fit(PaCMAP, Xtrain_big, 2; rng = MersenneTwister(20260525))
        predict(m, Xnew)
        predict(m_big, Xnew)    # warm up (JIT) both before measuring
        a_small = @allocated predict(m, Xnew)
        a_big = @allocated predict(m_big, Xnew)
        # 8x the training points; true O(n_train) growth would show ~8x here.
        @test a_big < 2 * a_small
    end

    @testset "new points land near their nearest training neighbors, not randomly" begin
        Y_new = predict(m, Xnew)
        # For each new point, find its nearest TRAINING point in ambient space, and check the
        # new point's embedding is reasonably close to that training point's embedding —
        # a coarse "did this actually work" signal, not a tight numerical claim.
        Y_span = maximum(m.Y) - minimum(m.Y)
        for j in 1:size(Xnew, 2)
            d = [sum(abs2, Xtrain[:, i] .- Xnew[:, j]) for i in 1:size(Xtrain, 2)]
            nearest = argmin(d)
            gap = sqrt(sum(abs2, Y_new[:, j] .- m.Y[:, nearest]))
            @test gap < 0.5 * Y_span
        end
    end

    @testset "Branch A (D>100) is a documented, clear error for now" begin
        Xwide = randn(Float32, 150, 60)
        mw = fit(PaCMAP, Xwide, 2)
        @test mw.basis === nothing    # confirms Branch A actually fired
        @test_throws ArgumentError predict(mw, randn(Float32, 150, 3))
    end

    @testset "dimension mismatch is rejected" begin
        @test_throws DimensionMismatch predict(m, randn(Float32, 5, 3))
    end

    @testset "n_new=0 degenerates cleanly" begin
        Y0 = predict(m, zeros(Float32, size(Xtrain, 1), 0))
        @test size(Y0) == (2, 0)
    end
end
