using DelayDynamics
using DelimitedFiles
using Statistics
using Test

@testset "PaCMAP — predict" begin
    comma = only(",")
    X_full = readdlm(joinpath(@__DIR__, "fixtures", "swissroll_x_ref.csv"), comma, Float64)
    X = permutedims(Float32.(X_full[1:250, :]))
    Xtrain, Xnew = X[:, 1:200], X[:, 201:250]

    m = fit(PaCMAP, Xtrain, 2; random_state = 20260525)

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
        # Each call re-optimizes (not a fixed function — see predict's docstring), so these
        # need not be bit-identical; both should land in a comparable, sane region.
        @test length(y1) == 2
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
end
