using DelayDynamics, Test, Statistics

const RB = DelayDynamics.RecipesBase
# Stand-in for the plotting package, as in RecipesBase's own tests
RB.is_key_supported(::Symbol) = true

recipe(x; kw...) = RB.apply_recipe(Dict{Symbol, Any}(kw), x)
ribbons(rd) = [r for r in rd if haskey(r.plotattributes, :ribbon)]

@testset "Plot recipes" begin
    Y = cumsum(0.3 .* randn(3, 21, 200); dims = 2)
    Z = randn(2, 21, 200)
    sol = EnsembleDelaySolution(Y, Z, 0:20, [1, 3, 5])

    @testset "EnsembleDelaySolution: bands, median, order" begin
        rd = recipe(sol; idxs = [3, 5], transform = abs2)
        @test length(rd) == 6    # per variable: 90% band, 50% band, median
        for (k, row) in enumerate((2, 3))
            band90, band50, med = rd[3k - 2], rd[3k - 1], rd[3k]
            X = abs2.(Y[row, :, :])
            m = med.args[2]
            @test m ≈ vec(median(X; dims = 2))
            for (band, l) in ((band90, 0.9), (band50, 0.5))
                lo, hi = band.plotattributes[:ribbon]
                @test m .- lo ≈ [quantile(X[j, :], (1 - l) / 2) for j in 1:21]
                @test m .+ hi ≈ [quantile(X[j, :], (1 + l) / 2) for j in 1:21]
            end
            @test sum(sum, band90.plotattributes[:ribbon]) >
                  sum(sum, band50.plotattributes[:ribbon])
            @test med.plotattributes[:label] == "\$y_{$(sol.idxs[row])}\$"
        end
    end

    @testset "EnsembleDelaySolution: keywords" begin
        @test recipe(sol; idxs = 1, sig = true)[1].plotattributes[:ribbon] ==
              recipe(sol; idxs = 1)[1].plotattributes[:ribbon]
        @test isempty(recipe(sol; idxs = 1, sig = false))
        @test length(ribbons(recipe(sol; idxs = 1, sig = 0.9))) == 1
        @test length(ribbons(recipe(sol; idxs = 1, sig = ()))) == 0

        rd = recipe(sol; idxs = 1, sig = false, samp = 7)
        @test length(rd) == 1
        @test count(isnan, rd[1].args[2]) == 7
        @test count(isnan, recipe(sol; idxs = 1, sig = false, samp = true)[1].args[2]) ==
              200
        @test_throws ArgumentError recipe(sol; samp = 201)

        @test recipe(sol; idxs = 1, t0 = 5)[end].args[1] == 5:25
        @test length(recipe(sol; var = :z, idxs = (1, 2))) == 6
        @test_throws ArgumentError recipe(sol; var = :x)
        @test_throws ArgumentError recipe(sol; idxs = 2)
        @test_throws ArgumentError recipe(sol; var = :z, idxs = 3)
    end

    @testset "DiscreteDelaySolution" begin
        rd = recipe(sol[4])
        @test length(rd) == 1
        @test rd[1].args[1] isa EnsembleDelaySolution
        @test Array(rd[1].args[1].y) == Y[:, :, 4:4]
    end

    @testset "Embedding" begin
        y = StateSpaceSet(randn(40, 2))
        emb = Embedding(y, 3, 1; reduce_delay = nothing,
            reduce_phase = PCAReducer(n_components = 3))
        n = length(emb.z)

        rd = recipe(emb; idxs = 2, t0 = 10)
        @test only(rd).args == ((11 - n):10, emb.z[:, 2])
        @test rd[1].plotattributes[:yguide] == "\$z_{2}(t)\$"
        @test only(recipe(emb; idxs = (1, 2))).args == (emb.z[:, 1], emb.z[:, 2])
        @test only(recipe(emb)).args == Tuple(emb.z[:, i] for i in 1:3)
        @test_throws ArgumentError recipe(emb; idxs = ())

        attrs = only(recipe(emb; idxs = (1, 2), tgrad = :viridis, talpha = true)).plotattributes
        @test attrs[:line_z][1:(end - 1)] == ((1 - n):(-1)) .+ 0.5
        @test attrs[:clims] == (1 - n, 0)
        @test attrs[:seriescolor] == :viridis
        α = attrs[:linealpha][1:(end - 1)]
        @test α ≈ (0.5:1:(n - 1.5)) ./ (n - 1)
        @test α[1] + α[end] ≈ 1
        @test !haskey(only(recipe(emb; idxs = (1, 2), tgrad = true)).plotattributes, :seriescolor)
    end
end
