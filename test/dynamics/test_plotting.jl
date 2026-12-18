using DelayDynamics, Test, Statistics, LinearAlgebra

include("../helpers.jl")

const RB = DelayDynamics.RecipesBase
# Stand-in for the plotting package, as in RecipesBase's own tests
RB.is_key_supported(::Symbol) = true

# Follow recipes that forward to another recipe (`plot(sol)` → `(sol, :y)`), as Plots does
function recipe(x...; kw...)
    rd = RB.apply_recipe(Dict{Symbol, Any}(kw), x...)
    fwd = length(rd) == 1 &&
          first(rd[1].args) isa Union{EnsembleDelaySolution, DelaySolution}
    return fwd ? recipe(rd[1].args...; kw...) : rd
end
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
            @test med.plotattributes[:label] == "\$y_{$(sol.save_idxs[row])}\$"
        end
    end

    @testset "EnsembleDelaySolution: keywords" begin
        @test recipe(sol; idxs = 1, intervals = true)[1].plotattributes[:ribbon] ==
              recipe(sol; idxs = 1)[1].plotattributes[:ribbon]
        @test isempty(recipe(sol; idxs = 1, intervals = false))
        @test length(ribbons(recipe(sol; idxs = 1, intervals = 0.9))) == 1
        @test length(ribbons(recipe(sol; idxs = 1, intervals = ()))) == 0

        rd = recipe(sol; idxs = 1, intervals = false, samples = 7)
        @test length(rd) == 1
        @test count(isnan, rd[1].args[2]) == 7
        @test count(isnan, recipe(sol; idxs = 1, intervals = false, samples = true)[1].args[2]) ==
              200
        @test_throws ArgumentError recipe(sol; samples = 201)

        @test recipe(sol; idxs = 1, t0 = 5)[end].args[1] == 5:25
        @test length(recipe(sol, :z; idxs = (1, 2))) == 6
        @test_throws ArgumentError recipe(sol, :x)
        @test_throws ArgumentError recipe(sol; idxs = 2)
        @test_throws ArgumentError recipe(sol, :z; idxs = 3)
    end

    @testset "DelaySolution" begin
        rd = RB.apply_recipe(Dict{Symbol, Any}(), sol.u[4], :z)
        @test length(rd) == 1
        @test rd[1].args[1] isa EnsembleDelaySolution
        @test Array(rd[1].args[1]) == Y[:, :, 4:4]
        @test rd[1].args[2] === :z
        @test RB.apply_recipe(Dict{Symbol, Any}(), sol.u[4])[1].args[2] === :y
        @test length(recipe(sol.u[4]; idxs = 1)) == 3    # 90% band, 50% band, median
    end

    @testset "Embedding" begin
        y = StateSpaceSet(randn(40, 2))
        emb = fit_emb(y, 3, 1; reduce_delay = nothing,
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

        nh = round(Int, 0.1 * (n - 1))
        ks = round.(Int, (1:nh) .* (n - 1) ./ nh)
        P = Matrix(emb.z)'
        r = [maximum(x) - minimum(x) for x in eachrow(P)]
        cases = (((1, 2), (30, 30)), ((1, 2, 3), (30, 30)), ((1, 2, 3), (70, 10)))
        for (idxs, camera) in cases
            line, heads = recipe(
                emb; idxs, tgrad = true, talpha = true, tarrow = 0.1, camera)
            @test line.args == Tuple(emb.z[:, i] for i in idxs)
            @test length(line.plotattributes[:line_z]) == n
            hz, attrs = heads.args, heads.plotattributes
            @test attrs[:primary] == false
            @test length(attrs[:line_z]) == length(attrs[:linealpha]) == length(hz[1])
            @test get(attrs, :arrow, nothing) == (length(idxs) == 2 ? :closed : nothing)
            # Each head: its points, then a NaN break
            L = length(idxs) == 2 ? 2 : 2 * 9 - 1
            @test length(hz[1]) == nh * (L + 1)
            az, el = deg2rad.(camera)
            eye = [cos(el) * sin(az), -cos(el) * cos(az), sin(el)]
            for (h, k) in enumerate(ks)
                rng = (h - 1) * (L + 1) .+ (1:(L + 1))
                pts = [collect(getindex.(hz, j)) for j in rng]
                @test all(isnan, pts[end])
                @test all(attrs[:line_z][rng] .== k - n + 0.5)
                d = P[[idxs...], k + 1] .- P[[idxs...], k]
                mid = (P[[idxs...], k] .+ P[[idxs...], k + 1]) ./ 2
                if length(idxs) == 2
                    @test pts[1] ≈ mid
                    @test pts[2] ≈ mid .+ 1e-6 .* d
                else
                    @test pts[2] ≈ mid
                    b1, b2 = pts[1], pts[L]
                    u = LinearAlgebra.normalize(d ./ r)
                    back = (mid .- (b1 .+ b2) ./ 2) ./ r
                    @test back ≈ LinearAlgebra.norm(back) .* u
                    @test abs(LinearAlgebra.dot((b1 .- b2) ./ r, eye)) < 1e-12
                end
            end
        end
        @test only(recipe(emb; idxs = (1, 2))).args == (emb.z[:, 1], emb.z[:, 2])
        @test_throws ArgumentError recipe(emb; idxs = 2, tarrow = true)
        c = mod.(1:n, 7) .+ 0.5
        for kw in ((; line_z = c), (; line_z = c, tgrad = :viridis), (; line_z = c[1:5]))
            line, heads = recipe(emb; idxs = (1, 2), tarrow = 0.1, linewidth = 1:n, kw...)
            lz = kw.line_z
            @test line.plotattributes[:line_z] == lz
            @test !haskey(line.plotattributes, :clims)
            hk = repeat(ks; inner = 3)
            @test heads.plotattributes[:line_z] == lz[mod1.(hk, length(lz))]
            @test heads.plotattributes[:linewidth] == hk
        end
        for bad in (-0.1, 1.5, :all)
            @test_throws ArgumentError recipe(emb; idxs = (1, 2), tarrow = bad)
        end
        @test length(only(recipe(emb; idxs = 2, tarrow = 0)).args[1]) == n
        @test length(only(recipe(emb; idxs = (1, 2), tarrow = 0.001)).args[1]) == n
        @test length(recipe(emb; idxs = (1, 2), tarrow = true)[2].args[1]) == 3 * (n - 1)
    end

    @testset "an untrained Embedding throws, with or without idxs" begin
        e = Embedding(3)
        @test_throws "needs a trained Embedding" recipe(e)
        @test_throws "needs a trained Embedding" recipe(e; idxs = 1:2)
    end
end
