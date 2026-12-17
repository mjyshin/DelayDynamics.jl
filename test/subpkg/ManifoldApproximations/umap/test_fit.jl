using DelayDynamics.ManifoldApproximations
using DelayDynamics.ManifoldApproximations: UMAP, UMAPGraph, fit, predict, prepare, embed
using DelimitedFiles
using LinearAlgebra
using Random
using Test

const MA = ManifoldApproximations
const _UFIX = joinpath(@__DIR__, "fixtures")

# Squared-distance matrix of the columns of `X`.
function _sqdists(X::AbstractMatrix)
    G = X' * X
    s = diag(G)
    return max.(s .+ s' .- 2 .* G, 0)
end

# The `k` nearest other points of each point (columns), from a distance matrix.
_knn_sets(Dm, k) = [Set(sortperm(view(Dm, :, i))[2:(k + 1)]) for i in axes(Dm, 2)]

# Fraction of each point's `k` input-space neighbors that are also its embedding neighbors.
function _knn_recall(X, Y, k)
    NX, NY = _knn_sets(_sqdists(X), k), _knn_sets(_sqdists(Y), k)
    return sum(length(intersect(a, b)) for (a, b) in zip(NX, NY)) / (k * size(X, 2))
end

# Trustworthiness (Venna and Kaski): penalises embedding neighbors that are far in input
# space by their input-space rank.
function _trustworthiness(X, Y, k)
    n = size(X, 2)
    DX, NY = _sqdists(X), _knn_sets(_sqdists(Y), k)
    penalty = 0
    for i in 1:n
        rank = invperm(sortperm(view(DX, :, i))) .- 1    # self has rank 0
        for j in NY[i]
            rank[j] > k && (penalty += rank[j] - k)
        end
    end
    return 1 - 2 * penalty / (n * k * (2n - 3k - 1))
end

@testset "UMAP — structure and contract" begin
    A = readdlm(joinpath(@__DIR__, "..", "fixtures", "swissroll_x_ref.csv"), ',', Float64)
    X = permutedims(Float32.(A[1:300, :]))
    X_new = permutedims(Float32.(A[301:350, :]))

    @testset "basic fit — Float32" begin
        model = fit(UMAP, X; rng = Xoshiro(1), n_epochs = 50)
        @test model isa ManifoldApproximation{Float32}
        @test model.method isa UMAP
        @test size(model) == (3, 2)
        @test size(model.Y) == (2, 300)
        @test all(isfinite, model.Y)
        @test model.stability == zeros(Float32, 300)
        @test sprint(show, model) isa String
    end

    @testset "basic fit — Float64, 3 components" begin
        model = fit(UMAP, Float64.(X); rng = Xoshiro(1), n_components = 3, n_epochs = 50)
        @test model isa ManifoldApproximation{Float64}
        @test size(model) == (3, 3)
        @test all(isfinite, model.Y)
    end

    @testset "method, prepare and embed" begin
        m = UMAP(; n_epochs = 50)
        g = prepare(m, X)
        @test g isa UMAPGraph{Float32}
        @test g.n_epochs == 50
        @test issymmetric(g.graph)
        Y, _ = embed(m, g, Xoshiro(2))
        @test Y == fit(m, X; rng = Xoshiro(2)).Y    # fit = prepare + embed, same rng stream
        @test fit(UMAP, X; rng = Xoshiro(2), n_epochs = 50).Y == Y
        @test prepare(UMAP(), X).n_epochs == 500    # umap-learn's default for n ≤ 10000
    end

    @testset "start layouts" begin
        for init in (SpectralInit(), PCAInit(), RandomInit())
            model = fit(UMAP, X; rng = Xoshiro(3), init, n_epochs = 0)
            @test all(isfinite, model.Y)
            @test all(extrema(model.Y; dims = 2)) do (lo, hi)
                lo ≈ 0 && hi ≈ 10    # every start is rescaled to [0, 10] per dimension
            end
        end
        Y0 = randn(Xoshiro(4), Float32, 2, 300)
        @test fit(UMAP, X; init = GivenInit(Y0), n_epochs = 0).Y ≈
              10 .* (Y0 .- minimum(Y0; dims = 2)) ./
              (maximum(Y0; dims = 2) .- minimum(Y0; dims = 2))
        @test_throws DimensionMismatch fit(UMAP, X; init = GivenInit(Y0[:, 1:10]))
    end

    @testset "predict" begin
        model = fit(UMAP, X; rng = Xoshiro(5), n_epochs = 100)
        Y_new = predict(model, X_new; rng = Xoshiro(6))
        @test size(Y_new) == (2, 50)
        @test eltype(Y_new) === Float32
        @test all(isfinite, Y_new)
        @test predict(model) == model.Y
        @test predict(model, X_new[:, 1]; rng = Xoshiro(6)) isa Vector{Float32}
        @test_throws DimensionMismatch predict(model, X_new[1:2, :])
    end

    @testset "consensus" begin
        model = fit(UMAP, X; rng = Xoshiro(7), n_epochs = 50, n_embeddings = 3)
        @test model.method isa Consensus{<:UMAP}
        @test length(model.diagnostics) == 3
        @test all(isfinite, model.Y)
        @test all(≥(0), model.stability)
    end

    @testset "validation errors" begin
        @test all(isfinite, fit(UMAP, X; negative_sample_rate = 0, n_epochs = 20).Y)
        @test UMAP(; negative_sample_rate = 2.5).negative_sample_rate == 2.5
        @test_throws ArgumentError UMAP(; n_components = 0)
        @test_throws ArgumentError UMAP(; n_neighbors = 1)
        @test_throws ArgumentError UMAP(; min_dist = 2.0)
        @test_throws ArgumentError UMAP(; a = 1.0)
        @test_throws ArgumentError UMAP(; init = ReferenceInit(zeros(2, 3)))
        @test_throws ArgumentError fit(UMAP, X[:, 1:10]; n_neighbors = 15)
        @test_throws ArgumentError fit(UMAP, hcat(X[:, 1:299], [NaN32, 0, 0]))
    end
end

# Full fits against umap-learn's `UMAP(random_state=s).fit_transform` for seeds 1–5. The two
# random streams differ, so the layouts are compared by statistics, with this rule, fixed before
# the first run: over the 5 seeds, our mean 10-NN trustworthiness is at least the reference's
# minimum − 0.01, and our mean 10-NN recall is at least the reference's minimum − 0.03.
@testset "UMAP full fit — statistics against umap-learn" begin
    A = readdlm(joinpath(@__DIR__, "..", "fixtures", "swissroll_x_ref.csv"), ',', Float64)
    X = permutedims(Float32.(A[1:300, :]))
    k = 10
    refs = [permutedims(readdlm(joinpath(_UFIX, "umap_fit_seed$(s)_ref.csv"), ',', Float64))
            for s in 1:5]
    ours = [Float64.(fit(UMAP, X; rng = Xoshiro(s)).Y) for s in 1:5]
    Xd = Float64.(X)
    t_ref = [_trustworthiness(Xd, Y, k) for Y in refs]
    t_our = [_trustworthiness(Xd, Y, k) for Y in ours]
    r_ref = [_knn_recall(Xd, Y, k) for Y in refs]
    r_our = [_knn_recall(Xd, Y, k) for Y in ours]
    @info "UMAP full fit (trustworthiness, recall)" string(round.(t_ref; digits = 3)) string(round.(
        t_our; digits = 3)) string(round.(r_ref; digits = 3)) string(round.(r_our; digits = 3))
    @test sum(t_our) / 5 ≥ minimum(t_ref) - 0.01
    @test sum(r_our) / 5 ≥ minimum(r_ref) - 0.03
end
