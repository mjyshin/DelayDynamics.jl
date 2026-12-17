using DelayDynamics.ManifoldApproximations
using DelayDynamics.ManifoldApproximations: prepare
using DelimitedFiles
using LinearAlgebra
using SparseArrays
using Test

# Layers 1–2 of the UMAP parity plan: a and b, the exact k-NN, σ and ρ, the fuzzy graph, and
# the pruned edges with their epochs-per-sample schedule, against umap-learn 0.5.12 (see
# fixtures/umap_meta.txt). Reference indices are 0-based and arrays are points × dims.

const MA = ManifoldApproximations
const _FIX = joinpath(@__DIR__, "fixtures")
_ref(name) = readdlm(joinpath(_FIX, name), ',', Float64)

@testset "UMAP graph — parity with umap-learn" begin
    A = readdlm(joinpath(@__DIR__, "..", "fixtures", "swissroll_x_ref.csv"), ',', Float64)
    X = permutedims(Float32.(A[1:300, :]))
    k = 15

    @testset "a and b" begin
        for r in eachrow(_ref("umap_ab_ref.csv"))
            a, b = MA._find_ab(r[1], r[2])
            @test a≈r[3] rtol=1e-6
            @test b≈r[4] rtol=1e-6
        end
    end

    idx, dist, _ = MA._knn_with_self(X, k)
    @testset "exact k-NN, self first" begin
        @test idx == Int32.(permutedims(_ref("umap_knn_idx_ref.csv"))) .+ Int32(1)
        @test dist≈permutedims(Float32.(_ref("umap_knn_dist_ref.csv"))) rtol=1e-6
    end

    σ, ρ = MA._smooth_knn_dist(dist, k, 1.0)
    @testset "σ and ρ" begin
        sr = _ref("umap_sigma_rho_ref.csv")
        @test σ≈Float32.(sr[:, 1]) rtol=1e-5
        @test ρ≈Float32.(sr[:, 2]) rtol=1e-6
    end

    @testset "fuzzy union graph" begin
        G = MA._fuzzy_union(idx, MA._membership(idx, dist, σ, ρ), 300, 1.0)
        g = _ref("umap_graph_ref.csv")
        Gref = sparse(Int.(g[:, 1]) .+ 1, Int.(g[:, 2]) .+ 1, Float32.(g[:, 3]), 300, 300)
        @test G.colptr == Gref.colptr
        @test G.rowval == Gref.rowval
        @test G.nzval≈Gref.nzval rtol=1e-5
        @test G == transpose(G)
    end

    @testset "pruned edges and epochs per sample (prepare)" begin
        gp = prepare(MA.UMAP(; n_neighbors = k), X)
        e = _ref("umap_epochs_ref.csv")
        @test gp.n_epochs == 500
        @test gp.head == Int32.(e[:, 1]) .+ Int32(1)
        @test gp.tail == Int32.(e[:, 2]) .+ Int32(1)
        @test gp.weight≈Float32.(e[:, 3]) rtol=1e-5
        @test gp.epochs_per_sample≈e[:, 4] rtol=1e-5
        @test gp.σ == σ && gp.ρ == ρ
    end

    # The reference solves with `eigsh(tol=1e-4)`, so the eigenvectors agree to about that
    # accuracy, each up to sign.
    @testset "spectral layout" begin
        L = prepare(MA.UMAP(; n_neighbors = k), X).layout
        R = permutedims(_ref("umap_spectral_ref.csv"))
        for r in 1:2
            u, v = L[r, :], R[r, :]
            @test abs(dot(u, v)) / (norm(u) * norm(v)) > 1 - 1e-6
        end
    end

    # Above 1000 points the layout comes from Arpack's `eigs`; check it against a dense solve.
    @testset "spectral layout, eigs branch" begin
        Xl = permutedims(Float32.(A[1:1200, :]))
        G = Float64.(prepare(MA.UMAP(; n_neighbors = k, init = RandomInit()), Xl).graph)
        L = MA._spectral_layout(G, 2)
        s = 1 ./ sqrt.(vec(sum(G; dims = 1)))
        F = eigen(Symmetric(Matrix(Diagonal(s) * G * Diagonal(s))))
        V = F.vectors[:, sortperm(F.values; rev = true)[2:3]]
        for r in 1:2
            @test abs(dot(L[r, :], V[:, r])) / norm(L[r, :]) > 1 - 1e-8
        end
    end
end
