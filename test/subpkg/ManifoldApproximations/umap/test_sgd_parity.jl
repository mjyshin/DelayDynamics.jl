using DelayDynamics.ManifoldApproximations
using DelayDynamics.ManifoldApproximations: prepare
using DelimitedFiles
using Random
using Test

include(joinpath(@__DIR__, "support", "umap_python_parity_rng.jl"))

# Layer 3 of the UMAP parity plan: the per-edge SGD and `transform`, started from
# umap-learn's own start layout and RNG state, with its per-vertex `tau_rand` generator
# (support/umap_python_parity_rng.jl).
#
# The SGD trajectories are compared with umap-learn's epoch code compiled without fastmath
# (fixtures/README.md), and must be equal bit for bit. With fastmath, LLVM fuses multiply-adds
# (1-ulp changes), and near-coincident points amplify these to whole-layout differences within a
# few epochs, so no tolerance would be honest. `transform` is compared with the real
# (fastmath) `UMAP.transform`: its new points do not repel each other, so the 1-ulp changes stay
# small there.

const MA = ManifoldApproximations
const _FIX = joinpath(@__DIR__, "fixtures")
_ref(name) = readdlm(joinpath(_FIX, name), ',', Float64)

@testset "UMAP SGD and transform — parity with umap-learn" begin
    A = readdlm(joinpath(@__DIR__, "..", "fixtures", "swissroll_x_ref.csv"), ',', Float64)
    X = permutedims(Float32.(A[1:300, :]))
    X_new = permutedims(Float32.(A[301:350, :]))
    m = MA.UMAP(; n_neighbors = 15)
    g = prepare(m, X)

    # The reference's own a, b and epochs per sample (test_graph_parity.jl checks ours against
    # them to a tolerance): a 1-ulp change would also grow to a whole-layout difference.
    ab = _ref("umap_ab_ref.csv")
    a, b = ab[findfirst(i -> ab[i, 1] == 1.0 && ab[i, 2] == 0.1, axes(ab, 1)), 3:4]
    edges = _ref("umap_epochs_ref.csv")
    @test g.head == Int32.(edges[:, 1]) .+ Int32(1) &&
          g.tail == Int32.(edges[:, 2]) .+ Int32(1)
    @testset "SGD trajectory, $E epochs" for E in (10, 50)
        Y = permutedims(Float32.(_ref("umap_sgd_init_ref.csv")))
        rng = TauRandPerVertex(Int64.(vec(_ref("umap_sgd_rng_state_ref.csv"))))
        MA._optimize_layout!(Y, Y, g.head, g.tail, 300, edges[:, 4], a, b, rng,
            1.0, 1.0, 5, E, true)
        @test Y == permutedims(Float32.(_ref("umap_sgd_epochs$(E)_ref.csv")))
    end

    Y_train = permutedims(Float32.(_ref("umap_transform_train_embedding_ref.csv")))
    @testset "transform graph and start" begin
        idx, dist = MA._knn_query(g.tree, g.X, X_new, 15)
        @test idx == Int32.(permutedims(_ref("umap_transform_knn_idx_ref.csv"))) .+ Int32(1)
        σ, ρ = MA._smooth_knn_dist(dist, 15, 0.0)
        sr = _ref("umap_transform_sigma_rho_ref.csv")
        @test σ == Float32.(sr[:, 1])
        @test ρ == Float32.(sr[:, 2])
        W = MA._membership(idx, dist, σ, ρ; bipartite = true)
        Y0 = MA._weighted_start(Y_train, idx, W)
        @test Y0≈permutedims(Float32.(_ref("umap_transform_init_ref.csv"))) rtol=1e-5
    end

    @testset "transform" begin
        rng = TauRandPerVertex(Int64.(vec(_ref("umap_transform_rng_state_ref.csv"))))
        Y_new = MA._predict(m, g, Y_train, X_new, rng)
        Yref = permutedims(Float32.(_ref("umap_transform_ref.csv")))
        @test maximum(abs.(Y_new .- Yref)) < 1e-5
    end
end
