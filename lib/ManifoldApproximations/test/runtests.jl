using SafeTestsets
using Test

# Test arguments select files by path substring:
#
#     julia --project -e 'using Pkg; Pkg.test(; test_args = ["umap", "consensus"])'
const FILES = [
    "pacmap/test_fit.jl", "pacmap/test_predict.jl", "pacmap/test_rng_parity.jl",
    "pacmap/test_optimizer_parity.jl", "pacmap/test_pairs_parity.jl",
    "pacmap/test_localmap.jl",
    "umap/test_graph_parity.jl", "umap/test_sgd_parity.jl", "umap/test_fit.jl",
    "test_nadaraya_watson.jl", "test_inference.jl",
    "consensus/test_procrustes.jl", "consensus/test_geometric_median.jl",
    "consensus/test_consensus.jl",
    "test_quality.jl"]
const SELECTED = isempty(ARGS) ? FILES : filter(f -> any(a -> occursin(a, f), ARGS), FILES)
isempty(SELECTED) && error("no test file matches $ARGS")

@testset "ManifoldApproximations" begin
    for file in SELECTED
        path = joinpath(@__DIR__, file)
        @eval @time $file @safetestset $file begin
            using Random
            Random.seed!(20260525)
            include($path)
        end
    end
end
