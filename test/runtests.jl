using SafeTestsets
using Test

# Groups: `GROUP=Core` (the default) tests the DelayDynamics pipeline stage by stage;
# `Integration` runs one concern (a transform, a numeric type, missing data) through the
# whole pipeline; `Quality` runs Aqua and ExplicitImports; each submodule has its own group;
# `All` runs every group:
#
#     GROUP=All julia --project -e 'using Pkg; Pkg.test()'
#
# Test arguments select files by path substring, in any group:
#
#     julia --project -e 'using Pkg; Pkg.test(; test_args = ["test_wis", "test_plotting"])'
const GROUPS = [
    "Quality" => ["test_quality.jl"],
    "HeteroscedasticGPs" => [
        "subpkg/test_heteroscedastic_gps.jl", "subpkg/test_loo_correction.jl",
        "subpkg/test_residual_copula_gp.jl", "subpkg/test_residual_pca_gp.jl",
        "subpkg/test_gaussian_process.jl"],
    "DiffusionMaps" => [
        "subpkg/test_diffusion_maps.jl", "subpkg/test_diffusion_maps_analytic.jl",
        "subpkg/test_diffusion_maps_vbdm_parity.jl",
        "subpkg/test_diffusion_maps_swissroll_parity.jl"],
    "ManifoldApproximations" => [
        "subpkg/ManifoldApproximations/pacmap/test_fit.jl",
        "subpkg/ManifoldApproximations/pacmap/test_predict.jl",
        "subpkg/ManifoldApproximations/pacmap/test_rng_parity.jl",
        "subpkg/ManifoldApproximations/pacmap/test_optimizer_parity.jl",
        "subpkg/ManifoldApproximations/pacmap/test_pairs_parity.jl",
        "subpkg/ManifoldApproximations/pacmap/test_localmap.jl",
        "subpkg/ManifoldApproximations/umap/test_graph_parity.jl",
        "subpkg/ManifoldApproximations/umap/test_sgd_parity.jl",
        "subpkg/ManifoldApproximations/umap/test_fit.jl",
        "subpkg/ManifoldApproximations/test_nadaraya_watson.jl",
        "subpkg/ManifoldApproximations/consensus/test_procrustes.jl",
        "subpkg/ManifoldApproximations/consensus/test_spatial_median.jl",
        "subpkg/ManifoldApproximations/consensus/test_consensus.jl"],
    "Core" => [
        "encoding/test_encoder.jl", "encoding/test_train.jl", "decoding/test_decoder.jl",
        "propagation/test_propagator.jl", "propagation/test_propagator_correlate.jl",
        "propagation/test_point_cache.jl", "dynamics/test_dynsys.jl",
        "dynamics/test_sciml.jl", "dynamics/test_exogenous_yt.jl",
        "dynamics/test_plotting.jl", "dynamics/test_sampler.jl",
        "dynamics/test_predictive.jl", "evaluation/test_wis.jl"],
    "Integration" => [
        "crosscutting/test_transform.jl", "crosscutting/test_seasonal.jl",
        "crosscutting/test_float32.jl", "crosscutting/test_missing_data.jl",
        "crosscutting/test_logging.jl", "crosscutting/test_threads.jl"]
]

const GROUP = get(ENV, "GROUP", "Core")
GROUP == "All" || GROUP in first.(GROUPS) ||
    error("unknown GROUP=$GROUP; use All or one of $(join(first.(GROUPS), ", "))")

function selected(group, file)
    isempty(ARGS) ? GROUP in ("All", group) : any(a -> occursin(a, file), ARGS)
end
const FILES = [file for (group, files) in GROUPS for file in files if selected(group, file)]
isempty(FILES) && error("no test file matches $ARGS")

@testset "DelayDynamics" begin
    for file in FILES
        path = joinpath(@__DIR__, file)
        @eval @time $file @safetestset $file begin
            using Random
            Random.seed!(20260525)
            include($path)
        end
    end
end
