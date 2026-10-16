using DelayDynamics
using Test

using Random
Random.seed!(20260525)

# Layout mirrors src/'s modular structure: subpkg/ owns internal-math correctness of the
# four standalone subpackages (ConsensusMAPs, DiffusionMaps, HeteroscedasticGPs, PaCMAPs);
# encoding/decoding/propagation/dynamics/evaluation test only wiring/shapes/dispatch for
# the corresponding src/ stage; crosscutting/ exercises one orthogonal concern (a target
# transform, a numeric dtype) through the whole pipeline end-to-end.
#
# Groups (SciML convention): run one with `GROUP=Core julia --project -e 'using Pkg;
# Pkg.test()'`. `All` (the default) runs every group.
const GROUP = get(ENV, "GROUP", "All")
const GROUPS = ("QA", "Subpackages", "Core", "Integration")
GROUP == "All" || GROUP in GROUPS ||
    error("unknown GROUP=$GROUP; use All or one of $(join(GROUPS, ", "))")
rungroup(g) = GROUP == "All" || GROUP == g

@testset "DelayDynamics" begin
    rungroup("QA") && @testset "Quality" begin
        include("test_quality.jl")
    end

    rungroup("Subpackages") && @testset "Subpackages" begin
        include("subpkg/test_diffusion_maps.jl")
        include("subpkg/test_diffusion_maps_analytic.jl")
        include("subpkg/test_diffusion_maps_vbdm_parity.jl")
        include("subpkg/test_diffusion_maps_swissroll_parity.jl")
        include("subpkg/test_consensus_umap.jl")
        include("subpkg/test_consensus_pacmap.jl")
        include("subpkg/test_consensus_maps_procrustes.jl")
        include("subpkg/test_pacmap.jl")
        include("subpkg/test_pacmap_rng_parity.jl")
        include("subpkg/test_pacmap_optimizer_parity.jl")
        include("subpkg/test_pacmap_pairs_parity.jl")
        include("subpkg/test_pacmap_predict.jl")
        include("subpkg/test_heteroscedastic_gps.jl")
        include("subpkg/test_loo_correction.jl")
        include("subpkg/test_residual_copula_gp.jl")
        include("subpkg/test_residual_pca_gp.jl")
        include("subpkg/test_gaussian_process.jl")
    end

    rungroup("Core") && @testset "Encoding" begin
        include("encoding/test_encoder.jl")
    end

    rungroup("Core") && @testset "Decoding" begin
        include("decoding/test_decoder.jl")
    end

    rungroup("Core") && @testset "Propagation" begin
        include("propagation/test_propagator.jl")
        include("propagation/test_propagator_correlate.jl")
        include("propagation/test_point_cache.jl")
    end

    rungroup("Core") && @testset "Dynamics" begin
        include("dynamics/test_dynsys.jl")
        include("dynamics/test_sciml.jl")
        include("dynamics/test_exogenous_yt.jl")
        include("dynamics/test_plotting.jl")
    end

    rungroup("Core") && @testset "Evaluation" begin
        include("evaluation/test_wis.jl")
    end

    rungroup("Integration") && @testset "Cross-cutting" begin
        include("crosscutting/test_transform.jl")
        include("crosscutting/test_seasonal.jl")
        include("crosscutting/test_float32.jl")
        include("crosscutting/test_missing_data.jl")
        include("crosscutting/test_logging.jl")
    end
end
