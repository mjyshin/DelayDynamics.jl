using DelayDynamics
using Test

using Random
Random.seed!(20260525)

@testset "DelayDynamics" begin
    include("test_diffusion_maps.jl")
    include("test_consensus_umap.jl")
    include("test_heteroscedastic_gps.jl")
    include("test_corr_het_gps.jl")
    include("test_float32.jl")
    include("test_predictor.jl")
    include("test_propagator.jl")
    include("test_pca_propagator.jl")
    include("test_encoder.jl")
    include("test_decoder.jl")
    include("test_asinh.jl")
    include("test_trajectory.jl")
    include("test_problem.jl")
    include("test_wis.jl")
end
