using SafeTestsets
using Test

# Test arguments select files by path substring:
#
#     julia --project -e 'using Pkg; Pkg.test(; test_args = ["test_quality"])'
const FILES = [
    "test_diffusion_maps.jl",
    "test_diffusion_maps_analytic.jl",
    "test_diffusion_maps_vbdm_parity.jl",
    "test_diffusion_maps_swissroll_parity.jl",
    "test_quality.jl"]
const SELECTED = isempty(ARGS) ? FILES : filter(f -> any(a -> occursin(a, f), ARGS), FILES)
isempty(SELECTED) && error("no test file matches $ARGS")

@testset "DiffusionMaps" begin
    for file in SELECTED
        path = joinpath(@__DIR__, file)
        @eval @time $file @safetestset $file begin
            using Random
            Random.seed!(20260525)
            include($path)
        end
    end
end
