using SafeTestsets
using Test

# Test arguments select files by path substring:
#
#     julia --project -e 'using Pkg; Pkg.test(; test_args = ["test_quality"])'
const FILES = [
    "test_heteroscedastic_gps.jl",
    "test_loo_correction.jl",
    "test_residual_copula_gp.jl",
    "test_residual_pca_gp.jl",
    "test_gaussian_process.jl",
    "test_quality.jl"]
const SELECTED = isempty(ARGS) ? FILES : filter(f -> any(a -> occursin(a, f), ARGS), FILES)
isempty(SELECTED) && error("no test file matches $ARGS")

@testset "HeteroscedasticGPs" begin
    for file in SELECTED
        path = joinpath(@__DIR__, file)
        @eval @time $file @safetestset $file begin
            using Random
            Random.seed!(20260525)
            include($path)
        end
    end
end
