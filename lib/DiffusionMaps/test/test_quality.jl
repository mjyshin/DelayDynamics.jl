using Aqua
using ExplicitImports
using DiffusionMaps
using Test

@testset "Aqua" begin
    Aqua.test_all(DiffusionMaps)
end

@testset "ExplicitImports" begin
    @test check_no_implicit_imports(DiffusionMaps) === nothing
    @test check_no_stale_explicit_imports(DiffusionMaps) === nothing
end
