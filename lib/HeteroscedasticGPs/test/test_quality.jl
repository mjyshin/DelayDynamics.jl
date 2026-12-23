using Aqua
using ExplicitImports
using HeteroscedasticGPs
using Test

@testset "Aqua" begin
    Aqua.test_all(HeteroscedasticGPs)
end

@testset "ExplicitImports" begin
    @test check_no_implicit_imports(HeteroscedasticGPs) === nothing
    @test check_no_stale_explicit_imports(HeteroscedasticGPs) === nothing
end
