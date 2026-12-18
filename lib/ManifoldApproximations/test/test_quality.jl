using Aqua
using ExplicitImports
using ManifoldApproximations
using Test

@testset "Aqua" begin
    Aqua.test_all(ManifoldApproximations)
end

@testset "ExplicitImports" begin
    @test check_no_implicit_imports(ManifoldApproximations) === nothing
    @test check_no_stale_explicit_imports(ManifoldApproximations) === nothing
end
