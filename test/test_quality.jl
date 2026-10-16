using Aqua
using ExplicitImports
using DelayDynamics
using Test

@testset "Aqua" begin
    Aqua.test_all(DelayDynamics; persistent_tasks = false)
end

@testset "ExplicitImports" begin
    @test check_no_implicit_imports(DelayDynamics) === nothing
    @test check_no_stale_explicit_imports(DelayDynamics) === nothing
end
