using Aqua
using DelayDynamics
using Test

@testset "Aqua" begin
    Aqua.test_all(DelayDynamics; persistent_tasks = false)
end
