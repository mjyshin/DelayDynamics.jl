using DelayDynamics
using Logging
using Test

@testset "quietly filters the current logger" begin
    @test_logs (:warn, "kept") quietly(level = Logging.Warn) do
        @info "dropped"
        @warn "kept"
    end
end
