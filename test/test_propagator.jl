using DelayDynamics
using Random
using Statistics
using Test

@testset "Propagator dedup (PropMode trait)" begin
    Random.seed!(5)
    P, n = 2, 50
    Z = randn(n, P)      # N×M: samples × features
    Y = randn(n, 3)      # N×M: samples × features
    vars = [1, 2]
    Δt = [1]

    # Train a small predictor (Predictor expects N×M inputs)
    p_pred = Predictor(Z[1:(end - 1), :], Y[2:end, vars]; heteroscedastic = false, progress = false)

    @testset "Type aliases dispatch on PropMode" begin
        pd = DataDeltaPropagator(p_pred, vars, Δt)
        pv = DataValuePropagator(p_pred, vars, Δt)

        @test pd isa DataPropagator
        @test pv isa DataPropagator
        @test pd isa DataDeltaPropagator
        @test pv isa DataValuePropagator
        @test typeof(pd) <: DataPropagator{<:Any, DeltaMode}
        @test typeof(pv) <: DataPropagator{<:Any, ValueMode}

        # `DeltaPropagator` and `ValuePropagator` sugar dispatches on `vars`
        @test DeltaPropagator(p_pred, vars, Δt) isa DataDeltaPropagator
        @test ValuePropagator(p_pred, vars, Δt) isa DataValuePropagator
    end

    @testset "Validation" begin
        @test_throws ArgumentError DataDeltaPropagator(p_pred, [2, 1], Δt)        # unsorted vars
        @test_throws DimensionMismatch DataDeltaPropagator(p_pred, [1], Δt)       # length mismatch
    end

    @testset "rand(::DataPropagator) returns NaN for unselected vars" begin
        pd = DataDeltaPropagator(p_pred, vars, Δt)
        # rand(prop, Z_past, Y_past) takes internal M×N format (features × lags)
        Z_past = randn(P, length(Δt))
        Y_past = randn(3, length(Δt))
        out = rand(pd, Z_past, Y_past)
        @test length(out) == 3
        # vars = [1, 2] are selected; index 3 should be NaN.
        @test isnan(out[3])
        @test !isnan(out[1])
        @test !isnan(out[2])
    end

    @testset "Phase propagator: types + propagate shape" begin
        # Train a phase propagator on Z → Z+1 (N×M convention)
        pp_pred = Predictor(Z[1:(end - 1), :], Z[2:end, :]; heteroscedastic = false, progress = false)
        pp_d = PhaseDeltaPropagator(pp_pred, Δt)
        pp_v = PhaseValuePropagator(pp_pred, Δt)

        @test pp_d isa PhasePropagator{<:Any, DeltaMode}
        @test pp_v isa PhasePropagator{<:Any, ValueMode}

        Z_past = randn(P, length(Δt))   # internal M×N format for rand
        z_new = rand(pp_d, Z_past)
        @test length(z_new) == P
        @test all(isfinite, z_new)
    end
end
