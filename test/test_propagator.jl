using DelayDynamics
using Random
using Statistics
using Test

@testset "Propagator dedup (PropMode trait)" begin
    Random.seed!(5)
    P, N = 2, 50
    z = randn(N, P)      # N×P: samples × features
    y = randn(N, 3)      # N×3: samples × features
    vars = [1, 2]
    Δt = [1]

    # Train a small predictor (wrap raw N×P matrices with StateSpaceSet)
    p_pred = Predictor(StateSpaceSet(z[1:(end - 1), :]), StateSpaceSet(y[2:end, vars]); heteroscedastic = false, progress = false)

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

    @testset "rand(::FiniteDataPropagator) returns selected vars" begin
        pd = DataDeltaPropagator(p_pred, vars, Δt)
        # Pin the propagator at a phase history (P×K column-major), then sample.
        Z_past = randn(P, length(Δt))
        Y_past = randn(length(vars), length(Δt))
        fp_d = pd(ColVecs(Z_past))
        out_sss = rand(fp_d, ColVecs(Y_past))   # DeltaMode requires current Y
        @test length(out_sss) == 1              # 1-point StateSpaceSet
        @test dimension(out_sss) == length(vars)
        @test all(isfinite, out_sss[1])
    end

    @testset "Phase propagator: types + propagate shape" begin
        # Train a phase propagator on z → z+1 (N×P convention, wrapped with StateSpaceSet)
        pp_pred = Predictor(StateSpaceSet(z[1:(end - 1), :]), StateSpaceSet(z[2:end, :]); heteroscedastic = false, progress = false)
        pp_d = PhaseDeltaPropagator(pp_pred, Δt)
        pp_v = PhaseValuePropagator(pp_pred, Δt)

        @test pp_d isa PhasePropagator{<:Any, DeltaMode}
        @test pp_v isa PhasePropagator{<:Any, ValueMode}

        Z_past = randn(P, length(Δt))   # P×K column-major for pin
        fp_pp = pp_d(ColVecs(Z_past))
        z_new = rand(fp_pp)
        @test length(z_new) == 1         # 1-point StateSpaceSet
        @test dimension(z_new) == P
        @test all(isfinite, z_new[1])
    end
end
