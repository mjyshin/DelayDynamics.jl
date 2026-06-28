using DelayDynamics
using Random
using Statistics
using Test

@testset "Propagator type hierarchy" begin
    Random.seed!(5)
    P, D, N = 2, 2, 50
    z_sss = StateSpaceSet(randn(N, P))   # N×P phase inputs
    y_sss = StateSpaceSet(randn(N, D))   # N×D data targets
    vars = [1, 2]
    Δt = [1]

    @testset "Type hierarchy dispatch" begin
        pd = IndepDataDeltaPropagator(z_sss, y_sss; vars = vars, Δt = Δt, method = :homoscedastic)
        pv = IndepDataValuePropagator(z_sss, y_sss; vars = vars, Δt = Δt, method = :homoscedastic)

        @test pd isa IndepDataDeltaPropagator
        @test pv isa IndepDataValuePropagator
        @test pd isa DataDeltaPropagator
        @test pv isa DataValuePropagator
        @test pd isa AbstractDataPropagator
        @test pv isa AbstractDataPropagator

        # Backward-compatible alias constructors still work
        pd2 = DataDeltaPropagator(z_sss, y_sss; vars = vars, Δt = Δt, method = :homoscedastic)
        pv2 = DataValuePropagator(z_sss, y_sss; vars = vars, Δt = Δt, method = :homoscedastic)
        @test pd2 isa IndepDataDeltaPropagator
        @test pv2 isa IndepDataValuePropagator
    end

    @testset "rand(::FiniteDataPropagator) returns selected vars" begin
        pd = IndepDataDeltaPropagator(z_sss, y_sss; vars = vars, Δt = Δt, method = :homoscedastic)
        Z_past = randn(P, length(Δt))
        Y_past = randn(length(vars), length(Δt))
        fp_d = pd(ColVecs(Z_past))
        out_sss = rand(fp_d, ColVecs(Y_past))
        @test length(out_sss) == 1
        @test dimension(out_sss) == length(vars)
        @test all(isfinite, out_sss[1])
    end

    @testset "Phase propagator: types + propagate shape" begin
        pp_d = IndepPhaseDeltaPropagator(z_sss; Δt = Δt, method = :homoscedastic)
        pp_v = IndepPhaseValuePropagator(z_sss; Δt = Δt, method = :homoscedastic)

        @test pp_d isa IndepPhaseDeltaPropagator
        @test pp_v isa IndepPhaseValuePropagator
        @test pp_d isa PhaseDeltaPropagator
        @test pp_v isa PhaseValuePropagator

        # Backward-compatible alias constructors still work
        @test PhaseDeltaPropagator(z_sss; Δt = Δt, method = :homoscedastic) isa IndepPhaseDeltaPropagator
        @test PhaseValuePropagator(z_sss; Δt = Δt, method = :homoscedastic) isa IndepPhaseValuePropagator

        Z_past = randn(P, length(Δt))
        fp_pp = pp_d(ColVecs(Z_past))
        z_new = rand(fp_pp)
        @test length(z_new) == 1
        @test dimension(z_new) == P
        @test all(isfinite, z_new[1])
    end
end
