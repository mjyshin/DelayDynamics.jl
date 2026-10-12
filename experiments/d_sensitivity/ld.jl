# L(d), 2025 PCA d = 2..5, week as delay-embedded cos (not propagated), package defaults,
# N = 1000. Compare with raw-week E0 values 24.1 / 28.2 / 25.8 / 26.7 (×1e-4).
# Stop check: if the 2→3 step is still ≥ 12% (raw: +17%), stop after d = 3.
include(joinpath(@__DIR__, "common.jl"))
const YEAR = isempty(ARGS) ? 2025 : parse(Int, ARGS[1])   # raw E0 2023: 27.7 / 19.9 / 20.5 / 19.6

function main()
    BLAS.set_num_threads(1)
    data = flu_data()
    n = findfirst(==(season_name(YEAR)), data.season) - 1
    L = Float64[]
    for d in 2:5
        t = @elapsed begin
            dyn = Dynamics(StateSpaceSet(Yrows(data, 1:n, :cos)), d; delay = [1, 2],
                reduce_delay = PCAReducer(pratio = 0.9), prop_space = DataSpace(propagate = 1, extend_phase = true))
            push!(L, 1e4 * mean(season_scores(dyn, data, YEAR; N = 1000, week = :cos)[1].wis))
        end
        println("d = $d: L = $(round(L[end]; digits = 1)), $(round(t; digits = 0)) s"); flush(stdout)
        if d == 3 && abs(L[2] - L[1]) / L[1] ≥ 0.12
            println("STOP: 2→3 step $(round(100 * (L[2] - L[1]) / L[1]; digits = 0))% still large"); return
        end
    end
end

main()
