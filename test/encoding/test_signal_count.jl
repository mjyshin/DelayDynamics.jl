using DelayDynamics
using Test

const DD = DelayDynamics

# Gavish & Donoho (2014), arXiv:1305.5870: Table I (λ∗) and Table IV (ω), β = 0.05:0.05:1
const TABLE_I = [1.5066, 1.5816, 1.6466, 1.7048, 1.7580, 1.8074, 1.8537, 1.8974, 1.9389,
    1.9786, 2.0167, 2.0533, 2.0887, 2.1229, 2.1561, 2.1883, 2.2197, 2.2503, 2.2802, 2.3094]
const TABLE_IV = [1.5194, 1.6089, 1.6896, 1.7650, 1.8371, 1.9061, 1.9741, 2.0403, 2.106,
    2.1711, 2.2365, 2.3021, 2.3679, 2.4339, 2.5011, 2.5697, 2.6399, 2.7099, 2.7832, 2.8582]

@testset "Gavish–Donoho: the paper's tables" begin
    βs = 0.05:0.05:1.0
    @test round.(DD._gd_lambda.(βs); digits = 4) == TABLE_I
    @test DD._gd_lambda(1.0) ≈ 4 / sqrt(3)
    # Table IV comes from a coarse median search (it is up to 7e-4 off the precise values
    # below); ours solves to full precision
    @test maximum(abs.(DD._gd_omega.(βs) .- TABLE_IV)) < 1e-3
end

# test/encoding/data/signal_count_optht.py: cases computed with the `optht` package
const FIXTURE = readlines(joinpath(@__DIR__, "data", "signal_count_optht.txt"))

@testset "Gavish–Donoho: ω(β) from a precise scipy solve" begin
    n_cases = 0
    for line in FIXTURE
        f = split(line)
        f[1] == "omega" || continue
        β, ω = parse.(Float64, f[2:3])
        @test DD._gd_omega(β) ≈ ω rtol = 1e-8
        n_cases += 1
    end
    @test n_cases == 9
end

@testset "Gavish–Donoho: the optht package" begin
    n_cases = 0
    for line in FIXTURE
        f = split(line)
        f[1] == "sv" || continue
        m, n = Int(parse(Float64, f[2])), Int(parse(Float64, f[3]))
        ω_ref, cut_ref, count_ref, k_ref = parse.(Float64, f[4:7])
        sv = parse.(Float64, f[8:end])
        β = min(m, n) / max(m, n)
        @test abs(DD._gd_omega(β) - ω_ref) < 1e-3    # optht's median search stops at 1e-3
        k_ref == -1 || @test k_ref == count_ref    # optht raises when no value passes
        # The count is the same unless a value lies within the two ω's of the cutoff
        cut = DD._gd_omega(β) * sum(sort(sv)[[(length(sv) + 1) ÷ 2, length(sv) ÷ 2 + 1]]) /
              2
        if all(v -> abs(v - cut_ref) > abs(cut - cut_ref), sv)
            @test DD._signal_count(sv, m, n) == count_ref
            n_cases += 1
        end
    end
    @test n_cases ≥ 80

    # The whole path: centring over points and the singular values
    n_mat = 0
    for line in FIXTURE
        f = split(line)
        f[1] == "mat" || continue
        dims, pts, count_ref = Int.(parse.(Float64, f[2:4]))
        B = reshape(parse.(Float64, f[5:end]), dims, pts)
        @test DD._signal_count(B) == count_ref
        n_mat += 1
    end
    @test n_mat == 3
end
