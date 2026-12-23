## Signal count: Gavish & Donoho's optimal hard threshold, unknown noise level ##
#
# M. Gavish and D. L. Donoho, "The optimal hard threshold for singular values is 4/√3",
# IEEE Trans. Inf. Theory 60 (2014), arXiv:1305.5870. For an m × n matrix (β = m/n ≤ 1) of
# low-rank signal plus white noise of unknown level, keep the singular values above
# ω(β)·median(singular values) (Eq. 4), with ω(β) = λ∗(β)/√μ_β (§III.E): λ∗ from Eq. 11, and
# μ_β the median of the Marchenko–Pastur law of ratio β. Its density is
# √((β₊ − t)(t − β₋))/(2πβt) on [β₋, β₊], β± = (1 ± √β)²; Eq. 26's printed integrand lacks
# the 1/β, and only the form with it reproduces the paper's Table IV. Checked against the
# paper's Tables I and IV and against the `optht` package (test/encoding/test_signal_count.jl).

# Eq. 11
function _gd_lambda(β::Float64)
    return sqrt(2 * (β + 1) + 8β / ((β + 1) + sqrt(β^2 + 14β + 1)))
end

# The median of the Marchenko–Pastur law of ratio β ∈ (0, 1]
function _mp_median(β::Float64)
    lo, hi = (1 - sqrt(β))^2, (1 + sqrt(β))^2
    density(t) = sqrt(max((hi - t) * (t - lo), 0.0)) / (2π * β * t)
    cdf(x, _) = x ≤ lo ? -0.5 : QuadGK.quadgk(density, lo, x)[1] - 0.5
    prob = SciMLBase.IntervalNonlinearProblem{false}(cdf, (lo, hi))
    return SciMLBase.solve(prob, BracketingNonlinearSolve.ITP()).u
end

# ω(β) of Eq. 4
_gd_omega(β::Float64) = _gd_lambda(β) / sqrt(_mp_median(β))

# The number of singular values above the threshold, for singular values `sv` of a matrix
# of size `m × n`
function _signal_count(sv::AbstractVector{<:Real}, m::Int, n::Int)
    β = min(m, n) / max(m, n)
    τ = _gd_omega(β) * Statistics.median(sv)
    return count(>(τ), sv)
end

# The signal count of a reducer's input `B` (dims × points), centred over points as PCA is
function _signal_count(B::AbstractMatrix{<:Real})
    C = B .- Statistics.mean(B; dims = 2)
    return _signal_count(LinearAlgebra.svdvals(C), size(C)...)
end
