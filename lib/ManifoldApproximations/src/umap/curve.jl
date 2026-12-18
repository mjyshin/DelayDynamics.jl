## The low-dimensional curve 1 / (1 + a d^(2b)) ##

"""
    _find_ab(spread, min_dist) -> (a, b)

Fit `a` and `b` of `1 / (1 + a x^(2b))` by least squares to the target `1` for
`x < min_dist` and `exp(-(x - min_dist) / spread)` otherwise, on 300 points in
`[0, 3 spread]`, as the reference's `find_ab_params`. Levenberg–Marquardt in `Float64` from
`(1, 1)`, the start of `scipy.optimize.curve_fit`.
"""
function _find_ab(spread::Float64, min_dist::Float64)
    xs = range(0.0, 3spread; length = 300)
    ys = [x < min_dist ? 1.0 : exp(-(x - min_dist) / spread) for x in xs]
    p = [1.0, 1.0]
    sse(p) = sum(abs2, _ab_curve(x, p[1], p[2]) - y for (x, y) in zip(xs, ys))
    J = zeros(300, 2)
    r = zeros(300)
    λ = 1.0e-3
    s = sse(p)
    for _ in 1:10_000
        for (i, x) in enumerate(xs)
            a, b = p
            u = x > 0 ? x^(2b) : 0.0
            f = 1 / (1 + a * u)
            r[i] = f - ys[i]
            J[i, 1] = -u * f^2
            J[i, 2] = x > 0 ? -a * u * 2 * log(x) * f^2 : 0.0
        end
        H = J' * J
        g = J' * r
        accepted = false
        while λ < 1.0e16
            step = -((H + λ * Diagonal(diag(H))) \ g)
            q = p + step
            sq = all(isfinite, q) ? sse(q) : Inf
            if sq < s
                converged = maximum(abs.(step) ./ (abs.(p) .+ 1.0e-300)) < 1.0e-14 ||
                            (s - sq) ≤ 1.0e-16 * s
                p, s, λ = q, sq, max(λ / 10, 1.0e-12)
                accepted = true
                converged && return (p[1], p[2])
                break
            end
            λ *= 10
        end
        accepted || return (p[1], p[2])
    end
    return (p[1], p[2])
end

_ab_curve(x, a, b) = 1 / (1 + a * (x > 0 ? x^(2b) : 0.0))
