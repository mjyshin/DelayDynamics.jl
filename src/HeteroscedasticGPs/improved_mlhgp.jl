#============================#
#= Improved MLHGP            =#
#============================#

"""
    ImprovedMLHGP{T, P}

Heteroscedastic GP fit via the improved most-likely-heteroscedastic-GP method
(Zhang & Ni 2020), a refinement of the original MLHGP (Kersting et al. 2007).

Two homoscedastic GPs are trained:
- `trend`: GP on `(X, y)` for the conditional mean
- `noise`: GP on `(X, |y - μ(X)|ᵛ)` for the conditional `v`-th absolute moment of
  the residuals. The noise std at any new query is recovered via the
  [`correction_factor`](@ref) of the absolute moment of a Gaussian.

# Fields
- `trend::HomoscedasticGP{T, P}`
- `noise::HomoscedasticGP{T, P}`
- `v::Int`: absolute-moment order (`v=2` matches conditional variance; `v=1` is
  more outlier-robust)
"""
struct ImprovedMLHGP{T<:AbstractFloat, P} <: HeteroscedasticGP{T, P}
    trend::HomoscedasticGP{T, P}
    noise::HomoscedasticGP{T, P}
    v::Int

    function ImprovedMLHGP(
        trend::HomoscedasticGP{T, P},
        noise::HomoscedasticGP{T, P},
        v::Int,
    ) where {T, P}
        v > 0 || throw(ArgumentError("absolute-moment order v must be positive, got $v"))
        new{T, P}(trend, noise, v)
    end
end


#====================#
#= Training         =#
#====================#

"""
    fit(::Type{ImprovedMLHGP}, X, y; v=2, θ_init=NamedTuple(), kernel=SEKernel(),
        δ=1e-12, δ_max=1e-3, kwargs...)

Train an improved-MLHGP heteroscedastic GP (Zhang & Ni 2020) on inputs `X` (`P × n`)
and targets `y` (`n`). Returns an [`ImprovedMLHGP`](@ref).

Algorithm:
1. Fit a trend GP `gp_1` on `(X, y)` (homoscedastic).
2. Form pseudo-targets `zᵢ = |yᵢ − μ_1(xᵢ)|ᵛ`.
3. Fit a noise GP `gp_2` on `(X, z)` (homoscedastic, models the absolute `v`-th moment).
4. Recover per-point noise stds `ϵᵢ = (max(0, μ_2(xᵢ)) · s_v)^(1/v)`.
5. Refit the trend GP with the recovered diagonal noise to get the final posterior.
"""
function fit(
    ::Type{ImprovedMLHGP},
    X::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    v::Int=2,
    θ_init::NamedTuple=NamedTuple(),
    kernel::Kernel=SEKernel(),
    δ::Real=1e-12,
    δ_max::Real=1e-3,
    progress::Bool=false,   # accepted for uniformity; unused here
    kwargs...,
)
    s_v = correction_factor(v)

    # ── Step 1: GP1 — standard homoscedastic fit on signal ────────────────────
    gp_1 = fit(HomoscedasticGP, X, y; θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, kwargs...)

    # ── Step 2: pseudo-targets  zᵢ ≔ |rᵢ|ᵛ ────────────────────────────────────
    μ_y = mean(gp_1, X)
    r   = y - μ_y
    z   = abs.(r) .^ v

    # ── Step 3: GP2 — standard homoscedastic fit on pseudo-targets ────────────
    gp_2 = fit(HomoscedasticGP, X, z; θ_init=θ_init, kernel=kernel, δ=δ, δ_max=δ_max, kwargs...)

    # ── Step 4: heteroscedastic noise at training points ──────────────────────
    μ_z = mean(gp_2, X)
    ϵ   = max.(0, μ_z .* s_v) .^ (1/v)

    # ── Step 5: refit trend with diagonal het noise ──────────────────────────
    θ_f = (gp_1.θ..., ϵ=ϵ)
    ρ_f = try
        build_het_post(kernel, θ_f, X, y, 0)
    catch
        nothing
    end
    if isnothing(ρ_f)
        while δ ≤ δ_max
            try
                ρ_f = build_het_post(kernel, θ_f, X, y, δ)
                θ_f = (θ_f..., ϵ=sqrt.(θ_f.ϵ.^2 .+ δ))
                break
            catch
                δ = 10δ
            end
        end
    end
    lml_f = -het_loss(kernel, θ_f, X, y, 0)
    T = typeof(float(lml_f))
    P = size(X, 1)
    Xt = Matrix{T}(X)
    yt = Vector{T}(y)
    trend = HomoscedasticGP{T, P}(ρ_f, θ_f, T(lml_f), kernel, Xt, yt)

    # ── Noise GP retained as a HomoscedasticGP ───────────────────────────────
    return ImprovedMLHGP(trend, gp_2, v)
end
