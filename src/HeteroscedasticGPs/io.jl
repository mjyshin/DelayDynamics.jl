#====================#
#= Compact GP I/O   =#
#====================#
#
# `AbstractGPs.PosteriorGP` stores the training data plus a Cholesky factor of
# the kernel matrix — bulky on disk. We round-trip a minimal payload `(θ, X, y,
# kernel, T, P)` and reconstruct the posterior on load via `build_post` /
# `build_het_post`. JLD2 handles arbitrary Julia objects (NamedTuple, Kernel)
# without a custom binary format.
#
# Persistence is path-based since `JLD2.jldsave` operates on file paths.

const _GP_FORMAT_VERSION = 1

"""
    save_gp(path::AbstractString, gp::GaussianProcess)

Serialize a [`GaussianProcess`](@ref) to `path` using JLD2. The stored payload is
the minimum needed to reconstruct the posterior via `build_post` / `build_het_post`.
Currently supports [`HomoscedasticGP`](@ref), [`ImprovedMLHGP`](@ref), and
[`MLHGP`](@ref).
"""
function save_gp(path::AbstractString, gp::HomoscedasticGP{T, P}) where {T, P}
    JLD2.jldsave(path;
        format = _GP_FORMAT_VERSION,
        kind   = :homoscedastic,
        T      = T,
        P      = P,
        θ      = gp.θ,
        X      = gp.X,
        y      = gp.y,
        lml    = gp.lml,
        kernel = gp.kernel,
    )
    return path
end

function save_gp(path::AbstractString, gp::ImprovedMLHGP{T, P}) where {T, P}
    JLD2.jldsave(path;
        format        = _GP_FORMAT_VERSION,
        kind          = :improved_mlhgp,
        T             = T,
        P             = P,
        θ_trend       = gp.trend.θ,
        X_trend       = gp.trend.X,
        y_trend       = gp.trend.y,
        lml_trend     = gp.trend.lml,
        kernel_trend  = gp.trend.kernel,
        θ_noise       = gp.noise.θ,
        X_noise       = gp.noise.X,
        y_noise       = gp.noise.y,
        lml_noise     = gp.noise.lml,
        kernel_noise  = gp.noise.kernel,
        v             = gp.v,
    )
    return path
end

function save_gp(path::AbstractString, gp::MLHGP{T, P}) where {T, P}
    JLD2.jldsave(path;
        format        = _GP_FORMAT_VERSION,
        kind          = :mlhgp,
        T             = T,
        P             = P,
        θ_trend       = gp.trend.θ,
        X_trend       = gp.trend.X,
        y_trend       = gp.trend.y,
        lml_trend     = gp.trend.lml,
        kernel_trend  = gp.trend.kernel,
        θ_noise       = gp.noise.θ,
        X_noise       = gp.noise.X,
        y_noise       = gp.noise.y,
        lml_noise     = gp.noise.lml,
        kernel_noise  = gp.noise.kernel,
    )
    return path
end

"""
    load_gp(path::AbstractString) -> GaussianProcess

Inverse of [`save_gp`](@ref). Reconstructs a [`HomoscedasticGP`](@ref),
[`ImprovedMLHGP`](@ref), or [`MLHGP`](@ref) from a JLD2 file.
"""
function load_gp(path::AbstractString)::GaussianProcess
    JLD2.jldopen(path, "r") do f
        format = f["format"]
        format == _GP_FORMAT_VERSION || throw(ArgumentError(
            "Unsupported GP serialization format $format (expected $_GP_FORMAT_VERSION)"
        ))
        kind = f["kind"]
        T    = f["T"]
        P    = f["P"]

        if kind === :homoscedastic
            θ   = f["θ"]
            X   = f["X"]
            y   = f["y"]
            lml = f["lml"]
            k   = f["kernel"]
            ρ   = build_post(k, θ, ColVecs(X), y, 0)
            return HomoscedasticGP{T, P}(ρ, θ, T(lml), k, X, y)

        elseif kind === :improved_mlhgp
            θ_t = f["θ_trend"];   X_t = f["X_trend"];   y_t = f["y_trend"]
            lml_t = f["lml_trend"]; k_t = f["kernel_trend"]
            θ_n = f["θ_noise"];   X_n = f["X_noise"];   y_n = f["y_noise"]
            lml_n = f["lml_noise"]; k_n = f["kernel_noise"]
            v   = f["v"]

            # Trend GP uses diagonal het noise; noise GP is plain homoscedastic.
            ρ_t   = build_het_post(k_t, θ_t, ColVecs(X_t), y_t, 0)
            trend = HomoscedasticGP{T, P}(ρ_t, θ_t, T(lml_t), k_t, X_t, y_t)
            ρ_n   = build_post(k_n, θ_n, ColVecs(X_n), y_n, 0)
            noise = HomoscedasticGP{T, P}(ρ_n, θ_n, T(lml_n), k_n, X_n, y_n)
            return ImprovedMLHGP(trend, noise, v)

        elseif kind === :mlhgp
            θ_t = f["θ_trend"];   X_t = f["X_trend"];   y_t = f["y_trend"]
            lml_t = f["lml_trend"]; k_t = f["kernel_trend"]
            θ_n = f["θ_noise"];   X_n = f["X_noise"];   y_n = f["y_noise"]
            lml_n = f["lml_noise"]; k_n = f["kernel_noise"]

            # Trend GP uses diagonal het noise; noise GP models log noise variances.
            ρ_t   = build_het_post(k_t, θ_t, ColVecs(X_t), y_t, 0)
            trend = HomoscedasticGP{T, P}(ρ_t, θ_t, T(lml_t), k_t, X_t, y_t)
            ρ_n   = build_post(k_n, θ_n, ColVecs(X_n), y_n, 0)
            noise = HomoscedasticGP{T, P}(ρ_n, θ_n, T(lml_n), k_n, X_n, y_n)
            return MLHGP(trend, noise)

        else
            throw(ArgumentError("Unknown GP kind: $kind"))
        end
    end
end
