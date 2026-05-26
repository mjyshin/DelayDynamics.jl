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
    save_gp(path::AbstractString, m::GPModel)

Serialize a [`GPModel`](@ref) (currently [`HomoscedasticGP`](@ref) or
[`ImprovedMLHGP`](@ref)) to `path` using JLD2. The stored payload is the minimum
needed to reconstruct the posterior via `build_post` / `build_het_post`.
"""
function save_gp(path::AbstractString, m::HomoscedasticGP{T, P}) where {T, P}
    JLD2.jldsave(path;
        format = _GP_FORMAT_VERSION,
        kind   = :homoscedastic,
        T      = T,
        P      = P,
        θ      = m.θ,
        X      = m.X,
        y      = m.y,
        lml    = m.lml,
        kernel = m.kernel,
    )
    return path
end

function save_gp(path::AbstractString, m::ImprovedMLHGP{T, P}) where {T, P}
    JLD2.jldsave(path;
        format        = _GP_FORMAT_VERSION,
        kind          = :improved_mlhgp,
        T             = T,
        P             = P,
        θ_trend       = m.trend.θ,
        X_trend       = m.trend.X,
        y_trend       = m.trend.y,
        lml_trend     = m.trend.lml,
        kernel_trend  = m.trend.kernel,
        θ_noise       = m.noise.θ,
        X_noise       = m.noise.X,
        y_noise       = m.noise.y,
        lml_noise     = m.noise.lml,
        kernel_noise  = m.noise.kernel,
        v             = m.v,
    )
    return path
end

"""
    load_gp(path::AbstractString) -> GPModel

Inverse of [`save_gp`](@ref). Reconstructs a `HomoscedasticGP` or `ImprovedMLHGP`
from a JLD2 file.
"""
function load_gp(path::AbstractString)::GPModel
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
            ρ   = build_post(θ, X, y, k, 0)
            return HomoscedasticGP{T, P}(ρ, θ, T(lml), k, X, y)

        elseif kind === :improved_mlhgp
            θ_t = f["θ_trend"];   X_t = f["X_trend"];   y_t = f["y_trend"]
            lml_t = f["lml_trend"]; k_t = f["kernel_trend"]
            θ_n = f["θ_noise"];   X_n = f["X_noise"];   y_n = f["y_noise"]
            lml_n = f["lml_noise"]; k_n = f["kernel_noise"]
            v   = f["v"]

            # The trend GP for ImprovedMLHGP uses a *diagonal* het noise — must
            # reconstruct via build_het_post.
            ρ_t   = build_het_post(θ_t, X_t, y_t, k_t, 0)
            trend = HomoscedasticGP{T, P}(ρ_t, θ_t, T(lml_t), k_t, X_t, y_t)

            # The noise GP is plain homoscedastic.
            ρ_n   = build_post(θ_n, X_n, y_n, k_n, 0)
            noise = HomoscedasticGP{T, P}(ρ_n, θ_n, T(lml_n), k_n, X_n, y_n)

            return ImprovedMLHGP(trend, noise, v)

        else
            throw(ArgumentError("Unknown GP kind: $kind"))
        end
    end
end
