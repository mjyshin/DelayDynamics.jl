## Compact GP I/O — single-output ##
#
# `AbstractGPs.PosteriorGP` stores the training data plus a Cholesky factor of
# the kernel matrix — bulky on disk. We round-trip a minimal payload `(θ, X, y,
# kernel, T, P)`. On load, we reconstruct the posterior via `build_post` /
# `build_het_post`. JLD2 handles arbitrary Julia objects (NamedTuple, Kernel)
# without a custom binary format.
#
# Persistence is path-based since `JLD2.jldsave` operates on file paths.
#
# The prefixed `_load_so_from_file`/`_load_imlhgp_from_file`/`_load_mlhgp_from_file`
# helpers below are also called by `../multi/io.jl`. They reconstruct each per-output
# or per-PC sub-model of a multi-output GP. Single-output persistence is the building
# block multi-output persistence is built from.

const _GP_FORMAT_VERSION = 1

"""
    save_gp(path::AbstractString, gp::GaussianProcess)

Serialize a [`GaussianProcess`](@ref) to `path` using JLD2. The stored payload is
the minimum needed to reconstruct the posterior via `build_post` / `build_het_post`.
Currently supports SO types ([`SOHomoscedasticGP`](@ref), [`SOImprovedMLHGP`](@ref),
[`SOMLHGP`](@ref)) and all MO types.
"""
function save_gp(path::AbstractString, gp::SOHomoscedasticGP{T, P}) where {T, P}
    JLD2.jldsave(
        path;
        format = _GP_FORMAT_VERSION,
        kind = :homoscedastic,
        T = T,
        P = P,
        θ = gp.θ,
        X = gp.X,
        y = gp.y,
        lml = gp.lml,
        kernel = gp.kernel
    )
    return path
end

function save_gp(path::AbstractString, gp::SOImprovedMLHGP{T, P}) where {T, P}
    JLD2.jldsave(
        path;
        format = _GP_FORMAT_VERSION,
        kind = :improved_mlhgp,
        T = T,
        P = P,
        θ_signal = gp.signal.θ,
        X_signal = gp.signal.X,
        y_signal = gp.signal.y,
        lml_signal = gp.signal.lml,
        kernel_signal = gp.signal.kernel,
        θ_noise = gp.noise.θ,
        X_noise = gp.noise.X,
        y_noise = gp.noise.y,
        lml_noise = gp.noise.lml,
        kernel_noise = gp.noise.kernel,
        v = gp.v
    )
    return path
end

function save_gp(path::AbstractString, gp::SOMLHGP{T, P}) where {T, P}
    JLD2.jldsave(
        path;
        format = _GP_FORMAT_VERSION,
        kind = :mlhgp,
        T = T,
        P = P,
        θ_signal = gp.signal.θ,
        X_signal = gp.signal.X,
        y_signal = gp.signal.y,
        lml_signal = gp.signal.lml,
        kernel_signal = gp.signal.kernel,
        θ_noise = gp.noise.θ,
        X_noise = gp.noise.X,
        y_noise = gp.noise.y,
        lml_noise = gp.noise.lml,
        kernel_noise = gp.noise.kernel
    )
    return path
end

## SO I/O — per-model helpers (also used by ../multi/io.jl) ##

function _save_so_to_file(f, gp::SOHomoscedasticGP, prefix)
    f["$(prefix)_θ"] = gp.θ;
    f["$(prefix)_X"] = gp.X;
    f["$(prefix)_y"] = gp.y
    f["$(prefix)_lml"] = gp.lml;
    f["$(prefix)_kernel"] = gp.kernel
end

function _save_imlhgp_to_file(f, gp::SOImprovedMLHGP, prefix)
    f["$(prefix)_θ_signal"] = gp.signal.θ;
    f["$(prefix)_X_signal"] = gp.signal.X
    f["$(prefix)_y_signal"] = gp.signal.y;
    f["$(prefix)_lml_signal"] = gp.signal.lml
    f["$(prefix)_kernel_signal"] = gp.signal.kernel
    f["$(prefix)_θ_noise"] = gp.noise.θ;
    f["$(prefix)_X_noise"] = gp.noise.X
    f["$(prefix)_y_noise"] = gp.noise.y;
    f["$(prefix)_lml_noise"] = gp.noise.lml
    f["$(prefix)_kernel_noise"] = gp.noise.kernel
    f["$(prefix)_v"] = gp.v
end

function _save_mlhgp_to_file(f, gp::SOMLHGP, prefix)
    f["$(prefix)_θ_signal"] = gp.signal.θ;
    f["$(prefix)_X_signal"] = gp.signal.X
    f["$(prefix)_y_signal"] = gp.signal.y;
    f["$(prefix)_lml_signal"] = gp.signal.lml
    f["$(prefix)_kernel_signal"] = gp.signal.kernel
    f["$(prefix)_θ_noise"] = gp.noise.θ;
    f["$(prefix)_X_noise"] = gp.noise.X
    f["$(prefix)_y_noise"] = gp.noise.y;
    f["$(prefix)_lml_noise"] = gp.noise.lml
    f["$(prefix)_kernel_noise"] = gp.noise.kernel
end

function _load_so_from_file(T, P, f, prefix)
    θ = f["$(prefix)_θ"];
    X = f["$(prefix)_X"];
    y = f["$(prefix)_y"]
    lml = f["$(prefix)_lml"];
    k = f["$(prefix)_kernel"]
    SOHomoscedasticGP{T, P}(build_post(k, θ, ColVecs(X), y, 0), θ, T(lml), k, X, y)
end

# Like _load_so_from_file, but uses build_het_post. Use this for SOHomoscedasticGPs
# that were refit with a vector θ.ϵ (heteroscedastic per-point noise), e.g.
# ResidualPCAImprovedMLHGP signal GPs. build_post uses θ.ϵ^2 (scalar assumption),
# which fails on a vector.
function _load_so_het_signal_from_file(T, P, f, prefix)
    θ = f["$(prefix)_θ"];
    X = f["$(prefix)_X"];
    y = f["$(prefix)_y"]
    lml = f["$(prefix)_lml"];
    k = f["$(prefix)_kernel"]
    SOHomoscedasticGP{T, P}(build_het_post(k, θ, ColVecs(X), y, 0), θ, T(lml), k, X, y)
end

function _load_imlhgp_from_file(T, P, f, prefix)
    θ_t = f["$(prefix)_θ_signal"];
    X_t = f["$(prefix)_X_signal"]
    y_t = f["$(prefix)_y_signal"];
    lml_t = f["$(prefix)_lml_signal"]
    k_t = f["$(prefix)_kernel_signal"]
    θ_n = f["$(prefix)_θ_noise"];
    X_n = f["$(prefix)_X_noise"]
    y_n = f["$(prefix)_y_noise"];
    lml_n = f["$(prefix)_lml_noise"]
    k_n = f["$(prefix)_kernel_noise"];
    v = f["$(prefix)_v"]
    signal = SOHomoscedasticGP{T, P}(build_het_post(k_t, θ_t, ColVecs(X_t), y_t, 0),
        θ_t, T(lml_t), k_t, X_t, y_t)
    noise = SOHomoscedasticGP{T, P}(build_post(k_n, θ_n, ColVecs(X_n), y_n, 0),
        θ_n, T(lml_n), k_n, X_n, y_n)
    SOImprovedMLHGP(signal, noise, v)
end

function _load_mlhgp_from_file(T, P, f, prefix)
    θ_t = f["$(prefix)_θ_signal"];
    X_t = f["$(prefix)_X_signal"]
    y_t = f["$(prefix)_y_signal"];
    lml_t = f["$(prefix)_lml_signal"]
    k_t = f["$(prefix)_kernel_signal"]
    θ_n = f["$(prefix)_θ_noise"];
    X_n = f["$(prefix)_X_noise"]
    y_n = f["$(prefix)_y_noise"];
    lml_n = f["$(prefix)_lml_noise"]
    k_n = f["$(prefix)_kernel_noise"]
    signal = SOHomoscedasticGP{T, P}(build_het_post(k_t, θ_t, ColVecs(X_t), y_t, 0),
        θ_t, T(lml_t), k_t, X_t, y_t)
    noise = SOHomoscedasticGP{T, P}(build_post(k_n, θ_n, ColVecs(X_n), y_n, 0),
        θ_n, T(lml_n), k_n, X_n, y_n)
    SOMLHGP(signal, noise)
end
