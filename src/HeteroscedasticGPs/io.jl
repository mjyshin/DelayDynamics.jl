## Compact GP I/O ##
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
        kernel = gp.kernel,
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
        v = gp.v,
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
        kernel_noise = gp.noise.kernel,
    )
    return path
end

"""
    load_gp(path::AbstractString) -> GaussianProcess

Inverse of [`save_gp`](@ref). Reconstructs any GP type from a JLD2 file.
"""
function load_gp(path::AbstractString)
    return JLD2.jldopen(path, "r") do f
        format = f["format"]
        format == _GP_FORMAT_VERSION || throw(
            ArgumentError(
                "Unsupported GP serialization format $format (expected $_GP_FORMAT_VERSION)"
            )
        )
        kind = f["kind"]
        T = f["T"]
        P = f["P"]

        if kind === :homoscedastic
            θ = f["θ"]
            X = f["X"]
            y = f["y"]
            lml = f["lml"]
            k = f["kernel"]
            ρ = build_post(k, θ, ColVecs(X), y, 0)
            return SOHomoscedasticGP{T, P}(ρ, θ, T(lml), k, X, y)

        elseif kind === :improved_mlhgp
            θ_t = f["θ_signal"];   X_t = f["X_signal"];   y_t = f["y_signal"]
            lml_t = f["lml_signal"]; k_t = f["kernel_signal"]
            θ_n = f["θ_noise"];   X_n = f["X_noise"];   y_n = f["y_noise"]
            lml_n = f["lml_noise"]; k_n = f["kernel_noise"]
            v = f["v"]
            ρ_t = build_het_post(k_t, θ_t, ColVecs(X_t), y_t, 0)
            signal = SOHomoscedasticGP{T, P}(ρ_t, θ_t, T(lml_t), k_t, X_t, y_t)
            ρ_n = build_post(k_n, θ_n, ColVecs(X_n), y_n, 0)
            noise = SOHomoscedasticGP{T, P}(ρ_n, θ_n, T(lml_n), k_n, X_n, y_n)
            return SOImprovedMLHGP(signal, noise, v)

        elseif kind === :mlhgp
            θ_t = f["θ_signal"];   X_t = f["X_signal"];   y_t = f["y_signal"]
            lml_t = f["lml_signal"]; k_t = f["kernel_signal"]
            θ_n = f["θ_noise"];   X_n = f["X_noise"];   y_n = f["y_noise"]
            lml_n = f["lml_noise"]; k_n = f["kernel_noise"]
            ρ_t = build_het_post(k_t, θ_t, ColVecs(X_t), y_t, 0)
            signal = SOHomoscedasticGP{T, P}(ρ_t, θ_t, T(lml_t), k_t, X_t, y_t)
            ρ_n = build_post(k_n, θ_n, ColVecs(X_n), y_n, 0)
            noise = SOHomoscedasticGP{T, P}(ρ_n, θ_n, T(lml_n), k_n, X_n, y_n)
            return SOMLHGP(signal, noise)

        elseif kind === :indep_homoscedastic || kind === :indep_improved_mlhgp ||
               kind === :indep_mlhgp
            return _load_independent_mo(kind, T, P, f["D"], f)

        elseif kind === :residual_pca_improved_mlhgp
            return _load_residual_pca_mo(T, P, f)

        elseif kind === :residual_pca_mlhgp
            return _load_residual_pca_mlhgp_mo(T, P, f)

        elseif kind === :dual_pca_improved_mlhgp
            return _load_dual_pca_imlhgp_mo(T, P, f)

        elseif kind === :dual_pca_mlhgp
            return _load_dual_pca_mlhgp_mo(T, P, f)

        elseif kind === :residual_pca_homoscedastic
            return _load_residual_pca_hom_mo(T, P, f)

        elseif kind === :dual_pca_homoscedastic
            return _load_dual_pca_hom_mo(T, P, f)

        else
            throw(ArgumentError("Unknown GP kind: $kind"))
        end
    end
end


## MO I/O — per-model helpers ##

function _save_so_to_file(f, gp::SOHomoscedasticGP, prefix)
    f["$(prefix)_θ"] = gp.θ;  f["$(prefix)_X"] = gp.X;  f["$(prefix)_y"] = gp.y
    f["$(prefix)_lml"] = gp.lml;  f["$(prefix)_kernel"] = gp.kernel
end

function _save_imlhgp_to_file(f, gp::SOImprovedMLHGP, prefix)
    f["$(prefix)_θ_signal"] = gp.signal.θ;  f["$(prefix)_X_signal"] = gp.signal.X
    f["$(prefix)_y_signal"] = gp.signal.y;  f["$(prefix)_lml_signal"] = gp.signal.lml
    f["$(prefix)_kernel_signal"] = gp.signal.kernel
    f["$(prefix)_θ_noise"] = gp.noise.θ;  f["$(prefix)_X_noise"] = gp.noise.X
    f["$(prefix)_y_noise"] = gp.noise.y;  f["$(prefix)_lml_noise"] = gp.noise.lml
    f["$(prefix)_kernel_noise"] = gp.noise.kernel
    f["$(prefix)_v"] = gp.v
end

function _save_mlhgp_to_file(f, gp::SOMLHGP, prefix)
    f["$(prefix)_θ_signal"] = gp.signal.θ;  f["$(prefix)_X_signal"] = gp.signal.X
    f["$(prefix)_y_signal"] = gp.signal.y;  f["$(prefix)_lml_signal"] = gp.signal.lml
    f["$(prefix)_kernel_signal"] = gp.signal.kernel
    f["$(prefix)_θ_noise"] = gp.noise.θ;  f["$(prefix)_X_noise"] = gp.noise.X
    f["$(prefix)_y_noise"] = gp.noise.y;  f["$(prefix)_lml_noise"] = gp.noise.lml
    f["$(prefix)_kernel_noise"] = gp.noise.kernel
end

function _load_so_from_file(T, P, f, prefix)
    θ = f["$(prefix)_θ"];  X = f["$(prefix)_X"];  y = f["$(prefix)_y"]
    lml = f["$(prefix)_lml"];  k = f["$(prefix)_kernel"]
    SOHomoscedasticGP{T, P}(build_post(k, θ, ColVecs(X), y, 0), θ, T(lml), k, X, y)
end

# Like _load_so_from_file but uses build_het_post — for SOHomoscedasticGPs that were
# refit with a vector θ.ϵ (heteroscedastic per-point noise), e.g. ResidualPCAImprovedMLHGP
# signal GPs. build_post uses θ.ϵ^2 (scalar assumption) which fails on a vector.
function _load_so_het_signal_from_file(T, P, f, prefix)
    θ = f["$(prefix)_θ"];  X = f["$(prefix)_X"];  y = f["$(prefix)_y"]
    lml = f["$(prefix)_lml"];  k = f["$(prefix)_kernel"]
    SOHomoscedasticGP{T, P}(build_het_post(k, θ, ColVecs(X), y, 0), θ, T(lml), k, X, y)
end

function _load_imlhgp_from_file(T, P, f, prefix)
    θ_t = f["$(prefix)_θ_signal"];  X_t = f["$(prefix)_X_signal"]
    y_t = f["$(prefix)_y_signal"];  lml_t = f["$(prefix)_lml_signal"]
    k_t = f["$(prefix)_kernel_signal"]
    θ_n = f["$(prefix)_θ_noise"];  X_n = f["$(prefix)_X_noise"]
    y_n = f["$(prefix)_y_noise"];  lml_n = f["$(prefix)_lml_noise"]
    k_n = f["$(prefix)_kernel_noise"];  v = f["$(prefix)_v"]
    signal = SOHomoscedasticGP{T, P}(build_het_post(k_t, θ_t, ColVecs(X_t), y_t, 0),
                                       θ_t, T(lml_t), k_t, X_t, y_t)
    noise = SOHomoscedasticGP{T, P}(build_post(k_n, θ_n, ColVecs(X_n), y_n, 0),
                                       θ_n, T(lml_n), k_n, X_n, y_n)
    SOImprovedMLHGP(signal, noise, v)
end

function _load_mlhgp_from_file(T, P, f, prefix)
    θ_t = f["$(prefix)_θ_signal"];  X_t = f["$(prefix)_X_signal"]
    y_t = f["$(prefix)_y_signal"];  lml_t = f["$(prefix)_lml_signal"]
    k_t = f["$(prefix)_kernel_signal"]
    θ_n = f["$(prefix)_θ_noise"];  X_n = f["$(prefix)_X_noise"]
    y_n = f["$(prefix)_y_noise"];  lml_n = f["$(prefix)_lml_noise"]
    k_n = f["$(prefix)_kernel_noise"]
    signal = SOHomoscedasticGP{T, P}(build_het_post(k_t, θ_t, ColVecs(X_t), y_t, 0),
                                       θ_t, T(lml_t), k_t, X_t, y_t)
    noise = SOHomoscedasticGP{T, P}(build_post(k_n, θ_n, ColVecs(X_n), y_n, 0),
                                       θ_n, T(lml_n), k_n, X_n, y_n)
    SOMLHGP(signal, noise)
end

function _load_independent_mo(kind, T, P, D, f)
    if kind === :indep_homoscedastic
        return IndependentHomoscedasticGP([_load_so_from_file(T, P, f, "m$d") for d in 1:D])
    elseif kind === :indep_improved_mlhgp
        return IndependentImprovedMLHGP([_load_imlhgp_from_file(T, P, f, "m$d") for d in 1:D])
    else  # :indep_mlhgp
        return IndependentMLHGP([_load_mlhgp_from_file(T, P, f, "m$d") for d in 1:D])
    end
end

function _load_residual_pca_mo(T, P, f)
    std = f["std"]
    W = f["W"]; λ_pc = f["λ_pc"]; λ_res = f["λ_res"]; v = f["v"]; D = f["D"]
    K = size(W, 2)
    signal = [_load_so_het_signal_from_file(T, P, f, "tr$d") for d in 1:D]
    noise = [_load_so_from_file(T, P, f, "n$k") for k in 1:K]
    return ResidualPCAImprovedMLHGP{T, P, D}(std, W, λ_pc, λ_res, signal, noise, v)
end

function _load_residual_pca_mlhgp_mo(T, P, f)
    std = f["std"]
    W = f["W"]; λ_pc = f["λ_pc"]; λ_res = f["λ_res"]; D = f["D"]
    K = size(W, 2)
    signal = [_load_so_het_signal_from_file(T, P, f, "tr$d") for d in 1:D]
    noise = [_load_mlhgp_from_file(T, P, f, "n$k") for k in 1:K]
    return ResidualPCAMLHGP{T, P, D}(std, W, λ_pc, λ_res, signal, noise)
end

## MO save_gp methods ##

function _write_mo_header(f, kind, T, P, D)
    f["format"] = _GP_FORMAT_VERSION;  f["kind"] = kind
    f["T"] = T;  f["P"] = P;  f["D"] = D
end

function save_gp(path::AbstractString, gp::IndependentHomoscedasticGP{T, P, D}) where {T, P, D}
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :indep_homoscedastic, T, P, D)
        for (d, m) in enumerate(gp.models);  _save_so_to_file(f, m, "m$d");  end
    end
    return path
end

function save_gp(path::AbstractString, gp::IndependentImprovedMLHGP{T, P, D}) where {T, P, D}
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :indep_improved_mlhgp, T, P, D)
        for (d, m) in enumerate(gp.models);  _save_imlhgp_to_file(f, m, "m$d");  end
    end
    return path
end

function save_gp(path::AbstractString, gp::IndependentMLHGP{T, P, D}) where {T, P, D}
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :indep_mlhgp, T, P, D)
        for (d, m) in enumerate(gp.models);  _save_mlhgp_to_file(f, m, "m$d");  end
    end
    return path
end

function save_gp(path::AbstractString, gp::ResidualPCAMLHGP{T, P, D}) where {T, P, D}
    K = length(gp.noise)
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :residual_pca_mlhgp, T, P, D)
        f["std"] = gp.std;  f["W"] = gp.W;  f["λ_pc"] = gp.λ_pc
        f["λ_res"] = gp.λ_res;  f["K"] = K
        for (d, m) in enumerate(gp.signal);  _save_so_to_file(f, m, "tr$d");  end
        for (k, m) in enumerate(gp.noise);  _save_mlhgp_to_file(f, m, "n$k");  end
    end
    return path
end

function save_gp(path::AbstractString, gp::ResidualPCAImprovedMLHGP{T, P, D}) where {T, P, D}
    K = length(gp.noise)
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :residual_pca_improved_mlhgp, T, P, D)
        f["std"] = gp.std;  f["W"] = gp.W;  f["λ_pc"] = gp.λ_pc
        f["λ_res"] = gp.λ_res;  f["v"] = gp.v;  f["K"] = K
        for (d, m) in enumerate(gp.signal);  _save_so_to_file(f, m, "tr$d");  end
        for (k, m) in enumerate(gp.noise);  _save_so_to_file(f, m, "n$k");  end
    end
    return path
end

function save_gp(path::AbstractString, gp::DualPCAImprovedMLHGP{T, P, D}) where {T, P, D}
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :dual_pca_improved_mlhgp, T, P, D)
        f["std"] = gp.std
        f["V"] = gp.V;   f["λ_f"] = gp.λ_f       # signal basis (D×K_f)
        f["W"] = gp.W;   f["λ_ϵ"] = gp.λ_ϵ       # noise basis  (D×K_ϵ)
        f["λ_res"] = gp.λ_res;  f["v"] = gp.v
        for (k, m) in enumerate(gp.signal);  _save_so_to_file(f, m, "tf$k");  end
        for (k, m) in enumerate(gp.noise);  _save_so_to_file(f, m, "n$k");   end
    end
    return path
end

function _load_dual_pca_imlhgp_mo(T, P, f)
    std = f["std"]
    V = f["V"];  λ_f = f["λ_f"];  W = f["W"];  λ_ϵ = f["λ_ϵ"]
    λ_res = f["λ_res"];  v = f["v"];  D = f["D"]
    K_f = size(V, 2)
    K_ϵ = size(W, 2)
    # Signal GPs were refit with build_het_post (vector θ.ϵ); use het-signal loader
    signal = [_load_so_het_signal_from_file(T, P, f, "tf$k") for k in 1:K_f]
    # Noise GPs were fit as HomoscedasticGPs on |Z|^v; use standard loader
    noise = [_load_so_from_file(T, P, f, "n$k") for k in 1:K_ϵ]
    return DualPCAImprovedMLHGP{T, P, D}(std, V, W, λ_f, λ_ϵ, λ_res, signal, noise, v)
end

function save_gp(path::AbstractString, gp::DualPCAMLHGP{T, P, D}) where {T, P, D}
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :dual_pca_mlhgp, T, P, D)
        f["std"] = gp.std
        f["V"] = gp.V;   f["λ_f"] = gp.λ_f       # signal basis (D×K_f)
        f["W"] = gp.W;   f["λ_ϵ"] = gp.λ_ϵ       # noise basis  (D×K_ϵ)
        f["λ_res"] = gp.λ_res
        for (k, m) in enumerate(gp.signal);  _save_so_to_file(f, m, "tf$k");     end
        for (k, m) in enumerate(gp.noise);  _save_mlhgp_to_file(f, m, "n$k");   end
    end
    return path
end

function _load_dual_pca_mlhgp_mo(T, P, f)
    std = f["std"]
    V = f["V"];  λ_f = f["λ_f"];  W = f["W"];  λ_ϵ = f["λ_ϵ"]
    λ_res = f["λ_res"];  D = f["D"]
    K_f = size(V, 2)
    K_ϵ = size(W, 2)
    # Signal GPs were refit with build_het_post (vector θ.ϵ); use het-signal loader
    signal = [_load_so_het_signal_from_file(T, P, f, "tf$k") for k in 1:K_f]
    # Noise GPs are SOMLHGPs
    noise = [_load_mlhgp_from_file(T, P, f, "n$k") for k in 1:K_ϵ]
    return DualPCAMLHGP{T, P, D}(std, V, W, λ_f, λ_ϵ, λ_res, signal, noise)
end

function save_gp(path::AbstractString, gp::ResidualPCAHomoscedasticGP{T, P, D}) where {T, P, D}
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :residual_pca_homoscedastic, T, P, D)
        f["std"] = gp.std;  f["W"] = gp.W;  f["λ_pc"] = gp.λ_pc;  f["λ_res"] = gp.λ_res
        for (d, m) in enumerate(gp.signal);  _save_so_to_file(f, m, "tr$d");  end
    end
    return path
end

function _load_residual_pca_hom_mo(T, P, f)
    std = f["std"]
    W = f["W"];  λ_pc = f["λ_pc"];  λ_res = f["λ_res"];  D = f["D"]
    # Signal GPs are genuine homoscedastic (scalar θ.ϵ); use standard build_post loader
    signal = [_load_so_from_file(T, P, f, "tr$d") for d in 1:D]
    return ResidualPCAHomoscedasticGP{T, P, D}(std, W, λ_pc, λ_res, signal)
end

function save_gp(path::AbstractString, gp::DualPCAHomoscedasticGP{T, P, D}) where {T, P, D}
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :dual_pca_homoscedastic, T, P, D)
        f["std"] = gp.std
        f["V"] = gp.V;   f["λ_f"] = gp.λ_f       # signal basis (D×K_f)
        f["W"] = gp.W;   f["λ_ϵ"] = gp.λ_ϵ       # noise basis  (D×K_ϵ)
        f["λ_res"] = gp.λ_res
        for (k, m) in enumerate(gp.signal);  _save_so_to_file(f, m, "tf$k");  end
    end
    return path
end

function _load_dual_pca_hom_mo(T, P, f)
    std = f["std"]
    V = f["V"];  λ_f = f["λ_f"];  W = f["W"];  λ_ϵ = f["λ_ϵ"]
    λ_res = f["λ_res"];  D = f["D"]
    K_f = size(V, 2)
    # Signal GPs are genuine homoscedastic (scalar θ.ϵ); use standard build_post loader
    signal = [_load_so_from_file(T, P, f, "tf$k") for k in 1:K_f]
    return DualPCAHomoscedasticGP{T, P, D}(std, V, W, λ_f, λ_ϵ, λ_res, signal)
end
