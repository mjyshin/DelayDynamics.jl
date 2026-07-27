## MO I/O — per-model loaders and save_gp methods ##
#
# Calls into ../single/io.jl's prefixed per-model helpers (_save_so_to_file,
# _load_so_from_file, etc.) to persist each per-output or per-PC sub-model.
# Single-output persistence is the building block that multi-output persistence
# is built from.

function _write_mo_header(f, kind, T, P, D)
    f["format"] = _GP_FORMAT_VERSION;
    f["kind"] = kind
    f["T"] = T;
    f["P"] = P;
    f["D"] = D
end

function _load_independent_mo(kind, T, P, D, f)
    if kind === :indep_homoscedastic
        return IndependentHomoscedasticGP([_load_so_from_file(T, P, f, "m$d") for d in 1:D])
    elseif kind === :indep_improved_mlhgp
        return IndependentImprovedMLHGP([_load_imlhgp_from_file(T, P, f, "m$d")
                                         for d in 1:D])
    else  # :indep_mlhgp
        return IndependentMLHGP([_load_mlhgp_from_file(T, P, f, "m$d") for d in 1:D])
    end
end

function save_gp(path::AbstractString, gp::IndependentHomoscedasticGP{
        T, P, D}) where {T, P, D}
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :indep_homoscedastic, T, P, D)
        for (d, m) in enumerate(gp.models)
            ;
            _save_so_to_file(f, m, "m$d");
        end
    end
    return path
end

function save_gp(path::AbstractString, gp::IndependentImprovedMLHGP{
        T, P, D}) where {T, P, D}
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :indep_improved_mlhgp, T, P, D)
        for (d, m) in enumerate(gp.models)
            ;
            _save_imlhgp_to_file(f, m, "m$d");
        end
    end
    return path
end

function save_gp(path::AbstractString, gp::IndependentMLHGP{T, P, D}) where {T, P, D}
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :indep_mlhgp, T, P, D)
        for (d, m) in enumerate(gp.models)
            ;
            _save_mlhgp_to_file(f, m, "m$d");
        end
    end
    return path
end

function save_gp(path::AbstractString, gp::ResidualPCAMLHGP{T, P, D}) where {T, P, D}
    K = length(gp.noise)
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :residual_pca_mlhgp, T, P, D)
        f["std"] = gp.std;
        f["W"] = gp.W;
        f["λ_pc"] = gp.λ_pc
        f["λ_res"] = gp.λ_res;
        f["K"] = K
        for (d, m) in enumerate(gp.signal)
            ;
            _save_so_to_file(f, m, "tr$d");
        end
        for (k, m) in enumerate(gp.noise)
            ;
            _save_mlhgp_to_file(f, m, "n$k");
        end
    end
    return path
end

function _load_residual_pca_mlhgp_mo(T, P, f)
    std = f["std"]
    W = f["W"];
    λ_pc = f["λ_pc"];
    λ_res = f["λ_res"];
    D = f["D"]
    K = size(W, 2)
    signal = [_load_so_het_signal_from_file(T, P, f, "tr$d") for d in 1:D]
    noise = [_load_mlhgp_from_file(T, P, f, "n$k") for k in 1:K]
    return ResidualPCAMLHGP{T, P, D}(std, W, λ_pc, λ_res, signal, noise)
end

function save_gp(path::AbstractString, gp::ResidualPCAImprovedMLHGP{
        T, P, D}) where {T, P, D}
    K = length(gp.noise)
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :residual_pca_improved_mlhgp, T, P, D)
        f["std"] = gp.std;
        f["W"] = gp.W;
        f["λ_pc"] = gp.λ_pc
        f["λ_res"] = gp.λ_res;
        f["v"] = gp.v;
        f["K"] = K
        for (d, m) in enumerate(gp.signal)
            ;
            _save_so_to_file(f, m, "tr$d");
        end
        for (k, m) in enumerate(gp.noise)
            ;
            _save_so_to_file(f, m, "n$k");
        end
    end
    return path
end

function _load_residual_pca_mo(T, P, f)
    std = f["std"]
    W = f["W"];
    λ_pc = f["λ_pc"];
    λ_res = f["λ_res"];
    v = f["v"];
    D = f["D"]
    K = size(W, 2)
    signal = [_load_so_het_signal_from_file(T, P, f, "tr$d") for d in 1:D]
    noise = [_load_so_from_file(T, P, f, "n$k") for k in 1:K]
    return ResidualPCAImprovedMLHGP{T, P, D}(std, W, λ_pc, λ_res, signal, noise, v)
end

function save_gp(path::AbstractString, gp::DualPCAImprovedMLHGP{T, P, D}) where {T, P, D}
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :dual_pca_improved_mlhgp, T, P, D)
        f["std"] = gp.std
        f["V"] = gp.V;
        f["λ_f"] = gp.λ_f       # signal basis (D×K_f)
        f["W"] = gp.W;
        f["λ_ϵ"] = gp.λ_ϵ       # noise basis  (D×K_ϵ)
        f["λ_res"] = gp.λ_res;
        f["v"] = gp.v
        for (k, m) in enumerate(gp.signal)
            ;
            _save_so_to_file(f, m, "tf$k");
        end
        for (k, m) in enumerate(gp.noise)
            ;
            _save_so_to_file(f, m, "n$k");
        end
    end
    return path
end

function _load_dual_pca_imlhgp_mo(T, P, f)
    std = f["std"]
    V = f["V"];
    λ_f = f["λ_f"];
    W = f["W"];
    λ_ϵ = f["λ_ϵ"]
    λ_res = f["λ_res"];
    v = f["v"];
    D = f["D"]
    K_f = size(V, 2)
    K_ϵ = size(W, 2)
    # Signal GPs were refit with build_het_post (vector θ.ϵ). Use the het-signal loader.
    signal = [_load_so_het_signal_from_file(T, P, f, "tf$k") for k in 1:K_f]
    # Noise GPs were fit as HomoscedasticGPs on |Z|^v. Use the standard loader.
    noise = [_load_so_from_file(T, P, f, "n$k") for k in 1:K_ϵ]
    return DualPCAImprovedMLHGP{T, P, D}(std, V, W, λ_f, λ_ϵ, λ_res, signal, noise, v)
end

function save_gp(path::AbstractString, gp::DualPCAMLHGP{T, P, D}) where {T, P, D}
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :dual_pca_mlhgp, T, P, D)
        f["std"] = gp.std
        f["V"] = gp.V;
        f["λ_f"] = gp.λ_f       # signal basis (D×K_f)
        f["W"] = gp.W;
        f["λ_ϵ"] = gp.λ_ϵ       # noise basis  (D×K_ϵ)
        f["λ_res"] = gp.λ_res
        for (k, m) in enumerate(gp.signal)
            ;
            _save_so_to_file(f, m, "tf$k");
        end
        for (k, m) in enumerate(gp.noise)
            ;
            _save_mlhgp_to_file(f, m, "n$k");
        end
    end
    return path
end

function _load_dual_pca_mlhgp_mo(T, P, f)
    std = f["std"]
    V = f["V"];
    λ_f = f["λ_f"];
    W = f["W"];
    λ_ϵ = f["λ_ϵ"]
    λ_res = f["λ_res"];
    D = f["D"]
    K_f = size(V, 2)
    K_ϵ = size(W, 2)
    # Signal GPs were refit with build_het_post (vector θ.ϵ). Use the het-signal loader.
    signal = [_load_so_het_signal_from_file(T, P, f, "tf$k") for k in 1:K_f]
    # Noise GPs are SOMLHGPs
    noise = [_load_mlhgp_from_file(T, P, f, "n$k") for k in 1:K_ϵ]
    return DualPCAMLHGP{T, P, D}(std, V, W, λ_f, λ_ϵ, λ_res, signal, noise)
end

function save_gp(path::AbstractString, gp::ResidualPCAHomoscedasticGP{
        T, P, D}) where {T, P, D}
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :residual_pca_homoscedastic, T, P, D)
        f["std"] = gp.std;
        f["W"] = gp.W;
        f["λ_pc"] = gp.λ_pc;
        f["λ_res"] = gp.λ_res
        for (d, m) in enumerate(gp.signal)
            ;
            _save_so_to_file(f, m, "tr$d");
        end
    end
    return path
end

function _load_residual_pca_hom_mo(T, P, f)
    std = f["std"]
    W = f["W"];
    λ_pc = f["λ_pc"];
    λ_res = f["λ_res"];
    D = f["D"]
    # Signal GPs are genuine homoscedastic (scalar θ.ϵ). Use the standard build_post loader.
    signal = [_load_so_from_file(T, P, f, "tr$d") for d in 1:D]
    return ResidualPCAHomoscedasticGP{T, P, D}(std, W, λ_pc, λ_res, signal)
end

function save_gp(path::AbstractString, gp::DualPCAHomoscedasticGP{T, P, D}) where {T, P, D}
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :dual_pca_homoscedastic, T, P, D)
        f["std"] = gp.std
        f["V"] = gp.V;
        f["λ_f"] = gp.λ_f       # signal basis (D×K_f)
        f["W"] = gp.W;
        f["λ_ϵ"] = gp.λ_ϵ       # noise basis  (D×K_ϵ)
        f["λ_res"] = gp.λ_res
        for (k, m) in enumerate(gp.signal)
            ;
            _save_so_to_file(f, m, "tf$k");
        end
    end
    return path
end

function _load_dual_pca_hom_mo(T, P, f)
    std = f["std"]
    V = f["V"];
    λ_f = f["λ_f"];
    W = f["W"];
    λ_ϵ = f["λ_ϵ"]
    λ_res = f["λ_res"];
    D = f["D"]
    K_f = size(V, 2)
    # Signal GPs are genuine homoscedastic (scalar θ.ϵ). Use the standard build_post loader.
    signal = [_load_so_from_file(T, P, f, "tf$k") for k in 1:K_f]
    return DualPCAHomoscedasticGP{T, P, D}(std, V, W, λ_f, λ_ϵ, λ_res, signal)
end
