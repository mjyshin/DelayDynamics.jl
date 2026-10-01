## MO I/O — per-model loaders and save_gp methods ##
#
# Calls into ../single/io.jl's prefixed per-model helpers (_save_so_to_file,
# _load_so_from_file, etc.) to persist each per-output or per-PC sub-model.
# Single-output persistence is the building block that multi-output persistence
# is built from.

function _write_mo_header(f, kind, T, P, D)
    f["format"] = _GP_FORMAT_VERSION
    f["kind"] = kind
    f["T"] = T
    f["P"] = P
    f["D"] = D
end

# Load one SO model saved under `key` by an Independent* GP of kind `kind`
function _load_so_model(kind, T, P, f, key)
    kind === :indep_homoscedastic && return _load_so_from_file(T, P, f, key)
    kind === :indep_improved_mlhgp && return _load_imlhgp_from_file(T, P, f, key)
    return _load_mlhgp_from_file(T, P, f, key)  # :indep_mlhgp
end

function _load_independent_mo(kind, T, P, D, f)
    models = [_load_so_model(kind, T, P, f, "m$d") for d in 1:D]
    kind === :indep_homoscedastic && return IndependentHomoscedasticGP(models)
    kind === :indep_improved_mlhgp && return IndependentImprovedMLHGP(models)
    return IndependentMLHGP(models)  # :indep_mlhgp
end

_indep_kind(::IndependentHomoscedasticGP) = :indep_homoscedastic
_indep_kind(::IndependentImprovedMLHGP) = :indep_improved_mlhgp
_indep_kind(::IndependentMLHGP) = :indep_mlhgp

_save_so_model(f, m::SOHomoscedasticGP, key) = _save_so_to_file(f, m, key)
_save_so_model(f, m::SOImprovedMLHGP, key) = _save_imlhgp_to_file(f, m, key)
_save_so_model(f, m::SOMLHGP, key) = _save_mlhgp_to_file(f, m, key)

function _save_indep_models(f, gp::_IndependentMOGP)
    for (d, m) in enumerate(gp.models)
        _save_so_model(f, m, "m$d")
    end
end

function save_gp(path::AbstractString, gp::_IndependentMOGP{T, P, D}) where {T, P, D}
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, _indep_kind(gp), T, P, D)
        _save_indep_models(f, gp)
    end
    return path
end

## ResidualCopula ##

# Copulas are stored by family tag + parameters, not as Copulas.jl objects.
_copula_params(C::GaussianCopula) = (family = :gaussian, Σ = Matrix(params(C).Σ))
_copula_params(C::TCopula) = (family = :t, Σ = Matrix(params(C).Σ), ν = params(C).ν)
function _copula_params(C::Copulas.Copula)
    throw(ArgumentError("save_gp supports GaussianCopula and TCopula, got $(typeof(C))"))
end

function _copula_from_params(p::NamedTuple)
    p.family === :gaussian && return GaussianCopula(p.Σ)
    p.family === :t && return TCopula(p.ν, p.Σ)
    throw(ArgumentError("Unknown copula family: $(p.family)"))
end

function save_gp(path::AbstractString, gp::ResidualCopulaGP{T, P, D}) where {T, P, D}
    params = _copula_params(gp.copula)
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :residual_copula, T, P, D)
        f["base_kind"] = _indep_kind(gp.base)
        _save_indep_models(f, gp.base)
        f["copula"] = params
        f["R_ns"] = gp.R_ns
        f["mean_a"] = gp.mean_a
    end
    return path
end

## ResidualPCA (scaled residuals) ##

# Kind of the per-PC variance models, by the kind of `base`
const _PC_KIND = Dict(
    :indep_improved_mlhgp => :indep_homoscedastic, :indep_mlhgp => :indep_mlhgp,
    :indep_homoscedastic => :indep_homoscedastic)

function save_gp(path::AbstractString, gp::ResidualPCAGP{T, P, D}) where {T, P, D}
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :residual_pca, T, P, D)
        f["base_kind"] = _indep_kind(gp.base)
        _save_indep_models(f, gp.base)
        f["W"] = gp.W
        f["λ_pc"] = gp.λ_pc
        f["W_res"] = gp.W_res
        f["mean_a"] = gp.mean_a
        f["n_pcs"] = length(gp.pcs)
        for (k, m) in enumerate(gp.pcs)
            _save_so_model(f, m, "pc$k")
        end
    end
    return path
end

function _load_residual_pca_gp(T, P, f)
    kind = f["base_kind"]
    base = _load_independent_mo(kind, T, P, f["D"], f)
    pcs = [_load_so_model(_PC_KIND[kind], T, P, f, "pc$k") for k in 1:f["n_pcs"]]
    isempty(pcs) && (pcs = SOHomoscedasticGP{T, P}[])
    return ResidualPCAGP(base, f["W"], f["λ_pc"], f["W_res"], pcs, f["mean_a"])
end

function _load_residual_copula_mo(T, P, f)
    base = _load_independent_mo(f["base_kind"], T, P, f["D"], f)
    return ResidualCopulaGP(base, _copula_from_params(f["copula"]), f["R_ns"], f["mean_a"])
end

function save_gp(path::AbstractString, gp::ResidualPCAMLHGP{T, P, D}) where {T, P, D}
    K = length(gp.noise)
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :residual_pca_mlhgp, T, P, D)
        f["std"] = gp.std
        f["W"] = gp.W
        f["λ_pc"] = gp.λ_pc
        f["λ_res"] = gp.λ_res
        f["K"] = K
        for (d, m) in enumerate(gp.signal)
            _save_so_to_file(f, m, "tr$d")
        end
        for (k, m) in enumerate(gp.noise)
            _save_mlhgp_to_file(f, m, "n$k")
        end
    end
    return path
end

function _load_residual_pca_mlhgp_mo(T, P, f)
    std = f["std"]
    W = f["W"]
    λ_pc = f["λ_pc"]
    λ_res = f["λ_res"]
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
        f["std"] = gp.std
        f["W"] = gp.W
        f["λ_pc"] = gp.λ_pc
        f["λ_res"] = gp.λ_res
        f["v"] = gp.v
        f["K"] = K
        for (d, m) in enumerate(gp.signal)
            _save_so_to_file(f, m, "tr$d")
        end
        for (k, m) in enumerate(gp.noise)
            _save_so_to_file(f, m, "n$k")
        end
    end
    return path
end

function _load_residual_pca_mo(T, P, f)
    std = f["std"]
    W = f["W"]
    λ_pc = f["λ_pc"]
    λ_res = f["λ_res"]
    v = f["v"]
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
        f["V"] = gp.V
        f["λ_f"] = gp.λ_f       # signal basis (D×K_f)
        f["W"] = gp.W
        f["λ_ϵ"] = gp.λ_ϵ       # noise basis  (D×K_ϵ)
        f["λ_res"] = gp.λ_res
        f["v"] = gp.v
        for (k, m) in enumerate(gp.signal)
            _save_so_to_file(f, m, "tf$k")
        end
        for (k, m) in enumerate(gp.noise)
            _save_so_to_file(f, m, "n$k")
        end
    end
    return path
end

function _load_dual_pca_imlhgp_mo(T, P, f)
    std = f["std"]
    V = f["V"]
    λ_f = f["λ_f"]
    W = f["W"]
    λ_ϵ = f["λ_ϵ"]
    λ_res = f["λ_res"]
    v = f["v"]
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
        f["V"] = gp.V
        f["λ_f"] = gp.λ_f       # signal basis (D×K_f)
        f["W"] = gp.W
        f["λ_ϵ"] = gp.λ_ϵ       # noise basis  (D×K_ϵ)
        f["λ_res"] = gp.λ_res
        for (k, m) in enumerate(gp.signal)
            _save_so_to_file(f, m, "tf$k")
        end
        for (k, m) in enumerate(gp.noise)
            _save_mlhgp_to_file(f, m, "n$k")
        end
    end
    return path
end

function _load_dual_pca_mlhgp_mo(T, P, f)
    std = f["std"]
    V = f["V"]
    λ_f = f["λ_f"]
    W = f["W"]
    λ_ϵ = f["λ_ϵ"]
    λ_res = f["λ_res"]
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
        f["std"] = gp.std
        f["W"] = gp.W
        f["λ_pc"] = gp.λ_pc
        f["λ_res"] = gp.λ_res
        for (d, m) in enumerate(gp.signal)
            _save_so_to_file(f, m, "tr$d")
        end
    end
    return path
end

function _load_residual_pca_hom_mo(T, P, f)
    std = f["std"]
    W = f["W"]
    λ_pc = f["λ_pc"]
    λ_res = f["λ_res"]
    D = f["D"]
    # Signal GPs are genuine homoscedastic (scalar θ.ϵ). Use the standard build_post loader.
    signal = [_load_so_from_file(T, P, f, "tr$d") for d in 1:D]
    return ResidualPCAHomoscedasticGP{T, P, D}(std, W, λ_pc, λ_res, signal)
end

function save_gp(path::AbstractString, gp::DualPCAHomoscedasticGP{T, P, D}) where {T, P, D}
    JLD2.jldopen(path, "w") do f
        _write_mo_header(f, :dual_pca_homoscedastic, T, P, D)
        f["std"] = gp.std
        f["V"] = gp.V
        f["λ_f"] = gp.λ_f       # signal basis (D×K_f)
        f["W"] = gp.W
        f["λ_ϵ"] = gp.λ_ϵ       # noise basis  (D×K_ϵ)
        f["λ_res"] = gp.λ_res
        for (k, m) in enumerate(gp.signal)
            _save_so_to_file(f, m, "tf$k")
        end
    end
    return path
end

function _load_dual_pca_hom_mo(T, P, f)
    std = f["std"]
    V = f["V"]
    λ_f = f["λ_f"]
    W = f["W"]
    λ_ϵ = f["λ_ϵ"]
    λ_res = f["λ_res"]
    D = f["D"]
    K_f = size(V, 2)
    # Signal GPs are genuine homoscedastic (scalar θ.ϵ). Use the standard build_post loader.
    signal = [_load_so_from_file(T, P, f, "tf$k") for k in 1:K_f]
    return DualPCAHomoscedasticGP{T, P, D}(std, V, W, λ_f, λ_ϵ, λ_res, signal)
end
