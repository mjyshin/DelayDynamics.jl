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

## ResidualPCA ##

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
        f["varying"] = gp.varying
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
    return ResidualPCAGP(
        base, f["W"], f["λ_pc"], f["W_res"], pcs, f["varying"], f["mean_a"])
end

function _load_residual_copula_mo(T, P, f)
    base = _load_independent_mo(f["base_kind"], T, P, f["D"], f)
    return ResidualCopulaGP(base, _copula_from_params(f["copula"]), f["R_ns"], f["mean_a"])
end
