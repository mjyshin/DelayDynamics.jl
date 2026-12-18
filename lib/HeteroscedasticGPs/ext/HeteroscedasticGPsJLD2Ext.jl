# `save_gp` and `load_gp` for HeteroscedasticGPs, loaded with JLD2.
module HeteroscedasticGPsJLD2Ext

using HeteroscedasticGPs: HeteroscedasticGPs, HeteroscedasticGP, HomoscedasticGP,
                          ImprovedMLHGP, IndependentMOGP, MLHGP, ResidualCopulaGP,
                          ResidualPCAGP, _posterior, _SignalPosterior, _SingleOutputGP
using Copulas: Copulas, GaussianCopula, TCopula
using Distributions: params
using JLD2: JLD2
using KernelFunctions: ColVecs

## Per-model payloads ##
#
# A `HomoscedasticGP` or a signal posterior is stored as `(θ, X, y, lml, kernel)` and its
# posterior rebuilt on load with `_posterior` (a vector `θ.ϵ` gives per-point noise). Keys are
# "$(prefix)θ$(suffix)" etc.; `prefix` names the model inside a multi-output file ("m1_",
# "pc2_") and `suffix` the component of a `HeteroscedasticGP` ("_signal", "_noise").

const _GP_FORMAT_VERSION = 2

function _save_leaf(f, gp::Union{HomoscedasticGP, _SignalPosterior}, prefix, suffix = "")
    f["$(prefix)θ$(suffix)"] = gp.θ
    f["$(prefix)X$(suffix)"] = gp.X
    f["$(prefix)y$(suffix)"] = gp.y
    f["$(prefix)lml$(suffix)"] = gp.lml
    f["$(prefix)kernel$(suffix)"] = gp.kernel
end

# The posterior and the stored fields of one leaf
function _read_leaf(f, prefix, suffix)
    θ = f["$(prefix)θ$(suffix)"]
    X = f["$(prefix)X$(suffix)"]
    y = f["$(prefix)y$(suffix)"]
    k = f["$(prefix)kernel$(suffix)"]
    return _posterior(k, θ, ColVecs(X), y, 0), θ, f["$(prefix)lml$(suffix)"], k, X, y
end

function _load_leaf(T, P, f, prefix, suffix = "")
    ρ, θ, lml, k, X, y = _read_leaf(f, prefix, suffix)
    HomoscedasticGP{T, P}(ρ, θ, T(lml), k, X, y)
end

function _load_het(spec, T, P, f, prefix)
    ρ, θ, lml, k, X, y = _read_leaf(f, prefix, "_signal")
    signal = _SignalPosterior(ρ, θ, T(lml), k, X, y)
    HeteroscedasticGP(signal, _load_leaf(T, P, f, prefix, "_noise"), spec)
end

# Noise specs are stored as NamedTuples, not as the spec structs. Only the fields that
# prediction reads are stored: a loaded spec has the default GP options (kernel,
# optimizer, …), which prediction does not use.
_spec_params(s::MLHGP) = (kind = :mlhgp, maxiter = s.maxiter, tol = s.tol, refit = s.refit)
function _spec_params(s::ImprovedMLHGP)
    (kind = :improved_mlhgp, v = s.v, loo_correct = s.loo_correct, l_min = s.l_min)
end
function _spec_from_params(p::NamedTuple)
    p.kind === :mlhgp && return MLHGP(; p.maxiter, p.tol, p.refit)
    # Files written before `l_min` existed were fit without the noise-lengthscale bound
    p.kind === :improved_mlhgp &&
        return ImprovedMLHGP(; p.v, p.loo_correct, l_min = get(p, :l_min, 0.0))
    throw(ArgumentError("Unknown noise spec: $(p.kind)"))
end

## Format 2: each model records its own kind under "$(prefix)kind" ##

function _save_model(f, gp::HomoscedasticGP, prefix)
    f["$(prefix)kind"] = :homoscedastic
    _save_leaf(f, gp, prefix)
end
function _save_model(f, gp::HeteroscedasticGP, prefix)
    f["$(prefix)kind"] = :heteroscedastic
    f["$(prefix)spec"] = _spec_params(gp.spec)
    _save_leaf(f, gp.signal, prefix, "_signal")
    _save_leaf(f, gp.noise, prefix, "_noise")
end

function _load_model(T, P, f, prefix)
    kind = f["$(prefix)kind"]
    kind === :homoscedastic && return _load_leaf(T, P, f, prefix)
    kind === :heteroscedastic &&
        return _load_het(_spec_from_params(f["$(prefix)spec"]), T, P, f, prefix)
    throw(ArgumentError("Unknown GP model kind: $kind"))
end

## save_gp ##

function _write_header(f, kind, gp)
    f["format"] = _GP_FORMAT_VERSION
    f["kind"] = kind
    f["T"] = eltype(gp)
    f["P"] = size(gp, 1)
end

function HeteroscedasticGPs.save_gp(path::AbstractString, gp::_SingleOutputGP)
    JLD2.jldopen(path, "w") do f
        _write_header(f, :single, gp)
        _save_model(f, gp, "gp_")
    end
    return path
end

## Multi-output save_gp ##
#
# Each component model goes through `_save_model` (above) under its own prefix:
# "m$(d)_" for output `d` of the base, "pc$(k)_" for a ResidualPCAGP's PC model `k`.

function _save_base(f, gp::IndependentMOGP)
    f["D"] = size(gp, 2)
    for (d, m) in enumerate(gp.models)
        _save_model(f, m, "m$(d)_")
    end
end

function HeteroscedasticGPs.save_gp(path::AbstractString, gp::IndependentMOGP)
    JLD2.jldopen(path, "w") do f
        _write_header(f, :independent, gp)
        _save_base(f, gp)
    end
    return path
end

## ResidualCopula ##

# Copulas are stored by family tag + parameters, not as Copulas.jl objects.
# `params` is read by position: Copulas 0.1.42 returns a NamedTuple and 1.x a Tuple, both
# in the order (Σ,) and (ν, Σ).
_copula_params(C::GaussianCopula) = (family = :gaussian, Σ = Matrix(only(params(C))))
function _copula_params(C::TCopula)
    ν, Σ = params(C)
    return (family = :t, Σ = Matrix(Σ), ν = ν)
end
function _copula_params(C::Copulas.Copula)
    throw(ArgumentError("save_gp supports GaussianCopula and TCopula, got $(typeof(C))"))
end

function _copula_from_params(p::NamedTuple)
    p.family === :gaussian && return GaussianCopula(p.Σ)
    p.family === :t && return TCopula(p.ν, p.Σ)
    throw(ArgumentError("Unknown copula family: $(p.family)"))
end

function HeteroscedasticGPs.save_gp(path::AbstractString, gp::ResidualCopulaGP)
    params = _copula_params(gp.copula)
    JLD2.jldopen(path, "w") do f
        _write_header(f, :residual_copula, gp)
        _save_base(f, gp.base)
        f["copula"] = params
        f["R_ns"] = gp.R_ns
        f["mean_a"] = gp.mean_a
    end
    return path
end

## ResidualPCA ##

function HeteroscedasticGPs.save_gp(path::AbstractString, gp::ResidualPCAGP)
    JLD2.jldopen(path, "w") do f
        _write_header(f, :residual_pca, gp)
        _save_base(f, gp.base)
        f["W"] = gp.W
        f["λ_pc"] = gp.λ_pc
        f["W_res"] = gp.W_res
        f["varying"] = gp.varying
        f["mean_a"] = gp.mean_a
        f["n_pcs"] = length(gp.pcs)
        for (k, m) in enumerate(gp.pcs)
            _save_model(f, m, "pc$(k)_")
        end
    end
    return path
end

## load_gp ##

function HeteroscedasticGPs.load_gp(path::AbstractString)
    return JLD2.jldopen(path, "r") do f
        format = f["format"]
        format == _GP_FORMAT_VERSION || throw(ArgumentError(
            "Unsupported GP serialization format $format (expected $_GP_FORMAT_VERSION)"))
        return _load(f["kind"], f["T"], f["P"], f)
    end
end

function _load(kind, T, P, f)
    kind === :single && return _load_model(T, P, f, "gp_")
    base = IndependentMOGP([_load_model(T, P, f, "m$(d)_") for d in 1:f["D"]])
    kind === :independent && return base
    kind === :residual_copula && return _load_copula(base, f)
    kind === :residual_pca &&
        return _load_pca(base, [_load_model(T, P, f, "pc$(k)_") for k in 1:f["n_pcs"]], f)
    throw(ArgumentError("Unknown GP kind: $kind"))
end

function _load_copula(base, f)
    ResidualCopulaGP(base, _copula_from_params(f["copula"]), f["R_ns"], f["mean_a"])
end

function _load_pca(base::IndependentMOGP{T, P}, pcs, f) where {T, P}
    isempty(pcs) && (pcs = HomoscedasticGP{T, P}[])
    ResidualPCAGP(base, f["W"], f["λ_pc"], f["W_res"], pcs, f["varying"], f["mean_a"])
end

end  # module HeteroscedasticGPsJLD2Ext
