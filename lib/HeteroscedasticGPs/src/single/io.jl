## Compact GP I/O — per-model payloads ##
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
    (kind = :improved_mlhgp, v = s.v, loo_correct = s.loo_correct)
end
function _spec_from_params(p::NamedTuple)
    p.kind === :mlhgp && return MLHGP(; p.maxiter, p.tol, p.refit)
    p.kind === :improved_mlhgp && return ImprovedMLHGP(; p.v, p.loo_correct)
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

## Format 1: the kind comes from the file; fit-only spec fields take their defaults ##

function _load_v1_model(kind, T, P, f, prefix)
    kind === :homoscedastic && return _load_leaf(T, P, f, prefix)
    kind === :mlhgp && return _load_het(MLHGP(), T, P, f, prefix)
    kind === :improved_mlhgp &&
        return _load_het(ImprovedMLHGP(; v = f["$(prefix)v"]), T, P, f, prefix)
    throw(ArgumentError("Unknown GP kind: $kind"))
end

## save_gp ##

function _write_header(f, kind, gp)
    f["format"] = _GP_FORMAT_VERSION
    f["kind"] = kind
    f["T"] = eltype(gp)
    f["P"] = size(gp, 1)
end

"""
    save_gp(path::AbstractString, gp::AbstractPredictiveGP) -> path

Serialize `gp` to `path` with JLD2: each component GP's hyperparameters, training data,
kernel and noise spec, from which [`load_gp`](@ref) rebuilds the posteriors.
"""
function save_gp(path::AbstractString, gp::_SingleOutputGP)
    JLD2.jldopen(path, "w") do f
        _write_header(f, :single, gp)
        _save_model(f, gp, "gp_")
    end
    return path
end
