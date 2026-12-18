## GP I/O — load_gp ##
#
# `save_gp` methods live in single/io.jl and multi/io.jl. `load_gp` reads format 2 and the
# format-1 files written before the type restructure.

"""
    load_gp(path::AbstractString) -> AbstractPredictiveGP

Rebuild a GP saved by [`save_gp`](@ref), in the current or the previous file format.
"""
function load_gp(path::AbstractString)
    return JLD2.jldopen(path, "r") do f
        format = f["format"]
        kind, T, P = f["kind"], f["T"], f["P"]
        format == _GP_FORMAT_VERSION && return _load_v2(kind, T, P, f)
        format == 1 && return _load_v1(kind, T, P, f)
        throw(ArgumentError(
            "Unsupported GP serialization format $format (expected 1 or $_GP_FORMAT_VERSION)"))
    end
end

function _load_v2(kind, T, P, f)
    kind === :single && return _load_model(T, P, f, "gp_")
    base = IndependentMOGP([_load_model(T, P, f, "m$(d)_") for d in 1:f["D"]])
    kind === :independent && return base
    kind === :residual_copula && return _load_copula(base, f)
    kind === :residual_pca &&
        return _load_pca(base, [_load_model(T, P, f, "pc$(k)_") for k in 1:f["n_pcs"]], f)
    throw(ArgumentError("Unknown GP kind: $kind"))
end

# Format-1 kinds of an Independent* GP's models, and of a ResidualPCAGP's PC models by base kind
const _V1_MODEL_KIND = Dict(:indep_homoscedastic => :homoscedastic,
    :indep_mlhgp => :mlhgp, :indep_improved_mlhgp => :improved_mlhgp)
const _V1_PC_KIND = Dict(:indep_homoscedastic => :homoscedastic,
    :indep_mlhgp => :mlhgp, :indep_improved_mlhgp => :homoscedastic)

function _load_v1(kind, T, P, f)
    kind in (:homoscedastic, :mlhgp, :improved_mlhgp) &&
        return _load_v1_model(kind, T, P, f, "")
    base_kind = kind in (:residual_copula, :residual_pca) ? f["base_kind"] : kind
    haskey(_V1_MODEL_KIND, base_kind) || throw(ArgumentError("Unknown GP kind: $kind"))
    base = IndependentMOGP([_load_v1_model(_V1_MODEL_KIND[base_kind], T, P, f, "m$(d)_")
                            for d in 1:f["D"]])
    kind === :residual_copula && return _load_copula(base, f)
    kind === :residual_pca && return _load_pca(base,
        [_load_v1_model(_V1_PC_KIND[base_kind], T, P, f, "pc$(k)_") for k in 1:f["n_pcs"]], f)
    return base
end

function _load_copula(base, f)
    ResidualCopulaGP(base, _copula_from_params(f["copula"]), f["R_ns"], f["mean_a"])
end

function _load_pca(base::IndependentMOGP{T, P}, pcs, f) where {T, P}
    isempty(pcs) && (pcs = HomoscedasticGP{T, P}[])
    ResidualPCAGP(base, f["W"], f["λ_pc"], f["W_res"], pcs, f["varying"], f["mean_a"])
end
