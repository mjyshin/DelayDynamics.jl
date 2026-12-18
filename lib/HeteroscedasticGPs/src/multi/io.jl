## Multi-output save_gp ##
#
# Each component model goes through single/io.jl's `_save_model` under its own prefix:
# "m$(d)_" for output `d` of the base, "pc$(k)_" for a ResidualPCAGP's PC model `k`.

function _save_base(f, gp::IndependentMOGP)
    f["D"] = size(gp, 2)
    for (d, m) in enumerate(gp.models)
        _save_model(f, m, "m$(d)_")
    end
end

function save_gp(path::AbstractString, gp::IndependentMOGP)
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

function save_gp(path::AbstractString, gp::ResidualCopulaGP)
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

function save_gp(path::AbstractString, gp::ResidualPCAGP)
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
