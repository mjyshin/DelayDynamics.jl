## Propagator training constructors ##
#
# Training entry points:
#
#     DataDeltaPropagator(z, y; vars=nothing, vars_pca=false, Δt=1, method=:heteroscedastic, …)
#     DataValuePropagator(z, y; …)
#     JointDataPropagator(z, y; …)
#     PhaseDeltaPropagator(z; Δt=1, vars_pca=false, …)
#     PhaseValuePropagator(z; …)
#     JointPhasePropagator(z; …)
#
# Convenience dispatcher:
#     Propagator(z, y; prop_mode=:delta/:value/:joint, vars_pca=false, pratio=1.0, …)
#     Propagator(z;    prop_mode=:delta/:value/:joint, vars_pca=false, pratio=1.0, …)
#     Propagator(emb;  prop_mode=:delta/:value/:joint, …)
#


## Shared GP fitting helpers ##

_normalize_method(m::Symbol) = m

# Fit K MIMO GPs (one per lag) for data propagators.
function _fit_data_gps(
        mode::Symbol,          # :delta or :value
        Z::AbstractMatrix,
        Y::AbstractMatrix,
        vars::Vector{Int},
        Δt::Vector{Int};
        method::Symbol,
        pca::Bool,
        pratio::Real,
        kwargs...,
    )
    n = size(Y, 2)
    return [
        begin
            X_l = ColVecs(Z[:, 1:(n - l)])
            Y_l = ColVecs(if mode === :delta
                Y[vars, (1 + l):n] .- Y[vars, 1:(n - l)]
            else
                Y[vars, (1 + l):n]
            end)
            fit(GaussianProcess, X_l, Y_l; method, pca, pratio, kwargs...)
        end
        for l in Δt
    ]
end

# Fit K MIMO GPs for phase propagators.
function _fit_phase_gps(
        mode::Symbol,
        Z::AbstractMatrix,
        vars::Vector{Int},
        Δt::Vector{Int};
        method::Symbol,
        pca::Bool,
        pratio::Real,
        kwargs...,
    )
    n = size(Z, 2)
    return [
        begin
            X_l = ColVecs(Z[:, 1:(n - l)])
            Z_l = ColVecs(if mode === :delta
                Z[vars, (1 + l):n] .- Z[vars, 1:(n - l)]
            else
                Z[vars, (1 + l):n]
            end)
            fit(GaussianProcess, X_l, Z_l; method, pca, pratio, kwargs...)
        end
        for l in Δt
    ]
end

# Resolve vars_pca kwarg → (vars_indep, vars_pca) integer vectors.
# If vars_pca resolves to ≤1 variable (degenerate: PCA on a single output equals
# a plain independent GP), all variables fall back to vars_indep.
function _resolve_vars_pca(
        all_vars::Vector{Int},
        vars_pca::Union{Bool, Int, AbstractVector{Int}},
    )
    if vars_pca === false
        return all_vars, Int[]
    elseif vars_pca === true
        length(all_vars) <= 1 && return all_vars, Int[]
        return Int[], all_vars
    else
        pca_v = sort(unique(collect(Int, vars_pca isa Int ? [vars_pca] : vars_pca)))
        pca_v = filter(v -> v ∈ all_vars, pca_v)   # drop vars not in the model
        length(pca_v) <= 1 && return all_vars, Int[]
        indep_v = sort(setdiff(all_vars, pca_v))
        return indep_v, pca_v
    end
end

# Build gps_indep / gps_pca vectors, returning the correctly typed pair.
# The empty-list type is GaussianProcess{T} (abstract) so the struct type
# param can be inferred; runtime behaviour guards on isempty(…).
function _build_gp_vectors(
        mode::Symbol,
        Z::AbstractMatrix, Y::AbstractMatrix,
        vars_indep::Vector{Int}, vars_pca::Vector{Int},
        Δt::Vector{Int};
        method::Symbol, pratio::Real, kwargs...,
    )
    T = eltype(Z)
    if isempty(vars_indep)
        gps_i = Vector{GaussianProcess{T}}()
    else
        gps_i = _fit_data_gps(mode, Z, Y, vars_indep, Δt;
                               method, pca = false, pratio = 1.0, kwargs...)
    end
    if isempty(vars_pca)
        gps_p = Vector{GaussianProcess{T}}()
    else
        gps_p = _fit_data_gps(mode, Z, Y, vars_pca, Δt;
                               method, pca = true, pratio, kwargs...)
    end
    return gps_i, gps_p
end

function _build_phase_gp_vectors(
        mode::Symbol, Z::AbstractMatrix,
        vars_indep::Vector{Int}, vars_pca::Vector{Int},
        Δt::Vector{Int};
        method::Symbol, pratio::Real, kwargs...,
    )
    T = eltype(Z)
    if isempty(vars_indep)
        gps_i = Vector{GaussianProcess{T}}()
    else
        gps_i = _fit_phase_gps(mode, Z, vars_indep, Δt;
                                method, pca = false, pratio = 1.0, kwargs...)
    end
    if isempty(vars_pca)
        gps_p = Vector{GaussianProcess{T}}()
    else
        gps_p = _fit_phase_gps(mode, Z, vars_pca, Δt;
                                method, pca = true, pratio, kwargs...)
    end
    return gps_i, gps_p
end


## Data propagator constructors ##

for (TypeName, mode) in (
        (:DataDeltaPropagator, :delta),
        (:DataValuePropagator, :value),
    )
    @eval function $(TypeName)(
            z::_Input,
            y::_Target;
            vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
            vars_pca::Union{Bool, Int, AbstractVector{Int}} = false,
            Δt::Union{Int, AbstractVector{Int}} = 1,
            method::Symbol = :heteroscedastic,
            pratio::Real = 1.0,
            θ_init::NamedTuple = NamedTuple(),
            kernel::Kernel = SEKernel(),
            δ::Real = 1.0e-12,
            δ_max::Real = 1.0e-3,
            kwargs...,
        )
        Z = _to_colmajor(z)
        Y = _align_yz(Z, _targets_to_colmajor(y))
        all_vars = isnothing(vars) ? collect(1:size(Y, 1)) : sort(unique(collect(Int, vars)))
        Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
        m = _normalize_method(method)
        vars_indep, vars_pca_v = _resolve_vars_pca(all_vars, vars_pca)
        gps_i, gps_p = _build_gp_vectors(
            $(QuoteNode(mode)), Z, Y, vars_indep, vars_pca_v, Δt_vec;
            method = m, pratio, θ_init, kernel, δ, δ_max, kwargs...,
        )
        return $(TypeName)(gps_i, gps_p, vars_indep, vars_pca_v, Δt_vec)
    end
end

function JointDataPropagator(z::_Input, y::_Target; kwargs...)
    delta = DataDeltaPropagator(z, y; kwargs...)
    value = DataValuePropagator(z, y; kwargs...)
    return JointDataPropagator(delta, value)
end


## Phase propagator constructors ##

for (TypeName, mode) in (
        (:PhaseDeltaPropagator, :delta),
        (:PhaseValuePropagator, :value),
    )
    @eval function $(TypeName)(
            z::_Input;
            vars_pca::Union{Bool, Int, AbstractVector{Int}} = false,
            Δt::Union{Int, AbstractVector{Int}} = 1,
            method::Symbol = :heteroscedastic,
            pratio::Real = 1.0,
            θ_init::NamedTuple = NamedTuple(),
            kernel::Kernel = SEKernel(),
            δ::Real = 1.0e-12,
            δ_max::Real = 1.0e-3,
            kwargs...,
        )
        Z = _to_colmajor(z)
        P = size(Z, 1)
        all_vars = collect(1:P)
        Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
        m = _normalize_method(method)
        vars_indep, vars_pca_v = _resolve_vars_pca(all_vars, vars_pca)
        gps_i, gps_p = _build_phase_gp_vectors(
            $(QuoteNode(mode)), Z, vars_indep, vars_pca_v, Δt_vec;
            method = m, pratio, θ_init, kernel, δ, δ_max, kwargs...,
        )
        return $(TypeName)(gps_i, gps_p, vars_indep, vars_pca_v, Δt_vec)
    end
end

function JointPhasePropagator(z::_Input; kwargs...)
    delta = PhaseDeltaPropagator(z; kwargs...)
    value = PhaseValuePropagator(z; kwargs...)
    return JointPhasePropagator(delta, value)
end


## Convenience dispatcher ##

"""
    Propagator(z, y; prop_mode=:joint, vars_pca=false, pratio=1.0, …)
    Propagator(z;    prop_mode=:joint, vars_pca=false, pratio=1.0, …)
    Propagator(emb;  prop_mode=:joint, extend_phase=false, …)

Fit a propagator. `vars_pca=false` (default) trains independent GPs for all variables.
`vars_pca=true` uses PCA GPs for all variables. `vars_pca=[i,j,…]` mixes: variables
listed use PCA GPs; the rest use independent GPs. `pratio` controls PCA variance
retention (only used for PCA variables).
"""
function Propagator(
        z::_Input,
        y::_Target;
        prop_mode::Symbol = :joint,
        vars_pca::Union{Bool, Int, AbstractVector{Int}} = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    if prop_mode === :delta
        return DataDeltaPropagator(z, y; vars_pca, pratio, kwargs...)
    elseif prop_mode === :value
        return DataValuePropagator(z, y; vars_pca, pratio, kwargs...)
    elseif prop_mode === :joint
        return JointDataPropagator(z, y; vars_pca, pratio, kwargs...)
    else
        throw(ArgumentError("prop_mode must be :delta, :value, or :joint, got $prop_mode"))
    end
end

function Propagator(
        z::_Input;
        prop_mode::Symbol = :joint,
        vars_pca::Union{Bool, Int, AbstractVector{Int}} = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    if prop_mode === :delta
        return PhaseDeltaPropagator(z; vars_pca, pratio, kwargs...)
    elseif prop_mode === :value
        return PhaseValuePropagator(z; vars_pca, pratio, kwargs...)
    elseif prop_mode === :joint
        return JointPhasePropagator(z; vars_pca, pratio, kwargs...)
    else
        throw(ArgumentError("prop_mode must be :delta, :value, or :joint, got $prop_mode"))
    end
end

"""
    Propagator(emb::Embedding, y; prop_mode=:joint, extend_phase=false, vars_pca=false, …)

Fit a data propagator using the phase coordinates from `emb` and training data `y`.

With `extend_phase=true`, returns an [`ExtendedData*Propagator`](@ref) trained on
`vcat(Y_std, Z)`. Not compatible with `vars_pca ≠ false` or `prop_mode=:joint`.
"""
function Propagator(
        emb::Embedding,
        y::_Target;
        prop_mode::Symbol = :joint,
        extend_phase::Bool = false,
        vars_pca::Union{Bool, Int, AbstractVector{Int}} = false,
        pratio::Real = 1.0,
        kwargs...,
    )
    extend_phase || return Propagator(emb.z, y; prop_mode, vars_pca, pratio, kwargs...)

    Z = _to_colmajor(emb.z)
    Y_al = _align_yz(Z, _targets_to_colmajor(y))           # Di × n′
    Y_std = let out = copy(Y_al)
        apply!(out, emb.encoder.std_data, out); out
    end
    Z_ext = vcat(Y_std, Z)                                    # (Di + P) × n′

    if prop_mode === :joint
        delta = ExtendedDataDeltaPropagator(DataDeltaPropagator(ColVecs(Z_ext), ColVecs(Y_al); vars_pca, pratio, kwargs...))
        value = ExtendedDataValuePropagator(DataValuePropagator(ColVecs(Z_ext), ColVecs(Y_al); vars_pca, pratio, kwargs...))
        return JointExtendedDataPropagator(delta, value)
    end

    PropType = prop_mode === :delta ? DataDeltaPropagator : DataValuePropagator
    WrapType = prop_mode === :delta ? ExtendedDataDeltaPropagator : ExtendedDataValuePropagator
    return WrapType(PropType(ColVecs(Z_ext), ColVecs(Y_al); vars_pca, pratio, kwargs...))
end

Propagator(emb::Embedding; vars_pca::Union{Bool, Int, AbstractVector{Int}} = false,
           pratio::Real = 1.0, kwargs...) =
    Propagator(emb.z; vars_pca, pratio, kwargs...)

function JointExtendedDataPropagator(emb::Embedding, y::_Target; kwargs...)
    return Propagator(emb, y; prop_mode = :joint, extend_phase = true, kwargs...)
end
