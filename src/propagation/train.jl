## Propagator training constructors ##


## Shared GP fitting helpers ##

_normalize_method(m::Symbol) = m

# Fit K MIMO GPs (one per lag) for data propagators.
function _fit_data_gps(
        mode::Symbol,
        Z::AbstractMatrix,
        Y::AbstractMatrix,
        vars::Vector{Int},
        Δt::Vector{Int};
        method::Symbol,
        pca::Bool,
        pratio::Real,
        θ_init::NamedTuple,
        kernel::Kernel,
        δ::Real,
        δ_max::Real,
        v::Int,
        optimizer,
        backend,
        iterations::Int,
        g_tol::Real,
        show_trace::Bool,
    )
    n = size(Y, 2)
    # Build kwargs for fit(); v is only valid for ImprovedMLHGP-family methods.
    fit_kw = (; θ_init, kernel, δ, δ_max, iterations, g_tol, show_trace)
    method ∈ (:heteroscedastic, :imlhgp) && (fit_kw = merge(fit_kw, (; v)))
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(backend)   || (fit_kw = merge(fit_kw, (; backend)))
    return [
        begin
            X_l = ColVecs(Z[:, 1:(n - l)])
            Y_l = ColVecs(if mode === :delta
                Y[vars, (1 + l):n] .- Y[vars, 1:(n - l)]
            else
                Y[vars, (1 + l):n]
            end)
            fit(GaussianProcess, X_l, Y_l; method, pca, pratio, fit_kw...)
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
        θ_init::NamedTuple,
        kernel::Kernel,
        δ::Real,
        δ_max::Real,
        v::Int,
        optimizer,
        backend,
        iterations::Int,
        g_tol::Real,
        show_trace::Bool,
    )
    n = size(Z, 2)
    fit_kw = (; θ_init, kernel, δ, δ_max, iterations, g_tol, show_trace)
    method ∈ (:heteroscedastic, :imlhgp) && (fit_kw = merge(fit_kw, (; v)))
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(backend)   || (fit_kw = merge(fit_kw, (; backend)))
    return [
        begin
            X_l = ColVecs(Z[:, 1:(n - l)])
            Z_l = ColVecs(if mode === :delta
                Z[vars, (1 + l):n] .- Z[vars, 1:(n - l)]
            else
                Z[vars, (1 + l):n]
            end)
            fit(GaussianProcess, X_l, Z_l; method, pca, pratio, fit_kw...)
        end
        for l in Δt
    ]
end

# Resolve `pca` kwarg → (vars_indep, vars_pca) integer vectors.
# `pca` may be false (all indep), true (all PCA), or a vector of variable indices.
# If the PCA set resolves to ≤1 variable, it is silently moved to indep.
function _resolve_pca(
        all_vars::Vector{Int},
        pca::Union{Bool, Int, AbstractVector{Int}},
    )
    if pca === false
        return all_vars, Int[]
    elseif pca === true
        length(all_vars) <= 1 && return all_vars, Int[]
        return Int[], all_vars
    else
        pca_v = sort(unique(collect(Int, pca isa Int ? [pca] : pca)))
        pca_v = filter(v -> v ∈ all_vars, pca_v)
        length(pca_v) <= 1 && return all_vars, Int[]
        indep_v = sort(setdiff(all_vars, pca_v))
        return indep_v, pca_v
    end
end

function _build_gp_vectors(
        mode::Symbol,
        Z::AbstractMatrix, Y::AbstractMatrix,
        vars_indep::Vector{Int}, vars_pca::Vector{Int},
        Δt::Vector{Int};
        method::Symbol, pratio::Real,
        θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace,
    )
    T = eltype(Z)
    gp_kw = (; method, pratio, θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace)
    gps_i = isempty(vars_indep) ? Vector{GaussianProcess{T}}() :
            _fit_data_gps(mode, Z, Y, vars_indep, Δt; pca=false, gp_kw...)
    gps_p = isempty(vars_pca) ? Vector{GaussianProcess{T}}() :
            _fit_data_gps(mode, Z, Y, vars_pca, Δt; pca=true, gp_kw...)
    return gps_i, gps_p
end

function _build_phase_gp_vectors(
        mode::Symbol, Z::AbstractMatrix,
        vars_indep::Vector{Int}, vars_pca::Vector{Int},
        Δt::Vector{Int};
        method::Symbol, pratio::Real,
        θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace,
    )
    T = eltype(Z)
    gp_kw = (; method, pratio, θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace)
    gps_i = isempty(vars_indep) ? Vector{GaussianProcess{T}}() :
            _fit_phase_gps(mode, Z, vars_indep, Δt; pca=false, gp_kw...)
    gps_p = isempty(vars_pca) ? Vector{GaussianProcess{T}}() :
            _fit_phase_gps(mode, Z, vars_pca, Δt; pca=true, gp_kw...)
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
            pca::Union{Bool, Int, AbstractVector{Int}} = false,
            Δt::Union{Int, AbstractVector{Int}} = 1,
            method::Symbol = :heteroscedastic,
            pratio::Real = 1.0,
            θ_init::NamedTuple = NamedTuple(),
            kernel::Kernel = SEKernel(),
            δ::Real = 1.0e-12,
            δ_max::Real = 1.0e-3,
            v::Int = 2,
            optimizer = nothing,
            backend = nothing,
            iterations::Int = 1_000,
            g_tol::Real = 1.0e-6,
            show_trace::Bool = false,
        )
        Z = _to_colmajor(z)
        Y = _align_yz(Z, _targets_to_colmajor(y))
        all_vars = isnothing(vars) ? collect(1:size(Y, 1)) : sort(unique(collect(Int, vars)))
        Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
        m = _normalize_method(method)
        vars_indep, vars_pca_v = _resolve_pca(all_vars, pca)
        gps_i, gps_p = _build_gp_vectors(
            $(QuoteNode(mode)), Z, Y, vars_indep, vars_pca_v, Δt_vec;
            method=m, pratio, θ_init, kernel, δ, δ_max, v, optimizer, backend,
            iterations, g_tol, show_trace,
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
            pca::Union{Bool, Int, AbstractVector{Int}} = false,
            Δt::Union{Int, AbstractVector{Int}} = 1,
            method::Symbol = :heteroscedastic,
            pratio::Real = 1.0,
            θ_init::NamedTuple = NamedTuple(),
            kernel::Kernel = SEKernel(),
            δ::Real = 1.0e-12,
            δ_max::Real = 1.0e-3,
            v::Int = 2,
            optimizer = nothing,
            backend = nothing,
            iterations::Int = 1_000,
            g_tol::Real = 1.0e-6,
            show_trace::Bool = false,
        )
        Z = _to_colmajor(z)
        P = size(Z, 1)
        all_vars = collect(1:P)
        Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
        m = _normalize_method(method)
        vars_indep, vars_pca_v = _resolve_pca(all_vars, pca)
        gps_i, gps_p = _build_phase_gp_vectors(
            $(QuoteNode(mode)), Z, vars_indep, vars_pca_v, Δt_vec;
            method=m, pratio, θ_init, kernel, δ, δ_max, v, optimizer, backend,
            iterations, g_tol, show_trace,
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

## Shared GP kwarg bundler (avoids repetition across the three Propagator overloads) ##

function _gp_kw(; θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace)
    (; θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace)
end


"""
    Propagator(z, y; prop_mode=:joint, pca=false, pratio=1.0, …)
    Propagator(z;    prop_mode=:joint, pca=false, pratio=1.0, …)
    Propagator(emb;  prop_mode=:joint, extend_phase=false, …)

Fit a propagator. `pca=false` (default) trains independent GPs for all variables.
`pca=true` uses PCA GPs for all variables. `pca=[i,j,…]` mixes: the listed variables
use PCA GPs; the rest use independent GPs. `pratio` controls PCA variance retention
(only used for PCA variables).

GP training: `method`, `θ_init`, `kernel`, `δ`, `δ_max`, `v` (ImprovedMLHGP),
`optimizer`, `backend`, `iterations`, `g_tol`, `show_trace`.
"""
function Propagator(
        z::_Input,
        y::_Target;
        prop_mode::Symbol = :joint,
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        pca::Union{Bool, Int, AbstractVector{Int}} = false,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        method::Symbol = :heteroscedastic,
        pratio::Real = 1.0,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        v::Int = 2,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false,
    )
    kw = (; vars, pca, Δt, method, pratio, _gp_kw(; θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace)...)
    if prop_mode === :delta
        return DataDeltaPropagator(z, y; kw...)
    elseif prop_mode === :value
        return DataValuePropagator(z, y; kw...)
    elseif prop_mode === :joint
        return JointDataPropagator(z, y; kw...)
    else
        throw(ArgumentError("prop_mode must be :delta, :value, or :joint, got $prop_mode"))
    end
end

function Propagator(
        z::_Input;
        prop_mode::Symbol = :joint,
        pca::Union{Bool, Int, AbstractVector{Int}} = false,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        method::Symbol = :heteroscedastic,
        pratio::Real = 1.0,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        v::Int = 2,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false,
    )
    kw = (; pca, Δt, method, pratio, _gp_kw(; θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace)...)
    if prop_mode === :delta
        return PhaseDeltaPropagator(z; kw...)
    elseif prop_mode === :value
        return PhaseValuePropagator(z; kw...)
    elseif prop_mode === :joint
        return JointPhasePropagator(z; kw...)
    else
        throw(ArgumentError("prop_mode must be :delta, :value, or :joint, got $prop_mode"))
    end
end

"""
    Propagator(emb::Embedding, y; prop_mode=:joint, extend_phase=false, pca=false, …)

Fit a data propagator using the phase coordinates from `emb` and training data `y`.

With `extend_phase=true`, returns an [`ExtendedData*Propagator`](@ref) trained on
`vcat(Y_std, Z)`. GP training kwargs: `method`, `θ_init`, `kernel`, `δ`, `δ_max`,
`v` (ImprovedMLHGP only), `optimizer`, `backend`, `iterations`, `g_tol`, `show_trace`.
"""
function Propagator(
        emb::Embedding,
        y::_Target;
        prop_mode::Symbol = :joint,
        extend_phase::Bool = false,
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        pca::Union{Bool, Int, AbstractVector{Int}} = false,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        method::Symbol = :heteroscedastic,
        pratio::Real = 1.0,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        v::Int = 2,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false,
    )
    gp_kw = _gp_kw(; θ_init, kernel, δ, δ_max, v, optimizer, backend, iterations, g_tol, show_trace)
    extend_phase || return Propagator(emb.z, y;
        prop_mode, vars, pca, Δt, method, pratio, gp_kw...)

    Z = _to_colmajor(emb.z)
    Y_al = _align_yz(Z, _targets_to_colmajor(y))
    Y_std = let out = copy(Y_al)
        apply!(out, emb.encoder.std_data, out); out
    end
    Z_ext = vcat(Y_std, Z)
    inner_kw = (; pca, pratio, gp_kw...)

    if prop_mode === :joint
        delta = ExtendedDataDeltaPropagator(DataDeltaPropagator(ColVecs(Z_ext), ColVecs(Y_al); inner_kw...))
        value = ExtendedDataValuePropagator(DataValuePropagator(ColVecs(Z_ext), ColVecs(Y_al); inner_kw...))
        return JointExtendedDataPropagator(delta, value)
    end

    PropType = prop_mode === :delta ? DataDeltaPropagator : DataValuePropagator
    WrapType = prop_mode === :delta ? ExtendedDataDeltaPropagator : ExtendedDataValuePropagator
    return WrapType(PropType(ColVecs(Z_ext), ColVecs(Y_al); inner_kw...))
end

Propagator(emb::Embedding; pca::Union{Bool, Int, AbstractVector{Int}} = false,
           pratio::Real = 1.0, kwargs...) =
    Propagator(emb.z; pca, pratio, kwargs...)

function JointExtendedDataPropagator(emb::Embedding, y::_Target; kwargs...)
    return Propagator(emb, y; prop_mode = :joint, extend_phase = true, kwargs...)
end
