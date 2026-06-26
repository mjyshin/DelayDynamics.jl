## PropMode ##

"""
    PropMode

Singleton-trait supertype for the *rollout rule* of a [`Propagator`](@ref).
Concrete subtypes:

- [`DeltaMode`](@ref): `x' = x + f(x)` — the propagator GPs model increments.
- [`ValueMode`](@ref): `x' = f(x)`     — the propagator GPs model raw values.

The mode is encoded in the concrete propagator struct name (`Indep*Delta*` vs
`Indep*Value*`, `PCA*Delta*` vs `PCA*Value*`) rather than as a type parameter.
`PropMode` singletons are returned by `_propmode` helpers for dispatch.
"""
abstract type PropMode end
struct DeltaMode <: PropMode end
struct ValueMode <: PropMode end


## Propagator ##

abstract type Propagator{T <: AbstractFloat, P, K} end

"""
    AbstractDataPropagator{T, P, D, K} <: Propagator{T, P, K}

Common supertype for all data propagators. `Dynamics` types accept this abstract
type as their `propagator` field so any flavour works.
"""
abstract type AbstractDataPropagator{T <: AbstractFloat, P, D, K} <: Propagator{T, P, K} end

"""
    AbstractPhasePropagator{T, P, K} <: Propagator{T, P, K}

Phase-side analogue of [`AbstractDataPropagator`](@ref).
"""
abstract type AbstractPhasePropagator{T <: AbstractFloat, P, K} <: Propagator{T, P, K} end


## Mode-specific abstract data propagator types ##

abstract type DataDeltaPropagator{T <: AbstractFloat, P, D, K} <: AbstractDataPropagator{T, P, D, K} end
abstract type DataValuePropagator{T <: AbstractFloat, P, D, K} <: AbstractDataPropagator{T, P, D, K} end
abstract type ExtendedDataDeltaPropagator{T <: AbstractFloat, Pe, Do, K} <: AbstractDataPropagator{T, Pe, Do, K} end
abstract type ExtendedDataValuePropagator{T <: AbstractFloat, Pe, Do, K} <: AbstractDataPropagator{T, Pe, Do, K} end


## Mode-specific abstract phase propagator types ##

abstract type PhaseDeltaPropagator{T <: AbstractFloat, P, K} <: AbstractPhasePropagator{T, P, K} end
abstract type PhaseValuePropagator{T <: AbstractFloat, P, K} <: AbstractPhasePropagator{T, P, K} end


## Independent data propagators ##

"""
    IndepDataDeltaPropagator{T, P, D, K} <: DataDeltaPropagator{T, P, D, K}

Propagates data variables forward via independent GPs in delta (increment) mode.
Each GP predicts `yᵢ(t+Δt) − yᵢ(t)` for the selected `vars`.
"""
struct IndepDataDeltaPropagator{T <: AbstractFloat, P, D, K} <: DataDeltaPropagator{T, P, D, K}
    predictor::Predictor{T, P, D, K}
    vars::Vector{Int}
    Δt::Vector{Int}

    function IndepDataDeltaPropagator{T, P, D, K}(
            predictor::Predictor{T, P, D, K},
            vars::AbstractVector{Int},
            Δt::AbstractVector{Int},
        ) where {T, P, D, K}
        _check_propagator_vars(vars, D)
        _check_propagator_Δt(Δt, K)
        return new{T, P, D, K}(predictor, Vector{Int}(vars), Vector{Int}(Δt))
    end
end
IndepDataDeltaPropagator(predictor::Predictor{T, P, D, K}, vars::AbstractVector{Int}, Δt::AbstractVector{Int}) where {T, P, D, K} =
    IndepDataDeltaPropagator{T, P, D, K}(predictor, vars, Δt)

"""
    IndepDataValuePropagator{T, P, D, K} <: DataValuePropagator{T, P, D, K}

Propagates data variables forward via independent GPs in value (absolute) mode.
Each GP predicts `yᵢ(t+Δt)` directly for the selected `vars`.
"""
struct IndepDataValuePropagator{T <: AbstractFloat, P, D, K} <: DataValuePropagator{T, P, D, K}
    predictor::Predictor{T, P, D, K}
    vars::Vector{Int}
    Δt::Vector{Int}

    function IndepDataValuePropagator{T, P, D, K}(
            predictor::Predictor{T, P, D, K},
            vars::AbstractVector{Int},
            Δt::AbstractVector{Int},
        ) where {T, P, D, K}
        _check_propagator_vars(vars, D)
        _check_propagator_Δt(Δt, K)
        return new{T, P, D, K}(predictor, Vector{Int}(vars), Vector{Int}(Δt))
    end
end
IndepDataValuePropagator(predictor::Predictor{T, P, D, K}, vars::AbstractVector{Int}, Δt::AbstractVector{Int}) where {T, P, D, K} =
    IndepDataValuePropagator{T, P, D, K}(predictor, vars, Δt)

# Backward-compatible constructor functions (no longer const aliases — now concrete types).
DataDeltaPropagator(predictor::Predictor, vars::AbstractVector{Int}, Δt::AbstractVector{Int}) =
    IndepDataDeltaPropagator(predictor, vars, Δt)
DataValuePropagator(predictor::Predictor, vars::AbstractVector{Int}, Δt::AbstractVector{Int}) =
    IndepDataValuePropagator(predictor, vars, Δt)


## Joint independent data propagator ##

"""
    JointIndepDataPropagator{T, P, D, K}

Pair of independent-GP propagators — one `IndepDataDeltaPropagator`, one
`IndepDataValuePropagator` — sharing the same output `vars` and time lags `Δt`.
"""
struct JointIndepDataPropagator{T <: AbstractFloat, P, D, K} <: AbstractDataPropagator{T, P, D, K}
    delta::IndepDataDeltaPropagator{T, P}
    value::IndepDataValuePropagator{T, P}
    vars::Vector{Int}
    Δt::Vector{Int}

    function JointIndepDataPropagator(
            delta::IndepDataDeltaPropagator{T, P},
            value::IndepDataValuePropagator{T, P},
            vars::AbstractVector{Int},
            Δt::AbstractVector{Int},
        ) where {T, P}
        D = length(vars)
        K = length(Δt)
        vars == sort(union(delta.vars, value.vars)) ||
            throw(ArgumentError("Invalid joint propagator vars."))
        Δt == sort(union(delta.Δt, value.Δt)) ||
            throw(ArgumentError("Invalid joint propagator time lags."))
        return new{T, P, D, K}(delta, value, Vector{Int}(vars), Vector{Int}(Δt))
    end
end
JointIndepDataPropagator(delta::IndepDataDeltaPropagator, value::IndepDataValuePropagator) =
    JointIndepDataPropagator(delta, value, sort(union(delta.vars, value.vars)), sort(union(delta.Δt, value.Δt)))

# Backward-compatible alias.
const JointDataPropagator = JointIndepDataPropagator


## Extended data propagators ##

"""
    IndepExtendedDataDeltaPropagator{T, Pe, Do, K} <: ExtendedDataDeltaPropagator{T, Pe, Do, K}

Typed wrapper around an [`IndepDataDeltaPropagator`](@ref) trained on extended phase input
`vcat(Y_std, Z)` (size `Pe = Di + P`). Signals to `Dynamics(propagator, encoder)`
that [`ExtendedDataDynamics`](@ref) should be built.
"""
struct IndepExtendedDataDeltaPropagator{T <: AbstractFloat, Pe, Do, K} <: ExtendedDataDeltaPropagator{T, Pe, Do, K}
    prop::IndepDataDeltaPropagator{T, Pe, Do, K}
end

"""
    IndepExtendedDataValuePropagator{T, Pe, Do, K} <: ExtendedDataValuePropagator{T, Pe, Do, K}

Value-mode analogue of [`IndepExtendedDataDeltaPropagator`](@ref).
"""
struct IndepExtendedDataValuePropagator{T <: AbstractFloat, Pe, Do, K} <: ExtendedDataValuePropagator{T, Pe, Do, K}
    prop::IndepDataValuePropagator{T, Pe, Do, K}
end

# Convenience constructors that infer the Extended variant from the inner type.
ExtendedDataPropagator(inner::IndepDataDeltaPropagator{T, Pe, Do, K}) where {T, Pe, Do, K} =
    IndepExtendedDataDeltaPropagator{T, Pe, Do, K}(inner)
ExtendedDataPropagator(inner::IndepDataValuePropagator{T, Pe, Do, K}) where {T, Pe, Do, K} =
    IndepExtendedDataValuePropagator{T, Pe, Do, K}(inner)

# Delegate property access to the inner propagator so callers can write `p.vars`, etc.
Base.getproperty(p::IndepExtendedDataDeltaPropagator, s::Symbol) =
    s === :prop ? getfield(p, :prop) : getproperty(getfield(p, :prop), s)
Base.getproperty(p::IndepExtendedDataValuePropagator, s::Symbol) =
    s === :prop ? getfield(p, :prop) : getproperty(getfield(p, :prop), s)


## Joint extended data propagator ##

"""
    JointIndepExtendedDataPropagator{T, Pe, Do, K}

Pair of [`IndepExtendedData{Delta,Value}Propagator`](@ref)s sharing the same
extended phase dimension `Pe = Di + P`.
"""
struct JointIndepExtendedDataPropagator{T <: AbstractFloat, Pe, Do, K} <: AbstractDataPropagator{T, Pe, Do, K}
    delta::IndepExtendedDataDeltaPropagator{T, Pe}
    value::IndepExtendedDataValuePropagator{T, Pe}
    vars::Vector{Int}
    Δt::Vector{Int}

    function JointIndepExtendedDataPropagator(
            delta::IndepExtendedDataDeltaPropagator{T, Pe},
            value::IndepExtendedDataValuePropagator{T, Pe},
            vars::AbstractVector{Int},
            Δt::AbstractVector{Int},
        ) where {T, Pe}
        Do = length(vars)
        K = length(Δt)
        vars == sort(union(delta.vars, value.vars)) ||
            throw(ArgumentError("Invalid joint extended propagator vars."))
        Δt == sort(union(delta.Δt, value.Δt)) ||
            throw(ArgumentError("Invalid joint extended propagator time lags."))
        return new{T, Pe, Do, K}(delta, value, Vector{Int}(vars), Vector{Int}(Δt))
    end
end

JointIndepExtendedDataPropagator(delta, value) =
    JointIndepExtendedDataPropagator(
    delta, value,
    sort(union(delta.vars, value.vars)),
    sort(union(delta.Δt, value.Δt))
)

# Backward-compatible alias.
const JointExtendedDataPropagator = JointIndepExtendedDataPropagator


## Independent phase propagators ##

"""
    IndepPhaseDeltaPropagator{T, P, K} <: PhaseDeltaPropagator{T, P, K}

Propagates phase-space coordinates via independent GPs in delta mode.
"""
struct IndepPhaseDeltaPropagator{T <: AbstractFloat, P, K} <: PhaseDeltaPropagator{T, P, K}
    predictor::Predictor{T, P, P, K}
    Δt::Vector{Int}

    function IndepPhaseDeltaPropagator{T, P, K}(
            predictor::Predictor{T, P, P, K},
            Δt::AbstractVector{Int},
        ) where {T, P, K}
        _check_propagator_Δt(Δt, K)
        return new{T, P, K}(predictor, Vector{Int}(Δt))
    end
end
IndepPhaseDeltaPropagator(predictor::Predictor{T, P, P, K}, Δt::AbstractVector{Int}) where {T, P, K} =
    IndepPhaseDeltaPropagator{T, P, K}(predictor, Δt)

"""
    IndepPhaseValuePropagator{T, P, K} <: PhaseValuePropagator{T, P, K}

Propagates phase-space coordinates via independent GPs in value (absolute) mode.
"""
struct IndepPhaseValuePropagator{T <: AbstractFloat, P, K} <: PhaseValuePropagator{T, P, K}
    predictor::Predictor{T, P, P, K}
    Δt::Vector{Int}

    function IndepPhaseValuePropagator{T, P, K}(
            predictor::Predictor{T, P, P, K},
            Δt::AbstractVector{Int},
        ) where {T, P, K}
        _check_propagator_Δt(Δt, K)
        return new{T, P, K}(predictor, Vector{Int}(Δt))
    end
end
IndepPhaseValuePropagator(predictor::Predictor{T, P, P, K}, Δt::AbstractVector{Int}) where {T, P, K} =
    IndepPhaseValuePropagator{T, P, K}(predictor, Δt)

# Backward-compatible constructor functions.
PhaseDeltaPropagator(predictor::Predictor, Δt::AbstractVector{Int}) =
    IndepPhaseDeltaPropagator(predictor, Δt)
PhaseValuePropagator(predictor::Predictor, Δt::AbstractVector{Int}) =
    IndepPhaseValuePropagator(predictor, Δt)


## Joint independent phase propagator ##

struct JointIndepPhasePropagator{T <: AbstractFloat, P, K} <: AbstractPhasePropagator{T, P, K}
    delta::IndepPhaseDeltaPropagator{T, P}
    value::IndepPhaseValuePropagator{T, P}
    Δt::Vector{Int}

    function JointIndepPhasePropagator(
            delta::IndepPhaseDeltaPropagator{T, P},
            value::IndepPhaseValuePropagator{T, P},
            Δt::AbstractVector{Int},
        ) where {T, P}
        K = length(Δt)
        Δt == sort(union(delta.Δt, value.Δt)) ||
            throw(ArgumentError("Invalid joint propagator time lags."))
        return new{T, P, K}(delta, value, Vector{Int}(Δt))
    end
end
JointIndepPhasePropagator(delta::IndepPhaseDeltaPropagator, value::IndepPhaseValuePropagator) =
    JointIndepPhasePropagator(delta, value, sort(union(delta.Δt, value.Δt)))

# Backward-compatible alias.
const JointPhasePropagator = JointIndepPhasePropagator


## Friendly aliases ##
#
# `DeltaPropagator` / `ValuePropagator` / `JointPropagator` are sugar that
# dispatches on whether `vars` is supplied (data vs phase).

DeltaPropagator(model::Predictor, vars::AbstractVector{Int}, Δt::AbstractVector{Int}) =
    IndepDataDeltaPropagator(model, vars, Δt)
DeltaPropagator(model::Predictor, Δt::AbstractVector{Int}) =
    IndepPhaseDeltaPropagator(model, Δt)

ValuePropagator(model::Predictor, vars::AbstractVector{Int}, Δt::AbstractVector{Int}) =
    IndepDataValuePropagator(model, vars, Δt)
ValuePropagator(model::Predictor, Δt::AbstractVector{Int}) =
    IndepPhaseValuePropagator(model, Δt)

JointPropagator(delta::IndepDataDeltaPropagator, value::IndepDataValuePropagator) =
    JointIndepDataPropagator(delta, value)
JointPropagator(delta::IndepPhaseDeltaPropagator, value::IndepPhaseValuePropagator) =
    JointIndepPhasePropagator(delta, value)


## Validation helpers ##

function _check_propagator_vars(vars::AbstractVector{Int}, D::Int)
    length(vars) == D            || throw(DimensionMismatch("vars must have length $D, got $(length(vars))"))
    length(unique(vars)) == D    || throw(ArgumentError("Repeated variables."))
    issorted(vars)               || throw(ArgumentError("Unordered variables."))
    all(vars .> 0)               || throw(ArgumentError("Invalid variables."))
    return nothing
end

function _check_propagator_Δt(Δt::AbstractVector{Int}, K::Int)
    length(Δt) == K              || throw(DimensionMismatch("Δt must have length $K, got $(length(Δt))"))
    length(unique(Δt)) == K      || throw(ArgumentError("Repeated time lags."))
    issorted(Δt)                 || throw(ArgumentError("Unordered time lags."))
    all(Δt .> 0)                 || throw(ArgumentError("Invalid time lags."))
    return nothing
end


## Size API ##

Base.size(::IndepDataDeltaPropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)
Base.size(::IndepDataValuePropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)
Base.size(::IndepExtendedDataDeltaPropagator{T, Pe, Do, K}) where {T, Pe, Do, K} = (Pe, Do, K)
Base.size(::IndepExtendedDataValuePropagator{T, Pe, Do, K}) where {T, Pe, Do, K} = (Pe, Do, K)
Base.size(::IndepPhaseDeltaPropagator{T, P, K}) where {T, P, K} = (P, P, K)
Base.size(::IndepPhaseValuePropagator{T, P, K}) where {T, P, K} = (P, P, K)
Base.size(::JointIndepDataPropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)
Base.size(::JointIndepExtendedDataPropagator{T, Pe, Do, K}) where {T, Pe, Do, K} = (Pe, Do, K)
Base.size(::JointIndepPhasePropagator{T, P, K}) where {T, P, K} = (P, P, K)
Base.size(p::Propagator, i::Int) = size(p)[i]


## Finite propagators ##
#
# Mirroring the FinitePredictor/BatchFinitePredictor pattern from predictors/:
# calling a propagator with a phase history Z "pins" it and returns a finite type
# on which rand/mean/var/std/mean_and_var/mean_and_std are defined (→ StateSpaceSet).

"""
    FiniteDataPropagator{T, P, D, K, Prop}

An [`AbstractDataPropagator`](@ref) pinned at a specific phase history `zs`
(`P × K`). Created by calling a propagator: `prop(Z)`. Use `rand`, `mean`, `var`,
etc. on the result to get `StateSpaceSet` outputs.
"""
struct FiniteDataPropagator{
        T <: AbstractFloat, P, D, K,
        Prop <: AbstractDataPropagator{T, P, D, K},
    }
    prop::Prop
    zs::Matrix{T}   # P × K; column j is the phase input for lag j

    function FiniteDataPropagator(
            prop::AbstractDataPropagator{T, P, D, K},
            zs::AbstractMatrix{<:Real},
        ) where {T, P, D, K}
        size(zs) == (P, K) || throw(
            DimensionMismatch(
                "zs has size $(size(zs)) but propagator expects (P=$P, K=$K)"
            )
        )
        return new{T, P, D, K, typeof(prop)}(prop, Matrix{T}(zs))
    end
end

"""
    FinitePhasePropagator{T, P, K, Prop}

A [`AbstractPhasePropagator`](@ref) pinned at a specific phase history `zs`
(`P × K`). Created by calling a phase propagator: `prop(Z)`.
"""
struct FinitePhasePropagator{
        T <: AbstractFloat, P, K,
        Prop <: AbstractPhasePropagator{T, P, K},
    }
    prop::Prop
    zs::Matrix{T}   # P × K

    function FinitePhasePropagator(
            prop::AbstractPhasePropagator{T, P, K},
            zs::AbstractMatrix{<:Real},
        ) where {T, P, K}
        size(zs) == (P, K) || throw(
            DimensionMismatch(
                "zs has size $(size(zs)) but phase propagator expects (P=$P, K=$K)"
            )
        )
        return new{T, P, K, typeof(prop)}(prop, Matrix{T}(zs))
    end
end

Base.eltype(::FiniteDataPropagator{T}) where {T} = T
Base.eltype(::FinitePhasePropagator{T}) where {T} = T
Base.size(::FiniteDataPropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)
Base.size(::FinitePhasePropagator{T, P, K}) where {T, P, K} = (P, P, K)
Base.size(fp::Union{FiniteDataPropagator, FinitePhasePropagator}, i::Int) = size(fp)[i]

MultivariateStats.indim(::FiniteDataPropagator{T, P}) where {T, P} = P
MultivariateStats.outdim(::FiniteDataPropagator{T, P, D}) where {T, P, D} = D
MultivariateStats.indim(::FinitePhasePropagator{T, P}) where {T, P} = P
MultivariateStats.outdim(::FinitePhasePropagator{T, P}) where {T, P} = P


## Callable: propagator → finite type ##

"""
    (prop::AbstractDataPropagator)(Z) -> FiniteDataPropagator

Pin `prop` at a phase history `Z` (`P × K`). `Z` is accepted as any `_Input`:
`StateSpaceSet`, `ColVecs`, `RowVecs`, `AbstractVector{<:AbstractVector}`, or a
raw `AbstractMatrix` (dims × K, with an ambiguity warning).

A single phase vector `z` (length `P`) is broadcast to all `K` lag columns.
"""
function (prop::AbstractDataPropagator{T, P, D, K})(Z::_Input) where {T, P, D, K}
    Z_mat = _to_colmajor(Z)
    size(Z_mat, 1) == P || throw(
        DimensionMismatch(
            "Z is $(size(Z_mat, 1))-dimensional but propagator expects P = $P"
        )
    )
    size(Z_mat, 2) == K || throw(
        DimensionMismatch(
            "Z has $(size(Z_mat, 2)) columns but propagator has K = $K lags"
        )
    )
    return FiniteDataPropagator(prop, Z_mat)
end

function (prop::AbstractDataPropagator{T, P, D, K})(z::AbstractVector{<:Real}) where {T, P, D, K}
    length(z) == P || throw(
        DimensionMismatch(
            "z has length $(length(z)) but propagator expects P = $P"
        )
    )
    return FiniteDataPropagator(prop, repeat(convert(Vector{T}, z), 1, K))
end

"""
    (prop::AbstractPhasePropagator)(Z) -> FinitePhasePropagator

Pin `prop` at a phase history `Z` (`P × K`). Same accepted forms as the data
propagator callable. A single phase vector `z` is broadcast to all `K` lags.
"""
function (prop::AbstractPhasePropagator{T, P, K})(Z::_Input) where {T, P, K}
    Z_mat = _to_colmajor(Z)
    size(Z_mat, 1) == P || throw(
        DimensionMismatch(
            "Z is $(size(Z_mat, 1))-dimensional but phase propagator expects P = $P"
        )
    )
    size(Z_mat, 2) == K || throw(
        DimensionMismatch(
            "Z has $(size(Z_mat, 2)) columns but phase propagator has K = $K lags"
        )
    )
    return FinitePhasePropagator(prop, Z_mat)
end

function (prop::AbstractPhasePropagator{T, P, K})(z::AbstractVector{<:Real}) where {T, P, K}
    length(z) == P || throw(
        DimensionMismatch(
            "z has length $(length(z)) but phase propagator expects P = $P"
        )
    )
    return FinitePhasePropagator(prop, repeat(convert(Vector{T}, z), 1, K))
end


## PCA propagator internal helpers ##

struct JointPCA{Val, Del}
    value::Val
    delta::Del
end

struct JointIndep{Val, Del}
    value::Val
    delta::Del
end


## PCA data propagators ##

"""
    PCADataDeltaPropagator{T, P, D, K, SinglePCA, SingleIndep} <: DataDeltaPropagator{T, P, D, K}

Data propagator in delta mode that predicts `vars_pca` jointly via PCA in PC-score
space. `pca` (a `SinglePCA <: IndepDataValuePropagator`) is the inner GP predicting
absolute PC scores; `indep` handles `vars_indep` independently.
"""
struct PCADataDeltaPropagator{
        T <: AbstractFloat, P, D, K,
        SinglePCA <: IndepDataValuePropagator{T, P},
        SingleIndep,
    } <: DataDeltaPropagator{T, P, D, K}
    std_target::ZScoreTransform{T, Vector{T}}
    W_full::Matrix{T}
    λ_res::Vector{T}
    pca::SinglePCA
    indep::SingleIndep
    vars_pca::Vector{Int}
    vars_indep::Vector{Int}
    vars::Vector{Int}
    Δt::Vector{Int}
end

"""
    PCADataValuePropagator{T, P, D, K, SinglePCA, SingleIndep} <: DataValuePropagator{T, P, D, K}

Value-mode analogue of [`PCADataDeltaPropagator`](@ref).
"""
struct PCADataValuePropagator{
        T <: AbstractFloat, P, D, K,
        SinglePCA <: IndepDataValuePropagator{T, P},
        SingleIndep,
    } <: DataValuePropagator{T, P, D, K}
    std_target::ZScoreTransform{T, Vector{T}}
    W_full::Matrix{T}
    λ_res::Vector{T}
    pca::SinglePCA
    indep::SingleIndep
    vars_pca::Vector{Int}
    vars_indep::Vector{Int}
    vars::Vector{Int}
    Δt::Vector{Int}
end

# Shared inner constructor logic for both PCAData propagators.
function _make_pca_data_prop(
        ::Type{PropT},
        std_target::ZScoreTransform{T, Vector{T}},
        W_full::Matrix{T},
        λ_res::Vector{T},
        pca::SinglePCA,
        indep::SingleIndep,
        vars_pca::AbstractVector{Int},
        vars_indep::AbstractVector{Int},
        Δt::AbstractVector{Int},
    ) where {T, PropT, SinglePCA <: IndepDataValuePropagator{T}, SingleIndep}
    P, _, K = size(pca)
    vars = sort(union(collect(Int, vars_pca), collect(Int, vars_indep)))
    D = length(vars)
    _check_propagator_Δt(Δt, K)
    return PropT{T, P, D, K, SinglePCA, SingleIndep}(
        std_target, W_full, λ_res, pca, indep,
        Vector{Int}(vars_pca), Vector{Int}(vars_indep), vars, Vector{Int}(Δt),
    )
end

PCADataDeltaPropagator(std_target, W_full, λ_res, pca, indep, vars_pca, vars_indep, Δt) =
    _make_pca_data_prop(PCADataDeltaPropagator, std_target, W_full, λ_res, pca, indep, vars_pca, vars_indep, Δt)

PCADataValuePropagator(std_target, W_full, λ_res, pca, indep, vars_pca, vars_indep, Δt) =
    _make_pca_data_prop(PCADataValuePropagator, std_target, W_full, λ_res, pca, indep, vars_pca, vars_indep, Δt)

Base.size(::PCADataDeltaPropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)
Base.size(::PCADataValuePropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)


## Joint PCA data propagator ##

"""
    JointPCADataPropagator{T, P, D, K, ValProp, DelProp, Indep}

Combines a [`PCADataValuePropagator`](@ref) and a [`PCADataDeltaPropagator`](@ref)
for `vars_pca` under a `JointPCA` container. `indep` is `Nothing` when there are
no independent variables, or a `JointIndep{IV,ID}` pair otherwise. Access the
sub-propagators via `prop.pca.value`, `prop.pca.delta`, `prop.indep.value`, `prop.indep.delta`.
"""
struct JointPCADataPropagator{
        T <: AbstractFloat, P, D, K,
        ValProp <: PCADataValuePropagator{T, P},
        DelProp <: PCADataDeltaPropagator{T, P},
        Indep,
    } <: AbstractDataPropagator{T, P, D, K}
    pca::JointPCA{ValProp, DelProp}
    indep::Indep    # Nothing  or  JointIndep{IndepDataValueProp, IndepDataDeltaProp}
    vars_pca::Vector{Int}
    vars_indep::Vector{Int}
    vars::Vector{Int}
    Δt::Vector{Int}

    function JointPCADataPropagator(
            val_prop::ValProp,
            del_prop::DelProp,
            indep::Indep,
            vars_pca::AbstractVector{Int},
            vars_indep::AbstractVector{Int},
        ) where {T, P, ValProp <: PCADataValuePropagator{T, P}, DelProp <: PCADataDeltaPropagator{T, P}, Indep}
        vars = sort(union(collect(Int, vars_pca), collect(Int, vars_indep)))
        D = length(vars)
        Δt = sort(union(val_prop.Δt, del_prop.Δt))
        K = length(Δt)
        return new{T, P, D, K, ValProp, DelProp, Indep}(
            JointPCA(val_prop, del_prop), indep,
            Vector{Int}(vars_pca), Vector{Int}(vars_indep), vars, Vector{Int}(Δt),
        )
    end
end

Base.size(p::JointPCADataPropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)


## PCA phase propagators ##

"""
    PCADeltaPhasePropagator{T, P, K, SinglePCA} <: PhaseDeltaPropagator{T, P, K}

Phase propagator in delta mode that jointly models all `P` phase dimensions via PCA.
`pca` is an [`IndepDataValuePropagator`](@ref) in PC-score space.
"""
struct PCADeltaPhasePropagator{
        T <: AbstractFloat, P, K,
        SinglePCA <: IndepDataValuePropagator{T, P},
    } <: PhaseDeltaPropagator{T, P, K}
    std_target::ZScoreTransform{T, Vector{T}}
    W_full::Matrix{T}
    λ_res::Vector{T}
    pca::SinglePCA
    Δt::Vector{Int}
end

"""
    PCAValuePhasePropagator{T, P, K, SinglePCA} <: PhaseValuePropagator{T, P, K}

Value-mode analogue of [`PCADeltaPhasePropagator`](@ref).
"""
struct PCAValuePhasePropagator{
        T <: AbstractFloat, P, K,
        SinglePCA <: IndepDataValuePropagator{T, P},
    } <: PhaseValuePropagator{T, P, K}
    std_target::ZScoreTransform{T, Vector{T}}
    W_full::Matrix{T}
    λ_res::Vector{T}
    pca::SinglePCA
    Δt::Vector{Int}
end

function _make_pca_phase_prop(
        ::Type{PropT},
        std_target::ZScoreTransform{T, Vector{T}},
        W_full::Matrix{T},
        λ_res::Vector{T},
        pca::SinglePCA,
        Δt::AbstractVector{Int},
    ) where {T, PropT, SinglePCA <: IndepDataValuePropagator{T}}
    P = size(pca)[1]
    K = length(Δt)
    _check_propagator_Δt(Δt, K)
    return PropT{T, P, K, SinglePCA}(std_target, W_full, λ_res, pca, Vector{Int}(Δt))
end

PCADeltaPhasePropagator(std_target, W_full, λ_res, pca, Δt) =
    _make_pca_phase_prop(PCADeltaPhasePropagator, std_target, W_full, λ_res, pca, Δt)

PCAValuePhasePropagator(std_target, W_full, λ_res, pca, Δt) =
    _make_pca_phase_prop(PCAValuePhasePropagator, std_target, W_full, λ_res, pca, Δt)

Base.size(::PCADeltaPhasePropagator{T, P, K}) where {T, P, K} = (P, P, K)
Base.size(::PCAValuePhasePropagator{T, P, K}) where {T, P, K} = (P, P, K)


## Joint PCA phase propagator ##

struct JointPCAPhasePropagator{
        T <: AbstractFloat, P, K,
        ValProp <: PCAValuePhasePropagator{T, P},
        DelProp <: PCADeltaPhasePropagator{T, P},
    } <: AbstractPhasePropagator{T, P, K}
    pca::JointPCA{ValProp, DelProp}
    Δt::Vector{Int}

    function JointPCAPhasePropagator(val_prop::ValProp, del_prop::DelProp) where {
            T, P,
            ValProp <: PCAValuePhasePropagator{T, P},
            DelProp <: PCADeltaPhasePropagator{T, P},
        }
        Δt = sort(union(val_prop.Δt, del_prop.Δt))
        K = length(Δt)
        return new{T, P, K, ValProp, DelProp}(JointPCA(val_prop, del_prop), Vector{Int}(Δt))
    end
end

Base.size(::JointPCAPhasePropagator{T, P, K}) where {T, P, K} = (P, P, K)


