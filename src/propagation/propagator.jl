## PropMode ##

"""
    PropMode

Singleton-trait supertype for the *rollout rule* of a [`Propagator`](@ref).
Concrete subtypes:

- [`DeltaMode`](@ref): `x' = x + f(x)` — the propagator GPs model increments.
- [`ValueMode`](@ref): `x' = f(x)`     — the propagator GPs model raw values.

Used as a phantom type parameter on `DataPropagator` / `PhasePropagator` to
collapse the formerly-duplicated `*Delta*` / `*Value*` structs into one
generic struct per family. Specialization on `M::PropMode` happens via Julia
multiple dispatch in [`propagate`](@ref).
"""
abstract type PropMode end
struct DeltaMode <: PropMode end
struct ValueMode <: PropMode end


## Propagator ##

abstract type Propagator{T <: AbstractFloat, P, K} end

"""
    AbstractDataPropagator{T, P, D, K} <: Propagator{T, P, K}

Common supertype for both [`DataPropagator`](@ref) (single-mode) and
[`JointDataPropagator`](@ref) (delta + value mixture). `Dynamics` types accept
this abstract type as their `propagator` field so either flavour works.
"""
abstract type AbstractDataPropagator{T <: AbstractFloat, P, D, K} <: Propagator{T, P, K} end

"""
    AbstractPhasePropagator{T, P, K} <: Propagator{T, P, K}

Phase-side analogue of [`AbstractDataPropagator`](@ref).
"""
abstract type AbstractPhasePropagator{T <: AbstractFloat, P, K} <: Propagator{T, P, K} end


## Data propagator ##

"""
    DataPropagator{T, M<:PropMode, P, D, K}

Propagates data variables forward in time. Holds a `Predictor` of shape `(D × K)`
(one GP per (output var, time lag)), plus the `vars` it predicts and the time
lags `Δt` they correspond to. `M` is the rollout mode (`DeltaMode` ⇒ delta-style,
`ValueMode` ⇒ value-style).
"""
struct DataPropagator{T <: AbstractFloat, M <: PropMode, P, D, K} <: AbstractDataPropagator{T, P, D, K}
    predictor::Predictor{T, P, D, K}
    vars::Vector{Int}
    Δt::Vector{Int}

    function DataPropagator{T, M, P, D, K}(
            predictor::Predictor{T, P, D, K},
            vars::AbstractVector{Int},
            Δt::AbstractVector{Int},
        ) where {T, M <: PropMode, P, D, K}
        _check_propagator_vars(vars, D)
        _check_propagator_Δt(Δt, K)
        return new{T, M, P, D, K}(predictor, Vector{Int}(vars), Vector{Int}(Δt))
    end
end
"""
    DataPropagator(::Type{M<:PropMode}, predictor, vars, Δt) -> DataPropagator{T, M, P, D, K}

Outer constructor that takes the mode `M` as a positional first argument rather
than as a parametric prefix. This avoids the type-parameter ordering issue:
`DataPropagator{DeltaMode}(…)` would try to set the leading `T<:AbstractFloat`
parameter to `DeltaMode`.
"""
function DataPropagator(
        ::Type{M}, predictor::Predictor{T, P, D, K},
        vars::AbstractVector{Int},
        Δt::AbstractVector{Int}
    ) where {M <: PropMode, T, P, D, K}
    return DataPropagator{T, M, P, D, K}(predictor, vars, Δt)
end

# User-facing aliases — preserved verbatim from the pre-dedup API.
const DataDeltaPropagator{T, P, D, K} = DataPropagator{T, DeltaMode, P, D, K}
const DataValuePropagator{T, P, D, K} = DataPropagator{T, ValueMode, P, D, K}

# Constructor forms callers expect: `DataDeltaPropagator(predictor, vars, Δt)` etc.
DataDeltaPropagator(predictor::Predictor, vars::AbstractVector{Int}, Δt::AbstractVector{Int}) =
    DataPropagator(DeltaMode, predictor, vars, Δt)
DataValuePropagator(predictor::Predictor, vars::AbstractVector{Int}, Δt::AbstractVector{Int}) =
    DataPropagator(ValueMode, predictor, vars, Δt)


## Joint data propagator ##

"""
    JointDataPropagator{T, P, D, K}

Pair of `DataPropagator`s — one in `DeltaMode`, one in `ValueMode` — sharing the
same output `vars` and time lags `Δt`. Used when the user wants to combine the
two rollout styles at each step.
"""
struct JointDataPropagator{T <: AbstractFloat, P, D, K} <: AbstractDataPropagator{T, P, D, K}
    delta::DataPropagator{T, DeltaMode, P}
    value::DataPropagator{T, ValueMode, P}
    vars::Vector{Int}
    Δt::Vector{Int}

    function JointDataPropagator(
            delta::DataPropagator{T, DeltaMode, P},
            value::DataPropagator{T, ValueMode, P},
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
JointDataPropagator(delta::DataDeltaPropagator, value::DataValuePropagator) =
    JointDataPropagator(delta, value, sort(union(delta.vars, value.vars)), sort(union(delta.Δt, value.Δt)))


## Extended data propagator ##

"""
    ExtendedDataPropagator{T, M<:PropMode, Pe, Do, K}

Typed wrapper around a [`DataPropagator`](@ref) trained on extended phase input
`vcat(Y_std, Z)` (size `Pe = Di + P`). The wrapper signals to
`Dynamics(propagator, encoder)` that [`ExtendedDataDynamics`](@ref) should be
built rather than [`DataDynamics`](@ref).
"""
struct ExtendedDataPropagator{T <: AbstractFloat, M <: PropMode, Pe, Do, K} <: AbstractDataPropagator{T, Pe, Do, K}
    inner::DataPropagator{T, M, Pe, Do, K}
end

ExtendedDataPropagator(inner::DataPropagator{T, M, Pe, Do, K}) where {T, M <: PropMode, Pe, Do, K} =
    ExtendedDataPropagator{T, M, Pe, Do, K}(inner)

const ExtendedDataDeltaPropagator{T, Pe, Do, K} = ExtendedDataPropagator{T, DeltaMode, Pe, Do, K}
const ExtendedDataValuePropagator{T, Pe, Do, K} = ExtendedDataPropagator{T, ValueMode, Pe, Do, K}

Base.getproperty(p::ExtendedDataPropagator, s::Symbol) =
    s === :inner ? getfield(p, :inner) : getproperty(getfield(p, :inner), s)


## Joint extended data propagator ##

"""
    JointExtendedDataPropagator{T, Pe, Do, K}

Pair of [`ExtendedDataPropagator`](@ref)s — one in `DeltaMode`, one in
`ValueMode` — sharing the same extended phase input dimension `Pe = Di + P`.
Used when joint delta+value rollout is desired in the extended phase space.
Build via `Propagator(emb, Y; prop_mode=:joint, extend_phase=true)`.
"""
struct JointExtendedDataPropagator{T <: AbstractFloat, Pe, Do, K} <: AbstractDataPropagator{T, Pe, Do, K}
    delta::ExtendedDataPropagator{T, DeltaMode, Pe}
    value::ExtendedDataPropagator{T, ValueMode, Pe}
    vars::Vector{Int}
    Δt::Vector{Int}

    function JointExtendedDataPropagator(
            delta::ExtendedDataPropagator{T, DeltaMode, Pe},
            value::ExtendedDataPropagator{T, ValueMode, Pe},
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

JointExtendedDataPropagator(delta, value) =
    JointExtendedDataPropagator(
    delta, value,
    sort(union(delta.vars, value.vars)),
    sort(union(delta.Δt, value.Δt))
)


## Phase propagator ##

"""
    PhasePropagator{T, M<:PropMode, P, K}

Propagates phase-space coordinates. Predicts all `P` phase dimensions at each of
`K` past time lags. `M` is the rollout mode.
"""
struct PhasePropagator{T <: AbstractFloat, M <: PropMode, P, K} <: AbstractPhasePropagator{T, P, K}
    predictor::Predictor{T, P, P, K}
    Δt::Vector{Int}

    function PhasePropagator{T, M, P, K}(
            predictor::Predictor{T, P, P, K},
            Δt::AbstractVector{Int},
        ) where {T, M <: PropMode, P, K}
        _check_propagator_Δt(Δt, K)
        return new{T, M, P, K}(predictor, Vector{Int}(Δt))
    end
end
function PhasePropagator(
        ::Type{M}, predictor::Predictor{T, P, P, K},
        Δt::AbstractVector{Int}
    ) where {M <: PropMode, T, P, K}
    return PhasePropagator{T, M, P, K}(predictor, Δt)
end

const PhaseDeltaPropagator{T, P, K} = PhasePropagator{T, DeltaMode, P, K}
const PhaseValuePropagator{T, P, K} = PhasePropagator{T, ValueMode, P, K}

PhaseDeltaPropagator(predictor::Predictor, Δt::AbstractVector{Int}) =
    PhasePropagator(DeltaMode, predictor, Δt)
PhaseValuePropagator(predictor::Predictor, Δt::AbstractVector{Int}) =
    PhasePropagator(ValueMode, predictor, Δt)


## Joint phase propagator ##

struct JointPhasePropagator{T <: AbstractFloat, P, K} <: AbstractPhasePropagator{T, P, K}
    delta::PhasePropagator{T, DeltaMode, P}
    value::PhasePropagator{T, ValueMode, P}
    Δt::Vector{Int}

    function JointPhasePropagator(
            delta::PhasePropagator{T, DeltaMode, P},
            value::PhasePropagator{T, ValueMode, P},
            Δt::AbstractVector{Int},
        ) where {T, P}
        K = length(Δt)
        Δt == sort(union(delta.Δt, value.Δt)) ||
            throw(ArgumentError("Invalid joint propagator time lags."))
        return new{T, P, K}(delta, value, Vector{Int}(Δt))
    end
end
JointPhasePropagator(delta::PhaseDeltaPropagator, value::PhaseValuePropagator) =
    JointPhasePropagator(delta, value, sort(union(delta.Δt, value.Δt)))


## Friendly aliases ##
#
# `DeltaPropagator` / `ValuePropagator` / `JointPropagator` are sugar that
# dispatches on whether `vars` is supplied (data vs phase).

DeltaPropagator(model::Predictor, vars::AbstractVector{Int}, Δt::AbstractVector{Int}) =
    DataDeltaPropagator(model, vars, Δt)
DeltaPropagator(model::Predictor, Δt::AbstractVector{Int}) =
    PhaseDeltaPropagator(model, Δt)

ValuePropagator(model::Predictor, vars::AbstractVector{Int}, Δt::AbstractVector{Int}) =
    DataValuePropagator(model, vars, Δt)
ValuePropagator(model::Predictor, Δt::AbstractVector{Int}) =
    PhaseValuePropagator(model, Δt)

JointPropagator(delta::DataDeltaPropagator, value::DataValuePropagator) =
    JointDataPropagator(delta, value)
JointPropagator(delta::PhaseDeltaPropagator, value::PhaseValuePropagator) =
    JointPhasePropagator(delta, value)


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

Base.size(::DataPropagator{T, M, P, D, K}) where {T, M, P, D, K} = (P, D, K)
Base.size(::ExtendedDataPropagator{T, M, Pe, Do, K}) where {T, M, Pe, Do, K} = (Pe, Do, K)
Base.size(::PhasePropagator{T, M, P, K}) where {T, M, P, K} = (P, P, K)
Base.size(::JointDataPropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)
Base.size(::JointExtendedDataPropagator{T, Pe, Do, K}) where {T, Pe, Do, K} = (Pe, Do, K)
Base.size(::JointPhasePropagator{T, P, K}) where {T, P, K} = (P, P, K)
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


## PCA data propagator ##

"""
    PCAPropagator{T, M<:PropMode, P, D, K, InnerPCA, InnerIndep}

Data propagator that predicts `vars_pca` jointly via PCA in PC-score space,
preserving empirical inter-variable correlations in `rand` samples. Variables in
`vars_indep` are predicted independently by a standard `DataPropagator`. `M` is
the outer rollout mode (`DeltaMode`/`ValueMode`); `inner_pca` is always a
`DataValuePropagator` in PC-score space.
"""
struct PCAPropagator{
        T <: AbstractFloat, M <: PropMode, P, D, K,
        InnerPCA <: DataValuePropagator{T, P},
        InnerIndep,
    } <: AbstractDataPropagator{T, P, D, K}
    std_target::ZScoreTransform{T, Vector{T}}   # ZScore for Y_p (value) or ΔY_p (delta)
    W_full::Matrix{T}               # Dpca × Dpca orthogonal loading matrix
    λ_res::Vector{T}                # eigenvalues λ_r for r > R (empty when pratio=1)
    inner_pca::InnerPCA             # DataValuePropagator{T,P,R,K} in PC space
    inner_indep::InnerIndep         # DataPropagator for vars_indep, or Nothing
    vars_pca::Vector{Int}           # variable indices jointly modelled via PCA
    vars_indep::Vector{Int}         # variable indices predicted independently
    vars::Vector{Int}               # sorted union of vars_pca and vars_indep
    Δt::Vector{Int}
end

function PCAPropagator(
        ::Type{M},
        std_target::ZScoreTransform{T, Vector{T}},
        W_full::Matrix{T},
        λ_res::Vector{T},
        inner_pca::InnerPCA,
        inner_indep::InnerIndep,
        vars_pca::AbstractVector{Int},
        vars_indep::AbstractVector{Int},
        Δt::AbstractVector{Int},
    ) where {T, M <: PropMode, InnerPCA <: DataValuePropagator{T}, InnerIndep}
    P, _, K = size(inner_pca)
    vars = sort(union(collect(Int, vars_pca), collect(Int, vars_indep)))
    D = length(vars)
    _check_propagator_Δt(Δt, K)
    return PCAPropagator{T, M, P, D, K, InnerPCA, InnerIndep}(
        std_target, W_full, λ_res, inner_pca, inner_indep,
        Vector{Int}(vars_pca), Vector{Int}(vars_indep), vars, Vector{Int}(Δt),
    )
end

const PCADeltaPropagator{T, P, D, K, I1, I2} = PCAPropagator{T, DeltaMode, P, D, K, I1, I2}
const PCAValuePropagator{T, P, D, K, I1, I2} = PCAPropagator{T, ValueMode, P, D, K, I1, I2}

Base.size(::PCAPropagator{T, M, P, D, K}) where {T, M, P, D, K} = (P, D, K)


## Joint PCA data propagator ##

"""
    JointPCAPropagator{T, P, D, K, ValProp, DelProp, InnerIndep}

Combines a `PCAValuePropagator` (Y-PCA) and a `PCADeltaPropagator` (ΔY-PCA)
for `vars_pca`. Their per-lag Gaussian predictions are pooled in original y space
per variable, matching the pattern of [`JointDataPropagator`](@ref).
"""
struct JointPCAPropagator{
        T <: AbstractFloat, P, D, K,
        ValProp <: PCAValuePropagator{T, P},
        DelProp <: PCADeltaPropagator{T, P},
        InnerIndep,
    } <: AbstractDataPropagator{T, P, D, K}
    val_prop::ValProp
    del_prop::DelProp
    inner_indep::InnerIndep     # JointDataPropagator for vars_indep, or Nothing
    vars_pca::Vector{Int}
    vars_indep::Vector{Int}
    vars::Vector{Int}
    Δt::Vector{Int}

    function JointPCAPropagator(
            val_prop::ValProp,
            del_prop::DelProp,
            inner_indep::InnerIndep,
            vars_pca::AbstractVector{Int},
            vars_indep::AbstractVector{Int},
        ) where {T, P, ValProp <: PCAValuePropagator{T, P}, DelProp <: PCADeltaPropagator{T, P}, InnerIndep}
        vars = sort(union(collect(Int, vars_pca), collect(Int, vars_indep)))
        D = length(vars)
        Δt = sort(union(val_prop.Δt, del_prop.Δt))
        K = length(Δt)
        return new{T, P, D, K, ValProp, DelProp, InnerIndep}(
            val_prop, del_prop, inner_indep,
            Vector{Int}(vars_pca), Vector{Int}(vars_indep), vars, Vector{Int}(Δt),
        )
    end
end

Base.size(p::JointPCAPropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)


## PCA phase propagator ##

"""
    PCAPhasePropagator{T, M<:PropMode, P, K, Inner}

Phase propagator that jointly models all `P` phase dimensions via PCA, analogous
to [`PCAPropagator`](@ref) for data variables. `inner` is a
`DataValuePropagator` in PC-score space.
"""
struct PCAPhasePropagator{
        T <: AbstractFloat, M <: PropMode, P, K,
        Inner <: DataValuePropagator{T, P},
    } <: AbstractPhasePropagator{T, P, K}
    std_target::ZScoreTransform{T, Vector{T}}   # ZScore for Z (value) or ΔZ (delta)
    W_full::Matrix{T}           # P × P orthogonal loading matrix
    λ_res::Vector{T}
    inner::Inner                # DataValuePropagator{T,P,R,K} in PC space
    Δt::Vector{Int}
end

function PCAPhasePropagator(
        ::Type{M},
        std_target::ZScoreTransform{T, Vector{T}},
        W_full::Matrix{T},
        λ_res::Vector{T},
        inner::Inner,
        Δt::AbstractVector{Int},
    ) where {T, M <: PropMode, Inner <: DataValuePropagator{T}}
    P = size(inner)[1]
    K = length(Δt)
    _check_propagator_Δt(Δt, K)
    return PCAPhasePropagator{T, M, P, K, Inner}(
        std_target, W_full, λ_res, inner, Vector{Int}(Δt),
    )
end

const PCADeltaPhasePropagator{T, P, K, Inner} = PCAPhasePropagator{T, DeltaMode, P, K, Inner}
const PCAValuePhasePropagator{T, P, K, Inner} = PCAPhasePropagator{T, ValueMode, P, K, Inner}

Base.size(::PCAPhasePropagator{T, M, P, K}) where {T, M, P, K} = (P, P, K)


## Joint PCA phase propagator ##

struct JointPCAPhasePropagator{
        T <: AbstractFloat, P, K,
        ValProp <: PCAValuePhasePropagator{T, P},
        DelProp <: PCADeltaPhasePropagator{T, P},
    } <: AbstractPhasePropagator{T, P, K}
    val_prop::ValProp
    del_prop::DelProp
    Δt::Vector{Int}

    function JointPCAPhasePropagator(val_prop::ValProp, del_prop::DelProp) where {
            T, P,
            ValProp <: PCAValuePhasePropagator{T, P},
            DelProp <: PCADeltaPhasePropagator{T, P},
        }
        Δt = sort(union(val_prop.Δt, del_prop.Δt))
        K = length(Δt)
        return new{T, P, K, ValProp, DelProp}(val_prop, del_prop, Vector{Int}(Δt))
    end
end

Base.size(::JointPCAPhasePropagator{T, P, K}) where {T, P, K} = (P, P, K)
