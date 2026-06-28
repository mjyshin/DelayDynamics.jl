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
    IndepDataDeltaPropagator{T, P, D, K, G} <: DataDeltaPropagator{T, P, D, K}

Propagates `D` data variables forward via `K` independent MIMO GPs in delta
(increment) mode. Each GP predicts `yᵢ(t+Δtₖ) − yᵢ(t)` for the selected `vars`.
`gps[k]` is a `MIMOGaussianProcess{T,P,D}` for lag `Δt[k]`.
"""
struct IndepDataDeltaPropagator{
        T <: AbstractFloat, P, D, K,
        G <: GaussianProcess{T},
    } <: DataDeltaPropagator{T, P, D, K}
    gps::Vector{G}
    vars::Vector{Int}
    Δt::Vector{Int}

    function IndepDataDeltaPropagator{T, P, D, K, G}(
            gps::Vector{G}, vars::AbstractVector{Int}, Δt::AbstractVector{Int},
        ) where {T, P, D, K, G}
        _check_propagator_vars(vars, D)
        _check_propagator_Δt(Δt, K)
        length(gps) == K ||
            throw(DimensionMismatch("Expected $K GPs, got $(length(gps))"))
        return new{T, P, D, K, G}(gps, Vector{Int}(vars), Vector{Int}(Δt))
    end
end
# MIMO outer constructor (D from type param)
function IndepDataDeltaPropagator(
        gps::Vector{G}, vars::AbstractVector{Int}, Δt::AbstractVector{Int},
    ) where {G <: MIMOGaussianProcess}
    g = first(gps); T = eltype(g); P = indim(g); D = outdim(g); K = length(gps)
    IndepDataDeltaPropagator{T, P, D, K, G}(gps, vars, Δt)
end
# MISO outer constructor (D=1 fixed)
function IndepDataDeltaPropagator(
        gps::Vector{G}, vars::AbstractVector{Int}, Δt::AbstractVector{Int},
    ) where {G <: MISOGaussianProcess}
    g = first(gps); T = eltype(g); P = indim(g); K = length(gps)
    IndepDataDeltaPropagator{T, P, 1, K, G}(gps, vars, Δt)
end


"""
    IndepDataValuePropagator{T, P, D, K, G} <: DataValuePropagator{T, P, D, K}

Propagates `D` data variables forward via `K` independent MIMO GPs in value
(absolute) mode. Each GP predicts `yᵢ(t+Δtₖ)` directly for the selected `vars`.
"""
struct IndepDataValuePropagator{
        T <: AbstractFloat, P, D, K,
        G <: GaussianProcess{T},
    } <: DataValuePropagator{T, P, D, K}
    gps::Vector{G}
    vars::Vector{Int}
    Δt::Vector{Int}

    function IndepDataValuePropagator{T, P, D, K, G}(
            gps::Vector{G}, vars::AbstractVector{Int}, Δt::AbstractVector{Int},
        ) where {T, P, D, K, G}
        _check_propagator_vars(vars, D)
        _check_propagator_Δt(Δt, K)
        length(gps) == K ||
            throw(DimensionMismatch("Expected $K GPs, got $(length(gps))"))
        return new{T, P, D, K, G}(gps, Vector{Int}(vars), Vector{Int}(Δt))
    end
end
function IndepDataValuePropagator(
        gps::Vector{G}, vars::AbstractVector{Int}, Δt::AbstractVector{Int},
    ) where {G <: MIMOGaussianProcess}
    g = first(gps); T = eltype(g); P = indim(g); D = outdim(g); K = length(gps)
    IndepDataValuePropagator{T, P, D, K, G}(gps, vars, Δt)
end
function IndepDataValuePropagator(
        gps::Vector{G}, vars::AbstractVector{Int}, Δt::AbstractVector{Int},
    ) where {G <: MISOGaussianProcess}
    g = first(gps); T = eltype(g); P = indim(g); K = length(gps)
    IndepDataValuePropagator{T, P, 1, K, G}(gps, vars, Δt)
end

# Backward-compatible constructor shims (name changes only).
DataDeltaPropagator(gps, vars, Δt) = IndepDataDeltaPropagator(gps, vars, Δt)
DataValuePropagator(gps, vars, Δt) = IndepDataValuePropagator(gps, vars, Δt)


## Joint independent data propagator ##

"""
    JointIndepDataPropagator{T, P, D, K}

Pair of `IndepDataDeltaPropagator` + `IndepDataValuePropagator` sharing the
same output `vars` and time lags `Δt`.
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
    JointIndepDataPropagator(
        delta, value,
        sort(union(delta.vars, value.vars)),
        sort(union(delta.Δt, value.Δt)),
    )

const JointDataPropagator = JointIndepDataPropagator


## Extended data propagators ##

"""
    IndepExtendedDataDeltaPropagator{T, Pe, Do, K}

Typed wrapper around an [`IndepDataDeltaPropagator`](@ref) trained on extended
phase input `vcat(Y_std, Z)` (size `Pe = Di + P`).
"""
struct IndepExtendedDataDeltaPropagator{T <: AbstractFloat, Pe, Do, K} <: ExtendedDataDeltaPropagator{T, Pe, Do, K}
    prop::IndepDataDeltaPropagator{T, Pe, Do, K}
end

"""
    IndepExtendedDataValuePropagator{T, Pe, Do, K}

Value-mode analogue of [`IndepExtendedDataDeltaPropagator`](@ref).
"""
struct IndepExtendedDataValuePropagator{T <: AbstractFloat, Pe, Do, K} <: ExtendedDataValuePropagator{T, Pe, Do, K}
    prop::IndepDataValuePropagator{T, Pe, Do, K}
end

ExtendedDataPropagator(inner::IndepDataDeltaPropagator{T, Pe, Do, K}) where {T, Pe, Do, K} =
    IndepExtendedDataDeltaPropagator{T, Pe, Do, K}(inner)
ExtendedDataPropagator(inner::IndepDataValuePropagator{T, Pe, Do, K}) where {T, Pe, Do, K} =
    IndepExtendedDataValuePropagator{T, Pe, Do, K}(inner)

Base.getproperty(p::IndepExtendedDataDeltaPropagator, s::Symbol) =
    s === :prop ? getfield(p, :prop) : getproperty(getfield(p, :prop), s)
Base.getproperty(p::IndepExtendedDataValuePropagator, s::Symbol) =
    s === :prop ? getfield(p, :prop) : getproperty(getfield(p, :prop), s)


## Joint extended data propagator ##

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
        sort(union(delta.Δt, value.Δt)),
    )

const JointExtendedDataPropagator = JointIndepExtendedDataPropagator


## Independent phase propagators ##

"""
    IndepPhaseDeltaPropagator{T, P, K, G} <: PhaseDeltaPropagator{T, P, K}

Propagates phase-space coordinates via `K` independent MIMO GPs in delta mode.
`gps[k]` is a `MIMOGaussianProcess{T,P,P}` for lag `Δt[k]`.
"""
struct IndepPhaseDeltaPropagator{
        T <: AbstractFloat, P, K,
        G <: GaussianProcess{T},
    } <: PhaseDeltaPropagator{T, P, K}
    gps::Vector{G}
    Δt::Vector{Int}

    function IndepPhaseDeltaPropagator{T, P, K, G}(
            gps::Vector{G}, Δt::AbstractVector{Int},
        ) where {T, P, K, G}
        _check_propagator_Δt(Δt, K)
        length(gps) == K ||
            throw(DimensionMismatch("Expected $K GPs, got $(length(gps))"))
        return new{T, P, K, G}(gps, Vector{Int}(Δt))
    end
end
function IndepPhaseDeltaPropagator(
        gps::Vector{G}, Δt::AbstractVector{Int},
    ) where {G <: MIMOGaussianProcess}
    g = first(gps); T = eltype(g); P = indim(g); K = length(gps)
    IndepPhaseDeltaPropagator{T, P, K, G}(gps, Δt)
end
function IndepPhaseDeltaPropagator(
        gps::Vector{G}, Δt::AbstractVector{Int},
    ) where {G <: MISOGaussianProcess}
    g = first(gps); T = eltype(g); P = indim(g); K = length(gps)
    IndepPhaseDeltaPropagator{T, P, K, G}(gps, Δt)
end

"""
    IndepPhaseValuePropagator{T, P, K, G} <: PhaseValuePropagator{T, P, K}

Propagates phase-space coordinates via `K` independent MIMO GPs in value mode.
"""
struct IndepPhaseValuePropagator{
        T <: AbstractFloat, P, K,
        G <: GaussianProcess{T},
    } <: PhaseValuePropagator{T, P, K}
    gps::Vector{G}
    Δt::Vector{Int}

    function IndepPhaseValuePropagator{T, P, K, G}(
            gps::Vector{G}, Δt::AbstractVector{Int},
        ) where {T, P, K, G}
        _check_propagator_Δt(Δt, K)
        length(gps) == K ||
            throw(DimensionMismatch("Expected $K GPs, got $(length(gps))"))
        return new{T, P, K, G}(gps, Vector{Int}(Δt))
    end
end
function IndepPhaseValuePropagator(
        gps::Vector{G}, Δt::AbstractVector{Int},
    ) where {G <: MIMOGaussianProcess}
    g = first(gps); T = eltype(g); P = indim(g); K = length(gps)
    IndepPhaseValuePropagator{T, P, K, G}(gps, Δt)
end
function IndepPhaseValuePropagator(
        gps::Vector{G}, Δt::AbstractVector{Int},
    ) where {G <: MISOGaussianProcess}
    g = first(gps); T = eltype(g); P = indim(g); K = length(gps)
    IndepPhaseValuePropagator{T, P, K, G}(gps, Δt)
end

# Backward-compatible shims.
PhaseDeltaPropagator(gps, Δt) = IndepPhaseDeltaPropagator(gps, Δt)
PhaseValuePropagator(gps, Δt) = IndepPhaseValuePropagator(gps, Δt)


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

const JointPhasePropagator = JointIndepPhasePropagator


## PCA data propagators ##

"""
    PCADataDeltaPropagator{T, P, D, K, G} <: DataDeltaPropagator{T, P, D, K}

Data propagator in delta mode using `K` PCA-based MIMO GPs (one per lag).
Each `gps[k]` is a PCA GP ([`PCAHomoscedasticGP`](@ref), [`PCAMLHGP`](@ref), or
[`PCAImprovedMLHGP`](@ref)) that predicts increments in standardized PC-score space.
"""
struct PCADataDeltaPropagator{
        T <: AbstractFloat, P, D, K,
        G <: GaussianProcess{T},
    } <: DataDeltaPropagator{T, P, D, K}
    gps::Vector{G}
    vars::Vector{Int}
    Δt::Vector{Int}

    function PCADataDeltaPropagator{T, P, D, K, G}(
            gps::Vector{G}, vars::AbstractVector{Int}, Δt::AbstractVector{Int},
        ) where {T, P, D, K, G}
        _check_propagator_vars(vars, D)
        _check_propagator_Δt(Δt, K)
        length(gps) == K ||
            throw(DimensionMismatch("Expected $K GPs, got $(length(gps))"))
        return new{T, P, D, K, G}(gps, Vector{Int}(vars), Vector{Int}(Δt))
    end
end
function PCADataDeltaPropagator(
        gps::Vector{G}, vars::AbstractVector{Int}, Δt::AbstractVector{Int},
    ) where {G <: Union{PCAHomoscedasticGP, PCAMLHGP, PCAImprovedMLHGP}}
    g = first(gps); T = eltype(g); P = indim(g); D = outdim(g); K = length(gps)
    PCADataDeltaPropagator{T, P, D, K, G}(gps, vars, Δt)
end

"""
    PCADataValuePropagator{T, P, D, K, G} <: DataValuePropagator{T, P, D, K}

Value-mode analogue of [`PCADataDeltaPropagator`](@ref).
"""
struct PCADataValuePropagator{
        T <: AbstractFloat, P, D, K,
        G <: GaussianProcess{T},
    } <: DataValuePropagator{T, P, D, K}
    gps::Vector{G}
    vars::Vector{Int}
    Δt::Vector{Int}

    function PCADataValuePropagator{T, P, D, K, G}(
            gps::Vector{G}, vars::AbstractVector{Int}, Δt::AbstractVector{Int},
        ) where {T, P, D, K, G}
        _check_propagator_vars(vars, D)
        _check_propagator_Δt(Δt, K)
        length(gps) == K ||
            throw(DimensionMismatch("Expected $K GPs, got $(length(gps))"))
        return new{T, P, D, K, G}(gps, Vector{Int}(vars), Vector{Int}(Δt))
    end
end
function PCADataValuePropagator(
        gps::Vector{G}, vars::AbstractVector{Int}, Δt::AbstractVector{Int},
    ) where {G <: Union{PCAHomoscedasticGP, PCAMLHGP, PCAImprovedMLHGP}}
    g = first(gps); T = eltype(g); P = indim(g); D = outdim(g); K = length(gps)
    PCADataValuePropagator{T, P, D, K, G}(gps, vars, Δt)
end


## Joint PCA data propagator ##

"""
    JointPCADataPropagator{T, P, D, K, GV, GD}

Pairs a `PCADataValuePropagator` and a `PCADataDeltaPropagator` sharing the
same output `vars` and lags. Removed: the old `vars_pca`/`vars_indep` mixing —
all variables are handled by the PCA GPs.
"""
struct JointPCADataPropagator{
        T <: AbstractFloat, P, D, K,
        GV <: GaussianProcess{T},
        GD <: GaussianProcess{T},
    } <: AbstractDataPropagator{T, P, D, K}
    value::PCADataValuePropagator{T, P, D, K, GV}
    delta::PCADataDeltaPropagator{T, P, D, K, GD}
    vars::Vector{Int}
    Δt::Vector{Int}

    function JointPCADataPropagator(
            value::PCADataValuePropagator{T, P, D, K, GV},
            delta::PCADataDeltaPropagator{T, P, D, K, GD},
        ) where {T, P, D, K, GV, GD}
        vars = sort(union(value.vars, delta.vars))
        Δt   = sort(union(value.Δt, delta.Δt))
        return new{T, P, D, K, GV, GD}(value, delta, Vector{Int}(vars), Vector{Int}(Δt))
    end
end

Base.size(p::JointPCADataPropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)


## PCA phase propagators ##

"""
    PCADeltaPhasePropagator{T, P, K, G} <: PhaseDeltaPropagator{T, P, K}

Phase propagator in delta mode using `K` PCA MIMO GPs (one per lag).
"""
struct PCADeltaPhasePropagator{
        T <: AbstractFloat, P, K,
        G <: GaussianProcess{T},
    } <: PhaseDeltaPropagator{T, P, K}
    gps::Vector{G}
    Δt::Vector{Int}

    function PCADeltaPhasePropagator{T, P, K, G}(
            gps::Vector{G}, Δt::AbstractVector{Int},
        ) where {T, P, K, G}
        _check_propagator_Δt(Δt, K)
        length(gps) == K ||
            throw(DimensionMismatch("Expected $K GPs, got $(length(gps))"))
        return new{T, P, K, G}(gps, Vector{Int}(Δt))
    end
end
function PCADeltaPhasePropagator(
        gps::Vector{G}, Δt::AbstractVector{Int},
    ) where {G <: Union{PCAHomoscedasticGP, PCAMLHGP, PCAImprovedMLHGP}}
    g = first(gps); T = eltype(g); P = indim(g); K = length(gps)
    PCADeltaPhasePropagator{T, P, K, G}(gps, Δt)
end

"""
    PCAValuePhasePropagator{T, P, K, G} <: PhaseValuePropagator{T, P, K}

Value-mode analogue of [`PCADeltaPhasePropagator`](@ref).
"""
struct PCAValuePhasePropagator{
        T <: AbstractFloat, P, K,
        G <: GaussianProcess{T},
    } <: PhaseValuePropagator{T, P, K}
    gps::Vector{G}
    Δt::Vector{Int}

    function PCAValuePhasePropagator{T, P, K, G}(
            gps::Vector{G}, Δt::AbstractVector{Int},
        ) where {T, P, K, G}
        _check_propagator_Δt(Δt, K)
        length(gps) == K ||
            throw(DimensionMismatch("Expected $K GPs, got $(length(gps))"))
        return new{T, P, K, G}(gps, Vector{Int}(Δt))
    end
end
function PCAValuePhasePropagator(
        gps::Vector{G}, Δt::AbstractVector{Int},
    ) where {G <: Union{PCAHomoscedasticGP, PCAMLHGP, PCAImprovedMLHGP}}
    g = first(gps); T = eltype(g); P = indim(g); K = length(gps)
    PCAValuePhasePropagator{T, P, K, G}(gps, Δt)
end


## Joint PCA phase propagator ##

struct JointPCAPhasePropagator{
        T <: AbstractFloat, P, K,
        GV <: GaussianProcess{T},
        GD <: GaussianProcess{T},
    } <: AbstractPhasePropagator{T, P, K}
    value::PCAValuePhasePropagator{T, P, K, GV}
    delta::PCADeltaPhasePropagator{T, P, K, GD}
    Δt::Vector{Int}

    function JointPCAPhasePropagator(
            value::PCAValuePhasePropagator{T, P, K, GV},
            delta::PCADeltaPhasePropagator{T, P, K, GD},
        ) where {T, P, K, GV, GD}
        Δt = sort(union(value.Δt, delta.Δt))
        K2 = length(Δt)
        return new{T, P, K2, GV, GD}(value, delta, Δt)
    end
end

Base.size(::JointPCAPhasePropagator{T, P, K}) where {T, P, K} = (P, P, K)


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
Base.size(::PCADataDeltaPropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)
Base.size(::PCADataValuePropagator{T, P, D, K}) where {T, P, D, K} = (P, D, K)
Base.size(::PCADeltaPhasePropagator{T, P, K}) where {T, P, K} = (P, P, K)
Base.size(::PCAValuePhasePropagator{T, P, K}) where {T, P, K} = (P, P, K)
Base.size(p::Propagator, i::Int) = size(p)[i]


## Finite propagators ##

"""
    FiniteDataPropagator{T, P, D, K, Prop}

An [`AbstractDataPropagator`](@ref) pinned at a specific phase history `zs`
(`P × K`). Created by calling a propagator: `prop(Z)`.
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

function (prop::AbstractDataPropagator{T, P, D, K})(Z::_Input) where {T, P, D, K}
    Z_mat = _to_colmajor(Z)
    size(Z_mat, 1) == P || throw(
        DimensionMismatch("Z is $(size(Z_mat, 1))-dimensional but propagator expects P = $P")
    )
    size(Z_mat, 2) == K || throw(
        DimensionMismatch("Z has $(size(Z_mat, 2)) columns but propagator has K = $K lags")
    )
    return FiniteDataPropagator(prop, Z_mat)
end

function (prop::AbstractDataPropagator{T, P, D, K})(z::AbstractVector{<:Real}) where {T, P, D, K}
    length(z) == P || throw(
        DimensionMismatch("z has length $(length(z)) but propagator expects P = $P")
    )
    return FiniteDataPropagator(prop, repeat(convert(Vector{T}, z), 1, K))
end

function (prop::AbstractPhasePropagator{T, P, K})(Z::_Input) where {T, P, K}
    Z_mat = _to_colmajor(Z)
    size(Z_mat, 1) == P || throw(
        DimensionMismatch("Z is $(size(Z_mat, 1))-dimensional but phase propagator expects P = $P")
    )
    size(Z_mat, 2) == K || throw(
        DimensionMismatch("Z has $(size(Z_mat, 2)) columns but phase propagator has K = $K lags")
    )
    return FinitePhasePropagator(prop, Z_mat)
end

function (prop::AbstractPhasePropagator{T, P, K})(z::AbstractVector{<:Real}) where {T, P, K}
    length(z) == P || throw(
        DimensionMismatch("z has length $(length(z)) but phase propagator expects P = $P")
    )
    return FinitePhasePropagator(prop, repeat(convert(Vector{T}, z), 1, K))
end
