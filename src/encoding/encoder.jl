#==============#
#= NoStage    =#
#==============#

"""
    NoStage

Sentinel singleton for a "skipped" pipeline stage. When an `Encoder` field has type
`NoStage`, the corresponding `apply!` is compiled away to a memcpy (or no-op when the
buffer aliases the input) — no branch, no allocation.

Using a concrete singleton type (instead of `Nothing`) keeps the `Encoder` field
*type-stable* even when stages are absent. Methods dispatch on `::NoStage` directly.
"""
struct NoStage end

const _NO = NoStage()


#==============#
#= VarReducer =#
#==============#

"""
    VarReducer{T, R}

A per-variable dimensionality reducer applied to selected input rows after delay
embedding. `vars` enumerates the input rows that are reduced; `reducers` holds one
fitted reducer per entry of `vars`, all of identical concrete type `R`. The shared `R`
lets Julia generate one specialized inner loop for the whole sweep.

`R` will typically be `PCA{T}`, `DiffusionMap{T}`, or `UMAP.UMAPResult`.
"""
struct VarReducer{T<:AbstractFloat, R}
    vars::Vector{Int}
    reducers::Vector{R}
    outdims::Vector{Int}    # outdim of each reducer, cached for layout math

    function VarReducer{T, R}(vars::Vector{Int}, reducers::Vector{R}) where {T, R}
        length(vars) == length(reducers) ||
            throw(DimensionMismatch("vars and reducers must have equal length"))
        outdims = Int[_reducer_outdim(r) for r ∈ reducers]
        return new{T, R}(vars, reducers, outdims)
    end
end
VarReducer(::Type{T}, vars::Vector{Int}, reducers::Vector{R}) where {T<:AbstractFloat, R} =
    VarReducer{T, R}(vars, reducers)


#================#
#= PhaseReducer =#
#================#

"""
    PhaseReducer{T, R}

A global (post-concatenation) dimensionality reducer. Wraps a single fitted reducer of
concrete type `R`. The wrapper exists for symmetry with `VarReducer` and to give the
encoder a single type to dispatch against.
"""
struct PhaseReducer{T<:AbstractFloat, R}
    reducer::R

    PhaseReducer{T, R}(reducer::R) where {T, R} = new{T, R}(reducer)
end
PhaseReducer(::Type{T}, reducer::R) where {T<:AbstractFloat, R} = PhaseReducer{T, R}(reducer)


#==================#
#= Reducer outdim =#
#==================#

# Each supported reducer type exposes its output dimension. Defined here so the same
# helper can be used in both VarReducer and PhaseReducer layout math.
_reducer_outdim(r::PCA) = MultivariateStats.outdim(r)
_reducer_outdim(r::DiffusionMap) = MultivariateStats.outdim(r)
_reducer_outdim(r::UMAP.UMAPResult) = length(r.embedding[1])


#============#
#= Encoder  =#
#============#

"""
    Encoder{T, S0, R0, S1, R1, S2}

A typed pipeline of encoding stages from `n_vars`-dimensional raw data to a phase-space
representation. The pipeline is:

    Y ─ std_data ─ delay-embed ─ reducer_vars ─ std_vars ─ reducer_phase ─ std_phase ─→ Z

Each `Sᵢ`/`Rᵢ` is either a concrete fitted transform or `NoStage`. The type parameters
let Julia specialize `transform!` to the exact pipeline at compile time.

# Type parameters
- `T`: element type (e.g. `Float32`, `Float64`)
- `S0, S1, S2`: standardization stage types (`ZScoreTransform{T,Vector{T}}` or `NoStage`)
- `R0`: per-variable reducer (`VarReducer{T,R}` or `NoStage`)
- `R1`: phase reducer (`PhaseReducer{T,R}` or `NoStage`)

# Fields
- `d`, `τ`: delay-embedding dimension and lag
- `n_vars`: number of input rows (ambient data dimension)
- `vars`: indices of rows that get delay-embedded; non-`vars` rows pass through as 1×n′
- `phase_dim`: cached phase-space dimension (output rows of `transform`)
- `std_data`, `reducer_vars`, `std_vars`, `reducer_phase`, `std_phase`: the stages
"""
struct Encoder{T<:AbstractFloat, S0, R0, S1, R1, S2}
    d::Int
    τ::Int
    n_vars::Int
    vars::Vector{Int}
    phase_dim::Int

    std_data::S0
    reducer_vars::R0
    std_vars::S1
    reducer_phase::R1
    std_phase::S2

    function Encoder{T}(
        d::Int,
        τ::Int,
        n_vars::Int,
        vars::Vector{Int},
        phase_dim::Int,
        std_data::S0,
        reducer_vars::R0,
        std_vars::S1,
        reducer_phase::R1,
        std_phase::S2,
    ) where {T<:AbstractFloat, S0, R0, S1, R1, S2}
        d > 0 || throw(ArgumentError("d must be a positive integer, got $d"))
        τ > 0 || throw(ArgumentError("τ must be a positive integer, got $τ"))
        n_vars > 0 || throw(ArgumentError("n_vars must be positive, got $n_vars"))
        phase_dim > 0 || throw(ArgumentError("phase_dim must be positive, got $phase_dim"))
        all(1 .≤ vars .≤ n_vars) ||
            throw(ArgumentError("every var index must satisfy 1 ≤ v ≤ $n_vars"))
        issorted(vars) && allunique(vars) ||
            throw(ArgumentError("vars must be sorted and unique"))

        new{T, S0, R0, S1, R1, S2}(
            d, τ, n_vars, vars, phase_dim,
            std_data, reducer_vars, std_vars, reducer_phase, std_phase,
        )
    end
end


#====================#
#= Query interface  =#
#====================#

Base.eltype(::Encoder{T}) where {T} = T

"""
    indim(enc::Encoder) -> Int

Ambient input dimension (number of rows in `Y`).
"""
MultivariateStats.indim(enc::Encoder) = enc.n_vars

"""
    outdim(enc::Encoder) -> Int

Phase-space dimension (`dimension` of the `StateSpaceSet` returned by `transform(enc, Y)`).
"""
MultivariateStats.outdim(enc::Encoder) = enc.phase_dim

Base.size(enc::Encoder) = (indim(enc), outdim(enc))
Base.size(enc::Encoder, i::Int) = size(enc)[i]


#====================#
#= Delay-embed math =#
#====================#

"""
    delay_rows(n_vars, vars, d) -> Int

Number of rows produced by the delay-embedding stage.

Rows in `vars` are expanded into `d` lagged copies (one row each); rows not in `vars`
pass through as a single row. Total = `d * length(vars) + (n_vars - length(vars))`.
"""
delay_rows(n_vars::Int, vars::AbstractVector{Int}, d::Int) =
    d * length(vars) + (n_vars - length(vars))

"""
    delay_window(d, τ) -> Int

Number of input time points needed to produce ONE delay-embedded column. This is the
minimum buffer width consumed by `transform_step!`.
"""
delay_window(d::Int, τ::Int) = (d - 1) * τ + 1


#=======================#
#= UMAP usage detection =#
#=======================#

# UMAP's spectral init isn't thread-safe; forecast loops must downgrade to serial
# execution when the encoder uses a UMAP reducer anywhere in the pipeline.
_stage_uses_umap(::NoStage) = false
_stage_uses_umap(::VarReducer{T, <:UMAP.UMAPResult}) where {T} = true
_stage_uses_umap(::VarReducer) = false
_stage_uses_umap(::PhaseReducer{T, <:UMAP.UMAPResult}) where {T} = true
_stage_uses_umap(::PhaseReducer) = false

"""
    uses_umap(enc::Encoder) -> Bool

True if any pipeline stage (var or phase reduction) uses UMAP. Caller code that wants
to thread the encoder must disable parallelism in that case.
"""
uses_umap(enc::Encoder) = _stage_uses_umap(enc.reducer_vars) || _stage_uses_umap(enc.reducer_phase)
