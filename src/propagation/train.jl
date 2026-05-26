#=====================#
#= Utility functions =#
#=====================#

Base.diff(A::AbstractVector{<:Real}, n::Int=1) = A[1+n:end] - A[1:end-n]
Base.diff(A::AbstractMatrix{<:Real}, n::Int=1; dims::Int) = begin
    @assert dims ∈ [1, 2]
    isone(dims) ? A[1+n:end, :] .- A[1:end-n, :] : A[:, 1+n:end] .- A[:, 1:end-n]
end


#=====================================#
#= Propagator training constructors  =#
#=====================================#
#
# Type-specific entry points (each type carries the rollout mode and family in
# its type signature, so no `method` kwarg is needed):
#
#     DataDeltaPropagator(Z, Y; Δt=[1], vars=…, heteroscedastic=true, …)
#     DataValuePropagator(Z, Y; …)
#     JointDataPropagator(Z, Y; …) — fits both delta + value, returns the joint
#     PhaseDeltaPropagator(Z;    Δt=[1], …)
#     PhaseValuePropagator(Z;    …)
#     JointPhasePropagator(Z;    …)
#
# Convenience dispatcher:
#
#     Propagator(Z, Y; method=:delta/:value/:joint, …) → DataPropagator
#     Propagator(Z;    method=:delta/:value/:joint, …) → PhasePropagator


# Core: Zmat and Ymat are already in M×N (dims×samples) column-major format.
function _fit_data_prop_mat(mode::Symbol, Zmat::AbstractMatrix, Ymat::AbstractMatrix, vars, Δt,
                             heteroscedastic, moment,
                             θ_init, kernel, δ, δ_max, progress, kwargs)
    dims_data, n = size(Ymat)
    @assert all(0 .< vars .≤ dims_data)
    vars = vars isa Int ? [vars] : sort(unique(collect(Int, vars)))
    Δt   = Δt   isa Int ? [Δt]   : sort(unique(collect(Int, Δt)))
    progress_outer = length(Δt) == 1 ? false : progress
    progress_inner = progress && !progress_outer

    pm = progress_outer ? Progress(length(Δt)) : nothing
    models = [begin
        X_l = Zmat[:, 1:n-l]
        y_l = mode == :delta ? diff(Ymat[vars, :], l, dims=2) : Ymat[vars, 1+l:n]
        m = _fit_predictor(X_l, y_l;
                           heteroscedastic=heteroscedastic, moment=moment,
                           θ_init=θ_init, kernel=kernel,
                           δ=δ, δ_max=δ_max, progress=progress_inner, kwargs...)
        if progress_outer next!(pm) end
        m
    end for l ∈ Δt]
    if progress_outer finish!(pm) end

    PropType = mode == :delta ? DataDeltaPropagator : DataValuePropagator
    return PropType(Predictor(models), vars, Δt)
end

# Align Ymat (M×N) to Zmat (M×N): warn if sizes differ, throw if Y is shorter.
# Every public training entry that pairs Z with Y goes through this.
function _align_yz(Zmat::AbstractMatrix, Ymat::AbstractMatrix)
    n_z = size(Zmat, 2)
    n_y = size(Ymat, 2)
    n_y == n_z && return Ymat
    n_y < n_z  && throw(DimensionMismatch(
        "Y has $n_y samples but Z has $n_z; need at least as many Y samples as phase points"
    ))
    @warn "Y has $n_y samples but Z has $n_z; using the last $n_z Y samples."
    return Ymat[:, end - n_z + 1 : end]
end

# Public entry for data propagators: converts N×M inputs to M×N, aligns, then delegates.
function _fit_data_prop(mode::Symbol, Z, Y, vars, Δt,
                        heteroscedastic, moment,
                        θ_init, kernel, δ, δ_max, progress, kwargs)
    Zmat = _dimsxsamples(Z)
    Ymat = _align_yz(Zmat, _dimsxsamples(Y))
    return _fit_data_prop_mat(mode, Zmat, Ymat, vars, Δt,
                              heteroscedastic, moment, θ_init, kernel, δ, δ_max, progress, kwargs)
end

# Internal workhorse for phase propagators
function _fit_phase_prop(mode::Symbol, Z, Δt,
                         heteroscedastic, moment,
                         θ_init, kernel, δ, δ_max, progress, kwargs)
    Zmat = _dimsxsamples(Z)
    Δt = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
    progress_outer = length(Δt) == 1 ? false : progress
    progress_inner = progress && !progress_outer
    n = size(Zmat, 2)

    pm = progress_outer ? Progress(length(Δt)) : nothing
    models = [begin
        X_l = view(Zmat, :, 1:n-l)
        y_l = mode == :delta ? diff(Zmat, l, dims=2) : view(Zmat, :, 1+l:n)
        m = _fit_predictor(X_l, y_l;
                           heteroscedastic=heteroscedastic, moment=moment,
                           θ_init=θ_init, kernel=kernel,
                           δ=δ, δ_max=δ_max, progress=progress_inner, kwargs...)
        if progress_outer next!(pm) end
        m
    end for l ∈ Δt]
    if progress_outer finish!(pm) end

    PropType = mode == :delta ? PhaseDeltaPropagator : PhaseValuePropagator
    return PropType(Predictor(models), Δt)
end


#============================#
#= Type-specific entries   =#
#============================#

for (T, mode) ∈ ((:DataDeltaPropagator, :delta), (:DataValuePropagator, :value))
    @eval function $(T)(
        Z::Union{StateSpaceSet, AbstractMatrix},
        Y::Union{StateSpaceSet, AbstractMatrix};
        vars::Union{Int, AbstractVector{Int}} = 1:size(_dimsxsamples(Y), 1),
        Δt::Union{Int, AbstractVector{Int}}   = 1,
        heteroscedastic::Union{Bool, Symbol}  = true,
        moment::Int = 2,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1e-12,
        δ_max::Real = 1e-3,
        progress::Bool = true,
        kwargs...,
    )
        return _fit_data_prop($(QuoteNode(mode)), Z, Y, vars, Δt,
                              heteroscedastic, moment,
                              θ_init, kernel, δ, δ_max, progress, kwargs)
    end
end

function JointDataPropagator(
    Z::Union{StateSpaceSet, AbstractMatrix},
    Y::Union{StateSpaceSet, AbstractMatrix};
    kwargs...,
)
    delta = DataDeltaPropagator(Z, Y; kwargs...)
    value = DataValuePropagator(Z, Y; kwargs...)
    return JointDataPropagator(delta, value)
end

for (T, mode) ∈ ((:PhaseDeltaPropagator, :delta), (:PhaseValuePropagator, :value))
    @eval function $(T)(
        Z::Union{StateSpaceSet, AbstractMatrix};
        Δt::Union{Int, AbstractVector{Int}} = 1,
        heteroscedastic::Union{Bool, Symbol} = true,
        moment::Int = 2,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1e-12,
        δ_max::Real = 1e-3,
        progress::Bool = true,
        kwargs...,
    )
        return _fit_phase_prop($(QuoteNode(mode)), Z, Δt,
                               heteroscedastic, moment,
                               θ_init, kernel, δ, δ_max, progress, kwargs)
    end
end

function JointPhasePropagator(
    Z::Union{StateSpaceSet, AbstractMatrix};
    kwargs...,
)
    delta = PhaseDeltaPropagator(Z; kwargs...)
    value = PhaseValuePropagator(Z; kwargs...)
    return JointPhasePropagator(delta, value)
end


#============================#
#= Convenience dispatcher  =#
#============================#

"""
    Propagator(Z, Y; method=:delta, …) -> DataPropagator
    Propagator(Z, y; method=:delta, …) -> DataPropagator  (y a vector)
    Propagator(Z;    method=:delta, …) -> PhasePropagator

Fit a propagator. `Z` and `Y` use the N×M (samples × features) convention; if
sample counts differ, `Y` is auto-aligned to `Z` with a warning.

`method` selects `:delta`, `:value`, or `:joint`.

To train an [`ExtendedDataPropagator`](@ref) on `vcat(Y_std, Z)` where `Y_std`
is standardized via the encoder, use `Propagator(emb, Y; extend=true, …)`.
"""
function Propagator(
    Z::Union{StateSpaceSet, AbstractMatrix},
    Y::Union{StateSpaceSet, AbstractMatrix};
    method::Symbol = :delta,
    kwargs...,
)
    if method == :delta
        return DataDeltaPropagator(Z, Y; kwargs...)
    elseif method == :value
        return DataValuePropagator(Z, Y; kwargs...)
    elseif method == :joint
        return JointDataPropagator(Z, Y; kwargs...)
    else
        throw(ArgumentError("method must be :delta, :value, or :joint, got $method"))
    end
end

Propagator(Z::Union{StateSpaceSet, AbstractMatrix}, y::AbstractVector; kwargs...) =
    Propagator(Z, reshape(y, :, 1); kwargs...)

function Propagator(
    Z::Union{StateSpaceSet, AbstractMatrix};
    method::Symbol = :delta,
    kwargs...,
)
    if method == :delta
        return PhaseDeltaPropagator(Z; kwargs...)
    elseif method == :value
        return PhaseValuePropagator(Z; kwargs...)
    elseif method == :joint
        return JointPhasePropagator(Z; kwargs...)
    else
        throw(ArgumentError("method must be :delta, :value, or :joint, got $method"))
    end
end

"""
    Propagator(emb::Embedding, Y; method=:delta, extend=false, …)

Fit a data propagator using the phase coordinates from `emb` and training data
`Y` (N×M). `Y` is auto-aligned to `emb.z`; a warning fires if sample counts
differ.

With `extend=false` (default), delegates to `Propagator(emb.z, Y; method, …)`.

With `extend=true`, returns an [`ExtendedDataPropagator`](@ref) trained on
`vcat(Y_std, Z)` where `Y_std` is `Y` standardised by the encoder's `std_data`
stage — matching what [`transform_step_extended!`](@ref) produces at inference
time. Not supported with `method=:joint`.
"""
function Propagator(
    emb::Embedding,
    Y::Union{StateSpaceSet, AbstractMatrix};
    method::Symbol = :delta,
    extend::Bool   = false,
    kwargs...,
)
    extend || return Propagator(emb.z, Y; method, kwargs...)

    Zmat  = _dimsxsamples(emb.z)
    Y_al  = _align_yz(Zmat, _dimsxsamples(Y))           # Di × n′
    Y_std = let out = copy(Y_al); apply!(out, emb.encoder.std_data, out); out; end
    Z_ext = vcat(Y_std, Zmat)                            # (Di + P) × n′

    Z_t = Matrix(transpose(Z_ext))
    Y_t = Matrix(transpose(Y_al))

    if method == :joint
        delta = ExtendedDataPropagator(DataDeltaPropagator(Z_t, Y_t; kwargs...))
        value = ExtendedDataPropagator(DataValuePropagator(Z_t, Y_t; kwargs...))
        return JointExtendedDataPropagator(delta, value)
    end

    PropType = method == :delta ? DataDeltaPropagator : DataValuePropagator
    return ExtendedDataPropagator(PropType(Z_t, Y_t; kwargs...))
end

Propagator(emb::Embedding, y::AbstractVector; kwargs...) =
    Propagator(emb, reshape(y, :, 1); kwargs...)

function JointExtendedDataPropagator(
    emb::Embedding,
    Y::Union{StateSpaceSet, AbstractMatrix};
    kwargs...,
)
    return Propagator(emb, Y; method=:joint, extend=true, kwargs...)
end
