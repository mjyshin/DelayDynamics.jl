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


# Internal workhorse for data propagators
function _fit_data_prop(mode::Symbol, Z, Y, vars, Δt,
                        heteroscedastic, moment,
                        θ_init, kernel, δ, δ_max, progress, kwargs)
    Zmat = _dimsxsamples(Z)
    Ymat = _dimsxsamples(Y)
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
        m = Predictor(X_l, y_l;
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
        m = Predictor(X_l, y_l;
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
    Propagator(Z, Y; method=:delta, extend=false, …) -> DataPropagator
    Propagator(Z;    method=:delta, …)               -> PhasePropagator

Convenience constructor that dispatches to the concrete type based on `method`
(`:delta`, `:value`, or `:joint`) and whether `Y` is supplied (data vs phase).

`extend::Bool=false` — reserved for the extended-phase fit path (training a
data propagator on `vcat(Y_std, Z)` instead of `Z`). Currently a no-op; only
the default `false` is supported. Will be wired through with a future encoder
argument.
"""
function Propagator(
    Z::Union{StateSpaceSet, AbstractMatrix},
    Y::Union{StateSpaceSet, AbstractMatrix};
    method::Symbol = :delta,
    extend::Bool   = false,
    kwargs...,
)
    extend == false || throw(ArgumentError(
        "extend=true is not yet supported on Propagator(...); construct the " *
        "extended phase manually and call DataDeltaPropagator/.../JointDataPropagator " *
        "with it directly."
    ))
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
