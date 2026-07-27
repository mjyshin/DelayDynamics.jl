## Propagator training constructors ##

## Shared GP fitting helpers ##

# Build the target for one lag `l` under a rollout mode.
_lag_target(::DeltaMode, A, vars, l, n) = A[vars, (1 + l):n] .- A[vars, 1:(n - l)]
_lag_target(::ValueMode, A, vars, l, n) = A[vars, (1 + l):n]

# Fit K MO GPs (one per lag) for data propagators.
function _fit_data_gps(
        mode::PropMode,
        Z::AbstractMatrix,
        Y::AbstractMatrix,
        vars::Vector{Int},
        Δt::Vector{Int};
        noise::NoiseModel,
        corr::MultiOutput,
        θ_init::NamedTuple,
        kernel::Kernel,
        δ::Real,
        δ_max::Real,
        optimizer,
        backend,
        iterations::Int,
        g_tol::Real,
        show_trace::Bool
)
    n = size(Y, 2)
    fit_kw = (; θ_init, kernel, δ, δ_max, iterations, g_tol, show_trace)
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(backend) || (fit_kw = merge(fit_kw, (; backend)))
    return [begin
                X_l = ColVecs(Z[:, 1:(n - l)])
                Y_l = ColVecs(_lag_target(mode, Y, vars, l, n))
                fit(GaussianProcess, X_l, Y_l; noise, corr, fit_kw...)
            end
            for l in Δt]
end

# Fit K MO GPs for phase propagators.
function _fit_phase_gps(
        mode::PropMode,
        Z::AbstractMatrix,
        vars::Vector{Int},
        Δt::Vector{Int};
        noise::NoiseModel,
        corr::MultiOutput,
        θ_init::NamedTuple,
        kernel::Kernel,
        δ::Real,
        δ_max::Real,
        optimizer,
        backend,
        iterations::Int,
        g_tol::Real,
        show_trace::Bool
)
    n = size(Z, 2)
    fit_kw = (; θ_init, kernel, δ, δ_max, iterations, g_tol, show_trace)
    isnothing(optimizer) || (fit_kw = merge(fit_kw, (; optimizer)))
    isnothing(backend) || (fit_kw = merge(fit_kw, (; backend)))
    return [begin
                X_l = ColVecs(Z[:, 1:(n - l)])
                Z_l = ColVecs(_lag_target(mode, Z, vars, l, n))
                fit(GaussianProcess, X_l, Z_l; noise, corr, fit_kw...)
            end
            for l in Δt]
end

function _build_gp_vectors(
        mode::PropMode,
        Z::AbstractMatrix, Y::AbstractMatrix,
        vars_indep::Vector{Int}, vars_corr::Vector{Int}, coupling::MultiOutput,
        Δt::Vector{Int};
        noise::NoiseModel, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace
)
    gp_kw = (;
        noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    gps_i = isempty(vars_indep) ? nothing :
            _fit_data_gps(mode, Z, Y, vars_indep, Δt; corr = Independent(), gp_kw...)
    gps_c = isempty(vars_corr) ? nothing :
            _fit_data_gps(mode, Z, Y, vars_corr, Δt; corr = coupling, gp_kw...)
    return gps_i, gps_c
end

function _build_phase_gp_vectors(
        mode::PropMode, Z::AbstractMatrix,
        vars_indep::Vector{Int}, vars_corr::Vector{Int}, coupling::MultiOutput,
        Δt::Vector{Int};
        noise::NoiseModel, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace
)
    gp_kw = (;
        noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    gps_i = isempty(vars_indep) ? nothing :
            _fit_phase_gps(mode, Z, vars_indep, Δt; corr = Independent(), gp_kw...)
    gps_c = isempty(vars_corr) ? nothing :
            _fit_phase_gps(mode, Z, vars_corr, Δt; corr = coupling, gp_kw...)
    return gps_i, gps_c
end

## Data propagator constructors ##

# Same expression every `all_vars`-resolving constructor below needs.
function _resolve_vars(Y::AbstractMatrix, vars)
    isnothing(vars) ? collect(1:size(Y, 1)) : sort(unique(collect(Int, vars)))
end

# Pure GP-fitting tail. It only resolves Δt/corr and runs the fit — no transform
# decisions. Every data-propagator constructor shares this tail (plain and extended,
# single- and joint-mode), after its caller resolves `Yt`/`all_vars`.
function _build_data_propagator(
        ::Type{PropType}, mode::PropMode, Z::AbstractMatrix, Yt::AbstractMatrix, all_vars::Vector{Int};
        corr::Union{Nothing, Bool, MultiOutput},
        vars_corr::Union{Nothing, AbstractVector{Int}},
        Δt::Union{Int, AbstractVector{Int}},
        noise::NoiseModel,
        θ_init::NamedTuple,
        kernel::Kernel,
        δ::Real,
        δ_max::Real,
        optimizer,
        backend,
        iterations::Int,
        g_tol::Real,
        show_trace::Bool
) where {PropType}
    Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
    vars_indep, vars_corr_v, coupling = _resolve_corr(all_vars, corr, vars_corr)
    gps_i, gps_c = _build_gp_vectors(
        mode, Z, Yt, vars_indep, vars_corr_v, coupling, Δt_vec;
        noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace
    )
    return PropType(gps_i, gps_c, vars_indep, vars_corr_v, Δt_vec)
end

# Shared implementation for the delta/value data propagators. It is explicit (not a
# runtime @eval) so the methods precompile. Returns `(prop, std)`. `prop` is always the
# plain, untransformed-type propagator. It is fit on the target after applying `asinh`,
# when `asinh=true`. `std` (the sliced `ZScoreTransform` — see `_slice_std`) is `nothing`
# when `asinh=false`. This function deliberately never wraps the result: `prop` may still
# be composed further (into `JointDataPropagator`, `ExtendedData*`, …). A public
# constructor decides, exactly once, whether to wrap the *fully composed* result in a
# `TransformedDataPropagator`.
function _data_propagator(
        ::Type{PropType}, mode::PropMode,
        z::_Input, y::_Target;
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        asinh::Bool = false,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false
) where {PropType}
    Z = _to_colmajor(z)
    Y = _align_yz(Z, _targets_to_colmajor(y))
    all_vars = _resolve_vars(Y, vars)
    Yt, std = _asinh_target(Y, asinh)
    tr = isnothing(std) ? nothing : _slice_std(std, all_vars)
    prop = _build_data_propagator(PropType, mode, Z, Yt, all_vars;
        corr, vars_corr, Δt, noise, θ_init, kernel, δ, δ_max,
        optimizer, backend, iterations, g_tol, show_trace)
    return prop, tr
end

function DataDeltaPropagator(z::_Input, y::_Target; kwargs...)
    prop, tr = _data_propagator(DataDeltaPropagator, DeltaMode(), z, y; kwargs...)
    return isnothing(tr) ? prop : TransformedDataPropagator(prop, tr)
end
function DataValuePropagator(z::_Input, y::_Target; kwargs...)
    prop, tr = _data_propagator(DataValuePropagator, ValueMode(), z, y; kwargs...)
    return isnothing(tr) ? prop : TransformedDataPropagator(prop, tr)
end

# Resolves the target transform ONCE and fits delta/value off the same `Yt`. This differs
# from calling `_data_propagator` twice: that approach re-fits the same `ZScoreTransform`
# independently for delta and value, and keeps only one of the two results.
function JointDataPropagator(
        z::_Input, y::_Target;
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        asinh::Bool = false,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false
)
    Z = _to_colmajor(z)
    Y = _align_yz(Z, _targets_to_colmajor(y))
    all_vars = _resolve_vars(Y, vars)
    Yt, std = _asinh_target(Y, asinh)
    tr = isnothing(std) ? nothing : _slice_std(std, all_vars)
    fit_kw = (; corr, vars_corr, Δt, noise, θ_init, kernel, δ, δ_max,
        optimizer, backend, iterations, g_tol, show_trace)
    delta = _build_data_propagator(
        DataDeltaPropagator, DeltaMode(), Z, Yt, all_vars; fit_kw...)
    value = _build_data_propagator(
        DataValuePropagator, ValueMode(), Z, Yt, all_vars; fit_kw...)
    joint = JointDataPropagator(delta, value)
    return isnothing(tr) ? joint : TransformedDataPropagator(joint, tr)
end

## Extended data propagator constructors ##
#
# `extend_phase=true` trains the GP(s) on `vcat(Y_std, Z)` instead of just `Z`. `Y_std` is
# `y` standardized by a `ZScoreTransform`. This transform is fit fresh, right here, on the
# propagator's own (aligned) `y` — never on anything belonging to an `Embedding`/`Encoder`.
# When `asinh=true`, that same fit ALSO backs the GP's regression-target warp (sliced to
# `vars` via `_slice_std`). There is one `ZScoreTransform`, never two, regardless of how
# many of `extend_phase`/`asinh` are active. The unsliced fit is carried inside the
# resulting `ExtendedData*Propagator` (its `.std` field, see `types.jl`). This lets rollout
# replay the exact same standardization and warp (see `_apply_input_transform!`,
# `dynamics/step.jl`).
function _extended_data_propagator(
        z::_Input, y::_Target;
        prop_mode::PropMode,
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        vars_extend::Union{Nothing, AbstractVector{Int}} = nothing,
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        asinh::Bool = false,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false
)
    Z = _to_colmajor(z)
    Y = _align_yz(Z, _targets_to_colmajor(y))
    std, Y_std = _fit_std(Y)               # ONE fit, over ALL dim_data rows. Kept
                                            # full-width so `tr` below can still slice to
                                            # any `vars`, independent of `vars_extend`.
    asinh && (Y_std .= Base.asinh.(Y_std)) # input block warps too, when asinh=true
    # (`Base.` needed above: the `asinh::Bool` kwarg shadows the function in this scope.)

    vars_extend = isnothing(vars_extend) ? collect(1:size(Y, 1)) :
                  sort(unique(Int.(vars_extend)))
    issubset(vars_extend, 1:size(Y, 1)) || throw(ArgumentError(
        "vars_extend must be a subset of 1:$(size(Y, 1)), got $vars_extend"))
    isempty(vars_extend) && throw(ArgumentError(
        "vars_extend must be non-empty — an ExtendedData*Propagator always prepends at " *
        "least one raw variable; use extend_phase=false for a plain propagator"))
    Z_ext = vcat(view(Y_std, vars_extend, :), Z)
    std_ext = _slice_std(std, vars_extend)  # what gets stored/replayed at rollout time

    all_vars = _resolve_vars(Y, vars)
    Yt = asinh ? Y_std : Y                  # target reuses the exact same matrix
    tr = asinh ? _slice_std(std, all_vars) : nothing
    fit_kw = (; corr, vars_corr, Δt, noise, θ_init, kernel, δ, δ_max,
        optimizer, backend, iterations, g_tol, show_trace)

    if prop_mode isa JointMode
        delta = _build_data_propagator(
            DataDeltaPropagator, DeltaMode(), Z_ext, Yt, all_vars; fit_kw...)
        value = _build_data_propagator(
            DataValuePropagator, ValueMode(), Z_ext, Yt, all_vars; fit_kw...)
        joint = JointExtendedDataPropagator(
            ExtendedDataDeltaPropagator(delta, std_ext, vars_extend),
            ExtendedDataValuePropagator(value, std_ext, vars_extend))
        return isnothing(tr) ? joint : TransformedDataPropagator(joint, tr)
    end
    PropType = prop_mode isa DeltaMode ? DataDeltaPropagator : DataValuePropagator
    WrapType = prop_mode isa DeltaMode ? ExtendedDataDeltaPropagator :
               ExtendedDataValuePropagator
    raw = _build_data_propagator(PropType, prop_mode, Z_ext, Yt, all_vars; fit_kw...)
    wrapped = WrapType(raw, std_ext, vars_extend)
    return isnothing(tr) ? wrapped : TransformedDataPropagator(wrapped, tr)
end

"""
    JointExtendedDataPropagator(z, y; kwargs...)

Standalone convenience constructor. It is equivalent to `Propagator(z, y;
prop_mode=JointMode(), extend_phase=true, kwargs...)`. See [`Propagator`](@ref) for the
`extend_phase` mechanism.

Note: the `Propagator(emb::Embedding, y; ...)` method of the same name/family
(`JointExtendedDataPropagator(emb, y; ...)`, `propagation/fit.jl`) can return a plain
`JointDataPropagator` instead, when `emb`'s encoder reduced nothing. This bare `(z, y)`
method has no such downgrade: it has no `Embedding` in scope to check against, so it
always returns a genuinely extended propagator.
"""
function JointExtendedDataPropagator(z::_Input, y::_Target; kwargs...)
    Propagator(z, y; prop_mode = JointMode(), extend_phase = true, kwargs...)
end

## Phase propagator constructors ##

function _phase_propagator(
        ::Type{PropType}, mode::PropMode,
        z::_Input;
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false
) where {PropType}
    Z = _to_colmajor(z)
    P = size(Z, 1)
    all_vars = collect(1:P)
    Δt_vec = Δt isa Int ? [Δt] : sort(unique(collect(Int, Δt)))
    vars_indep, vars_corr_v, coupling = _resolve_corr(all_vars, corr, vars_corr)
    gps_i, gps_c = _build_phase_gp_vectors(
        mode, Z, vars_indep, vars_corr_v, coupling, Δt_vec;
        noise, θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace
    )
    return PropType(gps_i, gps_c, vars_indep, vars_corr_v, Δt_vec)
end

function PhaseDeltaPropagator(z::_Input; kwargs...)
    _phase_propagator(PhaseDeltaPropagator, DeltaMode(), z; kwargs...)
end
function PhaseValuePropagator(z::_Input; kwargs...)
    _phase_propagator(PhaseValuePropagator, ValueMode(), z; kwargs...)
end

function JointPhasePropagator(z::_Input; kwargs...)
    delta = PhaseDeltaPropagator(z; kwargs...)
    value = PhaseValuePropagator(z; kwargs...)
    return JointPhasePropagator(delta, value)
end

## Convenience dispatcher ##

## Shared GP kwarg bundler (avoids repetition across the three Propagator overloads) ##

function _gp_kw(;
        θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
    (; θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)
end

"""
    Propagator(z, y; prop_mode=JointMode(), extend_phase=false, corr=nothing, vars_corr=nothing, …)
    Propagator(z;    prop_mode=JointMode(), corr=nothing, vars_corr=nothing, …)
    Propagator(emb;  prop_mode=JointMode(), extend_phase=false, …)

Fit a propagator. `corr` selects the output-coupling strategy. `false` /
[`Independent`](@ref)`()` trains independent GPs. `true` / [`DualPCA`](@ref)`()`
couples via `DualPCAImprovedMLHGP`. [`ResidualPCA`](@ref)`()` couples via `ResidualPCA*`.
`vars_corr` restricts coupling to a subset of variable indices (default `nothing` means
all). The remaining variables use independent GPs. Leaving `corr` at its default
(`nothing`) resolves to `false`, unless `vars_corr` is given explicitly. In that case
it resolves to `true` — naming a coupled subset means you want it coupled.
The PCA variance thresholds are fields of the coupling spec (e.g.
`DualPCA(pratio_signal=…, pratio_noise=…)`).

`prop_mode::`[`PropMode`](@ref) selects the rollout rule ([`DeltaMode`](@ref) /
[`ValueMode`](@ref) / [`JointMode`](@ref)).

`extend_phase::Bool=false` trains the GP(s) on `vcat(Y_std, z)` instead of just `z`.
`Y_std` is `y` standardized by a `ZScoreTransform`, fit fresh, right here, from `y` alone.
This is entirely self-contained and needs no `Embedding`. When `asinh=true` too, `Y_std`
is *also* `asinh`-warped, from the *same* fit that warps the GP's regression target (see
`asinh` below). `y`'s statistics are computed exactly once, regardless of how many of
`extend_phase`/`asinh` are active. This returns an
[`ExtendedDataDeltaPropagator`](@ref)/[`ExtendedDataValuePropagator`](@ref)/
[`JointExtendedDataPropagator`](@ref) instead of the usual concrete type. The fitted
transform travels with the returned propagator (its `.std` field, reachable through
wrapping via `TransformedDataPropagator` too), so rollout (`ExtendedDataDynamics`) can
replay the exact same standardization and warp.

`Propagator(emb::Embedding, y; extend_phase=true, …)` behaves differently from this bare
`(z, y)` method. `emb.encoder` records which original variables `emb.z` already carries
raw/unreduced (never touched by `reducer_delay` nor `reducer_phase`). So it only prepends
the subset that was actually reduced — prepending an already-raw variable would just
duplicate it in the GP's input. If *every* variable is unreduced (`emb.z` is entirely raw
already), `extend_phase=true` is a no-op: a `@warn` fires and a plain (non-extended)
propagator is returned instead, exactly as if `extend_phase=false` had been passed. So
this method's caller must not assume the return type is always an `Extended*` one. This
bare `(z, y)` method has no `Embedding` in scope, so "reduced" is undefined. It always
prepends every row of `y`, unconditionally, regardless of what produced `z`.

`asinh::Bool=false` fits the GP(s) against `asinh(zscore(y))` instead of raw `y`. This is
a variance-stabilizing "warped GP" target transform (see the module docs / `Decoder`'s
`asinh` kwarg for the full rationale: unlike `log`/Box-Cox, `asinh` is defined for the
zero/negative values that `DeltaMode` increments can take). It is self-contained: it works
with or without an `Embedding` in scope (`Propagator(z, y; asinh=true)` needs no
`Embedding` at all), and is completely independent of any `asinh` used to fit `z`'s
`Embedding` — that choice only affects the *input* side (see `Propagator(emb, y; ...)`
below). When `true`, this returns a [`TransformedDataPropagator`](@ref) instead of the
usual concrete propagator type. Its predictions (`mean`/`var`/`std`/`rand`) are
automatically reported in native `y` units.

GP training: `noise::`[`NoiseModel`](@ref) (default [`Heteroscedastic`](@ref)`()`),
`θ_init`, `kernel`, `δ`, `δ_max`, `optimizer`, `backend`, `iterations`, `g_tol`,
`show_trace`.
"""
function Propagator(
        z::_Input,
        y::_Target;
        prop_mode::PropMode = JointMode(),
        extend_phase::Bool = false,
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        asinh::Bool = false,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false
)
    kw = (; vars,
        corr,
        vars_corr,
        asinh,
        Δt,
        noise,
        _gp_kw(; θ_init, kernel, δ, δ_max, optimizer,
            backend, iterations, g_tol, show_trace)...)
    extend_phase && return _extended_data_propagator(z, y; prop_mode, kw...)
    if prop_mode isa DeltaMode
        return DataDeltaPropagator(z, y; kw...)
    elseif prop_mode isa ValueMode
        return DataValuePropagator(z, y; kw...)
    else
        return JointDataPropagator(z, y; kw...)
    end
end

function Propagator(
        z::_Input;
        prop_mode::PropMode = JointMode(),
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false
)
    kw = (; corr,
        vars_corr,
        Δt,
        noise,
        _gp_kw(; θ_init, kernel, δ, δ_max, optimizer,
            backend, iterations, g_tol, show_trace)...)
    if prop_mode isa DeltaMode
        return PhaseDeltaPropagator(z; kw...)
    elseif prop_mode isa ValueMode
        return PhaseValuePropagator(z; kw...)
    else
        return JointPhasePropagator(z; kw...)
    end
end

"""
    Propagator(emb::Embedding, y; prop_mode=JointMode(), extend_phase=false, corr=false,
               asinh=nothing, …)

Convenience wrapper. It fits a data propagator using the phase coordinates from `emb` and
training data `y`. Nothing about how `emb` was fit (its own standardization, its own
`asinh`, …) feeds into how the returned propagator standardizes or transforms `y`. See
[`Propagator`](@ref)'s `z, y` method for what `extend_phase`/`asinh` actually do.

`extend_phase=true` here is not a blind forward to the `(z, y)` method. `emb.encoder`
records which original variables `emb.z` already carries raw/unreduced (untouched by
`reducer_delay`/`reducer_phase`). Only *that* subset — never the full `y` — is prepended,
so an already-raw variable is never duplicated between `emb.z` and the extended input
block. If `emb`'s encoder reduced nothing at all, `extend_phase=true` has nothing left to
prepend. In that case it's downgraded to `extend_phase=false` (with a `@warn`), and returns
a plain (non-extended) propagator instead of a degenerate `Extended*Propagator` with an
empty input block. So this method's return type is not guaranteed to be an `Extended*`
one, just because `extend_phase=true` was requested.

The one thing `emb` *does* set as a default: `asinh::Union{Nothing,Bool}=nothing`, left at
its default, mirrors `has_asinh(emb.encoder)`. Fitting `emb` with `asinh=true` means the
propagator's target uses it too, by default, with no extra flag to remember. Pass
`true`/`false` explicitly to override.

GP training kwargs: `noise::`[`NoiseModel`](@ref), `θ_init`,
`kernel`, `δ`, `δ_max`, `optimizer`, `backend`, `iterations`, `g_tol`, `show_trace`.
"""
function Propagator(
        emb::Embedding,
        y::_Target;
        prop_mode::PropMode = JointMode(),
        extend_phase::Bool = false,
        vars::Union{Int, AbstractVector{Int}, Nothing} = nothing,
        corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing,
        asinh::Union{Nothing, Bool} = nothing,
        Δt::Union{Int, AbstractVector{Int}} = 1,
        noise::NoiseModel = ImprovedMLHGP(),
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = Matern52Kernel(),
        δ::Real = 1.0e-9,
        δ_max::Real = 1.0e-3,
        optimizer = nothing,
        backend = nothing,
        iterations::Int = 1_000,
        g_tol::Real = 1.0e-6,
        show_trace::Bool = false
)
    asinh_target = isnothing(asinh) ? has_asinh(emb.encoder) : asinh
    gp_kw = _gp_kw(;
        θ_init, kernel, δ, δ_max, optimizer, backend, iterations, g_tol, show_trace)

    plain() = Propagator(emb.z, y;
        prop_mode, extend_phase = false, vars, corr, vars_corr,
        asinh = asinh_target, Δt, noise, gp_kw...)

    extend_phase || return plain()

    vars_extend = _reduced_vars(emb.encoder)
    if isempty(vars_extend)
        @warn "extend_phase=true has no effect for this Embedding: every input " *
              "variable already appears unreduced in the phase representation `emb.z` " *
              "— returning a plain (non-extended) propagator instead."
        return plain()
    end
    return _extended_data_propagator(emb.z, y;
        prop_mode, vars, vars_extend, corr, vars_corr, asinh = asinh_target, Δt, noise, gp_kw...)
end

function Propagator(emb::Embedding; corr::Union{Nothing, Bool, MultiOutput} = nothing,
        vars_corr::Union{Nothing, AbstractVector{Int}} = nothing, kwargs...)
    Propagator(emb.z; corr, vars_corr, kwargs...)
end

function JointExtendedDataPropagator(emb::Embedding, y::_Target; kwargs...)
    return Propagator(emb, y; prop_mode = JointMode(), extend_phase = true, kwargs...)
end
