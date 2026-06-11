#========================#
#= Decoder constructor  =#
#========================#

"""
    Decoder(Z, Y; vars=nothing, heteroscedastic=true, …) -> Decoder

Train a [`Decoder`](@ref) from phase coordinates `Z` to data `Y`. One GP per
output variable (column of the internal `(D × 1)` Predictor).

Accepts the same input forms as [`Predictor`](@ref):
- `StateSpaceSet` (preferred, no warning)
- `ColVecs` / `RowVecs` (preferred, no warning)
- `AbstractVector{<:AbstractVector}` (no warning)
- raw `AbstractMatrix` (dims × samples, emits an ambiguity warning)
- `AbstractVector{<:Real}` for `Y` only (single-output, treated as `1 × N`)

`vars` selects which ambient data indices this decoder maps to (default: `1:D`
inferred from `Y`). `Z` and `Y` are auto-aligned; a warning fires if sample
counts differ.
"""
function Decoder(
        Z::_Input,
        Y::_Target;
        vars::Union{AbstractVector{Int}, Nothing} = nothing,
        heteroscedastic::Union{Bool, Symbol} = true,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        progress::Bool = true,
        kwargs...,
    )
    Zmat = _to_colmajor(Z)
    Ymat = _align_yz(Zmat, _targets_to_colmajor(Y))
    resolved_vars = isnothing(vars) ? collect(1:size(Ymat, 1)) : collect(vars)
    model = _fit_predictor(
        Zmat, Ymat;
        heteroscedastic = heteroscedastic,
        θ_init = θ_init, kernel = kernel,
        δ = δ, δ_max = δ_max, progress = progress, kwargs...
    )
    return Decoder(model, resolved_vars)
end
