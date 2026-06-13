#========================#
#= Decoder constructor  =#
#========================#

"""
    Decoder(z, y; vars=nothing, heteroscedastic=true, …) -> Decoder

Train a [`Decoder`](@ref) from phase coordinates `z` to data `y`. One GP per
output variable (column of the internal `(D × 1)` Predictor).

Accepts the same input forms as [`Predictor`](@ref):
- `StateSpaceSet` (preferred, no warning)
- `ColVecs` / `RowVecs` (preferred, no warning)
- `AbstractVector{<:AbstractVector}` (no warning)
- raw `AbstractMatrix` (dims × samples, emits an ambiguity warning)
- `AbstractVector{<:Real}` for `y` only (single-output, treated as `1 × N`)

`vars` selects which ambient data indices this decoder maps to (default: `1:D`
inferred from `y`). `z` and `y` are auto-aligned; a warning fires if sample
counts differ.
"""
function Decoder(
        z::_Input,
        y::_Target;
        vars::Union{AbstractVector{Int}, Nothing} = nothing,
        heteroscedastic::Union{Bool, Symbol} = true,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        progress::Bool = true,
        kwargs...,
    )
    Z = _to_colmajor(z)
    Y = _align_yz(Z, _targets_to_colmajor(y))
    resolved_vars = isnothing(vars) ? collect(1:size(Y, 1)) : collect(vars)
    model = _fit_predictor(
        Z, Y;
        heteroscedastic = heteroscedastic,
        θ_init = θ_init, kernel = kernel,
        δ = δ, δ_max = δ_max, progress = progress, kwargs...
    )
    return Decoder(model, resolved_vars)
end

"""
    Decoder(emb::Embedding, y; …) -> Decoder

Convenience wrapper. Equivalent to `Decoder(emb.z, y; …)`.
"""
Decoder(emb::Embedding, y::_Target; kwargs...) = Decoder(emb.z, y; kwargs...)
