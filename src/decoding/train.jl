## Decoder constructor ##

"""
    Decoder(z, y; vars=nothing, method=:heteroscedastic, pca=false, …) -> Decoder

Train a [`Decoder`](@ref) from phase coordinates `z` to data `y`.
Fits one [`MIMOGaussianProcess`](@ref) mapping `P`-dimensional phase to `D` outputs.

`vars` selects which ambient data indices this decoder maps to (default: `1:D`
inferred from `y`). `z` and `y` are auto-aligned.

`method` and `pca` are forwarded to
`fit(GaussianProcess, z, Y; method, pca)` — see that function for options.
"""
function Decoder(
        z::_Input,
        y::_Target;
        vars::Union{AbstractVector{Int}, Nothing} = nothing,
        method::Symbol = :heteroscedastic,
        pca::Bool = false,
        θ_init::NamedTuple = NamedTuple(),
        kernel::Kernel = SEKernel(),
        δ::Real = 1.0e-12,
        δ_max::Real = 1.0e-3,
        kwargs...,
    )
    Z = _to_colmajor(z)
    Y = _align_yz(Z, _targets_to_colmajor(y))
    resolved_vars = isnothing(vars) ? collect(1:size(Y, 1)) : collect(vars)
    gp = fit(GaussianProcess, ColVecs(Z), ColVecs(Y); method, pca, θ_init, kernel, δ, δ_max, kwargs...)
    return Decoder(gp, resolved_vars)
end

"""
    Decoder(emb::Embedding, y; …) -> Decoder

Convenience wrapper. Equivalent to `Decoder(emb.z, y; …)`.
"""
Decoder(emb::Embedding, y::_Target; kwargs...) = Decoder(emb.z, y; kwargs...)
