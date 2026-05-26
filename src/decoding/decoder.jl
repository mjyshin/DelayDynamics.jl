#===========#
#= Decoder =#
#===========#

"""
    Decoder{T, P, D}

Maps phase-space coordinates back to the original data variables. Holds a
[`Predictor`](@ref) of shape `(D × 1)` — one GP per output variable, single
time lag — together with the data-row indices `vars` it decodes to.
"""
struct Decoder{T<:AbstractFloat, P, D}
    model::Predictor{T, P, D, 1}
    vars::Vector{Int}

    function Decoder(
        model::Predictor{T, P, D, 1},
        vars::AbstractVector{Int},
    ) where {T, P, D}
        length(vars) == D || throw(DimensionMismatch(
            "vars has length $(length(vars)) but decoder predicts D=$D outputs"
        ))
        length(unique(vars)) == D || throw(ArgumentError("Repeated variables."))
        issorted(vars) || throw(ArgumentError("Unordered variables."))
        all(vars .> 0) || throw(ArgumentError("Invalid variables."))

        new{T, P, D}(model, Vector{Int}(vars))
    end
end

Base.size(::Decoder{T, P, D}) where {T, P, D} = (P, D)
Base.size(dec::Decoder, i::Int) = size(dec)[i]
Base.eltype(::Decoder{T}) where {T} = T

MultivariateStats.indim(::Decoder{T, P}) where {T, P}    = P
MultivariateStats.outdim(::Decoder{T, P, D}) where {T, P, D} = D
