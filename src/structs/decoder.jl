#===========#
#= Decoder =#
#===========#

struct Decoder
    model::AbstractVector{<:AbstractGPs.PosteriorGP}
    θ::AbstractVector{<:NamedTuple}
    lml::AbstractVector{<:Real}
    kernel::Kernel
    dims_phase::Int
    function Decoder(
        model::AbstractVector{<:AbstractGPs.PosteriorGP},
        θ::AbstractVector{<:NamedTuple},
        lml::AbstractVector{<:Real},
        kernel::Kernel,
        dims_phase::Int
    )
        @assert length(model) == length(θ) == length(lml) "Model size mismatch."
        new(model, θ, lml, kernel, dims_phase)
    end
end
