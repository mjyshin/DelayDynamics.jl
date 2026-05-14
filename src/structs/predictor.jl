#==============================#
#= Homoscedastic GP predictor =#
#==============================#

abstract type Predictor{N, P, D, T} end

Base.ndims(::Predictor{N, P, D, T}) where {N, P, D, T} = N
Base.size(::Predictor{N, P, D, T}) where {N, P, D, T} = (P, D, T)
Base.size(model::Predictor, i::Int) = size(model)[i]

struct HomoscedasticGP{N, P, D, T} <: Predictor{N, P, D, T}
    ρ::Union{AbstractGPs.PosteriorGP, AbstractVecOrMat{<:AbstractGPs.PosteriorGP}}
    θ::Union{NamedTuple, AbstractVecOrMat{<:NamedTuple}}
    lml::Union{Real, AbstractVecOrMat{<:Real}}
    kernel::Kernel

    function HomoscedasticGP{N, P, D, T}(
        ρ::Union{AbstractGPs.PosteriorGP, AbstractVecOrMat{<:AbstractGPs.PosteriorGP}},
        θ::Union{NamedTuple, AbstractVecOrMat{<:NamedTuple}},
        lml::Union{Real, AbstractVecOrMat{<:Real}},
        kernel::Kernel
    ) where {N, P, D, T}
        @assert ndims(lml) == N "Model size mismatch."
        @assert size(lml, 1) == D "Data dimension mismatch."
        if N == 0
            @assert ρ isa AbstractGPs.PosteriorGP "Model size mismatch."
            @assert θ isa NamedTuple "Model size mismatch."
            @assert length(ρ.data.x[1]) == P "Phase dimension mismatch."
        else
            @assert size(ρ) == size(θ) "Model size mismatch."
            @assert all(length.([f.data.x[1] for f ∈ ρ]) .== P) "Phase dimension mismatch."
        end

        new{N, P, D, T}(ρ, θ, lml, kernel)
    end
end
HomoscedasticGP(
    ρ::AbstractGPs.PosteriorGP,
    θ::NamedTuple,
    lml::Real,
    kernel::Kernel
) = begin
    P = length(ρ.data.x[1])
    HomoscedasticGP{0, P, 1, 1}(ρ, θ, lml, kernel)
end
HomoscedasticGP(
    ρ::AbstractVector{<:AbstractGPs.PosteriorGP},
    θ::AbstractVector{<:NamedTuple},
    lml::AbstractVector{<:Real},
    kernel::Kernel
) = begin
    P = length(ρ[1].data.x[1])
    D = length(lml)
    HomoscedasticGP{1, P, D, 1}(ρ, θ, lml, kernel)
end
HomoscedasticGP(
    ρ::AbstractMatrix{<:AbstractGPs.PosteriorGP},
    θ::AbstractMatrix{<:NamedTuple},
    lml::AbstractMatrix{<:Real},
    kernel::Kernel
) = begin
    P = length(ρ[1, 1].data.x[1])
    D, T = size(lml)
    HomoscedasticGP{2, P, D, T}(ρ, θ, lml, kernel)
end
HomoscedasticGP(models::AbstractVector{<:HomoscedasticGP{0, P, D, 1}}) where {P, D} = begin
    @assert (isone ∘ length ∘ unique)(getfield.(models, :kernel))
    HomoscedasticGP(
        getfield.(models, :ρ),
        getfield.(models, :θ),
        getfield.(models, :lml),
        models[1].kernel
    )
end
HomoscedasticGP(models::AbstractVector{<:HomoscedasticGP{1, P, D, 1}}) where {P, D} = begin
    @assert (isone ∘ length ∘ unique)(getfield.(models, :kernel))
    HomoscedasticGP(
        hcat(getfield.(models, :ρ)...),
        hcat(getfield.(models, :θ)...),
        hcat(getfield.(models, :lml)...),
        models[1].kernel
    )
end


#================================#
#= Heteroscedastic GP predictor =#
#================================#

struct HeteroscedasticGP{N, P, D, T} <: Predictor{N, P, D, T}
    trend::HomoscedasticGP{N, P, D, T}
    noise::HomoscedasticGP{N, P, D, T}
    v::Int

    function HeteroscedasticGP(
        trend::HomoscedasticGP{N, P, D, T},
        noise::HomoscedasticGP{N, P, D, T},
        v::Int
    ) where {N, P, D, T}
        @assert v > 0 "Invalid moment."

        new{N, P, D, T}(trend, noise, v)
    end
end
HeteroscedasticGP(models::AbstractVector{<:HeteroscedasticGP}) = begin
    @assert (isone ∘ length ∘ unique)(getfield.(models, :v))
    HeteroscedasticGP(
        HomoscedasticGP(getfield.(models, :trend)),
        HomoscedasticGP(getfield.(models, :noise)),
        models[1].v
    )
end


#============================#
#= GP predictor constructor =#
#============================#

Predictor(models::AbstractVector{<:HomoscedasticGP}) = HomoscedasticGP(models)
Predictor(models::AbstractVector{<:HeteroscedasticGP}) = HeteroscedasticGP(models)

Base.length(::Predictor{N, P, D, T}) where {N, P, D, T} = N == 0 ? 1 : N == 1 ? T : D
