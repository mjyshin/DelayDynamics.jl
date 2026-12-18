## Initialisation specs ##

"""
    AbstractInit

How a method initialises the embedding `Y`, passed as `init=…`. Each method follows its own
reference, so the same spec can mean different numbers for different methods; each method's
docstring says which specs it accepts and what they do.
"""
abstract type AbstractInit end

"""
    PCAInit()

Initialise `Y` from the PCA scores of the (preprocessed) data. [`PaCMAP`](@ref): `0.01 ×` the
scores (the reference default).
"""
struct PCAInit <: AbstractInit end

"""
    RandomInit()

Initialise `Y` from random draws of `fit`'s `rng`, as the method's reference does.
[`PaCMAP`](@ref): `1e-4 × N(0, 1)` (reference `Yinit="random"`).
"""
struct RandomInit <: AbstractInit end

"""
    GivenInit(Y0)

Initialise `Y` from `Y0` (`n_components × n`) unchanged.
"""
struct GivenInit{T <: AbstractFloat} <: AbstractInit
    Y0::Matrix{T}
end

"""
    ReferenceInit(Y0)

Initialise `Y` from `Y0` as the method's reference does with a user array.
[`PaCMAP`](@ref) (`Yinit=<array>`): z-score each row of `Y0` with the population std
(`corrected=false`), then scale by `1e-4`. A constant row becomes zeros.
"""
struct ReferenceInit{T <: AbstractFloat} <: AbstractInit
    Y0::Matrix{T}
end

"""
    SpectralInit()

Initialise `Y` from the leading non-trivial eigenvectors of the normalised graph Laplacian
([`UMAP`](@ref)'s default). The eigenvectors are deterministic and computed once in
[`prepare`](@ref); the noise is added per fit.
"""
struct SpectralInit <: AbstractInit end
