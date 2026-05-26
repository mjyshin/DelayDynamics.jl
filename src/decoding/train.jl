#========================#
#= Decoder constructor  =#
#========================#

"""
    Decoder(Z, Y; vars=1:size(Y, 2), heteroscedastic=true, …) -> Decoder

Train a [`Decoder`](@ref) from phase coordinates `Z` to data `Y`. One GP per
column of `Y` (each column is a data variable). `Z` and `Y` are accepted as
`StateSpaceSet` (samples × dims) or `Matrix` in `(samples × dims)` convention.
"""
function Decoder(
    Z::Union{StateSpaceSet, AbstractMatrix},
    Y::Union{StateSpaceSet, AbstractMatrix};
    vars::AbstractVector{Int} = 1:size(_dimsxsamples(Y), 1),
    heteroscedastic::Union{Bool, Symbol} = true,
    moment::Int = 2,
    θ_init::NamedTuple = NamedTuple(),
    kernel::Kernel = SEKernel(),
    δ::Real = 1e-12,
    δ_max::Real = 1e-3,
    progress::Bool = true,
    kwargs...,
)
    Zmat = _dimsxsamples(Z)
    Ymat = _align_yz(Zmat, _dimsxsamples(Y))
    model = _fit_predictor(Zmat, Ymat;
                           heteroscedastic=heteroscedastic, moment=moment,
                           θ_init=θ_init, kernel=kernel,
                           δ=δ, δ_max=δ_max, progress=progress, kwargs...)
    return Decoder(model, collect(vars))
end

function Decoder(
    Z::Union{StateSpaceSet, AbstractMatrix},
    y::AbstractVector{<:Real};
    vars::AbstractVector{Int} = [1],
    kwargs...,
)
    return Decoder(Z, reshape(y, :, 1); vars=vars, progress=false, kwargs...)
end
