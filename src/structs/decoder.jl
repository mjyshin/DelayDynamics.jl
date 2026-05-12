#===========#
#= Decoder =#
#===========#

struct Decoder{P, D}
    model::Predictor{1, P, D}

    function Decoder(model::Predictor{1, P, D}) where {P, D}
        new{P, D}(model)
    end
end

Base.size(::Decoder{P, D}) where {P, D} = (P, D)
Base.size(dec::Decoder, i::Int) = size(dec)[i]
