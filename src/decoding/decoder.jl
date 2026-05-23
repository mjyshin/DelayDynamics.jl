#===========#
#= Decoder =#
#===========#

struct Decoder{P, D}
    model::Predictor{1, P, D}
    vars::AbstractVector{Int}

    function Decoder(model::Predictor{1, P, D}, vars::AbstractVector{Int}) where {P, D}
        @assert length(vars) == D "Model length mismatch."
        @assert length(unique(vars)) == D "Repeated variables."
        @assert issorted(vars) "Unordered variables."
        @assert all(vars .> 0) "Invalid variables."

        new{P, D}(model, vars)
    end
end

Base.size(::Decoder{P, D}) where {P, D} = (P, D)
Base.size(dec::Decoder, i::Int) = size(dec)[i]
