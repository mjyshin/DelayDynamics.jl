#==============================#
#= Encode data to phase space =#
#==============================#

function encode(emb::PhaseEmbedding, Y::AbstractMatrix{<:Real})
    # (1) Standardization I: apply to ALL vars
    Y = !isnothing(emb.std_data) ?
        emb.dims_data == 1 ?
            StatsBase.transform(emb.std_data, Y[:])' :
        StatsBase.transform(emb.std_data, Y) :
    Y

    # (2) Delay embedding: Apply to EACH var in `vars`
    n = size(Y, 2) - (emb.d - 1)*emb.τ
    X = [i ∈ emb.vars ?
        delay(y, emb.d, emb.τ) :
    y[end-(n-1):end]' for (i, y) ∈ enumerate(eachrow(Y))]    # vector of matrices
    Y = Y[:, end-(n-1):end]

    # (3) Dimensionality reduction I: Apply to EACH var in `vars`
    if !(emb.type_vars == :none)
        for (n, i) ∈ enumerate(emb.vars)    # only var i ∈ vars
            X[i] = predict(emb.reduce_vars[n], X[i])
        end
    end
    X = vcat(X...)

    # (4) Standardization II: Apply to ALL vars
    if !isnothing(emb.std_vars) X = StatsBase.transform(emb.std_vars, X) end

    # (5) Dimensionality reduction II
    if !(emb.type_phase == :none) X = predict(emb.reduce_phase, X) end

    # (6) Standardization III
    if !isnothing(emb.std_phase) X = StatsBase.transform(emb.std_phase, X) end

    return vcat(Y, X)
end
encode(emb::PhaseEmbedding, y::AbstractVector{<:Real}) = encode(emb, y')
