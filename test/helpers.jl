# Train a `DelayMap` from the descriptions' keywords grouped by part: shared keywords at the
# top level, one `NamedTuple` per part
function fit_map(y, d, τ = 1; transform = nothing, bound = nothing, space = DataSpace(),
        predict = nothing, embedding = (;), propagator = (;), decoder = (;))
    emb = Embedding(d; τ, transform, bound, embedding...)
    rule = space isa DataSpace ?
           DelayMap(emb, Propagator(; space, predict, propagator...)) :
           DelayMap(emb, Propagator(; space, propagator...), Decoder(; predict, decoder...))
    return train(rule, y)
end
