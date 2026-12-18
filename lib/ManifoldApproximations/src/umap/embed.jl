## embed: the random stages ##

"""
    embed(m::UMAP, g::UMAPGraph, rng) -> (Y, diagnostics)

Add noise to the start layout (or draw a random one), scale each dimension to `[0, 10]`, and
run `g.n_epochs` epochs of per-edge SGD with negative samples from `rng`. There are no
diagnostics yet (an empty `NamedTuple`).
"""
function embed(m::UMAP, g::UMAPGraph, rng::AbstractRNG)
    Y = _umap_start(m, g, rng)
    _optimize_layout!(Y, Y, g.head, g.tail, size(g.X, 2), g.epochs_per_sample, g.a, g.b,
        rng, m.repulsion_strength, m.learning_rate, m.negative_sample_rate, g.n_epochs,
        true)
    return Y, NamedTuple()
end
