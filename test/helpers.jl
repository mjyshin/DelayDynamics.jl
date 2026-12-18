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

# Many trajectories of `rule` from `y0` over `0:horizon`, by the public SciML route:
# `solve(EnsembleProblem(DiscreteProblem(…)); …)`. `kw` goes to `solve` (`sampler`,
# `save_predictive`, `saveat`).
function rollout(
        rule, y0, horizon; trajectories = 1, rng = DelayDynamics.Random.default_rng(),
        z0 = nothing, filter_phase = true, yt = nothing,
        ensemble = DelayDynamics.SciMLBase.EnsembleSerial(), kw...)
    prob = DiscreteProblem(rule, y0, (0, horizon); z0, filter_phase, yt, rng = copy(rng))
    return solve(EnsembleProblem(prob), ensemble; trajectories, rng, kw...)
end

# The internal rollout engine of `n` trajectories (for tests of batching and threading);
# `kw` goes to `DiscreteProblem` (`z0`, `filter_phase`, `yt`)
function engine(rule, y0, n; rng = DelayDynamics.Random.default_rng(),
        ensemble = DelayDynamics.SciMLBase.EnsembleSerial(), kw...)
    DD_ = DelayDynamics
    prob = DiscreteProblem(rule, y0, 3; kw...)
    return DD_._reinit!(DD_._engine(prob, rng, ensemble, DD_._default_sampler());
        trajectories = n)
end
