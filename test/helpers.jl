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

# Short forms of the part training calls. `prop` and `dec` on phase points `z` (not an
# Embedding) fit the GP cores directly, with no transform, for tests of the cores.
fit_emb(y, d, τ = 1; kw...) = train(Embedding(d; τ, kw...), y)
fit_prop(emb::Embedding, y; kw...) = train(Propagator(; kw...), emb, y)
fit_prop(emb::Embedding; kw...) = train(Propagator(; space = PhaseSpace(), kw...), emb)
function fit_prop(z, y; extend_phase::Bool = false, kw...)
    DD_ = DelayDynamics
    spec = Propagator(; extend_phase, kw...)
    rows = extend_phase ? collect(axes(DD_._targets_to_colmajor(y), 1)) : nothing
    core = DD_._fit_from_data(spec.space, z, y; DD_._settings_kw(spec)...,
        idxs_extended = rows)
    return DD_._with_core(spec, core)
end
function fit_prop(z; kw...)
    DD_ = DelayDynamics
    spec = Propagator(; space = PhaseSpace(), kw...)
    core = DD_._fit_from_data(PhaseSpace(), z, nothing; DD_._settings_kw(spec)...,
        idxs_extended = nothing)
    return DD_._with_core(spec, core)
end
fit_dec(emb::Embedding, y; kw...) = train(Decoder(; kw...), emb, y)
fit_dec(z, y; kw...) = DelayDynamics._fit_decoder(Decoder(; kw...), z, y)

# Noise specs with DelayDynamics' default kernel, for short GP fits in tests
hom(; kw...) = Homoscedastic(; kernel = Matern52Kernel(), kw...)
iml(; kw...) = ImprovedMLHGP(; kernel = Matern52Kernel(), kw...)
