module DelayDynamicsQuasiMonteCarloExt

using DelayDynamics: DelayDynamics, DelayDynamicalSystem, _QMCStream, _sampler_dimension,
                     _with_rng
using QuasiMonteCarlo: NoRand, SamplingAlgorithm, sample

function DelayDynamics._check_sampler(sampler::SamplingAlgorithm)
    hasproperty(sampler, :R) && sampler.R isa NoRand &&
        throw(ArgumentError(
            "sampler must be randomized, e.g. `SobolSample(R = OwenScramble(base = 2, pad = 32))`"))
    return sampler
end

# Trajectory `k` draws from column `k` of a fresh randomized point set. Each randomized point
# is uniform, so the first `n` of a power-of-2 set stay unbiased (Owen scrambling needs the
# power of 2).
function DelayDynamics._apply_sampler!(
        sys::DelayDynamicalSystem, sampler::SamplingAlgorithm, horizon::Integer)
    n = length(sys)
    ispow2(n) || @warn "A sampler gives its best accuracy with a power-of-2 number of " *
          "trajectories, got $n" maxlog=1
    d = _sampler_dimension(sys, horizon)
    d == 0 && return sys
    U = sample(nextpow(2, n), d, sampler)
    sys.p = [_with_rng(sys.p[k], _QMCStream(U[:, k], sys.p[k].rng)) for k in 1:n]
    return sys
end

end
