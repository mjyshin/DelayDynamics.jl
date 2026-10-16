# Reference fixtures

Every `.csv` here is **numeric output only** from running a reference implementation on a
fixed synthetic dataset. They exist to give the parity tests a ground truth to check this
package's subpackages against, independent of the paper-derivation cross-checks already in
the source comments. Originally just the diffusion-map fixtures (`circle_*`/`swissroll_*`
below); `pacmap_*` covers `PaCMAPs`.

| prefix | manifold | kernel(s)/subpackage covered | reference(s) | test |
|---|---|---|---|---|
| `circle_*` | non-uniform unit circle, `N=300`, `d=1` | `VariableBandwidth` | `VBDM.m` (Octave) | `test_diffusion_maps_vbdm_parity.jl` |
| `swissroll_*` | non-uniform Swiss roll, `N=1500`, `d=2` | `FixedBandwidth`, `VariableBandwidth` | pyDiffMap 0.2.0.1, `VBDM.m` | `test_diffusion_maps_swissroll_parity.jl` |
| `pacmap_rng_*` | none (raw RNG streams) | `PaCMAPs`' NumPy-legacy MT19937 port | `numpy.random.RandomState` 2.0.2 | `test_pacmap_rng_parity.jl` |
| `pacmap_pair_*`/`pacmap_grad_*`/`pacmap_snapshots_*`/`pacmap_lrt_*` | non-uniform Swiss roll, first `N=300` rows | `PaCMAPs`' loss/gradient kernel and weight schedule (bit-exact); Adam trajectory (to a tolerance — see below) | `pacmap` 0.9.1 | `test_pacmap_optimizer_parity.jl` |
| `gp_v1_*` | none (format-1 `save_gp` file) | `HeteroscedasticGPs`' format-1 `load_gp` reader | this package before the GP type restructure | `test_heteroscedastic_gps.jl` |

Both sets follow the same recipe: recreate one example manifold in the reference language
and in Julia, run both on identical inputs with **identical neighbour semantics**, pin `ϵ`
(and `d`, where the reference exposes it) so the comparison isolates the kernel and
normalization recipe from bandwidth-selection differences, and compare the **generator**
eigenvalues `μ = (λ-1)/ϵ` rather than `λ` itself.

## Why no reference source is vendored here

`github.com/tyrusberry/Diffusion-Forecast` has no LICENSE file, so its MATLAB source is not
redistributed in this repository — only the numbers produced by running it locally. The
same numbers-only policy is applied to pyDiffMap, for consistency and because it is
`pip install`-able in one line.

---

## `circle_*` — non-uniform unit circle

Non-uniformly sampled unit circle (Berry & Harlim 2016, ACHA, Fig. 6 setup):
`θ ~ q(θ) = (2 + cos θ)/(4π)` via inverse-CDF on a deterministic grid
`u_i = (i - 0.5)/N`, `i = 1..300`; embedded as `x = [cos θ, sin θ] ∈ ℝ²`.

`circle_x_ref.csv` is `N × 2` (points as rows, matching `VBDM.m`'s convention — transpose
before passing to `fit(DiffusionMap, X, ...)`, which expects `n_in × n`).
`circle_psi_ref.csv` is `N × r`, `circle_lambda_ref.csv` is `r × 1`. Both have the trivial
(eigenvalue ≈ 1, constant eigenvector) leading pair already dropped, matching
`spectral_decomp`'s convention in `src/DiffusionMaps/fit.jl`.

See `circle_meta.txt` for the exact call parameters (`k`, `k0`, `r`, `operator`, `dim`, and
the resulting `epsilon`). `dim=1` (the true dimension of a circle) is passed explicitly
rather than auto-estimated, so the fixture isolates the core kernel/normalization recipe
(the part being validated) from BGH dimension-estimation noise, which is covered separately.
`operator=2` is `VBDM.m`'s Kolmogorov-backward / gradient-flow case (`c1=1`) — the only case
`BuildModelVBDM.m` ever runs, and this package's `α=-d/4` default.

### Regenerating

Requires Octave (or MATLAB) and a local clone of `github.com/tyrusberry/Diffusion-Forecast`
(for `VBDM.m` and its `knnCPU.m` helper, both under `DiffusionForecast/`). From a directory
containing those two files, run:

```octave
N = 300;
Ngrid = 200000;
theta_grid = linspace(0, 2*pi, Ngrid)';
q_grid = (2 + cos(theta_grid)) / (4*pi);
F_grid = cumtrapz(theta_grid, q_grid);
F_grid = F_grid / F_grid(end);
[F_uniq, iu] = unique(F_grid);
theta_uniq = theta_grid(iu);
u = ((1:N)' - 0.5) / N;
theta = interp1(F_uniq, theta_uniq, u);
x = [cos(theta), sin(theta)];

k = 30; k2 = 8; r = 3; nvars = r + 1; operator = 2; dim = 1;
[q, b, epsilon, peq, qest] = VBDM(x, k, k2, nvars, operator, dim);

bdiag = diag(b);
[~, order] = sort(bdiag, 'descend');
bdiag = bdiag(order);
q = q(:, order);
lambda_nontrivial = bdiag(2:end);
psi_nontrivial = q(:, 2:end);

dlmwrite('circle_x_ref.csv', x, 'precision', '%.15g');
dlmwrite('circle_psi_ref.csv', psi_nontrivial, 'precision', '%.15g');
dlmwrite('circle_lambda_ref.csv', lambda_nontrivial, 'precision', '%.15g');
```

This is a manual, one-off regeneration step — it is not run in CI, and CI has no Octave
dependency.

---

## `swissroll_*` — non-uniform Swiss roll

The same kind of fixture as `circle_*`, on a harder manifold, and against **both**
references at once: pyDiffMap for `FixedBandwidth` and `VBDM.m` for
`VariableBandwidth`. Neither implementation has ever been tuned against this dataset.

### Dataset

`swissroll_x_ref.csv` is `N × 3` (points as rows, the shared `VBDM.m`/pyDiffMap convention
— the Julia test calls `permutedims` on load). **No RNG anywhere**, so the file is
bit-reproducible from the recipe below.

The two intrinsic coordinates come from a 2-D **Halton (van der Corput) low-discrepancy
sequence** in bases 2 and 3. A low-discrepancy sequence, not a regular lattice: a lattice
would create massive k-NN distance ties, whose tie-break order differs between
implementations and would put a floor under the achievable agreement.

- `s ∈ [0,1)` — position along the roll, pushed through the inverse CDF of
  `p(s) ∝ exp(-1.5·s)`, so the roll is ~4.5× denser in `s` at the inner end.
- `v ∈ [0,1)` — position across the roll's height, uniform.
- Embedding: `t = 1.5π + 3π·s`, then `x = t·cos t`, `y = 10·v`, `z = t·sin t`.

Because the arc-length element is `√(1+t²) ≈ t`, the *surface* density varies as
`exp(-1.5s)/t`. Measured on the actual sample through the `k₀=8` pilot bandwidth, `ρ₀`
ranges over `0.383 … 2.378` (6.2× contrast), i.e. a **39× contrast in points per unit
area** — a genuine stress test for the variable-bandwidth kernel rather than a uniformly
sampled toy. The k-NN graph nevertheless follows the manifold: at `k=26` only 5 of 37 500
neighbour pairs have an intrinsic/ambient distance ratio above 2, so the graph does not
short-circuit between adjacent sheets of the roll (which are `2π ≈ 6.28` apart).

**Independent ground truth.** The roll is isometric to the flat rectangle
`[0, 89.06] × [0, 10]`, whose Neumann-Laplacian eigenvalues are `(mπ/L)² + (nπ/H)²`. The
first height mode is 79× the first along-roll mode, so the four leading non-trivial modes
are `m = 1,2,3,4`, `n = 0`, with eigenvalues in the ratio **1 : 4 : 9 : 16**. This is
implementation-independent and is what both references are sanity-checked against below.
It is *not* what the test asserts — see "Why the test compares absolute eigenvalues".

`swissroll_params.csv` (the intrinsic `s`, `v`) is deliberately **not** vendored: nothing
reads it, it is a diagnostic only.

### Reference 1 — pyDiffMap 0.2.0.1 (fixed bandwidth)

`swissroll_py_lambda_ref_a{0.5,1.0}.csv` (`r × 1`) and
`swissroll_py_psi_ref_a{0.5,1.0}.csv` (`N × r`), for the two `α` values.

The matching configuration was established by **reading**
`pydiffmap/{kernel,diffusion_map,utils}.py`, not guessed:

| pyDiffMap fact (source) | consequence for matching |
|---|---|
| `kernel.py:_parse_kernel_type` → `exp(-d²/(4·eps))`; ours is `exp(-d²/ϵ)` | `ϵ_julia = 4·eps_py` |
| `kernel.py:Kernel.fit` → `neigh.kneighbors_graph(Y=self.data, mode='distance')`. Passing `Y` explicitly makes sklearn **include the query point itself** at distance 0, stored as an explicit zero, which `compute()` maps to `exp(0)=1` | pyDiffMap's `k` includes self; ours does not ⇒ `k_py = n_neighbors + 1`. Verified empirically: `nnz == N·k` and `K.diagonal() == 1.0` exactly |
| `utils._symmetrize_matrix` default `mode='or'` = `0.5(K+Kᵀ+\|K-Kᵀ\|)` = elementwise `max(K,Kᵀ)` | exact match to our fixed-bandwidth `max.(K, K')` |
| `diffusion_map.py`'s α-normalization is **one-sided** (`K·D_α`, i.e. `K_ij q_j^{-α}`) then row-normalized; ours is the two-sided Coifman–Lafon form `q_i^{-α} K_ij q_j^{-α}` then row-normalized | **not a discrepancy**: `q_i^{-α}` is constant along row `i` and cancels exactly in the row normalization, so the Markov matrix `P` is identical |
| `_build_generator` → `L = (P-I)/eps_py`; `_make_diffusion_coords` → `eigs(L, which='LR')`, drops the top pair, sorts descending | `λ_P = 1 + eps_py·evals`, which is what the fixture stores and what `m.λ` holds; the same drop-trivial/sort convention as `spectral_decomp`; `evecs` are right eigenvectors of `P`, matching `m.Ψ` |

`neighbor_params={'algorithm': 'brute'}` is passed so the k-NN is exact and no tree
tie-breaking enters the comparison.

**Why `ϵ` is pinned, and why at this value.** pyDiffMap's own BGH auto-tuner
(`epsilon='bgh'`) picks `eps_py = 2⁻⁴ = 0.0625` here. Its *dimension* estimate is right
(`d̂ = 2.0`), but that bandwidth is degenerate for a **fixed**-bandwidth kernel under a 39×
density contrast: it gives eigenvalue-gap ratios `1 : 1.59 : 2.04 : 2.05` against the
analytic `1 : 4 : 9 : 16`, and its eigenvectors correlate with the true Fourier modes at
only `0.10 … 0.59` — the operator does not resolve the manifold at all. A sweep at `α=1`
(the density-independent Laplace–Beltrami case, where the analytic ratio applies):

```
eps_py  eps_jl | (1-λ)/(1-λ₁)                | |corr| with cos(mπu), m=1..4
0.0625  0.25   | 1.000  1.592  2.038  2.052  | 0.5936 0.1003 0.1154 0.4440   <- BGH's pick
0.25    1      | 1.000  3.803  8.419 14.831  | 0.9981 0.9949 0.9893 0.9782   <- pinned
0.5     2      | 1.000  3.989  8.938 15.983  | 0.9965 0.9757 0.9407 0.8935
1       4      | 1.000  4.200  9.443 16.838  | 0.9874 0.9080 0.7811 0.6312
```

`eps_py = 0.25` (`ϵ_julia = 1.0`, close to this package's own median-kNN-`d²` heuristic
value of 1.77) is therefore pinned on **both** sides. This is reported as a finding, not
worked around: it is an independent reason not to trust either library's *fixed*-bandwidth
auto-tuner on strongly non-uniform data.

### Reference 2 — `VBDM.m` (variable bandwidth)

`swissroll_vbdm_lambda_ref.csv` (`r × 1`) and `swissroll_vbdm_psi_ref.csv` (`N × r`), run
under GNU Octave 11.3.0.

**`VBDM.m` has no `ϵ` input, contrary to its own header comment.** Its signature is
`VBDM(x, k, k2, nvars, operator, dim)` and the header advertises
`%%% epsilon - optionally choose an arbitrary "global" epsilon`, but no such argument
exists — `VBDM.m:84-88` always runs its own BGH sweep. So `ϵ` cannot be pinned *into* the
reference. It is read *out* of it and pinned into the Julia call instead, which achieves
the same isolation. `dim` is likewise **omitted**, so `VBDM.m` estimates the intrinsic
dimension itself (`VBDM.m:48`), and that estimate is what gets pinned on the Julia side.
Unlike the circle fixture, then, this one exercises the reference's own `d̂`, and the test
additionally checks the fully automatic Julia path against both selected values.

What `VBDM.m` selected on this dataset (recorded in `swissroll_meta.txt`):

```
epsilon = 0.20306309908905909   (= 2^-2.3, on its own 2.^(-30:.1:10) grid)
eps0    = 0.53588673126814723   (pre-kernel / pilot bandwidth)
dim     = 1.7526548018523764  ->  alpha = -dim/4 = -0.43816370046309411
```

Reality check against the analytic `1 : 4 : 9 : 16`: `VBDM.m`'s `μ` ratios come out
`1 : 4.044 : 9.056 : 16.133`, agreeing to 1–2 %. The variable-bandwidth kernel handles the
39× density contrast substantially better than the fixed-bandwidth one
(`1 : 3.80 : 8.42 : 14.83`) at comparable bandwidth, which is exactly what it is for.

As with the circle fixture, `VBDM.m:118`'s `^(1/epsilon)` rescaling is **inverted** before
storing, so the file holds raw `λ = 1 + ϵμ` matrix eigenvalues in this package's
convention. The inversion is done as `1 + expm1(epsilon*log(b))`, not `b^epsilon`, so the
~1e-4 quantity `1-λ` keeps full relative precision instead of being a difference of two
numbers near 1.

### Regenerating

Three manual, one-off steps; none runs in CI, and CI needs neither Octave nor Python.

**1. The dataset** (plain Python 3, no dependencies):

```python
import math
N, LAM, T0, T1, H = 1500, 1.5, 1.5*math.pi, 4.5*math.pi, 10.0

def halton(i, base):                       # i-th (1-indexed) van der Corput element
    f, r = 1.0, 0.0
    while i > 0:
        f /= base; r += f * (i % base); i //= base
    return r

with open("swissroll_x_ref.csv", "w") as fh:
    for i in range(1, N + 1):
        u, v = halton(i, 2), halton(i, 3)
        s = -math.log(1.0 - u*(1.0 - math.exp(-LAM)))/LAM      # inverse CDF of exp(-LAM*s)
        t = T0 + (T1 - T0)*s
        fh.write("%.17g,%.17g,%.17g\n" % (t*math.cos(t), H*v, t*math.sin(t)))
```

**2. The pyDiffMap reference** (`python3 -m venv venv && ./venv/bin/pip install pydiffmap`
→ pydiffmap 0.2.0.1, numpy 2.0.2, scipy 1.13.1, scikit-learn 1.6.1):

```python
import numpy as np
from pydiffmap.diffusion_map import DiffusionMap

X = np.loadtxt("swissroll_x_ref.csv", delimiter=",")     # N x 3, points as ROWS
K_PY, EPS_PY, R = 26, 0.25, 4                            # k INCLUDES self; eps PINNED

for alpha in (0.5, 1.0):
    dm = DiffusionMap.from_sklearn(
        alpha=alpha, k=K_PY, kernel_type="gaussian", epsilon=EPS_PY, n_evecs=R,
        bandwidth_type=None, bandwidth_normalize=False,
        neighbor_params={"algorithm": "brute"},          # exact kNN, no tree tie-breaking
    )
    dm.fit(X)
    assert dm.epsilon_fitted == EPS_PY
    lam_P = 1.0 + EPS_PY * dm.evals                      # Markov eigenvalues of P
    tag = "a%.1f" % alpha
    np.savetxt("swissroll_py_lambda_ref_%s.csv" % tag, lam_P, delimiter=",", fmt="%.17g")
    np.savetxt("swissroll_py_psi_ref_%s.csv" % tag, dm.evecs, delimiter=",", fmt="%.17g")
```

**3. The `VBDM.m` reference** (Octave, from a directory containing `VBDM.m` and
`knnCPU.m`; `QT_QPA_PLATFORM=offscreen octave-cli --quiet` if a headless Octave refuses to
start):

```octave
x = dlmread('swissroll_x_ref.csv', ',');
k = 26; k2 = 8; r = 4; nvars = r + 1; operator = 2;   % dim OMITTED: VBDM.m estimates it
[q, b, epsilon, peq, qest] = VBDM(x, k, k2, nvars, operator);

bdiag = diag(b);
[~, order] = sort(bdiag, 'descend');
bdiag = bdiag(order);
q = q(:, order);

% Invert VBDM.m:118's b -> b^(1/epsilon) rescaling back to the raw 1+eps*mu convention.
% expm1/log, not b^epsilon, so the tiny quantity 1-lambda keeps full relative precision.
lambda_raw = 1 + expm1(epsilon .* log(bdiag));

dlmwrite('swissroll_vbdm_lambda_ref.csv', lambda_raw(2:end), 'precision', '%.17g');
dlmwrite('swissroll_vbdm_psi_ref.csv',    q(:, 2:end),       'precision', '%.17g');

% VBDM.m does not RETURN dim, so recompute it with VBDM.m's own lines 29-49 to pin it
% into Julia (this is where swissroll_meta.txt's dim= and alpha= come from).
[dd, inds] = knnCPU(x, x, k);
epss = 2.^(-30:.1:10);
rho0 = sqrt(mean(dd(:,2:k2).^2, 2));
dt = dd.^2 ./ (repmat(rho0,1,k) .* rho0(inds));
for i = 1:length(epss)
    dpreGlobal(i) = sum(sum(exp(-dt./(2*epss(i))))) / (size(x,1)*k);
end
[maxval, maxind] = max(diff(log(dpreGlobal))./diff(log(epss)));
printf('epsilon=%.17g eps0=%.17g dim=%.17g\n', epsilon, epss(maxind), 2*maxval);
```

### Why the test compares absolute eigenvalues, never ratios

`test_diffusion_maps_swissroll_parity.jl` asserts **absolute** agreement with the reference
`μ`, and that assertion must not be relaxed into a ratio, shape, or embedding-geometry
check. The reason is a concrete measurement, not a preference.

The defect this fixture was built to catch — a missing kernel self-loop `K(xᵢ,xᵢ)=1` —
biased the generator eigenvalues by 45–58 % (fixed bandwidth) and 30 % (variable
bandwidth). But removing the self-loop is close to a uniform rescale of the spectrum, so it
perturbs the `O(ϵ)` finite-bandwidth bias term in a way that, at this `ϵ`, partly cancels
it. The buggy fixed-bandwidth code at `α=1.0` produced `μ` **ratios** of
`1 : 4.12 : 9.40 : 16.90` — *closer* to the analytic `1 : 4 : 9 : 16` than the correct
code's `1 : 3.80 : 8.42 : 14.83`, while being 58 % wrong in absolute terms.

So every ratio-, shape- or geometry-based test would have passed on the buggy code, and one
of them (`test_diffusion_maps_analytic.jl`'s eigenvalue-ratio checks) was slightly
*happier* with it. The absolute cross-implementation comparison is the only thing in this
repository that catches this class of bug.

### Measured agreement

Max relative error on `μ = (λ-1)/ϵ` over the four leading non-trivial modes, current code
against each reference, and against the same code with the kernel self-loop removed:

| kernel | reference | with the bug | current |
|---|---|---|---|
| `FixedBandwidth`, `α=0.5` | pyDiffMap | 50.0 % | 1.0e-11 |
| `FixedBandwidth`, `α=1.0` | pyDiffMap | 58.4 % | 1.4e-11 |
| `VariableBandwidth` | `VBDM.m` | 29.8 % | 5.6e-12 |

Sign-matched relative error on `Ψ` is ≤ 2.3e-9 in all three cases (the first three modes
agree to 1e-12; the ~2e-9 floor is `spectral_decomp`'s `tol=1e-10` ARPACK convergence
tolerance on the fourth, smallest-gap mode), and the principal angles between the two
4-dimensional eigenvector subspaces are 0 to within 3e-6 degrees. That is three languages
and three unrelated sparse-eigensolver stacks (Julia + Arpack.jl, Python +
`scipy.sparse.linalg`, Octave + ARPACK) computing the same operator to floating-point
associativity. The test's `rtol = 1e-3` therefore carries ~10⁸ of headroom against
platform and BLAS variation while remaining ~300× tighter than the smallest bias it must
catch.

---

## Neighbour-count convention (read before comparing `k` across implementations)

**Both** references count the query point itself as one of its own `k` neighbours; this
package does not.

- `VBDM.m` calls `knnCPU(x, x, k)`, which returns the query point in column 1 at distance 0.
- pyDiffMap calls `neigh.kneighbors_graph(Y=self.data, mode='distance')`; passing `Y`
  explicitly makes sklearn include the query point, stored as an explicit zero.
- This package's `n_neighbors` counts genuine neighbours only — `fit` uses
  `NearestNeighbors.allknn`, which excludes each point from its own neighbour list **by
  index**.

So `circle_meta.txt`'s `k = 30` corresponds to `n_neighbors = 29`, and `swissroll_meta.txt`'s
`k = 26` corresponds to `n_neighbors = 25`; those are the values the tests pass. The
fixtures are deliberately *not* regenerated at `k+1`: recording each reference's own
parameter and translating at the call site keeps this file, the `*_meta.txt` files, and the
reference implementations in agreement. Measured cost of getting it wrong: ~1.1e-4 in `1-λ`
on the circle and ~4 % in `μ` on the Swiss roll — small enough to be mistaken for
tolerance, large enough to mask a later regression.

---

## `pacmap_rng_*` — NumPy-legacy MT19937 parity

Validating this package's pair-sampling logic against the reference PaCMAP package's own
(NumPy-legacy-RNG-seeded) `random_state=` runs depends on a from-scratch, bit-exact Julia
port of NumPy's legacy `RandomState`'s Mersenne Twister, in
`test/subpkg/support/pacmap_python_parity_rng.jl`. It lives in `test/`, not as a shipped
`random_state=` kwarg, because the reference's approximate k-NN, randomized SVD and Adam ε
differ from this package's, so no seed could reproduce a whole Python run; the port checks
pair sampling only. These
fixtures are the ground truth for the port alone, checked in isolation from anything
PaCMAP-specific (no pairs, no embedding, no k-NN) — deliberately, so a failure here can never
be confused with a PaCMAP algorithm bug.

`pacmap_rng_double_ref.csv` (`1000 × 5`): `RandomState(seed).random_sample(1000)` for
`seed ∈ {0, 1, 42, 12345, 2^31-1}`, one column per seed in that order.

`pacmap_rng_randint_ref.csv` (`2000 × 50`): `RandomState(seed).randint(0, high, 2000)` for
`high ∈ {6, 15, 16, 17, 255, 256, 257, 300, 1500, 65537}` × the same 5 seeds. Column order is
**bounds outer, seeds inner** — column index `= bound_idx*5 + seed_idx` (0-based) — matching
`test_pacmap_rng_parity.jl`'s `_BOUNDS`/`_SEEDS` constants exactly; changing either list on
one side without the other silently misaligns every column.

Why `K=2000` for the integer draws and `K=1000` for the doubles: MT19937 regenerates its
624-word state after every 624 raw draws (doubles consume 2 words each, so 1000 doubles is
already 2000 words). Both counts cross that regeneration boundary at least 3 times — this is
what a too-small draw count would miss entirely: PaCMAP's own real usage never asks for more
than ~10 draws per reseed (6 for a mid-near candidate set, a handful more for further-point
rejection retries), so a bug in the twist-regeneration logic specifically would pass every
realistic PaCMAP-shaped check and only show up here.

Why these particular bounds: `6`, `300`, `1500` are realistic PaCMAP call shapes (mid-near
candidate count; typical dataset sizes). `15/16/17` and `255/256/257` straddle powers of two,
which is what catches a mask-width-by-one-bit error in the bounded-draw rejection sampler —
the classic place this kind of port goes wrong (mask the *low* bits of the drawn word, not
shift off the high bits). `65537` sits just above `2^16`, forcing a ~50% rejection rate and
exercising the reject-and-redraw loop heavily rather than only its fast path.

### Regenerating

Manual, one-off; requires only `numpy` (no `numba`, no `pacmap` — the RNG algorithm itself is
independent of both, and is verified against NumPy directly). Not run in CI.

```python
import numpy as np

SEEDS = [0, 1, 42, 12345, 2**31 - 1]
BOUNDS = [6, 15, 16, 17, 255, 256, 257, 300, 1500, 65537]

doubles = np.empty((1000, len(SEEDS)))
for c, s in enumerate(SEEDS):
    doubles[:, c] = np.random.RandomState(s).random_sample(1000)
np.savetxt("pacmap_rng_double_ref.csv", doubles, fmt="%.17g", delimiter=",")

cols = [np.random.RandomState(s).randint(0, b, size=2000) for b in BOUNDS for s in SEEDS]
np.savetxt("pacmap_rng_randint_ref.csv", np.array(cols).T, fmt="%d", delimiter=",")
```

Generated and verified against `numpy` 2.0.2. All 5×1000 double draws and 50×2000 bounded
integer draws matched Julia's `NumpyLegacyMT19937` exactly (`test_pacmap_rng_parity.jl`,
107/107 checks passing) — this is a true bit-exact port, not a tolerance-based comparison;
there is no measured-agreement table for this fixture because there is nothing to tolerate.

---

## `pacmap_pair_*` / `pacmap_grad_*` / `pacmap_snapshots_*` / `pacmap_lrt_*` — loss/gradient,
weight-schedule and Adam-trajectory parity

`PaCMAPs`' loss/gradient kernel (`_pacmap_grad!`) and 3-phase weight schedule
(`_phase_weights`) are checked bit-for-bit against the installed reference `pacmap` package
directly — no k-NN autodiff involved (Julia's exact search and the reference's approximate
ANN autodiff are not comparable bit-for-bit; see `test_pacmap_pairs_parity.jl`, not this
section, for that). The Adam trajectory is checked to a tolerance, not bit for bit — see below.

Dataset: first `N=300` rows of the already-checked-in `swissroll_x_ref.csv` (`D=3`). Fit with
`pacmap.PaCMAP(n_neighbors=10, MN_ratio=0.5, FP_ratio=2.0, lr=1.0, num_iters=(100,100,250),
apply_pca=True, distance='euclidean', random_state=20260525, intermediate=True,
intermediate_snapshots=[0,10,30,60,100,120,140,170,200,250,300,350,450])`.

`pacmap_pair_{neighbors,mn,fp}_ref.csv`: the reference's own `pair_neighbors`/`pair_MN`/
`pair_FP` from that fit (0-based COO, `random_state`-seeded so the MN/FP sampling is the
reference's own reproducible path). Used to construct a `PaCMAPPairs` that bypasses Julia's
own graph construction, isolating the kernel/schedule from the (unavoidably non-bit-portable)
k-NN autodiff.

`pacmap_snapshots_ref.csv`: 13 stacked `N×2` embedding blocks at the fit's own
`intermediate_snapshots` checkpoints; block 1 is `Y0` (already `0.01`-scaled PCA init).
Blocks 2–13 are the Adam trajectory test's targets.

`pacmap_grad_ref.csv`: `pacmap_grad(Y0, pair_neighbors, pair_MN, pair_FP, w_NB, w_MN, w_FP)`
called directly (bypassing the fit loop entirely), once per schedule phase's weight triple
— `(2,1000,1)`, `(3,3,1)`, `(1,0,1)`. Each block is `(N+1)×2`; row `N+1` is the reference's
own loss-hijacked row (`grad[-1,0] = loss.sum()`), not a gradient row.

`pacmap_lrt_ref.csv`: optional; **not used** by any test (see below) — kept as a byte-exact
`lr_t` reference in case bit-exact Adam parity is revisited later. Generation note for
whoever regenerates it: `lr_t` must be extracted from a Numba-**compiled** replica of
`update_embedding_adam`'s `lr_t` line (same argument types, `f4,f4,f4,i4`) — a naive
`float(beta2) ** (itr+1)` hand-computed in plain Python widens to float64 *before*
exponentiating, but the reference computes `beta ** (itr+1)` as a binary exponentiation
(repeated squaring) **entirely in float32 precision**, widening only the final scalar. A
plain-Python hand computation gets this wrong (differs by ~1e-6 relative by `itr≈100`) and
this mistake was made once already while building this fixture — regenerate via the
`_lr_t_calc` `@numba.njit` helper in the recipe below, not a hand-rolled formula.

**Why the Adam step is checked to a tolerance, not bit for bit**: the reference Adam folds
bias correction into the learning rate, `lr_t = lr·√(1-β2^t)/(1-β1^t)`, with `ε` outside the
square root. That is Kingma & Ba's (2015, §2) "efficient version", with effective
`ε̂ = ε/√(1-β2^t)`. `PaCMAPs` uses `Optimisers.Adam` and sets `ε̂` each step with
`Optimisers.adjust!`. Without that, the trajectory differs from these snapshots by up to ~2%;
with it, by ≤ ~2e-4. The rest of the gap is Numba's float32 promotion pattern, down to the
bit order of its `β^t` repeated squaring (Julia's `^(::Float32,::Integer)` diverges by
`itr≈5`). Matching that is not worth a hand-rolled optimizer.

### Regenerating

Manual, one-off; requires `pacmap`, `numba`, and `scikit-learn` in addition to `numpy`. Not
run in CI.

```python
import os
os.environ["NUMBA_NUM_THREADS"] = "1"   # MUST precede `import numba`/`import pacmap` — pins
                                         # thread count for the several genuinely-parallel
                                         # reference functions this recipe calls (not
                                         # specifically pacmap_grad, which is serial regardless)
import numpy as np, numba, math, pacmap
import pacmap.pacmap as pm

SEED, N = 20260525, 300
X = np.loadtxt("swissroll_x_ref.csv", delimiter=",")[:N].astype(np.float32)

# A FRESH instance per fit — decide_num_pairs mutates self.n_neighbors in place.
r = pacmap.PaCMAP(n_components=2, n_neighbors=10, MN_ratio=0.5, FP_ratio=2.0, lr=1.0,
                  num_iters=(100, 100, 250),  # NOT the int 450 — see the num_iters note below
                  apply_pca=True, distance="euclidean", random_state=SEED,
                  intermediate=True,
                  intermediate_snapshots=[0,10,30,60,100,120,140,170,200,250,300,350,450])
Ys = r.fit_transform(X)

np.savetxt("pacmap_pair_neighbors_ref.csv", r.pair_neighbors, fmt="%d", delimiter=",")
np.savetxt("pacmap_pair_mn_ref.csv", r.pair_MN, fmt="%d", delimiter=",")
np.savetxt("pacmap_pair_fp_ref.csv", r.pair_FP, fmt="%d", delimiter=",")
np.savetxt("pacmap_snapshots_ref.csv", np.concatenate(list(Ys)), fmt="%.9g", delimiter=",")

Y0 = np.ascontiguousarray(Ys[0], dtype=np.float32)
blocks = [pm.pacmap_grad(Y0, r.pair_neighbors, r.pair_MN, r.pair_FP,
                         np.float32(w_nb), np.float32(w_mn), np.float32(w_fp))
          for (w_nb, w_mn, w_fp) in [(2.0,1000.0,1.0),(3.0,3.0,1.0),(1.0,0.0,1.0)]]
np.savetxt("pacmap_grad_ref.csv", np.concatenate(blocks), fmt="%.9g", delimiter=",")

@numba.njit("f8(f4,f4,f4,i4)", nogil=True)
def _lr_t_calc(beta1, beta2, lr, itr):    # NOT a hand-computed formula — see the note above
    return lr * math.sqrt(1.0 - beta2 ** (itr + 1)) / (1.0 - beta1 ** (itr + 1))

beta1, beta2, lr = np.float32(0.9), np.float32(0.999), np.float32(1.0)
lr_t = np.array([_lr_t_calc(beta1, beta2, lr, itr) for itr in range(450)])
np.savetxt("pacmap_lrt_ref.csv", lr_t, fmt="%.17g")
```

**`num_iters` note.** Pass the tuple `(100, 100, 250)` explicitly, not the int `450`. The
reference's own int-to-tuple conversion is `num_iters if hasattr(num_iters, "__len__") else
(100, 100, num_iters)` — an int `k` gives `(100, 100, k)`, total `200+k`, **not** `(100, 100,
k-200)` as an earlier pass of this investigation assumed before reading `PaCMAP.__init__`
directly.

Generated and verified against `pacmap` 0.9.1, `numba` 0.60.0, `numpy` 2.0.2, `scikit-learn`
1.6.1. `_pacmap_grad!`'s output matched the reference's `pacmap_grad` **bit-for-bit** across
all three schedule phases (`test_pacmap_optimizer_parity.jl`); `_phase_weights` matched at
every phase boundary including the `12.97` (not `3.0`) phase-1 endpoint. The reference's own
loss accumulator (Float32, summed over ~3000+ pair contributions) loses enough precision at
this scale to disagree with Julia's deliberately-Float64 loss sum in its last couple of
significant figures (e.g. `3695.4055` vs. the reference's `3695.45`) — expected, not a defect;
compared at `rtol=1e-3`, not bit-exact.

## Follow-up work (needs Octave and Python; not a blocker for CI)

The two fixture sets now cover both kernels, two manifolds (`d=1` and `d=2`), both
references, and — through the Swiss roll — the fully automatic BGH path for `ϵ`, `ϵ₀` and
`d̂`. The remaining gaps, in rough priority order:

1. **A non-compact manifold.** Both fixtures are closed manifolds with no boundary. Berry &
   Harlim (2016)'s non-compact examples are where the `β` exponent and the `α = -d/4`
   default do the most work, and neither fixture separates a wrong `β` from a wrong `α`.
2. **The Nyström out-of-sample path.** Both fixtures check `fit` only. `predict` on unseen
   points has no cross-implementation reference at all; `VBDM.m` has no out-of-sample mode,
   so pyDiffMap (`dm.transform`) would have to be the reference.

---

## `gp_v1_*` — format-1 GP file

`gp_v1_residual_pca.jld2` is a `ResidualPCAGP` (`ImprovedMLHGP` noise, `P=2`, `D=3`, `n=50`)
written by `save_gp` in serialization format 1, before the GP type restructure. Its data are
`rng = MersenneTwister(4)`, `X = randn(rng, 2, 50)`, `Y = [sin(2x₁); cos(x₂); x₁x₂] .+
(0.1 .+ 0.3|x₁|) .* randn(rng, 3, 50)`, fit with `iterations = 20`. The query points are the
next draw, `Xq = randn(rng, 2, 7)`, stored in `gp_v1_residual_pca_xq.csv` (2×7) because the
`MersenneTwister` stream differs between Julia versions (1.10 and 1.13 give different `Xq`).
`gp_v1_residual_pca_ref.csv` holds the fitted model's
`vec(mean(gp(Xq)))` (row 1) and `vec(var(gp(Xq)))` (row 2), from the same code before the file
was saved.
