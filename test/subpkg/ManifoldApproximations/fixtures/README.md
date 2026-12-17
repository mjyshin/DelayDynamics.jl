# ManifoldApproximations reference fixtures

Every `.csv` here is **numeric output only** from a run of a reference implementation on a
fixed synthetic dataset. The parity tests in the folder above use them as ground truth.

| prefix | dataset | covered | reference | test |
|---|---|---|---|---|
| `pacmap_rng_*` | none (raw RNG streams) | the NumPy-legacy MT19937 port | `numpy.random.RandomState` 2.0.2 | `test_pacmap_rng_parity.jl` |
| `pacmap_pair_*`/`pacmap_grad_*`/`pacmap_snapshots_*`/`pacmap_lrt_*` | Swiss roll, first `N=300` rows | the PaCMAP loss/gradient kernel and weight schedule (bit-exact); the Adam trajectory (to a tolerance, see below) | `pacmap` 0.9.1 | `test_pacmap_optimizer_parity.jl` |
| `swissroll_x_ref.csv` | non-uniform Swiss roll, `N=1500`, `D=3` | input data only | none | `test_pacmap*.jl` |

No reference source is vendored here; only the numbers.

---

## `swissroll_x_ref.csv` — non-uniform Swiss roll

`N × 3`, points as rows (the tests call `permutedims` on load). **No RNG anywhere**, so the
file is bit-reproducible. The two intrinsic coordinates come from a 2-D Halton sequence in
bases 2 and 3:

- `s ∈ [0,1)`: position along the roll, pushed through the inverse CDF of
  `p(s) ∝ exp(-1.5·s)`.
- `v ∈ [0,1)`: position across the roll's height, uniform.
- Embedding: `t = 1.5π + 3π·s`, then `x = t·cos t`, `y = 10·v`, `z = t·sin t`.

Regenerate with plain Python 3:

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

---

## `pacmap_rng_*` — NumPy-legacy MT19937 parity

Validating this package's pair-sampling logic against the reference PaCMAP package's own
(NumPy-legacy-RNG-seeded) `random_state=` runs depends on a from-scratch, bit-exact Julia
port of NumPy's legacy `RandomState`'s Mersenne Twister, in
`test/subpkg/ManifoldApproximations/support/pacmap_python_parity_rng.jl`. It lives in `test/`, not as a shipped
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

The PaCMAP loss/gradient kernel (`_pacmap_grad!`) and 3-phase weight schedule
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
`ε̂ = ε/√(1-β2^t)`. `ManifoldApproximations` uses `Optimisers.Adam` and sets `ε̂` each step with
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
