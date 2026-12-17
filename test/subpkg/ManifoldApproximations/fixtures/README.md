# Shared input data

Input data used by the parity tests of more than one method. Each method's reference
outputs live in its own folder (`pacmap/fixtures`, `umap/fixtures`).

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
