# VBDM reference fixtures

`circle_x_ref.csv`, `circle_psi_ref.csv`, `circle_lambda_ref.csv` are **numeric output only**
from running Tyrus Berry's reference `VBDM.m` (Octave) on a fixed synthetic dataset. They
exist to give `test_diffusion_maps.jl` a ground truth to check `fit(VariableBwDiffusionMap,
...)` against, independent of the paper-derivation cross-checks already in the source
comments.

## Why no `.m` source is vendored here

`github.com/tyrusberry/Diffusion-Forecast` has no LICENSE file, so its MATLAB source is not
redistributed in this repository — only the numbers produced by running it locally.

## Dataset

Non-uniformly sampled unit circle (Berry & Harlim 2016, ACHA, Fig. 6 setup):
`θ ~ q(θ) = (2 + cos θ)/(4π)` via inverse-CDF on a deterministic grid
`u_i = (i - 0.5)/N`, `i = 1..300`; embedded as `x = [cos θ, sin θ] ∈ ℝ²`.

`circle_x_ref.csv` is `N × 2` (points as rows, matching `VBDM.m`'s convention — transpose
before passing to `fit(VariableBwDiffusionMap, X, ...)`, which expects `n_in × n`).
`circle_psi_ref.csv` is `N × r`, `circle_lambda_ref.csv` is `r × 1`. Both have the trivial
(eigenvalue ≈ 1, constant eigenvector) leading pair already dropped, matching
`spectral_decomp`'s convention in `src/DiffusionMaps/fit.jl`.

See `circle_meta.txt` for the exact call parameters (`k`, `k0`, `r`, `operator`, `dim`, and
the resulting `epsilon`). `dim=1` (the true dimension of a circle) is passed explicitly
rather than auto-estimated, so the fixture isolates the core kernel/normalization recipe
(the part being validated) from BGH dimension-estimation noise, which is covered separately.
`operator=2` is `VBDM.m`'s Kolmogorov-backward / gradient-flow case (`c1=1`) — the only case
`BuildModelVBDM.m` ever runs, and this package's `α=-d/4` default.

## Regenerating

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
