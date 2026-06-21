---
name: solution-type-refactor
description: Solution type hierarchy refactor — EnsembleDelaySolution, DataSolution/PhaseSolution, (D,n_t,n_traj) storage
metadata:
  type: project
---

New solution type hierarchy (completed 2026-06-21):

- `solve(prob_disc)` → `DelaySolution` (single trajectory)
- `solve(prob_ens)` / `trajectory(sys, h; trajectories=n)` → `EnsembleDelaySolution`
- `sol.y` on ensemble → `EnsembleDataSolution{T,D,R}`; on single → `DataSolution{T,D,R}`
- `sol.z` on ensemble → `EnsemblePhaseSolution{T,P,R}`; on single → `PhaseSolution{T,P,R}`
- `DelayEnsembleSolution` is a compat alias for `EnsembleDelaySolution`

Internal storage: `(D, n_t, n_traj)` — dims × time × trajectory (column-major, D varies fastest).
- `Array(sol.y)` is zero-copy with this layout
- `sol.y[k]` → `StateSpaceSet` (n_t × D, transpose of raw slab)
- `sol.y(t::Real)` floor-rounds to integer; `sol.y(t1:t2)` → zero-copy time-range view

**Why:** `Array(sol.y)` = `(dims, time, traj)` per user convention, zero-copy with (D,n_t,n_traj) storage.

wis.jl API: `wis(y_true::Matrix{Do×T}, traj::EnsembleDelaySolution; what=:y)` → `Do×T` matrix.
Internal `_traj_samples` uses `_ydata(traj)[var, t_idx, :]` (var first with new layout).

Type parameter names: `D` for data dim, `P` for phase dim (matches `PhaseDynamics{F,P,D,K}` and `StateSpaceSet{D,T}`).

**Ambiguity fix:** All `(s::Type)(t::Real)` floor-rounding overloads must include full type params `where {T,D,P,R}`, otherwise Julia sees them as bare UnionAll and raises a method ambiguity against the `Integer`-specific dispatch.
