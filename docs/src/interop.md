# Interop

Methods this package adds to generic functions owned by other packages
(DynamicalSystemsBase, SciML, AbstractGPs, Distributions, StatsBase) — these can't be
swept by an `@autodocs Modules=` filter, since the generic function itself belongs to the
other package, not to `DelayDynamics`.

```@docs
solve
reinit!
step!
trajectory
current_state
current_time
initial_state
initial_time
isdiscretetime
DynamicalSystem
indim
outdim
fit
predict
mean_and_var
mean_and_std
rand
cov
DiscreteProblem
EnsembleSummary
```
