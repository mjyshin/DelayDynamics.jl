# Interop

Methods this package adds to functions owned by other packages (DynamicalSystemsBase,
SciML, AbstractGPs, Distributions, StatsBase). `@autodocs` can't find these, because each
function belongs to the other package, not to `DelayDynamics`.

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
