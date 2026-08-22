# DelayDynamics

[![Build Status](https://github.com/mjyshin/DelayDynamics.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/mjyshin/DelayDynamics.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://mjyshin.github.io/DelayDynamics.jl/dev)

This Julia package generates an ensemble of forecast trajectories from time-series data. It
encodes a time series into phase space via delay embedding and dimensionality reduction,
then propagates trajectories forward with a stochastic model. See the
[documentation](https://mjyshin.github.io/DelayDynamics.jl/dev) for the background and a
full usage guide.

## Installation

First, install [Julia](https://julialang.org/). You can use [`juliaup`](https://github.com/JuliaLang/juliaup) to do this.

Then, install this package from the Julia REPL. Use one of these two methods.

**Method 1:** Use the Pkg REPL.

1. Press `]` to open the Pkg REPL. You can first activate your project-specific Julia environment.
2. Run the `dev` command. Do not use `add`, because this package is not registered.

```julia
(myenv) pkg> dev /path/to/DelayDynamics
```

**Method 2:** Run this script directly from the Julia REPL.

```julia
using Pkg
Pkg.develop("/path/to/DelayDynamics")
```

For both methods, replace `/path/to/` with the actual path to this repository on your machine. If you place the package in `~/.julia/dev/`, you can drop the `/path/to/` prefix. You only need to do this once per project environment. After that, load the package with `using DelayDynamics`, the same as any other Julia package.

## Quick start

```julia
dyn = Dynamics(y, d, τ)             # fit the encoder + propagator
sys = DynamicalSystem(dyn, y)       # wrap as a DynamicalSystems.jl system
sol = trajectory(sys, h; trajectories=n_traj)
```

See the [documentation](https://mjyshin.github.io/DelayDynamics.jl/dev) for what `y`, `d`, `τ`, and `h` are, and for the SciML-based alternative API.
