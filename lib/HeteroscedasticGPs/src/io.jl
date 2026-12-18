## GP I/O ##
# The methods live in the JLD2 extension, ext/HeteroscedasticGPsJLD2Ext.jl.

"""
    save_gp(path::AbstractString, gp::AbstractPredictiveGP) -> path

Serialize `gp` to `path` with JLD2: each component GP's hyperparameters, training data,
kernel and noise spec, from which [`load_gp`](@ref) rebuilds the posteriors. Load JLD2
(`using JLD2`) first.
"""
function save_gp end

"""
    load_gp(path::AbstractString) -> AbstractPredictiveGP

Rebuild a GP saved by [`save_gp`](@ref). Load JLD2 (`using JLD2`) first.
"""
function load_gp end
