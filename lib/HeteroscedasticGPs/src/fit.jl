## Internal fit router ##

"""
    _fit_gp(X, Y; noise = ImprovedMLHGP(), multi = Independent(), kwargs...)

Fit the GP that the specs select, for the `Propagator`/`Decoder` layer: a single-output GP
for a vector `y` or a one-row `Y`, else the multi-output GP of coupling `multi`.

!!! warning
    A coupled `multi` on a one-row `Y` warns and fits a single-output GP instead.
"""
function _fit_gp(X::_GPInput, y::AbstractVector{<:Real};
        noise::AbstractNoiseModel = ImprovedMLHGP(), multi = Independent(), kwargs...)
    _fit(noise, X, y; kwargs...)
end

function _fit_gp(X::_GPInput, Y::_GPInput;
        noise::AbstractNoiseModel = ImprovedMLHGP(), multi = Independent(), kwargs...)
    X_col = ColVecs(_to_colmajor(X))
    Y_mat = _to_colmajor_y(Y)
    coupling = _check_multi(multi)
    if size(Y_mat, 1) == 1
        coupling isa Independent ||
            @warn "$(nameof(typeof(coupling))) coupling requested " *
                  "but output has only 1 variable — correlation is undefined for a single " *
                  "output; fitting an independent single-output GP instead."
        return _fit(noise, X_col, vec(Y_mat); kwargs...)
    end
    return _fit_coupled(coupling, noise, X_col, Y_mat; kwargs...)
end
