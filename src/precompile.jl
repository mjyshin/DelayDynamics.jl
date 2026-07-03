## Precompile workload ##
#
# Exercises the hot compilation paths (GP hyperparameter fit via ForwardDiff+Optim,
# multi-output coupled fit, propagator sampling) at package precompile time instead
# of on the user's first call. This is the single biggest lever against the
# "first fit/rand in a session is very slow" (TTFX) complaint — see NEWS/plan notes.

PrecompileTools.@compile_workload begin
    X = ColVecs(randn(2, 8))
    y = randn(8)
    Y = ColVecs(randn(3, 8))
    Xq = ColVecs(randn(2, 2))   # SO query
    Xqm = randn(2, 2)           # MO query (matrix)

    # SO + MO fits on the DEFAULT noise model (ImprovedMLHGP — the common first call),
    # plus a coupled DualPCA fit; then predict + sample so those paths compile too.
    gp_so = fit(GaussianProcess, X, y; iterations = 2, show_trace = false)
    mean(gp_so(Xq))
    gp_mo = fit(GaussianProcess, X, Y; corr = DualPCA(), iterations = 2, show_trace = false)
    mean(gp_mo(Xqm))
    cov(gp_mo(Xqm))

    prop = DataDeltaPropagator(X, Y; iterations = 2, show_trace = false)
    fp = prop(ColVecs(randn(2, 1)))   # one column per lag (default K=1)
    rand(fp, ColVecs(randn(3, 1)))
end
