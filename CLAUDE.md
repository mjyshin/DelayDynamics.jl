# Project instructions

Read [CONTRIBUTING.md](CONTRIBUTING.md) before making plans or changes in
this repo. Its "Dependency choice for well-known algorithms" section is a
standing preference, not situational advice:

For a well-known, extensive routine or algorithm — an optimizer, a k-NN
search, an SVD/eigendecomposition, an RNG, an ODE/SDE solver, automatic
differentiation, and the like — look first for an established, actively
maintained Julia package that already provides it, and depend on that
rather than writing a bespoke version. This codebase's target ecosystems
are SciML, JuliaGPs, and Turing.jl — packages that compose on top of
standard implementations instead of reimplementing them, and that's the
standard this codebase holds itself to.

Do not chase a small constant-factor speedup by hand-rolling a routine a
well-maintained package already provides. That trade — a few percent of
runtime for code a future reviewer can no longer check against a reference
implementation — is a bad one here: standardization and legibility win.
Depart from it only for a genuine mathematical reason the standard package
doesn't fit (dimension, numeric type, a missing interface), never for an
unverified performance guess, and name that reason where the code lives.

CONTRIBUTING.md's other section (comment/docstring conventions) applies to
every file touched, not only new ones.
