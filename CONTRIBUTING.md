# Engineering conventions

This package follows the conventions of AbstractGPs.jl, KernelFunctions.jl,
DynamicPPL.jl, and SciMLBase.jl — comment/docstring style below, and
dependency choice first.

## Dependency choice for well-known algorithms

Before implementing an extensive, well-known routine or algorithm — an
optimizer, a k-NN search, an SVD/eigendecomposition, an RNG, an ODE/SDE
solver, automatic differentiation — look for an established, actively
maintained Julia package that already provides it, and depend on that
rather than writing a bespoke version.

This package's own `PaCMAPs` submodule is the model: `src/PaCMAPs/adam.jl`
uses Optimisers.jl's `Adam` rather than a hand-rolled optimizer, and
`src/PaCMAPs/pairs.jl` uses NearestNeighbors.jl's `KDTree`/`BallTree` rather
than a custom k-NN search. SciML (`OrdinaryDiffEq.jl`'s common solver
interface, `NonlinearSolve.jl`), JuliaGPs (`AbstractGPs.jl` calling
`LinearAlgebra.cholesky` rather than its own factorization), and Turing
(`AdvancedHMC.jl` for HMC/NUTS rather than an inline sampler) all compose
the same way: depend on the standard implementation of a well-known
routine, don't reimplement its contents.

A hand-rolled routine that saves a small constant factor of runtime, at the
cost of code a future reviewer can no longer check against a reference
implementation, is not a good trade here. Depart from the standard package
only for a genuine mathematical reason it doesn't fit the problem
(dimension, numeric type, an interface it lacks) — not for a performance
guess. If a hand-rolled version is kept anyway, its docstring or adjacent
comment should name that reason concretely. When the reference algorithm
differs from the package's default in one parameter, prefer the package's own
interface over a custom rule: `adam.jl` keeps `Optimisers.Adam` and sets
Kingma & Ba's ε̂ each step with `Optimisers.adjust!`, citing the paper.

## Comment and docstring conventions

The single principle: **comments state contracts and external constraints.
They do not explain the author's reasoning.** A reader needs to know what a
function promises, and what outside fact forced an odd-looking choice. They
do not need to know what you considered and rejected.

## Density

Aim for under 10% standalone `#` comment lines, measured against non-blank
code lines outside docstrings. For calibration:
`AbstractGPs/sparse_approximations.jl` is 1.3%, `SciMLBase/ode_problems.jl`
is 5.7%. That AbstractGPs file is 313 lines of Cholesky-update linear
algebra with variables named `B_εf` and `Λ_ε`, and it contains two comments
in the whole file.

10%, not 5%, because this codebase carries more genuine outside-constraint
weirdness than any single reference file — several sites of deliberate type
piracy, a custom broadcast style, an include-order dependency. That's a
reason to allow more comments than the sparest reference package, not a
license to explain design taste.

Section headers (`## Topic ##`) are free and encouraged. They don't count
toward the budget.

## Docstrings

**Signature, then one to three lines of contract.** AbstractGPs averages 2.3
prose lines per docstring. A complete real example:

```julia
"""
    mean_and_cov(f::FiniteGP)

Equivalent to `(mean(f), cov(f))`, but sometimes more efficient to compute them jointly than
separately.
"""
```

**Imperative mood.** "Compute", "Restrict", "Return", "Define" — never
"Computes", "Re-applies", "This function will".

**Internal `_`-prefixed helpers usually get no docstring.**
`KernelFunctions/src/utils.jl` is 243 lines with two docstrings, both on the
public `ColVecs`/`RowVecs`. Its internals (`vec_of_vecs`, `_to_colvecs`,
`validate_inputs`, ...) have none. Default to one `#` line above an internal
helper instead:

```julia
# Factor out computations of `approx_log_evidence` common to `VFE` and `DTC`
function _compute_intermediates(fx::FiniteGP, y::AbstractVector{<:Real}, fz::FiniteGP)
```

Give an internal helper a real docstring only when either is true: its
contract genuinely isn't obvious from its name and call site, or another
docstring cross-references it with `[`_helper`](@ref)` (which needs a target
to link to). This package leans on that second case more than JuliaGPs does
— we cross-reference internal helpers from public docstrings often, and that's
a deliberate, narrower exception to "no docstring," not a loophole.

**Public API gets a runnable example where one earns its keep.** In
`AbstractGPs/finite_gp_projection.jl`, 122 of 194 docstring lines are
`jldoctest` examples. Length in a docstring should come from an example, not
from explanation.

**Citations go in the docstring, as a footnote, not in a floating `#` block**
where Documenter can't see them:

```julia
The "Variational Free Energy" sparse approximation [1], used to construct an
approximate posterior with inducing inputs `fz.x`.

[1] - M. K. Titsias. "Variational learning of inducing variables in sparse Gaussian
processes". In: Proceedings of the Twelfth International Conference on Artificial
Intelligence and Statistics. 2009.
```

**Surprising or silent behavior gets an admonition** — a function that drops
data, mutates an argument, or is internal-only should say so somewhere a
reader can't skim past:

```julia
!!! warning
    This is meant for internal use in DynamicPPL.jl only! If you rely on this method in your
    code, please note that it may break at any time.
```

Two rules on *when* and *where*:

- **Threshold:** if the behavior already throws with a clear message, the
  error message is the documentation — it doesn't also need an admonition.
  Admonitions are for behavior that silently succeeds with a surprising
  result, not for behavior that errors.
- **Placement:** put the admonition where the emitted warning/error text
  will send the user looking it up, not necessarily where the keyword
  triggering it is consumed. A `@warn` that names `PCAReducer` belongs on
  `PCAReducer`'s docstring, even if the code path that can trigger it
  lives somewhere else.

## Keyword-heavy constructors

Several constructors here (`Embedding`, `Propagator`, `Dynamics`, ...) take
15–20 keywords. SciMLBase's `ODEFunction` is the reference precedent — twelve
keywords, ~140 docstring lines — so length alone isn't the problem. The shape
is what matters:

**One line per keyword is the default**, even in a long list:

```julia
- `jac(J,u,p,t)` or `J=jac(u,p,t)`: returns ``\frac{df}{du}``
- `paramjac(pJ,u,p,t)`: returns the parameter Jacobian ``\frac{df}{dp}``.
```

or, from Turing's `NUTS`:

```julia
- `max_depth::Int`: Maximum doubling tree depth.
- `init_ϵ::Float64`: Initial step size; 0 means automatically searching using a heuristic procedure.
```

**A keyword earns a paragraph only when an external constraint makes it
subtle** — a type requirement, an aliasing hazard, an interaction with
another package's solver — never to justify why a default was chosen.
`ODEFunction` gives four of its twelve keywords a paragraph; the other eight
get one line.

**Cross-cutting concerns get their own subsection, written once**, instead of
repeating the same interaction in every keyword it touches (`ODEFunction`
has one `## specialize: Controlling Compilation and Specialization` section,
not four bullets each mentioning specialization).

**The duplication test:** if the same sentence (or close paraphrase) would
appear in two or more keyword bullets, it isn't either keyword's
documentation — it's a rule about how the keywords relate, and belongs in
one shared subsection above the list, referenced (not repeated) from each
bullet it applies to.

**Reproduce the call signature with its defaults in a fenced block** at the
top of the docstring, so a reader sees every default in one place before
reading the bullets.

We have no external manual to push detail to the way SciML does. When a
keyword's interaction is too long for one line, it gets a `##` subsection in
the same docstring — relocate the detail, don't delete it.

## Inline `#` comments

**Type piracy: one line, no hedging, no "revisit later" with nothing behind
it.**

```julia
# HYPREArrays are not AbstractArrays so perform some type-piracy
```

Label it once per file section, not once per method that piracy touches.

**Workarounds get a link, not prose:**

```julia
# Resolve ambiguity error for ColVecs vs RowVecs. #346
```

If something should be revisited, open an issue and put its URL in the
comment. Don't write "revisit if X happens" with no issue behind it.

**Surprising values and shadowed names get a trailing comment on the same
line:**

```julia
dim(x) = 0 # This is the passes-by-default choice. For a proper check, implement `KernelFunctions.dim` for your datatype.
```

**A comment sits on the code it describes** — immediately above or beside
it, never several lines removed (e.g. a broadcast-style comment belongs on
the `struct ...Style` line, not above unrelated code that happens to sit
nearby in the same file).

**A numerical invariant found by prior review is not a design-rationale
paragraph — keep it, but point instead of re-arguing.** Several modules in
this package carry comments recording a correctness fix from an earlier
adversarial review (a missing kernel term, a suppressed reflection, and
similar). These are load-bearing, not "why I chose X" — deleting them risks
a future contributor "simplifying" the code back into the bug. Keep them,
but in the ecosystem's own shape: name the invariant and point to the test
that enforces it, rather than re-deriving the proof in the comment:

```julia
# Kernel diagonal must be included; see test/diffusionmaps.jl "swiss-roll parity".
```

If no test enforces the invariant yet, that's a missing test to add, not a
reason to write a longer comment instead.

**`TODO` is normal.** Mark known-imperfect code in place rather than
explaining it away:

```julia
return r .= sqmahal(f, x) # TODO write a more efficient implementation
```

## Do not write

- **"Why I didn't do X" paragraphs.** None of the four reference packages
  contain one. If a rejected alternative matters, it belongs in an issue or
  a PR description, not a permanent source comment. A one-line "don't
  reintroduce X" pointer is fine; a post-mortem of why isn't.
- **Explanations of non-obvious math or tricks**, even when it's tempting.
  `KernelFunctions/matern.jl` has an undocumented Taylor-expansion branch
  (`c = -ν / (ν - 1)`) with zero comment. Prefer a citation over a paragraph.
- **Emphasis and insistence** — no italics for emphasis, no "never", no
  "always", no "the one place". State the invariant flat: "The only place a
  `ZScoreTransform` is fit; narrower views come from
  [`_slice_std`](@ref)."
- **Restating what the code already says.** `Base.length(f::FiniteGP) =
  length(f.x)` has no comment in AbstractGPs, and needs none.
- **Methodological or analysis advice** — "sanity-check this estimate",
  "this is expected on smooth data", "prefer X when your data looks like
  Y". This is guidance on how to use the package, not a statement of what
  the function does or promises; it belongs in the README or a docs page.
  When SciML/Turing want to say something like this, they cite a paper and
  stop (see `NUTS`'s references), rather than explaining the tuning advice
  themselves.

## Before opening a PR

For each file you touched:

1. Does any `#` block run longer than three lines? Justify it or cut it.
2. Does any comment explain a choice rather than a constraint? Cut it.
3. Does any docstring on an internal helper exceed three prose lines? Cut it,
   or demote it to a `#` line.
4. Does every keyword in a constructor docstring fit on one line, except the
   genuinely subtle ones?
5. Does any function silently drop data, mutate an argument, or warn (but
   not throw)? It needs an admonition, placed where the warning text will
   send the user looking.
6. Is every citation inside a docstring, in footnote form?
7. Is every comment adjacent to the code it describes?
8. Does a numbered pipeline/step-list in a docstring match the function
   body line by line, including any conditional steps?
9. Does any sentence appear in two or more keyword bullets? Promote it to a
   shared subsection instead.
