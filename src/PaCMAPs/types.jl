## Graph components ##

"""
    PaCMAPPairs(neighbors, mn, fp, n)

The three graph-component index arrays PaCMAP's loss sums over: neighbor pairs, mid-near
(MN) pairs, and further (FP) pairs. Each is stored as `k × n` `Int32` adjacency (**1-based**
Julia indices) — column `i` holds point `i`'s `k` partners for that pair type — not as the
reference Python package's `(n·k) × 2` coordinate-list form. This layout makes the natural
Julia traversal order (`for i in 1:n, r in 1:k`) match the reference's own flat pair order
exactly (`t = (i-1)*k + r`), which is what makes [`_pacmap_grad!`](@ref)'s accumulation order
reproducible bit-for-bit against the reference given identical inputs.

Passed as `pairs=` to `fit(PaCMAP, X, ...)` to bypass PaCMAPs' own graph construction and
inject a precomputed (or reference-dumped) graph — the mechanism the parity tests use to
isolate the optimizer from k-NN backend differences.

# Fields
- `neighbors`: `n_neighbors × n`.
- `mn`: `n_MN × n`.
- `fp`: `n_FP × n`.
- `n`: number of points the column indices range over (`1:n`).
"""
struct PaCMAPPairs
    neighbors::Matrix{Int32}
    mn::Matrix{Int32}
    fp::Matrix{Int32}
    n::Int

    function PaCMAPPairs(neighbors::Matrix{Int32}, mn::Matrix{Int32}, fp::Matrix{Int32}, n::Int)
        n > 0 || throw(ArgumentError("n must be positive, got $n"))
        for (name, arr) in (("neighbors", neighbors), ("mn", mn), ("fp", fp))
            isempty(arr) && continue
            minimum(arr) ≥ 1 || throw(ArgumentError("$name has an index below 1"))
            maximum(arr) ≤ n ||
                throw(ArgumentError("$name has an index above n=$n"))
        end
        return new(neighbors, mn, fp, n)
    end
end

function Base.show(io::IO, p::PaCMAPPairs)
    print(
        io, "PaCMAPPairs(n=$(p.n): $(size(p.neighbors, 1)) neighbor + ",
        "$(size(p.mn, 1)) mid-near + $(size(p.fp, 1)) further pairs/point)"
    )
end

## Initialization specs ##

"""
    PaCMAPInit

Spec selecting how `fit(PaCMAP, ...)` initializes the embedding `Y`, passed as `init=…`:
[`PCAInit`](@ref) (default), [`RandomInit`](@ref), [`GivenInit`](@ref), or
[`ReferenceInit`](@ref).
"""
abstract type PaCMAPInit end

"""
    PCAInit()

Initialize `Y` from the leading `n_components` columns of the preprocessed data, scaled by
`0.01` — the reference package's default (`Yinit=None`/`Yinit="pca"`). This is the default
`init` for `fit(PaCMAP, ...)`.
"""
struct PCAInit <: PaCMAPInit end

"""
    RandomInit()

Initialize `Y` from `N(0, 1)` samples scaled by `1e-4`, matching the reference's
`Yinit="random"`.
"""
struct RandomInit <: PaCMAPInit end

"""
    GivenInit(Y0)

Initialize `Y` from `Y0` **verbatim** — no scaling, no z-scoring. `Y0` is `n_components × n`.

This is deliberately a different type from [`ReferenceInit`](@ref): the reference package's
own `Yinit=<array>` constructor argument z-scores and rescales a user-supplied array before
use (see [`ReferenceInit`](@ref)), but the parity tests need to inject an *already-scaled*
embedding dumped from a Python run (e.g. its own snapshot-0 output) completely unchanged —
running that through a second transform would silently optimize the wrong trajectory. Use
`GivenInit` for that, and for the general "I already have the coordinates I want to start
from" case; use `ReferenceInit` only to reproduce the reference's `Yinit=<array>` behavior.
"""
struct GivenInit{T <: AbstractFloat} <: PaCMAPInit
    Y0::Matrix{T}
end

"""
    ReferenceInit(Y0)

Initialize `Y` by reproducing the reference package's `Yinit=<array>` transform: z-score
each row of `Y0` (population standard deviation, `ddof=0` — **not** Julia's `std` default of
`ddof=1`) via `(Y0 .- mean(Y0; dims=2)) ./ std(Y0; dims=2, corrected=false)`, then scale by
`1e-4`. `Y0` is `n_components × n`.

See [`GivenInit`](@ref) for why this is a separate type from a verbatim pass-through.
"""
struct ReferenceInit{T <: AbstractFloat} <: PaCMAPInit
    Y0::Matrix{T}
end

## Gradient-accumulation backend ##

"""
    GradientBackend

Spec selecting how `_pacmap_grad!` accumulates the gradient over pairs, passed as
`backend=…` to `fit(PaCMAP, ...)`: [`SerialBackend`](@ref) (default) or
[`ThreadedBackend`](@ref).
"""
abstract type GradientBackend end

"""
    SerialBackend()

Accumulate the gradient in one pass, in the exact order the reference package uses (neighbor
pairs, then mid-near, then further, each in column-then-row order over
[`PaCMAPPairs`](@ref)). The default, and the only backend the bit-exact parity tests use —
floating-point addition is not associative, so a different accumulation order cannot claim
bit-parity with the reference regardless of correctness.
"""
struct SerialBackend <: GradientBackend end

"""
    ThreadedBackend(nthreads=Threads.nthreads())

Accumulate the gradient using `nthreads` private per-thread buffers (partitioned by owning
point, reduced in a fixed thread order after the parallel pass), for datasets past where
`SerialBackend` is fast enough (guidance: `n * (n_neighbors+n_MN+n_FP) ≳ 5e6`). Deterministic
for a **fixed** thread count, but its accumulation order differs from `SerialBackend`'s and
is therefore never compared against the reference package — only against `SerialBackend`'s
own Julia output, at a documented tolerance.
"""
struct ThreadedBackend <: GradientBackend
    nthreads::Int
end
ThreadedBackend() = ThreadedBackend(Threads.nthreads())
