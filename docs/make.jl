using Documenter
using DelayDynamics

makedocs(
    sitename = "DelayDynamics",
    format = Documenter.HTML(),
    modules = [DelayDynamics],
    checkdocs = :exports,
    remotes = nothing,
    pages = [
        "Home" => "index.md",
        "Background" => "background.md",
        "Usage" => "usage.md",
        "Encoding" => "encoding.md",
        "Propagation" => "propagation.md",
        "Decoding" => "decoding.md",
        "Dynamics" => "dynamics.md",
        "Evaluation" => "evaluation.md",
        "Utilities" => "utilities.md",
        "DiffusionMaps" => "diffusionmaps.md",
        "ConsensusUMAPs" => "consensusumaps.md",
        "PaCMAPs" => "pacmaps.md",
        "HeteroscedasticGPs" => [
            "heteroscedasticgps.md",
            "correlated_heteroscedastic_derivation.md"
        ],
        "Interop" => "interop.md"
    ]
)

deploydocs(
    repo = "github.com/mjyshin/DelayDynamics.jl.git",
    devbranch = "main",
)
