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
        "Encoding" => "encoding.md",
        "Propagation" => "propagation.md",
        "Decoding" => "decoding.md",
        "Dynamics" => "dynamics.md",
        "Evaluation" => "evaluation.md",
        "Utilities" => "utilities.md",
        "DiffusionMaps" => "diffusionmaps.md",
        "ConsensusUMAPs" => "consensusumaps.md",
        "HeteroscedasticGPs" => [
            "heteroscedasticgps.md",
            "correlated_heteroscedastic_derivation.md"
        ],
        "Interop" => "interop.md"
    ]
)

# Documenter can also automatically deploy documentation to gh-pages.
# See "Hosting Documentation" and deploydocs() in the Documenter manual
# for more information.
#=deploydocs(
    repo = "<repository url>"
)=#
