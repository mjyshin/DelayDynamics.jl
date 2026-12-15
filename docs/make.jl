using Documenter
using DelayDynamics

DocMeta.setdocmeta!(DelayDynamics, :DocTestSetup, :(using DelayDynamics); recursive = true)

makedocs(;
    modules = [DelayDynamics, DelayDynamics.ConsensusMAPs, DelayDynamics.DiffusionMaps, DelayDynamics.HeteroscedasticGPs, DelayDynamics.PaCMAPs],
    sitename = "DelayDynamics.jl",
    format = Documenter.HTML(;
        canonical = "https://mjyshin.github.io/DelayDynamics.jl",
        edit_link = "main",
    ),
    pages = ["Home" => "index.md", "Internals" => "internals.md", "ConsensusMAPs" => "ConsensusMAPs.md", "DiffusionMaps" => "DiffusionMaps.md", "HeteroscedasticGPs" => "HeteroscedasticGPs.md", "PaCMAPs" => "PaCMAPs.md"],
)

deploydocs(; repo = "github.com/mjyshin/DelayDynamics.jl", devbranch = "main")
