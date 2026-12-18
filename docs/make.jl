using Documenter
using DelayDynamics
using DiffusionMaps, HeteroscedasticGPs, ManifoldApproximations

DocMeta.setdocmeta!(DelayDynamics, :DocTestSetup, :(using DelayDynamics); recursive = true)

makedocs(;
    modules = [DelayDynamics, DiffusionMaps, HeteroscedasticGPs, ManifoldApproximations],
    sitename = "DelayDynamics.jl",
    format = Documenter.HTML(;
        canonical = "https://mjyshin.github.io/DelayDynamics.jl",
        edit_link = "main"
    ),
    pages = ["Home" => "index.md", "Internals" => "internals.md",
        "DiffusionMaps" => "DiffusionMaps.md",
        "HeteroscedasticGPs" => "HeteroscedasticGPs.md",
        "ManifoldApproximations" => "ManifoldApproximations.md"]
)

deploydocs(; repo = "github.com/mjyshin/DelayDynamics.jl", devbranch = "main")
