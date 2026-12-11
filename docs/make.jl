using Documenter
using DelayDynamics

makedocs(
    sitename = "DelayDynamics",
    format = Documenter.HTML(),
    modules = [DelayDynamics],
    checkdocs = :none,
    remotes = nothing,
    pages = ["Home" => "index.md"]
)
