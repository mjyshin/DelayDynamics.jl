using Documenter
using ManifoldApproximations

DocMeta.setdocmeta!(ManifoldApproximations, :DocTestSetup, :(using ManifoldApproximations); recursive = true)

# The home page is the README: its images relative to docs/src, its links to other repository files
# on GitHub.
readme = read(joinpath(@__DIR__, "..", "README.md"), String)
readme = replace(readme,
    r"\]\((?!https?://|#|docs/src/)([^)]+)\)" =>
        s -> "](https://github.com/mjyshin/DelayDynamics.jl/blob/main/" *
             normpath(joinpath("lib/ManifoldApproximations", match(r"\]\((.+)\)", s)[1])) *
             ")")
readme = replace(readme, "docs/src/" => "")
# GitHub's math, $$…$$ and $…$, in Documenter's syntax, outside the code blocks.
parts = split(readme, r"^```"m)
for i in 1:2:length(parts)
    p = replace(parts[i], r"\$\$(.+?)\$\$"s => s"```math\1```")
    p = replace(p, r"(?<![`$])\$([^$\n]+?)\$(?![`$])" => s"``\1``")
    # GitHub's alerts, > [!WARNING] and the like, as Documenter's admonitions.
    parts[i] = replace(p,
        r"^> \[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\n((?:>[^\n]*(?:\n|$))+)"m =>
            m -> begin
                kind, body = match(r"^> \[!(\w+)\]\n(.*)"s, m).captures
                lines = replace.(split(rstrip(body, '\n'), '\n'), r"^> ?" => "")
                name = Dict("NOTE" => "note", "TIP" => "tip",
                    "IMPORTANT" => "info", "WARNING" => "warning",
                    "CAUTION" => "danger")[kind]
                "!!! $name\n" * join("    " .* lines, "\n") * "\n"
            end)
end
write(joinpath(@__DIR__, "src", "index.md"), join(parts, "```"))

makedocs(;
    modules = [ManifoldApproximations],
    sitename = "ManifoldApproximations.jl",
    format = Documenter.HTML(;
        edit_link = "main",
    ),
    pages = [
        "Home" => "index.md",
        "Background" => "background.md",
        "Examples" => "examples.md",
        "API Documentation" => "api.md"
    ],
    checkdocs = :none
)

# No deploydocs yet: ManifoldApproximations gets its own site when it moves to its own repository.
