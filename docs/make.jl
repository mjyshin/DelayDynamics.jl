using Documenter
using DelayForecasts

makedocs(
    sitename = "DelayForecasts",
    format = Documenter.HTML(),
    modules = [DelayForecasts]
)

# Documenter can also automatically deploy documentation to gh-pages.
# See "Hosting Documentation" and deploydocs() in the Documenter manual
# for more information.
#=deploydocs(
    repo = "<repository url>"
)=#
