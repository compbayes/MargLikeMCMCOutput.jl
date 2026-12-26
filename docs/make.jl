using Documenter, Literate, MargLikeMCMCOutput

ENV["GKSwstype"] = "100"  # Plots without a display

# Each script in examples/ becomes a page, with the code run by Documenter
const EXAMPLES = ["logit", "cd4", "epilepsy"]
for example in EXAMPLES
    Literate.markdown(joinpath(@__DIR__, "..", "examples", "$example.jl"),
        joinpath(@__DIR__, "src", "examples"); credit = false)
end

makedocs(;
    sitename = "MargLikeMCMCOutput.jl",
    modules = [MargLikeMCMCOutput],
    authors = "Mattias Villani",
    remotes = Dict(dirname(@__DIR__) => (Documenter.Remotes.GitHub("compbayes", "MargLikeMCMCOutput.jl"), "main")),
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://compbayes.github.io/MargLikeMCMCOutput.jl",
        edit_link = "main",
    ),
    pages = [
        "Home" => "index.md",
        "Method" => "method.md",
        "Examples" => ["examples/$example.md" for example in EXAMPLES],
        "API" => "api.md",
    ],
)

deploydocs(; repo = "github.com/compbayes/MargLikeMCMCOutput.jl.git", devbranch = "main")
