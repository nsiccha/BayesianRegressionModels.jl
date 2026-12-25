using Documenter, DocumenterVitepress, BayesianRegressionModels
# The Stan backend is BRM's StanBlocks extension: load it before the manual
# collects docstrings, and bind `Main.StanBlocks` for api.md's `@docs` entries.
using StanBlocks
# The terms reference builds `car` models, whose preparation needs BRM's
# SelectedInversion extension (a weak dependency).
import SelectedInversion
# The shared parts of the site's theme, copied below.
import AlgebraOfVega, DocsFits, HTMXObjects

include("backend_comparisons.jl")
include("backend_exports.jl")
include("centering_examples.jl")

const DOCS_PAGES = [
    "Start" => ["Overview" => "index.md"],
    "Guides" => [
        "Model syntax" => "model-syntax.md",
        "Terms and priors" => "terms-and-priors.md",
        "Response families" => "response-families.md",
        "Space-time fields" => "space-time-fields.md",
        "Backends" => "backends.md",
        "Adaptive centering" => "adaptive-centering.md",
    ],
    "Examples" => [
        "Warfarin PK/PD" => "warfarin.md",
        "Wastewater renewal" => "wastewater.md",
        "Renewal and reporting delays" => "renewal.md",
        "Continuous-time states" => "state-space.md",
        "Grey-seal population" => "seal-ipm.md",
        "Whole-body pharmacokinetics" => "monster.md",
        "Python/JAX sampling" => "jax.md",
        "Streaming variational inference" => "variational-inference.md",
        "Sequential filtering" => "filtering.md",
        "Spatial field reconstruction" => "spatial-fields.md",
    ],
    "Reference" => [
        "Public API" => "api.md",
        "Formula terms" => "terms-reference.md",
    ],
]
const DOCS_MARKDOWN_PAGES = [joinpath(@__DIR__, "src", last(page))
                            for (_, pages) in DOCS_PAGES for page in pages]
const GENERATED_EXAMPLE_PAGES = filter(DOCS_MARKDOWN_PAGES) do path
    occursin("Main.BRMDocsComparisons.comparison(", read(path, String))
end
BRMDocsComparisons.validate_generated_templates(GENERATED_EXAMPLE_PAGES)
BRMDocsComparisons.validate_no_bypasses(DOCS_MARKDOWN_PAGES)

# The docs have one publication home. Keep the target literal: Documenter's
# GitHub Actions deploy criterion requires the workflow repository to match
# `repo`, and the CI-equivalent docs wrapper validates the same static target.
# A legacy JuliaBayes workflow therefore cannot create a drifting second site.
const DOCS_DEVBRANCH = "ns/devibe"

# Theme files our documentation sites share, copied from the pinned packages on
# each build and never tracked (docs/.gitignore): the figure script, the tabs that
# compare the back ends, and the plotting runtime, which this site serves itself.
let vitepress = joinpath(@__DIR__, "src", ".vitepress"), theme = joinpath(vitepress, "theme")
    DocsFits.vitepress_theme_install(theme)
    HTMXObjects.vitepress_theme_install(theme; parts=:comparison)
    AlgebraOfVega.write_vitepress_head(joinpath(vitepress, "vega-head.mts"),
                                       joinpath(@__DIR__, "src", "public"); source=:vendor)
end

# Write generated downloads after examples expand and before VitePress renders.
# Normal rendering then builds every version base and its siteinfo.js.
abstract type WriteBRMAssets <: Documenter.Builder.DocumentPipeline end
Documenter.Selectors.order(::Type{WriteBRMAssets}) = 5.5
function Documenter.Selectors.runner(::Type{WriteBRMAssets}, doc::Documenter.Document)
    build = isabspath(doc.user.build) ? doc.user.build : joinpath(doc.user.root, doc.user.build)
    # The Monster page links its generated Stan program and data for download;
    # write both from the same reproduction source the page renders.
    let mod = Module(:MonsterDownloads)
        Core.eval(mod, :(using BayesianRegressionModels, Distributions, StanBlocks))
        Base.include(mod, joinpath(@__DIR__, "..", "research", "monster", "reproduce.jl"))
        Base.invokelatest() do
            mod.write_monster_stan_files(joinpath(build, "public", "downloads"))
        end
    end

    # Documenter validates the JAX module in its build directory before VitePress
    # publishes the same generated file at the site's download URL.
    let source = joinpath(build, "downloads", "jax"),
        destination = joinpath(build, "public", "downloads", "jax")
        mkpath(dirname(destination))
        cp(source, destination; force=true)
    end

    return nothing
end

makedocs(
    sitename = "BayesianRegressionModels.jl",
    repo = Documenter.Remotes.GitHub("nsiccha", "BayesianRegressionModels.jl"),
    # The Stan backend's docstrings (`stan_data`, `population_model`, the
    # `SBBRMI` methods of StanBlocks' functions, ...) live in BRM's StanBlocks
    # extension, so the manual collects them from that module as well.
    modules  = [BayesianRegressionModels,
                Base.get_extension(BayesianRegressionModels, :BayesianRegressionModelsStanBlocksExt)],
    format   = DocumenterVitepress.MarkdownVitepress(
        repo = "github.com/nsiccha/BayesianRegressionModels.jl",
        devurl = "dev",
        devbranch = DOCS_DEVBRANCH,
    ),
    pages = DOCS_PAGES,
    checkdocs = :exports,
    warnonly = false,
)

# Required panes must contain emitted Stan, never a backend-error placeholder.
for (page, names) in (
    ("index.md", (:intro_model,)),
    ("warfarin.md", (:warfarin_pk_brmi, :warfarin_pd_brmi, :warfarin_joint_brmi)),
    ("wastewater.md", (:wastewater_public_model,)),
    ("renewal.md", (:renewal_single_model,)),
    ("state-space.md", (:state_space_model,)),
    ("seal-ipm.md", (:grey_seal_brm_model,)),
    ("monster.md", (:monster_brmi,)),
    ("jax.md", (:varying_slopes_model,)),
    ("variational-inference.md", (:site_counts_model,)),
    ("filtering.md", (:filtering_model, :growing_model)),
    ("terms-reference.md", (:grouping_projection_model, :grouped_hsgp_hyper_model)),
)
    BRMDocsComparisons.validate_required_stan_outputs(
        joinpath(@__DIR__, "build", ".documenter", page), names)
end

let redirect = joinpath(@__DIR__, "build", "index.html")
    isfile(redirect) || write(redirect, """
    <!DOCTYPE html>
    <html><head>
    <meta http-equiv="refresh" content="0; url=dev/">
    </head><body>Redirecting to <a href="dev/">dev</a>...</body></html>
    """)
end

DocumenterVitepress.deploydocs(
    repo = "github.com/nsiccha/BayesianRegressionModels.jl",
    devbranch = DOCS_DEVBRANCH,
    push_preview = true,
)
