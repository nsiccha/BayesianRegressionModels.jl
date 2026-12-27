# Execute the spatial-fields example's build-time blocks without fitting it.
# julia --startup-file=no --project=test test/space_time_fields_docs_page.jl
#
# Every `@eval` block of docs/src/spatial-fields.md runs in order in one fresh
# module, as Documenter runs them. The page must pass the docs validators, its
# one backend comparison must carry a Stan pane that `stanc` accepts, every
# summary table under research/space_time_fields/results/ must render, and each
# figure must emit the `vega-lite` fence and the caption the page runtime draws.
using Test, Markdown, BayesianRegressionModels, StanBlocks
include("docs_page_support.jl")
const SPATIAL_PAGE = joinpath(@__DIR__, "..", "docs", "src", "spatial-fields.md")

@testset "spatial example: model, summaries and figures" begin
    @test BRMDocsComparisons.validate_no_bypasses([SPATIAL_PAGE]) === nothing
    @test BRMDocsComparisons.validate_generated_templates([SPATIAL_PAGE]) === nothing
    page_module = Module(gensym(:SpatialDocs))
    blocks = docs_eval_blocks(read(SPATIAL_PAGE, String))
    comparisons = 0
    figures = 0
    for (index, block) in enumerate(blocks)
        println("Checking spatial example block ", index)
        flush(stdout)
        rendered = BRMDocsComparisons.evaluate_source(page_module, block)
        if occursin("Main.BRMDocsComparisons.comparison(", block)
            comparisons += 1
            check_stan_pane(rendered)
        elseif occursin("Main.BRMDocsComparisons.results_table(", block)
            @test any(x -> x isa Markdown.Table, rendered.content)
        elseif occursin("Main.BRMDocsComparisons.source_code_region(", block)
            @test rendered isa Markdown.MD
            @test only(rendered.content) isa Markdown.Code
        elseif occursin("Main.BRMDocsComparisons.figure(", block)
            figures += 1
            check_figure(rendered)
        end
    end
    @test comparisons == 1
    @test figures == 3
end
