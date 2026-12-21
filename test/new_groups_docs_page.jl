# Exercise the generated model and the reader that uses it in separate modules,
# as Documenter does on the model syntax page.
using Test, Markdown, BayesianRegressionModels, StanBlocks
include("docs_page_support.jl")

@testset "New subjects in the model syntax guide" begin
    page = joinpath(@__DIR__, "..", "docs", "src", "model-syntax.md")
    @test isnothing(BRMDocsComparisons.validate_no_bypasses([page]))
    @test isnothing(BRMDocsComparisons.validate_generated_templates([page]))
    source = read(page, String)
    comparison = only(block for block in docs_eval_blocks(source)
                      if occursin(":NewGroupsGuide", block))
    check_stan_pane(BRMDocsComparisons.evaluate_source(Module(), comparison))

    reader = only(m.captures[1] for m in eachmatch(
        r"^```@example new_groups\n(.*?)^```\s*$"ms, source))
    sites, one, five = BRMDocsComparisons.evaluate_source(Module(), reader)
    @test only(values(sites)).block == :b_q_g
    @test one == (1, 2)
    @test five == (5, 2)
end
