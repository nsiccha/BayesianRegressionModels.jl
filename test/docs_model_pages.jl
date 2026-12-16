# The state-space, wastewater and filtering docs pages read their declarations from the
# research files by text markers and evaluate the files' helper preludes.
# Evaluate, in page order and as Documenter does, every `@eval` block that reads
# its page's research source, so a moved marker or a broken prelude fails here
# and not only in the Docs workflow. No sampling.
# Run: julia --project=test test/docs_model_pages.jl
using Test, Markdown
using BayesianRegressionModels, StanBlocks

include(joinpath(@__DIR__, "..", "docs", "backend_comparisons.jl"))

const DOCS_MODEL_PAGES = [
    "state-space.md" => "research/ema_ctsem/docs_model.jl",
    "wastewater.md" => "research/wastewater/cdc_ww_inference.jl",
    "filtering.md" => "research/filtering/model.jl",
]

function source_eval_blocks(page, source)
    text = read(joinpath(@__DIR__, "..", "docs", "src", page), String)
    blocks = [m.captures[1] for m in eachmatch(r"^```@eval\n(.*?)^```$"ms, text)]
    filter(block -> occursin(source, block), blocks)
end

@testset "group-projection reference emits native panes and JAX export status" begin
    page = joinpath(@__DIR__, "..", "docs", "src", "terms-reference.md")
    BRMDocsComparisons.validate_no_bypasses([page])
    BRMDocsComparisons.validate_generated_templates([page])
    block = only(source_eval_blocks("terms-reference.md", ":grouping_projection_model"))
    rendered = Core.eval(Module(), Meta.parseall(block; filename=page))
    @test rendered isa Markdown.MD
    panes = [pane for pane in rendered.content if pane isa Markdown.Code]
    @test getfield.(panes[1:6], :language) ==
        ["brm-comparison", "julia", "julia", "julia", "stan", "julia"]
    @test StanBlocks.stanc_check(panes[5].code; warn_pedantic=false).ok
    # The exporter currently refuses the joint grouping projection: its basis
    # reads `brm_level_indices(projection_groups[j], levels[j])` over a tuple
    # whose fields differ in type (ReactiveKernels todo
    # ReactiveKernels:jax-device/todos/2026-11-29T16-25-41-285-0lmbc0a; the
    # earlier fitted-state gap, RK snag jax-data-only-hs-ce4e43d3, is fixed).
    # The page shows that measured boundary as the exporter's own refusal, not
    # a particular message, and switches to the real module once it translates.
    if last(panes).language == "text"
        @test length(panes) == 7
        @test startswith(last(panes).code, "This model has no JAX module yet.\n\nJAXEmissionError")
    else
        @test getfield.(panes[7:8], :language) == ["python", "python"]
        @test occursin("def log_density", panes[8].code)
    end
    mktemp() do path, io
        show(io, MIME"text/markdown"(), rendered)
        close(io)
        @test isnothing(BRMDocsComparisons.validate_required_stan_outputs(
            path, (:grouping_projection_model,)))
    end

    hyper_block = only(source_eval_blocks("terms-reference.md", ":grouped_hsgp_hyper_model"))
    hyper_rendered = Core.eval(Module(), Meta.parseall(hyper_block; filename=page))
    @test hyper_rendered isa Markdown.MD
    hyper_panes = [pane for pane in hyper_rendered.content if pane isa Markdown.Code]
    @test getfield.(hyper_panes[1:6], :language) ==
        ["brm-comparison", "julia", "julia", "julia", "stan", "julia"]
    @test StanBlocks.stanc_check(hyper_panes[5].code; warn_pedantic=false).ok
    if last(hyper_panes).language == "text"
        @test length(hyper_panes) == 7
        @test startswith(last(hyper_panes).code, "This model has no JAX module yet.\n\n")
    else
        @test getfield.(hyper_panes[7:8], :language) == ["python", "python"]
        @test occursin("def log_density", hyper_panes[8].code)
    end
    mktemp() do path, io
        show(io, MIME"text/markdown"(), rendered)
        println(io)
        show(io, MIME"text/markdown"(), hyper_rendered)
        close(io)
        @test isnothing(BRMDocsComparisons.validate_required_stan_outputs(
            path, (:grouping_projection_model, :grouped_hsgp_hyper_model)))
    end
end

for (page, source) in DOCS_MODEL_PAGES
    @testset "docs page $page: blocks reading $source" begin
        blocks = source_eval_blocks(page, source)
        # The declaration region and shared prelude, and the backend comparisons.
        @test length(blocks) >= 2
        rendered = map(blocks) do block
            Core.eval(Module(), Meta.parseall(block; filename=page))
        end
        # A page can compare several of its source's models, one block each.
        comparisons = [result for (block, result) in zip(blocks, rendered)
                       if occursin("BRMDocsComparisons.comparison(", block)]
        @test !isempty(comparisons)
        for comparison in comparisons
            @test comparison isa Markdown.MD
            stan = [pane.code for pane in comparison.content
                    if pane isa Markdown.Code && pane.language == "stan"]
            @test length(stan) == 1
            @test StanBlocks.stanc_check(only(stan); warn_pedantic=false).ok
            # These models' JAX modules need ReactiveKernels 0.1.180 (test/README.md);
            # on it the page's JAX pane holds the module, not the emission error.
            if pkgversion(BRMDocsComparisons.ReactiveKernels) >= v"0.1.180"
                panes = [pane.code for pane in comparison.content if pane isa Markdown.Code]
                @test !any(code -> occursin("no JAX module yet", code), panes)
                @test any(code -> occursin("def log_density(", code), panes)
            end
        end
    end
end
