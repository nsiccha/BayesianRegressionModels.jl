# Render the inline centering and grouping examples and the blocks that read
# research sources, including their helper preludes, in page order. No sampling.
# Run: julia --project=test test/docs_model_pages.jl
using Test, Markdown
using BayesianRegressionModels, StanBlocks

include("docs_page_support.jl")

const DOCS_MODEL_PAGES = [
    "state-space.md" => "research/ema_ctsem/docs_model.jl",
    "wastewater.md" => "research/wastewater/cdc_ww_inference.jl",
    "filtering.md" => "research/filtering/model.jl",
]

function source_eval_blocks(page, source)
    text = read(joinpath(@__DIR__, "..", "docs", "src", page), String)
    filter(block -> occursin(source, block), docs_eval_blocks(text))
end

@testset "adaptive centering: configured submodels and Stan" begin
    page = "adaptive-centering.md"
    blocks = source_eval_blocks(page, "Main.BRMDocsComparisons.comparison(")
    @test length(blocks) == 2  # Eight schools and HSGP
    page_module = Module(gensym(:CenteringDocs))
    for block in blocks
        @test occursin("require_stan=true", block)
        rendered = Core.eval(page_module, Meta.parseall(block; filename=page))
        check_stan_pane(rendered)

        # Several panes contain Julia. Only the StanBlocks display prints a
        # SLIC body. Its configured names depend on the submodel and its inputs.
        slic = only(pane.code for pane in rendered.content
                    if pane isa Markdown.Code && pane.language == "julia" &&
                       occursin("emitted @slic body:", pane.code))
        @test !occursin("SlicModel(untraced", slic)
        header, body = split(slic, "emitted @slic body:"; limit=2)
        @test occursin("configured submodels:", header)
        names = [m.captures[1] for m in eachmatch(r"^(\w+)\s*=\s*Base\.merge\("m, header)]
        @test !isempty(names)
        for name in names
            @test occursin(Regex("\\b$name\\("), body)
        end
    end
end

@testset "group-projection reference emits native panes and JAX export status" begin
    page = joinpath(@__DIR__, "..", "docs", "src", "terms-reference.md")
    BRMDocsComparisons.validate_no_bypasses([page])
    BRMDocsComparisons.validate_generated_templates([page])
    block = only(source_eval_blocks("terms-reference.md", ":grouping_projection_model"))
    rendered = Core.eval(Module(), Meta.parseall(block; filename=page))
    check_stan_pane(rendered)
    panes = [pane for pane in rendered.content if pane isa Markdown.Code]
    @test getfield.(panes[1:6], :language) ==
        ["brm-comparison", "julia", "julia", "julia", "stan", "julia"]
    # Depending on the exporter version, the page shows the JAX module or
    # the exporter's own diagnostic for the mixed-type grouping tuple.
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
    # The JAX pane holds the emitted module. The model gives one data value two
    # names (`hsgp_x_level_z = hsgp_x_level_z_fit`); ReactiveKernels 0.2.12
    # (`a52029e5`) plans every function of the module in one graph for that,
    # where 0.1.704 failed with "hsgp_x_level_z is read before it is computed".
    @test !any(pane -> occursin("no JAX module yet", pane.code), hyper_panes)
    @test getfield.(hyper_panes[7:8], :language) == ["python", "python"]
    @test occursin("def prepare_data", hyper_panes[8].code)
    @test occursin("def log_density", hyper_panes[8].code)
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
            check_stan_pane(comparison)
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
