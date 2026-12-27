# Documenter loads the comparison helper in Main. Page blocks refer to it there
# even when test/run.jl includes each test file in a separate module.
if !isdefined(Main, :BRMDocsComparisons)
    Base.include(Main, joinpath(@__DIR__, "..", "docs", "backend_comparisons.jl"))
end
import Main.BRMDocsComparisons

function docs_eval_blocks(source)
    [m.captures[1] for m in eachmatch(r"^```@eval[^\n]*\n(.*?)^```\s*$"ms, source)]
end

function check_stan_pane(rendered)
    @test rendered isa Markdown.MD
    stan = [pane.code for pane in rendered.content
            if pane isa Markdown.Code && pane.language == "stan"]
    @test length(stan) == 1
    @test StanBlocks.stanc_check(only(stan); warn_pedantic=false).ok
end

# The form DocsFits' theme script draws: a `vega-lite` fence holding the
# specification, then the caption as a paragraph that is all italic.
function check_figure(rendered)
    @test rendered isa Markdown.MD
    marker, caption = rendered.content
    @test marker isa Markdown.Code && marker.language == "vega-lite"
    spec = BRMDocsComparisons.JSON.parse(marker.code)
    # Screen readers announce the chart by the description.
    @test haskey(spec, "\$schema") && !isempty(spec["description"])
    @test caption isa Markdown.Paragraph && only(caption.content) isa Markdown.Italic
    @test !isempty(only(only(caption.content).text))
end
