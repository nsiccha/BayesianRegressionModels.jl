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
