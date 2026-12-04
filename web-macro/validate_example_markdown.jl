#!/usr/bin/env julia
# Synthetic example cards only: no fitting, compilation of Stan models, or listener.
# julia --project=web-macro/app web-macro/validate_example_markdown.jl [output-dir]
using Test, Markdown, HTMXObjects
import HTMX
using BRMMacroWeb

function nodes(node, tag)
    out = HTMX.Node[]
    function visit(x)
        x isa HTMX.Node || return
        HTMX.tag(x) === tag && push!(out, x)
        foreach(visit, HTMX.children(x))
    end
    visit(node)
    out
end

# HTMX gives separately parsed tables fresh pairing ids. Compare content here;
# the assertions below check the actual card's master/detail links separately.
without_pair_ids(text) = replace(text, r"\bid=\"(?:row|detail)-[^\"]*\"" => "")

plain = raw"""
# Example heading

**Strong text**, *emphasis*, `inline_code`, and [reference](/reference).

> Quoted explanation

1. First item
2. Second item

Inline Julia math ``x_i``.

```math
x_i = 1
```
"""
table = raw"""
| Name | Group | | Last |
|:---|:---:|---|---:|
| Beta | **rich cell** and ``x_i`` | | 2 |
| beta detail ||||
| extra full row ||||
| Alpha | [linked cell](/cell) and `code_cell` | | 1 |
| alpha detail ||||
"""

output = isempty(ARGS) ? mktempdir() : abspath(only(ARGS))
mkpath(output)
ctx = BRMMacroWeb.AppContext()
cards = Dict{String,Any}()

@testset "Example card Julia Markdown" begin
    mktempdir() do dir
        for (name, body) in (("plain", plain), ("table", table))
            path = joinpath(dir, name * ".jl")
            write(path, "# label: Synthetic $name\n# tier: 1\n# status: open\n#=\n" * body * "\n=#\n")
            entry = BRMMacroWeb.ExampleEntry(path; __parent__=ctx.examples)
            @test entry.formula === nothing
            card = entry.card.with_preload(""; force_open=true)
            cards[name] = card
            rendered = HTMXObjects.render_markdown(Markdown.parse(entry.body))
            html = repr("text/html", card)
            @test contains(without_pair_ids(html),
                           without_pair_ids(repr("text/html", rendered)))
            for (ext, text) in (("html", html),
                                ("md", HTMXObjects.to_markdown_string(card)),
                                ("hxml", repr("application/vnd.hyperview+xml", card)))
                write(joinpath(output, "$name.$ext"), text)
                markers = name == "plain" ?
                    ("Strong text", "inline_code", "Quoted explanation", "x_i") :
                    ("Beta", "Alpha", "rich cell", "linked cell", "code_cell",
                     "beta detail", "alpha detail", "extra full row", "x_i")
                for marker in markers
                    @test contains(text, marker)
                end
            end
            if name == "plain"
                legacy = HTMX.md_to_node(entry.body)
                for mime in ("text/html", "text/markdown", "application/vnd.hyperview+xml")
                    @test repr(mime, rendered) == repr(mime, legacy)
                end
            end
        end
    end
    card = cards["table"]
    @test length(nodes(card, :table)) == 1
    headers = nodes(card, :th)
    @test length(headers) == 3
    @test HTMX.attrs(headers[1])[:align] == "left"
    @test HTMX.attrs(headers[2])[:align] == "center"
    @test HTMX.attrs(headers[3])[:align] == "right"
    @test HTMX.attrs(headers[2])[:colspan] == "2"
    @test !haskey(HTMX.attrs(headers[2]), :onclick)
    @test contains(HTMX.attrs(headers[3])[:onclick], "sortTable(3,this)")
    beta, bd, extra, alpha, ad = HTMX.children(only(nodes(card, :tbody)))
    @test HTMX.attrs(HTMX.children(beta)[2])[:colspan] == "2"
    @test !haskey(HTMX.attrs(extra), :id)
    for (master, detail) in ((beta, bd), (alpha, ad))
        @test HTMX.attrs(detail)[:id] == replace(HTMX.attrs(master)[:id], "row-" => "detail-"; count=1)
        @test HTMX.attrs(only(HTMX.children(detail)))[:colspan] == "4"
    end
end

# The real card and the same table script used by the app, without network assets.
page = h.html(h.head(sortable_table_js()), h.body(cards["plain"], cards["table"]))
write(joinpath(output, "index.html"), repr("text/html", page))
println("EXAMPLE_MARKDOWN_COMPLETE output=", output)
