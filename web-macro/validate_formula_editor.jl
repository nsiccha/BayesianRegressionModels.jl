# Run from the repository root with
# julia --project=web-macro web-macro/validate_formula_editor.jl
# Drive the registered HTTP handler in process. No listener or Stan compiler is needed.
using Test
using HTMXObjects

cd(mktempdir())
include(joinpath(@__DIR__, "src", "BRMMacroWeb.jl"))

@testset "the formula editor builds its default through the Stan route" begin
    app = BRMMacroWeb.AppContext()
    HTMXObjects.route!(app)
    @test occursin("y1 .~ Normal.(loc, err)", app.default_formula)
    request = HTTP.Request("GET", "/pipeline/stan", ["Accept" => "text/plain"])
    handler = first(HTTP.Handlers.gethandler(HTMXObjects.ROUTER, request))
    @test handler !== HTTP.Handlers.default404
    response = handler(request)
    @test response.status == 200
    code = String(response.body)
    @test occursin(r"\bmodel\s*\{", code)
    @test occursin("normal", code)
    @test occursin("y1", code)
end
