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
    @test !isnothing(handler)
    response = handler(request)
    @test response.status == 200
    code = String(response.body)
    @test occursin(r"\bmodel\s*\{", code)
    @test occursin("normal", code)
    @test occursin("y1", code)
end

@testset "the library page shows BRM's SLIC submodels" begin
    for headers in (Pair{String,String}[], ["HX-Request" => "true"])
        response = HTMXObjects.ROUTER(HTTP.Request("GET", "/library", headers))
        @test response.status == 200
        page = String(response.body)
        for name in ("_sb_hsgp", "_sb_gmrf", "_sb_cat")
            @test occursin("<strong>$name</strong>", page)
        end
    end
end

# The formula check is the only way for text in a request to reach Julia. The
# page that evaluated its `q` directly is gone (user decision `0t0wjii`).
@testset "no page evaluates Julia code outside the formula check" begin
    ran = joinpath(mktempdir(), "ran")
    uri = "/pipeline/debug?" * HTTP.URIs.escapeuri(Dict("q" => "touch($(repr(ran)))"))
    request = HTTP.Request("GET", uri, ["Accept" => "text/plain"])
    @test HTMXObjects.ROUTER(request).status == 404
    @test !ispath(ran)
end

# The screen alone does not show that a spelling builds. Each formula below goes
# through the same route as the editor: screen, macro, BRMI and generated Stan.
@testset "BRM 0.3.0's dotted spellings build through the Stan route" begin
    stan(formula) = begin
        uri = "/pipeline/stan?" * HTTP.URIs.escapeuri(Dict("formula" => formula))
        request = HTTP.Request("GET", uri, ["Accept" => "text/plain"])
        handler = first(HTTP.Handlers.gethandler(HTMXObjects.ROUTER, request))
        response = handler(request)
        (; response.status, code=String(response.body))
    end
    for (label, formula, expected) in (
        ("nonlinear mean", """
            amplitude ~ Normal(0, 1)
            rate ~ Exponential(1)
            err ~ Exponential(1)
            y1 .~ Normal.(amplitude .* exp.(-rate .* exposure), err)""", r"exp\("),
        ("dotted assignment and comparison", """
            slope ~ Normal(0, 1)
            above = a .> 0
            mu = slope .* above .+ b ./ 2
            y1 .~ Normal.(mu, 1)""", r"slope"),
        ("censored law", """
            loc ~ 1 + a
            err ~ Exponential(1)
            y1 .~ censored.(Normal.(loc, err), -10.0, nothing)""", r"normal_l?cdf|censored"),
        ("truncated law", """
            loc ~ 1 + a
            err ~ Exponential(1)
            y1 .~ truncated.(Normal.(loc, err); lower=-10.0)""", r"normal_lccdf|truncated"),
        ("interval-censored law", """
            loc ~ 1 + a
            err ~ Exponential(1)
            k1 .~ interval_censored.(Normal.(loc, err), 100.0)""", r"normal_l?cdf|interval"),
        ("shared probabilities", """
            p ~ Dirichlet(3, 1)
            c1 .~ Categorical.(Ref(p))""", r"categorical"),
        ("mixture", """
            w ~ Dirichlet(2, 1)
            low ~ 1 + a
            high ~ 1 + b
            y1 .~ MixtureModel.(vcat.(Normal.(low, 1), Normal.(high, 1)), Ref(w))""",
            r"log_sum_exp|log_mix|mixture"),
        ("the shipped mixture example",
            read(joinpath(@__DIR__, "examples", "3.5-mixture-models.jl"), String),
            r"log_sum_exp|log_mix|mixture"),
        ("asymmetric Laplace law", """
            loc ~ 1 + a
            y1 .~ SkewDoubleExponential.(loc, 1.0, 0.25)""", r"skew_double_exponential"),
        ("addressed priors", """
            loc ~ 1 + a + (1 + a | g1)
            effect(loc, a) ~ Normal(0, 0.125)
            sd(loc, g1, a) ~ Exponential(0.375)
            cor(:, g1) ~ LKJCholesky(2, 2.5)
            y1 .~ Normal.(loc, 1)""", r"0\.125(?s:.*)"),
        ("addressed length scale", """
            loc ~ 1 + hsgp(a; k=10)
            length_scale(loc, hsgp(a)) ~ LogNormal(0.0625, 1)
            y1 .~ Normal.(loc, 1)""", r"0\.0625"),
    )
        @testset "$label" begin
            result = stan(formula)
            built = result.status == 200 && occursin(r"\bmodel\s*\{", result.code)
            built || @info "$label did not build" result.status first(result.code, 1500)
            @test built
            @test occursin(expected, result.code)
        end
    end
    # The route answers a refusal with its generic error page, so the reason is
    # read from the formula itself.
    formula = "y1 .~ Base.exit.(a)"
    refused = stan(formula)
    @test refused.status == 500
    @test !occursin(r"\bmodel\s*\{", refused.code)
    @test occursin("bare allowlisted function name",
        sprint(showerror, BRMMacroWeb.Formula(formula).violation))
end
