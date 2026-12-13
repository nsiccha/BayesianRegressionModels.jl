# The web formula screen is independent of the app and package environments.
# Run: julia --startup-file=no test/formula_security.jl
using Test

module FormulaSecurity
include(joinpath(@__DIR__, "..", "web-macro", "src", "security.jl"))
end

screen(source) = FormulaSecurity.walk(Meta.parse("begin\n$source\nend"))

@testset "formula calls resolve only allowlisted bare names" begin
    # These are parsed and screened, never evaluated. A block callee's indexed
    # assignment would otherwise run while the macro resolves its function,
    # before any backend has a chance to reject the resulting model.
    for source in (
        "y ~ (FORMULA_SECURITY_PROBE[1] = 7; Normal)(mu, 1)",
        "y ~ (FORMULA_SECURITY_PROBE[1] = 7)(mu, 1)",
        "y ~ [Normal][1](mu, 1)",
        "y ~ (Normal, Poisson)[1](mu, 1)",
        "y ~ (:Normal)(mu, 1)",
        "y ~ Normal{Float64}(mu, 1)",
        "y ~ Normal(Normal(0, 1)(mu), 1)",
    )
        @testset "$source" begin
            violation = screen(source)
            @test violation isa FormulaSecurity.FormulaSecurityError
            @test occursin("bare allowlisted function name", sprint(showerror, violation))
        end
    end

    @test isnothing(screen("mu ~ 1 + x + (1 | g); y ~ Normal(mu, 1)"))
    @test isnothing(screen("mu = log(x); y ~ Normal(mu, 1)"))
    @test isnothing(screen("y ~ Normal(@brm(1 + x), 1)"))
    @test isnothing(screen("mu ~ hsgp(x; k=10, by=g); y ~ Normal(mu, 1)"))

    # Preserve the existing diagnostics and nested-macro restriction.
    @test occursin("not in the formula allowlist",
                   sprint(showerror, screen("y ~ not_a_formula_function(mu)")))
    @test occursin("qualified/dotted calls are not allowed",
                   sprint(showerror, screen("y ~ Base.identity(mu)")))
    @test screen("y ~ Normal(@other(1 + x), 1)") isa FormulaSecurity.FormulaSecurityError
    @test screen("y ~ Normal(@brm(@brm(1 + x)), 1)") isa FormulaSecurity.FormulaSecurityError
end

@testset "broadcast calls and per-entry statements" begin
    @test isnothing(screen("Normal.(mu, sigma)"))
    @test isnothing(screen("y .~ Normal(0, 1)"))
    @test isnothing(screen("loc ~ 1; log(err) ~ 1; y1 .~ Normal.(loc, err)"))
    @test isnothing(screen("k1 .~ Poisson.(exp.(loc + log.(exposure)))"))
    @test isnothing(screen("y .~ Normal.(@brm(1 + x), 1)"))

    for source in (
        "unlisted.(mu)",
        "Base.identity",
        "Base.identity.(mu)",
        "Normal.(Base.identity(mu), 1)",
        "Normal.(unlisted.(mu), 1)",
        "[Normal][1].(mu, 1)",
        "Normal(0, 1).(mu)",
        "y .~ Normal.(mu, 1; extra=unlisted(x))",
        "y .~ Normal.(@brm(z .~ Normal.(mu, 1)), 1)",
        "y .~ Normal.(@brm(1 + (z ~ x)), 1)",
        "y .~ Normal.((z .~ x), 1)",
    )
        @test screen(source) isa FormulaSecurity.FormulaSecurityError
    end
end

@testset "built-in web formulas retain admission" begin
    examples = joinpath(@__DIR__, "..", "web-macro", "examples")
    files = filter(path -> endswith(path, ".jl"), sort(readdir(examples; join=true)))
    @test !isempty(files)
    for file in files
        @testset "$(basename(file))" begin
            @test isnothing(screen(read(file, String)))
        end
    end
end
