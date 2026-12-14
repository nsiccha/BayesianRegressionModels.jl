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

# BRM 0.3.0 requires these spellings and docs/src teaches them.
@testset "BRM 0.3.0's dotted spellings and prior addresses" begin
    for source in (
        "y .~ Normal.(mu, sigma)",
        "mi(y) .~ Normal.(mu, sigma)",
        "y .~ Normal.(a .* exp.(-b .* x), sigma)",
        "mu = a .+ x",
        "mu = (a .- b) ./ 2 .^ c .% 3",
        "conc .~ Normal.(exp.(log_CL .- log_V) .* time, 1)",
        "above = x .> 0",
        "inside = (x .>= 0) .== (x .!= 1)",
        "inside = 0 .< x .<= 1",
        "mu ~ 1 + (slope = hsgp(x; k=5))",
        "y .~ truncated.(Normal.(mu, sigma); lower=0.0)",
        "y .~ censored.(Normal.(mu, s), lloq, nothing)",
        "y .~ interval_censored.(Normal.(mu, s), upper)",
        "k .~ Categorical.(Ref(p))",
        "y .~ MixtureModel.(vcat.(Normal.(m1, s), Normal.(m2, s)), Ref(w))",
        "y .~ MixtureModel.(Ref([Normal(0, 1), Normal(3, 1)]), vcat.(1 .- w, w))",
        "y .~ SkewDoubleExponential.(q, s, 0.25)",
        "effect(mu, x) ~ Normal(0, 1)",
        "effect(mu, :) ~ Normal(0, 1)",
        "effect(mu, x) = 0.5",
        "sd(mu, p, x) ~ Exponential(0.25)",
        "cor(:, p) ~ LKJCholesky(2, 2.5)",
        "length_scale(mu, hsgp(a, b)) ~ truncated(LogNormal(0, 1); lower=0.1)",
    )
        @testset "$source" begin
            @test isnothing(screen(source))
        end
    end

    for source in (
        # Qualified names and computed callees, undotted and dotted.
        "y .~ Base.exit.(x)",
        "mu = (ENV[1] = 2; exp)(x)",
        "mu = (ENV[1] = 2; exp).(x)",
        "y .~ truncated.(Base.exit.(x); lower=0.0)",
        "k .~ Categorical.(Ref(Base.exit()))",
        "y .~ Normal.(a .* unlisted.(x), 1)",
        "y .~ Normal.(a .* unlisted(x), 1)",
        "mu = a .+ \"\$(exit())\"",
        "mu .= a",
        # A block or an indexed assignment inside an expression.
        "mu = exp.((ENV[1] = 2; a))",
        "mu = exp.((a; b))",
        "mu = ENV[1] = 2",
        "mu = exp.(a; by=(ENV[1] = 2))",
        "mu = [ENV[1] = 2]",
        "mu = a[(ENV[1] = 2; 1)]",
        "(ENV[1], mu) = (a, b)",
        "ENV[1] = 2",
        "Ref(a)[] = 2",
        "mu ~ 1 + (ENV[1] = 2; a)",
        "y ~ Normal(@brm(1 + (ENV[1] = 2; a)), 1)",
        "mu .+= a",
        # An address head is a label on the left of a statement, never a call.
        "mu = cor(a, b)",
        "mu = cor.(a, b)",
        "y .~ Normal.(effect(mu, x), 1)",
        "y ~ sd(mu, p)",
        "y ~ Normal(@brm(1 + sd(mu, p)), 1)",
        "sd(mu, p)",
        "log(sd(mu, p)) ~ Normal(0, 1)",
        "sd.(mu, p) ~ Exponential(1)",
        # Its slots and its prior are screened like the rest of the formula.
        "sd(mu, Base.exit()) ~ Exponential(1)",
        "effect(mu, unlisted(x)) ~ Normal(0, 1)",
        "effect(mu, (ENV[1] = 2; x)) ~ Normal(0, 1)",
        "effect(mu, sd(mu, p)) ~ Normal(0, 1)",
        "effect(mu, x) ~ unlisted(0, 1)",
        "effect(mu, x) = Base.exit()",
        "effect(mu, x) = (a; b)",
        "effect(mu, x) = (ENV[1] = 2)",
        # Julia's short function definition, at a line of its own or hidden.
        "exp(x) = 0.5",
        "mu = (exp(x) = 0.5)",
        "mu ~ 1 + (exp(x) = 0.5)",
        "mu = exp.(a; exp(x) = 1)",
        "y .~ Normal.((Normal(a, b) = a), 1)",
    )
        @testset "$source" begin
            @test screen(source) isa FormulaSecurity.FormulaSecurityError
        end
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
