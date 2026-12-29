# The screen for typed models is independent of the package and app environments.
# Run: julia --startup-file=no test/formula_security.jl
using Test

module FormulaSecurity
include(joinpath(@__DIR__, "..", "src", "formula_screen.jl"))
include(joinpath(@__DIR__, "..", "web-macro", "src", "security.jl"))
end

parsed(source) = Meta.parse("begin\n$source\nend")
screen(source) = FormulaSecurity.brm_formula_violation(parsed(source))
web_screen(source) = FormulaSecurity.walk(parsed(source))

# Every name in the package's `export` statements, read from its source.
function exported_names(path)
    found = Symbol[]
    visit(x) = x isa Expr && (x.head === :export ? append!(found, x.args) : foreach(visit, x.args))
    visit(Meta.parseall(read(path, String); filename=path))
    found
end

@testset "every export for formulas is allowed or excluded with a reason" begin
    exports = exported_names(joinpath(@__DIR__, "..", "src", "BayesianRegressionModels.jl"))
    @test length(exports) > 400
    allowed = FormulaSecurity.brm_formula_calls()
    excluded = FormulaSecurity._BRM_FORMULA_EXCLUSIONS
    @test isempty(intersect(allowed, keys(excluded)))
    # Not formula vocabulary: the names with a package prefix, which work on a
    # built model, a fit or its draws or are bodies of the backends, and these.
    prefixed(name) = occursin(r"^(brm_|BRM|rk_|_|@)", string(name))
    other = Set(Symbol.(split("""
        AbstractAdaptiveCenteringBlock AbstractColumn AdaptiveCenteringBlock Data
        DataColumn ExprColumn GaussianBlockLaplace GenerativeDeclaration GenerativePlan
        LearnedCentering LikelihoodColumn LinearCoupling LowRankGlobal MaybeData
        MeanFieldGlobal MissingColumn NamedColumn R2D2AdaptiveCenteringBlock RKBRMI
        RKDesignBinder RanefBlock S2ZEffectBlock SBBRMI TotalEffectBlock
        adaptive_centering_blocks adaptive_centering_cells adaptive_centering_controls
        adaptive_centering_log_scale adaptive_centering_scale_table
        adaptive_centering_frame adaptive_centering_problem brm column_data compiles
        data_args data_columns dependencies description_texts effect_priors generative_plan
        getargs getf getkwargs getop grouping_factors hierarchical_outcomes
        hsgp_boundary_check hsgp_coordinate_draws hsgp_population_curve hsgp_transform_draws
        hurdle_poisson hurdle_poisson_lpmf hurdle_poisson_lpmfs hurdle_poisson_rng
        linear_predictor_args linear_predictor_op linear_predictors maybedata mi_merge
        modeled_covariates multi_membership_correlated multi_membership_intercept
        multi_std_normal multi_std_normal_lpdf name outcomes parameter_draws parse!
        popcoefnames population_draws population_model predictors primary_lp priors_of
        prune_responses r2d2_priors ranef_b_matrix ranef_blocks ranef_coordinates
        ranef_effect_priors ranefcoefnames recover_population_draws recover_s2z_draws
        reprocess required_brm_inputs restan_data rkppl_model rkppl_overlay rkppl_source
        s2z_effect_blocks select_hsgp_centeredness select_ranef_centeredness
        select_s2z_centeredness select_s2z_rho select_total_centeredness stan_data
        structure_of term_draws term_priors total_effect_blocks transpiles transport_draws
        zero_inflated_poisson zero_inflated_poisson_lpmf zero_inflated_poisson_lpmfs
        zero_inflated_poisson_rng""")))
    unclassified = [name for name in exports if !prefixed(name) && !(name in allowed) &&
                    !haskey(excluded, name) && !(name in other)]
    # A new name here: does calling it only calculate from its arguments? Then it
    # belongs in `_BRM_FORMULA_CALLS`, else in `_BRM_FORMULA_EXCLUSIONS`.
    @test isempty(unclassified)
    # The lists hold no names that are gone.
    @test isempty(setdiff(keys(excluded), exports))
    @test isempty(setdiff(other, exports))
    @test isempty(intersect(other, union(allowed, keys(excluded))))
end

@testset "BRM's formula vocabulary, and what stays out of it" begin
    for source in (
        "mu ~ 1 + rw(week) + car(region; adjacency=W) + multigroup((x, y); k=5)",
        "effect(mu, :) ~ r2d2(mean_R2=0.5, prec_R2=2)",
        "L ~ LKJCovarianceFactor(2; scale_prior=Exponential(1))",
        "mi([x, z]) ~ MvNormalCholesky([mu_x, mu_z], L)",
        "sigma ~ restricted(Normal(0, 1), 0, 2)",
        "y .~ weighted.(Normal.(mu, sigma), aweights(k))",
        "delay .~ double_interval_censored.(LogNormal.(mu, sigma), Uniform(0, 1))",
        "y .~ Logistic.(mu, log1pexp(s))",
    )
        @testset "$source" begin
            @test isnothing(screen(source))
        end
    end
    # `constant` would read the module the model is built in, the solvers and
    # `kernel` run code they are given, and a plate's body is any Julia statement.
    for (source, kind) in (
        "key = constant(ENV[\"HOME\"])" => :call,
        "path = constant(DEPOT_PATH)" => :call,
        "x = ode_rk45(f, y0, 0, t)" => :call,
        "x = kernel(a, b)" => :call,
        "@plate for i in 1:3\n x[i] ~ Normal(0, 1)\nend" => :macro,
        "@scan begin\n x[1] = 1\nend" => :macro,
        "y .~ Normal.(Base.exit(), 1)" => :callee,
        "y .~ Normal.(effect(mu, x), 1)" => :address,
        "ENV[1] = 2" => :statement,
        "f = x -> x" => :expression,
        "y .~ Normal.(\"\$(exit())\", 1)" => :expression,
    )
        @testset "$source" begin
            violation = screen(source)
            @test violation isa FormulaSecurity.BRMFormulaViolation
            @test violation.kind === kind
        end
    end
    @test screen("mu = unlisted(x)").found === :unlisted
end

@testset "an application's own functions" begin
    @test !isnothing(screen("mu = clearance(x)"))
    calls = push!(FormulaSecurity.brm_formula_calls(), :clearance)
    @test isnothing(FormulaSecurity.brm_formula_violation(parsed("mu = clearance(x)"); calls))
    @test isnothing(FormulaSecurity.brm_formula_violation(parsed("mu = clearance.(x)"); calls))
    # One application's names do not reach the next one.
    @test !isnothing(screen("mu = clearance(x)"))
end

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
            @test violation isa FormulaSecurity.BRMFormulaViolation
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
    @test screen("y ~ Normal(@other(1 + x), 1)") isa FormulaSecurity.BRMFormulaViolation
    @test screen("y ~ Normal(@brm(@brm(1 + x)), 1)") isa FormulaSecurity.BRMFormulaViolation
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
        @test screen(source) isa FormulaSecurity.BRMFormulaViolation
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
            @test screen(source) isa FormulaSecurity.BRMFormulaViolation
        end
    end
end

@testset "built-in web formulas retain admission" begin
    examples = joinpath(@__DIR__, "..", "web-macro", "examples")
    files = filter(path -> endswith(path, ".jl"), sort(readdir(examples; join=true)))
    @test !isempty(files)
    for file in files
        @testset "$(basename(file))" begin
            @test isnothing(web_screen(read(file, String)))
        end
    end
end
