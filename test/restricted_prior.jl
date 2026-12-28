# test/restricted_prior.jl — `restricted(D, lower, upper)`: a prior law that is
# `D`'s density on the bounds, not renormalized (Stan's law for a bounded
# declaration), and the deprecation of `D(...; lower, upper)` keywords on a
# prior in its favour (decision 0q18o98, todo 2026-10-29T23-49-52-862-1e4wxe4).
#
# Covered: the spelling rewrites to the declaration-bound form the backends
# read; the keyword form warns, `restricted` and `truncated` do not; RK emits
# RKPPL's `restricted`; SBBRMI declares
# the bounds and keeps the plain statement (StanBlocks 0.2.7's `restricted`,
# todo 2026-10-29T23-49-53-197-18t54wh); malformed spellings are refused.
#
# Run: julia --project=test test/restricted_prior.jl

using Test
using BayesianRegressionModels, Distributions, StanBlocks
using ReactiveKernels, ReactiveKernelsPPL
const BRM = BayesianRegressionModels

const DATA = (; y=[0.1, -0.2])
operations(brmi) = sprint(show, getfield(brmi, :operations))

# First, before anything warns in this process: an unbound statement over a data
# vector is an omitted response (brm-use "Which unbound statements are
# observations"), and its keywords bound its draw; they are not deprecated.
@testset "an omitted response's lower/upper keywords do not warn" begin
    omitted = @brm begin
        a .~ Normal.(0.0, ws; lower=0.0)
        y .~ Normal.(sum(a), 1.0)
    end
    @test_logs omitted((; ws=[0.5, 0.7, 0.9], y=[1.0]))
end

@testset "restricted rewrites to the declaration-bound form, without a warning" begin
    restricted_form = @test_logs @brm begin
        location ~ Normal(0, 1)
        bounded ~ restricted(Normal(0.2, 0.7), location, location + 2)
        y .~ Normal.(bounded, 1)
    end
    keyword_form = @brm begin
        location ~ Normal(0, 1)
        bounded ~ Normal(0.2, 0.7; lower=location, upper=location + 2)
        y .~ Normal.(bounded, 1)
    end
    by_keywords = @brm begin
        location ~ Normal(0, 1)
        bounded ~ restricted(Normal(0.2, 0.7); lower=location, upper=location + 2)
        y .~ Normal.(bounded, 1)
    end
    brmi = @test_logs restricted_form(DATA)
    deprecated = @test_logs (:warn, r"`lower`/`upper` keywords on a prior.*deprecated") keyword_form(DATA)
    @test operations(brmi) == operations(deprecated) == operations(by_keywords(DATA))
    # `truncated` is the normalized law and stays as written.
    normalized = @brm begin
        bounded ~ truncated(Normal(0.2, 0.7), 0.0, 1.0)
        y .~ Normal.(bounded, 1)
    end
    @test_logs normalized(DATA)
end

@testset "restricted works on marker priors: sd, effect, me latent" begin
    data = (; y=[0.1, -0.2, 0.4, 0.3], x=[0.5, -1.0, 0.2, 1.1], xo=[0.4, -0.9, 0.1, 1.0],
        g=["a", "a", "b", "b"])
    with_restricted = @brm begin
        center ~ Normal(0, 1)
        mu ~ 1 + x + me(xo, 0.3) + (1 | g)
        sd(:, g) ~ restricted(Exponential(0.5); upper=2.0)
        effect(mu, x) ~ restricted(Normal(0.75, 0.5), 0.0, 2.0)
        latent(mu, me(xo)) ~ restricted(Cauchy(center, 1); lower=-0.5, upper=0.5)
        y .~ Normal.(mu, 1.0)
    end
    with_keywords = @brm begin
        center ~ Normal(0, 1)
        mu ~ 1 + x + me(xo, 0.3) + (1 | g)
        sd(:, g) ~ Exponential(0.5; upper=2.0)
        effect(mu, x) ~ Normal(0.75, 0.5; lower=0.0, upper=2.0)
        latent(mu, me(xo)) ~ Cauchy(center, 1; lower=-0.5, upper=0.5)
        y .~ Normal.(mu, 1.0)
    end
    @test operations(@test_logs with_restricted(data)) == operations(with_keywords(data))
end

@testset "RK emits RKPPL's restricted" begin
    model = @brm begin
        location ~ Normal(0, 1)
        bounded ~ restricted(Normal(location, 0.7), -1.0, 3.0)
        y .~ Normal.(bounded, 1)
    end
    main = sprint(Base.show_unquoted, BRM._rk_emit_ast(BRM._brm_rk_plan(model(DATA))).main)
    @test occursin("bounded ~ restricted(Normal(location, 0.7), -1.0, 3.0)", main)
end

@testset "SBBRMI declares the bounds and keeps the plain statement" begin
    model = @brm begin
        location ~ Normal(0, 1)
        bounded ~ restricted(Normal(0.2, 0.7), location, location + 2)
        y .~ Normal.(bounded, 1)
    end
    sb = SBBRMI(model(DATA); mod=@__MODULE__)
    code = StanBlocks.stan_code(sb)
    @test occursin("real<lower=location, upper=(location + 2)> bounded;", code)
    @test occursin("bounded ~ normal(0.2, 0.7);", code)
    @test !occursin("conditioning", code)
    @test StanBlocks.stanc_check(code; warn_pedantic=false).ok
    # The plan records the family and its bounds, as for the keyword spelling.
    declaration = only(d for d in BRM.generative_plan(sb).declarations
                       if d.target === :bounded)
    @test declaration.family === :normal
    @test keys(declaration.constraints) == (:lower, :upper)

    # A margin of a vector prior over several families (StanBlocks' `vcat`)
    # keeps its plain kernel when its argument is sampled.
    blocks = @brm (; y=[0.1, -0.2, 0.3, 0.0, 0.5, -0.1], x=[-1.0, 0.0, 1.0, 0.5, -0.5, 0.2],
                   g=[1, 1, 2, 2, 3, 3]) begin
        h ~ Normal(0, 1)
        mu ~ 1 + x + (1 + x | p | g)
        sd(:, p) ~ Exponential(2)
        sd(mu, p, x) ~ Normal(h, 0.5)
        y .~ Normal.(mu, 1)
    end
    vector_code = StanBlocks.stan_code(SBBRMI(blocks; mod=@__MODULE__))
    model_block = vector_code[first(findfirst(r"\nmodel \{", vector_code)):end]
    @test occursin("b_p_g_tau[2] ~ normal(h, 0.5);", model_block)
    @test !occursin("conditioning", model_block)
    @test StanBlocks.stanc_check(vector_code; warn_pedantic=false).ok
end

@testset "malformed restricted spellings are refused by name" begin
    message(f) = try f(); "" catch e; sprint(showerror, e) end
    no_bounds = @brm begin
        x ~ restricted(Normal(0, 1))
        y ~ Normal(x, 1)
    end
    @test occursin("`restricted` takes a distribution and its bounds",
        message(() -> no_bounds(DATA)))
    nested = @brm begin
        x ~ restricted(Normal(0, 1; lower=0), 0, 1)
        y ~ Normal(x, 1)
    end
    @test occursin("without `lower`/`upper` keywords of its own",
        message(() -> nested(DATA)))
end

# A prior-only program draws a `restricted` prior in generated quantities only
# when its mass inside its bounds is constant; otherwise StanBlocks keeps it a
# sampled parameter with what its bounds and arguments read (stanblocks-use
# §8.1). Check the warning against Stan's actual parameter block.
@testset "the prior-program warning names only restricted priors that stay sampled" begin
    forward = r"^(?!.*(?:restricted|sampler)).*unconditioned \(prior\) program.*forward-simulate"s
    sampled = r"^(?!.*`spread`).*unconditioned \(prior\) program.*needs a sampler for `bounded`\..*`restricted`"s
    moving = @brm begin
        location ~ Normal(0, 1)
        bounded ~ restricted(Normal(0.2, 0.7), location, location + 2)
        y ~ Normal(bounded, 0.8)
    end
    sb = @test_logs (:warn, sampled) SBBRMI(
        moving((; dummy=[1.0])); mod=@__MODULE__)
    code = StanBlocks.stan_code(sb)
    @test StanBlocks.stanc_check(code).ok
    parameters = match(r"(?ms)^parameters \{\n(.*?)^\}", code).captures[1]
    @test occursin("real location;", parameters)
    @test occursin("> bounded;", parameters)

    # A fixed interval, a data scale and a sampled scale cut at the mean
    # all leave the sampler's parameter block empty.
    constant = @brm begin
        bounded ~ restricted(Normal(0.2, 0.7), 0.0, 2.0)
        y ~ Normal(bounded, 0.8)
    end
    data_scale = @brm begin
        bounded ~ restricted(Normal(0.0, width); lower=0.0)
        y ~ Normal(0.0, bounded)
    end
    sampled_scale = @brm begin
        width ~ Exponential(1.0)
        bounded ~ restricted(Normal(0.0, width); lower=0.0)
        y ~ Normal(0.0, bounded)
    end
    for (model, data, rng) in ((constant, (; dummy=[1.0]), "conditioning_normal_rng"),
                               (data_scale, (; width=1.5), "lower_conditioning_normal_rng"),
                               (sampled_scale, (; dummy=[1.0]), "lower_conditioning_normal_rng"))
        sb = @test_logs (:warn, forward) SBBRMI(model(data); mod=@__MODULE__)
        code = StanBlocks.stan_code(sb)
        @test isempty(strip(match(r"(?ms)^parameters \{\n(.*?)^\}", code).captures[1]))
        @test occursin("bounded = $rng(", code)
    end

    # A nonempty parameter block alone does not tell us which prior to name.
    mixed = @brm begin
        spread ~ restricted(Normal(0.0, 1.0); lower=0.0)
        location ~ Normal(0, 1)
        bounded ~ restricted(Normal(location, 0.7); lower=0.0)
        y ~ Normal(bounded, spread)
    end
    sb = @test_logs (:warn, sampled) SBBRMI(mixed((; dummy=[1.0])); mod=@__MODULE__)
    code = StanBlocks.stan_code(sb)
    parameters = match(r"(?ms)^parameters \{\n(.*?)^\}", code).captures[1]
    @test occursin("> bounded;", parameters)
    @test !occursin("spread", parameters)
    @test occursin("spread = lower_conditioning_normal_rng(", code)

    # Without a restricted prior the warning does not mention one.
    plain = @brm begin
        location ~ Normal(0, 1)
        y ~ Normal(location, 0.8)
    end
    @test_logs (:warn, forward) SBBRMI(
        plain((; dummy=[1.0])); mod=@__MODULE__)
end

@testset "a printed model writes bounds as restricted, its stored text does not change" begin
    data = (; y=[0.1, -0.2, 0.4, 0.3], x=[0.5, -1.0, 0.2, 1.1], g=["a", "a", "b", "b"])
    model = @brm begin
        location ~ Normal(0, 1)
        bounded ~ restricted(Normal(0.2, 0.7), location, location + 2)
        scale ~ restricted(LocationScale(0.0, 2.5, TDist(3)); lower=0.0)
        cut ~ truncated(Normal(0, 1), 0.0, 1.0)
        mu ~ 1 + x + (1 | g)
        sd(:, g) ~ restricted(Exponential(0.5); upper=2.0)
        effect(mu, x) ~ restricted(Normal(0.75, 0.5), 0.0, 2.0)
        y .~ Normal.(mu .+ bounded .+ cut, scale)
    end
    brmi = model(data)
    text = string(brmi)
    for line in ("bounded ~ restricted(Normal(0.2, 0.7); lower=location, upper=location + 2)",
                 "scale ~ restricted(LocationScale(0.0, 2.5, TDist(3)); lower=0.0)",
                 "cut ~ truncated(Normal(0, 1), 0.0, 1.0)",
                 "sd(:, g) ~ restricted(Exponential(0.5); upper=2.0)",
                 "effect(mu, x) ~ restricted(Normal(0.75, 0.5); lower=0.0, upper=2.0)")
        @test line in split(text, "\n")
    end
    # Fitted states of earlier versions hold the declaration-bound form.
    declaration = BRM._brm_declaration_text(brmi)
    @test occursin("bounded ~ Normal(0.2, 0.7; lower=location, upper=location + 2)", declaration)
    @test !occursin("restricted", declaration)
    # The printed text is the same model again. The logger ignores `maxlog`, so
    # a warning an earlier testset used up would show.
    logger = Test.TestLogger(; min_level=Base.CoreLogging.Warn, respect_maxlog=false)
    copied = Base.CoreLogging.with_logger(logger) do
        brm(text; mod=@__MODULE__)(data)
    end
    @test isempty(logger.logs)
    @test BRM._brm_declaration_text(copied) == declaration
    @test string(copied) == text

    # `upper` of a delay law is its observation cutoff, not a prior's bound.
    delays = @brm (; delay=[1.0, 2.0, 4.0]) begin
        mu ~ Normal(1, 0.5)
        delay .~ double_interval_censored.(LogNormal.(mu, 0.5); upper=10.0, interval=1.0)
    end
    @test occursin("upper=10.0", string(delays))
    @test !occursin("restricted", string(delays))
end

println("restricted_prior.jl: all testsets passed")
