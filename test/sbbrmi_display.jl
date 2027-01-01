# Run: julia --project=test test/sbbrmi_display.jl
# Displayed configurations must reconstruct the executable model, including its
# priors and data bindings. No sampling is needed to verify this display path.
using Test, BayesianRegressionModels, StanBlocks, Distributions
const BRM = BayesianRegressionModels
# Julia methods and SLIC values the Stan extension defines for its own use.
const SBExt = Base.get_extension(BayesianRegressionModels, :BayesianRegressionModelsStanBlocksExt)

function display_roundtrip(sb)
    before = StanBlocks.stan_code(sb)
    data_before = deepcopy(sb.data)
    text = sprint(show, sb)
    @test !occursin("SlicModel(untraced", text)
    # Parse what the reader sees, rather than evaluating the printer's internal
    # AST: quoting and namespacing errors must fail this roundtrip too.
    sections = split(text, "emitted @slic body:\n"; limit=2)
    mod = Module(gensym(:DisplayedSBBRMI))
    Core.eval(mod, :(using BayesianRegressionModels, StanBlocks))
    header = split(sections[1], "configured submodels:\n"; limit=2)
    # BRM's SLIC submodels are its StanBlocks extension's; the display binds
    # the ones its body names (`name = BayesianRegressionModels.brm_stan_submodel(:name)`).
    cited = split(header[1], "BRM submodels:\n"; limit=2)
    if length(cited) == 2
        Core.eval(mod, Meta.parse("begin\n" * cited[2] * "\nend"))
    end
    if length(header) == 2
        Core.eval(mod, Meta.parse("begin\n" * header[2] * "\nend"))
    end
    body = Meta.parse(sections[2])
    rebuilt = StanBlocks.SlicModel(body, sb.data, mod)
    @test StanBlocks.stan_code(rebuilt) == before
    @test StanBlocks.stan_code(sb) == before
    @test sb.data == data_before
    @test StanBlocks.stanc_check(before; warn_pedantic=false).ok
    text
end

@testset "configured SBBRMI display" begin
    df = (; x=collect(range(-1., 1.; length=24)), y=sin.(1:24))
    shared = @brm df begin
        mu ~ hsgp(x; k=5)
        eta ~ hsgp(x; k=5)
        length_scale(:, hsgp(x)) ~ LogNormal(0, 4)
        sd(:, hsgp(x)) ~ LogNormal(0, 4)
        y .~ Normal.(mu, exp.(eta))
    end
    sb = SBBRMI(shared)
    text = display_roundtrip(sb)
    @test length(findall("Base.merge(", text)) == 1
    @test length(findall("_sb_hsgp_configured_1", text)) == 3 # definition + two calls
    @test occursin("rho_iso ~ restricted(lognormal, 0.0, 4.0", text)
    @test occursin("sigma ~ restricted(lognormal, 0.0, 4.0", text)
    @test occursin("brm_hsgp_sqrt_spd", string(SBExt._sb_hsgp.model))
    @test !occursin("brm_hsgp_sqrt_spd", text) # no nested implementation expansion

    distinct = @brm df begin
        mu ~ hsgp(x; k=5)
        eta ~ hsgp(x; k=5)
        length_scale(mu, hsgp(x)) ~ LogNormal(0, 4)
        length_scale(eta, hsgp(x)) ~ Gamma(2, 3)
        y .~ Normal.(mu, exp.(eta))
    end
    text = display_roundtrip(SBBRMI(distinct))
    @test length(findall("Base.merge(", text)) == 2
    @test occursin("_sb_hsgp_configured_2", text)
    @test occursin("restricted(gamma, 2.0, 1.0 ./ 3.0", text)

    unconfigured = @brm df begin
        mu ~ hsgp(x; k=5)
        y .~ Normal.(mu, 1.)
    end
    default_sb = SBBRMI(unconfigured)
    text = display_roundtrip(default_sb)
    @test !occursin("configured submodels:", text)
    @test endswith(text, sprint(print, default_sb.model.model))

    # Native positive-prior vector configuration uses a different template and
    # must not be mistaken for a GP merely because a scale prior looks similar.
    grouped = @brm (; df..., group=repeat(1:4; inner=6)) begin
        mu ~ 1 + (1 | site | group)
        sd(:, site) ~ Cauchy(0, 2)
        y .~ Normal.(mu, 1.)
    end
    text = display_roundtrip(SBBRMI(grouped))
    @test occursin("tau ~ restricted(cauchy, ", text)
    # The block has one margin, so it calls its family's single-margin form,
    # which the display names rather than printing an untraced submodel. One
    # margin of the generic family and of `ranef_correlated_draws` is the same
    # submodel (neither has a correlation factor), so either name reproduces it.
    @test occursin("BayesianRegressionModels._sb_single_margin_ranef(" *
                   "BayesianRegressionModels.brm_stan_submodel(:ranef_correlated_draws)", text)
    correlated = @brm (; df..., group=repeat(1:4; inner=6)) begin
        mu ~ 1 + x + (1 + x | site | group)
        sd(:, site) ~ Cauchy(0, 2)
        y .~ Normal.(mu, 1.)
    end
    text = display_roundtrip(SBBRMI(correlated))
    @test occursin("tau ~ restricted(cauchy, ", text)
    @test occursin("ranef_correlated_draws_generic", text)
    @test !occursin("_sb_single_margin_ranef", text)
    plain = @brm (; df..., group=repeat(1:4; inner=6)) begin
        mu ~ 1 + (1 | site | group)
        y .~ Normal.(mu, 1.)
    end
    text = display_roundtrip(SBBRMI(plain))
    @test occursin("ranef_correlated_draws_single_margin_1 = " *
                   "BayesianRegressionModels._sb_single_margin_ranef(", text)

    # Replaying on new data retains the display behavior.
    display_roundtrip(reprocess(sb, (; x=df.x .+ 0.1, y=df.y)))

    # An input with the natural alias spelling must keep its identity.
    collision_data = merge(sb.data, Dict(:_sb_hsgp_configured_1 => 2.0))
    collision = SBBRMI(sb.parent,
        StanBlocks.SlicModel(sb.model.model, collision_data, sb.model.mod),
        collision_data, sb.preproc)
    parts = BRM._sb_display_parts(collision)
    @test only(parts.definitions).args[1] === :_sb_hsgp_configured_2

    templates = BRM._sb_display_templates()
    unrelated = StanBlocks.@slic begin
        fresh ~ normal(2, 7)
        return fresh
    end
    @test isnothing(BRM._sb_display_configuration(unrelated, templates))
    # A changed data dictionary cannot borrow a familiar name.
    base = SBExt._sb_hsgp
    @test isnothing(BRM._sb_display_configuration(
        StanBlocks.SlicModel(base.model, Dict(:rho_lower=>1.), base.mod), templates))
end

@testset "a bounded prior's restricted reads back by its builtin name" begin
    # A bounded prior is StanBlocks' `restricted` spliced as a function value,
    # which Julia prints `(StanBlocks.builtin.restricted)(…)`: a module path a
    # `@slic` body refuses. The display names a StanBlocks builtin bare.
    df = (; x=collect(range(-1., 1.; length=24)), y=sin.(1:24))
    configured = @brm df begin
        mu ~ hsgp(x; k=5)
        length_scale(:, hsgp(x)) ~ LogNormal(0, 4)
        y .~ Normal.(mu, 1.)
    end
    text = display_roundtrip(SBBRMI(configured))
    @test occursin("rho_iso ~ restricted(lognormal, 0.0, 4.0; lower = 0.0)", text)
    @test !occursin("StanBlocks.builtin", text)
    # Outside any configured submodel, in the emitted body itself.
    bounded = @brm df begin
        mu ~ 1 + x
        sigma ~ restricted(Normal(0, 1); lower=0.5)
        y .~ Normal.(mu, sigma)
    end
    text = display_roundtrip(SBBRMI(bounded))
    @test occursin("sigma ~ restricted(normal, ", text)
    @test !occursin("StanBlocks.builtin", text)
end

# A cell can call functions of BRM's, spliced as values. The display binds each by
# its name, since a `@slic` body refuses the module path such a value prints as.
@testset "a printed model binds the BRM functions its cells call" begin
    df = (; x=[1.0, 2.0, 3.0, 4.0], y=[0.1, -0.2, 0.4, 0.3], g=["b", "a", "b", "a"],
        level=["a", "b"], total=[0.3, 0.1])
    gathered = @brm df begin
        mu ~ 1 + x
        rows = groups(g => level)
        @plate for i in eachindex(total)
            total[i] ~ Normal(sum(mu[rows[i]]), 1)
        end
        y .~ Normal.(mu, 1)
    end
    collected = @brm df begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(x)
            v[i] = a .* x[i] .* [1.0, 2.0]
        end
        @plate for i in eachindex(y)
            y[i] ~ Normal(sum(v[i]), 1)
        end
    end
    for (model, name) in ((gathered, "brm_linear_read"), (collected, "brm_plate_cells"))
        header, body = split(display_roundtrip(SBBRMI(model)), "emitted @slic body:\n")
        @test occursin("\n$name = BayesianRegressionModels.$name\n", header)
        @test occursin("$name(", body)
        # The comments name this file, whose folder can be `BayesianRegressionModels.jl`.
        @test !occursin("BayesianRegressionModels.", replace(body, r"#=.*?=#" => ""))
    end
end

# The statements of a configured submodel are read in BRM's module, which has the names.
@testset "a printed model names the BRM functions its priors call" begin
    df = (; x=[1.0, 2.0, 3.0, 4.0], y=[0.1, -0.2, 0.4, 0.3], g=["b", "a", "b", "a"], rates=[1.0 2.0; 3.0 4.0])
    model = @brm df begin
        sd(mu, g) ~ Exponential(rates[2])
        mu ~ 1 + x + (1 | g)
        y .~ Normal.(mu, 1)
    end
    text = display_roundtrip(SBBRMI(model))
    @test occursin("brm_linear_read(brm_prior_input_rates, 2)", text)
    @test !occursin("BayesianRegressionModels.brm_linear_read", text)
end

# Julia prints the ternary of an expression as an `if` block, which a `@slic` body refuses.
@testset "a printed model keeps its ternaries" begin
    df = (; y=[0.1, -0.2, 0.4, 0.3], x=[1.0, 2.0, 3.0, 4.0], keep=[true, false, true, true], T=4)
    scan = @brm df begin
        a ~ Normal(0, 1)
        @scan begin
            h[1] = a
            for t in 2:T
                h[t] = keep[t] ? h[t - 1] + x[t] * a : 0.5 * a
            end
        end
        y .~ Normal.(h, 1)
    end
    cell = @brm df begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(x)
            h[i] = x[i] > 1.5 && keep[i] ? a * x[i] : (x[i] > 2.5 ? a : -a) + 1.0
        end
        y .~ Normal.(h, 1)
    end
    for model in (scan, cell)
        text = display_roundtrip(SBBRMI(model))
        @test occursin(" ? ", text)
        @test !occursin(r"\bif\b", last(split(text, "emitted @slic body:\n")))
    end
    ext = Base.get_extension(BayesianRegressionModels, :BayesianRegressionModelsStanBlocksExt)
    for written in (:(c ? a : b), :(c ? (1:2) : (2:3)), :(x[c ? (:) : 1]), :(c ? a : d ? b : -a),
            :((c ? a : b) ? d : 2.0), :(c && d ? f(a) : x[2].v), :(f.(c ? a .+ b : [a, b]) + 1),
            :(reduce(c ? (+) : (*), x)))
        @test Meta.parse(sprint(Base.show_unquoted, ext._sb_display_ternaries(written))) == written
    end
end

# BRM assembles these submodels statement by statement, so none is a named
# submodel with changed statements. The display defines each by its body.
@testset "SBBRMI display of assembled submodels" begin
    df = (; u=cos.(1:24), x=collect(range(-1.0, 1.0; length=24)), w=sin.(2:25), y=sin.(1:24),
        z=repeat([-1.0, 0.0, 1.0]; inner=8), g=repeat(1:3; inner=8), h=repeat(1:6; inner=4))
    assembled(text) = length(findall(r"^_sb_assembled_\d+ = "m, text))
    scales = @brm df begin
        mu ~ hsgp(u; k=4, by=g)
        log(length_scale(mu, hsgp(u))) ~ 1 + z + (1 | g)
        log(sd(mu, hsgp(u))) ~ 1 + z
        effect(length_scale(mu, hsgp(u)), z) ~ Normal(0, 0.5)
        y .~ Normal.(mu, 1.0)
    end
    text = display_roundtrip(SBBRMI(scales))
    @test assembled(text) == 1
    @test occursin("_sb_assembled_1(;", last(split(text, "emitted @slic body:\n")))

    # One definition for two calls of the same submodel, another for a different one.
    shared = @brm df begin
        mu ~ hsgp(u; k=4, by=g)
        eta ~ hsgp(u; k=4, by=g)
        nu ~ hsgp(u; k=4, by=g)
        log(length_scale(mu, hsgp(u))) ~ 1 + z
        log(length_scale(eta, hsgp(u))) ~ 1 + z
        log(length_scale(nu, hsgp(u))) ~ 1 + z + (1 | g)
        y .~ Normal.(mu .+ nu, exp.(eta))
    end
    @test assembled(display_roundtrip(SBBRMI(shared))) == 2

    horseshoe = @brm df begin
        mu ~ 1 + x + w
        effect(mu, x) ~ Horseshoe()
        effect(mu, w) ~ Normal(0, 2)
        y .~ Normal.(mu, 1.0)
    end
    @test assembled(display_roundtrip(SBBRMI(horseshoe))) == 1

    # A block per stratum is a named submodel with changed statements.
    stratified = @brm df begin
        mu ~ 1 + (1 + x | gr(h, by=g))
        sd(mu, h) ~ Exponential(2)
        y .~ Normal.(mu, 1.0)
    end
    @test assembled(display_roundtrip(SBBRMI(stratified))) == 0
end
