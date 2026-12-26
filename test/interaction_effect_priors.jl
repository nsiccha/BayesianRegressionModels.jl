# test/interaction_effect_priors.jl — `effect(lp, a & b)` whole-interaction priors.
#
# Run: julia --project=. test/interaction_effect_priors.jl
#
# An interaction term is addressable the way the formula spells it:
# `effect(mu, gen & mathz)` sets one shared Normal prior over every beta_pop
# column the term emits, in either operand order. SBBRMI resolves the address
# against the traced `&` terms; the backend-neutral design (RK path)
# carries the same key as the columns' shared block.
using Test
using BayesianRegressionModels
using StanBlocks
import ReactiveKernels, ReactiveKernelsPPL
using Distributions: Exponential, Normal, LogNormal

const BRM = BayesianRegressionModels

# counts.jl-style: Float64 0/1 dummies + standardized math.
const INT_N = 24
const INT_ACAD = Float64.(mod.(1:INT_N, 3) .== 0)
const INT_GEN = Float64.(mod.(1:INT_N, 3) .== 1)
const INT_VOC = Float64.(mod.(1:INT_N, 3) .== 2)
const INT_MATH0 = Float64.(collect(1:INT_N))
const INT_MATHZ =
    (INT_MATH0 .- sum(INT_MATH0) / INT_N) ./
    sqrt(sum((INT_MATH0 .- sum(INT_MATH0) / INT_N) .^ 2) / INT_N)
const INT_DAYSABS = collect(1:INT_N)
const INT_GCODE = Int.(mod.(1:INT_N, 3) .+ 1)
const INT_COUNT_DF =
    (; daysabs=INT_DAYSABS, acad=INT_ACAD, gen=INT_GEN, voc=INT_VOC,
     mathz=INT_MATHZ)

# A macro-expansion failure (where `@brm` address errors raise) escapes a
# surrounding try/catch, so refusal cases eval from string.
function brm_parse_message(formula::String)
    try
        eval(Meta.parse(formula))
        nothing
    catch err
        sprint(showerror, err)
    end
end

@testset "parse: & address accepted, order-insensitive" begin
    brmi = (@brm begin
        log(mu) ~ 0 + acad + gen + voc + mathz + gen & mathz + voc & mathz
        effect(mu, gen & mathz) ~ Normal(0, 2.5)
        phi ~ Exponential(1)
        daysabs .~ NegativeBinomial2.(mu, phi)
    end)(INT_COUNT_DF)
    specs = effect_priors(brmi)
    @test length(specs) == 1
    @test specs[1].predictor === :mu
    @test specs[1].coefficient === Symbol("gen&mathz")
    @test specs[1].family <: Normal
    @test popcoefnames(brmi, :mu) ==
          [:acad, :gen, :voc, :mathz, :int_gen_x_mathz, :int_voc_x_mathz]

    # Flipped surface order: same key, order-following labels.
    flipped = (@brm begin
        log(mu) ~ 0 + acad + gen + voc + mathz + mathz & gen + voc & mathz
        effect(mu, mathz & gen) ~ Normal(0, 2.5)
        phi ~ Exponential(1)
        daysabs .~ NegativeBinomial2.(mu, phi)
    end)(INT_COUNT_DF)
    @test only(effect_priors(flipped)).coefficient === Symbol("gen&mathz")
    @test popcoefnames(flipped, :mu) ==
          [:acad, :gen, :voc, :mathz, :int_mathz_x_gen, :int_voc_x_mathz]
end

@testset "parse: & address refusals stay loud" begin
    transformed = brm_parse_message("""
        @brm begin
            log(mu) ~ 1 + mathz + gen & mathz
            effect(mu, (mathz + 0.0) & gen) ~ Normal(0, 1)
            phi ~ Exponential(1)
            daysabs ~ NegativeBinomial2(mu, phi)
        end""")
    @test !isnothing(transformed) && occursin("two plain columns", transformed)

    nested = brm_parse_message("""
        @brm begin
            log(mu) ~ 1 + acad + gen + voc
            effect(mu, acad & gen & voc) ~ Normal(0, 1)
            phi ~ Exponential(1)
            daysabs ~ NegativeBinomial2(mu, phi)
        end""")
    @test !isnothing(nested) && occursin("two plain columns", nested)

    predictor_slot = brm_parse_message("""
        @brm begin
            log(mu) ~ 1 + gen + mathz
            effect(gen & mathz, mathz) ~ Normal(0, 1)
            phi ~ Exponential(1)
            daysabs ~ NegativeBinomial2(mu, phi)
        end""")
    @test !isnothing(predictor_slot) &&
          occursin("COEFFICIENT slot", predictor_slot)

    wrong_head = brm_parse_message("""
        @brm begin
            log(mu) ~ 1 + gen + mathz
            sd(mu, gen & mathz) ~ Exponential(1)
            phi ~ Exponential(1)
            daysabs ~ NegativeBinomial2(mu, phi)
        end""")
    @test !isnothing(wrong_head) &&
          occursin("through `effect`", wrong_head)

    duplicate = brm_parse_message("""
        @brm begin
            log(mu) ~ 1 + gen + mathz + gen & mathz
            effect(mu, gen & mathz) ~ Normal(0, 1)
            effect(mu, mathz & gen) ~ Normal(0, 2)
            phi ~ Exponential(1)
            daysabs ~ NegativeBinomial2(mu, phi)
        end""")
    @test !isnothing(duplicate) && occursin("duplicate", duplicate)
end

@testset "SBBRMI: reporter's negative-binomial spelling builds" begin
    brmi = (@brm begin
        log(mu) ~ 0 + acad + gen + voc + mathz + gen & mathz + voc & mathz
        effect(mu, acad) ~ Normal(0, 2.5)
        effect(mu, gen) ~ Normal(0, 2.5)
        effect(mu, voc) ~ Normal(0, 2.5)
        effect(mu, mathz) ~ Normal(0, 2.5)
        effect(mu, gen & mathz) ~ Normal(0, 2.5)
        effect(mu, voc & mathz) ~ Normal(0, 2.5)
        phi ~ Exponential(1)
        daysabs .~ NegativeBinomial2.(mu, phi)
    end)(INT_COUNT_DF)
    sb = SBBRMI(brmi; mod=@__MODULE__)
    code = StanBlocks.stan_code(sb)
    @test StanBlocks.stan.transpiles(sb.model)
    @test StanBlocks.stanc_check(code; warn_pedantic=false).ok
    @test occursin("[2.5, 2.5, 2.5, 2.5, 2.5, 2.5]'", code)
end

@testset "SBBRMI: & prior lands on exactly its columns" begin
    brmi = (@brm begin
        log(mu) ~ 0 + acad + gen + voc + mathz + gen & mathz + voc & mathz
        effect(mu, gen & mathz) ~ Normal(0, 2.5)
        phi ~ Exponential(1)
        daysabs .~ NegativeBinomial2.(mu, phi)
    end)(INT_COUNT_DF)
    overrides = BRM._sb_effect_prior_overrides(brmi)
    @test Set(keys(overrides)) == Set([:mu])
    @test length(overrides[:mu].pop) == 6
    @test [isnothing(p) for p in overrides[:mu].pop] ==
          [true, true, true, true, false, true]
    sb = SBBRMI(brmi; mod=@__MODULE__)
    code = StanBlocks.stan_code(sb)
    @test StanBlocks.stan.transpiles(sb.model)
    @test StanBlocks.stanc_check(code; warn_pedantic=false).ok
    @test occursin("[1.0, 1.0, 1.0, 1.0, 2.5, 1.0]'", code)
end

@testset "text factor interactions share the design's labels and priors" begin
    data = (; y=[0.4, 1.3, -0.2, 2.1, 0.9, 1.7], g=["a", "b", "c", "d", "a", "c"],
            x=[-1.0, -0.4, 0.1, 0.6, 1.2, -0.7], scales=[0.3, 0.5, 0.7])
    common = @brm begin
        w ~ 1 + x + x & factor(g)
        effect(w, x & g) ~ Normal(0.0, 2.5)
        y .~ Normal.(w, 1.0)
    end
    each = @brm begin
        w ~ 1 + x + x & factor(g)
        effect(w, x & g) .~ Normal.(0.0, scales)
        y .~ Normal.(w, 1.0)
    end
    explicit = @brm begin
        w ~ 1 + x + x & factor(g)
        effect(w, int_x_x_g_lvl_2) ~ Normal(0.0, scales[1])
        effect(w, int_x_x_g_lvl_3) ~ Normal(0.0, scales[2])
        effect(w, int_x_x_g_lvl_4) ~ Normal(0.0, scales[3])
        y .~ Normal.(w, 1.0)
    end
    model = common(data)
    expected = [:Intercept, :x, :int_x_x_g_lvl_2, :int_x_x_g_lvl_3, :int_x_x_g_lvl_4]
    @test popcoefnames(model, :w) == expected
    sb = SBBRMI(model; mod=@__MODULE__)
    @test [c.label for c in sb.bindings[:pop_w].design_columns] == expected
    @test occursin("[1.0, 1.0, 2.5, 2.5, 2.5]'", StanBlocks.stan_code(sb))
    code(builder) = StanBlocks.stan_code(SBBRMI(builder(data); mod=@__MODULE__))
    @test code(each) == code(explicit)
end

# These callables have no scalar methods. Asking for a label must not call
# either emitter or try to evaluate the submodel on a column of the data.
function custom_mean end
const custom_mean_calls = Ref(0)
const custom_mean_cell = StanBlocks.@slic begin
    delta ~ normal(0, 1)
    return input + delta
end
function BRM._sb_submodel_rhs!(stmts, data, target::Symbol, ::typeof(custom_mean), rhs)
    custom_mean_calls[] += 1
    column = only(getargs(rhs))
    key = name(column)
    data[key] = collect(parent(parent(column)))
    push!(stmts, :($target ~ $custom_mean_cell(; input=$key)))
    :done
end
function native_mean end
BRM._rk_submodel_rhs!(defs, stmts, data, bindings, target::Symbol, ::typeof(native_mean), rhs) =
    error("naming a submodel must not emit it")

@testset "wildcard priors can name completed and structured columns" begin
    data = (; y=[0.1, 0.3, 0.4, 0.6], x=[1.0, -0.5, 0.1, 1.1],
            t=[1.0, 2.0, 3.0, 4.0], z=[1.2, 1.1, 0.9, 2.2],
            m=[1.0, missing, 0.5, 2.0], conc=[0.7, 0.25, 1.2, 0.4],
            lloq=[0.25, 0.25, 0.4, 0.4], g=["a", "a", "b", "b"])
    native = @brm data begin
        mu ~ native_mean(z)
        y .~ Normal.(mu, 1.0)
    end
    @test isnothing(popcoefnames(native, :mu))
    custom_mean_calls[] = 0
    complete = "mi(m) .~ LogNormal.(0, 0.5)"
    for (declaration, term, label) in (
            (complete, "m", :m),
            (complete, "zscale(m)", :zscale_m),
            (complete, "log(m)", :log_m),
            (complete, "m & z", :int_m_x_z),
            ("", "me(z, 0.5)", :me_z),
            ("", "interval_censored(conc; upper=lloq)", :conc),
            ("", "ar(t)", :ar_t),
            ("", "custom_mean(z)", nothing),
            ("", "sb_group_demo(g)", Symbol[]),
            ("K = constant(4)", "hsgp(t; by=g, k=K)", Symbol[]))
        @testset "$term" begin
            rhs = label isa Symbol ? "1 + $term" : term
            model = BRM.brm(data, """
                $declaration
                mu ~ $rhs
                shift ~ 1 + x
                effect(:, x) ~ Normal(0, 2)
                y .~ Normal.(mu .+ shift, 1)
                """; mod=@__MODULE__)
            if !(label isa Symbol)
                @test only(keys(BRM._sb_effect_prior_overrides(model))) === :shift
            end
            sb = SBBRMI(model; mod=@__MODULE__)
            d = brm_descriptor(sb)
            for (lp, slope) in ((:mu, label), (:shift, :x))
                outputs = brm_outputs(d; predictor=lp, role=:population_effect,
                                      component=:coefficients)
                if slope isa Symbol
                    @test popcoefnames(model, lp) == only(outputs).labels == [:Intercept, slope]
                else
                    @test isempty(outputs)
                    @test popcoefnames(model, lp) == popcoefnames(brm_source(sb), lp) == slope
                    layout = BRM._sb_coefficient_layout(d.plan, lp)
                    @test BRM._sb_layout_labels(layout) == slope
                    if !isnothing(slope)
                        @test isempty(layout.cats)
                        rk = RKBRMI(model)
                        @test popcoefnames(brm_source(rk), lp) == Symbol[]
                        planned = only(p for p in BRM._rk_regression(rk.plan).predictors if p.name === lp)
                        @test planned.coefficient_order == Symbol[]
                    end
                    head = first(split(term, '('))
                    if head == "hsgp"
                        @test !isempty(brm_outputs(d; predictor=lp, term=:hsgp_t_by_g,
                                                   component=:basis_weights))
                    end
                    message = head == "hsgp" ? "predictor `mu` contains `hsgp`" :
                        "predictor `mu` uses submodel `$head`"
                    @test_throws message brm_powerscale_inputs(sb, zeros(1, 0), String[])
                end
            end
            priors = BRM._sb_effect_prior_overrides(d.plan)
            @test only(keys(priors)) === :shift
            @test isnothing.(priors[:shift].pop) == [true, false]
        end
    end
    @test custom_mean_calls[] == 1
end

@testset "a prior that needs an unnameable term reports it" begin
    data = (; x=[1.0, 3.0, 2.0], y=[0.1, 0.3, 0.2])
    # A sampled shift keeps the result out of the data. mo needs data.
    with_prior(prior) = BRM.brm(data, """
        shift ~ Normal(0, 1)
        adjusted = x .- shift
        bad ~ 1 + mo(adjusted)
        good ~ 1 + x
        $prior
        y .~ Normal.(good .+ bad, 1.0)
        """; mod=@__MODULE__)
    good = with_prior("effect(good, x) ~ Normal(0, 2)")
    @test only(keys(BRM._sb_effect_prior_overrides(good))) === :good
    for prior in ("effect(:, x) ~ Normal(0, 2)", "effect(bad, :) ~ Horseshoe()")
        @test_throws "mo(adjusted)" BRM._sb_effect_prior_overrides(with_prior(prior))
    end
    bad = with_prior("effect(bad, :) ~ r2d2()")
    @test_throws "mo(adjusted)" BRM._sb_r2d2_overrides(bad, (), Dict())
end

@testset "SBBRMI: cont×cat fan-out + per-level refinement" begin
    df = (; daysabs=INT_DAYSABS, gcode=INT_GCODE, mathz=INT_MATHZ)
    brmi = (@brm begin
        log(mu) ~ 1 + gcode + mathz + gcode & mathz
        effect(mu, gcode & mathz) ~ Normal(0, 2.5)
        effect(mu, int_mathz_x_gcode_lvl_3) ~ Normal(1, 0.5)
        phi ~ Exponential(1)
        daysabs .~ NegativeBinomial2.(mu, phi)
    end)(df)
    @test popcoefnames(brmi, :mu) == [:Intercept, :mathz,
        :int_mathz_x_gcode_lvl_2, :int_mathz_x_gcode_lvl_3]
    overrides = BRM._sb_effect_prior_overrides(brmi)
    @test [isnothing(p) for p in overrides[:mu].pop] ==
          [true, true, false, false]
    sb = SBBRMI(brmi; mod=@__MODULE__)
    code = StanBlocks.stan_code(sb)
    @test StanBlocks.stan.transpiles(sb.model)
    @test StanBlocks.stanc_check(code; warn_pedantic=false).ok
    # lvl_2 carries the fanned-out (0, 2.5); lvl_3 the refining (1, 0.5).
    @test occursin("[1.0, 1.0, 2.5, 0.5]'", code)
end

@testset "SBBRMI: : fan-out reaches the owning predictor" begin
    brmi = (@brm begin
        mu ~ 1 + gen & mathz
        log(sigma) ~ 1 + acad
        effect(:, gen & mathz) ~ Normal(0, 2.5)
        y .~ Normal.(mu, sigma)
    end)((; y=Float64.(INT_DAYSABS), gen=INT_GEN, mathz=INT_MATHZ,
          acad=INT_ACAD))
    overrides = BRM._sb_effect_prior_overrides(brmi)
    @test Set(keys(overrides)) == Set([:mu])
    @test [isnothing(p) for p in overrides[:mu].pop] == [true, false]
    sb = SBBRMI(brmi; mod=@__MODULE__)
    code = StanBlocks.stan_code(sb)
    @test StanBlocks.stan.transpiles(sb.model)
    @test StanBlocks.stanc_check(code; warn_pedantic=false).ok
    @test occursin("[1.0, 2.5]'", code)
    # `log(sigma)` keeps the plain default emission (no `_popefs_normal`
    # scales literal at all) — the keys assertion above is the fan-out proof.
    @test !occursin("[1.0, 1.0]'", code)
end

@testset "SBBRMI: unknown operands fail loudly" begin
    brmi = (@brm begin
        log(mu) ~ 0 + acad + gen + voc + mathz + gen & mathz
        effect(mu, gen & nosuch) ~ Normal(0, 1)
        phi ~ Exponential(1)
        daysabs .~ NegativeBinomial2.(mu, phi)
    end)(INT_COUNT_DF)
    msg = try
        SBBRMI(brmi; mod=@__MODULE__)
        nothing
    catch err
        sprint(showerror, err)
    end
    @test !isnothing(msg) && occursin("not a population coefficient", msg)
    @test occursin("Interaction term(s)", msg)
    @test occursin("gen & mathz", msg)
end

@testset "neutral design: cont×cont fan-out" begin
    brmi = (@brm begin
        sigma ~ Exponential(2)
        mu ~ 0 + acad + gen + voc + mathz + gen & mathz + voc & mathz
        effect(mu, gen & mathz) ~ Normal(0, 2.5)
        y .~ Normal.(mu, sigma)
    end)((; y=Float64.(INT_DAYSABS), acad=INT_ACAD, gen=INT_GEN,
          voc=INT_VOC, mathz=INT_MATHZ))
    context = BRM._brm_backend_context(brmi)
    _, rhs = getargs(linear_predictor_op(brmi, :mu), 2)
    design = BRM._brm_simple_population_design(
        :mu, rhs, context.data, context.target_obs[:mu]; required=true)
    @test Tuple(c.label for c in design.columns) ==
          (:acad, :gen, :voc, :mathz, :int_gen_x_mathz, :int_voc_x_mathz)
    @test design.columns[5].effect_addresses ==
          (:int_gen_x_mathz, Symbol("gen&mathz"))
    @test design.columns[5].effect_block === Symbol("gen&mathz")
    overrides = BRM._brm_simple_population_effect_overrides(brmi, design)
    location, scale = BRM._brm_materialize_normal_effect_priors(
        overrides, length(design.columns))
    @test location == zeros(6)
    @test scale == [1.0, 1.0, 1.0, 1.0, 2.5, 1.0]
end

@testset "neutral design: cont×cat fan-out + refinement" begin
    brmi = (@brm begin
        sigma ~ Exponential(2)
        mu ~ 1 + gcode + mathz + gcode & mathz
        effect(mu, gcode & mathz) ~ Normal(0, 2.5)
        effect(mu, int_mathz_x_gcode_lvl_3) ~ Normal(1, 0.5)
        y .~ Normal.(mu, sigma)
    end)((; y=Float64.(INT_DAYSABS), gcode=INT_GCODE, mathz=INT_MATHZ))
    context = BRM._brm_backend_context(brmi)
    _, rhs = getargs(linear_predictor_op(brmi, :mu), 2)
    design = BRM._brm_simple_population_design(
        :mu, rhs, context.data, context.target_obs[:mu]; required=true)
    @test Tuple(c.label for c in design.columns) == (:Intercept, :gcode_lvl_2,
        :gcode_lvl_3, :mathz, :int_mathz_x_gcode_lvl_2,
        :int_mathz_x_gcode_lvl_3)
    @test design.columns[5].effect_block === Symbol("gcode&mathz")
    @test design.columns[6].effect_block === Symbol("gcode&mathz")
    overrides = BRM._brm_simple_population_effect_overrides(brmi, design)
    location, scale = BRM._brm_materialize_normal_effect_priors(
        overrides, length(design.columns))
    @test location == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    @test scale == [1.0, 1.0, 1.0, 1.0, 2.5, 0.5]
end

@testset "neutral design: unknown key fails loudly" begin
    brmi = (@brm begin
        sigma ~ Exponential(2)
        mu ~ 0 + acad + gen + voc + mathz + gen & mathz
        effect(mu, gen & nosuch) ~ Normal(0, 1)
        y .~ Normal.(mu, sigma)
    end)((; y=Float64.(INT_DAYSABS), acad=INT_ACAD, gen=INT_GEN,
          voc=INT_VOC, mathz=INT_MATHZ))
    context = BRM._brm_backend_context(brmi)
    _, rhs = getargs(linear_predictor_op(brmi, :mu), 2)
    design = BRM._brm_simple_population_design(
        :mu, rhs, context.data, context.target_obs[:mu]; required=true)
    msg = try
        BRM._brm_simple_population_effect_overrides(brmi, design)
        nothing
    catch err
        sprint(showerror, err)
    end
    @test !isnothing(msg) && occursin("not a population coefficient", msg)
    @test occursin("gen&mathz", msg)
end
