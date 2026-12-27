# `g & h` of two factors has as many coefficients as the formula's other terms
# leave open, as in R, on both back ends: one per combination alone, contrasts
# beside `1 + g + h`. `1 + g & h` would hold the intercept twice and is refused.
# The same rule codes `x & g`, in a formula and in a group block.
using Test
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
using StanBlocks
using Distributions
using LinearAlgebra: rank

const BRM = BayesianRegressionModels
const N = 24
const DATA = (; x=[sin(1.3i) for i in 1:N], z=[cos(0.7i) for i in 1:N],
    g=[mod1(i, 3) for i in 1:N], h=[mod1(cld(i, 3), 2) for i in 1:N],
    s=[mod1(cld(i, 4), 6) for i in 1:N], y=[0.3sin(i) for i in 1:N])

model(formula, data=DATA) = BRM.brm(data,
    "mu ~ $formula\ny .~ Normal.(mu, 1.0)"; mod=@__MODULE__)
shared_design(brmi) = BRM._brm_simple_population_design(:mu,
    last(getargs(linear_predictor_op(brmi, :mu), 2)),
    BRM._brm_backend_context(brmi).data, :y; required=true)
pairs_of(g, h) = [Symbol(:int_g_lvl_, i, :_x_h_lvl_, j) for i in g for j in h]
slopes(stem, levels) = [Symbol(stem, :_lvl_, i) for i in levels]

# What each formula holds: its products' coefficients, and the coefficients of the
# whole predictor. R's `model.matrix` has the same number of columns.
const CODINGS = (
    ("0 + g & h", pairs_of(1:3, 1:2), 6),
    ("1 + g + h + g & h", pairs_of(2:3, 2:2), 6),
    ("1 + g + g & h", pairs_of(1:3, 2:2), 6),
    ("1 + h + g & h", pairs_of(2:3, 1:2), 6),
    ("0 + g + g & h", pairs_of(1:3, 2:2), 6),
    ("0 + g + h + g & h", pairs_of(2:3, 2:2), 6),
    # The order of the terms does not matter, a smaller product is read first.
    ("1 + g & h + h + g", pairs_of(2:3, 2:2), 6),
    ("1 + x & g + g + g & h", [slopes(:int_x_x_g, 1:3); pairs_of(1:3, 2:2)], 9),
    ("1 + x & g + x & h", [slopes(:int_x_x_g, 1:3); slopes(:int_x_x_h, 2:2)], 5),
    ("1 + x + x & g + x & h", [slopes(:int_x_x_g, 2:3); slopes(:int_x_x_h, 2:2)], 5),
    ("1 + factor(g; cmc=false) & x", slopes(:int_x_x_g, 2:3), 3),
)

@testset "a product of factors has the coefficients the formula leaves open" begin
    for (formula, products, width) in CODINGS
        @testset "$formula" begin
            brmi = model(formula)
            design = shared_design(brmi)
            @test size(design.matrix, 2) == width == rank(design.matrix)
            named = filter(startswith("int_") ∘ string, [c.label for c in design.columns])
            @test named == products
            @test filter(startswith("int_") ∘ string, popcoefnames(brmi, :mu)) == products

            sb = SBBRMI(brmi; mod=@__MODULE__)
            for column in design.columns
                column.label in products && @test sb.data[column.label] == column.values
            end
            @test StanBlocks.stanc_check(StanBlocks.stan_code(sb); warn_pedantic=false).ok

            occursin("factor(", formula) && continue
            rk = RKBRMI(brmi)
            mu = prepare_query(rk.model, rk_bound_plan(rk), (:mu,))
            unit(j) = [Float64(i == j) for i in 1:width]
            @test sortslices(reduce(hcat, [mu(unit(j)) for j in 1:width]); dims=2) ≈
                sortslices(design.matrix; dims=2)
        end
    end
end

@testset "a coefficient too many is refused, with the forms that work" begin
    for (formula, instead) in (
            ("1 + g & h", ("`0 + g & h`", "`1 + g + h + g & h`")),
            ("1 + x + x & g & h", ("`x & g & h`", "`x + x & g + x & h + x & g & h`")),
            ("1 + x & g + g & h", ("`0 + g & h`", "`1 + g + h + g & h`")),
            ("1 + (1 + g & h | s)", ("`0 + g & h`", "`1 + g + h + g & h`")))
        for form in instead
            @test_throws form model(formula)
        end
    end
    # An ordinal response's thresholds are its predictor's intercept.
    ordinal(formula) = BRM.brm((; DATA..., k=[mod1(cld(i, 2), 3) for i in 1:N]),
        "eta ~ $formula\nk .~ OrderedLogistic.(eta)"; mod=@__MODULE__)
    @test_throws "`g + h + g & h`" ordinal("0 + g & h")
    @test filter(startswith("int_") ∘ string, popcoefnames(ordinal("0 + g + h + g & h"), :eta)) ==
        pairs_of(2:3, 2:2)
end

# The margins of the one group block, by back end.
stan_margins(brmi) = [m.coefficient for m in BRM.ranefcoefnames(brmi, :p)]
rk_margins(rk) = [m.coefficient for m in only(rk.plan.ranef_buckets).margins]

@testset "a group block follows the same rule on both back ends" begin
    for (effects, margins) in (
            ("1 + x & g", [:Intercept; slopes(:int_x_x_g, 1:3)]),
            ("1 + x + x & g", [:Intercept; :x; slopes(:int_x_x_g, 2:3)]),
            ("0 + g & h", pairs_of(1:3, 1:2)),
            ("1 + x & g & z", [:Intercept;
                [Symbol(:int_int_x_x_g_lvl_, i, :_x_z) for i in 1:3]]))
        @testset "($effects | s)" begin
            brmi = model("1 + ($effects | p | s)")
            @test stan_margins(brmi) == margins
            sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
            @test StanBlocks.stanc_check(StanBlocks.stan_code(sb); warn_pedantic=false).ok
            rk = RKBRMI(brmi)
            @test rk_margins(rk) == margins
            # A replay on rows without some levels keeps the fitted columns.
            rows = findall(==(2), DATA.g)
            subset = map(column -> column[rows], DATA)
            @test rk_margins(reprocess(rk, subset)) == margins
            replay = reprocess(sb, subset)
            for label in filter(startswith("int_") ∘ string, margins)
                @test replay.data[label] == sb.data[label][rows]
            end
        end
    end
    # `||` splits the block, and each part keeps the coding of the whole.
    split = model("1 + (1 + x + x & g || s)")
    sb = SBBRMI(split; mod=@__MODULE__, total_groups=())
    @test haskey(sb.data, :int_x_x_g_lvl_2) && !haskey(sb.data, :int_x_x_g_lvl_1)
end

@testset "a factor the model computes or observes is a factor of the rule" begin
    law = "k .~ Poisson.(2.0)"
    data = (; DATA..., k=DATA.g)
    rk_terms(brmi) = [t.label for p in BRM._rk_regression(BRM._brm_rk_plan(brmi)).predictors
                      for t in p.terms]
    built(statements...) = BRM.brm(data, join([statements...; "y .~ Normal.(mu, 1.0)"], "\n");
        mod=@__MODULE__)
    for statements in ((law, "mu ~ 1 + x & k"), ("mu ~ 1 + x & k", law),
                       ("k2 = g .+ 0", "mu ~ 1 + x & k2"))
        labels = rk_terms(built(statements...))
        @test length(labels) == 4 && endswith(string(labels[2]), "_lvl_1")
    end
    @test length(rk_terms(built("k2 = g .+ 0", "mu ~ 0 + k2 & h"))) == 6
    @test_throws "`0 + k2 & h`" built("k2 = g .+ 0", "mu ~ 1 + k2 & h")
end

@testset "ordinal thresholds supply the intercept for factors and products" begin
    data = (; x=DATA.x, period=DATA.g, y=repeat(1:3, 8))
    model = @brm data begin
        eta ~ 0 + period + x + x & period
        y .~ Ordinal.(Cumulative(), ProbitLink(), eta)
    end
    sb = SBBRMI(model; mod=@__MODULE__)
    labels = [:x, :int_x_x_period_lvl_2, :int_x_x_period_lvl_3]
    @test popcoefnames(model, :eta) == labels
    @test [c.label for c in sb.bindings[:pop_eta].design_columns] == labels
    @test !only(BRM._sb_cat_entries(model, :eta)).cellmeans
    @test !only(sb.bindings[:eta].categorical).cellmeans
    predictor = only(BRM._rk_regression(BRM._brm_rk_plan(model)).predictors)
    @test predictor.coefficient_order == labels
    @test only(t.options.labels for t in predictor.terms if t.kind === :factor) ==
        (:period_lvl_2, :period_lvl_3)
end

@testset "ordinal main effects keep the same contrasts on text and numbers" begin
    for period in (DATA.g, string.(DATA.g))
        data = (; x=DATA.x, period, y=repeat(1:3, 8))
        ordinal = @brm data begin
            eta ~ 0 + period + x
            effect(eta, period) ~ Normal(0, 0.4)
            y .~ Ordinal.(Cumulative(), ProbitLink(), eta)
        end
        sb = SBBRMI(ordinal; mod=@__MODULE__)
        text = eltype(period) <: AbstractString
        expected = text ? [:period_lvl_2, :period_lvl_3, :x] : [:x]
        @test popcoefnames(ordinal, :eta) == expected
        @test [c.label for c in sb.bindings[:pop_eta].design_columns] == expected
        # Integer contrasts have their own carrier. Compare the levels and
        # coordinates across the two spellings, including the reference.
        names = text ? ["pop_eta_beta_pop.$i" for i in 1:3] : ["cat_eta_period_beta.$i" for i in 1:2]
        q = brm_population_effect_coordinates(brm_descriptor(sb), :eta, names; coefficient=:period)
        @test q.coding === :treatment && q.coordinates == [1, 2]
        @test q.reference_level == period[1] && q.nonreference_levels == period[2:3]
        rk = only(BRM._rk_regression(BRM._brm_rk_plan(ordinal)).predictors)
        @test only(t.options.labels for t in rk.terms if t.kind === :factor) ==
            (:period_lvl_2, :period_lvl_3)
        @test rk.coefficient_order == expected
    end
    data = (; x=DATA.x, period=string.(DATA.g), y=repeat(1:3, 8))
    product = @brm data begin
        eta ~ 0 + period + x + x & period
        y .~ Ordinal.(Cumulative(), ProbitLink(), eta)
    end
    labels = [:period_lvl_2, :period_lvl_3, :x, :int_x_x_period_lvl_2, :int_x_x_period_lvl_3]
    @test popcoefnames(product, :eta) == labels
    sb = SBBRMI(product; mod=@__MODULE__)
    @test [c.label for c in sb.bindings[:pop_eta].design_columns] == labels
    @test_throws "string grouping column" BRM._brm_rk_plan(product)

    rows = (; period=data.period, y=DATA.y)
    plain = @brm rows begin
        eta ~ 0 + period
        y .~ Normal.(eta, 1.0)
    end
    means = [:period_lvl_1, :period_lvl_2, :period_lvl_3]
    @test popcoefnames(plain, :eta) == means
    sb = SBBRMI(plain; mod=@__MODULE__)
    @test [c.label for c in sb.bindings[:pop_eta].design_columns] == means
    @test only(BRM._rk_regression(BRM._brm_rk_plan(plain)).predictors).coefficient_order == means
end

@testset "a prior for the product reaches every coefficient" begin
    for (formula, products) in (("0 + g & h", pairs_of(1:3, 1:2)),
                                ("1 + g + h + g & h", pairs_of(2:3, 2:2)))
        brmi = model(formula * "\neffect(mu, g & h) ~ Normal(0, 0.25)")
        overrides = BRM._sb_effect_prior_overrides(brmi)[:mu].pop
        @test count(!isnothing, overrides) == length(products)
        priors = Dict(p.addressee => (p.family, p.args)
                      for p in RKBRMI(brmi).plan.population_priors)
        @test all(label -> priors[label] == (:Normal, (0.0, 0.25)), products)
    end
end

@testset "a replay on fewer levels keeps the fitted coding" begin
    rows = findall(i -> DATA.g[i] != 1 && DATA.h[i] == 2, 1:N)
    subset = map(column -> column[rows], DATA)
    for formula in ("0 + g & h", "1 + g + h + g & h")
        brmi = model(formula)
        rk, sb = RKBRMI(brmi), SBBRMI(brmi; mod=@__MODULE__)
        beta = 0.2 .* (1:6)
        value(backend) = prepare_query(backend.model, rk_bound_plan(backend), (:mu,))(beta)
        @test value(reprocess(rk, subset)) ≈ value(rk)[rows]
        replay = reprocess(sb, subset)
        for label in filter(startswith("int_") ∘ string, popcoefnames(brmi, :mu))
            @test replay.data[label] == sb.data[label][rows]
        end
    end
end
