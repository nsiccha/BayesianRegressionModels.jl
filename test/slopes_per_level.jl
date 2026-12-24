# `mu ~ 1 + x & g` without `x` has one slope per level of `g`, as in R, on both
# back ends; beside `x` it has contrasts with the first level. A prior stated for
# `x & g` reaches every slope.
using Test
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
using StanBlocks
using CategoricalArrays: categorical
using Distributions

const DATA = (; x=[0.5, -1.0, 1.5, 2.0, 0.25, 3.0], z=[1.0, 0.5, -0.5, 2.0, 1.5, 0.75],
    g=[1, 2, 3, 1, 2, 3], h=[1, 1, 2, 2, 1, 2], y=[0.1, 0.4, -0.3, 0.8, 0.2, 1.1])

const ALONE = @brm begin
    mu ~ 1 + x & g
    effect(mu, x & g) ~ Normal(0, 5)
    y .~ Normal.(mu, 1.0)
end
const SWAPPED = @brm begin
    mu ~ 1 + g & x
    effect(mu, x & g) ~ Normal(0, 5)
    y .~ Normal.(mu, 1.0)
end
const WILDCARD = @brm begin
    mu ~ 1 + x & g
    effect(mu, :) ~ Normal(0, 5)
    y .~ Normal.(mu, 1.0)
end
const BESIDE = @brm begin
    mu ~ 1 + x & g + x
    effect(mu, x & g) ~ Normal(0, 5)
    y .~ Normal.(mu, 1.0)
end
const TRANSFORMED = @brm begin
    mu ~ 1 + zscale(x) + zscale(x) & g
    y .~ Normal.(mu, 1.0)
end
const TWO_FACTORS = @brm begin
    mu ~ 1 + x & g + x & h
    y .~ Normal.(mu, 1.0)
end
const NESTED = @brm begin
    mu ~ 1 + x & z & g
    y .~ Normal.(mu, 1.0)
end
const FIRST_LEVEL = @brm begin
    mu ~ 1 + x & g
    effect(mu, int_x_x_g_lvl_1) ~ Normal(1, 0.5)
    y .~ Normal.(mu, 1.0)
end

lvl(stem, levels) = [Symbol(stem, :_lvl_, level) for level in levels]
rk_labels(rk) = [term.label for term in only(rk.plan.predictors).terms]
rk_prior_of(rk) = Dict(p.addressee => (p.family, p.args) for p in rk.plan.population_priors)

@testset "both back ends fit the same slopes" begin
    for (model, labels) in (
            (ALONE, lvl(:int_x_x_g, 1:3)), (SWAPPED, lvl(:int_x_x_g, 1:3)),
            (WILDCARD, lvl(:int_x_x_g, 1:3)), (FIRST_LEVEL, lvl(:int_x_x_g, 1:3)),
            (BESIDE, [lvl(:int_x_x_g, 2:3); :x]),
            (TRANSFORMED, [:zscale_x; lvl(:int_zscale_x_x_g, 2:3)]),
            (TWO_FACTORS, [lvl(:int_x_x_g, 1:3); lvl(:int_x_x_h, 2:2)]),
            (NESTED, lvl(:int_int_x_x_z_x_g, 1:3)))
        coded = merge(DATA, (; g=categorical(DATA.g)))
        @test rk_labels(RKBRMI(model(DATA))) == [:Intercept; labels]
        # RKBRMI takes the codes of a categorical column in `&`, not the column.
        @test_throws "pass its integer codes" RKBRMI(model(coded))
        for data in (DATA, coded)
            brmi = model(data)
            # `popcoefnames` does not read a product inside a product.
            model === NESTED || @test popcoefnames(brmi, :mu) == [:Intercept; labels]
            sb = SBBRMI(brmi; mod=@__MODULE__)
            @test all(label -> haskey(sb.data, label),
                filter(startswith("int_") ∘ string, labels))
            @test StanBlocks.stanc_check(StanBlocks.stan_code(sb); warn_pedantic=false).ok
        end
    end
end

@testset "a prior stated for the interaction reaches every slope" begin
    for model in (ALONE, SWAPPED, WILDCARD)
        rk = RKBRMI(model(DATA))
        for label in lvl(:int_x_x_g, 1:3)
            @test rk_prior_of(rk)[label] == (:Normal, (0.0, 5.0))
        end
        overrides = BayesianRegressionModels._sb_effect_prior_overrides(model(DATA))
        @test length(overrides[:mu].pop) == 4
        @test all(!isnothing, overrides[:mu].pop[2:4])
    end
    # The first level's slope has an address of its own.
    first_level = rk_prior_of(RKBRMI(FIRST_LEVEL(DATA)))
    @test first_level[:int_x_x_g_lvl_1] == (:Normal, (1.0, 0.5))
    @test first_level[:int_x_x_g_lvl_2] == (:Normal, (0.0, 1.0))
end

@testset "the predictor and a replay on fewer levels" begin
    for model in (ALONE, BESIDE)
        brmi = model(DATA)
        rk, sb = RKBRMI(brmi), SBBRMI(brmi; mod=@__MODULE__)
        labels = popcoefnames(brmi, :mu)
        beta = Dict(zip(labels, 0.3 .* (1:length(labels))))
        slope(g) = get(beta, :x, 0.0) + get(beta, Symbol(:int_x_x_g_lvl_, g), 0.0)
        rows = [2, 3, 5]
        subset = map(column -> column[rows], DATA)
        value(backend) = prepare_query(backend.model, rk_bound_plan(backend), (:mu,))(
            [beta[label] for label in labels])
        expected = beta[:Intercept] .+ slope.(DATA.g) .* DATA.x
        @test value(rk) ≈ expected atol=1e-12
        # A replay without level 1 keeps the fitted levels.
        @test value(reprocess(rk, subset)) ≈ expected[rows] atol=1e-12
        @test value(RKBRMI(model(subset), brm_fitted_state(rk))) ≈ expected[rows] atol=1e-12
        replay = reprocess(sb, subset)
        for label in filter(startswith("int_") ∘ string, labels)
            @test replay.data[label] == sb.data[label][rows]
        end
    end
end
