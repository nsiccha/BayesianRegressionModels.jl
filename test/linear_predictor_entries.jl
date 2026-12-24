# test/linear_predictor_entries.jl — a `linear_predictors(brmi)` entry is a
# predictor address.
#
# Run: julia --startup-file=no --project=test test/run.jl linear_predictor_entries
#
# `linear_predictors(brmi)` returns `(; name, link_lhs_fn)` records, and it lists
# declared parameters and `kernel(...)` bindings beside the population formulas.
# brm-use documents a scan over it with `popcoefnames`; passing an entry on raised
# `MethodError: no method matching popcoefnames(::BRMI, ::@NamedTuple{name::Symbol,
# link_lhs_fn::…})` while every helper took only a Symbol (snag
# scanned-linear-p-5415909b). Every helper that takes a linear predictor's name
# now also takes the entry and reads it as its `name`. No backend is built: the
# helpers read the data-bound BRMI only.

using Test
using BayesianRegressionModels
import CategoricalArrays as CA

const LPE_DATA = (;
    y = [0.3, -1.2, 0.8, 1.9, -0.4, 0.1, 1.1, -0.7, 0.5, 2.0, -1.5, 0.9],
    z = [1.3, 0.2, 0.9, 2.4, 0.6, 1.1, 1.7, 0.4, 1.0, 2.8, 0.3, 1.5],
    x = collect(range(-1.0, 1.0; length = 12)),
    w = collect(range(0.0, 2.0; length = 12)),
    g = repeat(["a", "b", "c"], 4),
)

lpe_model(data) = @brm data begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 | g)
    log(spread) ~ 1 + w
    y .~ Normal.(mu, sigma)
    z .~ Normal.(mu, spread)
end

@testset "named formula terms preserve grouping metadata" begin
    data = merge(LPE_DATA, (; h=repeat(["u", "v"], 6),
                            k=repeat(["p", "q", "r"], 4), pos=collect(1:12)))
    for (unnamed, named) in (
        ("1 + hsgp(x; by=g)", "1 + (curve = hsgp(x; by=g))"),
        ("1 + (w + hsgp(x; by=g))", "1 + (w + (curve = hsgp(x; by=g)))"),
        ("1 + (hsgp(x; by=g) + w)", "1 + (curve = hsgp(x; by=g) + w)"),
        ("1 + hsgp(x; by=g, at=pos)", "1 + (curve = hsgp(x; by=g))[pos]"),
        ("1 + hsgp(x; by=g, at=pos, multiply=w)",
         "1 + (curve = hsgp(x; by=g, at=pos, multiply=w))"),
    )
        control = brm("mu ~ $unnamed; y .~ Normal.(mu, 1)"; mod=@__MODULE__)(data)
        model = brm("mu ~ $named; y .~ Normal.(mu, 1)"; mod=@__MODULE__)(data)
        entry = only(filter(lp -> lp.name === :mu, linear_predictors(model)))
        @test grouping_factors(model, entry) == grouping_factors(control, :mu) == [:g]
        @test grouping_factors(model, :curve) == [:g]
        @test [o.response for o in hierarchical_outcomes(model)] ==
            [o.response for o in hierarchical_outcomes(control)] == [:y]
    end

    mixed = @brm data begin
        mu ~ 1 + (curve = hsgp(x; by=g)) + (1 | h)
        y .~ Normal.(mu, 1)
    end
    @test grouping_factors(mixed, :mu) == [:h, :g]
    @test [o.response for o in hierarchical_outcomes(mixed)] == [:y]

    repeated = @brm data begin
        mu ~ 1 + (curve = hsgp(x; by=g) + (1 + w | mm(h, k; weights=(z, z)))) +
            ((1 || h) + hsgp(w; by=k)) + offset(curve)
        y .~ Normal.(mu, 1)
    end
    # Named definitions, repeated reads and nested sums preserve the existing
    # RE-before-HSGP order, including every membership column, without duplicates.
    @test grouping_factors(repeated, :mu) == [:h, :k, :g]
    @test grouping_factors(repeated, :curve) == [:h, :k, :g]
    @test [o.response for o in hierarchical_outcomes(repeated)] == [:y]
    membership = only(predictors(repeated, :curve).re_terms)
    @test membership.group == :h
    @test membership.groups == (:h, :k)
    @test membership.inner.continuous == [:w]

    ungrouped = @brm data begin
        mu ~ 1 + (curve = hsgp(x))
        y .~ Normal.(mu, 1)
    end
    @test isempty(grouping_factors(ungrouped, :mu))
    @test isempty(hierarchical_outcomes(ungrouped))
end

@testset "a linear_predictors entry is a predictor address" begin
    brmi = lpe_model(LPE_DATA)
    entries = linear_predictors(brmi)
    entry(n) = only(filter(lp -> lp.name === n, entries))

    @testset "the entries: formulas, a linked formula and a declared parameter" begin
        @test issubset([:sigma, :mu, :spread], [lp.name for lp in entries])
        @test entry(:mu).link_lhs_fn === identity
        @test entry(:spread).link_lhs_fn === log
        @test entry(:sigma).link_lhs_fn === identity
    end

    @testset "popcoefnames: the documented scan needs no filtering" begin
        labels = Dict(lp.name => popcoefnames(brmi, lp) for lp in linear_predictors(brmi))
        @test labels[:mu] == [:Intercept, :x]
        # The bare public name of a linked predictor, as for `popcoefnames(brmi, :spread)`.
        @test labels[:spread] == [:Intercept, :w]
        # A declared parameter is not a population formula.
        @test isnothing(labels[:sigma])
        for lp in entries
            @test isequal(popcoefnames(brmi, lp), popcoefnames(brmi, lp.name))
        end
    end

    @testset "linear_predictor_op and dependencies take every entry" begin
        for lp in entries
            @test linear_predictor_op(brmi, lp) === linear_predictor_op(brmi, lp.name)
            @test linear_predictor_op(brmi, lp) !== nothing
            @test isequal(dependencies(brmi, lp), dependencies(brmi, lp.name))
        end
        @test dependencies(brmi, entry(:mu)).data == [:x, :g]
    end

    @testset "predictors and grouping_factors take a formula entry" begin
        for n in (:mu, :spread)
            lp = entry(n)
            @test isequal(predictors(brmi, lp), predictors(brmi, n))
            @test grouping_factors(brmi, lp) == grouping_factors(brmi, n)
        end
        @test predictors(brmi, entry(:mu)).continuous == [:x]
        @test predictors(brmi, entry(:spread)).continuous == [:w]
        @test grouping_factors(brmi, entry(:mu)) == [:g]
        @test isempty(grouping_factors(brmi, entry(:spread)))
    end

    @testset "a NamedTuple of another shape is not an address" begin
        @test_throws MethodError popcoefnames(brmi, (; name = :mu))
        @test_throws MethodError predictors(brmi, (; name = :mu, link = identity))
    end
end

@testset "dependencies include keyword values in first-visit order" begin
    positional = lpe_model(LPE_DATA)
    @test dependencies(positional, :z) ==
        (; data=[:x, :g, :w], intermediates=[:mu, :spread])

    for rhs in ("hsgp(x; by=g)", "1 + hsgp(x; by=g)",
                "1 + (x + hsgp(w; by=g))")
        model = brm("mu ~ $rhs; y .~ Normal.(mu, 1)"; mod=@__MODULE__)(LPE_DATA)
        expected = rhs == "1 + (x + hsgp(w; by=g))" ? [:x, :w, :g] : [:x, :g]
        entry = only(filter(lp -> lp.name === :mu, linear_predictors(model)))
        @test dependencies(model, entry) == (; data=expected, intermediates=Symbol[])
        @test dependencies(model, :y) == (; data=expected, intermediates=[:mu])
    end

    nested = @brm LPE_DATA begin
        mu ~ 1 + x
        y .~ truncated.(Normal.(mu, 1), -exp.(w), exp.(z) + mu)
    end
    # The bounds vary by row. Repeated reads of mu and x appear only once.
    @test dependencies(nested, :y) ==
        (; data=[:x, :w, :z], intermediates=[:mu])

    # Shared bounds are keywords. Visit them after positional arguments in
    # the order they were written.
    shared = @brm merge(LPE_DATA, (; lo=0.1, hi=4.5)) begin
        mu ~ 1 + x
        y .~ truncated.(Normal.(mu, 1); lower=-exp(lo), upper=exp(hi))
    end
    @test dependencies(shared, :y) ==
        (; data=[:x, :lo, :hi], intermediates=[:mu])

    predicted_bound = @brm LPE_DATA begin
        mu ~ 1 + x
        log(bound) ~ 1 + w
        y .~ truncated.(Normal.(mu, 1), -bound, bound + mu)
    end
    @test dependencies(predicted_bound, :y) ==
        (; data=[:x, :w], intermediates=[:mu, :bound])

    assigned_law = @brm LPE_DATA begin
        mu ~ 1 + x
        log(bound) ~ 1 + w
        law = truncated.(Normal.(mu, 1), -bound, bound + mu)
        y ~ law
    end
    @test dependencies(assigned_law, :y) ==
        (; data=[:x, :w], intermediates=[:mu, :bound])
    @test dependencies(assigned_law, :law) ==
        (; data=[:x, :w], intermediates=[:mu, :bound])
end

@testset "grouped HSGPs remain hierarchical inside nested sums" begin
    data = merge(LPE_DATA, (; h=repeat(["u", "v"], 6)))
    for rhs in ("hsgp(x; by=g)", "1 + hsgp(x; by=g)",
                "1 + (x + hsgp(w; by=g))", "(hsgp(x; by=g) + w) + 1")
        model = brm("mu ~ $rhs; y .~ Normal.(mu, 1)"; mod=@__MODULE__)(data)
        entry = only(filter(lp -> lp.name === :mu, linear_predictors(model)))
        @test grouping_factors(model, :mu) == [:g]
        @test grouping_factors(model, entry) == [:g]
        @test [o.response for o in hierarchical_outcomes(model)] == [:y]
    end

    repeated = @brm data begin
        mu ~ (hsgp(x; by=g) + hsgp(w; by=h)) + hsgp(x; by=g)
        y .~ Normal.(mu, 1)
    end
    @test grouping_factors(repeated, :mu) == [:g, :h]
    @test dependencies(repeated, :mu).data == [:x, :g, :w, :h]

    mixed = @brm data begin
        mu ~ 1 + (hsgp(x; by=g) + (1 | h))
        y .~ Normal.(mu, 1)
    end
    # Keep the existing order: ordinary random-effect groups before HSGP groups.
    @test grouping_factors(mixed, :mu) == [:h, :g]
    @test [o.response for o in hierarchical_outcomes(mixed)] == [:y]

    ungrouped = @brm data begin
        mu ~ 1 + (x + hsgp(w))
        y .~ Normal.(mu, 1)
    end
    @test isempty(grouping_factors(ungrouped, :mu))
    @test isempty(hierarchical_outcomes(ungrouped))
    @test [o.response for o in hierarchical_outcomes(lpe_model(data))] == [:y, :z]
end

@testset "predictors classifies every data column" begin
    n = length(LPE_DATA.y)
    levels = LPE_DATA.g
    data = merge(LPE_DATA, (;
        category = CA.categorical(levels),
        code = repeat(1:3, 4),
        flag = repeat([true, false], 6),
        gaps = [i == 2 ? missing : v for (i, v) in enumerate(LPE_DATA.x)],
        code_gaps = [i == 2 ? missing : 1 + i % 3 for i in 1:n],
    ))
    of(formula) = predictors(brm("mu ~ $formula; y .~ Normal.(mu, 1)"; mod=@__MODULE__)(data), :mu)
    # One text, categorical or missing-valued column left the whole formula
    # without predictors.
    @test of("1 + x + g") ==
        (; intercept=true, continuous=[:x], categorical=[:g], re_terms=NamedTuple[])
    @test of("1 + x + category").categorical == [:category]
    @test of("1 + code + flag").categorical == [:code, :flag]
    @test of("1 + gaps + code_gaps") ==
        (; intercept=true, continuous=[:gaps], categorical=[:code_gaps], re_terms=NamedTuple[])
    # A wrapped column lands where the bare one does.
    @test of("1 + factor(g) + zscale(x)") ==
        (; intercept=true, continuous=[:x], categorical=[:g], re_terms=NamedTuple[])
    @test only(of("1 + (1 + x + g | code)").re_terms).inner ==
        (; intercept=true, continuous=[:x], categorical=[:g], re_terms=NamedTuple[])
end

@testset "a 0 in the formula is no intercept" begin
    of(formula) = predictors(brm("mu ~ $formula; y .~ Normal.(mu, 1)"; mod=@__MODULE__)(LPE_DATA), :mu)
    @test !of("0 + x").intercept
    @test of("1 + x").intercept
    dropped = of("1 + (0 + x | g)")
    @test dropped.intercept
    @test !only(dropped.re_terms).inner.intercept
    @test only(of("0 + x + (1 | g)").re_terms).inner.intercept
    @test !of("0 + (x + (0 + w))").intercept
end

@testset "an outcome's argument keeps everything the predictor is wrapped in" begin
    df = (; x=[0.1, 0.4, 0.2, 0.9], exposure=[1.0, 2.0, 4.0, 3.0], k=[1, 0, 2, 3],
          y=[0.3, 0.1, 0.5, 0.2])
    brmi = @brm df begin
        eta ~ 1 + x
        mu ~ 1 + x
        k .~ Poisson.(exp.(eta + log.(exposure)))
        y .~ Normal.(mu, 1.0)
    end
    count, normal = outcomes(brmi)
    entry = only(linear_predictor_args(count))
    @test (entry.link_lp, entry.link_fn) == (:eta, exp)
    # `exp.(eta)` alone is not the rate: the exposure is in `expr` only.
    @test occursin("exposure", string(entry.expr))
    @test getf(entry.expr) === exp
    bare = only(linear_predictor_args(normal))
    @test (bare.link_lp, bare.link_fn, name(bare.expr)) == (:mu, identity, :mu)
end
