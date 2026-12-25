#!/usr/bin/env julia

# Offline validation of the draw tables and the predictive panels.
# Run from the repository root:
#   julia --project=web-macro web-macro/validate_ppc_panels.jl
#
# No listener is opened and no Stan program is compiled: the panels read hand-made
# draw tables with the names Stan gives its outputs, and Pathfinder fits a normal.

using Test
using BRMMacroWeb
using DataFrames
using Random: Xoshiro
import LogDensityProblems
using AlgebraOfVega: to_vegalite

const Web = BRMMacroWeb

# A model of the app's own data set, as the app evaluates a formula.
const FRAME = Web.Dataset().df
model(formula) = Core.eval(Web, Web._brm(formula; df=Web.Dataset().container(:default)))
panels(formula) = Web._ppc_kinds(model(formula))
primary(formula) = only(filter(p -> p.is_primary, panels(formula)))
secondary(formula) = only(filter(p -> !p.is_primary, panels(formula)))

# Draw `d` of row `i` of an output is `value(i, d)`.
outputs(columns...; draws=4, rows=nrow(FRAME)) = Web.dfs_from_constrained(
    reduce(vcat, [Float64[value(i, d) for i in 1:rows, d in 1:draws] for (_, value) in columns]),
    ["$name.$i" for (name, _) in columns for i in 1:rows]).long

@testset "every matrix element keeps its own row" begin
    names = ["s", "v.1", "v.2", "L.1.1", "L.2.1", "L.1.2", "L.2.2"]
    draws = [10.0i + d for i in eachindex(names), d in 1:3]
    dfs = Web.dfs_from_constrained(draws, names)
    @test Web.split_param_names(names) ==
        (; params=["s", "v", "v", "L", "L", "L", "L"], index=[0, 1, 2, 1, 2, 3, 4])
    @test nrow(dfs.summary) == length(names)
    @test filter(:param => ==("L"), dfs.summary).median == [42.0, 52.0, 62.0, 72.0]
    @test nrow(dfs.long) == length(draws)
end

struct StandardNormal
    dim::Int
end
LogDensityProblems.dimension(p::StandardNormal) = p.dim
LogDensityProblems.capabilities(::Type{StandardNormal}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(::StandardNormal, x) = -sum(abs2, x) / 2
LogDensityProblems.logdensity_and_gradient(::StandardNormal, x) = (-sum(abs2, x) / 2, -x)

@testset "Pathfinder's points lie around the centre of its fit" begin
    # The mean of 200 draws from a standard normal is within 0.35, five standard
    # errors. Around one random draw it would be off by about 1.
    for seed in 1:5
        draws = Web.pathfinder_start(StandardNormal(5), fill(0.1, 5); rng=Xoshiro(seed)).draws
        @test size(draws) == (5, 200)
        @test maximum(abs, sum(draws; dims=2) / 200) < 0.35
    end
end

@testset "a predictive panel shows simulated outcomes" begin
    # `loc` and the simulated outcomes differ, so the source of `y` is visible.
    long = outputs("loc" => (i, d) -> 100.0, "log_rate" => (i, d) -> 100.0,
                   "log_odds" => (i, d) -> 100.0, "k1_gen" => (i, d) -> i + d,
                   "bin_succ_gen" => (i, d) -> d, "y1_gen" => (i, d) -> i - d)
    for (formula, expected) in (
            "loc ~ 1 + a\nk1 .~ Poisson.(exp.(loc + log.(exposure)))" => (i, d) -> i + d,
            "log_rate ~ 1 + a\nlogit(zi) ~ 1\nk1 .~ ZeroInflatedPoisson.(exp.(log_rate), zi)" =>
                (i, d) -> i + d,
            "loc ~ 1 + a\nlog(err) ~ 1\ny1 .~ Normal.(loc, err)" => (i, d) -> i - d,
            "log_odds ~ 1 + a\nbin_succ .~ BinomialLogit.(bin_n, log_odds)" =>
                (i, d) -> d / FRAME.bin_n[i])
        kind = primary(formula)
        @test !Web.is_category_outcome(kind)
        table = Web.pred_table(kind, long, FRAME)
        @test nrow(table) == 4nrow(FRAME)
        @test table.y ≈ expected.(table.index, table.draw)
        @test table.x == FRAME.a[table.index]
        @test to_vegalite(Web.panel_spec(kind, long, FRAME, float.(1:nrow(FRAME)); title="t");
            interactive=false) isa AbstractDict
    end
    # Without simulated outcomes there is nothing to check.
    kind = primary("loc ~ 1 + a\ny2 .~ Normal.(loc, 1.0)")
    @test isnothing(Web.panel_spec(kind, long, FRAME, FRAME.y2; title="t"))
end

@testset "category outcomes compare shares of rows" begin
    n = nrow(FRAME)
    long = outputs("loc" => (i, d) -> 100.0, "c1_gen" => (i, d) -> mod1(i + d, 3))
    kind = primary("loc ~ 1 + a\nc1 .~ OrderedLogistic.(loc)")
    @test Web.is_category_outcome(kind)
    cells = Web.share_cells(kind, FRAME)
    labels, order = only(cells)
    @test length(order) == 3 && Set(labels) == Set(order)
    @test all(c -> count(==(c), labels) in (5, 6), order)
    observed = Web._shares(FRAME.c1, 1:n, cells, 1:3)
    @test nrow(observed) == 9
    @test all(g -> sum(g.share) ≈ 1, groupby(observed, :cell))
    for r in eachrow(observed)
        within = FRAME.c1[labels .== r.cell]
        @test r.share == count(==(r.category), within) / length(within)
    end
    for obs in (nothing, FRAME.c1)
        @test to_vegalite(Web.panel_spec(kind, long, FRAME, obs; title="t");
            interactive=false) isa AbstractDict
    end
    @test isnothing(Web.picker_dims(kind))
    for formula in ("loc ~ 1\nbin_y .~ BernoulliLogit.(loc)", "loc ~ 1 + c2\nbin_y .~ BernoulliLogit.(loc)",
                    "loc ~ 1 + a + b\nbin_y .~ BernoulliLogit.(loc)",
                    "loc ~ 1 + (1 | g2)\nbin_y .~ BernoulliLogit.(loc)",
                    "loc ~ 1 + a + (1 | g2)\nbin_y .~ BernoulliLogit.(loc)")
        long = outputs("bin_y_gen" => (i, d) -> isodd(i + d))
        @test to_vegalite(Web.panel_spec(primary(formula), long, FRAME, FRAME.bin_y; title="t");
            interactive=false) isa AbstractDict
    end
end

@testset "a secondary panel evaluates its whole argument" begin
    value(i, d) = (i + d) / 10
    long = outputs("loc" => (i, d) -> 0.0, "s" => value)
    exposure = FRAME.exposure
    for (argument, expected) in (
            "s" => (i, d) -> value(i, d),
            "exp.(s)" => (i, d) -> exp(value(i, d)),
            "exp.(s + log.(exposure))" => (i, d) -> exp(value(i, d)) * exposure[i],
            "exp.(-s)" => (i, d) -> exp(-value(i, d)),
            "exp.(2 .* s)" => (i, d) -> exp(2value(i, d)),
            "exp.(s .* exposure)" => (i, d) -> exp(value(i, d) * exposure[i]),
            "exp.(s .- maximum(exposure))" => (i, d) -> exp(value(i, d) - maximum(exposure)))
        kind = secondary("loc ~ 1 + a\ns ~ 1 + b\ny1 .~ Normal.(loc, $argument)")
        table = Web.pred_table(kind, long, FRAME)
        @test table.y ≈ expected.(table.index, table.draw)
        @test occursin("s", Web.argument_label(kind))
    end
    # A summary of the predictor, or another parameter, has no value at one row of
    # `s`: such an argument draws nothing rather than part of itself.
    for argument in ("exp.(s .- maximum(s))", "exp.(s .* tau)")
        kinds = panels("tau ~ Exponential(1)\nloc ~ 1 + a\ns ~ 1 + b\ny1 .~ Normal.(loc, $argument)")
        @test all(p -> p.is_primary || isnothing(Web.pred_table(p, long, FRAME)), kinds)
    end
end

@testset "example cards sort by their tier number" begin
    entries = Web.AppContext().examples.entries()
    @test !isempty(entries)
    @test all(e -> e._sort_tier isa Int, entries)
    @test length(unique(e._sort_tier for e in entries)) > 1
end
