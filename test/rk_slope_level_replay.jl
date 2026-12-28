# A frozen replay codes a random factor slope by the fit's levels, so its rows
# need not hold all of them.
using Test, Random, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL
import CategoricalArrays as CA

include("testset_filter.jl")

const BRM = BayesianRegressionModels

const n = 24
const levels = repeat([2, 3, 4], 8)
const texts = ["lo", "mid", "top"][levels .- 1]
const fit_rows = (; h=levels, t=texts, c=CA.categorical(texts; levels=["top", "none", "lo", "mid"]),
    k=CA.categorical(levels; levels=[4, 3, 2, 1]), a=repeat(["s1", "s2", "s3", "s4"], inner=6),
    b=repeat(["g1", "g2"], 12), x=[sin(1.3i) for i in 1:n],
    y=[0.4sin(2.1i) for i in 1:n], rates=[0.2, 0.4])
take(d, I) = merge(map(v -> v[I], Base.structdiff(d, (; rates=0))), (; d.rates))

# A component call plans its body on its own rows.
@brm function sloped(h, a, x)
    eta ~ 1 + x + (1 + factor(h) | p | a)
    sd(eta, p, h_dummy_3) ~ Exponential(0.3)
    return eta
end

const models = (;
    # The priors name a level's slope by the grouping column.
    correlated=@brm(begin
        mu ~ 1 + x + (1 + factor(h) | a)
        sd(mu, a, h_dummy_3) ~ Exponential(0.3)
        cor(:, a) ~ LKJCholesky(3, 2)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end),
    independent=@brm(begin
        mu ~ 1 + factor(h; ref=3) + x + (1 + factor(h; ref=3) || a)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end),
    every_level=@brm(begin
        mu ~ 1 + x + (0 + t | a)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end),
    # The prior's address counts the fit's levels.
    addressed=@brm(begin
        mu ~ 1 + x + (1 + factor(h; ref=3) | p | a)
        sd(mu, p, h__ref_3_dummy_3) ~ Exponential(0.3)
        optional(sd(mu, p, h__ref_3_dummy_2)) ~ Exponential(rates[1])
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end),
    # The new row can hold the reference alone.
    text_reference=@brm(begin
        mu ~ 1 + x + (1 + factor(t; ref="mid") | a)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end),
    # `c` declares a level no row holds. `factor(c)` sorts the levels it sees.
    categorical=@brm(begin
        mu ~ 1 + x + (1 + c | a)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end),
    factors=@brm(begin
        mu ~ 1 + x + (1 + factor(c) | a) + (0 + factor(t) | b)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end),
    integer_categorical=@brm(begin
        mu ~ 1 + x + (1 + factor(k) | a)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end),
    interaction=@brm(begin
        mu ~ 1 + x + (1 + x & h | a)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end),
    component=@brm(begin
        mu ~ sloped(h, a, x)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end))

# Whether the binder kept the first design's lowering, so that only its own checks
# see the values of a later design.
keeps_lowering(binder) = !BRM._rk_design_planned(only(values(binder.classes)))
layout(rk) = BRM._rk_bound_coordinate_names(rk)
point(rk) = randn(Xoshiro(3), length(layout(rk))) ./ 3
function value(rk, want, u)
    bound = rk_bound_data(rk)
    query = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, keys(bound)...), want=(want,), bound)
    result = Base.invokelatest(query, u)
    result isa Tuple ? only(result) : result
end

for (label, model) in pairs(models)
    @stestset "slope levels: $label" begin
        fit = RKBRMI(model(fit_rows))
        state = brm_fitted_state(fit)
        u = point(fit)
        prior, mu = value(fit, :prior, u), value(fit, :mu, u)
        # Every row, no row of one level, and one row of each level.
        for rows in (1:n, findall(!=(4), levels), [1], [2], [3])
            design = take(fit_rows, rows)
            for replay in (reprocess(fit, design), RKBRMI(model(design), state))
                @test layout(replay) == layout(fit)
                @test value(replay, :prior, u) == prior
                @test value(replay, :mu, u) ≈ mu[rows] rtol = 1e-12
            end
        end
        # A pool of the new rows' own levels codes the same.
        narrow = merge(take(fit_rows, [3]), (; c=CA.categorical(texts[[3]]),
            k=CA.categorical(levels[[3]])))
        @test value(reprocess(fit, narrow), :mu, u) ≈ mu[[3]] rtol = 1e-12
        unseen = merge(take(fit_rows, 1:2), (; h=[2, 9], t=["lo", "new"],
            c=CA.categorical(["lo", "new"]), k=CA.categorical([2, 9])))
        @test_throws r"value `(9|new)` is not a training level" reprocess(fit, unseen)
        @test_throws r"value `(9|new)` is not a training level" RKBRMI(model(unseen), state)
        # The binder replans the first design of a kind, and only checks the next. A
        # `factor` of a categorical column is a computed one, planned every time.
        binder = rk_design_binder(fit)
        binder(take(fit_rows, 1:2))
        @test keeps_lowering(binder) == !(label in (:factors, :integer_categorical))
        @test_throws r"value `(9|new)` is not a training level" binder(unseen)
    end
end

@stestset "slope levels: a population interaction in the design binder" begin
    model = @brm begin
        mu ~ 1 + x + x & h + (1 | a)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end
    binder = rk_design_binder(RKBRMI(model(fit_rows)))
    binder(take(fit_rows, 1:2))
    @test keeps_lowering(binder)
    @test_throws "value `9` is not a training level" binder(
        merge(take(fit_rows, 1:2), (; h=[2, 9])))
end

# Resampling h gives (1 | h) new group indices. The coefficients of h in
# (1 + factor(h) | a) still belong to the fit, including its reference level.
@stestset "slope levels: a factor also used as a redrawn grouping" begin
    model = @brm begin
        mu ~ 1 + x + (1 + factor(h) | a) + (1 | h)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end
    fit = RKBRMI(model(fit_rows))
    state = brm_fitted_state(fit)
    groups = (:h,)
    unseen = merge(take(fit_rows, 1:3), (; h=[1, 3, 4]))
    refusal = "value `1` is not a training level"
    @test_throws refusal reprocess(fit, unseen; resample_groups=groups)
    @test_throws refusal RKBRMI(model(unseen), state; resample_groups=groups)
    # A cached binding must check against the fit even when the first design
    # omits the reference. Supply the fitted group effects so mu is comparable.
    u = point(fit)
    expected, effects = value(fit, :mu, u), value(fit, :b_h, u)
    opened = RKBRMI(model(fit_rows), state)
    binder = rk_design_binder(fit; resample_groups=groups)
    @test_throws refusal binder(unseen)
    for I in ([3, 2], [1], [3])
        rows = take(fit_rows, I)
        bound = binder(rows)
        query = ReactiveKernels.prepare(fit.model.spec;
            have=(:unconstrained, :b_h, keys(bound)...), want=(:mu,), bound)
        result = Base.invokelatest(query, u, effects[sort(I), :])
        @test (result isa Tuple ? only(result) : result) ≈ expected[I]
        @test keeps_lowering(binder)
        @test_throws refusal binder(unseen)
        live = reprocess(fit, rows; resample_groups=groups)
        free = RKBRMI(model(rows), state; resample_groups=groups)
        v = point(live)
        @test length(v) == length(u) - 3 + length(I)
        @test layout(live) == layout(free)
        for replay in (live, free, reprocess(opened, rows; resample_groups=groups))
            saved = brm_fitted_state(replay)
            @test saved.coordinates == layout(live)
            @test saved.fits[(:levels, :h)] == sort(rows.h)
            @test saved.fits[(:predictor_levels, :h)] == [2, 3, 4]
            restored = RKBRMI(model(rows), saved)
            @test layout(restored) == layout(live)
            @test value(restored, :mu, v) ≈ value(live, :mu, v)
            # A second redraw can bring back fitted levels absent on export.
            again = RKBRMI(model(fit_rows), saved; resample_groups=groups)
            @test value(again, :mu, u) ≈ expected
            @test_throws refusal RKBRMI(model(unseen), saved; resample_groups=groups)
        end
    end
end

@stestset "slope levels: other contrasts on a redrawn grouping" begin
    for (model, group) in (
            @brm(begin
                mu ~ 1 + x + (1 + factor(h; ref=3) || a) + (1 | h)
                y .~ Normal.(mu, 1)
            end) => :h,
            @brm(begin
                mu ~ 1 + x + (1 + x & h | a) + (1 | h)
                y .~ Normal.(mu, 1)
            end) => :h,
            @brm(begin
                mu ~ 1 + x + (1 + factor(t; ref="mid") | a) + (1 | t)
                y .~ Normal.(mu, 1)
            end) => :t,
            @brm(begin
                mu ~ 1 + x + (1 + c | a) + (1 | c)
                y .~ Normal.(mu, 1)
            end) => :c)
        fit = RKBRMI(model(fit_rows))
        state = brm_fitted_state(fit)
        rows = merge(take(fit_rows, [3]), (; c=CA.categorical(["top"])))
        bad = merge(rows, (; h=[1], t=["new"], c=CA.categorical(["new"])))
        refusal = r"value `(1|new)` is not a training level"
        @test_throws refusal reprocess(fit, bad; resample_groups=(group,))
        @test_throws refusal RKBRMI(model(bad), state; resample_groups=(group,))
        live = reprocess(fit, rows; resample_groups=(group,))
        free = RKBRMI(model(rows), state; resample_groups=(group,))
        @test layout(live) == layout(free)
        v = point(live)
        @test value(free, :mu, v) ≈ value(live, :mu, v)
        saved = brm_fitted_state(free)
        @test value(RKBRMI(model(rows), saved), :mu, v) ≈ value(live, :mu, v)
    end
end

@stestset "slope levels: start values of a replay" begin
    block = (; p=(; sd=[0.5, 0.6, 0.7]))
    for (model, start) in (models.addressed => rk -> brm_start(rk, block),
            models.component => rk -> brm_start(rk, (;); component_inits=[:mu => block]))
        fit = RKBRMI(model(fit_rows))
        design = take(fit_rows, [1])
        for replay in (reprocess(fit, design), RKBRMI(model(design), brm_fitted_state(fit)))
            @test start(replay) == start(fit)
        end
    end
end

# Every fitted row holds the reference, so the fit has no slope of `c`. Another
# level must not pass as the reference.
@stestset "slope levels: a fit of one level" begin
    pool = ["top", "lo"]
    one = merge(fit_rows, (; c=CA.categorical(fill("top", n); levels=pool)))
    other = merge(take(fit_rows, 1:2), (; c=CA.categorical(["top", "lo"]; levels=pool)))
    fit = RKBRMI(models.categorical(one))
    @test length(layout(reprocess(fit, take(one, [1])))) == length(layout(fit))
    @test_throws "value `lo` is not a training level" reprocess(fit, other)
    @test_throws "value `lo` is not a training level" RKBRMI(models.categorical(other),
        brm_fitted_state(fit))
    binder = rk_design_binder(fit)
    binder(take(one, 1:2))
    @test_throws "value `lo` is not a training level" binder(other)
end

# The binder checks a component's slope by the column the caller passes. It replans
# a design whose values it cannot trace to a column.
@brm function nested(dose, unit, z)
    inner ~ sloped(dose, unit, z)
    return inner
end
@brm function shifted(h, a, x)
    h = h .+ 1
    eta ~ 1 + x + (1 + factor(h) | p | a)
    return eta
end
@brm function member(r)
    eta ~ 1 + (1 + factor(r.h) | p | r.a)
    return sum(eta)
end
@stestset "slope levels: components in the design binder" begin
    calls = (@brm(begin
        mu ~ nested(h, a, x)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end) => true, @brm(begin
        mu ~ shifted(h, a, x)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end) => false)
    for (model, keeps) in calls
        binder = rk_design_binder(RKBRMI(model(fit_rows)))
        binder(take(fit_rows, 1:2))
        @test keeps_lowering(binder) == keeps
        @test binder(take(fit_rows, 2:3)) isa NamedTuple
        @test_throws r"value `(9|10)` is not a training level" binder(
            merge(take(fit_rows, 1:2), (; h=[2, 9])))
    end
    records(last) = (; y=[0.1, 0.2], records=[(; id="u", h=[2, 3, 4, 2], a=["a", "b", "a", "b"]),
        (; id="v", h=[3, 4, 2, last], a=["a", "b", "a", "b"])])
    model = @brm begin
        for r in records
            z[r.id] ~ member(r)
        end
        sigma ~ Exponential(1)
        y .~ Normal.(z, sigma)
    end
    binder = rk_design_binder(RKBRMI(model(records(2))))
    binder(records(2))
    @test binder(records(3)) isa NamedTuple
    @test_throws "value `9` is not a training level" binder(records(9))
end

@stestset "slope levels: a categorical column is bound as given" begin
    rows = merge(fit_rows, (; c=CA.compress(fit_rows.c)))
    fit = RKBRMI(models.categorical(rows))
    # A column of the fit's type reuses its graph, and the binder finds it.
    @test reprocess(fit, take(rows, 1:6)).model === fit.model
    binder = rk_design_binder(fit)
    binder(take(rows, 1:6))
    @test keeps_lowering(binder)
end

# Which declared levels the rows hold, and in which order, is data: a slice or
# window with the same coefficients keeps the preprocessing of the last one.
@stestset "slope levels: a categorical column that allows missing values" begin
    allowed(rows) = merge(rows, (; c=convert(
        CA.CategoricalVector{Union{Missing,CA.leveltype(rows.c)}}, rows.c)))
    model = models.categorical
    fit, plain = RKBRMI(model(allowed(fit_rows))), RKBRMI(model(fit_rows))
    state = brm_fitted_state(fit)
    u = point(fit)
    for I in (1:6, [1])
        rows = take(fit_rows, I)
        expected = value(reprocess(plain, rows), :mu, u)
        @test value(reprocess(fit, allowed(rows)), :mu, u) ≈ expected
        @test value(RKBRMI(model(allowed(rows)), state), :mu, u) ≈ expected
    end
end

@brm function level_member(entry)
    base ~ 1 + (1 | entry.unit)
    @plate for i in eachindex(entry.y)
        entry.y[i] ~ Normal(base[i], 1)
    end
    return (; base)
end

@stestset "slope levels: redrawn member groups beside a named level" begin
    model = @brm begin
        mu ~ 1 + x + (1 + factor(h) | a)
        sd(mu, a, h_dummy_3) ~ Exponential(0.3)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
        for entry in records
            members[entry.id] ~ level_member(entry)
        end
    end
    records = [(; id=:one, unit=[1, 2, 1], y=[0.1, 0.2, 0.3]),
        (; id=:two, unit=[2, 1], y=[0.1, 0.2])]
    fit = RKBRMI(model(merge(fit_rows, (; records))))
    state = brm_fitted_state(fit)
    u = point(fit)
    # Row 1 has the reference level alone, so `h_dummy_3` names no column of its own.
    rows = merge(take(fit_rows, [1]), (; records))
    replay = RKBRMI(model(rows), state; resample_groups=(:unit,))
    @test replay.model.layout.total == fit.model.layout.total
    @test value(replay, :mu, u) ≈ value(fit, :mu, u)[[1]]
    # A replay is asked about its groups by the fit's names too.
    kept = RKBRMI(model(rows), state)
    @test value(reprocess(kept, rows; resample_groups=(:unit,)), :mu, u) ≈ value(fit, :mu, u)[[1]]
    @test rk_design_binder(kept; resample_groups=(:unit,)) isa Any
    # The state of another model is named as such, before its levels are read.
    other = @brm begin
        mu ~ 1 + x + (1 + factor(h) | a)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end
    few = brm_fitted_state(RKBRMI(other(take(fit_rows, findall(<(4), fit_rows.h)))))
    @test_throws "exported from another model" RKBRMI(
        model(merge(fit_rows, (; records))), few; resample_groups=(:unit,))
end

@stestset "slope levels: a slice of the rows" begin
    fit = RKBRMI(models.categorical(fit_rows))
    state = brm_fitted_state(fit)
    @test state.fits[(:observed_levels, :c)] == ["top", "lo", "mid"]
    without_reference = findall(!=("top"), texts)
    for rows in (n:-1:1, without_reference)
        slice = RKBRMI(models.categorical(take(fit_rows, rows)))
        @test layout(slice) == layout(fit)
        @test isnothing(BRM._brm_svi_check_preprocessing(slice, state, ()))
    end
end

# Older states hold the declared levels of a categorical column, and not
# which of them the fit observed.
@stestset "slope levels: a state without the observed ones" begin
    fit = RKBRMI(models.categorical(fit_rows))
    state = brm_fitted_state(fit)
    @test delete!(state.fits, (:observed_levels, :c)) === state.fits
    u = point(fit)
    # Rows that hold every level replay as before. Others could lose a coefficient.
    @test value(RKBRMI(models.categorical(take(fit_rows, 1:3)), state), :mu, u) ≈
        value(fit, :mu, u)[1:3]
    @test_throws "changes the fitted RK program" RKBRMI(models.categorical(take(fit_rows, [1])), state)
end
