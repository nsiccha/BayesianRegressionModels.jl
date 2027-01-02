# Adaptive-centring cells of a frozen replay follow the replay's own rows, read
# with the fit's levels, anchors and constants.
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, Random, Statistics, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL, WarmupHMC
import LogDensityProblems

include("testset_filter.jl")

const WH = WarmupHMC
const BRM = BayesianRegressionModels

const n = 24
const fit_rows = (; y=[0.3sin(1.7i) for i in 1:n], x=[cos(0.9i) + 0.1i for i in 1:n],
    z=[sin(0.4i) for i in 1:n], h=[2 + mod(i, 3) for i in 1:n],
    a=["a$(1 + mod(div(i, 3), 4))" for i in 1:n], b=["b$(1 + mod(i, 2))" for i in 1:n],
    t=[1 + mod(i, 6) for i in 1:n])
take(d, I) = map(v -> v[I], d)
# Rows of the fit's levels with other values, so every projection moves.
moved(d) = merge(d, (; x=reverse(d.x) .^ 2, z=d.z .+ 0.5 .* d.x, y=reverse(d.y)))
const complete = moved(take(fit_rows, 1:12))
# `a1` holds one row, so it has neither a slope nor most levels of `h`.
const sparse_groups = moved(take(fit_rows, [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 17]))
const omitted_group = moved(take(fit_rows, findall(!=("a4"), fit_rows.a)))

const numeric = @brm begin
    mu ~ 1 + x + z + (1 + x | a)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
const population_factor = @brm begin
    mu ~ 1 + factor(h) + x + (1 | a)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
const factor_slopes = @brm begin
    mu ~ 1 + factor(h) + (1 + factor(h) | a)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
const releveled = @brm begin
    mu ~ 1 + factor(h; ref=3) + x + (1 + factor(h) || a)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
const two_groupings = @brm begin
    mu ~ 1 + x + (1 | a) + (1 + x | b)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
const walk = @brm begin
    mu ~ 1 + rw(t) + (1 | a)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
const standardized = @brm begin
    mu ~ 1 + standardize(x) + (1 | a)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end

const models = (; numeric, population_factor, factor_slopes, releveled, two_groupings, walk)

struct Coordinates
    n::Int
end
LogDensityProblems.dimension(p::Coordinates) = p.n

layout(rk) = String.(BRM._rk_layout_coordinate_names(rk))
# `replay` as BRM through 0.3.179 located it: on the fitted rows.
located_before(replay) = RKBRMI(parent(replay), replay.plan, replay.model;
    program=replay.program, bound=replay.bound, source=brm_source(replay),
    model_plan=replay.model_plan, generated_design=replay.generated_design)
# Each cell's location as weights by coordinate name, by term and level.
function locations(rk)
    names = layout(rk)
    Dict((c.margin, c.level) => begin
        out = Dict{Any,Float64}()
        c.location.coefficient == 0 || (out[names[c.location.coefficient]] = 1.0)
        for t in c.location.terms
            @test iszero(t.log_scale)
            out[names[t.coordinate]] = t.weight
        end
        for w in c.location.walks
            out[(:walk, w.cell)] = w.weight
        end
        out
    end for c in adaptive_centering_cells(rk).cells if c.margin !== nothing)
end
same(a, b) = keys(a) == keys(b) && all(isapprox(a[k], b[k]; atol=1e-10) for k in keys(a))

@stestset "a replay's cells are those of a fit on its rows" begin
    for (label, model) in pairs(models)
        rk = RKBRMI(model(fit_rows))
        for new in (complete, sparse_groups)
            backend = reprocess(rk, new)
            replay, own = locations(backend), locations(RKBRMI(model(new)))
            @test keys(replay) == keys(own)
            @test all(same(replay[k], own[k]) for k in keys(own))
            label === :walk || @test isempty(rk_centering_cells(backend).skipped)
        end
        @test locations(reprocess(rk, fit_rows)) == locations(rk)
    end

    # The anchors stay the fit's.
    rk = RKBRMI(standardized(fit_rows))
    replay = locations(reprocess(rk, complete))
    center, scale = mean(fit_rows.x), std(fit_rows.x)
    for ((_, level), location) in replay
        weights = sort!(collect(values(location)))
        own = (complete.x[complete.a .== level] .- center) ./ scale
        @test weights ≈ sort([1.0, mean(own)])
    end
end

@stestset "a group the replay leaves out keeps its coordinates" begin
    for (label, model) in pairs(models)
        rk = RKBRMI(model(fit_rows))
        replay = reprocess(rk, omitted_group)
        data_free = RKBRMI(model(omitted_group), brm_fitted_state(rk))
        @test layout(replay) == layout(data_free) == layout(rk)
        cells = adaptive_centering_cells(replay).cells
        @test [(c.name, c.level) for c in cells] ==
              [(c.name, c.level) for c in adaptive_centering_cells(rk).cells]
        got, own = locations(replay), locations(RKBRMI(model(omitted_group)))
        @test locations(data_free) == got
        @test all(same(got[k], own[k]) for k in keys(own))
        # Without rows a cell is centred on its matched coefficient alone.
        for c in cells
            c.level == "a4" && @test isempty(c.location.terms) && isempty(c.location.walks)
        end
        @test count(k -> last(k) == "a4", collect(keys(got))) > 0
        label === :walk && continue
        @test isempty(rk_centering_cells(replay).skipped)
        @test isempty(rk_centering_cells(data_free).skipped)
    end

    # A walk keeps the steps its rows leave out: innovation `s` enters a group at
    # the share of its rows after step `s`.
    rk = RKBRMI(walk(fit_rows))
    for step in (3, 6)
        new = moved(take(fit_rows, findall(!=(step), fit_rows.t)))
        for c in adaptive_centering_cells(reprocess(rk, new)).cells
            c.family === :ranef || continue
            t = new.t[new.a .== c.level]
            shares = [mean(t .> s) for s in 1:5]
            @test [w.weight for w in c.location.walks] ≈ filter(!iszero, shares)
        end
    end

    # Groups the replay resamples are its own.
    renamed = merge(complete, (; a=replace.(complete.a, "a" => "new")))
    rk = RKBRMI(numeric(fit_rows))
    replay = locations(reprocess(rk, renamed; resample_groups=:a))
    own = locations(RKBRMI(numeric(renamed)))
    @test keys(replay) == keys(own) && all(same(replay[k], own[k]) for k in keys(own))
end

@brm function replay_member(config)
    base ~ 1 + config.x + (1 | q | config.unit)
    return sum(base)
end
const replay_members = @brm begin
    for e in records
        curves[e.id] ~ replay_member(e)
    end
    y .~ Normal.(curves, 1)
end

@stestset "a record component's replay leaves out a member's last level" begin
    records = [(; id=:a, unit=["u1", "u2", "u3", "u1"], x=[0.5, -1.0, 2.0, 1.5]),
               (; id=:b, unit=["v1", "v2", "v1"], x=[1.0, 0.5, -0.25])]
    fewer = [(; id=:a, unit=["u1", "u2", "u1"], x=[0.25, 3.0, 1.0]), records[2]]
    rk = RKBRMI(replay_members((; records, y=[0.2, -0.1])))
    replay = reprocess(rk, (; records=fewer, y=[0.2, -0.1]))
    cells = adaptive_centering_cells(replay).cells
    @test [c.name for c in cells] == [c.name for c in adaptive_centering_cells(rk).cells]
    for c in cells
        r = fewer[c.block]
        x = r.x[r.unit .== c.level]
        @test c.location.coefficient != 0
        @test [t.weight for t in c.location.terms] ≈ (isempty(x) ? Float64[] : [mean(x)])
    end
    @test isempty(rk_centering_cells(replay).skipped)
end

@brm function scaled_member(config)
    base ~ 1 + standardize(config.x) + (1 | q | config.unit)
    return sum(base)
end
const scaled_members = @brm begin
    for e in records
        curves[e.id] ~ scaled_member(e)
    end
    y .~ Normal.(curves, 1)
end

@stestset "a record component's replay keeps each member's scale" begin
    records = [(; id=:a, unit=["u1", "u2", "u3", "u1"], x=[0.5, -1.0, 2.0, 1.5]),
               (; id=:b, unit=["v1", "v2", "v1"], x=[1.0, 0.5, -0.25])]
    y = [0.2, -0.1]
    rk = RKBRMI(scaled_members((; records, y)))
    state = brm_fitted_state(rk)
    other_x = [merge(records[1], (; x=[0.25, 3.0, 1.0, 5.0])), records[2]]
    controls(b) = WH.reparam_controls(WH.reparametrizer(adaptive_centering_problem(b,
        Coordinates(length(layout(b))), nothing; unc_names=layout(b), centeredness=0.5,
        block_means=false)))
    # One row fits no scale of its own.
    one_row = [(; id=:a, unit=["u2"], x=[3.0]), records[2]]
    for new in (other_x, one_row), replay in (reprocess(rk, (; records=new, y)),
                                              RKBRMI(scaled_members((; records=new, y)), state))
        for c in adaptive_centering_cells(replay).cells
            fitted, x = records[c.block].x, new[c.block].x[new[c.block].unit .== c.level]
            @test c.location.coefficient != 0
            @test [t.weight for t in c.location.terms] ≈
                (isempty(x) ? Float64[] : [(mean(x) - mean(fitted)) / std(fitted)])
        end
        @test isempty(rk_centering_cells(replay).skipped)
        # Before, these rows were scaled anew, or not at all.
        @test controls(replay).factor_slopes === :brm_replay_rows_v1
    end
    @test controls(reprocess(rk, (; records, y))) == controls(rk)
end

const intercept_only = @brm begin
    mu ~ 1 + (1 | a)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
const interaction = @brm begin
    mu ~ 1 + x + h + x & h + (1 | a)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end

@stestset "a replay needs no response, second row or fitted level" begin
    without_y = Base.structdiff(complete, NamedTuple{(:y,)})
    for model in (intercept_only, numeric, walk, standardized)
        rk = RKBRMI(model(fit_rows))
        expected = locations(reprocess(rk, complete))
        for replay in (reprocess(rk, without_y), RKBRMI(model(without_y), brm_fitted_state(rk)))
            actual = locations(replay)
            @test keys(actual) == keys(expected)
            @test all(same(actual[k], expected[k]) for k in keys(expected))
        end
    end

    # One row fits no scale of its own. It is read with the fit's.
    rk = RKBRMI(standardized(fit_rows))
    row = take(fit_rows, [5])
    z = (only(row.x) - mean(fit_rows.x)) / std(fit_rows.x)
    for replay in (reprocess(rk, row), RKBRMI(standardized(row), brm_fitted_state(rk)))
        for c in adaptive_centering_cells(replay).cells
            @test c.location.coefficient != 0
            @test [t.weight for t in c.location.terms] ≈
                (c.level == only(row.a) ? [z] : Float64[])
        end
    end

    # Nor does a constant column.
    row = merge(take(fit_rows, 1:12), (; x=fill(0.5, 12)))
    z = (0.5 - mean(fit_rows.x)) / std(fit_rows.x)
    for replay in (reprocess(rk, row), RKBRMI(standardized(row), brm_fitted_state(rk)))
        @test all(only(c.location.terms).weight ≈ z for c in adaptive_centering_cells(replay).cells)
    end

    # Rows without a level of `h` name fewer interaction columns than the fit.
    rk = RKBRMI(interaction(fit_rows))
    slopes = Dict(r.coefficient => string(r.declaration, ".", join(r.index, "."))
        for r in BRM._rk_coordinate_records(rk) if r.kind === :population)
    for level in 2:4
        new = moved(take(fit_rows, findall(!=(level), fit_rows.h)))
        for (key, weights) in locations(reprocess(rk, new))
            I = findall(==(last(key)), new.a)
            for (label, h) in ((:int_x_x_h_lvl_2, 3), (:int_x_x_h_lvl_3, 4))
                @test get(weights, slopes[label], 0.0) ≈ mean(new.x[I] .* (new.h[I] .== h)) atol=1e-10
            end
        end
    end

    # A random slope over `h` keeps a cell for the level the rows lack. One more
    # row, of that level in `a4`, moves no cell of the other groups.
    for model in (factor_slopes, releveled)
        rk = RKBRMI(model(fit_rows))
        for level in 2:4
            new = moved(take(fit_rows, findall(!=(level), fit_rows.h)))
            wider = map((v, extra) -> vcat(v, extra), new, merge(take(new, [1]), (; h=[level], a=["a4"])))
            expected = locations(reprocess(rk, wider))
            for replay in (reprocess(rk, new), RKBRMI(model(new), brm_fitted_state(rk)))
                actual = locations(replay)
                @test keys(actual) == keys(expected) == keys(locations(rk))
                @test all(same(actual[k], expected[k]) for k in keys(expected) if last(k) != "a4")
            end
        end
        only_row = adaptive_centering_cells(reprocess(rk, take(fit_rows, [5]))).cells
        @test length(only_row) == length(adaptive_centering_cells(rk).cells)
    end
end

const three_groupings = @brm begin
    mu ~ 1 + x + (1 | a) + (1 | b) + (1 | c)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end

@stestset "groupings that nest only on the replay's rows" begin
    # Crossed in the fit, where `c` has the most levels. On the new rows `a` nests
    # in `b` and `b` in `c`.
    crossed = (; fit_rows.y, fit_rows.x, a=["a$(1 + mod(i, 4))" for i in 1:n],
        b=["b$(1 + mod(i, 3))" for i in 1:n], c=["c$(1 + mod(div(i, 2), 6))" for i in 1:n])
    nested = (; y=zeros(5), x=[0.5, -1.0, 2.0, 1.5, 0.25], a=["a1", "a2", "a3", "a4", "a4"],
        b=["b1", "b1", "b2", "b3", "b3"], c=["c1", "c1", "c1", "c2", "c2"])
    problem(rk, order) = adaptive_centering_problem(rk, Coordinates(length(layout(rk))),
        nothing; unc_names=layout(rk), centeredness=0.5, ranef_order=order)
    # Each present level's containing cells, by margin and level.
    function containers(rk)
        cells = adaptive_centering_cells(rk).cells
        Dict((c.group, c.level) => [(cells[i].group, cells[i].level) for i in c.location.containers]
            for c in cells)
    end
    rk = RKBRMI(three_groupings(crossed))
    expected = containers(RKBRMI(three_groupings(nested)))
    for replay in (reprocess(rk, nested), RKBRMI(three_groupings(nested), brm_fitted_state(rk)))
        actual = containers(replay)
        @test all(actual[k] == v for (k, v) in expected)
        @test all(isempty(v) for (k, v) in actual if !haskey(expected, k))
        for order in (:declared, :learned)
            @test problem(replay, order) isa WH.ReparametrizedProblem
        end
    end
end

@stestset "the chart covers a slope a group cannot identify" begin
    zero_slope = merge(fit_rows, (; x=ifelse.(fit_rows.a .== "a2", 0.0, fit_rows.x)))
    @test isempty(rk_centering_cells(RKBRMI(numeric(zero_slope))).skipped)
end

# Saved controls name their location rule first: as WarmupHMC's `definition` on an
# indexed map, beside the values on BRM's learned order.
described(rule) = isnothing(rule) ? "no definition" : "the definition $(repr(rule))"
function refusal(ir, saved, own)
    ir isa WH.IndexedReparametrization || return "locations on this replay's rows differ"
    "have $(described(saved)), the supplied map's have $(described(own))"
end

@stestset "saved controls name the rows a replay's locations follow" begin
    function saved(rk; order=:declared)
        names = layout(rk)
        controls = collect(range(0.1, 0.9; length=length(adaptive_centering_cells(rk).cells)))
        problem(c) = adaptive_centering_problem(rk, Coordinates(length(names)), nothing;
            unc_names=names, centeredness=c, ranef_order=order, block_means=false)
        ir = WH.reparametrizer(problem(controls))
        WH.reparam_controls(ir), WH.reparametrizer(problem(0.0))
    end
    values_of(s) = s isa NamedTuple ? last(s) : s
    tagged(ir, rule, s) = ir isa WH.IndexedReparametrization ?
        (; definition=rule, controls=values_of(s)) : (; factor_slopes=rule, values=values_of(s))
    for order in (:declared, :learned)
        plain, plain_ir = saved(RKBRMI(numeric(fit_rows)); order)
        factors, factors_ir = saved(RKBRMI(factor_slopes(fit_rows)); order)
        # Checkpoints of fitted models are what they were.
        @test plain isa AbstractVector
        @test factors == tagged(factors_ir, :brm_factor_slopes_v1, factors)

        # A replay whose locations did not move resumes its old checkpoint.
        for (model, controls, ir) in ((numeric, plain, plain_ir),
                                      (factor_slopes, factors, factors_ir))
            again, again_ir = saved(reprocess(RKBRMI(model(fit_rows)), fit_rows); order)
            @test again == controls
            WH.restore_reparam_controls!(again_ir, controls)
            @test WH.reparam_controls(again_ir) == controls
        end

        # One whose locations moved refuses it, tagged or not.
        for model in (numeric, factor_slopes)
            rk = reprocess(RKBRMI(model(fit_rows)), sparse_groups)
            controls, ir = saved(rk; order)
            before = WH.reparam_controls(ir)
            @test controls == tagged(ir, :brm_replay_rows_v1, controls)
            for rule in (nothing, :brm_factor_slopes_v1, :unknown)
                old = isnothing(rule) ? values_of(controls) : tagged(ir, rule, controls)
                @test_throws refusal(ir, rule, :brm_replay_rows_v1) begin
                    WH.restore_reparam_controls!(ir, old)
                end
                @test WH.reparam_controls(ir) == before
            end
            WH.restore_reparam_controls!(ir, controls)
            @test WH.reparam_controls(ir) == controls
        end
        # Nor does a fit take a replay's controls.
        @test_throws refusal(plain_ir, :brm_replay_rows_v1, nothing) begin
            WH.restore_reparam_controls!(plain_ir, tagged(plain_ir, :brm_replay_rows_v1, plain))
        end
    end
end

@stestset "an older replay's controls open where nothing moved" begin
    for model in (numeric, factor_slopes, population_factor),
            new in (sparse_groups, fit_rows), block_means in (true, false),
            ranef_order in (:declared, :learned)
        replay = reprocess(RKBRMI(model(fit_rows)), new)
        map_of(b) = WH.reparametrizer(adaptive_centering_problem(b,
            Coordinates(length(layout(b))), nothing; unc_names=layout(b), centeredness=0.5,
            block_means, ranef_order))
        before = located_before(replay)
        saved, ir = WH.reparam_controls(map_of(before)), map_of(replay)
        # Block means weigh each group by its rows, also where no cell moved.
        rows_moved = new !== fit_rows
        cells_moved = locations(before) != locations(replay)
        @test rows_moved || !cells_moved
        if cells_moved || block_means && rows_moved
            # Separate means differ in the fixed map, which is compared first.
            expected = block_means ? "fixed map's compatibility description differs" :
                refusal(ir, saved isa NamedTuple ? first(saved) : nothing, :brm_replay_rows_v1)
            @test_throws expected WH.restore_reparam_controls!(ir, saved)
        else
            WH.restore_reparam_controls!(ir, saved)
            @test WH.reparam_controls(ir) == saved
        end
    end
end

const level_walk = @brm begin
    mu ~ 1 + x + cdar(t; by=u) + (1 | b)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end

@stestset "a cdar level frame follows the replay's rows" begin
    rows = merge(fit_rows, (; u=["u$(1 + div(i - 1, 6))" for i in 1:n]))
    new = moved(take(rows, 1:18))
    # What the frame projects on each walk's groups.
    function projected(rk)
        names = BRM._rk_layout_coordinate_names(rk)
        terms = BRM._adaptive_cdar_level_terms(rk, names, BRM._rk_adaptive_cdar_blocks(rk))
        c = only(BRM._adaptive_cdar_columns(rk, names, terms, BRM._rk_adaptive_walk_terms(rk, names)))
        (; groups=c.groups, numeric=[(x.label, x.values) for x in c.numeric])
    end
    rk = RKBRMI(level_walk(rows))
    replay = reprocess(rk, new)
    @test projected(replay) == projected(RKBRMI(level_walk(new)))
    @test projected(reprocess(rk, Base.structdiff(new, NamedTuple{(:y,)}))) == projected(replay)

    problem(b) = adaptive_centering_problem(b, Coordinates(length(layout(b))), nothing;
        unc_names=layout(b), centeredness=0.5, fields=true)
    # The older frame took as many new rows as the fit has.
    replay = reprocess(rk, moved(rows))
    saved = WH.reparam_controls(WH.reparametrizer(problem(located_before(replay))))
    @test_throws "fixed map's compatibility description differs" begin
        WH.restore_reparam_controls!(WH.reparametrizer(problem(replay)), saved)
    end
    # The fit's own rows move nothing.
    fitted = WH.reparam_controls(WH.reparametrizer(problem(rk)))
    ir = WH.reparametrizer(problem(reprocess(rk, rows)))
    WH.restore_reparam_controls!(ir, fitted)
    @test WH.reparam_controls(ir) == fitted
end

# The slopes stay cells of their own, and their locations follow the rows. An
# intercept beside a level walk is part of the walk's fixed frame instead.
const slopes_beside_level_walk = @brm begin
    mu ~ 1 + x + z + cdar(t; by=u) + (0 + x | b)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end
const slopes_beside_both_walks = @brm begin
    mu ~ 1 + x + z + rw(t) + cdar(t; by=u) + (0 + x | b)
    sigma ~ Exponential(1.0)
    y .~ Normal.(mu, sigma)
end

@stestset "a cdar level map names the replay's location rule" begin
    rows = merge(fit_rows, (; u=["u$(1 + div(i - 1, 6))" for i in 1:n]))
    for (model, ordered) in ((slopes_beside_level_walk, false), (slopes_beside_both_walks, true)),
            block_means in (true, false)
        replay = reprocess(RKBRMI(model(rows)), moved(rows))
        names = layout(replay)
        ir = WH.reparametrizer(adaptive_centering_problem(replay, Coordinates(length(names)),
            nothing; unc_names=names, centeredness=0.5, fields=true, block_means))
        # The pairs carry the rule. A stage of chains alone has none.
        @test ir.indexed isa (ordered ? WH.OrderedReparametrization : WH.IndexedReparametrization)
        stages = ordered ? ir.indexed.stages : (ir.indexed,)
        @test [s.definition for s in stages] == [:brm_replay_rows_v1, nothing][1:length(stages)]
        saved = WH.reparam_controls(ir)
        pairs = ordered ? first(saved.indexed.stages) : saved.indexed
        for rule in (nothing, :brm_factor_slopes_v1)
            old = isnothing(rule) ? pairs.controls : merge(pairs, (; definition=rule))
            indexed = ordered ?
                merge(saved.indexed, (; stages=(old, last(saved.indexed.stages)))) : old
            @test_throws refusal(first(stages), rule, :brm_replay_rows_v1) begin
                WH.restore_reparam_controls!(ir, merge(saved, (; indexed)))
            end
            @test isequal(WH.reparam_controls(ir), saved)
        end
        WH.restore_reparam_controls!(ir, saved)
        @test isequal(WH.reparam_controls(ir), saved)
    end
end
