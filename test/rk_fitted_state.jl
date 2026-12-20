# test/rk_fitted_state.jl — a fitted RKBRMI's frozen preprocessing exported
# without its training rows, and designs bound from it alone (snag
# `no-data-free-exp-fec940cb`; the user picked "keep the fits in the RKPPL
# program and freeze them by value" on design decision `0f3hrtg`; RKPPL's
# `frozen_values` / `bind_data(...; frozen)` from ReactiveKernels snag
# `rkppl-bind-froze-da223711`).
#
# `brm_fitted_state(rk)` holds the values the emitted program fits from its
# fit-role inputs, the planner's Julia-side fits and the `constant(...)`
# values. Oracle: it holds no array of training-row length and round-trips
# through `Serialization`; planning a design from it alone emits the fit's
# program; and `RKBRMI(build(design), state)` binds the inputs, gives the graph
# values and the density that `reprocess(rk, design)` gives on the training
# fit, without binding a training column. Public synthetic models only.
#
# Run: julia --startup-file=no --project=test test/rk_fitted_state.jl

include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random, Serialization, Statistics

module FittedStateModels
using BayesianRegressionModels, Distributions, Statistics
zscaled(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + zscale(x)
    y .~ Normal.(mu, sigma)
end
centered(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + center(x)
    y .~ Normal.(mu, sigma)
end
standardized(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + standardize(x)
    y .~ Normal.(mu, sigma)
end
zscaled_log(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + zscale(log(x))
    y .~ Normal.(mu, sigma)
end
factors(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + g + gs + mo(r)
    y .~ Normal.(mu, sigma)
end
grouped(d) = @brm d begin
    sigma ~ Exponential(1)
    xbar = constant(mean(x))
    mu ~ 1 + zscale(x) + (1 + z | subject)
    effect(mu, Intercept) ~ Normal(xbar, 1)
    y .~ Normal.(mu, sigma)
end
smooth(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x; k=5)
    y .~ Normal.(mu, sigma)
end
smooth_rows(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x; k=5, rows=keep)
    y .~ Normal.(mu, sigma)
end
smooth_2d(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x, z; k=(3, 3))
    y .~ Normal.(mu, sigma)
end
smooth_orthogonal(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + hsgp(x; k=5, orthogonal_to=:linear)
    y .~ Normal.(mu, sigma)
end
smooth_orthogonal_domain(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + hsgp(x; k=5, domain=(0.0, 7.0), orthogonal_to=:linear)
    y .~ Normal.(mu, sigma)
end
smooth_2d_centered(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x, z; k=(3, 3), orthogonal_to=:intercept)
    y .~ Normal.(mu, sigma)
end
smooth_rows_centered(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x; k=5, rows=keep, orthogonal_to=:intercept)
    y .~ Normal.(mu, sigma)
end
# `by=`: each level's projection is fitted on that level's rows.
smooth_grouped_centered(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x, z; k=(3, 3), by=gs, orthogonal_to=:intercept)
    y .~ Normal.(mu, sigma)
end
smooth_grouped_linear(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + hsgp(x; k=5, by=gs, orthogonal_to=:linear)
    y .~ Normal.(mu, sigma)
end
smooth_clamped(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x; k=5, extrapolate=:clamp)
    y .~ Normal.(mu, sigma)
end
thin_plate(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + s(x)
    y .~ Normal.(mu, sigma)
end
tensor(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + t2(x, z)
    y .~ Normal.(mu, sigma)
end
shrunk(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + gs + (1 | subject)
    effect(mu, :) ~ r2d2(R2=Beta(1, 1), tau_bsv=0.5, alpha=1)
    y .~ Normal.(mu, sigma)
end
@brm function trend(t, t2)
    tt = t .+ t2
    mu ~ 0 + tt
    z ~ MvNormal(zeros(3), mean(t))
    return mu .+ z[1]
end
@brm function nested_trend(t, t2)
    inner ~ trend(t, t2)
    return inner
end
const trends = @brm begin
    left ~ nested_trend(x, x2)
    right ~ trend(x2, x)
    y .~ Normal.(left + right, 0.7)
end

@brm function reading(record)
    tt = record.x .+ record.x2
    mu ~ 0 + tt
    z ~ MvNormal(record.x, 0.8)
    return sum(mu) + z[1]
end
const readings = @brm begin
    for entry in records
        values_here[entry.id] ~ reading(entry)
    end
    y .~ Normal.(values_here, 0.7)
end

@brm function measured_member(entry)
    doubled = entry.w .+ entry.w
    mu ~ 0 + doubled + (1 | entry.g)
    offset ~ Normal(mean(entry.x), 1)
    @plate for i in eachindex(entry.y)
        entry.y[i] ~ Normal(mu[i] + offset, 1)
    end
    return (; mu)
end
const measured_records = @brm begin
    control ~ Normal(0, 1)
    for entry in records
        readings[entry.id] ~ measured_member(entry)
    end
end

@brm function shifted_mean(c)
    a ~ Normal(0, 1)
    return a + c
end
@brm function two_locations(c, d)
    a ~ Normal(0, 1)
    return (; adjustment=a + d, location=a + c)
end
const returned_prior = @brm begin
    m ~ shifted_mean(center)
    z ~ Normal(m, 1)
    y .~ Normal.(z + offset, 1)
end
const returned_field_prior = @brm begin
    m ~ two_locations(center, offset)
    location = m.location
    adjustment = m.adjustment
    z ~ Normal(location, 1)
    y .~ Normal.(z + adjustment, 1)
end

@brm function local_mean(t)
    offset ~ Normal(mean(t), 1)
    return offset
end
@brm function nested_mean(x)
    u = x .+ x
    v = u .+ u
    out ~ local_mean(v)
    return out
end
const direct_mean = @brm begin
    val ~ local_mean(x)
    y .~ Normal.(val, 1)
end
const outer_mean = @brm begin
    val ~ nested_mean(x)
    y .~ Normal.(val, 1)
end
const unused_mean = @brm begin
    val ~ local_mean(x)
    theta ~ Normal(0, 1)
    y .~ Normal.(theta, 1)
end
const checked_mean = @brm begin
    theta ~ Normal(mean(x), 1)
    y .~ Normal.(theta, 1)
end
const computed_mean = @brm begin
    t = x .+ x
    theta ~ Normal(mean(t), 1)
    y .~ Normal.(theta, 1)
end

@brm function calibrated_reading(entry)
    if entry.calibrated
        shift ~ Normal(0, entry.scale)
        reading = entry.offset + shift
    else
        reading = entry.offset
    end
    return reading
end
const calibrated_records = @brm begin
    for entry in records
        channels[entry.id] ~ calibrated_reading(entry)
    end
    y .~ Normal.(channels, 1)
end

@brm function two_readings(entry)
    a ~ Normal(0, 1)
    return (; adjustment=a + entry.offset, location=a + entry.center)
end
const returned_readings = @brm begin
    for entry in records
        readings_here[entry.id] ~ two_readings(entry)
    end
    location = sum(readings_here.location)
    z ~ Normal(location, 1)
    y .~ Normal.(z + readings_here.adjustment, 1)
end

completed(d) = @brm d begin
    sigma ~ Exponential(1)
    mi(xm) .~ LogNormal.(0.5, 0.6)
    mu ~ 1 + standardize(xm)
    y .~ Normal.(mu, sigma)
end
end
const FM = FittedStateModels

const N = 24
const TRAIN = let rng = Random.Xoshiro(7)
    x = 1 .+ 4 .* rand(rng, N)
    subject = repeat(1:6, inner=4)
    g = categorical(repeat(["a", "b", "c"], 8))
    gs = repeat(["lo", "mid", "hi"], outer=8)
    r = repeat(1:4, outer=6)
    z = randn(rng, N)
    keep = repeat([1.0, 1.0, 0.0], 8)
    xm = Union{Missing,Float64}[i % 5 == 0 ? missing : exp(0.5 + 0.3 * v)
        for (i, v) in enumerate(randn(rng, N))]
    (; y=randn(rng, N), x, z, subject, g, gs, r, keep, xm)
end
const SUPPORTED = (FM.zscaled, FM.centered, FM.standardized, FM.zscaled_log,
    FM.factors, FM.grouped, FM.smooth, FM.smooth_rows, FM.smooth_2d,
    FM.smooth_orthogonal, FM.smooth_clamped, FM.smooth_orthogonal_domain,
    FM.smooth_2d_centered, FM.smooth_rows_centered, FM.smooth_grouped_centered,
    FM.smooth_grouped_linear, FM.tensor, FM.shrunk)
rows(data, index) = map(column -> column[index], data)
without(data, name) = NamedTuple{Tuple(k for k in keys(data) if k !== name)}(data)

# The design inputs a replay binds, without the fit-role inputs: the training
# columns on `reprocess`, which a data-free replay replaces with `state.fitted`.
function design_inputs(plan, emitted, state)
    columns = BRM._rk_source_data_columns(plan, emitted)
    Dict(name => value for (name, value) in columns if !(name in state.fit_inputs))
end

function check_planning(build, state, rk, design; resample_groups=())
    plan, emitted = BRM._rk_fitted_replay_plan(build(design), design, state; resample_groups)
    replay = reprocess(rk, design; resample_groups)
    @test BRM._rk_replay_statements(emitted, plan) == state.program
    @test isequal(design_inputs(plan, emitted, state),
        design_inputs(replay.plan, BRM._rk_retained_program(replay), state))
end

@stestset "the fitted values replace the training columns" begin
    for build in SUPPORTED
        rk = RKBRMI(build(TRAIN))
        state = brm_fitted_state(rk)
        # Something is fitted: in the program (an anchor, a level set read
        # through a fit-role input) or by the planner (a factor's levels).
        @test !isempty(state.fitted) || !isempty(state.fits)
        @test isempty(state.fitted) == isempty(state.fit_inputs)
        # No training rows travel: every fitted value is a summary, never a
        # column with one entry per training row.
        for value in Iterators.flatten((values(state.fitted.values), values(state.fits)))
            @test !(value isa AbstractArray) || length(value) != N
            @test !any(column -> isequal(value, column), values(TRAIN))
        end
        @test state.coordinates == BRM._rk_layout_coordinate_names(rk)
        io = IOBuffer()
        serialize(io, state)
        back = deserialize(seekstart(io))
        @test isequal(back.fitted, state.fitted)
        @test isequal(back.fits, state.fits)
        @test back.program == state.program
    end
end

@stestset "a fitted value is the training data's" begin
    state = brm_fitted_state(RKBRMI(FM.zscaled(TRAIN)))
    @test state.fitted.values.x_fit_mean ≈ mean(TRAIN.x)
    @test state.fitted.values.x_fit_sd ≈ std(TRAIN.x)
    state = brm_fitted_state(RKBRMI(FM.grouped(TRAIN)))
    @test state.fitted.values.subject_fit_levels == 1:6
    @test state.constants[:xbar] ≈ mean(TRAIN.x)
    state = brm_fitted_state(RKBRMI(FM.factors(TRAIN)))
    @test collect(state.fits[(:levels, :r)]) == 1:4
    # An HSGP term's fitted basis: its basis counts, then an automatic
    # interval's center, the axis mean, and its half-width, the boundary-scaled
    # largest deviation from it (`c = 1.5` by default).
    state = brm_fitted_state(RKBRMI(FM.smooth(TRAIN)))
    center = mean(TRAIN.x)
    modes, centers, widths = state.fitted.values.hsgp_x_basis
    @test modes == [5]
    @test centers ≈ [center]
    @test widths ≈ [1.5 * maximum(abs.(TRAIN.x .- center))]
end

@stestset "a design plans from the fitted state alone" begin
    for build in SUPPORTED
        rk = RKBRMI(build(TRAIN))
        state = brm_fitted_state(rk)
        check_planning(build, state, rk, rows(TRAIN, 3:9))
        check_planning(build, state, rk, rows(TRAIN, [5]))
        check_planning(build, state, rk, without(rows(TRAIN, 2:6), :y))
    end
    rk = RKBRMI(FM.grouped(TRAIN))
    state = brm_fitted_state(rk)
    newcomers = merge(rows(TRAIN, 1:8), (; subject=repeat([101, 102], inner=4)))
    check_planning(FM.grouped, state, rk, newcomers; resample_groups=[:subject])
end

@stestset "a fitted state keeps reprocess's refusals" begin
    rk = RKBRMI(FM.factors(TRAIN))
    state = brm_fitted_state(rk)
    # refused: an unseen level has no fitted effect (brm-use reactivekernels.md,
    # "Training levels only").
    unseen = merge(rows(TRAIN, 1:3), (; gs=["lo", "mid", "new"]))
    @test_throws "new" BRM._rk_fitted_replay_plan(FM.factors(unseen), unseen, state)
    # refused: a state of another model holds other fits, so the draws would
    # not mean the same thing.
    other = brm_fitted_state(RKBRMI(FM.zscaled(TRAIN)))
    @test_throws "exported from another model" BRM._rk_fitted_replay_plan(
        FM.centered(TRAIN), TRAIN, other)
end

# An authored value of `rk`'s graph on its own bound data.
function graph_value(rk, want, u)
    bound = rk_bound_data(rk)
    query = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, keys(bound)...), want=(want,), bound)
    value = Base.invokelatest(query, u)
    value isa Tuple ? only(value) : value
end
point(rk) = collect(range(-0.6, 0.8; length=rk.model.layout.total))
density(rk, u) = LogDensityProblems.logdensity(
    rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse)), u)
absent(v) = occursin("Absent", string(nameof(typeof(v))))

# The names a data-free binding of `rk`'s program holds absent: the fit-role
# inputs it drops, and the definitions fitted from those alone that no frozen
# value stands in for (`mu_gs_lvl_2_indicator`, read only by its frozen
# variance `mu_gs_lvl_2_indicator_var`).
function absent_names(rk, state, dropped, data)
    names = Set{Symbol}(dropped)
    for statement in BRM._rk_retained_program(rk).main.args
        Meta.isexpr(statement, :(=), 2) && statement.args[1] isa Symbol || continue
        reads = intersect(BRM._rk_source_symbols!(Set{Symbol}(), statement.args[2]), data)
        !isempty(reads) && issubset(reads, names) && push!(names, statement.args[1])
    end
    setdiff(names, keys(state.fitted.values))
end

# Data-free inputs `free` against a training replay's `replay` of the fit `rk`:
# the same values, except that a fit-role input and what is fitted from it
# alone are never bound (or bound absent), and a value RK preparation folds is
# bound frozen in place of the replay's graph statement. A resampled grouping's
# fit-role input holds the design's own values on both.
function check_inputs(free, replay, state, rk; resample_groups=())
    dropped = Set(input for input in state.fit_inputs
        if !(state.fit_twins[input] in resample_groups))
    unbound = absent_names(rk, state, dropped, Set{Symbol}(keys(replay)))
    for name in keys(free)
        if name in unbound
            @test absent(free[name])
        elseif haskey(replay, name)
            @test isequal(free[name], replay[name])
        else
            @test haskey(state.fitted.values, name)
        end
    end
    for name in keys(replay)
        name in dropped || @test haskey(free, name)
    end
end

function check_data_free(build, state, rk, design; resample_groups=(), want=:mu)
    free = RKBRMI(build(design), state; resample_groups)
    replay = reprocess(rk, design; resample_groups)
    @test free.fitted.state === state
    check_inputs(rk_bound_data(free), rk_bound_data(replay), state, rk; resample_groups)
    if isempty(resample_groups)
        @test BRM._rk_layout_coordinate_names(free) == state.coordinates
        u = point(replay)
        @test isequal(graph_value(free, want, u), graph_value(replay, want, u))
        hasproperty(design, :y) && @test density(free, u) == density(replay, u)
    end
    free
end

@stestset "optional priors resolve before data-free replay" begin
    # One prior block serves both a linear model and one with a Hilbert-space
    # Gaussian-process term. Replay must resolve it before preparing data,
    # just as the training constructor does (brm-use, "Optional prior addresses").
    priors = @brm begin
        optional(length_scale(:, hsgp(x))) ~ Uniform(0.5, 3.0)
        optional(sd(:, hsgp(x))) ~ Exponential(2)
        optional(effect(mu, x)) ~ Normal(0, 0.7)
        optional(effect(missing_predictor, :)) ~ Normal(0, 1)
        optional(sd(:, missing_block)) = 0.4
    end
    linear = @brm begin
        mu ~ 1 + x
        y .~ Normal.(mu, sigma)
        sigma ~ Exponential(1)
    end
    smooth = @brm begin
        mu ~ 1 + x + hsgp(x; k=5)
        y .~ Normal.(mu, sigma)
        sigma ~ Exponential(1)
    end
    for structure in (linear, smooth)
        build = merge(structure, priors)
        rk = RKBRMI(build(TRAIN))
        state = brm_fitted_state(rk)
        io = IOBuffer()
        serialize(io, state)
        state = deserialize(seekstart(io))
        design = rows(TRAIN, 3:9)
        free = check_data_free(build, state, rk, design)
        @test occursin("optional(", string(brm_source(free)))
        @test !occursin("optional(", string(parent(free)))
        @test brm_fitted_state(free).program == state.program
        replay = reprocess(rk, design)
        for u in (zeros(length(state.coordinates)), fill(0.3, length(state.coordinates)))
            @test isequal(graph_value(free, :mu, u), graph_value(replay, :mu, u))
            @test density(free, u) == density(replay, u)
        end
        next_design = rows(TRAIN, 7:10)
        next_free = reprocess(free, next_design)
        next_replay = reprocess(rk, next_design)
        @test isequal(graph_value(next_free, :mu, point(next_replay)),
            graph_value(next_replay, :mu, point(next_replay)))
        check_inputs(rk_design_binder(free)(next_design),
            rk_design_binder(rk)(next_design), state, rk)
        check_data_free(build, brm_fitted_state(free), rk, next_design)
        check_data_free(build, state, rk, without(design, :y))
    end
    # Required addresses still diagnose a missing term; the marker alone
    # authorizes dropping a prior (brm-use, "Optional prior addresses").
    required = merge(linear, @brm begin
        length_scale(:, hsgp(x)) ~ Uniform(0.5, 3.0)
    end)
    state = brm_fitted_state(RKBRMI(linear(TRAIN)))
    @test_throws "matches no `hsgp(x)` term" RKBRMI(required(TRAIN), state)
end

@stestset "saved component priors keep each call's training rows" begin
    train = (; x=[0.6, 0.2, 0.9], x2=[1.0, 1.1, 0.9], y=[-0.1, 0.3, 1.0])
    design = (; x=[-0.8, -0.2], x2=[-0.8, -1.2], y=[0.4, 0.5])
    # Both training means give valid scales. Both new means would be invalid.
    @test_throws "needs σ > 0" RKBRMI(FM.trends(design))
    panels(d) = (; records=[(; id=:a, x=d.x, x2=d.x2),
        (; id=:b, x=2 .* d.x[2:end], x2=d.x2[2:end])], y=d.y[1:2])
    @testset "$name" for (name, build, data, future) in (
            ("nested calls", FM.trends, train, design),
            ("ragged records", FM.readings, panels(train), panels(design)))
        fit = RKBRMI(build(data))
        io = IOBuffer()
        serialize(io, brm_fitted_state(fit))
        state = deserialize(seekstart(io))
        original = deepcopy(state.fits)
        # Validation must use each call's scale, even when both are positive.
        if build === FM.trends
            args = BRM._rk_replay_prior_arguments(state, state.fitted.values, ())
            @test args[(:mvnormal_scale, Symbol("left.inner.z"))] ≈ mean(train.x)
            @test args[(:mvnormal_scale, Symbol("right.z"))] ≈ mean(train.x2)
        end
        live = reprocess(fit, future)
        opened = RKBRMI(build(future), state)
        @test opened.model.layout.total == fit.model.layout.total
        @test BRM._rk_layout_coordinate_names(opened) == state.coordinates
        query(rk) = ReactiveKernelsPPL.prepare_query(rk.model, rk_bound_plan(rk), :sampler)
        expected, actual = query(live), query(opened)
        for u in (zeros(fit.model.layout.total), point(fit), -point(fit))
            @test isfinite(expected(u))
            @test actual(u) ≈ expected(u)
        end
        exported = brm_fitted_state(opened)
        @test exported.program == state.program
        @test exported.fitted.values == state.fitted.values
        @test exported.fits == state.fits == original
    end
end

@stestset "a prior-only input belongs to its record" begin
    member(id, x; w=[1.0, 2.0, 3.0]) = (; id, x, w, g=[1, 2, 1], y=[0.1, 0.3, -0.5])
    a, b = member(:a, [1.0, 2.0, 3.0]), member(:b, [3.0, 4.0, 5.0])
    rows(first, second) = (; control=0.0, records=[first, second])
    data = rows(a, b)
    build = FM.measured_records
    fit = RKBRMI(build(data))
    io = IOBuffer()
    serialize(io, brm_fitted_state(fit))
    state = deserialize(seekstart(io))
    score(rk, u) = ReactiveKernelsPPL.prepare_query(rk.model, rk_bound_plan(rk), :sampler)(u)
    origin = zeros(fit.model.layout.total)
    target = score(fit, origin)
    @test isfinite(target)
    @test score(RKBRMI(build(data), state), origin) ≈ target
    @test score(reprocess(fit, data), origin) ≈ target
    # At zero the likelihood is unchanged. Only the prior of one
    # offset moves, by the change in its squared mean divided by two.
    for (changed, delta) in ((rows(member(:a, a.x .+ 1), b), -2.5),
            (rows(a, member(:b, b.x .+ 1)), -4.5))
        @test score(RKBRMI(build(changed)), origin) - target ≈ delta
        @test_throws "prior input" reprocess(fit, changed)
        @test_throws "prior input" RKBRMI(build(changed), state)
    end
    # The predictor can still change, and the inputs follow the record keys.
    design = rows(member(:b, b.x; w=[7.0, 1.0, -2.0]), a)
    opened = RKBRMI(build(design), state)
    @test score(opened, point(fit)) ≈ score(reprocess(fit, design), point(fit))
    @test brm_fitted_state(opened).program == state.program
    # A missing input cannot be excused as a new generated quantity.
    filter!(!startswith("component prior input: "), state.program)
    @test_throws "component prior input" RKBRMI(build(data), state)
end

@stestset "a component checks prior inputs across calls and cached bindings" begin
    train = (; x=[1.0, 2.0, 3.0], y=[-0.1, 0.3, 1.0])
    changed = merge(train, (; x=train.x .+ 1))
    # The outer component passes v = 4x to the inner one. Its prior
    # mean changes from 8 to 12 when the data changes.
    for build in (FM.direct_mean, FM.outer_mean)
        fit = RKBRMI(build(train))
        state = brm_fitted_state(fit)
        @test BRM._rk_identity_statements(fit) != BRM._rk_identity_statements(RKBRMI(build(changed)))
        @test_throws "prior input" RKBRMI(build(changed), state)
        for rk in (fit, RKBRMI(build(train), state))
            @test_throws "prior input" reprocess(rk, changed)
            binder = rk_design_binder(rk)
            firstcall = binder(train)
            @test_throws "prior input" binder(changed)
            @test isequal(binder(train), firstcall)
        end
    end
end

@stestset "a warm design checks the original prior input after mutation" begin
    train = (; x=[1.0, 2.0, 3.0], y=[-0.1, 0.3, 1.0])
    for build in (FM.direct_mean, FM.checked_mean, FM.computed_mean)
        fit = RKBRMI(build(train))
        for rk in (fit, RKBRMI(build(train), brm_fitted_state(fit)))
            design = deepcopy(train)
            binder = rk_design_binder(rk)
            expected = deepcopy(binder(design))
            design.x[1] += 1
            @test_throws "input" reprocess(rk, design)
            @test_throws "input" binder(design)
            design.x[1] -= 1
            @test isequal(binder(design), expected)
        end
    end
end

@stestset "an older program can omit a whole generated component" begin
    model = FM.unused_mean((; x=[1.0, 2.0, 3.0], y=[-0.1, 0.3, 1.0]))
    state = brm_fitted_state(RKBRMI(model))
    missing = filter(!startswith("component prior input: "), state.program)
    @test length(missing) + 1 == length(state.program)
    @test_throws "prior input" RKBRMI(model, BRM._rk_with_fitted_program(state, missing))
    earlier = filter(line -> !occursin("val_component", line), missing)
    @test length(earlier) + 2 == length(missing)
    restored = RKBRMI(model, BRM._rk_with_fitted_program(state, earlier))
    @test brm_fitted_state(restored).program == state.program
end

@stestset "a scalar record field used by a prior keeps its fitted value" begin
    row(id, scale, offset) = (; id, calibrated=id !== :b, scale, offset)
    design(a, b, c; offset=0.0) = (; y=zeros(3),
        records=[row(:c, c, offset), row(:b, b, 0.0), row(:a, a, 0.0)])
    train = design(2.0, 3.0, 4.0)
    changed = design(2.0, 3.0, 5.0)
    build = FM.calibrated_records
    fit = RKBRMI(build(train))
    io = IOBuffer()
    serialize(io, brm_fitted_state(fit))
    state = deserialize(seekstart(io))
    score(rk) = ReactiveKernelsPPL.prepare_query(rk.model, rk_bound_plan(rk), :sampler)(
        zeros(rk.model.layout.total))
    # Only c's Normal scale changes at zero. A new fit takes that scale.
    target = score(fit)
    @test score(reprocess(fit, changed; freeze_constants=false)) - target ≈ log(4 / 5)
    @test_throws "prior input" RKBRMI(build(changed), state)
    # The uncalibrated b ignores scale. The offset is a design input for c.
    good = design(2, 7, 4; offset=1.0)
    reverse!(good.records)
    opened = RKBRMI(build(good), state)
    @test score(opened) - target ≈ -0.5
    @test brm_fitted_state(opened).program == state.program
    for rk in (fit, opened)
        @test score(reprocess(rk, good)) ≈ score(opened)
        @test_throws "prior input" reprocess(rk, changed)
        binder = rk_design_binder(rk)
        firstcall = deepcopy(binder(train))
        @test_throws "prior input" binder(changed)
        @test isequal(binder(train), firstcall)
    end
    filter!(!startswith("component prior input: "), state.program)
    @test_throws "prior input" RKBRMI(build(train), state)
end

@stestset "a prior outside the plate reads one returned record field" begin
    row(id, center, offset) = (; id, center, offset)
    data(c, d) = (; records=[row(:a, 0.0, 0.0), row(:b, c, d)], y=zeros(2))
    train, changed, design = data(0.0, 0.0), data(1.0, 0.0), data(0.0, 2.0)
    build = FM.returned_readings
    fit = RKBRMI(build(train))
    state = brm_fitted_state(fit)
    score(rk) = ReactiveKernelsPPL.prepare_query(rk.model, rk_bound_plan(rk), :sampler)(
        zeros(rk.model.layout.total))
    base = score(fit)
    @test score(RKBRMI(build(changed))) - base ≈ -0.5
    @test score(RKBRMI(build(design), state)) - base ≈ -2.0
    @test_throws "prior input" RKBRMI(build(changed), state)
    @test_throws "prior input" reprocess(fit, changed)
    binder = rk_design_binder(fit)
    good = deepcopy(binder(design))
    @test_throws "prior input" binder(changed)
    @test isequal(binder(design), good)

    # The plate supplies both fields even when the file lacks the unused
    # flattened outputs. Its inputs still have to match.
    kept = filter(line -> !occursin(" = flatten_cells(", line), state.program)
    @test length(kept) < length(state.program)
    earlier = BRM._rk_with_fitted_program(state, kept)
    @test score(RKBRMI(build(design), earlier)) - base ≈ -2.0
    missing = filter(!startswith("component prior input: "), kept)
    @test length(missing) + 2 == length(kept)
    unverifiable = BRM._rk_with_fitted_program(state, missing)
    @test_throws "prior input" RKBRMI(build(train), unverifiable)
    @test_throws "prior input" RKBRMI(build(changed), unverifiable)
end

@stestset "data-free replay preserves scalar prior inputs" begin
    build = brm(quote
        sigma ~ Exponential(prior_scale)
        mu ~ 1 + x
        y .~ Normal.(mu, sigma)
    end; mod=FM)
    train = (; x=[-2.0, 1.0, 4.0], y=[0.2, 0.7, -0.1], prior_scale=1.7)
    design = (; x=[2.0, 5.0], y=[0.3, -0.4])
    rk = RKBRMI(build(train))
    state = brm_fitted_state(rk)
    free = check_data_free(build, state, rk, design)
    @test state.scalars == Dict(:prior_scale => train.prior_scale)
    # Supplied values cannot change a fitted prior, including on a later replay.
    conflicting = merge(design, (; prior_scale=9.0))
    for fitted in (rk, free)
        @test_throws "changes the fitted RK program" reprocess(fitted, conflicting)
    end
    @test_throws "changes the fitted RK program" RKBRMI(build(conflicting), state)
    fresh = reprocess(rk, conflicting; freeze_constants=false)
    @test density(fresh, point(fresh)) == density(RKBRMI(build(conflicting)), point(fresh))
    io = IOBuffer()
    serialize(io, state)
    check_data_free(build, deserialize(seekstart(io)), rk, design)
    check_data_free(build, brm_fitted_state(free), rk, design)
    prediction = check_data_free(build, state, rk, (; x=design.x))
    check_data_free(build, brm_fitted_state(prediction), rk, design)
end

@stestset "a block prior's data scalar is an input of the regression program" begin
    # Snag `rk-sd-prior-data-fecc0c41`. A random-effect block reads its prior's
    # inputs by name. It takes the replay contract of
    # `sigma ~ Exponential(prior_scale)` above: a bound input, omitted or equal
    # on a replay, and refused when changed (user principle `0ikeidi`).
    build = brm(quote
        sigma ~ Exponential(1)
        mu ~ 1 + x + (1 + x | p | subject)
        sd(:, p) ~ Exponential(prior_sd_scale)
        y .~ Normal.(mu, sigma)
    end; mod=FM)
    train = (; subject=[1, 1, 2, 2], x=[-2.0, 1.0, 4.0, 2.5], y=[0.2, 0.7, -0.1, 0.4],
        prior_sd_scale=1.7)
    design = (; subject=[1, 2], x=[2.0, 5.0], y=[0.3, -0.4])
    rk = RKBRMI(build(train))
    @test rk_bound_data(rk).prior_sd_scale == 1.7
    @test !(:(prior_sd_scale = 1.7) in BRM._rk_emit_ast(rk.plan).main.args)
    state = brm_fitted_state(rk)
    @test state.scalars == Dict(:prior_sd_scale => train.prior_sd_scale)
    free = check_data_free(build, state, rk, design)
    check_data_free(build, state, rk, (; subject=design.subject, x=design.x))
    # Replay and fit-time omission both retain the scalar prior input.
    joint = @brm merge(train, (; z=[0.1, 0.3, -0.2, 0.5])) begin
        sigma ~ Exponential(1)
        mu ~ 1 + x + (1 + x | p | subject)
        eta ~ 1 + (1 | p | subject)
        sd(:, p) ~ Exponential(prior_sd_scale)
        y .~ Normal.(mu, sigma)
        z .~ Normal.(eta, sigma)
    end
    @test rk_bound_data(reprocess(RKBRMI(joint), train)).prior_sd_scale == 1.7
    predictive = RKBRMI(build((; subject=train.subject, x=train.x,
        prior_sd_scale=train.prior_sd_scale)))
    # With nothing observed, the program is the same model, every site of it
    # a generated quantity, and it reads the input as the fit does.
    @test rk_bound_data(predictive).prior_sd_scale == 1.7
    conflicting = merge(design, (; prior_sd_scale=9.0))
    for fitted in (rk, free)
        @test_throws "changes the fitted RK program" reprocess(fitted, conflicting)
    end
    @test_throws "changes the fitted RK program" RKBRMI(build(conflicting), state)
    fresh = reprocess(rk, conflicting; freeze_constants=false)
    @test density(fresh, point(fresh)) == density(RKBRMI(build(conflicting)), point(fresh))
    # The same value held by the design is the same program.
    equal = reprocess(rk, merge(design, (; prior_sd_scale=train.prior_sd_scale)))
    @test density(equal, point(equal)) == density(reprocess(rk, design), point(equal))
    binder = rk_design_binder(rk)
    for held in (design, merge(design, (; x=[1.0, 3.0])))
        inputs = binder(held)
        @test inputs.prior_sd_scale == 1.7
        @test Set(keys(inputs)) == Set(keys(rk_bound_data(reprocess(rk, held))))
    end
    @test !occursin("replayed in full", sprint(show, binder))

    # The default start reads the bound input: the median of the scale.
    model = brm_nlme_model(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    u = first(BRM._brm_nlme_prior_median_point(model))
    values = BRM._rk_constrained_values(rk, u)
    @test BRM._brm_rk_declaration_value(values, Symbol("b_p_subject.tau")) ≈
        fill(1.7log(2), 2)
end

@stestset "a term prior reading a data scalar is the model with its number" begin
    # The twin states the number; the literal forms have their own parity tests.
    data = (; x=[-2.0, 1.0, 4.0, 2.5, 0.3, -1.0], w=[0.1, 0.5, 0.3, 0.9, 0.2, 0.8],
        t=collect(1.0:6.0), y=[0.2, 0.7, -0.1, 0.4, 0.3, 0.1],
        subject=[1, 1, 2, 2, 3, 3], scale=1.7, rates=[1.7, 2.0, 0.5])
    area_data = (; area=[1, 2, 3, 1, 2, 3], y=data.y, from=[1, 2], to=[2, 3], half=0.5, low=0.2)
    panel_data = (; year=[1, 2, 3, 1, 2, 3], kreis=[1, 1, 1, 2, 2, 2], y=data.y,
        C=[1.0 0.0; 0.0 1.0], scale=1.7)
    field_data = (; east=[0.1, 0.9, 0.7, 0.3], north=[0.2, 0.4, 0.8, 0.5],
        time=[0.0, 0.3, 0.3, 1.7], y=[0.4, -0.3, 0.2, 0.1],
        xy=[0.0 0.0; 1 0; 1 1; 0 1; 0.5 0.5], triangles=[1 2 5; 2 3 5; 3 4 5; 4 1 5],
        scale=1.7, rates=[1.7, 2.0, 0.5])
    field_scale = @brm(field_data, begin
        field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
        sd(field, gmrf((east, north), time)) ~ Exponential(1.7)
        y .~ Normal.(field, 0.2)
    end)
    twins = (
        "gmrf scale" => (@brm(field_data, begin
            field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
            sd(field, gmrf((east, north), time)) ~ Exponential(scale)
            y .~ Normal.(field, 0.2)
        end), field_scale),
        "gmrf scale from a vector element" => (@brm(field_data, begin
            field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
            sd(field, gmrf((east, north), time)) ~ Exponential(rates[1])
            y .~ Normal.(field, 0.2)
        end), field_scale),
        "gmrf scale from an assignment" => (@brm(field_data, begin
            rate = 1.7
            field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
            sd(field, gmrf((east, north), time)) ~ Exponential(rate)
            y .~ Normal.(field, 0.2)
        end), field_scale),
        "gmrf scale from a constant" => (@brm(field_data, begin
            rate = constant(scale)
            field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
            sd(field, gmrf((east, north), time)) ~ Exponential(rate)
            y .~ Normal.(field, 0.2)
        end), field_scale),
        "gmrf lengths" => (@brm(field_data, begin
            field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
            length_scale(field, gmrf((east, north), time), space) ~ LogNormal(scale, 0.8)
            length_scale(field, gmrf((east, north), time), time) ~ LogNormal(0.7, scale)
            y .~ Normal.(field, 0.2)
        end), @brm(field_data, begin
            field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
            length_scale(field, gmrf((east, north), time), space) ~ LogNormal(1.7, 0.8)
            length_scale(field, gmrf((east, north), time), time) ~ LogNormal(0.7, 1.7)
            y .~ Normal.(field, 0.2)
        end)),
        "gp scale" => (@brm(data, begin
            sigma ~ Exponential(1)
            mu ~ 0 + gp(x, w; jitter=.03)
            sd(:, gp(x, w)) ~ Exponential(scale)
            y .~ Normal.(mu, sigma)
        end), @brm(data, begin
            sigma ~ Exponential(1)
            mu ~ 0 + gp(x, w; jitter=.03)
            sd(:, gp(x, w)) ~ Exponential(1.7)
            y .~ Normal.(mu, sigma)
        end)),
        "dar scale" => (@brm(data, begin
            sigma ~ Exponential(1)
            mu ~ 1 + x + dar(t)
            sd(mu, dar(t)) ~ Normal(0, scale)
            y .~ Normal.(mu, sigma)
        end), @brm(data, begin
            sigma ~ Exponential(1)
            mu ~ 1 + x + dar(t)
            sd(mu, dar(t)) ~ Normal(0, 1.7)
            y .~ Normal.(mu, sigma)
        end)),
        "car scale and mixing share" => (@brm(area_data, begin
            mu ~ 1 + car(area; edges=(from, to), type=:bym2)
            sd(mu, car(area)) ~ Normal(0, half)
            mixing(mu, car(area)) ~ Uniform(low, 0.9)
            y .~ Normal.(mu, 1.0)
        end), @brm(area_data, begin
            mu ~ 1 + car(area; edges=(from, to), type=:bym2)
            sd(mu, car(area)) ~ Normal(0, 0.5)
            mixing(mu, car(area)) ~ Uniform(0.2, 0.9)
            y .~ Normal.(mu, 1.0)
        end)),
        "cdar scale and persistence" => (@brm(panel_data, begin
            sigma ~ Exponential(1)
            mu ~ 1 + cdar(year; by=kreis, cor=C)
            sd(mu, cdar(year)) ~ Exponential(scale)
            ar(mu, cdar(year)) ~ Beta(scale, 2.0)
            y .~ Normal.(mu, sigma)
        end), @brm(panel_data, begin
            sigma ~ Exponential(1)
            mu ~ 1 + cdar(year; by=kreis, cor=C)
            sd(mu, cdar(year)) ~ Exponential(1.7)
            ar(mu, cdar(year)) ~ Beta(1.7, 2.0)
            y .~ Normal.(mu, sigma)
        end)),
        "R2D2 reference scale" => (@brm(data, begin
            sigma ~ Exponential(1)
            mu ~ 1 + x + (1 | p | subject)
            sd(:, p) ~ r2d2(mean_R2=0.5, prec_R2=2, concentration=1, reference_scale=scale)
            y .~ Normal.(mu, sigma)
        end), @brm(data, begin
            sigma ~ Exponential(1)
            mu ~ 1 + x + (1 | p | subject)
            sd(:, p) ~ r2d2(mean_R2=0.5, prec_R2=2, concentration=1, reference_scale=1.7)
            y .~ Normal.(mu, sigma)
        end)),
        "block scale from a vector element" => (@brm(data, begin
            sigma ~ Exponential(1)
            mu ~ 1 + x + (1 | p | subject)
            sd(:, p) ~ Exponential(rates[1])
            y .~ Normal.(mu, sigma)
        end), @brm(data, begin
            sigma ~ Exponential(1)
            mu ~ 1 + x + (1 | p | subject)
            sd(:, p) ~ Exponential(1.7)
            y .~ Normal.(mu, sigma)
        end)),
        "block scale from a vector reduction" => (@brm(data, begin
            sigma ~ Exponential(1)
            mu ~ 1 + x + (1 | p | subject)
            sd(:, p) ~ Exponential(maximum(rates) - 0.3)
            y .~ Normal.(mu, sigma)
        end), @brm(data, begin
            sigma ~ Exponential(1)
            mu ~ 1 + x + (1 | p | subject)
            sd(:, p) ~ Exponential(1.7)
            y .~ Normal.(mu, sigma)
        end)))
    for (label, (read, stated)) in twins
        @testset "$label" begin
            a, b = RKBRMI(read), RKBRMI(stated)
            @test BRM._rk_layout_coordinate_names(a) == BRM._rk_layout_coordinate_names(b)
            # A scalar it reads is an input of the program. A vector it reduces is
            # that number, and binds nothing.
            @test !(:rates in keys(BRM._rk_source_data_columns(a.plan, BRM._rk_emit_ast(a.plan))))
            for u in (point(a), zeros(a.model.layout.total))
                @test density(a, u) ≈ density(b, u) rtol=1e-13
            end
        end
    end
    # Only numbers: anything else is refused in terms of the model.
    labels = merge(data, (; rates=["a", "b", "c"]))
    @test_throws "reads data field `rates`" RKBRMI(@brm(labels, begin
        sigma ~ Exponential(1)
        mu ~ 1 + x + (1 | p | subject)
        sd(:, p) ~ Exponential(length(rates))
        y .~ Normal.(mu, sigma)
    end))
end

@stestset "only a scalar the program reads by name gets a definition" begin
    data = (; x=[-2.0, 1.0, 4.0], y=[0.2, 0.7, -0.1], unused=5.0, scale=1.7)
    # A population prior folds its argument, and no statement reads the name.
    folded = @brm data begin
        sigma ~ Exponential(scale)
        mu ~ 1 + x
        effect(mu, x) ~ Normal(0, scale)
        y .~ Normal.(mu, sigma)
    end
    main = BRM._rk_emit_ast(BRM._brm_rk_plan(folded)).main
    @test !any(s -> Meta.isexpr(s, :(=)) && first(s.args) in (:scale, :unused), main.args)

    # Call heads, keyword names and declaration targets are not value reads, so
    # a data scalar named like a callee cannot shadow it.
    @test BRM._rk_value_reads!(Set{Symbol}(), :(b ~ f(g, s; k=v))) == Set([:g, :s, :v])
    @test BRM._rk_value_reads!(Set{Symbol}(), :(a = Normal.(m, t))) == Set([:m, :t])
    @test BRM._rk_value_reads!(Set{Symbol}(), :(z[1:n] .~ Normal.(0, s))) == Set([:s])

    # A definition's free reads: not its parameters, locals or sampled names.
    definition = :(block(a, b) = begin
        s ~ Exponential(rate)
        t = a + other
        x[1:b] ~ Normal(s, t)
        return x
    end)
    @test BRM._rk_free_reads!(Set{Symbol}(), definition) == Set([:rate, :other])
    @test BRM._rk_free_reads!(Set{Symbol}(), :(block(a; k=1) = begin
        s ~ Exponential(rate * k)
        return s + a
    end)) == Set([:rate])
    # An ordinary function has no caller scope to read a name from.
    @test isempty(BRM._rk_free_reads!(Set{Symbol}(), :(function helper(a)
        return a + rate
    end)))
    # A block's local is no read of the data field that shares its name.
    field_data = (; east=[0.1, 0.9, 0.7, 0.3], north=[0.2, 0.4, 0.8, 0.5],
        time=[0.0, 0.3, 0.3, 1.7], y=[0.4, -0.3, 0.2, 0.1],
        xy=[0.0 0.0; 1 0; 1 1; 0 1; 0.5 0.5], triangles=[1 2 5; 2 3 5; 3 4 5; 4 1 5],
        sigma=1.7)
    local_named = @brm field_data begin
        field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
        y .~ Normal.(field, 0.2)
    end
    emitted = BRM._rk_emit_ast(BRM._brm_rk_plan(local_named))
    @test any(d -> :sigma in BRM._rk_source_outputs!(Set{Symbol}(),
        BRM._rk_definition_parts(d).statements), emitted.defs)
    @test !any(s -> Meta.isexpr(s, :(=)) && first(s.args) === :sigma, emitted.main.args)
end

@stestset "a gmrf prior's data scalar replays as a block prior's does" begin
    build = @brm begin
        field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
        sd(field, gmrf((east, north), time)) ~ Exponential(scale)
        y .~ Normal.(field, 0.2)
    end
    train = (; east=[0.1, 0.9, 0.7, 0.3], north=[0.2, 0.4, 0.8, 0.5],
        time=[0.0, 0.3, 0.3, 1.7], y=[0.4, -0.3, 0.2, 0.1],
        xy=[0.0 0.0; 1 0; 1 1; 0 1; 0.5 0.5], triangles=[1 2 5; 2 3 5; 3 4 5; 4 1 5],
        scale=1.7)
    omitted = (; (k => v for (k, v) in pairs(train) if k !== :scale)...)
    changed = merge(train, (; scale=9.0))
    rk = RKBRMI(build(train))
    u = point(rk)
    @test rk_bound_data(rk).scale == 1.7
    # A design may repeat the value or omit it.
    @test density(reprocess(rk, train), u) == density(rk, u)
    @test density(reprocess(rk, omitted), u) == density(rk, u)
    state = brm_fitted_state(rk)
    @test density(RKBRMI(build(omitted), state), u) == density(rk, u)
    binder = rk_design_binder(rk)
    @test isequal(binder(omitted), binder(train))
    # A design cannot change the prior, on any replay route.
    @test_throws "changes the fitted RK program" reprocess(rk, changed)
    @test_throws "changes the fitted RK program" RKBRMI(build(changed), state)
    @test_throws "changes the fitted RK program" binder(changed)
    # Positive control: the rebuild does read the new value.
    rebuilt = reprocess(rk, changed; freeze_constants=false)
    @test density(rebuilt, u) ≈ density(RKBRMI(build(changed)), u) rtol=1e-13
    @test density(rebuilt, u) != density(rk, u)
end

@stestset "data-free replay preserves scalar inputs of graph constants" begin
    # Runtime source builders and macro builders must freeze the same values.
    source = quote
        anchor_fit = constant(anchor)
        offset = abs(anchor_fit)
        shifted = x .- offset
        sigma ~ Exponential(1)
        mu ~ 1 + shifted
        y .~ Normal.(mu, sigma)
    end
    macro_build = @brm begin
        anchor_fit = constant(anchor)
        offset = abs(anchor_fit)
        shifted = x .- offset
        sigma ~ Exponential(1)
        mu ~ 1 + shifted
        y .~ Normal.(mu, sigma)
    end
    train = (; x=[-2.0, 1.0, 4.0], y=[0.2, 0.7, -0.1], anchor=-0.8)
    design = (; x=[2.0, 5.0], y=[0.3, -0.4])
    for build in (brm(source; mod=FM), macro_build)
        rk = RKBRMI(build(train))
        state = brm_fitted_state(rk)
        free = check_data_free(build, state, rk, design)
        @test graph_value(free, :shifted, point(free)) == design.x .- abs(train.anchor)
        conflicting = merge(design, (; anchor=9.0))
        @test isequal(rk_bound_data(RKBRMI(build(conflicting), state)), rk_bound_data(free))
        check_data_free(build, brm_fitted_state(free), rk, design)
        binder = rk_design_binder(free)
        trained = rk_design_binder(rk)
        for next in (design, (; x=[7.0], y=[0.6]), conflicting)
            check_inputs(binder(next), trained(next), state, rk)
        end
    end
end

# Each omitted field shares its name with a value this module binds: a function
# of Distributions, one of Base, and a number.
module ScopedFieldModels
using BayesianRegressionModels, Distributions, Statistics
const anchor = 3.0
end

@stestset "an omitted constant input is the fit's data field, not a value in scope" begin
    source(expression) = quote
        shift = constant($expression)
        shifted = x .- shift
        sigma ~ Exponential(1)
        mu ~ 1 + shifted
        y .~ Normal.(mu, sigma)
    end
    train = (; x=[-2.0, 1.0, 4.0], y=[0.2, 0.7, -0.1])
    design = (; x=[2.0, 5.0], y=[0.3, -0.4])
    later = (; x=[7.0], y=[0.6])
    for (clash, renamed, value, shift) in (
            (:scale, :scale_field, 1.7, 1.7),
            (:anchor, :anchor_field, -0.8, -0.8),
            (:(mean(time)), :(mean(time_field)), [0.5, 1.0, 4.5], 2.0))
        field = clash isa Symbol ? clash : last(clash.args)
        other = renamed isa Symbol ? renamed : last(renamed.args)
        plain = RKBRMI(brm(source(renamed); mod=ScopedFieldModels)(
            merge(train, NamedTuple{(other,)}((value,)))))
        macro_build = Core.eval(ScopedFieldModels, :(@brm $(source(clash))))
        for build in (brm(source(clash); mod=ScopedFieldModels), macro_build)
            rk = RKBRMI(build(merge(train, NamedTuple{(field,)}((value,)))))
            state = brm_fitted_state(rk)
            free = check_data_free(build, state, rk, design)
            u = point(free)
            @test graph_value(free, :shifted, u) == design.x .- shift
            @test density(free, u) == density(reprocess(plain, design), u)
            # Again from the reopened fit, its own export and its binder.
            check_data_free(build, brm_fitted_state(free), rk, design)
            again = reprocess(free, later)
            @test graph_value(again, :shifted, u) == later.x .- shift
            @test density(again, u) == density(reprocess(plain, later), u)
            check_inputs(rk_design_binder(free)(later), rk_design_binder(rk)(later), state, rk)
        end
    end
    # A name the fit did not read as data keeps the scope's value.
    build = brm(source(:(anchor * pi)); mod=ScopedFieldModels)
    rk = RKBRMI(build(train))
    free = check_data_free(build, brm_fitted_state(rk), rk, design)
    @test graph_value(free, :shifted, point(free)) == design.x .- 3pi
end

# A state as an earlier BRM wrote it, where each scalar a constant reads is a
# number in the program and the constant no fitted value. `lines` maps the
# statements this BRM writes to the ones it wrote then.
function literal_constants(state, lines, inputs)
    @assert all(line -> line in state.program, first.(lines))
    program = replace(state.program, lines...)
    values = NamedTuple(name => value for (name, value) in pairs(state.fitted.values)
        if !issubset(state.fitted_reads[name], inputs))
    kept = NamedTuple(name => value for (name, value) in pairs(state.fitted.inputs)
        if !(name in inputs))
    reads = Dict(name => setdiff(state.fitted_reads[name], inputs) for name in keys(values))
    twins = filter(twin -> !(first(twin) in inputs), state.fit_twins)
    BRM.BRMFittedState(state.format, typeof(state.fitted)(values, kept),
        setdiff(state.fit_inputs, inputs), reads, twins, state.fits, state.constants,
        state.scalars, state.declaration, program, state.coordinates, state.columns,
        state.responses, state.held_out)
end

@stestset "a scalar a constant reads is data, not part of the program" begin
    build = brm(quote
        shift = constant(scale)
        level = constant(mean(reference) + scale)
        shifted = x .- shift .* level
        sigma ~ Exponential(1)
        mu ~ 1 + shifted
        y .~ Normal.(mu, sigma)
    end; mod=ScopedFieldModels)
    train = (; x=[-2.0, 1.0, 4.0], y=[0.2, 0.7, -0.1], reference=[0.5, 1.5], scale=2.0)
    design = (; x=[2.0, 5.0], y=[0.3, -0.4])
    rk = RKBRMI(build(train))
    other = RKBRMI(build(merge(train, (; scale=5.0))))
    state = brm_fitted_state(rk)
    # One program for both fits, though their checkpoints stay apart.
    @test state.program == brm_fitted_state(other).program
    @test !any(line -> occursin("2.0", line), state.program)
    @test BRM._brm_svi_source_id(rk) != BRM._brm_svi_source_id(other)
    free = check_data_free(build, state, rk, design)
    @test graph_value(free, :shifted, point(free)) == design.x .- 2.0 * 3.0

    # A saved fit of the earlier spelling opens as the same model, and its
    # identities are the ones computed then.
    literal = BRM._rk_constant_literals(BRM._rk_retained_program(rk), rk.plan)
    statements(program) = [BRM._rk_statement_text(s) for s in program.main.args
        if !(s isa LineNumberNode)]
    now, then = statements(BRM._rk_retained_program(rk)), statements(literal)
    changed = findall(now .!= then)
    @test length(changed) == 2
    @test endswith(then[changed[1]], "(2.0)")
    @test endswith(then[changed[2]], "(reference_fit, 2.0)")
    older = literal_constants(state, [now[i] => then[i] for i in changed], [:scale_fit])
    @test older.program != state.program
    reopened = RKBRMI(build(design), older)
    u = point(reopened)
    @test reopened.fitted.state.program == state.program
    @test graph_value(reopened, :shifted, u) == graph_value(free, :shifted, u)
    @test density(reopened, u) == density(free, u)
    @test issubset(then, BRM._rk_identity_statements(rk))
    @test !haskey(BRM._rk_identity_data(rk), :scale_fit)
    # The next replays, its export and its binder follow the fit too.
    later = (; x=[7.0], y=[0.6])
    for fit in (reopened, RKBRMI(build(design), brm_fitted_state(reopened)))
        @test density(reprocess(fit, later), u) == density(reprocess(rk, later), u)
        bound, replay = rk_design_binder(fit)(later), rk_bound_data(reprocess(fit, later))
        @test all(name -> isequal(bound[name], replay[name]), keys(bound))
    end
    # A state of another model is still refused.
    @test_throws "another model" RKBRMI(brm(quote
        shift = constant(scale + 1)
        sigma ~ Exponential(1)
        mu ~ 1 + x
        y .~ Normal.(mu, sigma)
    end; mod=ScopedFieldModels)(design), older)
end

@stestset "older smooth terms and literal scalar constants replay together" begin
    build = @brm begin
        shift = constant(scale)
        level = constant(mean(reference) + scale)
        shifted = z .- shift .* level
        mu ~ 1 + shifted + hsgp(x; k=4)
        y .~ Normal.(mu, 1)
    end
    train = merge(TRAIN, (; scale=2.0, reference=[0.5, 1.5]))
    design = rows(TRAIN, 3:12)
    fit = RKBRMI(build(train))
    current = brm_fitted_state(fit)
    # Before 0.2.441 the smooth used three fitted values. Both constants
    # read a literal, so only the one also reading a column was frozen.
    smooth = BRM._rk_with_legacy_smooth(() -> brm_fitted_state(RKBRMI(build(train))))
    lines = [line => replace(line, "scale_fit[1]" => "2.0") for line in smooth.program
        if occursin("scale_fit[1]", line)]
    @test length(lines) == 2
    old = literal_constants(smooth, lines, [:scale_fit])
    @test BRM._rk_older_smooth_program(old.program)
    @test !haskey(old.fitted.values, :shift) && old.fitted.values.level == 3.0
    @test !haskey(old.fitted.inputs, :scale_fit)

    free = RKBRMI(build(design), old)
    @test free.fitted.state.program == current.program
    @test free.fitted.state.fitted_reads[:level] == [:reference_fit]
    @test !haskey(free.fitted.state.fit_twins, :scale_fit)
    u = point(fit)
    @test graph_value(free, :shifted, u) == design.z .- 6.0
    @test density(free, u) == density(reprocess(fit, design), u)
    again = brm_fitted_state(free)
    @test isequal(again.fitted.values, current.fitted.values)
    @test again.fitted.inputs == current.fitted.inputs
    @test again.fitted_reads == current.fitted_reads
    later = merge(rows(TRAIN, 8:16), (; scale=9.0))
    @test density(RKBRMI(build(later), again), u) == density(reprocess(fit, later), u)
    bound, replay = rk_design_binder(free)(later), rk_bound_data(reprocess(free, later))
    @test all(name -> isequal(bound[name], replay[name]), keys(bound))

    # With a scalar read in the stored program, its frozen value is required.
    @test_throws "fitted values do not convert" RKBRMI(build(design),
        BRM._rk_with_fitted_program(old, smooth.program))
    # The mixed constant still requires the training column's input record.
    incomplete = typeof(old.fitted)(old.fitted.values, without(old.fitted.inputs, :reference_fit))
    damaged = BRM.BRMFittedState((name === :fitted ? incomplete : getfield(old, name)
        for name in fieldnames(BRM.BRMFittedState))...)
    @test_throws "fit-role inputs do not convert" RKBRMI(build(design), damaged)
end

@stestset "a fitted transform may read a constant of a scalar" begin
    # `z_fit = x_fit .* scale` mixed the training column with a number the
    # program held, so an earlier BRM could not export such a fit.
    train = (; x=[-2.0, 1.0, 4.0], y=[0.2, 0.7, -0.1], size=2.0)
    design = (; x=[2.0, 5.0], y=[0.3, -0.4])
    for term in (:(center(z)), :(standardize(z)), :(center(z) + center(x)))
        build = brm(quote
            scale = constant(size)
            z = x .* scale
            sigma ~ Exponential(1)
            mu ~ 1 + $term
            y .~ Normal.(mu, sigma)
        end; mod=ScopedFieldModels)
        rk = RKBRMI(build(train))
        check_data_free(build, brm_fitted_state(rk), rk, design)
    end
end

@stestset "a wide model's identities hash its data in the order the fit wrote them" begin
    # A binding lists its columns in the order of the `Dict` that holds them, and
    # that order follows how the `Dict` grew. With the two inputs only its
    # constants read, the twenty columns here are bound in another order, so the
    # identities hash the data the program with each number written binds:
    # the data, and the order, of the program an earlier BRM wrote.
    body(c, d) = quote
        c = constant($c); d = constant($d)
        s1 = (x .- c) ./ d; s2 = x2 .* d; s3 = x3 .- c; s4 = abs.(x4) .+ d
        sigma ~ Exponential(1); tau ~ Exponential(1)
        mu ~ 1 + s1 + s2 + s3 + s4 + standardize(x5) + (1 + s1 | g) + (1 | h)
        y .~ Normal.(mu, sigma)
    end
    train = (; x=[2.0, 3.0, 4.0, 5.5], y=[1.0, 0.0, 2.0, 0.5], g=[1, 2, 1, 2], h=[1, 1, 2, 2],
        x2=[1.0, 0.5, 2.0, 1.5], x3=[0.1, 0.2, 0.4, 0.3], x4=[-1.0, 1.0, 2.0, 0.0],
        x5=[3.0, 1.0, 2.0, 5.0], scale=2.0, other=4.0)
    rk = RKBRMI(brm(body(:(scale / other), :other); mod=ScopedFieldModels)(train))
    written = RKBRMI(brm(body(0.5, 4.0); mod=ScopedFieldModels)(train))
    data, expected = BRM._rk_identity_data(rk), rk_bound_data(written)
    @test length(data) == 20
    @test collect(keys(data)) == collect(keys(expected))
    @test all(name -> isequal(data[name], expected[name]), keys(expected))
    @test BRM._brm_rk_binding_parts(rk).data == BRM._brm_rk_binding_parts(written).data
end

module MemberConstantModels
using BayesianRegressionModels, Distributions
@brm function offset(entry)
    c = constant(entry.scale)
    z = entry.x .- c
    b ~ Normal(0, 1)
    return sum(z) * b
end
# The member's prior reads the number its constant reads.
@brm function prior_offset(entry)
    c = constant(entry.scale)
    z = entry.x .- c
    b ~ Normal(log(entry.scale), 1)
    return sum(z) * b
end
end

@stestset "members whose constants read different numbers share one program" begin
    # Each member's constant reads its own record's number. The numbers are
    # then data of one program; an earlier BRM gave the members different
    # programs and refused the collection.
    build = brm(quote
        for entry in records
            blocks[entry.id] ~ offset(entry)
        end
        y .~ Normal.(blocks, 1)
    end; mod=MemberConstantModels)
    records(a, b; u=[1.0, 2.0]) = (; y=[0.1, 0.2],
        records=[(id=:a, scale=a, x=u), (id=:b, scale=b, x=[0.5, 1.0])])
    rk = RKBRMI(build(records(1.0, 4.0)))
    other = RKBRMI(build(records(2.0, 5.0)))
    # Their numbers are fitted values, as a centering mean is: the checkpoints
    # of the two fits stay apart, while their SVI source, which hashes the
    # program alone, is one.
    @test brm_fitted_state(rk).program == brm_fitted_state(other).program
    @test BRM._brm_rk_binding_identity(rk, "t") != BRM._brm_rk_binding_identity(other, "t")
    @test BRM._brm_svi_source_id(rk) == BRM._brm_svi_source_id(other)
    design = records(1.0, 4.0; u=[3.0, 1.0])
    free = check_data_free(build, brm_fitted_state(rk), rk, design; want=:blocks)
    check_data_free(build, brm_fitted_state(free), rk, design; want=:blocks)
    # Equal numbers keep the program BRM wrote before, with the number in it.
    same = RKBRMI(build(records(2.0, 2.0)))
    @test brm_fitted_state(same).program != brm_fitted_state(rk).program
    @test any(line -> occursin("2.0", line), brm_fitted_state(same).program)
    @test !any(line -> occursin("4.0", line), brm_fitted_state(rk).program)
    # When the member's prior reads the number as well, it is also a prior
    # input of its record, which a replay checks (0.3.66). The members still
    # share one program; the two fits' states differ only in those inputs.
    priors = brm(quote
        for entry in records
            blocks[entry.id] ~ prior_offset(entry)
        end
        y .~ Normal.(blocks, 1)
    end; mod=MemberConstantModels)
    first_fit, second_fit = RKBRMI(priors(records(1.0, 4.0))), RKBRMI(priors(records(2.0, 5.0)))
    statements(fit) = BRM._rk_program_statements(BRM._rk_retained_program(fit))
    @test statements(first_fit) == statements(second_fit)
    prior_input = startswith("component prior input: ")
    a, b = brm_fitted_state(first_fit).program, brm_fitted_state(second_fit).program
    @test any(prior_input, a) && a != b
    @test filter(!prior_input, a) == filter(!prior_input, b)
end

@stestset "scalar replay re-exports mixed constants and resampled groups" begin
    build = brm(quote
        anchor_fit = constant(mean(reference) + anchor)
        shifted = x .- abs(anchor_fit)
        sigma ~ Exponential(prior_scale)
        mu ~ 1 + shifted + (1 | subject)
        y .~ Normal.(mu, sigma)
    end; mod=FM)
    train = (; x=[-2.0, 1.0, 4.0], y=[0.2, 0.7, -0.1], subject=[1, 1, 2],
        reference=[-3.0, 4.0, 5.0, 2.0], anchor=-0.8, prior_scale=1.7)
    rk = RKBRMI(build(train))
    state = brm_fitted_state(rk)
    @test state.scalars == Dict(:anchor => train.anchor, :prior_scale => train.prior_scale)
    @test state.constants[:anchor_fit] == mean(train.reference) + train.anchor
    for (subjects, groups) in (([1, 2], ()), ([101, 102], (:subject,)))
        design = (; x=[2.0, 5.0], y=[0.3, -0.4], subject=subjects)
        free = check_data_free(build, state, rk, design; resample_groups=groups)
        exported = brm_fitted_state(free)
        @test exported.scalars == state.scalars
        @test exported.columns == state.columns
        @test exported.constants == state.constants
        io = IOBuffer()
        serialize(io, exported)
        again = RKBRMI(build(design), deserialize(seekstart(io)))
        # Re-export freezes newly fitted group levels too: its raw group-fit
        # input is now absent, while every value that reads the levels agrees.
        check_inputs(rk_bound_data(again), rk_bound_data(free), exported, free)
        @test BRM._rk_layout_coordinate_names(again) == exported.coordinates
        @test density(again, point(again)) == density(free, point(free))
        @test graph_value(again, :shifted, point(again)) ==
            design.x .- abs(mean(train.reference) + train.anchor)
    end
end

@stestset "a design binds from the fitted state alone" begin
    for build in SUPPORTED
        rk = RKBRMI(build(TRAIN))
        state = brm_fitted_state(rk)
        check_data_free(build, state, rk, rows(TRAIN, 3:9))
        check_data_free(build, state, rk, rows(TRAIN, [5]))
        free = check_data_free(build, state, rk, without(rows(TRAIN, 2:6), :y))
        # A data-free backend replays further designs from its state.
        again = reprocess(free, rows(TRAIN, 10:14))
        check_inputs(rk_bound_data(again), rk_bound_data(reprocess(rk, rows(TRAIN, 10:14))),
            state, rk)
        # The state serialized and read back binds the same design.
        io = IOBuffer()
        serialize(io, state)
        back = deserialize(seekstart(io))
        @test isequal(rk_bound_data(RKBRMI(build(rows(TRAIN, 3:9)), back)),
            rk_bound_data(RKBRMI(build(rows(TRAIN, 3:9)), state)))
    end
end

@stestset "new subjects bind from the fitted state alone" begin
    # A resampled grouping refits its levels from the design; every other
    # fitted value stays frozen.
    rk = RKBRMI(FM.grouped(TRAIN))
    state = brm_fitted_state(rk)
    newcomers = merge(rows(TRAIN, 1:8), (; subject=repeat([101, 102], inner=4)))
    free = check_data_free(FM.grouped, state, rk, newcomers; resample_groups=[:subject])
    @test rk_bound_data(free).subject_fit_levels == [101, 102]
    @test rk_bound_data(free).x_fit_mean == state.fitted.values.x_fit_mean
end

@stestset "a value RK preparation folds is frozen too" begin
    # A completed covariate's anchors are read only by the parameter-dependent
    # completion, so RKPPL folds them at preparation, not at binding. The
    # design keeps every missing entry, as on `reprocess`.
    rk = RKBRMI(FM.completed(TRAIN))
    state = brm_fitted_state(rk)
    @test !isempty(state.fitted)
    check_data_free(FM.completed, state, rk, rows(TRAIN, [1, 5, 10, 15, 20, 21]))
end

@stestset "a data-free binder binds what the training binder binds" begin
    rk = RKBRMI(FM.grouped(TRAIN))
    state = brm_fitted_state(rk)
    free = RKBRMI(FM.grouped(rows(TRAIN, 1:4)), state)
    for groups in ((), (:subject,))
        binder, trained = rk_design_binder(free; resample_groups=groups),
            rk_design_binder(rk; resample_groups=groups)
        @test !any(name -> name in state.fit_inputs, keys(binder.fitted))
        # The fitted level set is the state's, also for a resampled grouping:
        # it sizes the block's draws as in the fit, so a draw of the fit keeps
        # its coordinates (snag `rk-replay-with-r-bf059724`).
        @test binder.fitted.subject_fit_levels == state.fitted.values.subject_fit_levels
        # The second and third designs are of the first one's kind: bound into
        # its lowering without planning.
        for design in (rows(TRAIN, 3:9), rows(TRAIN, 11:17), rows(TRAIN, 13:16))
            check_inputs(binder(design), trained(design), state, rk; resample_groups=groups)
        end
    end
end

@stestset "a design that omits a scalar the program reads stays on the cached lowering" begin
    # Snag `rk-design-binder-ddee0088`. A correlated block's scale prior reads
    # its argument as data, so the program binds the scalar. A design may leave
    # it out: every replay then binds the fit's value, on the training fit and
    # on a data-free replay alike.
    build = brm(quote
        anchor_fit = constant(anchor)
        shifted = w .- anchor_fit
        sigma ~ Exponential(1)
        log_a ~ 1 + shifted + (1 | p | subject)
        log_b ~ 1 + (1 | p | subject)
        sd(:, p) ~ Exponential(prior_sd_scale)
        @plate for i in eachindex(log_a)
            mu = log_a[i] .+ log_b[i] .* t[i]
            y[i] .~ Normal.(mu, sigma)
        end
    end; mod=FM)
    train = (; subject=[1, 2, 3], w=[1.0, 2.0, 3.0], t=[[0.5, 1.0], [0.25], [1.0, 2.0]],
        y=[[0.1, 0.2], [0.2], [0.3, 0.1]], anchor=-0.8, prior_sd_scale=1.7)
    rk = RKBRMI(build(train))
    state = brm_fitted_state(rk)
    @test haskey(rk_bound_data(rk), :prior_sd_scale)
    @test haskey(state.scalars, :prior_sd_scale)
    groups = [:subject]
    responses = (; subject=[101, 102], w=[1.5, 2.5], t=[[0.5], [1.0, 2.0]], y=[[0.3], [-0.4, 0.2]])
    more = (; subject=[103, 104, 105], w=[1.0, 2.0, 2.5], t=[[1.0], [0.5, 1.5], [2.0]],
        y=[[0.1], [0.2, 0.3], [0.4]])
    same(a, b) = Set(keys(a)) == Set(keys(b)) && all(k -> isequal(a[k], b[k]), keys(a))
    free = RKBRMI(build(responses), state; resample_groups=groups)
    for fit in (rk, free), (base, next) in ((responses, more),
            (without(responses, :y), without(more, :y)))
        # A binder's inputs hold the fit's level set of `subject` (snag
        # `rk-replay-with-r-bf059724`); every other input is the replay's.
        planned(design) = merge(rk_bound_data(reprocess(fit, design; resample_groups=groups)),
            (; subject_fit_levels=rk_bound_data(rk).subject_fit_levels))
        binder = rk_design_binder(fit; resample_groups=groups)
        for design in (base, next)
            inputs = binder(design)
            @test same(inputs, planned(design))
            @test inputs.prior_sd_scale == train.prior_sd_scale
        end
        @test !occursin("replayed in full", sprint(show, binder))
        class = only(values(binder.classes))
        @test class.lowering !== nothing
        @test last(only(s for s in class.sources if first(s) === :prior_sd_scale)) isa BRM._RKFixedInput

        # Equal by value to a column the design holds, it is still not that
        # column: a later design that changes the column leaves it alone.
        aliased = rk_design_binder(fit; resample_groups=groups)
        aliased(merge(base, (; anchor=train.prior_sd_scale)))
        changed = merge(next, (; anchor=9.0))
        @test aliased(changed).prior_sd_scale == train.prior_sd_scale
        @test same(aliased(changed), planned(changed))

        # A design that holds the scalar is another kind, read from the design.
        holding = rk_design_binder(fit; resample_groups=groups)
        holding(merge(base, (; prior_sd_scale=train.prior_sd_scale)))
        held = merge(next, (; prior_sd_scale=train.prior_sd_scale))
        @test same(holding(held), planned(held))
        @test !occursin("replayed in full", sprint(show, holding))
    end
end

@stestset "a thin-plate basis cannot leave its training values" begin
    # refused: `s(x)` keeps every training value of `x` as a knot, so no
    # data-free state can carry it (snag `no-data-free-exp-fec940cb`).
    @test_throws "thin-plate" brm_fitted_state(RKBRMI(FM.thin_plate(TRAIN)))
end

# Snag `rk-replay-read-s-1ec7a5c5`. A correlated block's scale prior, a cell
# latent's law and an assignment a prior reads keep a numeric scalar a read in
# the program, so the program is the same at any value and its identity check
# cannot see a design change it. `SCALAR_*` are one model's rows on each path.
const SCALAR_TRAIN = (; subject=[1, 2, 3], w=[1.0, 2.0, 3.0], t=[[0.5, 1.0], [0.25], [1.0, 2.0]],
    y=[[0.1, 0.2], [0.2], [0.3, 0.1]])
const SCALAR_DESIGN = (; subject=[1, 2, 3], w=[1.5, 2.5, 0.5], t=[[0.5], [1.0, 2.0], [0.75]],
    y=[[0.3], [-0.4, 0.2], [0.6]])
const SCALAR_LATER = (; subject=[3, 2, 1], w=[0.5, 1.0, 2.0], t=[[1.5], [0.5], [2.5, 0.25]],
    y=[[0.2], [0.1], [-0.3, 0.4]])
const SCALAR_NEW = merge(SCALAR_DESIGN, (; subject=[101, 102, 103]))
scalar_equal(a, b) = Set(keys(a)) == Set(keys(b)) && all(k -> isequal(a[k], b[k]), keys(a))

const PRIOR_READS = (
    "a correlated block's scale" => brm(quote
        sigma ~ Exponential(1)
        log_a ~ 1 + w + (1 | p | subject)
        log_b ~ 1 + (1 | p | subject)
        sd(:, p) ~ Exponential(s)
        @plate for i in eachindex(log_a)
            mu = log_a[i] .+ log_b[i] .* t[i]
            y[i] .~ Normal.(mu, sigma)
        end
    end; mod=FM),
    "one block's scale" => brm(quote
        sigma ~ Exponential(1)
        log_a ~ 1 + w + (1 | subject)
        sd(log_a, subject) ~ Exponential(s)
        @plate for i in eachindex(log_a)
            mu = log_a[i] .+ t[i]
            y[i] .~ Normal.(mu, sigma)
        end
    end; mod=FM),
    "through an assignment" => brm(quote
        sigma ~ Exponential(1)
        doubled = 2 * s
        log_a ~ 1 + w + (1 | p | subject)
        log_b ~ 1 + (1 | p | subject)
        sd(:, p) ~ Exponential(doubled)
        @plate for i in eachindex(log_a)
            mu = log_a[i] .+ log_b[i] .* t[i]
            y[i] .~ Normal.(mu, sigma)
        end
    end; mod=FM),
    "read by a cell as well" => brm(quote
        sigma ~ Exponential(1)
        log_a ~ 1 + w + (1 | p | subject)
        log_b ~ 1 + (1 | p | subject)
        sd(:, p) ~ Exponential(s)
        @plate for i in eachindex(log_a)
            mu = s .* log_a[i] .+ log_b[i] .* t[i]
            y[i] .~ Normal.(mu, sigma)
        end
    end; mod=FM),
    "a cell latent's law" => brm(quote
        sigma ~ Exponential(1)
        log_a ~ 1 + w + (1 | subject)
        @plate for i in eachindex(log_a)
            z ~ Normal(0, s)
            mu = log_a[i] .+ z .* t[i]
            y[i] .~ Normal.(mu, sigma)
        end
    end; mod=FM),
)

@stestset "a prior reads the returned value of a component" begin
    train = (; center=0.0, offset=0.0, y=[0.0])
    changed = merge(train, (; center=1.0))
    design = merge(train, (; offset=2.0))
    score(rk) = ReactiveKernelsPPL.prepare_query(rk.model, rk_bound_plan(rk), :sampler)(
        zeros(rk.model.layout.total))
    for build in (FM.returned_prior, FM.returned_field_prior)
        fit = RKBRMI(build(train))
        state = brm_fitted_state(fit)
        # At zero the prior reads center, the observation reads offset.
        fresh = reprocess(fit, changed; freeze_constants=false)
        @test score(fresh) - score(fit) ≈ -0.5
        @test BRM._rk_identity_statements(fresh) != BRM._rk_identity_statements(fit)
        @test_throws "prior input: center" RKBRMI(build(changed), state)
        opened = RKBRMI(build(design), state)
        @test score(opened) - score(fit) ≈ -2.0
        @test BRM._rk_identity_statements(opened) == BRM._rk_identity_statements(fit)
        for rk in (fit, opened)
            @test score(reprocess(rk, design)) ≈ score(opened)
            @test_throws "prior input: center" reprocess(rk, changed)
            binder = rk_design_binder(rk)
            good = deepcopy(binder(design))
            @test_throws "prior input: center" binder(changed)
            @test isequal(binder(design), good)
        end
    end
end

@stestset "a replay refuses a changed scalar a prior reads by name" begin
    for (label, build) in PRIOR_READS
        @testset "$label" begin
            train = merge(SCALAR_TRAIN, (; s=1.7))
            rk = RKBRMI(build(train))
            state = brm_fitted_state(rk)
            @test state.scalars[:s] == train.s
            held(data, value=train.s) = merge(data, (; s=value))
            free = RKBRMI(build(SCALAR_DESIGN), state)
            frozen = reprocess(rk, SCALAR_DESIGN)
            u = point(frozen)
            @test density(free, u) == density(frozen, u)
            # The same value held by the design, omitted or not, is the same density.
            @test density(reprocess(rk, held(SCALAR_DESIGN)), u) == density(frozen, u)
            for fitted in (rk, free)
                for (data, groups) in ((SCALAR_DESIGN, ()), (SCALAR_NEW, (:subject,)))
                    label == "a cell latent's law" && !isempty(groups) && continue
                    @test reprocess(fitted, held(data); resample_groups=groups) isa RKBRMI
                    changed = held(data, 9.0)
                    @test_throws "changes the fitted RK program" reprocess(fitted, changed; resample_groups=groups)
                    @test_throws "prior input: s = 9.0" reprocess(fitted, changed; resample_groups=groups)
                end
                # A binder refuses it after the first design of the kind too.
                binder = rk_design_binder(fitted)
                @test scalar_equal(binder(held(SCALAR_DESIGN)),
                    rk_bound_data(reprocess(fitted, held(SCALAR_DESIGN))))
                @test scalar_equal(binder(held(SCALAR_LATER)),
                    rk_bound_data(reprocess(fitted, held(SCALAR_LATER))))
                @test_throws "changes the fitted RK program" binder(held(SCALAR_LATER, 9.0))
                @test !occursin("replayed in full", sprint(show, binder))
            end
            changed = held(SCALAR_DESIGN, 9.0)
            @test_throws "changes the fitted RK program" RKBRMI(build(changed), state)
            @test_throws "prior input: s = 9.0" RKBRMI(build(changed), state)
            # The value reaches the density, and the sanctioned rebuild takes it.
            fresh = reprocess(rk, changed; freeze_constants=false)
            @test density(fresh, u) == density(RKBRMI(build(changed)), u)
            @test density(fresh, u) != density(frozen, u)
        end
    end
end

@stestset "a scalar equal to the fitted value passes whatever its numeric type" begin
    # The same number is the same prior; the literal route folds both to Float64.
    build = last(first(PRIOR_READS))
    rk = RKBRMI(build(merge(SCALAR_TRAIN, (; s=2.0))))
    @test rk_bound_data(reprocess(rk, merge(SCALAR_DESIGN, (; s=2)))).s == 2
end

@stestset "a scalar a cell reads as data stays a design input" begin
    noise = brm(quote
        log_a ~ 1 + w + (1 | subject)
        @plate for i in eachindex(log_a)
            mu = log_a[i] .+ t[i]
            y[i] .~ Normal.(mu, s)
        end
    end; mod=FM)
    dosed = brm(quote
        sigma ~ Exponential(1)
        log_a ~ 1 + w + (1 | subject)
        @plate for i in eachindex(log_a)
            mu = s .* exp.(log_a[i]) .* t[i]
            y[i] .~ Normal.(mu, sigma)
        end
    end; mod=FM)
    for build in (noise, dosed)
        rk = RKBRMI(build(merge(SCALAR_TRAIN, (; s=1.7))))
        state = brm_fitted_state(rk)
        changed = merge(SCALAR_DESIGN, (; s=9.0))
        base = reprocess(rk, SCALAR_DESIGN)
        u = point(base)
        for fitted in (rk, RKBRMI(build(SCALAR_DESIGN), state))
            replay = reprocess(fitted, changed)
            @test density(replay, u) != density(base, u)
            # These rows hold every fitted level, so nothing else is frozen.
            @test density(replay, u) == density(RKBRMI(build(changed)), u)
            binder = rk_design_binder(fitted)
            for design in (merge(SCALAR_DESIGN, (; s=1.7)), merge(SCALAR_LATER, (; s=9.0)))
                @test scalar_equal(binder(design), rk_bound_data(reprocess(fitted, design)))
            end
            @test !occursin("replayed in full", sprint(show, binder))
        end
        @test density(RKBRMI(build(changed), state), u) == density(reprocess(rk, changed), u)
    end
end

@stestset "a binder refuses a changed scalar the program holds as a literal" begin
    # The program holds no input for it, so a later design's value had no way in
    # and was dropped, where `reprocess` refuses that same design.
    build = brm(quote
        sigma ~ Exponential(s)
        mu ~ 1 + x
        y .~ Normal.(mu, sigma)
    end; mod=FM)
    train = (; x=[-2.0, 1.0, 4.0], y=[0.2, 0.7, -0.1], s=1.7)
    design = (; x=[2.0, 5.0], y=[0.3, -0.4], s=1.7)
    rk = RKBRMI(build(train))
    for fitted in (rk, RKBRMI(build(without(design, :s)), brm_fitted_state(rk)))
        binder = rk_design_binder(fitted)
        binder(design)
        later = (; x=[1.0], y=[0.5])
        @test scalar_equal(binder(merge(later, (; s=train.s))),
            rk_bound_data(reprocess(fitted, merge(later, (; s=train.s)))))
        @test_throws "changes the fitted RK program" binder(merge(later, (; s=9.0)))
    end
end

@stestset "a constant's input a prior reads through it keeps its fitted value" begin
    build = brm(quote
        sigma ~ Exponential(1)
        anchor_fit = constant(anchor)
        scale = abs(anchor_fit)
        log_a ~ 1 + w + (1 | p | subject)
        log_b ~ 1 + (1 | p | subject)
        sd(:, p) ~ Exponential(scale)
        @plate for i in eachindex(log_a)
            mu = log_a[i] .+ log_b[i] .* t[i]
            y[i] .~ Normal.(mu, sigma)
        end
    end; mod=FM)
    rk = RKBRMI(build(merge(SCALAR_TRAIN, (; anchor=-0.8))))
    base = reprocess(rk, SCALAR_DESIGN)
    u = point(base)
    @test density(reprocess(rk, merge(SCALAR_DESIGN, (; anchor=9.0))), u) == density(base, u)
    binder = rk_design_binder(rk)
    for design in (merge(SCALAR_DESIGN, (; anchor=9.0)), merge(SCALAR_LATER, (; anchor=4.0)))
        @test scalar_equal(binder(design), rk_bound_data(reprocess(rk, design)))
    end
end

@stestset "a prior read is what a sampled parameter's law reads" begin
    defs = Expr[
        :(effects(X, n, loc, scale) = begin
            beta[1:n] .~ Normal.(loc, scale)
            return X * beta
        end),
        # `~` on a parameter observes what the caller passes.
        :(observed_part(v, m, noise) = begin
            v ~ Normal(m, noise)
        end),
        :(nested(g, scale) = begin
            inner ~ effects(g, 2, 0.0, scale)
            return inner
        end),
    ]
    main = quote
        a = 2 .* q
        b ~ effects(X, n, loc_in, a)
        c ~ restricted(Normal(0, rate), 0.0, Inf)
        e ~ observed_part(w, m_in, noise_in)
        f ~ nested(G, nested_scale)
        @plate for i in eachindex(t)
            z[i] .~ Normal.(0, cell_scale)
            mu = dose .* t[i]
            out[i] = mu
        end
        @plate for i in eachindex(y)
            y[i] .~ Normal.(out[i], known_sd)
        end
    end
    reads = BRM._rk_prior_reads(BRM._RKEmittedProgram(defs, main), (:y,))
    @test issubset((:loc_in, :a, :q, :rate, :cell_scale, :nested_scale), reads)
    @test isdisjoint(reads, (:X, :n, :G, :w, :m_in, :noise_in, :dose, :t, :out, :known_sd, :y))

    # In a plate, the prior reads the second field and the row index.
    # The default return only affects the observation.
    push!(defs, :(parts(c, d) = begin
        u ~ Normal(0, 1)
        adjustment = u + d
        location = u + c
        return adjustment
    end))
    plate = quote
        @plate for i in eachindex(y)
            m[i] ~ parts(centers[i], offsets[i])
            loc = m[rows[i]].location
            z[i] ~ Normal(loc, 1)
            y[i] ~ Normal(z[i] + m[i].adjustment, 1)
        end
    end
    reads = BRM._rk_prior_reads(BRM._RKEmittedProgram(defs, plate), (:y,))
    @test issubset((:centers, :rows), reads)
    @test :offsets ∉ reads
end

# A fit with non-centred completions (`RKBRMI(brmi; completions)`) wrote them so
# in its program; the state does not record the choice. Its data-free replay is
# that fit's: the same completion parametrization, program and density as
# `reprocess` of the fit (todo `0cmmwvq`; before, the replay planned centred
# completions and refused the state as another model's).
completions_data(rng, n) = let
    x, z = randn(rng, n), randn(rng, n)
    xm, zm = Vector{Union{Missing,Float64}}(x), Vector{Union{Missing,Float64}}(z)
    xm[2:5:n] .= missing
    zm[4:7:n] .= missing
    (; xm, zm, y=0.3 .* x .- 0.2 .* z .+ randn(rng, n))
end
two_completions(d) = @brm d begin
    sigma_x ~ Exponential(1)
    mu_x ~ 1
    mi(xm) .~ Normal.(mu_x, sigma_x)
    sigma_z ~ Exponential(1)
    mi(zm) .~ Normal.(0, sigma_z)
    mu ~ 1 + xm + zm
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end

@stestset "a fit with non-centred completions replays from its fitted state" begin
    # New values on the same missing rows: the fit's draws are the replay's.
    train, design = completions_data(Xoshiro(3), 20), completions_data(Xoshiro(4), 20)
    for completions in (:noncentered, (:zm,), :centered)
        fit = RKBRMI(two_completions(train); completions)
        state = brm_fitted_state(fit)
        replay = RKBRMI(two_completions(design), state)
        @test BRM._rk_completion_mode(replay.plan) == completions
        @test replay.fitted.state.program == state.program
        expected = reprocess(fit, design)
        u = 0.2 .* randn(Xoshiro(5), replay.model.layout.total)
        @test density(replay, u) == density(expected, u)
        # A state of the non-centred bodies BRM wrote before stating
        # completions as their law (0.2.451) replays as this BRM's.
        older = BRM._rk_with_noncentred_bodies(() -> brm_fitted_state(
            RKBRMI(two_completions(train); completions)))
        completions === :centered || @test older.program != state.program
        @test RKBRMI(two_completions(design), older).fitted.state.program == state.program
    end
end

