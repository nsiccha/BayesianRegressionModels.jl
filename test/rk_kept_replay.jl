# test/rk_kept_replay.jl — the graph of `rk_generated_replay` holds every
# parameter of the model. Those that no observation reads are coordinates of it,
# at the batch's draws, and a reader can ask for the values computed from them
# (ReactiveKernelsPPL's `lower_rkppl(…; keep)`). Public synthetic models only.
#
# Run: julia --startup-file=no --project=test test/rk_kept_replay.jl

using Test, BayesianRegressionModels, Distributions, Serialization
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels
using Random: Xoshiro
const BRM = BayesianRegressionModels
include(joinpath(@__DIR__, "testset_filter.jl"))

module RKKeptReplay
using BayesianRegressionModels, Distributions

# One component per record. A record without readings observes nothing, so no
# observation reads its component's own parameters.
@brm function endpoint(entry, curve)
    base ~ 1 + (1 | parentblock(:p) | entry.subject)
    slope ~ 1 + (1 | parentblock(:p) | entry.subject)
    effect(base, Intercept) ~ Normal(0, 1)
    effect(slope, Intercept) ~ Normal(0, 1)
    scale ~ LogNormal(-0.7, 1)
    @plate for s in eachindex(entry.rows)
        loc[s] = base[s] .+ slope[s] .* curve[s][entry.rows[s]]
    end
    if entry.observed
        @plate for s in eachindex(entry.y)
            entry.y[s] .~ Normal.(loc[s], scale)
        end
    end
    return (; loc, base, slope, scale)
end
const endpoints = @brm begin
    sigma ~ Exponential(1)
    level ~ 1 + (1 | p | subject)
    effect(level, Intercept) ~ Normal(0, 1)
    sd(:, p) ~ Exponential(3)
    cor(:, p) ~ LKJCholesky(n_margins, 2.0)
    @plate for i in eachindex(level)
        curve[i] = exp(level[i]) .* exp.(-0.1 .* times[i])
        y[i] .~ Normal.(curve[i], sigma)
    end
    for entry in records
        endpoints[entry.id] ~ endpoint(entry, curve)
    end
end
const ROWS = [[1, 2, 3], [1, 2], [2, 3], [1]]
const TIMES = [[1., 2., 3.], [1., 4.], [2., 5., 9.], [1., 3.]]
record(id, observed, subject) = observed ?
    (; id, observed, subject, rows=ROWS, y=[0.3 .+ 0.1 .* r for r in ROWS]) :
    (; id, observed, subject, rows=ROWS)
design(subject) = (; times=TIMES, subject, n_margins=5,
    records=[record(:main, true, subject), record(:alt, false, subject)])
const TRAIN = (; design(1:4)..., y=[exp.(-0.1 .* t) .+ 0.05 for t in TIMES])

# A shared block of which the likelihood reads `a` alone, so the fit states the
# margins of `a` apart from that of `b`.
const shared = @brm begin
    a ~ 1 + x + (1 + x | p | subject)
    b ~ 1 + (1 | p | subject)
    sd(b, p) ~ Exponential(0.2)
    y .~ Normal.(a, 0.5)
    gap = b .- a
end
const SHARED = (; subject=[1, 1, 2, 2, 3, 3, 4, 4], x=[-1.0, 0.5, -0.5, 1.0, 0.0, 1.5, -1.5, 0.25],
    y=[0.3, 0.9, -0.2, 0.4, 0.1, 1.2, -0.8, 0.0])

@brm function shifted(v)
    offset ~ Normal(0, 1)
    return v .+ offset
end
const omitted = @brm begin
    theta ~ Normal(0, 1)
    tau ~ Exponential(1)
    y .~ Normal.(theta .* x, 0.5)
    z .~ Normal.(theta .+ tau .* x, 0.5)
    s ~ shifted(z)
    spread ~ Exponential(1)
    band = spread .* x
end

# A term that no observation reads, by the kind of parameter it has.
const unread = (;
    smooth=(@brm begin
        theta ~ Normal(0, 1)
        y .~ Normal.(theta .* x, 0.5)
        f ~ 1 + hsgp(x; k=3, c=1.5)
        g = f .* 2
    end),
    walk=(@brm begin
        theta ~ Normal(0, 1)
        y .~ Normal.(theta .* x, 0.5)
        f ~ 1 + rw(t)
        g = f .* 2
    end),
    groups=(@brm begin
        theta ~ Normal(0, 1)
        y .~ Normal.(theta .* x, 0.5)
        f ~ 1 + x + (1 + x | subject)
        g = f .* 2
    end),
    simplex=(@brm begin
        theta ~ Normal(0, 1)
        y .~ Normal.(theta .* x, 0.5)
        w ~ Dirichlet(3, 1.0)
        g = w[1] .* x
    end))

const per_row = @brm begin
    theta ~ Normal(0, 1)
    y .~ Normal.(theta .* x, 0.5)
    @plate for i in eachindex(x)
        eta ~ Normal(theta, 1)
        path[i] = theta * x[i] + eta
        hits ~ Poisson(3.0)
        scaled[i] = hits * x[i]
    end
    delta ~ Normal(0, 1)
    moved = delta .+ x
end
end
const RKR = RKKeptReplay

layout_names(rk) = coordinate_names(rk.model.layout)
value_reader(rk, names) = prepare_query(rk.model, rk_bound_plan(rk), names)
fitted_draws(rk, n=2) = 0.3 .* randn(Xoshiro(1), length(layout_names(rk)), n)
# The rows of a replay's points that hold the fit's coordinates.
fitted_rows(fit, target) = indexin(layout_names(fit), layout_names(target.backend))
function stored(rk)
    io = IOBuffer()
    serialize(io, brm_fitted_state(rk))
    deserialize(seekstart(io))
end

@stestset "a record without readings has its values in the replay's graph" begin
    builder = RKR.endpoints
    live = RKBRMI(builder(RKR.TRAIN))
    U = fitted_draws(live)
    for fit in (live, RKBRMI(builder(RKR.TRAIN), stored(live)))
        before = copy(layout_names(fit))
        batch = rk_generated_draws(fit, U; seed=1)
        (; backend, points) = target = rk_generated_replay(fit, batch)
        # Three parameters are the record's own: two intercepts and its scale.
        @test length(layout_names(backend)) == length(before) + 3
        @test points[fitted_rows(fit, target), :] == U
        # The fit itself is unchanged.
        @test layout_names(fit) == before
        @test isempty(fit.keep)
        @test rk_generated_replay(fit, batch).backend === backend

        # Records follow the data's order, `:main` then `:alt`.
        want = (:endpoints_loc, :endpoints_base, :endpoints_slope, :endpoints_scale, :curve_cells)
        read = value_reader(backend, want)
        names = (:loc, :base, :slope, :scale)
        drawn = rk_draw_values(fit, batch, names; submodel=(:endpoints, :alt))
        main = rk_draw_values(fit, U, names; submodel=(:endpoints, :main))
        for k in axes(points, 2)
            loc, base, slope, scale, curve = read(points[:, k])
            @test loc[2] ≈ drawn.loc[k]
            @test base[2] ≈ drawn.base[k]
            @test slope[2] ≈ drawn.slope[k]
            @test scale[2] ≈ drawn.scale[k]
            @test base[1] ≈ main.base[k]
            @test loc[2] ≈ [base[2][s] .+ slope[2][s] .* curve[s][r] for (s, r) in enumerate(RKR.ROWS)]
        end

        # The fit's graph lacks the values of `:alt`. The replay's has an address for them.
        @test brm_output(fit, :loc; submodel=(:endpoints, :alt)).kind === :generated_quantity
        address = brm_output(backend, :loc; submodel=(:endpoints, :alt))
        @test address.kind !== :generated_quantity
        @test value_reader(backend, (address.name,))(points[:, 1])[address.member] ≈ drawn.loc[1]

        # New subjects: one reader returns both records' values.
        new = RKR.design(11:14)
        binder = rk_design_binder(backend; resample_groups=[:subject])
        bound = binder(new)
        effects = rk_new_population_effects(binder, new, points; seed=3)
        @test size(effects.b_p_subject) == (4, 5, 2)
        predict = ReactiveKernels.prepare(backend.model.spec;
            have=(:unconstrained, :b_p_subject, keys(bound)...), want, bound)
        intercepts = rk_draw_values(fit, batch, (:base_Intercept, :slope_Intercept);
            submodel=(:endpoints, :alt))
        for k in axes(points, 2)
            b = effects.b_p_subject[:, :, k]
            _, base, slope, _, _ = predict(points[:, k], zero(b))
            @test base[2] ≈ fill(only(intercepts.base_Intercept[k]), 4)
            @test slope[2] ≈ fill(only(intercepts.slope_Intercept[k]), 4)
            loc, base, slope, scale, curve = predict(points[:, k], b)
            deviations = base[2] .- only(intercepts.base_Intercept[k])
            @test count(j -> b[:, j] ≈ deviations, 1:5) == 1
            @test scale[2] ≈ drawn.scale[k]
            @test loc[2] ≈ [base[2][s] .+ slope[2][s] .* curve[s][r] for (s, r) in enumerate(RKR.ROWS)]
        end

        # The same batch on another schedule.
        later = (; RKR.TRAIN..., times=[t .+ 1 for t in RKR.TIMES])
        shifted = reprocess(fit, later)
        @test rk_draw_values(shifted, batch, (:base,); submodel=(:endpoints, :alt)).base ≈ drawn.base
        moved = rk_generated_replay(shifted, batch)
        @test moved.points == points
        @test layout_names(moved.backend) == layout_names(backend)
        loc, base, slope, _, curve = value_reader(moved.backend, want)(points[:, 1])
        @test base[2] ≈ drawn.base[1]
        @test loc[2] ≈ [base[2][s] .+ slope[2][s] .* curve[s][r] for (s, r) in enumerate(RKR.ROWS)]
        @test only(unique(curve[1] ./ read(points[:, 1])[5][1] .≈ exp(-0.1)))

        # Nothing was measured about the three, so the graph is only read.
        @test_throws "keep" rk_logdensity_problem(backend; ad_backend=nothing)
    end
end

@stestset "a replay states a partly read shared block whole" begin
    builder = RKR.shared
    live = RKBRMI(builder(RKR.SHARED))
    U = fitted_draws(live)
    # The fit holds the margins of `a`: 2 coefficients, 2 scales, 1 correlation
    # and 4 subjects times 2 effects.
    @test length(layout_names(live)) == 2 + 2 + 1 + 8
    batch = rk_generated_draws(live, U; seed=5)
    expected = rk_draw_values(live, batch, (:a, :b, :gap))
    state = stored(live)
    targets = map((live, RKBRMI(builder(RKR.SHARED), state))) do fit
        (; backend, points) = target = rk_generated_replay(fit, rk_generated_draws(fit, U; seed=5))
        # All three margins: 3 coefficients, 3 scales, 3 correlations, 4 × 3 effects.
        @test length(layout_names(backend)) == 3 + 3 + 3 + 12
        read = value_reader(backend, (:a, :b, :gap))
        for k in axes(points, 2)
            a, b, gap = read(points[:, k])
            @test a ≈ expected.a[k]
            @test b ≈ expected.b[k]
            @test gap ≈ b .- a
        end
        @test rk_draw_values(fit, U, (:a,)).a ≈ expected.a
        new = (; subject=[9, 9, 10], x=[0.1, 0.4, -0.2])
        binder = rk_design_binder(backend; resample_groups=[:subject])
        effects = rk_new_population_effects(binder, new, points; seed=41)
        @test size(effects.b_p_subject) == (2, 3, 2)
        target
    end
    @test layout_names(targets[1].backend) == layout_names(targets[2].backend)
    @test targets[1].points ≈ targets[2].points
    # Opening the state again still gives the fit.
    @test layout_names(RKBRMI(builder(RKR.SHARED), state)) == layout_names(live)
end

@stestset "a replay holds unread parameters beside those of an omitted response" begin
    rows = (; x=[1.0, 2.0, 3.0], y=[0.5, 1.0, 1.4])
    fit = RKBRMI(RKR.omitted(rows))
    @test layout_names(fit) == [:theta]
    U = [0.2 -0.4]
    batch = rk_generated_draws(fit, U; seed=11)
    (; backend, points) = rk_generated_replay(fit, batch)
    @test Set(layout_names(backend)) == Set((:theta, :tau, :spread, Symbol("s.offset")))
    drawn = rk_draw_values(fit, batch, (:tau, :spread, :band))
    read = value_reader(backend, (:theta, :tau, :spread, :band))
    for k in axes(points, 2)
        theta, tau, spread, band = read(points[:, k])
        @test (theta, tau, spread) == (U[k], drawn.tau[k], drawn.spread[k]) ||
            [theta, tau, spread] ≈ [U[k], drawn.tau[k], drawn.spread[k]]
        @test band ≈ spread .* rows.x ≈ drawn.band[k]
    end
    # The response itself has no values in the graph. Its law is there.
    laws = predictive_laws(prepare_predictive(backend.model, rk_bound_plan(backend)), points[:, 1]).z
    @test mean.(laws) ≈ U[1] .+ drawn.tau[1] .* rows.x
end

@stestset "a replay leaves out whole numbers, and row parameters on other rows" begin
    rows = (; x=[1.0, 2.0, 3.0], y=[0.5, 1.0, 1.4])
    fit = RKBRMI(RKR.per_row(rows))
    U = [0.2 -0.4]
    batch = rk_generated_draws(fit, U; seed=7)
    drawn = rk_draw_values(fit, batch, (:eta, :path, :hits, :scaled, :delta, :moved))
    @test eltype(first(drawn.hits)) <: Integer
    (; backend, points) = rk_generated_replay(fit, batch)
    @test Set(layout_names(backend)) ==
        Set((:theta, :delta, Symbol("eta.1"), Symbol("eta.2"), Symbol("eta.3")))
    path, moved = value_reader(backend, (:path, :moved))(points[:, 1])
    @test path ≈ drawn.path[1] ≈ U[1] .* rows.x .+ drawn.eta[1]
    @test moved ≈ drawn.moved[1] ≈ drawn.delta[1] .+ rows.x
    @test_throws "generated quantity" value_reader(backend, (:scaled,))

    # Two rows the batch has no `eta` for. `delta` is no row's.
    short = (; x=[5.0, 6.0])
    target = rk_generated_replay(reprocess(fit, short), batch)
    @test Set(layout_names(target.backend)) == Set((:theta, :delta))
    @test value_reader(target.backend, (:moved,))(target.points[:, 2]) ≈ drawn.delta[2] .+ short.x
    # The replay of the fit's own rows refuses them instead of reading other rows' draws.
    @test_throws "belong to the fit's cells" reprocess(backend, short)
    @test_throws "belong to the fit's cells" rk_design_binder(backend)(short)
    # A design with the fit's number of rows takes the whole batch.
    same = rk_generated_replay(reprocess(fit, (; x=rows.x .+ 1)), batch)
    @test same.points == points
end

@stestset "the replay's graph gives the batch's values of an unread term" begin
    rows = (; x=[0.1, 0.4, 0.9, 1.3, 1.7, 2.0], y=[0.5, 1.0, 1.4, 0.2, 0.1, 0.3],
        t=1:6, subject=[1, 1, 2, 2, 3, 3])
    fewer = (; x=[0.3, 0.8], t=[2, 3], subject=[3, 1])
    for (kind, model) in pairs(RKR.unread)
        fit = RKBRMI(model(rows))
        @test layout_names(fit) == [:theta]
        batch = rk_generated_draws(fit, [0.2 -0.4]; seed=7)
        for rk in (fit, reprocess(fit, fewer))
            (; backend, points) = rk_generated_replay(rk, batch)
            @test length(layout_names(backend)) > 1
            read = value_reader(backend, (:g,))
            drawn = rk_draw_values(rk, batch, (:g,)).g
            @test all(read(points[:, k]) ≈ drawn[k] for k in axes(points, 2))
        end
    end
end

@stestset "a replay's backend is stored and replayed with the parameters it holds" begin
    builder = RKR.endpoints
    fit = RKBRMI(builder(RKR.TRAIN))
    U = fitted_draws(fit)
    (; backend, points) = rk_generated_replay(fit, rk_generated_draws(fit, U; seed=1))
    names = (:endpoints_base, :endpoints_scale)
    expected = value_reader(backend, names)(points[:, 1])
    for replay in (RKBRMI(builder(RKR.TRAIN), stored(backend)), reprocess(backend, RKR.TRAIN))
        @test replay.keep == backend.keep
        @test coordinate_names(assign_layout(rk_bound_plan(replay))) == layout_names(backend)
        @test all(value_reader(replay, names)(points[:, 1]) .≈ expected)
    end
end
