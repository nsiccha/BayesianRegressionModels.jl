# test/rk_reprocess.jl — frozen replay of a fitted RKBRMI on new data (snag
# `rk-frozen-prepro-78732600`; the user picked `reprocess(rk, new_data)` on
# design decision `0v6p1cf`).
#
# `reprocess(rk, new_data)` binds new rows to the fitted executable graph with
# the TRAINING fit's preprocessing. Oracle: a design made of some of the
# training rows predicts, at those rows, exactly what the training binding
# computes there, a one-row design included. A design may omit its responses
# (todo `16bb838`, on RK snag `rkppl-bind-a-des-e6cfca75`): it predicts the
# same values and has no density. Public synthetic models only.
#
# Which sets a source change needs, chosen by a part of their names:
#   src/preparation_*.jl, a term's basis or levels: "level sets", "constant(expr)",
#       "zscale", "hsgp", "s/t2", "completed covariate", "R2D2"
#   group effects and `resample_groups`: "group effects", "resample_groups",
#       "whose levels are not frozen", "new groups"
#   responses and their planning: "without responses", "without them"
#   emission, translation and binding: "translated program", "freeze_constants"
# The first set of a process compiles for minutes, whichever it is, so name all of
# them in one call. The whole file runs once before a landing.
#
# Run: julia --startup-file=no --project=test test/rk_reprocess.jl ["set name part"...]

include(joinpath(@__DIR__, "rk_consumer_support.jl"))

module ReprocessModels
using BayesianRegressionModels, Distributions
string_factor(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + gs
    y .~ Normal.(mu, sigma)
end
categorical_factor(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + g
    y .~ Normal.(mu, sigma)
end
monotonic(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + mo(r)
    y .~ Normal.(mu, sigma)
end
fitted_constant(d) = @brm d begin
    sigma ~ Exponential(1)
    xbar = constant(mean(x))
    b ~ Normal(0, 1)
    mu = b * (x .- xbar)
    y .~ Normal.(mu, sigma)
end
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
grouped(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + zscale(x) + (1 | g)
    y .~ Normal.(mu, sigma)
end
exact_gp(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + gp(x)
    y .~ Normal.(mu, sigma)
end
membership(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + (1 | mm(gs, other))
    y .~ Normal.(mu, sigma)
end
# A per-subject linear predictor with a standardized subject covariate, read
# by an authored cell over each subject's read times.
pk(d) = @brm d begin
    sigma ~ Exponential(1)
    log_CL ~ 1 + zscale(weight) + (1 | p | subject)
    effect(log_CL, Intercept) ~ Normal(0, 1)
    sd(:, p) ~ Exponential(1)
    @plate for i in eachindex(log_CL)
        conc[i] = dose[i] .* exp.(-exp(log_CL[i]) .* t[i])
        y[i] ~ normal(conc[i], sigma)
    end
end
include(joinpath(@__DIR__, "rk_smooth_replay_models.jl"))
completed(d) = @brm d begin
    sigma ~ Exponential(1)
    mi(xm) .~ LogNormal.(0.5, 0.6)
    mu ~ 1 + standardize(xm)
    y .~ Normal.(mu, sigma)
end
completed_grouped(d) = @brm d begin
    sigma ~ Exponential(1)
    mi(xm) .~ Normal.(0, 1)
    mu ~ 1 + xm + (1 | gs)
    y .~ Normal.(mu, sigma)
end
shrunk(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + gs + (1 | g)
    effect(mu, :) ~ r2d2(R2=Beta(1, 1), tau_bsv=0.5, alpha=1)
    y .~ Normal.(mu, sigma)
end
zscaled_interaction(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + zscale(x) & z
    y .~ Normal.(mu, sigma)
end
censored_below(d) = @brm d begin
    mu ~ 1 + zscale(x)
    y .~ censored.(Normal.(mu, 1), lo, nothing)
end
# Bounded responses on the value route: an `=` location (here gathered from a
# table of its own rows), or a formula location whose scale is an expression.
censored_assigned(d) = @brm d begin
    sigma ~ Exponential(1)
    b ~ Normal(0, 1)
    mu = b * x
    y .~ censored.(Normal.(mu, sigma), lo, nothing)
end
truncated_assigned(d) = @brm d begin
    sigma ~ Exponential(1)
    b ~ Normal(0, 1)
    mu = b * x
    y .~ truncated.(Normal.(mu, sigma), lo, nothing)
end
interval_assigned(d) = @brm d begin
    sigma ~ Exponential(1)
    b ~ Normal(0, 1)
    mu = b * x
    y .~ interval_censored.(Normal.(mu, sigma), hi)
end
censored_gathered_t(d) = @brm d begin
    level ~ 1 + (1 | grp)
    b ~ Normal(0, 1)
    mu = level[r] + b * x
    log(noise) ~ 0 + (1 | gs)
    sigma ~ Exponential(1)
    nu ~ Gamma(2, 10)
    y .~ censored.(LocationScale.(mu, sigma * noise, TDist(nu)), lo, nothing)
end
censored_formula_scaled(d) = @brm d begin
    mu ~ 1 + x
    log(noise) ~ 0 + (1 | gs)
    sigma ~ Exponential(1)
    y .~ censored.(Normal.(mu, sigma * noise), lo, nothing)
end
# The same bounded likelihoods on the formula route.
truncated_formula(d) = @brm d begin
    mu ~ 1 + x
    sigma ~ Exponential(1)
    y .~ truncated.(Normal.(mu, sigma), lo, nothing)
end
interval_formula(d) = @brm d begin
    mu ~ 1 + x
    sigma ~ Exponential(1)
    y .~ interval_censored.(Normal.(mu, sigma), hi)
end
# Responses whose planning reads their values: an ordered outcome (its level
# count), with a formula and with an authored location, and a weighted
# likelihood (its weights' rows).
ordered(d) = @brm d begin
    eta ~ 0 + zscale(x)
    k .~ OrderedLogistic.(eta)
end
ordered_authored(d) = @brm d begin
    slope ~ 0 + zscale(x)
    bias ~ Normal(0, 1)
    loc = slope .+ bias
    k .~ OrderedLogistic.(loc)
end
weighted_normal(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + zscale(x)
    y .~ weighted.(Normal.(mu, sigma), fweights(n))
end
# Responses whose levels the graph codes from the response's values.
ordinal_cumulative(d) = @brm d begin
    eta ~ 0 + zscale(x)
    k .~ Ordinal.(Cumulative(), LogitLink(), eta)
end
categorical_logit(d) = @brm d begin
    e2 ~ 1 + zscale(x)
    e3 ~ 1 + zscale(x)
    k .~ CategoricalLogit.(e2, e3)
end
pk_censored(d) = @brm d begin
    sigma ~ Exponential(1)
    log_CL ~ 1 + zscale(weight) + (1 | p | subject)
    effect(log_CL, Intercept) ~ Normal(0, 1)
    sd(:, p) ~ Exponential(1)
    @plate for i in eachindex(log_CL)
        conc[i] = dose[i] .* exp.(-exp(log_CL[i]) .* t[i])
        y[i] ~ censored(normal(conc[i], sigma); lower=lo[i])
    end
end
# Long-format reads joined to their subject through a `groups` binding and
# observed in a `@plate` cell, censored below a per-read limit.
reads_in_cell(d) = @brm d begin
    sigma ~ Exponential(1.0)
    log_k ~ 1 + (1 | p | subject)
    effect(log_k, Intercept) ~ Normal(0.0, 1.0)
    sd(:, p) ~ Exponential(1.0)
    obs = groups(obs_subject => subject)
    @plate for i in eachindex(log_k)
        loc[i] = exp.(-exp(log_k[i]) .* obs_time[obs[i]])
        y[obs[i]] .~ censored.(Normal.(loc[i], sigma), obs_limit[obs[i]], nothing)
    end
end
# A cell whose curve a callable-source provider claims as an RK graph (a scan
# over the doses and a plate over the read times), counting its emissions.
import BayesianRegressionModels: _rk_callable_source!
using ReactiveKernels
function dosed_curve(t, dose, log_CL)
    k = exp(log_CL)
    [dose * exp(-k * ti) for ti in t]
end
const CURVE_EMISSIONS = Ref(0)
function _rk_callable_source!(definitions, bindings, entry, ::typeof(dosed_curve))
    CURVE_EMISSIONS[] += 1
    push!(definitions, :(ReactiveKernels.@kernel $entry(t, dose, log_CL) = begin
        k = exp(log_CL)
        decay = ReactiveKernels.plate(eachindex(t)) do j
            exp(-k * t[j])
        end
        reads = ReactiveKernels.scan(decay; init=0.0) do carry, e
            (carry, dose * e)
        end
        return reads
    end))
    :done
end
pk_provided(d) = @brm d begin
    sigma ~ Exponential(1)
    log_CL ~ 1 + zscale(weight) + (1 | p | subject)
    effect(log_CL, Intercept) ~ Normal(0, 1)
    sd(:, p) ~ Exponential(1)
    @plate for i in eachindex(log_CL)
        conc[i] = dosed_curve(t[i], dose[i], log_CL[i])
        y[i] ~ normal(conc[i], sigma)
    end
end
# A provider whose leaf binding is a new object on every emission: the same
# program text, other callables.
fresh_leaf(t, dose, log_CL) = [dose * exp(-exp(log_CL) * ti) for ti in t]
function _rk_callable_source!(definitions, bindings, entry, ::typeof(fresh_leaf))
    scale = Ref(1.0)
    leaf = Symbol(entry, :_leaf)
    push!(bindings, leaf => (t, dose, log_CL) -> scale[] .* dose .* exp.(-exp(log_CL) .* t))
    push!(definitions, :(function $entry(t, dose, log_CL)
        return $leaf(t, dose, log_CL)
    end))
    :done
end
pk_fresh_leaf(d) = @brm d begin
    sigma ~ Exponential(1)
    log_CL ~ 1 + zscale(weight) + (1 | p | subject)
    effect(log_CL, Intercept) ~ Normal(0, 1)
    sd(:, p) ~ Exponential(1)
    @plate for i in eachindex(log_CL)
        conc[i] = fresh_leaf(t[i], dose[i], log_CL[i])
        y[i] ~ normal(conc[i], sigma)
    end
end
end
const RM = ReprocessModels

const N = 12
const TRAIN = (; x=collect(range(0.3, 4.1; length=N)) .^ 1.3,
    g=categorical(["a", "b", "c"][mod1.(1:N, 3)]),
    gs=["a", "b", "c"][mod1.(1:N, 3)],
    r=[1, 2, 3, 4][mod1.(1:N, 4)],
    z=cos.(1:N),
    other=["b", "c", "a"][mod1.(1:N, 3)],
    keep=[isodd(i) || i > 8 for i in 1:N],
    xm=Union{Missing,Float64}[i % 4 == 0 ? missing : 0.4 + 0.3i for i in 1:N],
    lo=fill(-0.5, N),
    y=sin.(1:N) .+ 0.1 .* (1:N))
rows_of(data, rows) = map(v -> v isa AbstractVector ? v[rows] : v, data)
# An ordered outcome with three levels and frequency weights.
const LEVELED = merge(TRAIN, (; k=[1, 2, 3][mod1.(1:N, 3)], n=[1, 2, 1, 3][mod1.(1:N, 4)]))
without(data, name) = NamedTuple{filter(!=(name), keys(data))}(data)
# Rows with an interval's upper ends, and a four-row table that row `i` reads
# as its row `r[i]`.
const BOUNDED = merge(TRAIN, (; hi=TRAIN.y .+ 1.0))
bounded_rows(rows; grp=["p", "q", "u", "v"]) = merge(rows_of(BOUNDED, rows), (; grp))

const PK = (; subject=["s1", "s2", "s3", "s4", "s5"],
    weight=[60.0, 72.0, 81.0, 55.0, 90.0], dose=[100.0, 120.0, 80.0, 100.0, 150.0],
    t=[[0.5, 1.0, 2.0], [0.25, 1.5], [0.5, 1.0, 2.0, 4.0], [1.0], [0.5, 2.0]],
    lo=[fill(0.15, 3), fill(0.15, 2), fill(0.15, 4), fill(0.15, 1), fill(0.15, 2)],
    y=[[1.0, 0.8, 0.5], [1.2, 0.7], [0.9, 0.7, 0.4, 0.2], [0.6], [1.3, 0.5]])
# Subject j's reads in the flattened `conc` of the training data.
const PK_ENDS = cumsum([0; length.(PK.t)])
pk_reads(conc, subjects) =
    reduce(vcat, [conc[(PK_ENDS[j] + 1):PK_ENDS[j + 1]] for j in subjects])

const READS = (; subject=["b", "a", "c"], obs_subject=["a", "c", "b", "a", "b", "c"],
    obs_time=[0.5, 0.25, 1.5, 1.0, 3.0, 2.0], obs_limit=[0.05, 0.05, 0.1, 0.4, 0.05, 0.05],
    y=[0.81, 0.76, 0.52, 0.4, 0.21, 0.33])
# The subjects `keep` with their reads.
function reads_of(keep)
    rows = findall(in(keep), READS.obs_subject)
    (; subject=keep, obs_subject=READS.obs_subject[rows], obs_time=READS.obs_time[rows],
        obs_limit=READS.obs_limit[rows], y=READS.y[rows])
end

include(joinpath(@__DIR__, "rk_replay_support.jl"))

# A backend whose `y` was omitted has no density: RK refuses every query that
# reads `y`, naming it.
function check_no_density(replay, u; response=:y)
    err = try
        density(replay, u)
        nothing
    catch e
        e
    end
    @test err isa ReactiveKernelsPPL.ContractValidationError
    @test occursin("`$response`", sprint(showerror, err))
end

# A replay of one fit for each of `designs`, rows of the training data: it predicts
# the training values there, and its density prepares on the fitted graph (one
# program). Replaying all training rows is the fit. Building, querying and
# replaying in one function also checks that the first use of a query needs no
# later world than its build, so do not add `invokelatest` here.
function check_frozen(build, designs...; want=:mu)
    rk = RKBRMI(build(TRAIN))
    u = point(rk)
    full = graph_value(rk, want, u)
    saved = deepcopy(TRAIN)
    for rows in designs
        replay = reprocess(rk, rows_of(TRAIN, rows))
        @test replay.model === rk.model
        @test graph_value(replay, want, u) ≈ full[rows] atol=1e-12 rtol=1e-12
        @test isfinite(density(replay, u))
    end
    @test density(reprocess(rk, TRAIN), u) == density(rk, u)
    @test isequal(TRAIN, saved)
    rk
end

@stestset "level sets: a factor or mo design keeps the training levels" begin
    # Rows 3 and 6 hold only level `c`: the design's own levels would make it
    # the reference.
    check_frozen(RM.string_factor, [3, 6])
    check_frozen(RM.categorical_factor, [3, 6])
    check_frozen(RM.monotonic, [1, 4], [7])
end

@stestset "constant(expr) keeps its fitted value" begin
    check_frozen(RM.fitted_constant, 2:5, [7])
end

@stestset "zscale/center/standardize keep the training anchors" begin
    for build in (RM.zscaled, RM.centered, RM.standardized, RM.zscaled_log,
            RM.zscaled_interaction)
        # One row has no SD of its own; the training anchors apply.
        check_frozen(build, 2:5, [7])
    end
    # The fit reads its anchors from a fit-role copy of the column, each one
    # a named fitted value.
    emitted = BRM._rk_emit_ast(BRM._brm_rk_plan(RM.zscaled(TRAIN)))
    source = sprint(Base.show_unquoted, emitted.main)
    @test occursin("x_fit_mean = brm_covariate_mean(x_fit)", source)
    @test occursin("x_fit_sd = brm_covariate_sd(x_fit)", source)
    @test count("brm_covariate_mean(", source) == 1
end

@stestset "hsgp keeps the training basis interval" begin
    # The shared smooth declarations (`rk_smooth_replay_models.jl`) live in this module.
    @test parentmodule(RM.smooth) === ReprocessModels
    for build in (RM.smooth, RM.smooth_rows, RM.smooth_2d, RM.smooth_orthogonal,
            RM.smooth_clamped, RM.smooth_orthogonal_domain, RM.smooth_2d_centered,
            RM.smooth_rows_centered, RM.smooth_grouped_centered, RM.smooth_grouped_linear,
            RM.smooth_clamped_domain, RM.smooth_clamped_linear,
            RM.smooth_clamped_automatic_linear)
        # One row is a degenerate axis of its own; the training interval applies.
        check_frozen(build, 2:5, [7])
    end
    # Past the training data range, `extrapolate=:clamp` holds the curve at
    # the fitted edge, whatever fixes the basis interval; otherwise a value
    # past the interval is refused.
    top, bottom = argmax(TRAIN.x), argmin(TRAIN.x)
    for build in (RM.smooth_clamped, RM.smooth_clamped_domain, RM.smooth_clamped_linear,
            RM.smooth_clamped_automatic_linear)
        rk, sb = RKBRMI(build(TRAIN)), SBBRMI(build(TRAIN); mod=RM)
        u = point(rk)
        edges = graph_value(rk, :mu, u)[[top, bottom]]
        # Inside a fixed domain, and past it.
        for x in ([1.5 * TRAIN.x[top], 0.5 * TRAIN.x[bottom]], [100 * TRAIN.x[top], -5.0])
            beyond = merge(rows_of(TRAIN, [top, bottom]), (; x))
            @test graph_value(reprocess(rk, beyond), :mu, u) ≈ edges atol=1e-12 rtol=1e-12
            @test reprocess(sb, beyond).data[:PHI_hsgp_x] ≈
                sb.data[:PHI_hsgp_x][[top, bottom], :] atol=1e-12
        end
    end
    @test_throws "lies outside the fitted basis interval" reprocess(
        RKBRMI(RM.smooth(TRAIN)), merge(rows_of(TRAIN, [top]), (; x=[100 * TRAIN.x[top]])))
end

@stestset "s/t2 keep the training basis" begin
    for build in (RM.thin_plate, RM.tensor)
        # The design has fewer unique values than a basis needs of its own.
        check_frozen(build, 2:5, [7])
    end
end

@stestset "a completed covariate keeps its training anchors" begin
    # The missing entries stay in the fit's rows 4, 8 and 12. The observed rows
    # differ, so the design's own anchors would differ.
    check_frozen(RM.completed, [1, 1, 1, 4, 5, 5, 5, 8, 9, 9, 9, 12])
end

@stestset "a completed covariate is replayed on the fit's missing rows alone" begin
    rk = RKBRMI(RM.completed(TRAIN); completions=[:xm])
    state = brm_fitted_state(rk)
    # Three missing entries in other rows, as many as in the fit, and one fewer.
    for rows in ([4, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12], [2, 4, 7, 8, 12], 1:6)
        design = rows_of(TRAIN, rows)
        for replay in (() -> reprocess(rk, design),
                () -> RKBRMI(RM.completed(design), state),
                () -> rk_design_binder(rk)(design))
            @test_throws "`mi(xm)` needs its missing entries in the fit's rows" replay()
            @test_throws "resample_covariates=[:xm], keep_observed=true" replay()
        end
        forecast = reprocess(rk, design; resample_covariates=[:xm], keep_observed=true)
        @test rk_bound_data(forecast).xm_present == .!ismissing.(design.xm)
    end
    # A binder that has bound one design checks the next one too.
    binder = rk_design_binder(rk)
    @test binder(TRAIN).xm_present == .!ismissing.(TRAIN.xm)
    @test_throws "missing entries in the fit's rows" binder(
        rows_of(TRAIN, [4, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12]))
    # Exporting a replay hands on the fitted rows. A state without them, as an
    # earlier BRM exported it, says that they cannot be checked.
    again = brm_fitted_state(RKBRMI(RM.completed(TRAIN), state))
    @test again.fits[(:missing_rows, :xm)] == state.fits[(:missing_rows, :xm)] ==
        (; rows=[4, 8, 12], ends=Int[])
    delete!(again.fits, (:missing_rows, :xm))
    @test_logs (:warn, r"does not record in which rows `xm` was missing") match_mode=:any RKBRMI(
        RM.completed(TRAIN), again)
end

@stestset "missing entries of a design with new groups" begin
    rk = RKBRMI(RM.completed_grouped(TRAIN))
    state = brm_fitted_state(rk)
    design = merge(rows_of(TRAIN, [4, 1, 2, 8, 5]), (; gs=["n1", "n1", "n2", "n2", "n2"]))
    # A replay of the fit reads the fit's draws, so its rows are the fit's here too.
    for replay in (() -> reprocess(rk, design; resample_groups=[:gs]),
            () -> rk_design_binder(rk; resample_groups=[:gs])(design),
            () -> reprocess(RKBRMI(RM.completed_grouped(TRAIN), state), design;
                resample_groups=[:gs]))
        @test_throws "`mi(xm)` needs its missing entries in the fit's rows" replay()
    end
    # A state opened for the new groups is a model of the design's rows.
    own = RKBRMI(RM.completed_grouped(design), state; resample_groups=[:gs])
    @test rk_bound_data(own).xm_present == .!ismissing.(design.xm)
    @test brm_fitted_state(own).fits[(:missing_rows, :xm)].rows == [1, 4]
    # Its own replays are compared with its rows, not with those of the fit.
    @test rk_bound_data(reprocess(own, design; resample_groups=[:gs])).xm_present ==
        rk_bound_data(own).xm_present
    moved = merge(rows_of(TRAIN, [1, 4, 2, 8, 5]), (; design.gs))
    @test_throws "`mi(xm)` needs its missing entries in the fit's rows" reprocess(own, moved;
        resample_groups=[:gs])
    # The rows are no preprocessing: identities of a fit do not depend on them.
    @test !any(key -> first(key) === :missing_rows, keys(BRM._rk_recorded_fits(rk)))
end

@stestset "an R2D2 budget keeps the training column variances" begin
    # Rows 2:5 have other variances; the prior must be the fitted one.
    rk = check_frozen(RM.shrunk, 2:5)
    u = point(rk)
    replay = reprocess(rk, rows_of(TRAIN, 2:5))
    prior(rk) = Base.invokelatest(ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, keys(rk_bound_data(rk))...), want=(:prior,),
        bound=rk_bound_data(rk)), u)
    @test only(prior(replay)) == only(prior(rk))
end

@stestset "a same-group replay keeps the fitted group effects" begin
    # Rows 3 and 6 hold only group `c`, a single subject or two in another order.
    check_frozen(RM.grouped, [3, 6])
    rk = RKBRMI(RM.pk(PK))
    u = point(rk)
    conc = graph_value(rk, :conc, u)
    for subjects in ([2], [4, 1])
        replay = reprocess(rk, rows_of(PK, subjects))
        @test graph_value(replay, :conc, u) ≈ pk_reads(conc, subjects) atol=1e-12 rtol=1e-12
        @test isfinite(density(replay, u))
    end
    @test density(reprocess(rk, PK), u) == density(rk, u)
    @test_throws "not a training level" reprocess(rk,
        merge(rows_of(PK, [2]), (; subject=["zzz"])))
    # A new read grid and dose for in-sample subjects, without responses: the
    # cell runs on the new times with each subject's fitted clearance.
    log_CL = graph_value(rk, :log_CL, u)
    grid = [[0.1, 0.2, 3.0, 6.0, 9.0], [0.5]]
    design = merge(without(rows_of(PK, [3, 1]), :y), (; t=grid, dose=[50.0, 75.0]))
    expected = reduce(vcat, [dose .* exp.(-exp(log_CL[j]) .* t)
        for (j, dose, t) in zip([3, 1], design.dose, grid)])
    @test graph_value(reprocess(rk, design), :conc, u) ≈ expected atol=1e-12 rtol=1e-12
end

@stestset "resample_groups: new subjects take caller-supplied effects" begin
    rk = RKBRMI(RM.pk(PK))
    u = point(rk)
    conc = graph_value(rk, :conc, u)
    b = graph_value(rk, :b_p_subject, u)       # one row per training subject
    level(s) = findfirst(==(s), sort(PK.subject))
    # Subjects' covariates and reads under new labels, with their fitted
    # effects. The binder's inputs keep the fit's level set of `subject`, so a
    # draw of the fit is read in the fit's layout whatever the number of new
    # subjects (snag `rk-replay-with-r-bf059724`).
    binder = rk_design_binder(rk; resample_groups=[:subject])
    for (rows, labels) in (([2], ["new"]), ([4, 2], ["n1", "n2"]))
        design = merge(rows_of(PK, rows), (; subject=labels))
        bound = binder(design)
        query = ReactiveKernels.prepare(rk.model.spec;
            have=(:unconstrained, :b_p_subject, keys(bound)...), want=(:conc,), bound)
        value = Base.invokelatest(query, u, b[level.(PK.subject[rows]), :])
        value = value isa Tuple ? only(value) : value
        @test value ≈ pk_reads(conc, rows) atol=1e-12 rtol=1e-12
        # The replay is a model of its own rows: its coordinates hold the new
        # subjects' draws, so a draw of the fit has no density there. The
        # refusal names both lengths: four coordinates and one per subject.
        @test_throws "length 9 ≠ layout total $(4 + length(rows))" density(
            reprocess(rk, design; resample_groups=[:subject]), u)
    end
end

@stestset "resample_groups: generated effects feed a design without responses" begin
    rk = RKBRMI(RM.pk(PK))
    u = point(rk)
    U = reshape(u, :, 1)
    binder = rk_design_binder(rk; resample_groups=:subject)
    rows = [4, 2]
    labels = (; subject=["n2", "n1"])
    draws = rk_new_population_effects(binder, labels, U; seed=19)
    effects = draws.b_p_subject[:, :, 1]
    @test size(effects) == (2, 1)
    # Keep the fitted covariate contribution and replace the old subjects'
    # intercepts. Rows visit the new levels in reverse order.
    fitted = graph_value(rk, :b_p_subject, u)
    log_CL = graph_value(rk, :log_CL, u)[rows] .- fitted[rows, 1] .+ effects[[2, 1], 1]
    design = merge(without(rows_of(PK, rows), :y), labels)
    changed = merge(design, (; dose=[50.0, 75.0], t=[[0.1, 0.2, 3.0], [0.5]]))
    for schedule in (design, changed)
        @test rk_new_population_effects(binder, schedule, U; seed=19) == draws
        bound = binder(schedule)
        query = ReactiveKernels.prepare(rk.model.spec;
            have=(:unconstrained, :b_p_subject, keys(bound)...), want=(:conc,), bound)
        value = Base.invokelatest(query, u, effects)
        actual = value isa Tuple ? only(value) : value
        expected = reduce(vcat, [dose .* exp.(-exp(level) .* t)
            for (dose, level, t) in zip(schedule.dose, log_CL, schedule.t)])
        @test actual ≈ expected atol=1e-12 rtol=1e-12
    end
end

@stestset "a grouping whose levels are not frozen is refused" begin
    rk = RKBRMI(RM.membership(TRAIN))
    @test_throws "do not freeze their group levels" reprocess(rk, rows_of(TRAIN, 2:5))
end

@stestset "latent values of the training rows are refused" begin
    # Same row count, other rows: the coordinates match, the latents do not.
    @test_throws "latent values of the training rows" reprocess(
        RKBRMI(RM.exact_gp(TRAIN)), rows_of(TRAIN, reverse(1:N)))
end

@stestset "an unseen level is refused" begin
    rk = RKBRMI(RM.string_factor(TRAIN))
    @test_throws "not a training level" reprocess(rk,
        merge(rows_of(TRAIN, [1, 2]), (; gs=["a", "zzz"])))
end

@stestset "a design without responses predicts the same values" begin
    # The replay binds `y` without values, so each authored value equals the
    # with-`y` replay's, and the fit's at those rows; one program, so the
    # location query prepares too.
    for (build, rows) in ((RM.string_factor, [3, 6]), (RM.monotonic, [7]),
            (RM.fitted_constant, 2:5), (RM.zscaled, 2:5), (RM.zscaled, [7]),
            (RM.grouped, [3, 6]), (RM.smooth, [7]), (RM.thin_plate, 2:5),
            (RM.shrunk, 2:5), (RM.censored_below, 2:5))
        rk = RKBRMI(build(TRAIN))
        u = point(rk)
        design = rows_of(TRAIN, rows)
        replay = reprocess(rk, without(design, :y))
        @test replay.model === rk.model
        mu = graph_value(reprocess(rk, design), :mu, u)
        @test graph_value(replay, :mu, u) == mu
        @test mu ≈ graph_value(rk, :mu, u)[rows] atol=1e-12 rtol=1e-12
        observations = BRM._rk_observation_values(BRM._rk_observation_query(replay), u)
        @test observations.y.location == mu
        check_no_density(replay, u)
    end
    # One array of reads per subject: `conc` follows each subject's `t`.
    for build in (RM.pk_censored, RM.pk)
        rk = RKBRMI(build(PK))
        u = point(rk)
        conc = graph_value(rk, :conc, u)
        for subjects in ([2], [4, 1])
            design = rows_of(PK, subjects)
            replay = reprocess(rk, without(design, :y))
            replayed = graph_value(replay, :conc, u)
            @test replayed == graph_value(reprocess(rk, design), :conc, u)
            @test replayed ≈ pk_reads(conc, subjects) atol=1e-12 rtol=1e-12
            check_no_density(replay, u)
        end
    end
    # Long-format reads: the rows follow each subject's `obs_subject` reads.
    rk = RKBRMI(RM.reads_in_cell(READS))
    u = point(rk)
    log_k = Dict(zip(READS.subject, graph_value(rk, :log_k, u)))
    for keep in (["c"], ["c", "a"])
        design = reads_of(keep)
        replay = reprocess(rk, without(design, :y))
        loc = graph_value(replay, :loc, u)
        @test loc == graph_value(reprocess(rk, design), :loc, u)
        # Each subject's curve, at the clearance the fit gives that subject.
        @test loc ≈ [exp(-exp(log_k[s]) * t) for s in keep
            for (r, t) in zip(design.obs_subject, design.obs_time) if r == s] atol=1e-12 rtol=1e-12
        check_no_density(replay, u)
    end
    # New subjects without responses take caller-supplied effects, at a draw of
    # the fit through the binder's inputs.
    rk = RKBRMI(RM.pk(PK))
    u = point(rk)
    b = graph_value(rk, :b_p_subject, u)
    bound = rk_design_binder(rk; resample_groups=[:subject])(
        without(merge(rows_of(PK, [2]), (; subject=["new"])), :y))
    query = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, :b_p_subject, keys(bound)...), want=(:conc,), bound)
    s2 = findfirst(==("s2"), sort(PK.subject))
    value = Base.invokelatest(query, u, b[s2:s2, :])
    value = value isa Tuple ? only(value) : value
    @test value ≈ pk_reads(graph_value(rk, :conc, u), [2]) atol=1e-12 rtol=1e-12
    # Bounded responses: on the value route, planning used to compare the
    # omitted response with its bounds (snag `rk-replay-needs-7743e9a6`).
    for (build, route) in ((RM.censored_assigned, BRM._RKValuePlan),
            (RM.truncated_assigned, BRM._RKValuePlan), (RM.interval_assigned, BRM._RKValuePlan),
            (RM.censored_gathered_t, BRM._RKValuePlan),
            (RM.censored_formula_scaled, BRM._RKValuePlan),
            (RM.truncated_formula, BRM._RKStructuralPlan),
            (RM.interval_formula, BRM._RKStructuralPlan))
        rk = RKBRMI(build(bounded_rows(1:N)))
        @test rk.plan isa route
        u = point(rk)
        mu = graph_value(rk, :mu, u)
        for rows in (2:5, [7])
            design = bounded_rows(rows)
            replay = reprocess(rk, without(design, :y))
            @test replay.model === rk.model
            replayed = graph_value(replay, :mu, u)
            @test replayed == graph_value(reprocess(rk, design), :mu, u)
            @test replayed ≈ mu[rows] atol=1e-12 rtol=1e-12
            check_no_density(replay, u)
        end
    end
    # New table rows at a draw of the fit: the binder's inputs without `y` give
    # the values the inputs with `y` give.
    rk = RKBRMI(RM.censored_gathered_t(bounded_rows(1:N)))
    u = point(rk)
    design = bounded_rows([2, 3]; grp=["new1", "new2", "new3", "new4"])
    values = map((without(design, :y), design)) do d
        bound = rk_design_binder(rk; resample_groups=[:grp])(d)
        query = ReactiveKernels.prepare(rk.model.spec;
            have=(:unconstrained, :b_grp, keys(bound)...), want=(:level, :mu), bound)
        Base.invokelatest(query, u, reshape([0.3, -0.2, 0.1, 0.4], 4, 1))
    end
    @test first(values) == last(values)
    # A fit's response is still checked against its bounds on both routes.
    @test_throws "outside its bounds" RKBRMI(RM.censored_assigned(
        merge(bounded_rows(1:N), (; y=fill(-1.0, N)))))
    @test_throws "requires response < upper" RKBRMI(RM.interval_formula(
        merge(bounded_rows(1:N), (; hi=BOUNDED.y .- 1.0))))
    # Even without y, BRM checks that the bounds broadcast with the location.
    # RKPPL checks the values of a matching column.
    rk = RKBRMI(RM.censored_assigned(TRAIN))
    design = without(rows_of(TRAIN, 2:5), :y)
    err = try
        reprocess(rk, merge(design, (; lo=[-0.5, -0.5])))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("the arguments of `censored` have 4 entries and 2 entries, which do not line up",
        sprint(showerror, err))
    @test_throws ReactiveKernelsPPL.ContractValidationError graph_value(
        reprocess(rk, merge(design, (; lo=fill(NaN, 4)))), :mu, point(rk))
    # Other data stay required.
    @test_throws "has no column `x`" reprocess(RKBRMI(RM.zscaled(TRAIN)),
        without(without(rows_of(TRAIN, 2:5), :y), :x))
end

@stestset "ordered and weighted responses: a design without them predicts the same values" begin
    # Planning used to read these responses' values: the ordered level count
    # and the weights' row count (todo `1u6wzfy`). Both are the fit's now.
    for (build, response, want, past) in (
            (RM.ordered, :k, :eta, "outside the fitted levels 1..3"),
            (RM.ordered_authored, :k, :loc, "beyond its fitted levels"),
            (RM.weighted_normal, :y, :mu, nothing))
        rk = RKBRMI(build(LEVELED))
        u = point(rk)
        full = graph_value(rk, want, u)
        for rows in (2:5, [7], [3, 6])
            design = rows_of(LEVELED, rows)
            replay = reprocess(rk, without(design, response))
            @test replay.model === rk.model
            replayed = graph_value(replay, want, u)
            @test replayed == graph_value(reprocess(rk, design), want, u)
            @test replayed ≈ full[rows] atol=1e-12 rtol=1e-12
            check_no_density(replay, u; response)
        end
        past === nothing && continue
        # The level count is the fit's: outcomes that miss a level bind to the
        # fitted program, and one past the fitted levels is refused.
        @test isfinite(density(reprocess(rk, rows_of(LEVELED, [1, 4])), u))
        @test_throws past reprocess(rk, merge(rows_of(LEVELED, 2:3), (; k=[2, 4])))
    end
    # Counts are compared with their trials only where the design has counts.
    counted = (; x=[-1.0, 0.2, 0.9], n=[10, 12, 8], k=[3, 5, 2])
    for law in ("Binomial.(n, p)", "Binomial.(10, p)", "BetaBinomial2.(n, p, 4.0)")
        rk = RKBRMI(brm(counted, "logit(p) ~ 1 + x\nk .~ $law"; mod=@__MODULE__))
        u = point(rk)
        design = merge(rows_of(counted, 1:2), (; k=[1, 2]))
        replay = reprocess(rk, without(design, :k))
        p = graph_value(replay, :p, u)
        @test p == graph_value(reprocess(rk, design), :p, u)
        @test p ≈ graph_value(rk, :p, u)[1:2] atol=1e-12 rtol=1e-12
        check_no_density(replay, u; response=:k)
        @test_throws "exceeds its trials" reprocess(rk, merge(design, (; k=[1, 13])))
    end
    # Not yet: a response whose levels the graph codes (`k =
    # brm_prepared_indices(k_raw, …)`). Planning the replay reads its values and
    # refuses a design without them, by name (todo `1b50lkf`). Past that, BRM
    # lowers each binding afresh, and lowering a design that omits `k_raw` is RK
    # todo `120ic2x`. Any other error fails here.
    for (build, want) in ((RM.ordinal_cumulative, :eta), (RM.categorical_logit, :e2))
        rk = RKBRMI(build(LEVELED))
        u = point(rk)
        design = rows_of(LEVELED, 1:9)
        expected = graph_value(reprocess(rk, design), want, u)
        @test expected ≈ graph_value(rk, want, u)[1:9] atol=1e-12 rtol=1e-12
        replayed = try
            graph_value(reprocess(rk, without(design, :k)), want, u)
        catch err
            @test occursin("omits response `k`, which this model reads while planning",
                sprint(showerror, err))
            nothing
        end
        @test_broken replayed !== nothing
        # Once it replays, its values are the ones with the response.
        replayed === nothing || @test replayed == expected
    end
end

@stestset "freeze_constants=false rebuilds on the new data" begin
    rk = RKBRMI(RM.fitted_constant(TRAIN))
    design = rows_of(TRAIN, 2:7)
    fresh = reprocess(rk, design; freeze_constants=false)
    own = RKBRMI(RM.fitted_constant(design))
    u = point(own)
    @test fresh.model !== rk.model
    @test density(fresh, u) == density(own, u)
end

@stestset "a replay binds the fit's translated program" begin
    # Translation (emission, definitions, lowering) is per program and
    # binding per data (snag `rk-bound-data-re-ddd101cb`): a replay shares the
    # fit's program and binds only its own data, once, for every query.
    ext = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)
    fresh(rk) = ext._rk_translated_plan(rk.plan).columns
    for build in (RM.pk, RM.pk_provided)
        rk = RKBRMI(build(PK))
        u = point(rk)
        conc = graph_value(rk, :conc, u)
        for (design, groups) in ((rows_of(PK, [4, 1]), ()),
                (without(merge(rows_of(PK, [2]), (; subject=["new"])), :y), [:subject]))
            replay = reprocess(rk, design; resample_groups=groups)
            @test replay.program === rk.program
            @test ext._rk_program(replay) === ext._rk_program(rk)
            bound = rk_bound_data(replay)
            columns = fresh(replay)
            # An omitted response binds as RKPPL's absent stand-in, whose
            # values nothing can read, so it is compared by its cells: from
            # RKPPL 0.1.354 it holds one vector cell per subject (rkppl-use
            # §14, "Arrays per index"), where the translation holds one flat
            # absent column. This cell is not dotted (`y[i] ~`), so RKPPL
            # sizes its cells from no data: only their count and rank count.
            omitted = haskey(design, :y) ? () : (:y,)
            @test Set(keys(bound)) == Set(keys(columns))
            @test isequal(Dict(k => v for (k, v) in pairs(bound) if !(k in omitted)),
                Dict(k => v for (k, v) in columns if !(k in omitted)))
            for name in omitted
                @test length(bound[name]) == length(design.subject)
                @test all(cell -> ndims(cell) == 1, bound[name])
            end
            @test rk_bound_data(replay) === bound
        end
        # The provider runs once per emission: the fit's, and each replay's own
        # (its program check). Binding a replay's data emits nothing.
        before = RM.CURVE_EMISSIONS[]
        replay = reprocess(rk, rows_of(PK, [4, 1]))
        emitted = before + (build === RM.pk_provided)
        @test RM.CURVE_EMISSIONS[] == emitted
        @test graph_value(replay, :conc, u) ≈ pk_reads(conc, [4, 1]) atol=1e-12 rtol=1e-12
        @test isfinite(density(replay, u))
        @test RM.CURVE_EMISSIONS[] == emitted
        @test density(reprocess(rk, PK), u) == density(rk, u)
    end
    # Another callable object under the same name: the replay translates its
    # own program, with its own callables.
    rk = RKBRMI(RM.pk_fresh_leaf(PK))
    u = point(rk)
    replay = reprocess(rk, rows_of(PK, [4, 1]))
    @test replay.program !== rk.program
    # A fresh translation supplies the data columns. The graph also takes
    # the helper captured by this replay, which changes on every emission.
    bound, columns = rk_bound_data(replay), fresh(replay)
    inputs = ReactiveKernelsPPL.bound_inputs(rk_bound_plan(replay))
    @test isequal(Dict(pairs(bound)), merge(Dict{Symbol,Any}(pairs(inputs)), columns))
    helper = ext._rk_program(replay).definitions.fresh_leaf
    @test helper !== ext._rk_program(rk).definitions.fresh_leaf
    @test any(name -> bound[name] === helper, setdiff(keys(bound), keys(columns)))
    @test graph_value(replay, :conc, u) ≈
        pk_reads(graph_value(rk, :conc, u), [4, 1]) atol=1e-12 rtol=1e-12
end
