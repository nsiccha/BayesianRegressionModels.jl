# test/rk_design_binder.jl — the graph inputs of new designs, built once per
# fit (snag `a-blessed-rk-sho-02370c78`; design decision `1x2h909`).
#
# `rk_design_binder(rk; resample_groups)` replays the first design of each kind
# in full and binds every later one into that replay's lowered program. Oracle:
# its inputs are those of `rk_bound_data(reprocess(rk, design; …))`, its graph
# values equal theirs, a later design emits no program, and a design
# `reprocess` refuses is refused with the same error. Public synthetic models
# only.
#
# Run: julia --startup-file=no --project=test test/rk_design_binder.jl

include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random

module BinderModels
using BayesianRegressionModels, Distributions
using StanBlocks
function curve(t, dose_time, dose_amount, log_k, log_V, log_F, baseline)
    k, V = exp(log_k), exp(log_V)
    shift = isempty(baseline) ? 0.0 : sum(baseline) / length(baseline)
    map(t) do ti
        c = 0.0
        for (j, td) in enumerate(dose_time)
            ti > td && (c += exp(log_F[j]) * dose_amount[j] / V * exp(-k * (ti - td)))
        end
        c + shift
    end
end
# Subject predictors with a correlated block, dose-row and baseline-row
# predictors joined to their subject, and a per-subject cell.
pk(d) = @brm d begin
    sigma ~ Exponential(1)
    log_k ~ 1 + zscale(weight) + (1 | p | subject)
    log_V ~ 1 + diseased + (1 | p | subject)
    log_F ~ 0 + vessel + mo(diet)
    baseline ~ 0 + hsgp(base_time; k=5, domain=(-1.5, 1.5))
    effect(log_k, Intercept) ~ Normal(0, 1)
    effect(log_V, Intercept) ~ Normal(0, 1)
    effect(log_F, :) ~ Normal(0, 0.5)
    sd(:, p) ~ Exponential(1)
    doses = groups(dose_subject => subject)
    bases = groups(base_subject => subject)
    @plate for i in eachindex(log_k)
        mu = curve(t[i], dose_time[i], dose_amount[i], log_k[i], log_V[i],
            log_F[doses[i]], baseline[bases[i]])
        y[i] .~ censored.(Normal.(mu, sigma), lloq[i], nothing)
        conc[i] = mu
    end
end
# Dose rows read in dose order (`order=dose_rank`), whatever order a design
# lists them in.
function ordered_curve(t, dose_time, log_k, log_F)
    k = exp(log_k)
    map(t) do ti
        c = 0.0
        for (j, td) in enumerate(dose_time)
            ti > td && (c += exp(log_F[j] - k * (ti - td)))
        end
        c
    end
end
pk_ordered(d) = @brm d begin
    sigma ~ Exponential(1)
    log_k ~ 1 + (1 | subject)
    log_F ~ 0 + vessel
    effect(log_k, Intercept) ~ Normal(0, 1)
    effect(log_F, :) ~ Normal(0, 0.5)
    doses = groups(dose_subject => subject; order=dose_rank)
    @plate for i in eachindex(log_k)
        mu = ordered_curve(t[i], dose_time[i], log_k[i], log_F[doses[i]])
        y[i] .~ Normal.(mu, sigma)
        conc[i] = mu
    end
end
# A cell whose only per-subject reads are grouped reads: dose rows and flat
# long-format observation rows joined to their subject, no vector per subject.
flat_pk(d) = @brm d begin
    sigma ~ Exponential(1)
    log_CL ~ 1 + weight + (1 | p | subject)
    log_V ~ 1 + (1 | p | subject)
    log_F ~ 0 + log_dose
    effect(log_CL, Intercept) ~ Normal(0, 1)
    effect(log_V, Intercept) ~ Normal(0, 1)
    effect(log_F, :) ~ Normal(0, 0.5)
    sd(:, p) ~ Exponential(1)
    doses = groups(dose_subject => subject)
    obs = groups(obs_subject => subject)
    @plate for i in eachindex(log_CL)
        dose = sum(exp.(log_F[doses[i]]))
        loc[i] = dose / exp(log_V[i]) .* exp.(-exp(log_CL[i]) .* obs_time[obs[i]])
        y[obs[i]] ~ normal(loc[i], sigma)
    end
end
# `flat_pk` reading two columns through each binding: the dose amounts and the
# event-axis `log_F`, the observation times and scales.
flat_pk_two(d) = @brm d begin
    sigma ~ Exponential(1)
    log_CL ~ 1 + weight + (1 | p | subject)
    log_V ~ 1 + (1 | p | subject)
    log_F ~ 0 + log_dose
    effect(log_CL, Intercept) ~ Normal(0, 1)
    effect(log_V, Intercept) ~ Normal(0, 1)
    effect(log_F, :) ~ Normal(0, 0.5)
    sd(:, p) ~ Exponential(1)
    doses = groups(dose_subject => subject)
    obs = groups(obs_subject => subject)
    @plate for i in eachindex(log_CL)
        dose = sum(dose_amount[doses[i]] .* exp.(log_F[doses[i]]))
        loc[i] = dose / exp(log_V[i]) .* exp.(-exp(log_CL[i]) .* obs_time[obs[i]]) .*
            obs_scale[obs[i]]
        y[obs[i]] ~ normal(loc[i], sigma)
    end
end
# A flat model: a string factor, an automatic HSGP interval and a zscale.
flat(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + g + hsgp(x; k=5) + zscale(z)
    y .~ Normal.(mu, sigma)
end
fitted_constant(d) = @brm d begin
    sigma ~ Exponential(1)
    xbar = constant(mean(x))
    b ~ Normal(0, 1)
    mu = b * (x .- xbar)
    y .~ Normal.(mu, sigma)
end
# A weighted likelihood and an ordered outcome: their weights and outcomes
# bind as the design holds them.
weighted_normal(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + zscale(z)
    y .~ weighted.(Normal.(mu, sigma), fweights(n))
end
ordered(d) = @brm d begin
    eta ~ 0 + zscale(z)
    k .~ OrderedLogistic.(eta)
end
ordered_authored(d) = @brm d begin
    slope ~ 0 + zscale(z)
    bias ~ Normal(0, 1)
    loc = slope .+ bias
    k .~ OrderedLogistic.(loc)
end
# HSGPs over masked rows: the mask and the masked axis are graph values of the
# bound `keep` and `x` columns.
masked(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x; k=5, rows=keep)
    y .~ Normal.(mu, sigma)
end
masked_periodic(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x; k=2, cov=:periodic, period=4.0, rows=keep)
    y .~ Normal.(mu, sigma)
end
# Data-only definitions used by validation are read through the bound program.
pack_rows(x, key) = hcat(x .+ 0.25, key)
pack_rows(x::AbstractVector{<:AbstractVector}, key) =
    pack_rows(reduce(vcat, x), reduce(vcat, [fill(k, length(v)) for (k, v) in zip(key, x)]))
derived_rows(d) = @brm d begin
    packed = pack_rows(x, raw_key)
    axis = packed[:, 1]
    key = packed[:, 2]
    m ~ 1 + (1 | group)
    h ~ 0 + hsgp(axis; k=4, domain=(-2.0, 2.0))
    rows = groups(key => group)
    @plate for i in eachindex(m)
        total[i] = m[i] + sum(h[rows[i]])
        y[i] ~ Normal(total[i], 1.0)
    end
end
derived_key(d) = @brm d begin
    key = copy(raw_key)
    rank = copy(raw_rank)
    m ~ 1 + (1 | group)
    rows = groups(key => group; order=rank)
    @plate for i in eachindex(m)
        total[i] = m[i] + sum(x[rows[i]])
        y[i] ~ Normal(total[i], 1.0)
    end
end
missing_axis(x) = Union{Missing,Float64}[isnan(v) ? missing : v for v in x]
derived_masked(d) = @brm d begin
    axis = missing_axis(x)
    mask = copy(keep)
    mu ~ 0 + hsgp(axis; k=4, domain=(-2.0, 2.0), rows=mask)
    y .~ Normal.(mu, 1.0)
end
derived_masked_fitted(d) = @brm d begin
    axis = missing_axis(x)
    mask = copy(keep)
    mu ~ 0 + hsgp(axis; k=4, rows=mask)
    y .~ Normal.(mu, 1.0)
end
derived_factor(d) = @brm d begin
    level = copy(g)
    mu ~ 1 + factor(level)
    y .~ Normal.(mu, 1.0)
end
derived_monotonic(d) = @brm d begin
    level = copy(g)
    mu ~ 1 + mo(level)
    y .~ Normal.(mu, 1.0)
end
derived_weighted(d) = @brm d begin
    weight = copy(n)
    mu ~ 1 + x
    y .~ weighted.(Normal.(mu, 1.0), fweights(weight))
end
# An areal field: its graph is fitted from the training areas and edges.
areal(d) = @brm d begin
    mu ~ 1 + car(area; edges=(from, to), type=:bym2)
    effect(mu, Intercept) ~ Normal(0, 1)
    y .~ Normal.(mu, 1.0)
end
# A cell whose curve a callable-source provider claims as an RK graph,
# counting its emissions: one per planned program.
import BayesianRegressionModels: _rk_callable_source!
using ReactiveKernels
dosed_curve(t, dose, log_k) = [dose * exp(-exp(log_k) * ti) for ti in t]
const EMISSIONS = Ref(0)
function _rk_callable_source!(definitions, bindings, entry, ::typeof(dosed_curve))
    EMISSIONS[] += 1
    push!(definitions, :(ReactiveKernels.@kernel $entry(t, dose, log_k) = begin
        k = exp(log_k)
        reads = ReactiveKernels.plate(eachindex(t)) do j
            dose * exp(-k * t[j])
        end
        return reads
    end))
    :done
end
provided(d) = @brm d begin
    sigma ~ Exponential(1)
    log_k ~ 1 + zscale(weight) + (1 | p | subject)
    effect(log_k, Intercept) ~ Normal(0, 1)
    sd(:, p) ~ Exponential(1)
    @plate for i in eachindex(log_k)
        conc[i] = dosed_curve(t[i], dose[i], log_k[i])
        y[i] ~ normal(conc[i], sigma)
    end
end
# A submodel hook scaling its column by two keyword constants, written into
# `data` (which the binder cannot tell from design data) or emitted as a
# statement of the program.
import BayesianRegressionModels: _rk_submodel_rhs!
function data_scaled end
function statement_scaled end
function _rk_scaled!(statements, data, target, rhs; as_data)
    x = name(only(getargs(rhs)))
    key = Symbol(target, :_scales)
    scales = Float64[getkwargs(rhs).lo, getkwargs(rhs).hi]
    as_data ? (data[key] = scales) :
        push!(statements, :($key = $(Expr(:vect, scales...))))
    push!(statements, :($target = $x .* $key[1] .+ $key[2]))
    :done
end
_rk_submodel_rhs!(definitions, statements, data, bindings, target::Symbol,
    ::typeof(data_scaled), rhs) = _rk_scaled!(statements, data, target, rhs; as_data=true)
_rk_submodel_rhs!(definitions, statements, data, bindings, target::Symbol,
    ::typeof(statement_scaled), rhs) = _rk_scaled!(statements, data, target, rhs; as_data=false)
hooked_data(d) = @brm d begin
    b ~ Normal(0, 1)
    loc ~ data_scaled(x; lo=0.5, hi=2.0)
    mu = loc .+ b
    y .~ Normal.(mu, 0.8)
end
hooked_statement(d) = @brm d begin
    b ~ Normal(0, 1)
    loc ~ statement_scaled(x; lo=0.5, hi=2.0)
    mu = loc .+ b
    y .~ Normal.(mu, 0.8)
end
# One model per value the program fits from the training data alone.
thin_plate(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + s(x)
    y .~ Normal.(mu, sigma)
end
tensor(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + t2(x, z; k=(4, 4))
    y .~ Normal.(mu, sigma)
end
interval(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x; k=5)
    y .~ Normal.(mu, sigma)
end
binding_smooth(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x; k=4) + (1 | g)
    y .~ Normal.(mu, sigma)
end
binding_linear(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 | g)
    y .~ Normal.(mu, sigma)
end
zscaled(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + zscale(x)
    y .~ Normal.(mu, sigma)
end
shrunk(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + g + (1 | h)
    effect(mu, :) ~ r2d2(R2=Beta(1, 1), tau_bsv=0.5, alpha=1)
    y .~ Normal.(mu, sigma)
end
grouped(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + (1 | h)
    y .~ Normal.(mu, sigma)
end
end
const BM = BinderModels

# A PK design: `n` subjects with `reads` read times each, three doses and two
# baseline rows per subject.
function pk_data(rng, n, reads; labels=["s$(j)" for j in 1:n], responses=true)
    doses, bases = 3, 2
    data = (; subject=labels, weight=50 .+ 40 .* rand(rng, n),
        diseased=Float64.(rand(rng, 0:1, n)),
        t=[sort!(48 .* rand(rng, reads)) for _ in 1:n],
        lloq=[fill(0.01, reads) for _ in 1:n],
        dose_time=[[0.0, 12.0, 24.0] for _ in 1:n],
        dose_amount=[fill(100.0, doses) for _ in 1:n],
        dose_subject=repeat(labels; inner=doses),
        vessel=Float64.(rand(rng, 0:1, n * doses)),
        diet=categorical(rand(rng, 1:3, n * doses); levels=1:3, ordered=true),
        base_subject=repeat(labels; inner=bases),
        base_time=repeat([-1.0, 1.0], n))
    responses || return data
    merge(data, (; y=[0.02 .+ abs.(randn(rng, reads)) for _ in 1:n]))
end
# Three dose rows per subject, listed out of dose order.
function ordered_data(rng, n, reads; labels=["s$(j)" for j in 1:n], responses=true)
    data = (; subject=labels, t=[sort!(48 .* rand(rng, reads)) for _ in 1:n],
        dose_time=[[0.0, 12.0, 24.0] for _ in 1:n],
        dose_subject=repeat(labels; inner=3),
        dose_rank=reduce(vcat, [shuffle(rng, 1:3) for _ in 1:n]),
        vessel=Float64.(rand(rng, 0:1, 3n)))
    responses || return data
    merge(data, (; y=[0.02 .+ abs.(randn(rng, reads)) for _ in 1:n]))
end
# Two dose rows per subject and three observation rows per subject, the
# observations listed subject after subject in turn.
function flat_pk_data(rng, n; labels=["s$(j)" for j in 1:n], responses=true)
    data = (; subject=labels, weight=60 .+ 30 .* rand(rng, n),
        dose_subject=repeat(labels; inner=2), log_dose=log.(1 .+ rand(rng, 2n)),
        obs_subject=repeat(labels, 3), obs_time=repeat([0.5, 1.0, 2.0]; inner=n))
    responses || return data
    merge(data, (; y=0.1 .+ rand(rng, 3n)))
end
flat_data(rng, n) = (; x=collect(range(0.3, 4.1; length=n)) .+ 0.01 .* rand(rng, n),
    g=["a", "b", "c"][mod1.(1:n, 3)], z=cos.(1:n) .+ rand(rng, n),
    keep=[isodd(i) || i > 8 for i in 1:n], y=randn(rng, n))
without(data, name) = NamedTuple{filter(!=(name), keys(data))}(data)
# Frequency weights and an ordered outcome with three levels.
leveled_data(rng, rows) = merge(flat_data(rng, rows),
    (; n=rand(rng, 1:3, rows), k=[1, 2, 3][mod1.(1:rows, 3)]))

absent(v) = occursin("Absent", string(nameof(typeof(v))))
same(a, b) = typeof(a) == typeof(b) && (absent(a) ?
    all(f -> isequal(getfield(a, f), getfield(b, f)), fieldnames(typeof(a))) : isequal(a, b))
same_inputs(x, y) = Set(keys(x)) == Set(keys(y)) && all(n -> same(x[n], y[n]), keys(y))

point(rk) = collect(range(-0.6, 0.8; length=rk.model.layout.total))
function graph_value(rk, inputs, want, runtime...; u=point(rk))
    names = first.(runtime)
    query = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, names..., keys(inputs)...), want=(want,), bound=inputs)
    value = Base.invokelatest(query, u, last.(runtime)...)
    value isa Tuple ? only(value) : value
end

# Every design binds to what the planned replay binds, and its graph value is
# the planned replay's. With `resample_groups` the binder's inputs hold the
# fit's level set of each resampled grouping, so a draw of the fit keeps the
# fit's coordinates, while the planned replay is a model of its own rows (snag
# `rk-replay-with-r-bf059724`). With the new levels' effects given, its value at
# that draw, carried onto its own coordinates by name, is the binder's.
# Frozen definitions added for caching are internal to the binder's plan;
# they do not add public inputs beside the replay's and the fit's level sets.
function as_planned(binder, inputs, replay; omitted=())
    planned = merge(rk_bound_data(replay), binder.levels.values)
    same_inputs(inputs, Base.structdiff(planned, NamedTuple{omitted}))
end
function check_binder(rk, designs; resample_groups=(), want, runtime=d -> (), omitted=())
    binder = rk_design_binder(rk; resample_groups)
    for design in designs
        inputs = binder(design)
        replay = reprocess(rk, design; resample_groups)
        planned = rk_bound_data(replay)
        @test as_planned(binder, inputs, replay; omitted)
        # A column type change gives reprocess its own graph. The binder
        # must still supply a cut of the original fit's graph.
        @test graph_value(rk, inputs, want, runtime(design)...) ≈
            graph_value(replay, planned, want, runtime(design)...; u=own_point(rk, replay)) atol=1e-12
    end
    binder
end
# The fit's draw `point(rk)` on the replay's own coordinates: shared names keep
# their values, a new level's standardized draw (which the given effects make
# unused) is zero.
function own_point(rk, replay)
    fitted, u = BRM._rk_layout_coordinate_names(rk), point(rk)
    map(BRM._rk_bound_coordinate_names(replay)) do name
        i = findfirst(==(name), fitted)
        i === nothing ? 0.0 : u[i]
    end
end

subject_effects(design) = (:b_p_subject => 0.1 .* reshape(
    collect(1.0:(2 * length(design.subject))), length(design.subject), 2),)

@stestset "derived axes and grouping keys reuse the design lowering" begin
    train = (; group=[1, 2, 3], raw_key=[1, 2, 1, 3, 2],
        raw_rank=[1., 1., 2., 1., 2.], x=[-0.8, -0.4, 0.0, 0.4, 0.8], y=zeros(3))
    designs = [(; group=[4, 5], raw_key=[4, 5, 4], raw_rank=[2., 1., 1.],
                   x=[-0.6, 0.2, 0.7], y=zeros(2)),
               (; group=[6, 8, 7], raw_key=[7, 6, 8, 6], raw_rank=[1., 2., 1., 1.],
                   x=[0.3, -0.7, 0.1, 0.8], y=zeros(3))]
    for build in (BM.derived_rows, BM.derived_key)
        rk = RKBRMI(build(train))
        binder = check_binder(rk, designs; resample_groups=[:group], want=:total,
            runtime=d -> (:b_group => reshape(0.1 .* collect(1:length(d.group)), :, 1),))
        @test length(binder.classes) == 1
        @test !occursin("replayed in full", sprint(show, binder))
        lowering = only(values(binder.classes)).lowering
        @test lowering !== nothing
        base = first(designs)
        # Repeat a changed design of the same kind: the lowering stays fixed.
        changed = merge(base, (; x=reverse(base.x)))
        @test as_planned(binder, binder(changed), reprocess(rk, changed;
            resample_groups=[:group]))
        @test only(values(binder.classes)).lowering === lowering
        if build === BM.derived_rows
            for x in ([8., 0.2, 0.7], [Inf, 0.2, 0.7])
                invalid = merge(base, (; x))
                message = isfinite(first(x)) ? "lies outside its fixed domain" :
                    "`hsgp` axes must be finite"
                @test_throws message reprocess(rk, invalid; resample_groups=[:group])
                @test_throws message binder(invalid)
            end
        else
            # Validation must preserve the replay's inputs whether RKPPL
            # materializes the derived grouping key or folds it at preparation.
            @test as_planned(binder, binder(base),
                reprocess(rk, base; resample_groups=[:group]))
            for invalid in (merge(base, (; x=base.x[1:2])),
                    merge(base, (; raw_rank=base.raw_rank[1:2])))
                message = try
                    reprocess(rk, invalid; resample_groups=[:group]); nothing
                catch err
                    sprint(showerror, err)
                end
                @test message !== nothing
                message === nothing || @test_throws message binder(invalid)
            end
        end
    end
end

@stestset "ragged inputs build a derived HSGP axis in cached binding" begin
    train = (; group=[1, 2, 3], raw_key=[1, 2, 3],
        x=[[-0.8, 0.2], [0.4], [-0.2, 0.7, 0.8]], y=zeros(3))
    designs = [(; group=[4, 5], raw_key=[4, 5], x=[[-0.6, 0.2, 0.7], [0.3]], y=zeros(2)),
               (; group=[6, 8, 7], raw_key=[7, 6, 8],
                   x=[[0.1], [-0.7, 0.3, 0.5, 0.8], [-0.1, 0.6]], y=zeros(3))]
    rk = RKBRMI(BM.derived_rows(train))
    binder = check_binder(rk, designs; resample_groups=[:group], want=:total,
        runtime=d -> (:b_group => reshape(0.1 .* collect(1:length(d.group)), :, 1),))
    @test length(binder.classes) == 1
    @test !occursin("replayed in full", sprint(show, binder))
    @test as_planned(binder, binder(first(designs)), reprocess(rk, first(designs);
        resample_groups=[:group]))
end

@stestset "derived masks and fitted levels retain replay validation" begin
    train = (; x=collect(range(-0.8, 0.8; length=12)), keep=ones(Int, 12), y=zeros(12))
    # The assignment introduces missing values on its own axis. Its raw input
    # stays numeric, and even a changed missingness pattern has the same kind.
    holes = merge(train, (; x=[train.x[1:5]; NaN; train.x[7:end]],
        keep=[ones(Int, 5); 0; ones(Int, 6)]))
    for build in (BM.derived_masked, BM.derived_masked_fitted)
        rk = RKBRMI(build(build === BM.derived_masked ? holes : train))
        base = (; x=[-0.5, NaN, 0.7], keep=[1, 0, 1], y=zeros(3))
        binder = check_binder(rk, [base, merge(base, (; x=reverse(base.x)))]; want=:mu)
        @test !occursin("replayed in full", sprint(show, binder))
        for (invalid, message) in ((merge(base, (; keep=[1, 2, 1])), "must hold Bool (or 0/1)"),
                (merge(base, (; keep=[1, 0])), "has 2 rows but the axis has 3"),
                (merge(base, (; x=[Inf, NaN, 0.7])),
                    "`hsgp` axes must be finite"),
                (merge(base, (; x=[NaN, NaN, 0.7])),
                    "missing in a row its `rows=` mask marks as carrying"))
            @test_throws message reprocess(rk, invalid)
            @test_throws message binder(invalid)
        end
    end
    for build in (BM.derived_factor, BM.derived_monotonic)
        rk = RKBRMI(build((; g=repeat(1:3; inner=4), y=zeros(12))))
        base = (; g=[1, 3, 2], y=zeros(3))
        binder = check_binder(rk, [base, merge(base, (; g=[2, 1, 3]))]; want=:mu)
        invalid = merge(base, (; g=[1, 4, 2]))
        @test_throws "not a training level" reprocess(rk, invalid)
        @test_throws "not a training level" binder(invalid)
        @test same_inputs(binder(base), rk_bound_data(reprocess(rk, base)))
    end
    rk = RKBRMI(BM.derived_weighted((; x=train.x, n=ones(12), y=train.y)))
    base = (; x=[-0.5, 0.2, 0.7], n=[1., 2., 1.], y=zeros(3))
    binder = check_binder(rk, [base, merge(base, (; n=[2., 1., 3.]))]; want=:mu)
    invalid = merge(base, (; n=[-1., 2., 1.]))
    @test_throws "nonnegative" reprocess(rk, invalid)
    @test_throws "nonnegative" binder(invalid)
end

@stestset "binder inputs are the planned replay's" begin
    rng = Xoshiro(7)
    rk = RKBRMI(BM.pk(pk_data(rng, 6, 4)))
    # New subjects, with and without responses; one design per kind is planned.
    new = [pk_data(rng, n, r; labels=["n$(j)" for j in 1:n], responses=false)
        for (n, r) in ((2, 5), (3, 2), (1, 40))]
    binder = check_binder(rk, new; resample_groups=[:subject], want=:conc,
        runtime=subject_effects)
    @test length(binder.classes) == 1
    # The resampled grouping's fitted level set is fitted too (snag
    # `rk-replay-with-r-bf059724`), and so are `mo(diet)`'s levels and simplex
    # concentration, which are inputs since `00966bf7`.
    # `baseline` is one `hsgp` term, so the term has its name; its sizes and
    # fixed domain are fit-role inputs of their own.
    @test keys(binder.fitted) == (:baseline_center_fit, :baseline_modes_fit, :baseline_width_fit,
        :mo_diet_alpha, :mo_diet_levels, :weight_fit, :subject_fit_levels)
    check_binder(rk, [pk_data(rng, 2, 3; labels=["n1", "n2"]),
        pk_data(rng, 3, 2; labels=["n1", "n2", "n3"])];
        resample_groups=[:subject], want=:conc, runtime=subject_effects)
    # The fitted subjects, their fitted effects (frozen grouping).
    check_binder(rk, [without(pk_data(rng, 2, 3; labels=["s2", "s5"]), :y),
        without(pk_data(rng, 3, 6; labels=["s1", "s3", "s6"]), :y)]; want=:conc)
    flat_rk = RKBRMI(BM.flat(flat_data(rng, 12)))
    designs = [map(v -> v[rows], without(flat_data(rng, 12), :y)) for rows in (2:5, [7], 1:9)]
    check_binder(flat_rk, designs; want=:mu)
    constant_rk = RKBRMI(BM.fitted_constant(flat_data(rng, 12)))
    binder = check_binder(constant_rk, designs; want=:mu)
    @test :xbar in keys(binder.fitted) || !(:xbar in keys(rk_bound_data(constant_rk)))
end

@stestset "fitted inputs bind once" begin
    rng = Xoshiro(11)
    rk = RKBRMI(BM.pk(pk_data(rng, 5, 4)))
    binder = rk_design_binder(rk; resample_groups=[:subject])
    design = pk_data(rng, 2, 6; labels=["n1", "n2"], responses=false)
    inputs = binder(design)
    rest = NamedTuple{Tuple(n for n in keys(inputs) if !haskey(binder.fitted, n))}(inputs)
    effects = subject_effects(design)
    once = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, first.(effects)..., keys(rest)..., keys(binder.fitted)...),
        want=(:conc,), bound=binder.fitted)
    value = Base.invokelatest(once, point(rk), last.(effects)..., values(rest)...)
    @test (value isa Tuple ? only(value) : value) == graph_value(rk, inputs, :conc, effects...)
end

@stestset "cached binding preserves inputs for a reader prepared once" begin
    train = (; x=collect(range(-1.0, 1.0; length=12)),
        g=repeat([1, 2, 3]; inner=4), y=sin.(1:12))
    for build in (BM.binding_smooth, BM.binding_linear)
        fit = RKBRMI(build(train))
        state = brm_fitted_state(fit)
        for resample in (false, true), data_free in (false, true)
            groups = resample ? (:g,) : ()
            design(n) = (; x=collect(range(-0.7; step=0.3, length=n)),
                g=resample ? collect(11:10+n) : mod1.(1:n, 3))
            first_design = design(2)
            rk = data_free ? RKBRMI(build(first_design), state; resample_groups=groups) : fit
            binder = rk_design_binder(rk; resample_groups=groups)
            first_inputs = binder(first_design)
            names = keys(first_inputs)
            rest_names = Tuple(n for n in names if !haskey(binder.fitted, n))
            effects = resample ? (:b_g,) : ()
            once = ReactiveKernels.prepare(rk.model.spec;
                have=(:unconstrained, effects..., rest_names..., keys(binder.fitted)...),
                want=(:mu,), bound=binder.fitted)
            if build === BM.binding_smooth
                @test haskey(first_inputs, :hsgp_x_basis) == data_free
                @test haskey(binder.fitted, :hsgp_x_basis) == data_free
                # The cached basis stays available internally on both paths.
                basis = BRM._rk_design_plan(binder, first_design).frozen.values.hsgp_x_basis
                @test BRM._rk_design_plan(binder, design(4)).frozen.values.hsgp_x_basis === basis
            end
            # Repeat, change rows and levels above/below the fit's three, then
            # return to the first design, all through one prepared reader.
            for d in (first_design, design(4), design(1), first_design)
                inputs = binder(d)
                replay = reprocess(rk, d; resample_groups=groups)
                @test keys(inputs) == names
                @test as_planned(binder, inputs, replay)
                rest = NamedTuple{rest_names}(inputs)
                runtime = resample ? (:b_g => reshape(0.1 .* collect(1:length(d.g)), :, 1),) : ()
                actual = Base.invokelatest(once, point(fit), last.(runtime)..., values(rest)...)
                actual = actual isa Tuple ? only(actual) : actual
                expected = graph_value(rk, rk_bound_data(replay), :mu, runtime...;
                    u=own_point(fit, replay))
                @test actual ≈ expected atol=1e-12
            end
            @test length(binder.classes) == 1
        end
    end
end

@stestset "a later design emits no program" begin
    rng = Xoshiro(3)
    train = (; subject=["s1", "s2", "s3", "s4"], weight=[60.0, 72.0, 81.0, 55.0],
        dose=[100.0, 120.0, 80.0, 100.0],
        t=[[0.5, 1.0], [0.25, 1.5, 2.0], [1.0], [0.5, 2.0]],
        y=[[1.0, 0.8], [1.2, 0.7, 0.6], [0.9], [0.6, 0.5]])
    rk = RKBRMI(BM.provided(train))
    binder = rk_design_binder(rk; resample_groups=[:subject])
    design(n) = (; subject=["n$(j)" for j in 1:n], weight=fill(70.0, n), dose=fill(100.0, n),
        t=[collect(range(0.1, 3.0; length=j + 2)) for j in 1:n])
    binder(design(2))
    before = BM.EMISSIONS[]
    for n in (1, 3, 5)
        @test as_planned(binder, binder(design(n)), reprocess(rk, design(n);
            resample_groups=[:subject]))
    end
    # Each planned replay emits once; the binder's three designs emitted nothing.
    @test BM.EMISSIONS[] == before + 3
end

@stestset "a design reprocess refuses is refused alike" begin
    rng = Xoshiro(5)
    rk = RKBRMI(BM.pk(pk_data(rng, 6, 4)))
    binder = rk_design_binder(rk; resample_groups=[:subject])
    base = pk_data(rng, 2, 3; labels=["n1", "n2"], responses=false)
    binder(base)
    function refused_alike(design, message)
        @test_throws message reprocess(rk, design; resample_groups=[:subject])
        @test_throws message binder(design)
    end
    # A baseline time past the fixed HSGP domain.
    refused_alike(merge(base, (; base_time=[2.0; base.base_time[2:end]])),
        "lies outside its fixed domain")
    # A dose row naming a subject the design does not have is read by no cell
    # (decision `0z97g0b`), on both paths.
    stray = merge(base, (; dose_subject=[base.dose_subject[1:end-1]; "zz"]))
    @test (reprocess(rk, stray; resample_groups=[:subject]); true)
    @test (binder(stray); true)
    # A dose column on another axis than its subject labels.
    refused_alike(merge(base, (; vessel=base.vessel[1:end-1])), "but `dose_subject` has 6")
    # Per-subject inputs that disagree on the subject count.
    refused_alike(merge(base, (; t=base.t[1:1])), "disagree on subject count")
    # A subject listed twice.
    refused_alike(merge(base, (; subject=["n1", "n1"])), "unique subject per row")
    # An unseen `mo` level.
    refused_alike(merge(base, (; diet=categorical([1, 2, 4, 2, 1, 2]; levels=1:4, ordered=true))),
        "not a training level")
    flat_rk = RKBRMI(BM.flat(flat_data(rng, 12)))
    flat_binder = rk_design_binder(flat_rk)
    design = map(v -> v[2:5], without(flat_data(rng, 12), :y))
    flat_binder(design)
    @test_throws "not a training level" flat_binder(merge(design, (; g=["a", "zzz", "b", "c"])))
    @test_throws "outside the fitted basis interval" flat_binder(
        merge(design, (; x=[100.0, 1.0, 2.0, 3.0])))
    # A frozen grouping's unseen label.
    frozen = rk_design_binder(rk)
    fitted = without(pk_data(rng, 2, 3; labels=["s1", "s2"]), :y)
    frozen(fitted)
    @test_throws "not one of the" frozen(merge(fitted,
        (; subject=["s1", "zz"], dose_subject=repeat(["s1", "zz"]; inner=3),
           base_subject=repeat(["s1", "zz"]; inner=2))))
end

@stestset "an ordered join is checked per design as reprocess checks it" begin
    rng = Xoshiro(17)
    rk = RKBRMI(BM.pk_ordered(ordered_data(rng, 5, 4)))
    designs = [without(ordered_data(rng, n, r; labels=labels), :y)
        for (n, r, labels) in ((2, 3, ["s2", "s5"]), (3, 6, ["s1", "s3", "s4"]), (1, 2, ["s3"]))]
    binder = check_binder(rk, designs; want=:conc)
    # The partition is a graph value of the bound order column, so one
    # lowering serves every design.
    @test length(binder.classes) == 1 && !occursin("replayed in full", sprint(show, binder))
    @test :dose_rank in keys(binder(designs[1]))
    base = designs[1]
    @test_throws "must be a column on" reprocess(rk, merge(base, (; dose_rank=base.dose_rank[1:end-1])))
    @test_throws "must be a column on" binder(merge(base, (; dose_rank=base.dose_rank[1:end-1])))
    # A dose row naming a subject the design does not have is read by no cell.
    @test (binder(merge(base, (; dose_subject=[base.dose_subject[1:end-1]; "zz"]))); true)
end

@stestset "weights and ordered outcomes bind as the design holds them" begin
    # Both used to be copied in Julia (`Float64` weights, `Int` outcomes), so
    # every design replayed in full; the ordered level count is the fit's.
    rng = Xoshiro(19)
    data = leveled_data(rng, 12)
    for (build, response, want) in ((BM.weighted_normal, :y, :mu), (BM.ordered, :k, :eta),
            (BM.ordered_authored, :k, :loc))
        rk = RKBRMI(build(data))
        # With the response and without it (todo `1u6wzfy`); row 7 holds one
        # level of `k`.
        for design_data in (data, without(data, response))
            designs = [map(v -> v[rows], design_data) for rows in (2:5, [7], 1:9)]
            binder = check_binder(rk, designs; want)
            @test length(binder.classes) == 1
            @test !occursin("replayed in full", sprint(show, binder))
        end
    end
    # A data-free prediction gets its cutpoint count from the exported fit.
    design = without(map(v -> v[2:5], data), :k)
    for build in (BM.ordered, BM.ordered_authored)
        rk = RKBRMI(build(data))
        free = RKBRMI(build(data), brm_fitted_state(rk))
        prediction = reprocess(free, design)
        @test prediction.model.layout.total == rk.model.layout.total
        bound = rk_bound_data(prediction)
        @test absent(bound.k)
        @test same_inputs(rk_design_binder(free)(design), bound)
        @test Tuple(i.name for i in brm_descriptor(prediction).inputs) == keys(bound)
        # A replay without the response lists it too, bound without a value.
        replay = reprocess(rk, design)
        @test absent(rk_bound_data(replay).k)
        @test Tuple(i.name for i in brm_descriptor(replay).inputs) == keys(rk_bound_data(replay))
    end
    # A design is refused where `reprocess` refuses its weights or outcomes.
    for (build, bad, message) in (
            (BM.weighted_normal, (; n=[1, -1, 2, 1]), "nonnegative integer-valued counts"),
            (BM.ordered, (; k=[1, 4, 2, 1]), "outside the fitted levels 1..3"),
            (BM.ordered, (; k=[0, 1, 2, 1]), "outside the fitted levels 1..3"),
            (BM.ordered_authored, (; k=[1, 4, 2, 1]), "beyond its fitted levels"))
        rk = RKBRMI(build(data))
        binder = rk_design_binder(rk)
        design = map(v -> v[2:5], data)
        binder(design)
        @test_throws message reprocess(rk, merge(design, bad))
        @test_throws message binder(merge(design, bad))
    end
    # A weight column of another length. `reprocess` and a binder's first design
    # read the law, where Julia's broadcast meets the two lengths (decision
    # `0qvzfus`). A binder that has bound such a design checks only the column.
    rk = RKBRMI(BM.weighted_normal(data))
    binder = rk_design_binder(rk)
    design = map(v -> v[2:5], data)
    short = merge(design, (; n=[1, 2, 3]))
    lengths = "the arguments of `weighted` have 4 entries and 3 entries"
    @test_throws lengths reprocess(rk, short)
    @test_throws lengths binder(short)
    binder(design)
    @test_throws "has length 3 but response `y` has length 4" binder(short)
end

@stestset "a cell reading only grouped rows binds every design into one lowering" begin
    rng = Xoshiro(19)
    rk = RKBRMI(BM.flat_pk(flat_pk_data(rng, 6)))
    # The row partitions are graph values of the bound label columns.
    bound = rk_bound_data(rk)
    @test all(column -> haskey(bound, column), (:subject, :dose_subject, :obs_subject))
    @test !any(name -> occursin("_rows_", string(name)), keys(bound))
    new = [flat_pk_data(rng, n; labels=["n$(j)" for j in 1:n], responses=false)
        for n in (2, 3, 1)]
    binder = check_binder(rk, new; resample_groups=[:subject], want=:loc,
        runtime=subject_effects)
    @test length(binder.classes) == 1 && !occursin("replayed in full", sprint(show, binder))
    # A dose row of a subject the design does not list is read by no cell
    # (decision `0z97g0b`). refused: an observation row of one would be a
    # response entry no cell observes (`0q8hcwq`), even with `y` omitted.
    design = new[2]
    @test (binder(merge(design, (; dose_subject=[design.dose_subject[1:end-1]; "zz"]))); true)
    @test_throws "belong to no cell" binder(
        merge(design, (; obs_subject=[design.obs_subject[1:end-1]; "zz"])))
    # The fitted subjects (frozen grouping).
    fitted = [flat_pk_data(rng, length(labels); labels, responses=false)
        for labels in (["s2", "s5"], ["s1", "s3", "s6"])]
    binder = check_binder(rk, fitted; want=:loc)
    @test length(binder.classes) == 1 && !occursin("replayed in full", sprint(show, binder))
    # A design with its responses: the planner still gathers each subject's
    # observations in Julia (`y`): RKPPL does not yet lower a derived
    # response whose raw column a design without responses omits
    # (ReactiveKernels todo `120ic2x`), and BRM lowers every replay afresh.
    observed = [flat_pk_data(rng, length(labels); labels)
        for labels in (["s2", "s5"], ["s1", "s4"])]
    binder = check_binder(rk, observed; want=:loc)
    @test_broken !occursin("replayed in full", sprint(show, binder))
end

# The graph partitions each join once per evaluation, however many columns
# the cell reads through it: the other columns read that partition through
# `brm_ragged_rows_shared`, which checks their own axes (snag
# `ragged-partition-4ef21f93`). Oracle: each subject's `loc` from the graph's
# `log_CL`, `log_V` and `log_F` and the design's rows found by label.
@stestset "a join read by several columns is partitioned once per evaluation" begin
    rng = Xoshiro(23)
    two_data(n; kwargs...) = merge(flat_pk_data(rng, n; kwargs...),
        (; dose_amount=1 .+ rand(rng, 2n), obs_scale=0.5 .+ rand(rng, 3n)))
    rk = RKBRMI(BM.flat_pk_two(two_data(6)))
    main = sprint(Base.show_unquoted, BRM._rk_emit_ast(rk.plan).main)
    @test count("brm_ragged_rows(", main) == 2
    @test count("brm_ragged_rows_shared(", main) == 2
    binder = rk_design_binder(rk; resample_groups=[:subject])
    design = two_data(3; labels=["n1", "n2", "n3"], responses=false)
    inputs = binder(design)
    effects = subject_effects(design)
    query = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, first.(effects)..., keys(inputs)...),
        want=(:log_CL, :log_V, :log_F, :loc))
    read(inputs) = Base.invokelatest(query, point(rk), last.(effects)..., values(inputs)...)
    # `loc` is the collected value, the cells' values one after another.
    log_CL, log_V, log_F, loc = read(inputs)
    expected = mapreduce(vcat, enumerate(design.subject)) do (k, s)
        d, o = findall(==(s), design.dose_subject), findall(==(s), design.obs_subject)
        dose = sum(design.dose_amount[d] .* exp.(log_F[d]))
        dose / exp(log_V[k]) .* exp.(-exp(log_CL[k]) .* design.obs_time[o]) .*
            design.obs_scale[o]
    end
    @test loc ≈ expected rtol=1e-12
    @test loc == graph_value(rk, inputs, :loc, effects...)
    # A column off its join's axis is refused in the graph, naming that column,
    # whichever read computes the partition.
    for column in (:obs_time, :obs_scale, :dose_amount)
        short = merge(inputs, NamedTuple{(column,)}((inputs[column][1:end-1],)))
        @test_throws "`$column` read through" read(short)
    end
    # A reader vectorized over draws reads each draw as the scalar graph does.
    cut = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, first.(effects)..., keys(inputs)...), want=(:loc,))
    reader = Base.invokelatest(ReactiveKernels.vectorize, cut;
        batched=(:unconstrained, first.(effects)...), reuse=true)
    U = hcat(point(rk), 0.5 .* point(rk))
    B = cat(last(only(effects)), -last(only(effects)); dims=3)
    stacked = Base.invokelatest(reader, U, B, values(inputs)...)
    stacked = stacked isa Tuple ? only(stacked) : stacked
    for p in 1:2
        single = Base.invokelatest(cut, U[:, p], B[:, :, p], values(inputs)...)
        @test stacked[:, p] == (single isa Tuple ? only(single) : single)
    end
end

@stestset "a masked HSGP binds its raw mask and axis" begin
    rng = Xoshiro(9)
    # Rows 2, 4, 6 and 8 are outside the mask, so their axis may be missing.
    holes(x) = Union{Missing,Float64}[i in (2, 4) ? missing : v for (i, v) in enumerate(x)]
    for (build, fitted) in ((BM.masked, (:hsgp_x_boundary_fit, :hsgp_x_modes_fit, :hsgp_x_rows_fit, :x_fit)),
            (BM.masked_periodic, (:hsgp_x_modes_fit, :hsgp_x_period_fit)))
        rk = RKBRMI(build(flat_data(rng, 12)))
        designs = [map(v -> v[rows], without(flat_data(rng, 12), :y)) for rows in (2:6, 3:9, 1:12)]
        missing_designs = [merge(d, (; x=holes(d.x))) for d in
            (map(v -> v[1:9], without(flat_data(rng, 12), :y)),
             map(v -> v[1:5], without(flat_data(rng, 12), :y)))]
        binder = check_binder(rk, [designs; missing_designs]; want=:mu, omitted=(:x_raw,))
        @test haskey(rk_bound_data(rk), :x_raw)
        @test binder(first(missing_designs)).x == coalesce.(first(missing_designs).x, 0.0)
        @test length(binder.classes) == 2
        # Every input but the fit-role ones is a design column.
        @test !occursin("replayed in full", sprint(show, binder))
        @test keys(binder.fitted) == fitted
        # Refused where `reprocess` refuses it, after the kind's first design.
        base = missing_designs[1]
        numeric = merge(base, (; keep=Float64.(base.keep)))
        binder(numeric)
        function refused_alike(design, message)
            @test_throws message reprocess(rk, design)
            @test_throws message binder(design)
        end
        refused_alike(merge(base, (; x=[missing; base.x[2:end]])),
            "missing in a row its `rows=` mask marks as carrying")
        refused_alike(merge(numeric, (; keep=[2.0; numeric.keep[2:end]])),
            "must hold Bool (or 0/1)")
        refused_alike(merge(base, (; keep=base.keep[2:end])), "has 8 rows but the axis has 9")
        refused_alike(merge(base, (; x=[base.x[1:5]; Inf; base.x[7:end]])),
            "`hsgp` axes must be finite")
        build === BM.masked && refused_alike(merge(base, (; x=[100.0; base.x[2:end]])),
            "outside the fitted basis interval")
    end
end

@stestset "an areal field binds its fitted graph once" begin
    rng = Xoshiro(19)
    edges = (; from=["a", "b", "c", "a", "d", "e"], to=["b", "c", "d", "c", "h", "f"])
    areas(n) = ["a", "b", "c", "d", "e", "f", "g"][mod1.(1:n, 7)]
    rk = RKBRMI(BM.areal((; area=areas(14), edges..., y=randn(rng, 14))))
    designs = [(; area=areas(n)[rows]) for (n, rows) in ((14, 2:5), (14, 4:12), (7, [7, 1]))]
    binder = check_binder(rk, designs; want=:mu)
    @test !occursin("replayed in full", sprint(show, binder))
    graph = (:car_mu_area_comp_size, :car_mu_area_comp_start, :car_mu_area_inv_scale,
        :car_mu_area_is_struct, :car_mu_area_node1, :car_mu_area_node2, :car_mu_area_nodes,
        :car_mu_area_struct_pos)
    @test keys(binder.fitted) == graph
    # Designs that also list edges keep the fitted graph, as a replay does.
    check_binder(rk, [(; d..., edges...) for d in designs]; want=:mu)
    @test_throws "not an area of the fitted graph" reprocess(rk, (; area=["a", "z"]))
    @test_throws "not an area of the fitted graph" binder((; area=["a", "z"]))
    # Resampled areas refit the graph from each design.
    resampled = rk_design_binder(rk; resample_groups=[:area])
    @test isempty(resampled.fitted)
end

@stestset "hook data replays every design; a hook statement does not" begin
    rng = Xoshiro(13)
    for (build, planned) in ((BM.hooked_data, true), (BM.hooked_statement, false))
        rk = RKBRMI(build((; x=randn(rng, 8), y=randn(rng, 8))))
        binder = rk_design_binder(rk)
        for n in (3, 5, 2)
            design = (; x=randn(rng, n))
            @test same_inputs(binder(design), rk_bound_data(reprocess(rk, design)))
        end
        @test occursin("replayed in full", sprint(show, binder)) == planned
    end
end

# 24 training rows: a thin-plate basis needs 10 unique axis values.
fit_data(rng, n) = (; x=collect(range(0.3, 4.1; length=n)) .+ 0.01 .* rand(rng, n),
    z=sin.(1:n) .+ 0.1 .* rand(rng, n), g=["a", "b", "c"][mod1.(1:n, 3)],
    h=["p", "q", "r", "s"][mod1.(1:n, 4)], y=randn(rng, n))

@stestset "values fitted from the training data alone bind frozen" begin
    rng = Xoshiro(19)
    train = fit_data(rng, 24)
    designs = [map(v -> v[rows], without(fit_data(rng, 24), :y)) for rows in (2:9, 5:20, 11:13)]
    # The definitions each program fits from its fit-role inputs alone.
    for (build, names) in ((BM.thin_plate, (:s_x_fit,)), (BM.tensor, (:t2_x_z_fit,)),
            (BM.interval, (:hsgp_x_basis,)),
            (BM.zscaled, (:x_fit_mean, :x_fit_sd)),
            (BM.shrunk, (:x_fit_var, :h_fit_levels, :mu_g_lvl_2_indicator_var)),
            (BM.grouped, (:h_fit_levels,)))
        rk = RKBRMI(build(train))
        binder = check_binder(rk, designs; want=:mu)
        # One kind, bound into its lowering: no input forces a replay.
        @test length(binder.classes) == 1 && !occursin("replayed in full", sprint(show, binder))
        frozen = only(values(binder.classes)).frozen
        @test frozen !== nothing && all(name -> haskey(frozen.values, name), names)
        # A later design binds them by value: its binding evaluates none of them.
        @test all(name -> haskey(BRM._rk_design_plan(binder, designs[2]).frozen.values, name),
            names)
    end
    # A resampled grouping's levels are the design's own, never frozen.
    rk = RKBRMI(BM.grouped(train))
    binder = check_binder(rk, designs; resample_groups=[:h], want=:mu,
        runtime=d -> (:b_h => reshape(0.1 .* collect(1.0:length(unique(d.h))), :, 1),))
    frozen = only(values(binder.classes)).frozen
    @test frozen === nothing || !haskey(frozen.values, :h_fit_levels)
end

@stestset "a thin-plate fit is a packed vector the basis is evaluated from" begin
    rng = Xoshiro(23)
    x_fit, x = randn(rng, 30), randn(rng, 7)
    for k in (4, 10)
        fit = BRM.brm_tps_fit(x_fit, k)
        @test length(fit) == 1 + 30 * (k - 1)
        # The basis the emitted program evaluates from the packed fit is,
        # bit for bit, the one fitted from the axis.
        @test isequal(BRM.brm_tps_apply(x, fit, k),
            BRM._brm_apply_spline(BRM._brm_fit_spline(x_fit; k), x))
        @test isequal(BRM.brm_tps_basis(x, x_fit, k), BRM.brm_tps_apply(x, fit, k))
    end
    # refused: a packed fit's length fixes its knot count for its rank, so a
    # vector of another length is no fit of that rank (dev §1: no silent misread).
    @test_throws "packed thin-plate fit" BRM.brm_tps_apply(x, x_fit, 10)
end
