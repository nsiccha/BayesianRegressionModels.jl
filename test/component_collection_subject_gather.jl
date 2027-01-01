module CollectionSubjectGatherTest
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using ReactiveKernelsDistributionKernels

const ordinal = @brm begin
    gain ~ Normal(0, 1)
    @plate for i in eachindex(y)
        mu[i] = gain * i
        y[i] ~ Normal(mu[i], 1)
    end
end
@stestset "An ordinal plate index is a cell value" begin
    data = (; y=[.2, -.1, .3])
    brmi = ordinal(data)
    rk, problem = consumer_problem(brmi)
    stan = consumer_stan(brmi, "plate-ordinal-index"; mod=@__MODULE__)
    @test BridgeStan.param_unc_num(stan.model) == 1
    oracle(u) = logpdf(Normal(), u[1]) +
        sum(logpdf.(Normal.(u[1] .* [1, 2, 3], 1), data.y))
    for point in ([0.], [.3])
        value, gradient = check_consumer_point(problem, point, oracle)
        stan_value, stan_gradient = BridgeStan.log_density_gradient(stan.model,
            point; propto=false)
        @test value ≈ stan_value
        @test gradient ≈ stan_gradient
    end
end

@brm function reading(entry)
    bias ~ Normal(0, 1)
    if entry.series
        value = bias .+ entry.grid
    else
        value = bias + entry.level
    end
    return (; value)
end
const gathered = @brm begin
    for entry in records
        channels[entry.id] ~ reading(entry)
    end
    values = channels.value
    n_members = constant(length(records))
    @plate for i in eachindex(y)
        selected = [brm_subject_value(values[j], i) for j in 1:n_members]
        shared[i] = sum(weights .* selected)
        y[i] ~ Normal(shared[i], 1)
    end
end

function check_gather(label, data)
    brmi = gathered(data)
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    stan = consumer_stan(brmi, "collection-subject-" * label; mod=@__MODULE__)
    names = BridgeStan.param_unc_names(stan.model)
    @test length(names) == 2
    descriptor = brm_descriptor(sb)
    indices = Dict(record.id => only(brm_output_coordinates(descriptor, :bias, names;
        submodel=(:channels, record.id))) for record in data.records)
    @test sort!(collect(values(indices))) == [1, 2]
    function means(u, design=data)
        result = zeros(length(design.y))
        for (record, weight) in zip(design.records, design.weights)
            result .+= weight .* (u[indices[record.id]] .+
                (record.series ? record.grid : record.level))
        end
        result
    end
    oracle(u, design=data) = sum(logpdf.(Normal(), u)) +
        sum(logpdf.(Normal.(means(u, design), 1), design.y))
    rk, problem = consumer_problem(brmi)
    @test rk.model.layout.total == 2
    transport = brm_coordinate_transport(rk, sb, names)
    for u in (zeros(2), [.2, -.3])
        expected(v) = oracle(brm_rk_point_to_stan(transport, v))
        value, gradient = check_consumer_point(problem, u, expected)
        stan_u = brm_rk_point_to_stan(transport, u)
        stan_value, stan_gradient = BridgeStan.log_density_gradient(stan.model, stan_u; propto=false)
        @test stan_value ≈ oracle(stan_u)
        @test value ≈ brm_stan_logdensity_to_rk(transport, u, stan_value)
        @test gradient ≈ brm_stan_gradient_to_rk(transport, u, stan_gradient)
        constrained_names = BridgeStan.param_names(stan.model; include_tp=true)
        constrained = BridgeStan.param_constrain(stan.model, stan_u; include_tp=true)
        draws = rk_draw_values(rk, reshape(u, :, 1), (:values, :shared))
        @test only(draws.shared) ≈ means(stan_u)
        # Beside a vector member, a scalar member's gathered value is a
        # length-one vector, as in SBBRMI's ragged join.
        mixed = length(unique(record.series for record in data.records)) > 1
        for (j, record) in enumerate(data.records)
            expected_value = stan_u[indices[record.id]] .+
                (record.series ? record.grid : record.level)
            gathered_value = only(draws.values)[j]
            @test gathered_value isa (record.series || mixed ? AbstractVector : Real)
            @test gathered_value ≈ (mixed && !record.series ? [expected_value] : expected_value)
            member = rk_draw_values(rk, reshape(u, :, 1), (:value,);
                submodel=(:channels, record.id))
            @test only(member.value) ≈ expected_value
            positions = brm_output_coordinates(descriptor, :value, constrained_names;
                submodel=(:channels, record.id))
            @test constrained[positions] ≈ vec([expected_value;])
        end
    end
    # Reorder keys and change the subject count without changing fitted coordinates.
    changed = (; data..., y=[.1, -.4, .2, .3], weights=[.7, -.2],
        records=[(; record..., grid=record.series ? [.4, .7, -.1, .8] : Float64[])
            for record in reverse(data.records)])
    replay = reprocess(rk, changed)
    replay_sb = reprocess(sb, changed)
    replay_stan = StanBlocks.stan_instantiate(replay_sb;
        path=joinpath(tempdir(), "brm-rk-consumer", "collection-replay-" * label * ".stan"))
    @test BridgeStan.param_unc_names(replay_stan.model) == names
    @test coordinate_names(replay.model.layout) == coordinate_names(rk.model.layout)
    point = [.2, -.3]
    replay_problem = rk_logdensity_problem(replay; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    value, gradient = check_consumer_point(replay_problem, point,
        u -> oracle(brm_rk_point_to_stan(transport, u), changed))
    stan_point = brm_rk_point_to_stan(transport, point)
    stan_value, stan_gradient = BridgeStan.log_density_gradient(replay_stan.model,
        stan_point; propto=false)
    @test value ≈ brm_stan_logdensity_to_rk(transport, point, stan_value)
    @test gradient ≈ brm_stan_gradient_to_rk(transport, point, stan_gradient)
    @test only(rk_draw_values(replay, reshape(point, :, 1), (:shared,)).shared) ≈
        means(brm_rk_point_to_stan(transport, point), changed)
end

# One testset per layout, so a filter can select a single one.
let vector_b = (; id=:b, series=true, grid=[.5, 1.2, -.3], level=0.),
        vector_a = (; id=:a, series=true, grid=[1.1, -.2, .7], level=0.),
        scalar_b = (; id=:b, series=false, grid=Float64[], level=.4),
        scalar_a = (; id=:a, series=false, grid=Float64[], level=-.3)
    for (label, records) in (("mixed", [vector_b, scalar_a]),
            ("vectors", [vector_b, vector_a]), ("scalars", [scalar_b, scalar_a]))
        @stestset "A parent gathers keyed values at its subject index ($label)" begin
            check_gather(label, (; records, weights=[.3, .8], y=[.2, -.1, .3]))
        end
    end
end

# A name that the model reads by member holds the members' vectors in a draw too.
const renamed_gather = @brm begin
    for entry in records
        channels[entry.id] ~ reading(entry)
    end
    values = channels.value
    again = values
    twice = 2 .* values
    n_members = constant(length(records))
    @plate for i in eachindex(y)
        selected = [brm_subject_value(again[j], i) + brm_subject_value(twice[j], i)
            for j in 1:n_members]
        pred[i] = sum(selected) .* [1.0, 2.0]
        y[i] ~ Normal(sum(pred[i]), 1)
    end
end
@stestset "Draws keep the members' vectors under further names" begin
    grids = [[.5, 1.2, -.3], [1.1, -.2, .7]]
    rk = RKBRMI(renamed_gather((; y=[.2, -.1, .3],
        records=[(; id, series=true, grid, level=0.) for (id, grid) in zip((:b, :a), grids)])))
    draws = rk_draw_values(rk, zeros(2, 1), (:values, :again, :twice, :pred))
    @test only(draws.values) == grids
    @test only(draws.again) == grids
    @test only(draws.twice) == 2 .* grids
    @test only(draws.pred) ≈ [3 * sum(grid[i] for grid in grids) .* [1., 2.] for i in 1:3]
end

@stestset "Subject gathering prepares under strict type stability" begin
    vector_b = (; id=:b, series=true, grid=[.5, 1.2, -.3], level=0.)
    vector_a = (; id=:a, series=true, grid=[1.1, -.2, .7], level=0.)
    scalar_b = (; id=:b, series=false, grid=Float64[], level=.4)
    scalar_a = (; id=:a, series=false, grid=Float64[], level=-.3)
    # A mixed collection gives each scalar member a length-one vector, so its
    # gathered field has one concrete element type.
    for (label, records) in (("scalars", [scalar_b, scalar_a]),
            ("vectors", [vector_b, vector_a]), ("mixed", [vector_b, scalar_a]),
            ("mixed reversed", [scalar_b, vector_a]))
        @testset "$label" begin
            ReactiveKernels._with_type_stability(:error, :all) do
                brmi = gathered((; records, weights=[.3, .8], y=[.2, -.1, .3]))
                rk, problem = consumer_problem(brmi)
                @test rk.model.layout.total == 2
                value, gradient = LogDensityProblems.logdensity_and_gradient(problem, [.2, -.3])
                @test isfinite(value)
                @test all(isfinite, gradient)
            end
        end
    end
end

const scoped = @brm begin
    gain ~ Normal(0, 1)
    @plate for i in eachindex(y)
        selected = [v[i] + x[i] for v in catalog]
        shift = sum([i for i in offsets])
        loc[i] = gain * sum(selected) + shift
        y[i] ~ Normal(loc[i], 1)
    end
end

@stestset "Inner bindings shadow data and the enclosing index" begin
    data = (; catalog=[[.2, .4, .7], [.5, -.3, .6]], x=[.1, -.1, .2],
        offsets=[.2, .3], y=[.3, -.1, .4], v=[100., 200., 300., 400.])
    base = [sum(curve[j] for curve in data.catalog) + 2 * data.x[j] for j in 1:3]
    oracle(u) = logpdf(Normal(), u[1]) +
        sum(logpdf.(Normal.(u[1] .* base .+ sum(data.offsets), 1), data.y))
    brmi = scoped(data)
    rk, problem = consumer_problem(brmi)
    stan = consumer_stan(brmi, "subject-gather-lexical-scope"; mod=@__MODULE__)
    @test BridgeStan.param_unc_num(stan.model) == 1
    for point in ([0.], [.3])
        value, gradient = check_consumer_point(problem, point, oracle)
        stan_value, stan_gradient = BridgeStan.log_density_gradient(stan.model, point; propto=false)
        @test value ≈ stan_value
        @test gradient ≈ stan_gradient
    end
end

@brm function endpoint(entry, shared)
    bias ~ Normal(0, 1)
    @plate for i in eachindex(entry.y)
        loc[i] = entry.weight * shared[i] + bias
        entry.y[i] ~ Normal(loc[i], 1)
    end
    return (; loc)
end
const pipeline = @brm begin
    for entry in records
        channels[entry.id] ~ reading(entry)
    end
    values = channels.value
    n_members = constant(length(records))
    @plate for i in eachindex(subjects)
        selected = [brm_subject_value(values[j], i) for j in 1:n_members]
        shared[i] = sum(selected)
    end
    for entry in endpoints
        scores[entry.id] ~ endpoint(entry, shared)
    end
end

@stestset "Later keyed components consume one parent computation" begin
    records = [(; id=:b, series=true, grid=[.5, 1.2, -.3], level=0.),
               (; id=:a, series=false, grid=Float64[], level=.4)]
    endpoints = [(; id=:right, weight=.1, y=[.2, .4, -.1]),
                 (; id=:left, weight=.2, y=[-.2, .3, .1])]
    data = (; records, endpoints, subjects=[1, 2, 3])
    brmi = pipeline(data)
    rk, problem = consumer_problem(brmi)
    @test rk.model.layout.total == 4
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    stan = consumer_stan(brmi, "collection-shared-pipeline"; mod=@__MODULE__)
    names = BridgeStan.param_unc_names(stan.model)
    @test length(names) == 4
    descriptor = brm_descriptor(sb)
    position(collection, key) = only(brm_output_coordinates(descriptor, :bias, names;
        submodel=(collection, key)))
    transport = brm_coordinate_transport(rk, sb, names)
    function shared(u, design=data)
        result = zeros(length(design.subjects))
        for record in design.records
            result .+= u[position(:channels, record.id)] .+
                (record.series ? record.grid : record.level)
        end
        result
    end
    location(u, entry, design=data) =
        entry.weight .* shared(u, design) .+ u[position(:scores, entry.id)]
    oracle(u, design=data) = sum(logpdf.(Normal(), u)) +
        sum(sum(logpdf.(Normal.(location(u, entry, design), 1), entry.y))
            for entry in design.endpoints)
    for point in (zeros(4), [.2, -.3, .1, -.2])
        expected(u) = oracle(brm_rk_point_to_stan(transport, u))
        value, gradient = check_consumer_point(problem, point, expected)
        stan_point = brm_rk_point_to_stan(transport, point)
        stan_value, stan_gradient = BridgeStan.log_density_gradient(stan.model,
            stan_point; propto=false)
        @test value ≈ brm_stan_logdensity_to_rk(transport, point, stan_value)
        @test gradient ≈ brm_stan_gradient_to_rk(transport, point, stan_gradient)
        @test only(rk_draw_values(rk, reshape(point, :, 1), (:shared,)).shared) ≈ shared(stan_point)
        for entry in endpoints
            draws = rk_draw_values(rk, reshape(point, :, 1), (:loc,);
                submodel=(:scores, entry.id))
            @test only(draws.loc) ≈ location(stan_point, entry)
            positions = brm_output_coordinates(descriptor, :loc,
                BridgeStan.param_names(stan.model; include_tp=true, include_gq=true);
                submodel=(:scores, entry.id))
            @test BridgeStan.param_constrain(stan.model, stan_point;
                include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(stan.model, 1))[positions] ≈
                location(stan_point, entry)
        end
    end
    changed = (; subjects=[1, 2, 3, 4],
        records=[(; record..., grid=record.series ? [.4, .7, -.1, .8] : Float64[])
            for record in reverse(records)],
        endpoints=[(; entry..., weight=entry.weight + .3, y=[.1, -.4, .2, .3])
            for entry in reverse(endpoints)])
    replay = reprocess(rk, changed)
    @test coordinate_names(replay.model.layout) == coordinate_names(rk.model.layout)
    replay_stan = StanBlocks.stan_instantiate(reprocess(sb, changed);
        path=joinpath(tempdir(), "brm-rk-consumer", "pipeline-replay.stan"))
    @test BridgeStan.param_unc_names(replay_stan.model) == names
    point = [.2, -.3, .1, -.2]
    replay_problem = rk_logdensity_problem(replay; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    value, gradient = check_consumer_point(replay_problem, point,
        u -> oracle(brm_rk_point_to_stan(transport, u), changed))
    stan_point = brm_rk_point_to_stan(transport, point)
    stan_value, stan_gradient = BridgeStan.log_density_gradient(replay_stan.model,
        stan_point; propto=false)
    @test value ≈ brm_stan_logdensity_to_rk(transport, point, stan_value)
    @test gradient ≈ brm_stan_gradient_to_rk(transport, point, stan_gradient)
    @test only(rk_draw_values(replay, reshape(point, :, 1), (:shared,)).shared) ≈
        shared(stan_point, changed)
    for entry in changed.endpoints
        draws = rk_draw_values(replay, reshape(point, :, 1), (:loc,);
            submodel=(:scores, entry.id))
        @test only(draws.loc) ≈ location(stan_point, entry, changed)
    end
end

@brm function shared_reading(entry)
    if entry.series
        value ~ 1 + (1 | parentblock(:p) | entry.subject)
        effect(value, Intercept) ~ Normal(entry.center, entry.scale)
    else
        value ~ Normal(entry.center, entry.scale)
    end
    return (; value)
end

const parent_pipeline = @brm begin
    root ~ 0 + (1 | p | subject)
    sd(:, p) = 0.4
    cor(:, p) = [1.0 0.3; 0.3 1.0]
    for entry in records
        channels[entry.id] ~ shared_reading(entry)
    end
    values = channels.value
    n_members = constant(length(records))
    @plate for i in eachindex(subjects)
        selected = [brm_subject_value(values[j], i) for j in 1:n_members]
        shared[i] = root[i] + sum(selected)
    end
    for entry in endpoints
        scores[entry.id] ~ endpoint(entry, shared)
    end
end

@stestset "Gathered member values retain the shared parent block" begin
    subject = ["first", "second", "third"]
    records = [(; id=:b, series=true, subject, center=.3, scale=.7),
               (; id=:a, series=false, subject, center=-.2, scale=.8)]
    endpoints = [(; id=:right, weight=.1, y=[.2, .4, -.1]),
                 (; id=:left, weight=.2, y=[-.2, .3, .1])]
    data = (; subject, subjects=collect(1:3), records, endpoints)
    brmi = parent_pipeline(data)
    # One member per subject from the shared block beside a scalar member,
    # prepared under strict type stability.
    rk, problem = ReactiveKernels._with_type_stability(:error, :all) do
        consumer_problem(brmi)
    end
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    @test only(ranef_blocks(sb)).n_terms == 2
    stan = consumer_stan(brmi, "collection-parent-pipeline"; mod=@__MODULE__)
    names = BridgeStan.param_unc_names(stan.model)
    # Six standardised effects, two upstream locations and two downstream biases.
    @test length(names) == rk.model.layout.total == 10
    transport = brm_coordinate_transport(rk, sb, names)
    descriptor = brm_descriptor(sb)
    constrained_names = BridgeStan.param_names(stan.model; include_tp=true, include_gq=true)
    for point in (zeros(10), collect(range(-.3, .4; length=10)))
        stan_point = brm_rk_point_to_stan(transport, point)
        oracle(u) = brm_stan_logdensity_to_rk(transport, u,
            BridgeStan.log_density(stan.model, brm_rk_point_to_stan(transport, u);
                propto=false))
        value, gradient = check_consumer_point(problem, point, oracle)
        stan_value, stan_gradient = BridgeStan.log_density_gradient(stan.model,
            stan_point; propto=false)
        @test value ≈ brm_stan_logdensity_to_rk(transport, point, stan_value)
        @test gradient ≈ brm_stan_gradient_to_rk(transport, point, stan_gradient)
        constrained = BridgeStan.param_constrain(stan.model, stan_point;
            include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(stan.model, 1))
        root = constrained[brm_output_coordinates(descriptor, :root, constrained_names)]
        expected = copy(root)
        for record in records
            member = constrained[brm_output_coordinates(descriptor, :value,
                constrained_names; submodel=(:channels, record.id))]
            expected .+= member
            drawn = only(rk_draw_values(rk, reshape(point, :, 1), (:value,);
                submodel=(:channels, record.id)).value)
            @test vec([drawn;]) ≈ member
        end
        @test only(rk_draw_values(rk, reshape(point, :, 1), (:shared,)).shared) ≈ expected
        for entry in endpoints
            bias = only(constrained[brm_output_coordinates(descriptor, :bias,
                constrained_names; submodel=(:scores, entry.id))])
            location = entry.weight .* expected .+ bias
            @test constrained[brm_output_coordinates(descriptor, :loc,
                constrained_names; submodel=(:scores, entry.id))] ≈ location
            @test only(rk_draw_values(rk, reshape(point, :, 1), (:loc,);
                submodel=(:scores, entry.id)).loc) ≈ location
        end
    end
end

@brm function delay_rate_parentblock(entry)
    if entry.per_subject
        log_rate ~ 1 + (1 | parentblock(:p) | entry.subject)
        effect(log_rate, Intercept) ~ Normal(entry.loc, 0.5)
    else
        log_rate ~ Normal(entry.loc, 0.5)
    end
    return (; log_rate)
end

@brm function delay_rate_own(entry)
    if entry.per_subject
        log_rate ~ 1 + (1 | entry.subject)
        effect(log_rate, Intercept) ~ Normal(entry.loc, 0.5)
    else
        log_rate ~ Normal(entry.loc, 0.5)
    end
    return (; log_rate)
end

const delay_parentblock_model = @brm begin
    base ~ 1 + x + (1 | p | subject)
    optional(effect(base, Intercept)) ~ Normal(0.0, 1.0)
    optional(effect(base, missing_cov)) ~ Normal(0.0, 0.2)
    for delay in delay_entries
        delays[delay.id] ~ delay_rate_parentblock(delay)
    end
    log_rates = delays.log_rate
    n_delays = constant(length(delay_entries))
    @plate for i in eachindex(base)
        rate = exp.([brm_subject_value(log_rates[j], i) for j in 1:n_delays])
        mu[i] = base[i] + sum(rate)
        y[i] ~ Normal(mu[i], 0.5)
    end
end

const delay_own_model = @brm begin
    base ~ 1 + x * z + (1 | subject)
    sd(base, subject) ~ Exponential(1.0)
    optional(effect(base, x)) ~ Normal(0.0, 1.0)
    optional(effect(base, missing_cov)) ~ Normal(0.0, 0.2)
    for delay in delay_entries
        delays[delay.id] ~ delay_rate_own(delay)
    end
    log_rates = delays.log_rate
    n_delays = constant(length(delay_entries))
    @plate for i in eachindex(base)
        rate = exp.([brm_subject_value(log_rates[j], i) for j in 1:n_delays])
        mu[i] = base[i] + sum(rate)
        y[i] ~ Normal(mu[i], 0.5)
    end
end

@stestset "Single per-subject member pairs coordinates, densities and NLME map" begin
    subject = ["s1", "s2", "s3", "s4"]
    common = (; subject, x=[-0.5, 0.2, 0.8, -0.1], z=[0.3, -0.4, 0.1, 0.6],
        y=[1.2, 0.8, 1.5, 1.0])
    one_subj = (; id=:d1, per_subject=true, subject, loc=-0.2)
    one_scalar = (; id=:s1, per_subject=false, subject, loc=0.1)

    # `respelled`: whether the Stan build rewrites `log_rates` as a broadcast over
    # its cells. It does when all records take the same branch of the component.
    # Records of different branches are joined by `_brm_concat_members`, whose
    # result is no list of cells.
    function check_delay_transport(label, brmi; respelled=true, check_nlme=false)
        @test (BRM._brm_julia_values(brmi; final=true, backend=:stan) !== brmi) == respelled
        sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
        rk, problem = consumer_problem(brmi)
        @test brm_source(rk) === brm_source(sb) === brmi
        @test parent(rk) === parent(sb)
        @test parent(RKBRMI(parent(sb))) === parent(sb)
        stan = build_stan(sb, "delay-transport-" * label)
        names = BridgeStan.param_unc_names(stan.model)
        t = brm_coordinate_transport(rk, sb, names)
        @test length(names) == rk.model.layout.total
        # `brm_start`'s internal construction (`RKBRMI(parent(sb))`) pairs too.
        @test length(brm_coordinate_transport(RKBRMI(parent(sb)), sb, names).rk_names) == length(names)
        n = length(names)
        u_zero = zeros(n)
        u_nz = [0.15 * sin(1.3 * k) - 0.08 * cos(0.7 * k) for k in 1:n]
        @test brm_check_coordinate_transport(t, rk, stan.model, u_nz).max_error <= 1e-10
        agreement = brm_backend_agreement(t, problem, stan.model, [u_zero, u_nz])
        @test agreement.agree
        if check_nlme
            nlme_map = brm_nlme_joint_map(rk, sb;
                path=stan_program_path("delay-transport-nlme-" * label),
                subject_group=:subject)
            @test length(nlme_map.transport.rk_names) == n
        end
    end

    # Single per-subject member with parentblock(:p) and optional priors + NLME map.
    check_delay_transport("single-parentblock",
        delay_parentblock_model(merge(common, (; delay_entries=[one_subj])));
        check_nlme=true)

    # A scalar beside a per-subject member: the declaration stays as written.
    check_delay_transport("mixed",
        delay_parentblock_model(merge(common, (; delay_entries=[one_scalar, one_subj])));
        respelled=false)

    # Two per-subject members take the same branch.
    check_delay_transport("two-own-re",
        delay_own_model(merge(common, (; delay_entries=[one_subj,
            merge(one_subj, (; id=:d2, loc=0.3))]))))

    # Single per-subject member with own (1 | entry.subject), grouping-column sd,
    # optional priors, and formula product x * z.
    check_delay_transport("single-own-re",
        delay_own_model(merge(common, (; delay_entries=[one_subj]))))

    # A single scalar member is respelled too, and the parents still agree.
    scalar_brmi = delay_own_model(merge(common, (; delay_entries=[one_scalar])))
    @test BRM._brm_julia_values(scalar_brmi; final=true, backend=:stan) !== scalar_brmi
    @test parent(RKBRMI(scalar_brmi)) === parent(SBBRMI(scalar_brmi; mod=@__MODULE__, total_groups=()))
end
end
