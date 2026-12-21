using Test, Serialization, Statistics, Random
using CategoricalArrays: categorical
using BayesianRegressionModels, Distributions, ReactiveKernelsPPL
import ReactiveKernels as RK

@brm function replay_sensor(entry)
    base ~ 1 + (1 | parentblock(:p) | entry.subject)
    reading_effect ~ 0 + (1 | entry.reading_group)
    sd(reading_effect, entry.reading_group) ~ Normal(0, entry.width)
    loc = base .+ reading_effect
    @plate for i in eachindex(entry.y)
        entry.y[i] ~ Normal(loc[i], 1)
    end
    return (; loc)
end
const collection_model = @brm begin
    mu ~ 0 + (1 | p | subject)
    y .~ Normal.(mu, 1)
    for entry in records
        sensors[entry.id] ~ replay_sensor(entry)
    end
end
const collection_train = (; subject=[1, 2], y=[0.1, 0.2], records=[
    (; id=:a, subject=[1, 2, 1], reading_group=[1, 2, 1], width=0.4, y=[0.1, 0.2, 0.3]),
    (; id=:b, subject=[2, 1], reading_group=[1, 1], width=0.7, y=[0.1, 0.2])])
const collection_design = (; subject=[5, 6, 7], y=zeros(3), records=[
    (; id=:a, subject=[5, 6, 7, 5], reading_group=[8, 9, 10, 8], width=0.4, y=zeros(4)),
    (; id=:b, subject=[7, 5, 6], reading_group=[8, 9, 8], width=0.7, y=zeros(3))])

RK.@kernel sensor_locations(sensors_loc) = begin
    first_location = sensors_loc[1]
    second_location = sensors_loc[2]
end
function read_locations(fit, binder, data, U, effects)
    bound = binder(data)
    spec = RK.compose(fit.model.spec, sensor_locations)
    query = RK.prepare(spec; have=(:unconstrained, keys(effects)..., keys(bound)...),
        want=(:first_location, :second_location), bound)
    batch = RK.vectorize(query; batched=(:unconstrained, keys(effects)...))
    Base.invokelatest(batch, U, values(effects)...)
end

const collection_fixture = joinpath(@__DIR__, "fitted_state_programs", "collection_replay_0.2.486.jls")
# Exported with BRM 0.2.486, commit 0a5f44a4a64f69520e9322113827585a38f636fc.
# Run this file with --write-fixture in that revision's environment to regenerate.
if ARGS == ["--write-fixture"]
    @assert pkgversion(BayesianRegressionModels) == v"0.2.486"
    fit = RKBRMI(collection_model(collection_train))
    u = collect(range(-0.2, 0.3; length=fit.model.layout.total))
    bound = rk_bound_data(fit)
    read = RK.prepare(fit.model.spec; have=(:unconstrained, keys(bound)...),
        want=:sensors_result_all_loc, bound)
    serialize(collection_fixture, (; state=brm_fitted_state(fit), u,
        locations=Base.invokelatest(read, u)))
    exit()
end
Base.include(@__MODULE__, joinpath(@__DIR__, "testset_filter.jl"))
Base.include(@__MODULE__, joinpath(@__DIR__, "rk_source_roundtrip.jl"))

@stestset "Collection fitted states retain their earlier program spelling" begin
    BRM = BayesianRegressionModels
    fixture = deserialize(collection_fixture)
    old_state = fixture.state
    current = RKBRMI(collection_model(collection_train))
    @test old_state.program != brm_fitted_state(current).program
    # The 0.2.486 file names width but stores neither fitted value. Even
    # matching keys and coordinates cannot verify the prior on a new design.
    swapped = merge(collection_train, (; records=reverse(collection_train.records)))
    a, b = collection_train.records
    wider = merge(collection_train, (; records=[merge(a, (; width=0.8)), b]))
    for data in (collection_train, swapped, wider)
        @test_throws "saved program lacks a component prior input" RKBRMI(collection_model(data), old_state)
    end

    # Supply the known training widths on a copy to test recognition of
    # the earlier program spelling independently of the missing inputs.
    inputs = filter(startswith("component prior input: "), brm_fitted_state(current).program)
    @test length(inputs) == 2
    @test all(endswith(line, " = $(entry.width)") for (line, entry) in
        zip(inputs, collection_train.records))
    with_inputs(lines) = BRM._rk_with_fitted_program(old_state, [old_state.program; lines])
    for partial in (inputs[1:1], inputs[2:2])
        @test_throws "saved program lacks a component prior input" RKBRMI(
            collection_model(collection_train), with_inputs(partial))
    end
    recorded = with_inputs(inputs)
    @test_throws "component prior input" RKBRMI(collection_model(wider), recorded)
    restored = RKBRMI(collection_model(swapped), recorded)
    @test_throws "component prior input" reprocess(restored, wider)
    @test reprocess(restored, collection_design;
        resample_groups=[:subject, :reading_group]) isa RKBRMI
    @test coordinate_names(restored.model.layout) == old_state.coordinates
    @test brm_fitted_state(restored).program == brm_fitted_state(current).program
    @test haskey(restored.model.spec.ports, :sensors_loc)
    # This value already existed in the earlier program. Its fitted draw
    # must keep the same meaning while the unused named return becomes public.
    values = map((restored, current)) do fit
        bound = rk_bound_data(fit)
        read = RK.prepare(fit.model.spec; have=(:unconstrained, keys(bound)...),
            want=:sensors_result_all_loc, bound)
        Base.invokelatest(read, fixture.u)
    end
    @test values[1] ≈ values[2] ≈ fixture.locations
    changed = copy(recorded.program)
    push!(changed, "statement: invented = 1")
    @test_throws "program" RKBRMI(collection_model(collection_train),
        BRM._rk_with_fitted_program(recorded, changed))
end

@stestset "Record fields accept zero group effects on RK" begin
    fit = RKBRMI(collection_model(collection_train))
    binder = rk_design_binder(fit; resample_groups=[:subject, :reading_group])
    U = zeros(fit.model.layout.total, 3)
    zeroed = (; (name => haskey(input, :member) ?
        [zeros(n, 1) for n in (3, 2), _ in 1:3] : zeros(3, 3, 3)
        for (name, input) in pairs(binder.level_inputs))...)
    result = read_locations(fit, binder, collection_design, U, zeroed)
    @test size.(result) == ((4, 3), (3, 3))
    @test all(x -> all(iszero, x), result)
    err = try
        reprocess(fit, collection_design; resample_groups=[:subject]); nothing
    catch e
        e
    end
    @test err isa Exception
    @test occursin("reading_group", sprint(showerror, err))
    @test occursin("sensors", sprint(showerror, err))
end

@stestset "A joined parent accepts zero effects beside retained member groups" begin
    fit = RKBRMI(collection_model(collection_train))
    binder = rk_design_binder(fit; resample_groups=[:subject])
    design = merge(collection_design, (; records=[
        merge(collection_design.records[1], (; reading_group=[1, 2, 1, 2])),
        merge(collection_design.records[2], (; reading_group=[1, 1, 1]))]))
    U = zeros(fit.model.layout.total, 3)
    effects = (; only(keys(binder.level_inputs)) => zeros(3, 3, 3))
    result = read_locations(fit, binder, design, U, effects)
    @test size.(result) == ((4, 3), (3, 3))
    @test all(x -> all(iszero, x), result)
    reordered = merge(design, (; records=reverse(design.records)))
    @test read_locations(fit, binder, reordered, U, effects) == reverse(result)
    population = rk_new_population_effects(binder, design, U; seed=23)
    parent = only(values(population))
    locations = read_locations(fit, binder, design, U, population)
    @test locations == (parent[[1, 2, 3, 1], 2, :], parent[[3, 1, 2], 3, :])
    @test rk_new_population_effects(binder, reordered, U; seed=23) == population
    subset = (; subject=[2], y=zeros(1), records=[
        (; id=:a, subject=[2], reading_group=[2], width=0.4, y=zeros(1)),
        (; id=:b, subject=[1], reading_group=[1], width=0.7, y=zeros(1))])
    io = IOBuffer()
    serialize(io, brm_fitted_state(fit)); seekstart(io)
    saved = RKBRMI(collection_model(subset), deserialize(io))
    saved_binder = rk_design_binder(saved; resample_groups=[:subject])
    saved_population = rk_new_population_effects(saved_binder, design, U; seed=23)
    @test saved_population == population
    @test read_locations(saved, saved_binder, design, U, saved_population) == locations
end

# The same model with an `optional(...)` prior pair whose address it lacks:
# no linear predictor has an `hsgp(dose)` term, so the backend drops both.
const optional_collection_model = @brm begin
    mu ~ 0 + (1 | p | subject)
    y .~ Normal.(mu, 1)
    optional(length_scale(:, hsgp(dose))) ~ Uniform(0.1, 2.0)
    optional(sd(:, hsgp(dose))) ~ Normal(0, 1)
    for entry in records
        sensors[entry.id] ~ replay_sensor(entry)
    end
end

@stestset "Record-field resampling ignores an optional prior the model lacks" begin
    # Projecting a record field reads the fit's columns. They come from the
    # model the backend lowers, not the authored one that still carries the
    # absent address (snag `rk-design-binder-b56cdaa0`).
    fit = RKBRMI(optional_collection_model(collection_train))
    plain = RKBRMI(collection_model(collection_train))
    total = fit.model.layout.total
    @test total == plain.model.layout.total
    U = repeat(collect(range(-0.2, 0.3; length=total)), 1, 3)
    design = merge(collection_design, (; records=[
        merge(collection_design.records[1], (; reading_group=[1, 2, 1, 2])),
        merge(collection_design.records[2], (; reading_group=[1, 1, 1]))]))
    binder = rk_design_binder(fit; resample_groups=[:subject])
    plain_binder = rk_design_binder(plain; resample_groups=[:subject])
    @test binder.resample_groups == plain_binder.resample_groups
    @test keys(binder.level_inputs) == keys(plain_binder.level_inputs)
    population = rk_new_population_effects(binder, design, U; seed=23)
    @test population == rk_new_population_effects(plain_binder, design, U; seed=23)
    @test read_locations(fit, binder, design, U, population) ==
        read_locations(plain, plain_binder, design, U, population)
    both = rk_design_binder(fit; resample_groups=[:subject, :reading_group])
    @test keys(both.level_inputs) ==
        keys(rk_design_binder(plain; resample_groups=[:subject, :reading_group]).level_inputs)
    # A frozen reprocess and a data-free replay select through the same projection.
    replay = reprocess(fit, collection_design; resample_groups=[:subject, :reading_group])
    plain_replay = reprocess(plain, collection_design; resample_groups=[:subject, :reading_group])
    @test assign_layout(rk_bound_plan(replay)).total ==
        assign_layout(rk_bound_plan(plain_replay)).total
    # A data-free backend is declared on rows of training levels.
    subset = (; subject=[2], y=zeros(1), records=[
        (; id=:a, subject=[2], reading_group=[2], width=0.4, y=zeros(1)),
        (; id=:b, subject=[1], reading_group=[1], width=0.7, y=zeros(1))])
    saved = RKBRMI(optional_collection_model(subset), brm_fitted_state(fit))
    saved_binder = rk_design_binder(saved; resample_groups=[:subject])
    @test rk_new_population_effects(saved_binder, design, U; seed=23) == population
end

@stestset "An unselected member group reports its record field and collection" begin
    fit = RKBRMI(collection_model(collection_train))
    err = try
        reprocess(fit, collection_design; resample_groups=[:subject]); nothing
    catch e
        e
    end
    @test err isa Exception
    @test occursin("reading_group", sprint(showerror, err))
    @test occursin("sensors", sprint(showerror, err))
end

@stestset "Record fields select parent and member groups on RK" begin
    fit = RKBRMI(collection_model(collection_train))
    @test haskey(fit.model.spec.ports, :sensors_loc)
    binder = rk_design_binder(fit; resample_groups=[:subject, :reading_group])
    @test count(v -> v.kind === :group_effects, values(binder.level_inputs)) == 2
    @test count(v -> haskey(v, :member), values(binder.level_inputs)) == 1
    U = zeros(fit.model.layout.total, 4)
    effects = rk_new_population_effects(binder, collection_design, U; seed=17)
    @test keys(effects) == keys(binder.level_inputs)
    zeroed = map(x -> zero.(x), effects)
    typical = read_locations(fit, binder, collection_design, U, zeroed)
    @test size.(typical) == ((4, 4), (3, 4))
    @test all(x -> all(iszero, x), typical)
    locations = read_locations(fit, binder, collection_design, U, effects)
    @test all(x -> all(isfinite, x), locations)
    @test any(x -> any(!iszero, x), locations)
    reordered = merge(collection_design, (; records=reverse(collection_design.records)))
    reordered_effects = rk_new_population_effects(binder, reordered, U; seed=17)
    @test reordered_effects == effects
    @test read_locations(fit, binder, reordered, U, reordered_effects) == reverse(locations)
    changed_y = merge(collection_design, (; records=[merge(r, (; y=fill(100., length(r.y))))
        for r in collection_design.records]))
    @test read_locations(fit, binder, changed_y, U, effects) == locations
    # Each authored field also selects its own scope independently.
    local_design = merge(collection_design, (; subject=[1, 2, 1], records=[
        merge(collection_design.records[1], (; subject=[1, 2, 1, 2])),
        merge(collection_design.records[2], (; subject=[2, 1, 2]))]))
    local_binder = rk_design_binder(fit; resample_groups=[:reading_group])
    local_effects = rk_new_population_effects(local_binder, local_design, U; seed=17)
    @test length(local_effects) == 1
    @test all(x -> all(iszero, x), read_locations(fit, local_binder, local_design,
        U, map(x -> zero.(x), local_effects)))
    parent_design = merge(collection_design, (; records=[
        merge(collection_design.records[1], (; reading_group=[1, 2, 1, 2])),
        merge(collection_design.records[2], (; reading_group=[1, 1, 1]))]))
    parent_binder = rk_design_binder(fit; resample_groups=[:subject])
    parent_effects = rk_new_population_effects(parent_binder, parent_design, U; seed=17)
    @test length(parent_effects) == 1
    @test all(x -> all(iszero, x), read_locations(fit, parent_binder, parent_design,
        U, map(x -> zero.(x), parent_effects)))
    chosen = [4, 1]
    @test rk_new_population_effects(binder, collection_design, U[:, chosen];
        seed=17, draw_positions=chosen) == map(x -> selectdim(x, ndims(x), chosen), effects)
    empty_draws = rk_new_population_effects(binder, collection_design, U[:, 1:0]; seed=17)
    @test empty_draws == map(x -> selectdim(x, ndims(x), 1:0), effects)
    @test map(typeof, empty_draws) == map(typeof, effects)

    # A member may have no observations or new levels. Its sibling's stream
    # and result must stay unchanged, even though the nested cells are ragged.
    empty_member = merge(collection_design, (; records=[
        merge(collection_design.records[1],
            (; subject=Int[], reading_group=Int[], y=Float64[])),
        collection_design.records[2]]))
    empty_effects = rk_new_population_effects(binder, empty_member, U; seed=17)
    member_port = only(name for (name, input) in pairs(binder.level_inputs) if haskey(input, :member))
    @test_throws string(member_port) rk_new_population_query(binder, collection_design)
    @test_throws "per record member" rk_new_population_keys(binder, 17)
    @test all(x -> size(x) == (0, 1), empty_effects[member_port][1, :])
    @test empty_effects[member_port][2, :] == effects[member_port][2, :]
    empty_locations = read_locations(fit, binder, empty_member, U, empty_effects)
    @test size(first(empty_locations)) == (0, 4)
    @test last(empty_locations) == last(locations)
    # A reprocessed binding owns its resized layout; the fitted build keeps
    # its original layout. Metadata must report each one's member shapes.
    member_z = Symbol(member_port, ".z")
    # At zero coordinates the positive scale is one. Check each member's
    # actual stream, including the one following the empty member.
    ext = Base.get_extension(BayesianRegressionModels, :BayesianRegressionModelsReactiveKernelsExt)
    site_key = ext._rk_population_key(17, binder.level_inputs[member_port].columns, member_z)
    for (i, n) in enumerate((3, 2)), d in axes(U, 2)
        key = reinterpret(Int64, ext._rk_population_key(site_key, (i,), :member))
        @test vec(effects[member_port][i, d]) ≈ RK.random_normals(RK.random_fold(key, d), 0, n)
    end
    shapes(layout) = only(p.element_shapes for p in parameter_metadata(layout)
        if Symbol(join(p.path, ".")) === member_z)
    replay = reprocess(fit, collection_design; resample_groups=[:subject, :reading_group])
    @test shapes(fit.model.layout) == [(2, 1), (1, 1)]
    @test shapes(assign_layout(rk_bound_plan(replay))) == [(3, 1), (2, 1)]

    frozen_error = try
        reprocess(fit, collection_design; resample_groups=[:subject]); nothing
    catch e
        e
    end
    @test frozen_error isa Exception
    message = sprint(showerror, frozen_error)
    @test occursin("reading_group", message)
    @test occursin("sensors", message)

    io = IOBuffer()
    serialize(io, brm_fitted_state(fit)); seekstart(io)
    subset = (; subject=[2], y=zeros(1), records=[
        (; id=:a, subject=[2], reading_group=[2], width=0.4, y=zeros(1)),
        (; id=:b, subject=[1], reading_group=[1], width=0.7, y=zeros(1))])
    saved = RKBRMI(collection_model(subset), deserialize(io))
    saved_binder = rk_design_binder(saved; resample_groups=[:subject, :reading_group])
    saved_effects = rk_new_population_effects(saved_binder, collection_design, U; seed=17)
    @test saved_effects == effects
    @test read_locations(saved, saved_binder, collection_design, U, saved_effects) == locations
    opened = RKBRMI(collection_model(collection_design), brm_fitted_state(fit);
        resample_groups=[:subject, :reading_group])
    opened_binder = rk_design_binder(opened; resample_groups=[:subject, :reading_group])
    @test rk_new_population_effects(opened_binder, collection_design, U; seed=17) == effects
    @test read_locations(opened, opened_binder, collection_design, U, effects) == locations
    check_rk_source_roundtrip(fit; want=(:sensors_loc,))
end

@brm function replay_two_groups(entry)
    location ~ 0 + (1 | entry.g)
    extra ~ 0 + (1 | entry.h)
    @plate for i in eachindex(entry.y)
        entry.y[i] ~ Normal(location[i], 1)
    end
    return (; location, extra)
end
const paired_groups = @brm begin
    control ~ Normal(0, 1)
    for entry in records
        readings[entry.id] ~ replay_two_groups(entry)
    end
end

@stestset "A record draws new levels only for its fitted group" begin
    entry(id, g, h) = (; id, g, h, y=zeros(length(g)))
    train = (; control=0., records=[entry(:a, [1, 2], [1, 1]), entry(:b, [1], [1])])
    design = (; control=0., records=[entry(:b, [8, 7], [9, 9]), entry(:a, [11], [7])])
    fit = RKBRMI(paired_groups(train))
    U = randn(Xoshiro(12), fit.model.layout.total, 3) ./ 3
    draw(binder) = rk_new_population_effects(binder, design, U; seed=27)
    # Only location enters the likelihood. The return also exposes
    # extra, whose group has no coordinates in the fitted draw.
    expected = draw(rk_design_binder(fit; resample_groups=:g))
    block = only(keys(expected))
    # The design lists b first. Effects still use the fitted order a, b.
    @test size.(expected[block][:, 1]) == [(1, 1), (2, 1)]
    for rk in (fit, RKBRMI(paired_groups(train), brm_fitted_state(fit)))
        roles = authored_roles(rk_bound_plan(rk))
        @test Symbol(block, ".z") in roles.fitted
        @test :readings_extra in roles.generated
        hidden = rk_design_binder(rk; resample_groups=:h)
        @test isempty(hidden.level_inputs)
        @test draw(hidden) == (;)
        both = rk_design_binder(rk; resample_groups=(:g, :h))
        @test keys(both.level_inputs) == keys(expected)
        @test draw(both) == expected
        @test isempty(both.classes)
    end
end

@brm function replay_budget(config)
    base ~ 1 + config.x + (1 | q | config.unit)
    sd(:, q) ~ r2d2(include=:population)
    return sum(base)
end
const budget_collection = @brm begin
    for entry in records
        curves[entry.id] ~ replay_budget(entry)
    end
    y .~ Normal.(curves, 1)
end

@stestset "New record levels retain each member's fitted R2D2 scale" begin
    train = (; y=[0.2, -0.1], records=[
        (; id=:a, unit=[1, 2, 1, 2], x=[-1., 0., 1., 0.5]),
        (; id=:b, unit=[3, 4, 5, 4], x=[-0.8, 0.4, 1.2, -0.4])])
    design = (; records=[(; id=:b, unit=[6, 7, 6], x=[-0.6, 0.3, 1.]),
                         (; id=:a, unit=[8, 8], x=[0.7, 0.8])])
    fit = RKBRMI(budget_collection(train))
    binder = rk_design_binder(fit; resample_groups=:unit)
    block = only(keys(binder.level_inputs))
    @test Symbol(block, ".z") in authored_roles(rk_bound_plan(fit)).fitted

    # Hold the innovations fixed. Columns two and three double the
    # reference scale of a and b respectively, in fitted order.
    names = string.(coordinate_names(fit.model.layout))
    U = zeros(fit.model.layout.total, 3)
    for i in 1:2
        row = only(findall(==(string(block, "_r2d2_1_ref_1.", i)), names))
        U[row, i + 1] = log(2)
    end
    draw(reader, data) = rk_new_population_effects(
        reader, data, U; seed=27, draw_positions=[1, 1, 1])[block]
    effects = draw(binder, design)
    @test size(effects) == (2, 3)
    @test size.(effects[:, 1]) == [(1, 1), (2, 1)]
    for i in 1:2
        @test !iszero(effects[i, 1])
        @test effects[i, i + 1] ≈ 2 .* effects[i, 1]
        @test effects[i, 4 - i] == effects[i, 1]
    end
    io = IOBuffer()
    serialize(io, brm_fitted_state(fit))
    saved = RKBRMI(budget_collection(train), deserialize(seekstart(io)))
    reopened = rk_design_binder(saved; resample_groups=:unit)
    @test draw(reopened, design) == effects
    @test draw(reopened, (; records=reverse(design.records))) == effects
end

@brm function replay_curve(entry)
    value ~ 0 + hsgp(entry.x; by=entry.g, k=3, c=2.0, extrapolate=:clamp)
    return sum(value)
end
const curve_collection = @brm begin
    for entry in records
        curves[entry.id] ~ replay_curve(entry)
    end
    y .~ Normal.(curves, 1)
end

@stestset "Member grouped HSGPs use the same zero and population inputs" begin
    train = (; y=[0.1, 0.2], records=[
        (; id=:a, x=[0., 0.5, 1.], g=[1, 2, 1]),
        (; id=:b, x=[0., 1.], g=[1, 1])])
    design = (; y=zeros(2), records=[
        (; id=:a, x=[0.2, 0.4, 0.6, 0.8], g=[7, 8, 9, 7]),
        (; id=:b, x=[0.3, 0.7], g=[7, 8])])
    fit = RKBRMI(curve_collection(train))
    binder = rk_design_binder(fit; resample_groups=[:g])
    @test all(v -> v.kind === :hsgp_weights, values(binder.level_inputs))
    @test !isempty(binder.level_inputs)
    U = randn(Xoshiro(47), fit.model.layout.total, 3) ./ 3
    effects = rk_new_population_effects(binder, design, U; seed=11)
    bound = binder(design)
    query = RK.vectorize(RK.prepare(fit.model.spec;
        have=(:unconstrained, keys(effects)..., keys(bound)...), want=:curves, bound);
        batched=(:unconstrained, keys(effects)...))
    value = Base.invokelatest(query, U, values(map(x -> zero.(x), effects))...)
    value = value isa Tuple ? only(value) : value
    @test size(value) == (2, 3)
    @test all(iszero, value)
    random = Base.invokelatest(query, U, values(effects)...)
    random = random isa Tuple ? only(random) : random
    @test all(isfinite, random)
    @test any(!iszero, random)
    empty_draws = rk_new_population_effects(binder, design, U[:, 1:0]; seed=11)
    @test empty_draws == map(x -> x[:, 1:0], effects)
    @test map(typeof, empty_draws) == map(typeof, effects)
    empty_member = merge(design, (; records=[
        (; id=:a, x=Float64[], g=Int[]), design.records[2]]))
    empty_effects = rk_new_population_effects(binder, empty_member, U; seed=11)
    @test all(x -> size(x) == (0, 3), only(values(empty_effects))[1, :])
    @test only(values(empty_effects))[2, :] == only(values(effects))[2, :]
    empty_bound = binder(empty_member)
    empty_query = RK.vectorize(RK.prepare(fit.model.spec;
        have=(:unconstrained, keys(effects)..., keys(empty_bound)...), want=:curves, bound=empty_bound);
        batched=(:unconstrained, keys(effects)...))
    empty_curves = Base.invokelatest(empty_query, U, values(empty_effects)...)
    empty_curves = empty_curves isa Tuple ? only(empty_curves) : empty_curves
    @test empty_curves[1, :] == zeros(3)
    @test empty_curves[2, :] == random[2, :]

    io = IOBuffer()
    serialize(io, brm_fitted_state(fit)); seekstart(io)
    subset = (; y=zeros(2), records=[
        (; id=:a, x=[0.5], g=[2]), (; id=:b, x=[0.5], g=[1])])
    saved = RKBRMI(curve_collection(subset), deserialize(io))
    state = brm_fitted_state(fit)
    opened = RKBRMI(curve_collection(design), state; resample_groups=:g)
    @test opened.model.layout.total != fit.model.layout.total
    # Both of these designs still have three levels in total. Reading the
    # fit at the wrong member sizes would silently shift the coordinates.
    swapped = (; y=zeros(2), records=[
        (; id=:a, x=[0.6, 0.1], g=[7, 7]), design.records[2]])
    vacant = (; y=zeros(2), records=[
        empty_member.records[1], (; id=:b, x=[0.1, 0.3, 0.7], g=[4, 5, 6])])
    same_size = map((swapped, vacant)) do data
        reopened = RKBRMI(curve_collection(data), state; resample_groups=:g)
        @test reopened.model.layout.total == fit.model.layout.total
        reopened
    end
    for backend in (saved, opened, same_size...)
        replay = rk_design_binder(backend; resample_groups=:g)
        @test replay.levels.values == binder.levels.values
        @test rk_new_population_effects(replay, design, U; seed=11) == effects
        inputs = replay(design)
        read = RK.vectorize(RK.prepare(backend.model.spec;
            have=(:unconstrained, keys(effects)..., keys(inputs)...), want=:curves,
            bound=inputs); batched=(:unconstrained, keys(effects)...))
        predicted = Base.invokelatest(read, U, values(effects)...)
        @test (predicted isa Tuple ? only(predicted) : predicted) == random
    end
    check_rk_source_roundtrip(fit; want=(:curves,))
end

@brm function replay_heavy_member(entry)
    loc ~ 0 + (1 | q | entry.g)
    sd(loc, q) = 1.0
    ranef(:, q) ~ TDist(entry.nu)
    @plate for i in eachindex(entry.y)
        entry.y[i] ~ Normal(loc[i], 1)
    end
    return (; loc)
end
const heavy_collection = @brm begin
    for entry in records
        heavy[entry.id] ~ replay_heavy_member(entry)
    end
    y ~ Normal(0, 1)
end

@stestset "Member Student-t redraws retain each member's degrees of freedom" begin
    train = (; y=0.0, records=[(; id=:a, g=[1, 2], nu=5.0, y=zeros(2)),
                               (; id=:b, g=[1], nu=20.0, y=zeros(1))])
    design = (; y=0.0, records=[(; id=:a, g=[7], nu=5.0, y=zeros(1)),
                                (; id=:b, g=[8, 9], nu=20.0, y=zeros(2))])
    fit = RKBRMI(heavy_collection(train))
    binder = rk_design_binder(fit; resample_groups=[:g])
    U = zeros(fit.model.layout.total, 6000)
    effects = rk_new_population_effects(binder, design, U; seed=127)
    value = only(values(effects))
    @test size(value) == (2, 6000)
    @test size.(value[:, 1]) == [(1, 1), (2, 1)]
    for (member, nu) in enumerate((5.0, 20.0))
        sample = [cell[1, 1] for cell in value[member, :]]
        @test abs(mean(sample)) < 0.08
        @test var(sample) ≈ nu / (nu-2) rtol=0.15
    end
    positions = [20, 3, 1]
    @test rk_new_population_effects(binder, design, U[:, positions];
        seed=127, draw_positions=positions) == map(x -> x[:, positions], effects)
    @test rk_new_population_effects(binder,
        merge(design, (; records=reverse(design.records))), U[:, positions];
        seed=127, draw_positions=positions) == map(x -> x[:, positions], effects)
    io = IOBuffer()
    serialize(io, brm_fitted_state(fit)); seekstart(io)
    subset = (; y=0.0, records=[(; id=:a, g=[2], nu=5.0, y=zeros(1)),
                               (; id=:b, g=[1], nu=20.0, y=zeros(1))])
    saved = RKBRMI(heavy_collection(subset), deserialize(io))
    @test rk_new_population_effects(rk_design_binder(saved; resample_groups=[:g]),
        design, U[:, positions]; seed=127, draw_positions=positions) ==
        map(x -> x[:, positions], effects)
    check_rk_source_roundtrip(fit; want=(:heavy_loc,))
end

@stestset "Each Student-t member has separate normal and mixing streams" begin
    train = (; y=0.0, records=[(; id=:a, g=[1, 2], nu=5.0, y=zeros(2)),
                               (; id=:b, g=[1], nu=20.0, y=zeros(1))])
    design = (; y=0.0, records=[(; id=:a, g=[7], nu=5.0, y=zeros(1)),
                                (; id=:b, g=[8, 9], nu=20.0, y=zeros(2))])
    fit = RKBRMI(heavy_collection(train))
    binder = rk_design_binder(fit; resample_groups=:g)
    U = zeros(fit.model.layout.total, 3)
    block = only(keys(binder.level_inputs))
    columns = binder.level_inputs[block].columns
    ext = Base.get_extension(BayesianRegressionModels, :BayesianRegressionModelsReactiveKernelsExt)
    function stream(name, member, position)
        site = ext._rk_population_key(127, columns, Symbol(block, ".", name))
        key = ext._rk_population_key(site, (member,), :member)
        Xoshiro(UInt128(key) << 64 | UInt128(position))
    end
    value = rk_new_population_effects(binder, design, U; seed=127)[block]
    @test size(value) == (2, 3)
    for (i, record) in pairs(design.records), d in axes(U, 2)
        z, w = stream(:z, i, d), stream(:w, i, d)
        law = InverseGamma(record.nu / 2, record.nu / 2)
        expected = [sqrt(rand(w, law)) * rand(z, Normal()) for _ in record.g]
        @test vec(value[i, d]) ≈ expected
    end
    without_first = merge(design.records[1], (; g=Int[], y=Float64[]))
    smaller = merge(design, (; records=[without_first, design.records[2]]))
    changed = rk_new_population_effects(binder, smaller, U; seed=127)[block]
    @test all(isempty, changed[1, :])
    @test changed[2, :] == value[2, :]
end

@stestset "A cached member draw keeps its original categorical levels" begin
    train = (; y=0.0, records=[
        (; id=:a, g=categorical([1, 2]), nu=5.0, y=zeros(2)),
        (; id=:b, g=categorical([1]), nu=20.0, y=zeros(1))])
    design = (; y=0.0, records=[
        (; id=:a, g=categorical([7]), nu=5.0, y=zeros(1)),
        (; id=:b, g=categorical([8, 9]), nu=20.0, y=zeros(2))])
    fit = RKBRMI(heavy_collection(train))
    binder = rk_design_binder(fit; resample_groups=:g)
    U = zeros(fit.model.layout.total, 3)
    draw(data) = only(values(rk_new_population_effects(binder, data, U; seed=127)))
    original = deepcopy(design)
    before = draw(design)
    @test size.(before[:, 1]) == [(1, 1), (2, 1)]
    design.records[1].g[1] = 10
    @test draw(original) == before
    after = draw(design)
    @test size.(after[:, 1]) == [(2, 1), (2, 1)]
    @test after[2, :] == before[2, :]
end

@stestset "A record field outside the grouping keeps its fitted prior value" begin
    train = (; y=0.0, records=[(; id=:a, g=[1, 2], nu=5.0, y=zeros(2)),
                               (; id=:b, g=[1], nu=20.0, y=zeros(1))])
    design = (; y=0.0, records=[(; id=:a, g=[7], nu=5.0, y=zeros(1)),
                                (; id=:b, g=[8, 9], nu=20.0, y=zeros(2))])
    fit = RKBRMI(heavy_collection(train))
    U = zeros(fit.model.layout.total, 3)
    reference = rk_design_binder(fit; resample_groups=:g)
    expected = rk_new_population_effects(reference, design, U; seed=127)
    # A field selector can name more than one port. Only the group input
    # should reach the generator, even on the first call for these sizes.
    selected = rk_design_binder(fit; resample_groups=(:g, :nu))
    other = merge(design, (; records=[merge(r, (; nu=10.0)) for r in design.records]))
    @test rk_new_population_effects(selected, other, U; seed=127) == expected
    @test rk_new_population_effects(selected, design, U; seed=127) == expected
end
