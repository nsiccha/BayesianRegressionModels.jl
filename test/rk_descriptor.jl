# test/rk_descriptor.jl — `brm_descriptor(rk::RKBRMI)`: the content identity and
# input inventory of the program an RKBRMI runs, with no Stan program (snag
# `rkbrmi-has-no-de-65a4d1fc`, design decision `0c2ol3s`).
#
# Run: julia --startup-file=no --project=test test/rk_descriptor.jl
#
# A whole-series law registered only through `_rk_observation_source!` has no
# Stan form, so the Stan descriptor of its model fails at transpile (the
# control). The RK descriptor of the same model reads the backend's own
# program. Its id is the hash of that program and its callables: the same for
# another build, another name and other data values of the same model, and
# different for a non-centered completion and another
# formula. Its inputs are the backend's bound inputs, with the dataframe column
# each one is and the kind of value BRM generates for the rest.

using Test, BayesianRegressionModels, Distributions, StanBlocks
using ReactiveKernels, ReactiveKernelsPPL
using CategoricalArrays
const BRM = BayesianRegressionModels
include(joinpath(@__DIR__, "testset_filter.jl"))

module RKOnlyLaws
using BayesianRegressionModels, Distributions
import ReactiveKernels
import BayesianRegressionModels: _rk_observation_source!, brm_distribution_type

# The Gaussian log likelihood of a whole series around one level, as Julia code
# the law binds as a leaf. No `@lpxf` family is registered, so no Stan form.
function series_loglik(y, level, noise)
    total = 0.0
    for v in y
        total += -log(noise) - log(2pi) / 2 - ((v - level) / noise)^2 / 2
    end
    total
end

function series_law end
brm_distribution_type(::typeof(series_law)) = ContinuousMultivariateDistribution
function _rk_observation_source!(definitions, bindings, entry, ::typeof(series_law))
    loglik = Symbol(entry, :_loglik)
    push!(bindings, loglik => series_loglik)
    push!(definitions, :(ReactiveKernels.@kernel $entry(y, level, noise) = begin
        ll = $loglik(y, level, noise)
        return ll
    end))
    :done
end
end
using .RKOnlyLaws: series_law

series_model(data) = @brm data begin
    shift ~ Normal(0, 1)
    noise ~ Exponential(1)
    @plate for s in eachindex(y)
        y[s] ~ series_law(base[s] + shift, noise)
    end
end
series_data = (; y=[[0.5, -0.2, 0.1], [1.3, 0.9], [0.0]], base=[0.1, 1.0, -0.3])
# Other values of the same shape.
series_other = (; y=[[0.4, -0.1, 0.3], [1.0, 0.2], [0.5]], base=[0.0, 0.7, -0.1])

input(d, name) = only(i for i in d.inputs if i.name === name)
input_names(d) = Set(i.name for i in d.inputs)
# RKPPL's own names of bound inputs, each with the caller's name.
internal_names(rk) = bound_value_inputs(BRM.rk_bound_plan(rk))
# Every input is a dataframe column, a value BRM generates or the program
# computes (its kind in `transform`), or an extent of another input.
classified(d) = all(i -> i.column !== nothing || i.transform !== nothing || i.derived,
    d.inputs)

@stestset "an RK-only law: the Stan descriptor fails, the RK descriptor reads the backend" begin
    @test_throws "lpxf_expr" brm_descriptor(SBBRMI(series_model(series_data);
        mod=@__MODULE__))
    rk = RKBRMI(series_model(series_data))
    d = brm_descriptor(rk; name=:series)
    @test d isa BRMRKDescriptor
    @test startswith(d.id, "rk:") && length(d.id) == 3 + 64
    @test d.name === :series
    @test d.formula == sprint(show, brm_source(rk))
    @test d.held_out == ()
    # One input per bound input, in its order.
    @test Tuple(i.name for i in d.inputs) == Tuple(keys(rk_bound_data(rk)))
    y = input(d, :y)
    @test y.observed && !y.held_out && y.column === :y && y.transform === nothing
    @test y.size == (3,) && y.type === Symbol(string(eltype(series_data.y)))
    base = input(d, :base)
    @test !base.observed && base.column === :base && base.transform === nothing
    # The plate cell reads the series' nested values through a port of its own,
    # which is the response's column too.
    ports = [i for i in d.inputs if i.column === :y && i.name !== :y]
    @test !isempty(ports) && all(i -> !i.observed && i.transform === nothing, ports)
    @test classified(d)
    @test (:base, :y) ⊆ d.columns
    @test brm_columns(d) == d.columns
    @test :y in required_brm_inputs(d)
    # The program the id hashes, as a copy of the backend's.
    @test d.program.main == BRM._rk_retained_program(rk).main
    @test d.program.main !== BRM._rk_retained_program(rk).main
    @test any(b -> last(b) === RKOnlyLaws.series_loglik, d.program.bindings)
    # Identity: not the name, not the build, not the data's values.
    @test brm_descriptor(rk).name === :model
    @test brm_descriptor(rk).id == d.id
    @test brm_descriptor(RKBRMI(series_model(series_data))).id == d.id
    @test brm_descriptor(RKBRMI(series_model(series_other))).id == d.id
    # A Stan-only reader has no method for it.
    @test_throws MethodError brm_output(d, :shift)
    @test occursin("BRMRKDescriptor `series`", sprint(show, d))
end

plain_model(data) = @brm data begin
    sigma ~ Exponential(1)
    tau ~ Exponential(1)
    mu ~ 1 + x + g
    y .~ Normal.(mu, sigma)
    nu ~ 1 + x
    z .~ Normal.(nu, tau)
end
plain_fewer(data) = @brm data begin
    sigma ~ Exponential(1)
    tau ~ Exponential(1)
    mu ~ 1 + x + g
    y .~ Normal.(mu, sigma)
    nu ~ 1
    z .~ Normal.(nu, tau)
end
plain_data = (; x=[-1.0, 0.5, 2.0, 0.25, 1.0, -0.3],
    g=categorical(["a", "b", "a", "c", "b", "c"]),
    y=[0.2, 1.1, -0.4, 0.8, 1.6, 0.3], z=[1.0, 0.4, 0.9, -0.2, 0.0, 0.6])
plain_other = (; x=[0.3, -0.5, 1.0, 0.75, -1.2, 0.1],
    g=categorical(["c", "a", "b", "a", "c", "b"]),
    y=[0.5, -1.0, 0.4, 0.0, 0.6, 1.3], z=[0.1, 0.2, -0.9, 0.2, 1.0, 0.0])

@stestset "a model with a Stan form: same declaration, another program" begin
    rk = RKBRMI(plain_model(plain_data))
    d = brm_descriptor(rk)
    sb = brm_descriptor(SBBRMI(plain_model(plain_data); mod=@__MODULE__))
    @test d.columns == sb.columns
    @test d.formula == sb.formula
    @test d.id != sb.id
    # The graph reads raw columns and preprocesses them itself.
    for name in (:x, :g, :y, :z)
        i = input(d, name)
        @test i.column === name && i.transform === nothing
        @test i.observed == (name in (:y, :z))
    end
    @test input(d, :g).type === Symbol(string(eltype(plain_data.g)))
    # The factor's level table and count are inputs BRM generates.
    generated = [i for i in d.inputs if i.column === nothing]
    @test any(i -> i.transform === :levels, generated)
    # One level count: RKPPL's internal copy of it is not listed (`ScalarInputs`).
    @test count(i -> i.transform === :level_count, generated) == 1
    @test :g_n in values(internal_names(rk)) && isdisjoint(keys(internal_names(rk)), input_names(d))
    @test all(i -> !i.observed, generated)
    # Data-only definitions RK preparation evaluates (the design matrix, the
    # group indices) are bound as computed values.
    computed = [i for i in d.inputs if i.transform === :computed]
    @test !isempty(computed) && all(i -> i.column === nothing && !i.observed, computed)
    @test classified(d)
    # Other values of the same shape, levels in another order: the same program.
    @test brm_descriptor(RKBRMI(plain_model(plain_other))).id == d.id
    @test brm_descriptor(RKBRMI(plain_fewer(plain_data))).id != d.id
end

# RKPPL binds a data number under an internal copy of its name, alone (`tau`)
# or beside the name itself (`lam`, `s`). The descriptor lists the data field.
module ScalarInputs
using BayesianRegressionModels, Distributions
between_groups(data) = @brm data begin
    sigma ~ Exponential(1)
    mu ~ 0 + hsgp(t; k=3, by=g, cor=multigroup(Omega, tau))
    y .~ Normal.(mu, sigma)
end
by_coordinates(data) = @brm data begin
    sigma ~ Exponential(1)
    mu ~ 0 + hsgp(t; k=3, by=g, cor=multigroup((sx, sy), lam; k=3, c=1.5))
    y .~ Normal.(mu, sigma)
end
in_a_prior(data) = @brm data begin
    sigma ~ Exponential(s)
    mu ~ 1 + t
    y .~ Normal.(mu, sigma)
end
observed(data) = @brm data begin
    a ~ Normal(0, 1)
    b ~ Normal(a, 1)
    y .~ Normal.(a .+ t, 1)
end
in_a_constant(data) = @brm data begin
    c = constant(2 * scale)
    z = t .* c
    sigma ~ Exponential(1)
    mu ~ 1 + z
    y .~ Normal.(mu, sigma)
end
end
scalar_data = let t = collect(range(0.0, 5.0; length=24))
    (; t, y=sin.(t), g=mod1.(eachindex(t), 4))
end
grouped_fields = (; Omega=[1.0 0.3 0.1 0.0; 0.3 1.0 0.2 0.1; 0.1 0.2 1.0 0.3; 0.0 0.1 0.3 1.0],
    sx=[0.1, 0.5, 0.9, 1.3], sy=[0.2, 0.1, 0.6, 0.9])

@stestset "a data number is one input, under its column's name" begin
    for (build, name, fields) in (
            (ScalarInputs.between_groups, :tau, (; grouped_fields.Omega, tau=0.5)),
            (ScalarInputs.by_coordinates, :lam, (; grouped_fields.sx, grouped_fields.sy, lam=0.7)),
            (ScalarInputs.in_a_prior, :s, (; s=1.7)))
        rk = RKBRMI(build(merge(scalar_data, fields)))
        d = brm_descriptor(rk)
        @test allunique(i.name for i in d.inputs)
        i = input(d, name)
        @test i.column === name && i.transform === nothing && !i.observed
        @test i.size == () && i.type === :Float64
        # No internal copy is left, as data or as a computed value, and no other
        # input of the program is missing.
        own = internal_names(rk)
        @test name in values(own)
        @test input_names(d) == Set(get(own, n, n) for n in keys(rk_bound_data(rk)))
        @test classified(d)
        @test name in d.columns
    end
end

@stestset "an observed number is one input, with and without its value" begin
    rk = RKBRMI(ScalarInputs.observed(merge(scalar_data, (; b=0.3))))
    d = brm_descriptor(rk)
    i = input(d, :b)
    # BRM binds one observed number as a vector of one entry.
    @test i.column === :b && i.observed && i.transform === nothing && i.size == (1,)
    # A prediction of `b` leaves it out of the design.
    replay = reprocess(rk, scalar_data)
    r = brm_descriptor(replay)
    @test r.id == d.id && :b in r.columns
    for (backend, descriptor) in ((rk, d), (replay, r))
        own = internal_names(backend)
        @test allunique(i.name for i in descriptor.inputs)
        @test input_names(descriptor) == Set(get(own, n, n) for n in keys(rk_bound_data(backend)))
    end
end

@stestset "a number a constant reads is the fit-role input of its column" begin
    rk = RKBRMI(ScalarInputs.in_a_constant(merge(scalar_data, (; scale=1.5))))
    d = brm_descriptor(rk)
    @test only(i.name for i in d.inputs if i.column === :scale) === :scale_fit
    @test input(d, :scale_fit).transform === :fit
    @test isdisjoint(keys(internal_names(rk)), input_names(d))
    @test allunique(i.name for i in d.inputs) && classified(d)
    @test :scale in d.columns
end

# What an input is labelled: the data field it is, or the kind of value it holds.
module Labels
using BayesianRegressionModels, Distributions, Statistics
constant_number(data) = @brm data begin
    c = constant(2 * scale)
    z = x .* c
    mu ~ 1 + z
    y .~ Normal.(mu, 1)
end
constant_array(data) = @brm data begin
    c = constant(x .- mean(x))
    z = x .* c
    mu ~ 1 + z
    y .~ Normal.(mu, 1)
end
constant_in_a_prior(data) = @brm data begin
    c = constant(2 * scale)
    sigma ~ Exponential(c)
    mu ~ 1 + x
    y .~ Normal.(mu, sigma)
end
reused_column(data) = @brm data begin
    x = log.(yp) .+ x
    sigma ~ Exponential(1)
    mu ~ 1 + zscale(x)
    y .~ Normal.(mu, sigma)
end
reused_number(data) = @brm data begin
    s = 2 * s
    sigma ~ Exponential(s)
    a ~ Normal(0, 1)
    y .~ Normal.(a .+ x, sigma)
end
reused_response(data) = @brm data begin
    y = log.(y)
    mu ~ 1 + x
    y .~ Normal.(mu, 1)
end
two_responses(data) = @brm data begin
    a ~ Normal(0, 1)
    b ~ Normal(a, 1)
    y .~ Normal.(a .+ x, 1)
    k .~ Poisson.(exp.(a .+ x))
end
computed_responses(data) = @brm data begin
    a ~ Normal(0, 1)
    ly = log.(yp)
    ly .~ Normal.(a .+ x, 1)
    ybar = mean(y)
    ybar ~ Normal(a, 1)
    target = 0.5
    target ~ Normal(a, 1)
end
end
label_data = (; x=[0.1, 0.2, 0.4, 0.7], y=[0.2, 0.5, 0.1, 0.4], yp=[1.0, 2.0, 3.0, 1.5],
    k=[1, 0, 2, 1], b=0.3, s=1.5, scale=1.5)
label(i) = (i.column, i.transform)

@stestset "a constant is no dataframe column" begin
    for build in (Labels.constant_number, Labels.constant_array, Labels.constant_in_a_prior)
        d = brm_descriptor(RKBRMI(build(label_data)))
        @test label(input(d, :c)) == (nothing, :constant)
        # `columns` is what a replay form asks for.
        @test :c ∉ d.columns && issubset(d.columns, keys(label_data))
        @test classified(d)
    end
end

@stestset "a data field whose name the model assigns is listed as that field" begin
    rk = RKBRMI(Labels.reused_column(label_data))
    for d in (brm_descriptor(rk), brm_descriptor(reprocess(rk, label_data)))
        @test label(input(d, :x_raw)) == (:x, nothing)
        @test label(input(d, :x_raw_fit)) == (:x, :fit)
        @test d.columns == (:x, :y, :yp)
        @test classified(d)
    end
    d = brm_descriptor(RKBRMI(Labels.reused_number(label_data)))
    @test label(input(d, :s_raw)) == (:s, nothing)
    @test d.columns == (:s, :x, :y)
    # The response holds the assigned value, not the column it is named after.
    d = brm_descriptor(RKBRMI(Labels.reused_response(label_data)))
    @test label(input(d, :y_raw)) == (:y, nothing)
    @test label(input(d, :y)) == (nothing, :computed) && input(d, :y).observed
    @test d.columns == (:x, :y)
end

@stestset "a response a replay leaves out is still its column" begin
    rk = RKBRMI(Labels.two_responses(label_data))
    fitted = brm_descriptor(rk)
    design = (; label_data.x)
    replay = reprocess(rk, design)
    d = brm_descriptor(replay)
    for name in (:b, :y, :k)
        # Control: the design supplies no value.
        @test occursin("Absent", string(nameof(typeof(rk_bound_data(replay)[name]))))
        @test label(input(d, name)) == label(input(fitted, name)) == (name, nothing)
        @test input(d, name).observed
    end
    @test d.columns == fitted.columns && d.id == fitted.id
end

@stestset "an observed value the model states or computes is no dataframe column" begin
    d = brm_descriptor(RKBRMI(Labels.computed_responses(label_data)))
    @test label(input(d, :ly)) == label(input(d, :ybar)) == (nothing, :computed)
    @test label(input(d, :target)) == (nothing, :constant)
    @test all(name -> input(d, name).observed, (:ly, :ybar, :target))
    @test d.columns == (:x, :y, :yp)
end

@stestset "a design without a response keeps the fitted program identity" begin
    fit = RKBRMI(plain_model(plain_data))
    replay = reprocess(fit, (; plain_data.x, plain_data.g, plain_data.y))
    d = brm_descriptor(replay)
    @test d.held_out == ()
    @test input(d, :y).observed
    @test :z in d.columns
    @test d.id == brm_descriptor(fit).id
end

mi_model(data) = @brm data begin
    mx ~ Normal(0, 1)
    mi(x) .~ Normal.(mx, 1.0)
    sigma ~ Exponential(1)
    mu ~ 1 + x
    y .~ Normal.(mu, sigma)
end
mi_data = (; x=Union{Missing,Float64}[0.3, missing, -0.5, 1.2, missing, 0.1],
    y=[0.2, 1.1, -0.4, 0.8, 1.6, 0.3])

@stestset "a non-centered completion is another program" begin
    centred = brm_descriptor(RKBRMI(mi_model(mi_data)))
    noncentred = brm_descriptor(RKBRMI(mi_model(mi_data); completions=:noncentered))
    @test centred.id != noncentred.id
    @test centred.columns == noncentred.columns
end

# A grouping and a centred covariate fit their preprocessing from fit-role
# inputs: bound copies of the `site` and `x` columns (snag
# `brm-descriptor-r-809e9042`, where `site_fit` had neither a column nor a
# transform). String labels, as the reporter's model has.
grouped_model(data) = @brm data begin
    sigma ~ Exponential(1)
    mu ~ 1 + center(x) + (1 | site)
    y .~ Normal.(mu, sigma)
end
grouped_data = (; x=[-1.0, 0.5, 2.0, 0.25, 1.0, -0.3, 0.8, -0.6],
    site=["b", "a", "c", "a", "b", "c", "a", "b"],
    y=[0.2, 1.1, -0.4, 0.8, 1.6, 0.3, 0.9, -0.1])
# Other rows of the same sites, another mean of `x`.
grouped_other = (; x=[3.0, 2.5, 4.0, 1.5],
    site=["c", "b", "a", "a"], y=[1.0, 0.4, 0.9, -0.2])
fit_inputs(d) = [i for i in d.inputs if i.transform === :fit]

@stestset "a fit-role input names the column it copies" begin
    rk = RKBRMI(grouped_model(grouped_data))
    d = brm_descriptor(rk)
    @test classified(d)
    fits = fit_inputs(d)
    @test Set(i.column for i in fits) == Set([:site, :x])
    bound = rk_bound_data(rk)
    for i in fits
        @test i.name !== i.column && !i.observed && !i.derived
        # On a first build it holds the column's own values.
        @test bound[i.name] == getfield(grouped_data, i.column)
    end
    @test input(d, :site).column === :site && input(d, :site).transform === nothing
    # The grouping's level table and each row's level are definitions the
    # program computes from the fit-role input, not a level table BRM binds.
    @test input(d, :site_fit_levels).transform === :computed
    @test input(d, :site_level).transform === :computed
    @test !any(i -> i.transform === :levels, d.inputs)
    # On a frozen replay it holds the training column, not the replay's rows,
    # which is why it is no plain column read.
    replay = reprocess(rk, grouped_other)
    r = brm_descriptor(replay)
    @test r.id == d.id
    @test classified(r)
    rebound = rk_bound_data(replay)
    for i in fit_inputs(r)
        @test rebound[i.name] == getfield(grouped_data, i.column)
        @test rebound[i.column] == getfield(grouped_other, i.column)
    end
    @test Set(i.column for i in fit_inputs(r)) == Set([:site, :x])
end

# A component that groups by its input: its fit-role inputs are hoisted into
# the caller's graph and name the caller's columns.
@brm function unit_field(unit, scale)
    value ~ 1 + (1 | unit)
    effect(value, Intercept) ~ Normal(0, 1)
    sd(value, unit) ~ Exponential(scale)
    return value
end
component_model(data) = @brm data begin
    left ~ unit_field(unit_l, scale)
    right ~ unit_field(unit_r, 0.5)
    y_l .~ Normal.(left, 0.7)
    y_r .~ Normal.(right, 0.7)
    scale ~ Exponential(1)
end
component_data = (; unit_l=["a", "a", "b", "c"], unit_r=["p", "q", "q"],
    y_l=[2.3, 2.4, 2.2, 2.5], y_r=[2.1, 1.9, 2.6])

@stestset "a component's fit-role inputs name the caller's columns" begin
    rk = RKBRMI(component_model(component_data))
    d = brm_descriptor(rk)
    @test classified(d)
    fits = fit_inputs(d)
    @test sort!([i.column for i in fits]) == [:unit_l, :unit_r]
    bound = rk_bound_data(rk)
    @test all(i -> bound[i.name] == getfield(component_data, i.column), fits)
end

# What a component binds for itself, its constants, a factor's level table and
# level count, has the label of the same value written in the model.
@brm function labelled(v, g, s)
    c = constant(2 * s)
    w = constant(v .- mean(v))
    mu ~ 1 + g
    b ~ Normal(0, c)
    return mu .+ b .* w
end
@brm function labelled_outer(v, g, s)
    inner ~ labelled(v, g, s)
    return 2 .* inner
end
@brm function labelled_member(r, v)
    c = constant(2 * r.scale)
    b ~ Normal(0, c)
    return b * sum(v)
end
@brm function labelled_curve(r)
    f ~ 0 + hsgp(r.time; k=3, c=1.5, by=r.unit)
    return sum(f)
end
labelled_curves(data) = @brm data begin
    for entry in records
        blocks[entry.id] ~ labelled_curve(entry)
    end
    z .~ Normal.(blocks, 1)
end
labelled_inline(data) = @brm data begin
    c = constant(2 * guess)
    w = constant(x .- mean(x))
    mu ~ 1 + g
    b ~ Normal(0, c)
    y .~ Normal.(mu .+ b .* w, 1)
end
labelled_call(data) = @brm data begin
    m ~ labelled(x, g, guess)
    y .~ Normal.(m, 1)
end
labelled_nested(data) = @brm data begin
    m ~ labelled_outer(x, g, guess)
    y .~ Normal.(m, 1)
end
labelled_members(data) = @brm data begin
    for entry in records
        blocks[entry.id] ~ labelled_member(entry, x)
    end
    z .~ Normal.(blocks, 1)
end
labelled_data = (; x=[1.0, 2.0, 3.0, 1.5], g=["a", "b", "a", "c"], guess=0.7,
    y=[0.2, 0.5, 0.1, 0.4], z=[0.3, -0.2],
    records=[(id=:p, scale=0.5), (id=:q, scale=0.9)])
labelled_other = (; x=[1.2, 2.5, 1.1, 2.0], g=["c", "a", "b", "a"], guess=0.4,
    y=[0.1, 0.9, 0.3, -0.2], z=[0.1, 0.4], records=labelled_data.records)
generated_labels(d) = sort!([string(i.transform) => i.derived for i in d.inputs
    if i.column === nothing && i.transform !== :computed])

@stestset "a component's own inputs have the labels they have in the model" begin
    inline = generated_labels(brm_descriptor(RKBRMI(labelled_inline(labelled_data))))
    @test count(==("constant" => false), inline) == 2
    @test any(label -> first(label) == "levels", inline)
    for build in (labelled_call, labelled_nested)
        rk = RKBRMI(build(labelled_data))
        for backend in (rk, reprocess(rk, labelled_other))
            d = brm_descriptor(backend)
            @test classified(d)
            @test generated_labels(d) == inline
            @test Set(d.columns) == Set((:g, :guess, :x, :y))
        end
    end
    rk = RKBRMI(labelled_members(labelled_data))
    d = brm_descriptor(rk)
    @test classified(d)
    constant = only(i for i in d.inputs if i.transform === :constant)
    @test rk_bound_data(rk)[constant.name] == [1.0, 1.8]
    # A member's grouped smooth reads its own fitted levels, one table each.
    curves(units...) = [(; id, time=repeat([0.0, 1.0, 2.0], length(unit)),
        unit=repeat(unit; inner=3)) for (id, unit) in zip((:p, :q), units)]
    rk = RKBRMI(labelled_curves((; z=[0.3, -0.2], records=curves([1, 2, 3], [1, 3]))))
    d = brm_descriptor(rk)
    @test classified(d)
    levels = only(i for i in d.inputs if i.transform === :levels)
    @test rk_bound_data(rk)[levels.name] == [[1, 2, 3], [1, 3]]
end

@stestset "a frozen replay runs the fit's program on the new data" begin
    rk = RKBRMI(plain_model(plain_data))
    d = brm_descriptor(rk)
    replay = reprocess(rk, plain_other)
    r = brm_descriptor(replay)
    @test r.id == d.id
    # The bound inputs in their order, without RKPPL's internal copy of the
    # level count `g_n`, which is bound as well.
    @test [i.name for i in r.inputs] ==
        setdiff(keys(rk_bound_data(replay)), keys(internal_names(replay)))
    @test input(r, :x).column === :x
    @test classified(r)
end

# A function of the caller that the program calls is an input of its graph, so
# the graph's bound inputs hold it. It is no data: the descriptor leaves it out
# and the identity hashes it with the callables.
captured_shift(x, a) = x .- a
captured_model(data) = @brm data begin
    a ~ Normal(0, 1)
    mu = captured_shift(x, a)
    y .~ Normal.(mu, 1)
end

@stestset "a function the program captures is a bound input but no data" begin
    data = (; x=[-0.5, 0.1, 0.7], y=[0.2, -0.3, 0.4])
    rk = RKBRMI(captured_model(data))
    bound, inputs = rk_bound_data(rk), BRM._rk_data_inputs(rk)
    @test only(bound[name] for name in setdiff(keys(bound), keys(inputs))) === captured_shift
    @test Tuple(i.name for i in brm_descriptor(rk).inputs) == Tuple(keys(inputs))
    @test keys(BRM._rk_identity_data(rk)) == keys(inputs)
    @test first.(BRM._brm_rk_binding_parts(rk).data) == collect(keys(inputs))
    mu = ReactiveKernels.prepare(rk.model.spec; have=(:unconstrained, keys(bound)...),
        want=:mu, bound)
    @test mu([0.3]) ≈ data.x .- 0.3
    @test BRM._brm_rk_binding_identity(rk, "t") ==
        BRM._brm_rk_binding_identity(RKBRMI(captured_model(data)), "t")
    design = (; x=[1.0, 2.0], y=[0.0, 0.1])
    @test isequal(rk_design_binder(rk)(design), rk_bound_data(reprocess(rk, design)))
end

# Both a scalar alias and a captured function can be graph inputs. The
# descriptor exposes the original scalar once and leaves the function out.
captured_with_rate(data) = @brm data begin
    sigma ~ Exponential(s)
    a ~ Normal(0, 1)
    mu = captured_shift(x, a)
    y .~ Normal.(mu, sigma)
end

@stestset "a captured function and a scalar prior share the same graph" begin
    rk = RKBRMI(captured_with_rate((; x=[-0.5, 0.1, 0.7], y=[0.2, -0.3, 0.4], s=1.7)))
    bound = rk_bound_data(rk)
    own = internal_names(rk)
    @test :s in values(own)
    capture = only(n for n in keys(bound) if bound[n] === captured_shift)
    d = brm_descriptor(rk)
    @test input(d, :s).column === :s
    @test allunique(i.name for i in d.inputs)
    @test input_names(d) == Set(get(own, n, n) for n in keys(bound) if n != capture)
    @test capture ∉ required_brm_inputs(d)
end
