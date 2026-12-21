# Data-free replay must retain the record and observation metadata carried by
# a model's raw columns until the planner has rebuilt its member components.
using Test, BayesianRegressionModels, Distributions, Serialization
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels
using Enzyme, LogDensityProblems
using DifferentiationInterface: AutoEnzyme

@brm function measured(record)
    mu ~ 1 + record.x
    effect(mu, :) ~ Normal(0, 1)
    return sum(mu)
end
const measured_model = @brm begin
    for record in records
        readings[record.id] ~ measured(record)
    end
    y .~ Normal.(readings, 1)
end

@brm function observed(record)
    mu ~ 1 + record.x
    effect(mu, :) ~ Normal(0, 1)
    @observe s shared member begin
        record.y[s] ~ Normal(shared .+ member[record.pick[s]], 1)
    end
    return mu
end
const observed_model = @brm begin
    for record in records
        readings[record.id] ~ observed(record)
    end
    @plate for s in eachindex(input)
        shared[s] = 0.5 * input[s]
        observe(readings, s, shared[s])
    end
end

# The explicit spelling that replaces the deprecated `@observe` clause.
@brm function explicit_observed(record, shared)
    mu ~ 1 + record.x
    effect(mu, :) ~ Normal(0, 1)
    @plate for s in eachindex(record.y)
        record.y[s] .~ Normal.(shared[s] .+ mu[record.pick[s]], 1)
    end
    return mu
end
const explicit_observed_model = @brm begin
    @plate for s in eachindex(input)
        shared[s] = 0.5 * input[s]
    end
    for record in records
        readings[record.id] ~ explicit_observed(record, shared)
    end
end

function state_bytes(state)
    io = IOBuffer()
    serialize(io, state)
    take!(io)
end

function graph_readings(rk, u)
    bound = rk_bound_data(rk)
    query = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, keys(bound)...), want=(:readings,), bound)
    value = Base.invokelatest(query, u)
    value isa Tuple ? only(value) : value
end

function density_gradient(rk, u)
    problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    LogDensityProblems.logdensity_and_gradient(problem, u)
end

function check_replay(build, train, designs, oracle)
    fit = RKBRMI(build(train))
    state = deserialize(IOBuffer(state_bytes(brm_fitted_state(fit))))
    original = state_bytes(state)
    @test length(state.coordinates) == 4
    first_free = RKBRMI(build(train), state)
    binder = rk_design_binder(first_free)
    for design in (train, designs...)
        live = reprocess(fit, design)
        free = RKBRMI(build(design), state)
        again = reprocess(first_free, design)
        @test coordinate_names(free.model.layout) == coordinate_names(live.model.layout)
        @test isequal(binder(design), rk_bound_data(again))
        for u in (fill(0.2, 4), [-0.3, 0.1, 0.4, -0.2])
            expected = density_gradient(live, u)
            @test all(isfinite, last(expected))
            @test density_gradient(free, u) == expected
            @test density_gradient(again, u) == expected
            @test graph_readings(free, u) == graph_readings(live, u)
            @test graph_readings(again, u) == graph_readings(live, u)
        end
        # Equal coefficients give an independent Normal-density oracle without
        # depending on the backend's choice of parameter ordering.
        @test first(density_gradient(free, fill(0.2, 4))) ≈ oracle(design, 0.2)
        exported = deserialize(IOBuffer(state_bytes(brm_fitted_state(free))))
        reopened = RKBRMI(build(design), exported)
        @test density_gradient(reopened, fill(0.2, 4)) == density_gradient(free, fill(0.2, 4))
    end
    @test state_bytes(state) == original
end

@testset "Data-free record formula replay" begin
    train = (records=[(id=:a, x=[0.1, 0.3]), (id=:b, x=[0.4, 0.7, 0.2])], y=[0.5, 0.8])
    changed = (records=[(id=:b, x=[-0.2]), (id=:a, x=[1.0, 0.6, -0.1])], y=[-0.2, 0.4])
    reordered = merge(train, (; records=reverse(train.records)))
    function oracle(data, coefficient)
        prior = 4 * logpdf(Normal(), coefficient)
        # Returned collection values follow the caller's record order; fitted
        # parameter coordinates retain their keyed identities across reordering.
        prior + sum(logpdf(Normal(coefficient * (length(r.x) + sum(r.x)), 1), y)
            for (r, y) in zip(data.records, data.y))
    end
    check_replay(measured_model, train, (changed, reordered), oracle)
end

@testset "Data-free observed member vector replay" begin
    train = (records=[
        (id=:b, x=[0.2, 0.7], pick=[[1], [2]], y=[[0.4], [0.1]]),
        (id=:a, x=[0.1, 0.5, 0.8], pick=[[2, 3], Int[]], y=[[0.6, -0.3], Float64[]]),
    ], input=[0.4, -0.2])
    changed = (records=[
        (id=:a, x=[-0.3, 0.6], pick=[Int[], [2, 1]], y=[Float64[], [0.2, -0.1]]),
        (id=:b, x=[1.2], pick=[[1], [1]], y=[[0.3], [0.5]]),
    ], input=[-0.1, 0.7])
    reordered = merge(train, (; records=reverse(train.records)))
    function oracle(data, coefficient)
        value = 4 * logpdf(Normal(), coefficient)
        for r in data.records, s in eachindex(data.input), (row, y) in zip(r.pick[s], r.y[s])
            value += logpdf(Normal(0.5 * data.input[s] + coefficient * (1 + r.x[row]), 1), y)
        end
        value
    end
    @testset "legacy" check_replay(observed_model, train, (changed, reordered), oracle)
    @testset "explicit" check_replay(explicit_observed_model, train, (changed, reordered), oracle)
end
