# Fitted summaries belong to each keyed member, including when its return is
# scalar. Reopening must keep those summaries without retaining training rows.
using Test, BayesianRegressionModels, Distributions, Serialization
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, LogDensityProblems
using DifferentiationInterface: AutoEnzyme

@brm function grouped_total(record)
    value ~ 0 + (1 | q | record.g)
    sd(value, q) ~ Exponential(1)
    return sum(value)
end
const grouped_total_model = @brm begin
    mu ~ 1 + (1 | subject)
    effect(mu, Intercept) ~ Normal(0, 1)
    sd(mu, subject) ~ Exponential(1)
    for record in records
        blocks[record.id] ~ grouped_total(record)
    end
    y .~ Normal.(mu + blocks, 1)
end

@brm function grouped_centered(record)
    value ~ 1 + center(record.x) + (1 | q | record.g)
    effect(value, :) ~ Normal(0, 1)
    sd(value, q) ~ Exponential(1)
    return value
end
const grouped_centered_model = @brm begin
    for record in records
        blocks[record.id] ~ grouped_centered(record)
    end
    y .~ Normal.(sum(blocks), 1)
end

@brm function smooth_total(record)
    value ~ 0 + hsgp(record.x; k=3)
    return sum(value)
end
const smooth_total_model = @brm begin
    for record in records
        blocks[record.id] ~ smooth_total(record)
    end
    y .~ Normal.(blocks, 1)
end

@brm function centered_expression_total(record)
    value ~ 1 + center(log(record.x))
    effect(value, :) ~ Normal(0, 1)
    return sum(value)
end
const centered_expression_model = @brm begin
    for record in records
        blocks[record.id] ~ centered_expression_total(record)
    end
    y .~ Normal.(blocks, 1)
end

function serialized_state(state)
    io = IOBuffer()
    serialize(io, state)
    take!(io)
end

function collection_value(rk, u)
    bound = rk_bound_data(rk)
    query = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, keys(bound)...), want=(:blocks,), bound)
    value = Base.invokelatest(query, u)
    value isa Tuple ? only(value) : value
end

function collection_density(rk, u)
    p = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    LogDensityProblems.logdensity_and_gradient(p, u)
end

function training_inputs_absent(rk, state)
    bound = rk_bound_data(rk)
    all(state.fit_inputs) do name
        !haskey(bound, name) || occursin("Absent", string(nameof(typeof(bound[name]))))
    end
end

@testset "Member-local grouped summaries in data-free fitted states" begin
    train = (; subject=["s1", "s2"], y=[0.1, -0.3],
        records=[(id=:east, g=["b", "a", "b", "a", "b"]),
                 (id=:west, g=["d", "c", "e", "c", "c", "d", "c"])])
    changed = (; subject=["s2", "s1"], y=[0.4, -0.2],
        records=[(id=:west, g=["e", "c", "d"]), (id=:east, g=["a", "b"])])
    subset = merge(changed, (; records=[(id=:west, g=["d", "d"]), (id=:east, g=["a"])]))
    fit = RKBRMI(grouped_total_model(train))
    state = deserialize(IOBuffer(serialized_state(brm_fitted_state(fit))))
    original = serialized_state(state)
    free = RKBRMI(grouped_total_model(train), state)
    binder = rk_design_binder(free)
    n = length(state.coordinates)
    @test n == 11 # one intercept, three scales, seven standardized group effects
    for design in (train, changed, subset, merge(train, (; records=reverse(train.records))))
        live = reprocess(fit, design)
        replay = RKBRMI(grouped_total_model(design), state)
        again = reprocess(free, design)
        @test coordinate_names(replay.model.layout) == coordinate_names(live.model.layout)
        @test training_inputs_absent(replay, state)
        @test isequal(binder(design), rk_bound_data(again))
        for u in (fill(0.2, n), collect(range(-0.3, 0.4; length=n)))
            expected = collection_density(live, u)
            @test all(isfinite, last(expected))
            @test collection_density(replay, u) == expected
            @test collection_density(again, u) == expected
            @test collection_value(replay, u) == collection_value(live, u)
        end
        # Equal raw coordinates give a density oracle independent of coordinate
        # order: all seven effects are exp(u)*u, and every scale has Exp(1) prior.
        u = 0.2
        effect = exp(u) * u
        expected = 8logpdf(Normal(), u) + 3(logpdf(Exponential(), exp(u)) + u)
        expected += sum(logpdf(Normal(u + effect + length(r.g) * effect, 1), y)
            for (r, y) in zip(design.records, design.y))
        @test first(collection_density(replay, fill(u, n))) ≈ expected
        reexport = brm_fitted_state(replay)
        reopened = RKBRMI(grouped_total_model(design), reexport)
        @test collection_density(reopened, fill(u, n)) == collection_density(replay, fill(u, n))
    end
    @test serialized_state(state) == original
    # Only unique fitted labels are kept, not the repeated raw grouping rows.
    members = [v for v in values(state.fitted.values)
        if v isa AbstractVector && !isempty(v) && first(v) isa AbstractVector{<:AbstractString}]
    @test length(members) == 1
    @test sort.(only(members)) == [["a", "b"], ["c", "d", "e"]]
end

@testset "Member-local centering and grouped vector returns" begin
    train = (; records=[
        (id=:east, g=["b", "a", "b"], x=[-1.0, 0.0, 2.0]),
        (id=:west, g=["c", "c", "d"], x=[3.0, 0.5, 1.0])], y=[0.1, -0.3, 0.2])
    changed = (; records=[
        (id=:west, g=["d", "c"], x=[0.5, -2.0]),
        (id=:east, g=["a", "b"], x=[3.0, 5.0])], y=[0.4, -0.2])
    fit = RKBRMI(grouped_centered_model(train))
    state = deserialize(IOBuffer(serialized_state(brm_fitted_state(fit))))
    original = serialized_state(state)
    n = length(state.coordinates)
    for design in (train, changed)
        live = reprocess(fit, design)
        replay = RKBRMI(grouped_centered_model(design), state)
        u = collect(range(-0.2, 0.3; length=n))
        @test collection_value(replay, u) == collection_value(live, u)
        @test collection_density(replay, u) == collection_density(live, u)
        @test training_inputs_absent(replay, state)
        reopened = RKBRMI(grouped_centered_model(design), brm_fitted_state(replay))
        @test collection_density(reopened, u) == collection_density(replay, u)
    end
    @test serialized_state(state) == original
end

@testset "Member-local fitted smooth domains" begin
    train = (; records=[(id=:east, x=[-2.0, -0.5, 1.0, 2.0]),
                       (id=:west, x=[0.1, 0.2, 0.6])], y=[0.1, -0.2])
    changed = (; records=[(id=:west, x=[0.2, 0.4]),
                         (id=:east, x=[-1.0, 0.3, 1.0])], y=[0.3, 0.5])
    fit = RKBRMI(smooth_total_model(train))
    state = deserialize(IOBuffer(serialized_state(brm_fitted_state(fit))))
    replay = RKBRMI(smooth_total_model(changed), state)
    live = reprocess(fit, changed)
    u = fill(0.2, length(state.coordinates))
    @test training_inputs_absent(replay, state)
    @test collection_value(replay, u) == collection_value(live, u)
    reopened = RKBRMI(smooth_total_model(changed), brm_fitted_state(replay))
    @test collection_value(reopened, u) == collection_value(replay, u)
end

@testset "Member-local fitted expressions retain only their summaries" begin
    train = (; records=[(id=:east, x=[0.1, 0.2, 0.3, 0.4, 0.5]),
                       (id=:west, x=[0.1, 0.2, 0.6, 0.4, 0.8, 0.9, 1.0])], y=[0.1, -0.2])
    changed = (; records=[(id=:west, x=[0.2, 0.4]),
                         (id=:east, x=[0.3, 0.6, 1.0])], y=[0.3, 0.5])
    fit = RKBRMI(centered_expression_model(train))
    state = deserialize(IOBuffer(serialized_state(brm_fitted_state(fit))))
    # Neither the raw inputs nor the fitted log(x) vectors belong in the state.
    @test length(state.fitted.values) == 1
    @test only(values(state.fitted.values)) ≈ [sum(log, r.x) / length(r.x) for r in train.records]
    for design in (train, changed, merge(train, (; records=reverse(train.records))))
        replay = RKBRMI(centered_expression_model(design), state)
        live = reprocess(fit, design)
        u = collect(range(-0.2, 0.3; length=length(state.coordinates)))
        @test training_inputs_absent(replay, state)
        @test collection_value(replay, u) == collection_value(live, u)
        @test collection_density(replay, u) == collection_density(live, u)
        reopened = RKBRMI(centered_expression_model(design), brm_fitted_state(replay))
        @test collection_density(reopened, u) == collection_density(replay, u)
    end
end
