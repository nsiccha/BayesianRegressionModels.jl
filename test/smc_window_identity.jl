include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
using Enzyme, ADTypes, DifferentiationInterface, SequentialMonteCarlo, WarmupHMC
using Random, Serialization
import CategoricalArrays as CA
include("smc_window_fixture.jl")
const W = SMCWindowFixture
const E = Base.get_extension(BayesianRegressionModels, :BayesianRegressionModelsSMCExt)

struct PaddedWindowRecord
    active::Bool
    index::Int64
end

function serialized_bytes(value)
    io = IOBuffer()
    serialize(io, value)
    take!(io)
end

@testset "Streaming identities describe values, not storage" begin
    a = [PaddedWindowRecord(true, 7)]
    b = deepcopy(a)
    # Set only unused padding, making the old byte hash fail deterministically
    # without depending on which bytes the allocator happened to leave there.
    @test fieldoffset(PaddedWindowRecord, 2) > sizeof(Bool)
    reinterpret(UInt8, a)[2] = 0x31
    reinterpret(UInt8, b)[2] = 0x32
    @test a == b
    @test serialized_bytes(a) != serialized_bytes(b)
    @test E.streaming_identity(a) == E.streaming_identity(b)
    @test E.streaming_identity(a) == E.streaming_identity(W.roundtrip(a))
    b[1] = PaddedWindowRecord(false, 7)
    @test E.streaming_identity(a) != E.streaming_identity(b)

    values = [0.25, -0.75]
    shared = (; first=values, second=values)
    independent = (; first=copy(values), second=copy(values))
    @test serialized_bytes(shared) != serialized_bytes(independent)
    @test E.streaming_identity(shared) == E.streaming_identity(independent)
    left = Dict(:a => shared, :b => independent)
    right = Dict(:b => independent, :a => shared)
    @test E.streaming_identity(left) == E.streaming_identity(right)
    @test E.streaming_identity(left) == E.streaming_identity(deepcopy(left))
    # Layout aliases exposed the failure: deepcopy rebuilds a Dict,
    # changing its table capacity/order without changing any key or value.
    aliases = Dict{Symbol,Tuple{Vararg{Symbol}}}()
    sizehint!(aliases, 1024)
    for i in 1:32
        aliases[Symbol("coordinate_$i")] = (:group, :level)
    end
    rebuilt = deepcopy(aliases)
    @test aliases == rebuilt
    @test serialized_bytes(aliases) != serialized_bytes(rebuilt)
    @test E.streaming_identity(aliases) == E.streaming_identity(rebuilt)
    rebuilt[:coordinate_1] = (:group, :different_level)
    @test E.streaming_identity(aliases) != E.streaming_identity(rebuilt)
    @test E.streaming_identity(values) != E.streaming_identity(reshape(values, 1, 2))
    @test E.streaming_identity(values) != E.streaming_identity(Float32.(values))
    @test E.streaming_identity(0.0) != E.streaming_identity(-0.0)
    independent.first[1] += 1
    @test E.streaming_identity(shared) != E.streaming_identity(independent)
end

@testset "A binding's identity reads equal columns alike, one array or two" begin
    B = BayesianRegressionModels
    v = [0.1, 0.4, -0.2, 0.3]
    line = @brm begin
        mu ~ 1 + x + z
        y .~ Normal.(mu, 1.0)
    end
    columns(x, z) = (; x, z, g=["a", "a", "b", "b"], y=[0.2, 0.1, 0.5, -0.3])
    build(x, z) = RKBRMI(line(columns(x, z)))
    # Through BRM 0.3.166 a model held the caller's arrays, so one array under two names
    # was one in the binding. A model now copies each column (0.3.167). Columns BRM
    # supplies itself are not copied, which gives the binding of before.
    held(builder, x, z) = RKBRMI(builder(
        B._brm_owned_columns(Dict{Symbol,Any}(pairs(columns(x, z))))))
    shared, apart = held(line, v, v), build(v, v)
    # Positive control: one array in the one binding, two in the other, and the older
    # formula tells them apart.
    data = B._rk_identity_data(shared)
    @test data.x === data.z
    data = B._rk_identity_data(apart)
    @test data.x == data.z && data.x !== data.z
    old(rk, tag="t") = B._brm_rk_binding_identity(rk, tag; by_value=false)
    @test old(shared) != old(apart)
    for identity in (E.binding_identity, rk -> B._brm_rk_binding_identity(rk, "brm-svi-v1"))
        @test identity(shared) == identity(apart)
        @test identity(shared) != identity(build(v, reverse(v)))
    end
    # A Laplace target has its own identity, which always read them alike.
    laplace(rk) = E.binding_identity(brm_laplace_problem(rk;
        ad_backend=AutoEnzyme(; mode=Enzyme.Reverse), structured=false))
    grouped = @brm begin
        mu ~ 1 + x + z + (1 | g)
        y .~ Normal.(mu, 1.0)
    end
    one, two = held(grouped, v, v), RKBRMI(grouped(columns(v, v)))
    @test old(one) != old(two)
    @test laplace(one) == laplace(two) != laplace(RKBRMI(grouped(columns(v, reverse(v)))))
    # One array, and columns that differ, keep the identity they always had.
    for rk in (shared, build(v, reverse(v)))
        @test B._brm_rk_binding_identity(rk, "t") == old(rk)
    end
    # Equal arrays of another type, shape or sign of zero stay apart.
    written(x) = (io = IOBuffer(); B._brm_serialize_values(io, x); take!(io))
    for other in (Float32.(v), reshape(v, 2, 2), Any[v...], [v; 0.0], [v[1:3]; 0.4])
        @test written((v, other)) != written((v, v))
    end
    @test written(([0.0], [-0.0])) != written(([0.0], [0.0]))
    # Rows of a ragged column, one array or several.
    @test written([v, v]) == written([v, copy(v)]) != written([v, reverse(v)])
    # A checkpoint that holds the older formula's identity still names its model.
    saved = old(apart, E.SMC_BINDING_TAG)
    @test saved != E.binding_identity(apart)
    @test E.is_binding(apart, saved)
    # So does one a version through 0.3.166 stored for one array under both names.
    saved = old(shared, E.SMC_BINDING_TAG)
    @test saved != old(apart, E.SMC_BINDING_TAG)
    @test E.is_binding(apart, saved)
    @test_throws "binding has changed" E.check_identity(build(v, reverse(v)), saved, "binding")
end

# What an older version stored: the same targets under the older formula's names.
@testset "Fits, schedules and stopped tuning runs under an older name continue" begin
    B, PPL = BayesianRegressionModels, ReactiveKernelsPPL
    old(rk) = B._brm_rk_binding_identity(rk, E.SMC_BINDING_TAG; by_value=false)
    # Two separate equal columns, which the older formula tells from one.
    declared(v, y) = @brm (; x=copy(v), z=copy(v), y) begin
        mu ~ 0 + x + z
        effect(mu, :) ~ Normal(0, 1)
        y .~ Normal.(mu, 1.0)
    end
    v, y = [0.1, 0.4, -0.2, 0.3], [0.2, 0.1, 0.5, -0.3]
    rk = RKBRMI(declared(v, y))
    ad_backend = AutoEnzyme(; mode=Enzyme.Reverse)
    options = SMCOptions(; moves=1, max_tree_depth=3)
    controls = (; init=zeros(2), temperatures=(0.0, 1.0), pilot=:adaptive, pilot_steps=8,
        max_reflections=0, recording_target=16, pilot_evaluations=32, options)
    # A run the older version stopped, on disk and in memory, and the schedule it becomes.
    function continued(target, args...; previous=(;), kwargs...)
        mktempdir() do checkpoint_dir
            stopped = PPL.tune_smc(target; rng=Xoshiro(1), controls..., previous...,
                checkpoint_dir, callback=(_, boundary) -> boundary === :init)
            @test stopped isa SMCTuningPartial
            schedule = brm_smc_tune(args...; rng=Xoshiro(2), controls..., kwargs...,
                resume=stopped)
            @test W.equal(schedule, brm_smc_tune(args...; rng=Xoshiro(3), controls...,
                kwargs..., checkpoint_dir, resume=true))
            @test schedule.target.binding_id == target.signature.binding_id
            schedule
        end
    end
    tuned(schedule) = SMCOptions(; moves=1, max_tree_depth=3, tuning=schedule)

    @test old(rk) != E.binding_identity(rk)
    schedule = continued(E.prepare(rk, ad_backend, old(rk), old(rk)), rk)
    before = brm_smc_fit(rk; rng=Xoshiro(4), particles=32, options=tuned(schedule))
    @test before.model_id == before.binding_id == old(rk)
    before = brm_smc_resume(rk, W.roundtrip(brm_smc_checkpoint(before)))
    now = brm_smc_fit(rk; rng=Xoshiro(5), particles=32, options)
    @test now.binding_id == E.binding_identity(rk)
    @test length(brm_smc_compare(before, now).runs) == 2
    @test length(brm_smc_compare(now, before).runs) == 2
    # Other data stay refused, by the comparison and by the stopped run.
    other = RKBRMI(declared(v, reverse(y)))
    @test_throws "different model, data" brm_smc_compare(before,
        brm_smc_fit(other; rng=Xoshiro(6), particles=32, options))
    @test_throws "different bridge" brm_smc_fit(other; particles=32, options=tuned(schedule))

    # An update of that fit, whose previous posterior has the older name too.
    data = (; x=[v; 0.2], z=[v; 0.2], y=[y; 0.4])
    next = E.smc_update_model(rk, data)
    @test old(next) != E.binding_identity(next)
    schedule = continued(E.prepare(next, ad_backend, old(rk), old(next)), before, data;
        previous=(; previous=E.prepare(rk, ad_backend, old(rk), old(rk))))
    updated = brm_smc_update(before, data; options=tuned(schedule))
    @test (updated.binding_id, updated.previous_id) == (old(next), old(rk))
    @test length(brm_smc_compare(updated, brm_smc_update(now, data; options)).runs) == 2
    @test_throws "previous posterior" brm_smc_compare(updated,
        brm_smc_fit(next; rng=Xoshiro(7), particles=32, options))

    # A new window under the carried posterior.
    carried, window = brm_smc_carry(before), declared([0.5, -0.1], [0.3, 0.2])
    schedule = continued(last(E.prepare_window(carried, window, ad_backend;
        saved_id=old(RKBRMI(window, carried.preprocessing)))), carried, window)
    @test brm_smc_update(carried, window; rng=Xoshiro(8), particles=32,
        options=tuned(schedule)).binding_id == schedule.target.binding_id
end

# Rebuilds of one model around an anonymous callable: each evaluation of the
# same source has another generated name.
window_shift = nothing
function window_callable_backend(source)
    global window_shift = eval(source)
    RKBRMI(BayesianRegressionModels.brm(quote
        mu ~ 1 + (1 | g)
        effect(mu, Intercept) ~ Normal(0, 1)
        sd(mu, g) ~ LogNormal(log(0.7), 0.2)
        y .~ Normal.(window_shift(mu), 0.8)
    end; mod=@__MODULE__)((; g=repeat(["a", "b", "c"], inner=2),
        y=[0.3, 0.9, -0.5, 0.1, 1.1, 0.7])))
end
# In a cell, where a Laplace problem's partition can evaluate the callable by row.
function window_callable_cell_backend(source)
    global window_shift = eval(source)
    RKBRMI(BayesianRegressionModels.brm(quote
        mu ~ 1 + (1 | subject)
        effect(mu, Intercept) ~ Normal(0, 1)
        sd(mu, subject) ~ LogNormal(log(0.7), 0.2)
        @plate for i in eachindex(mu)
            y[i] .~ Normal.(window_shift(mu[i]), 0.8)
        end
    end; mod=@__MODULE__)((; subject=["a", "b", "c"],
        y=[[0.3, 0.9], [-0.5, 0.1], [1.1, 0.7]])))
end

@testset "Identities read what a generated callable computes, not what names it" begin
    B = BayesianRegressionModels
    F = Base.get_extension(B, :BayesianRegressionModelsFilterExt)
    a = window_callable_backend(:(eta -> eta .+ 0.1))
    b = window_callable_backend(:(eta -> eta .+ 0.1))
    other = window_callable_backend(:(eta -> eta .+ 0.2))
    # Positive controls: what names it tells the rebuilds apart, also as source text.
    @test B._brm_rk_binding_identity(a, "t"; stable=false) !=
        B._brm_rk_binding_identity(b, "t"; stable=false)
    @test string(brm_source(a)) != string(brm_source(b))
    for identity in (E.binding_identity, rk -> E.streaming_source(rk, nothing),
            rk -> F.source_identity(rk, nothing, nothing), B._brm_svi_source_id)
        @test identity(a) == identity(b)
        @test identity(a) != identity(other)
    end
    frame(rk) = E.laplace_identity(E.laplace_frame(brm_laplace_problem(rk;
        ad_backend=AutoEnzyme(; mode=Enzyme.Reverse), structured=false)))
    cell_a = window_callable_cell_backend(:(eta -> eta .+ 0.1))
    cell_b = window_callable_cell_backend(:(eta -> eta .+ 0.1))
    cell_other = window_callable_cell_backend(:(eta -> eta .+ 0.2))
    @test frame(cell_a) == frame(cell_b)
    @test frame(cell_a) != frame(cell_other)
    # A fitted state replays on the rebuilt declaration, also one exported as old
    # text that holds its generated name.
    state = brm_fitted_state(a)
    @test !occursin("#", replace(state.declaration, "#generated" => ""))
    @test RKBRMI(brm_source(b), state) isa RKBRMI
    @test B._brm_stable_declaration(string(brm_source(a))) == state.declaration
    @test_throws "exported from another model" RKBRMI(
        brm_source(RKBRMI(W.normal((; y=[0.2, -0.1, 0.4])))), state)
    # Without a generated callable each keeps the digest and the text it always had.
    plain = RKBRMI(W.normal((; y=[0.2, -0.1, 0.4])))
    @test B._brm_rk_binding_identity(plain, "t") ==
        B._brm_rk_binding_identity(plain, "t"; stable=false)
    @test B._brm_declaration_text(brm_source(plain)) ==
        sprint(show, brm_source(plain); context=:brm_documentation => false)
    @test B._brm_stable_declaration("y ~ Normal(#3(mu), f(#3#4, #inner#12), 0.8)") ==
        "y ~ Normal(#generated(mu), f(#generated, #generated), 0.8)"
end

# From 0.3.191 a random slope over a categorical column records the levels its fit
# observed. Checkpoints of earlier versions hold no such record and still open.
@testset "A Laplace checkpoint's identity leaves out a slope's observed levels" begin
    data = (; g=repeat(["a", "b", "c", "d"], inner=3),
        c=CA.categorical(repeat(["top", "lo", "mid"], 4); levels=["top", "none", "lo", "mid"]),
        y=[0.3, -0.2, 0.5, 0.9, 0.1, -0.4, 0.2, 0.6, -0.1, 0.4, 0.7, -0.3])
    problem(d) = brm_laplace_problem(RKBRMI(@brm d begin
            mu ~ 1 + (1 + c || g)
            effect(mu, Intercept) ~ Normal(0, 1)
            y .~ Normal.(mu, 1)
        end); ad_backend=AutoEnzyme(; mode=Enzyme.Reverse), integrate=(:g,))
    p = problem(data)
    recorded = BayesianRegressionModels._rk_recorded_fits(E.laplace_backend(p))
    @test recorded[(:observed_levels, :c)] == ["top", "lo", "mid"]
    earlier = delete!(copy(recorded), (:observed_levels, :c))
    frame = E.laplace_frame(p)
    identity(fits) = E.laplace_identity(merge(frame,
        (; preprocessing=merge(frame.preprocessing, (; fits)))))
    @test E.laplace_identity(frame) == identity(earlier)
    # Positive control: the record alone would change the identity.
    @test identity(recorded) != identity(earlier)
    checkpoint = W.roundtrip(brm_smc_checkpoint(brm_smc_fit(p; rng=Xoshiro(151),
        particles=16, options=SMCOptions(; moves=1, max_tree_depth=3), stages=0)))
    @test brm_smc_fit(brm_smc_resume(problem(data), checkpoint)).state.temperature == 1
    @test_throws ArgumentError brm_smc_resume(
        problem(merge(data, (; y=data.y .+ 0.1))), checkpoint)
end

@testset "Copied carries preserve update, tuning and checkpoint validation" begin
    training = (; x=[-2.0, 0.0, 3.0], y=[-0.2, 0.1, 0.8])
    window = (; x=[-1.5, 0.5, 1.2, 3.0], y=[-0.1, 0.5, 0.7, 1.0])
    options = SMCOptions(; moves=1, stepsize=0.3, max_tree_depth=2)
    fit = brm_smc_fit(W.scaled(training); rng=Xoshiro(141), particles=32, options)
    for basis in (nothing, :fit)
        carried = brm_smc_carry(fit; basis)
        saved = W.roundtrip(carried)
        for copy in (deepcopy(carried), W.roundtrip(carried))
            partial = brm_smc_update(copy, W.scaled(window);
                rng=Xoshiro(142), particles=16, options, stages=0)
            @test partial.state.temperature == 0
            @test W.equal(carried, saved)
            checkpoint = W.roundtrip(brm_smc_checkpoint(partial))
            restored = brm_smc_resume(W.scaled(window), checkpoint)
            @test W.equal(brm_smc_checkpoint(restored), checkpoint)
            rng, init = Xoshiro(143), zeros(1)
            rng_before = Base.copy(rng)
            schedule = brm_smc_tune(copy, W.scaled(window); rng, init,
                temperatures=(0.0, 1.0), pilot_steps=2, options)
            @test schedule !== nothing
            @test rng == rng_before
            @test init == zeros(1)
            @test W.equal(carried, saved)
            # A fit owns its carry; a later caller edit cannot change it.
            copy.posterior.reference.location[1] += 1
            @test W.equal(brm_smc_checkpoint(partial), checkpoint)
            @test_throws r"carried posterior" brm_smc_update(copy, W.scaled(window); stages=0)
            @test_throws r"carried posterior" brm_smc_tune(copy, W.scaled(window); rng, init)
            checkpoint.previous.posterior.reference.location[1] += 1
            @test_throws r"carried posterior" brm_smc_resume(W.scaled(window), checkpoint)
        end
        changed = deepcopy(carried)
        changed.preprocessing.constants[:invalid_anchor] = 0.0
        @test_throws r"frozen preprocessing" brm_smc_update(changed, W.scaled(window); stages=0)
    end
end
