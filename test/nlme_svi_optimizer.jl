# Same-target continuation of minibatch SVI (src/nlme_svi_optimizer.jl): a run
# stopped after any completed iteration and continued from its
# `BRMSVIOptimizerState` must reach exactly the run that never stopped — the
# same iterates, Adam state, random stream, ELBO trace, stopping decision,
# polishing average and draws — in this process and in fresh ones, including
# after an abrupt termination mid-write. A changed target is refused before any
# step. The reference is an uninterrupted run whose `save` collects its state
# after every iteration.
#
# RUN: julia --project=test test/nlme_svi_optimizer.jl [testset-filter...]
include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "nlme_fixtures.jl"))
include(joinpath(@__DIR__, "nlme_svi_fixture.jl"))
include(joinpath(@__DIR__, "nlme_svi_streaming_fixture.jl"))
using LinearAlgebra, Random, Serialization
import Treebars

# A short exploration (at least six windows of 20 iterations) and polishing
# (four windows), so the legacy ELBO-only run converges in a few hundred
# iterations. Default stationarity checkpoints have their own longer-run tests.
const SVI_OPT = (; batch_size=4, window=20, min_windows=6, patience=3,
    polish_windows=4, max_iterations=3000, stationarity=false, centering=nothing)

svi_bytes(x) = (io = IOBuffer(); serialize(io, x); position(io))

# `svi_gauss_model` with another prior: another program on the same data.
svi_gauss_changed_model(data) = @brm data begin
    sigma ~ Exponential(2)
    a ~ 1 + (1 | g | subject)
    b ~ 1 + (1 | g | subject)
    @plate for i in eachindex(a)
        y[i] .~ Normal.(a[i] .+ b[i] .* x[i], sigma)
    end
end

# The callables of `svi_callable_model` (test/nlme_svi_optimizer_process.jl has
# `svi_shift` from another driver).
svi_shift_with(c) = eta -> eta .+ c
const svi_shift = eta -> eta .+ 0.1
const svi_shift_other = eta -> eta .+ 0.2
const svi_shift_captured = svi_shift_with(0.1)
const svi_shift_captured_other = svi_shift_with(0.2)
svi_shift_slot = nothing

# The uninterrupted reference run and its state after every iteration.
function svi_reference(m; kwargs...)
    states = BRMSVIOptimizerState[]
    fit = brm_svi_fit(s -> push!(states, s), m; checkpoint_every=1, kwargs...)
    @test [s.run.iteration for s in states] == 1:fit.diagnostics.iterations
    fit, states
end

@stestset "an interrupted run continues exactly: exploration, window end, polishing" begin
    m = brm_nlme_model(RKBRMI(svi_gauss_model(svi_gauss_data(Xoshiro(101), 12)));
        ad_backend=NLME_AD)
    full, states = svi_reference(m; rng=Xoshiro(102), SVI_OPT..., ndraws=40)
    @test full.diagnostics.execution == (; device=:cpu, backend=:julia)
    @test_throws "device must be" brm_svi_fit(m; device=:gup)
    @test_throws "loaded GPU fitting runtime" brm_svi_fit(m; device=:gpu)
    @test full.diagnostics.converged && full.diagnostics.finished
    P = full.diagnostics.optimizer.run.polish_start
    @test P >= 120
    # Stops mid-window while exploring, at a window end, and while polishing;
    # each stopped call also draws, which must not move the stream.
    first_fit = brm_svi_fit(m; rng=Xoshiro(102), SVI_OPT..., stop_after=37, ndraws=15)
    @test !first_fit.diagnostics.finished && first_fit.diagnostics.iterations == 37
    s1 = brm_svi_optimizer_checkpoint(first_fit)
    @test svi_same_state(s1, states[37])
    saved = BRMSVIOptimizerState[]
    second = brm_svi_resume(s -> push!(saved, s), m, s1; stop_after=23, ndraws=15)
    @test second.diagnostics.iterations == 60
    @test [s.run.iteration for s in saved] == [40, 60]
    @test svi_same_state(only(filter(s -> s.run.iteration == 60, saved)), states[60])
    third = brm_svi_resume(m, second; stop_after=P + 13 - 60, ndraws=15)
    s3 = brm_svi_optimizer_checkpoint(third)
    @test s3.run.polish_start == P && s3.run.iteration == P + 13
    @test svi_same_state(s3, states[P+13])
    # A stopped polishing run reports its running average, not the raw iterate.
    @test third.diagnostics.q.μ == s3.run.average.μ != s3.run.q.μ
    final = brm_svi_resume(m, s3; ndraws=40)
    @test svi_same_result(final, full)
    @test svi_same_state(brm_svi_optimizer_checkpoint(final),
        brm_svi_optimizer_checkpoint(full))
    # A format-1 checkpoint (BRM 0.2.237 and earlier) held a dense unit's
    # averaged precision while polishing. It resumes from the covariance that
    # stands for, to rounding, and the caller's checkpoint is left unchanged.
    @test s3.format == 2
    old = brm_svi_optimizer_checkpoint(s3)
    @test all(Λ -> Λ isa Matrix, old.run.average.Λ)
    foreach(Λ -> Λ .= inv(Symmetric(Λ)), old.run.average.Λ)
    old = BRMSVIOptimizerState(1, old.identity, old.previous, old.controls, old.run)
    kept = deepcopy(old.run.average.Λ)
    upgraded = brm_svi_resume(m, old; ndraws=40)
    @test old.format == 1 && old.run.average.Λ == kept
    @test brm_svi_optimizer_checkpoint(upgraded).format == 2
    @test upgraded.diagnostics.iterations == final.diagnostics.iterations
    @test all(isapprox.(upgraded.diagnostics.q.Λ, final.diagnostics.q.Λ; rtol=1e-8))
    @test isapprox(upgraded.draws, final.draws; rtol=1e-6)
    # The checkpoints taken along the way are unchanged by their continuation.
    @test svi_same_state(s1, states[37]) && svi_same_state(s3, states[P+13])
    # A finished checkpoint does no iterations and reproduces the draws.
    again = brm_svi_resume(m, full; ndraws=40)
    @test svi_same_result(again, full)
    @test brm_svi_resume(m, s1; stop_after=0, ndraws=0).diagnostics.iterations == 37
    @test sprint(show, s3) ==
        "BRMSVIOptimizerState(iteration $(P + 13) of at most 3000, polishing 13/80)"
end

@stestset "save, interrupts, the task-local stream and low-rank globals" begin
    m = brm_nlme_model(RKBRMI(svi_gauss_model(svi_gauss_data(Xoshiro(201), 10)));
        ad_backend=NLME_AD)
    controls = (; SVI_OPT..., family=LowRankGlobal(1))
    full, states = svi_reference(m; rng=Xoshiro(202), controls..., ndraws=25)
    @test full.diagnostics.converged
    # The extra mean direction has its own Adam history through both phases.
    # Stopping after a step in either phase must preserve it exactly.
    stages = full.diagnostics.stages
    for i in (stages.exploring + 1, full.diagnostics.optimizer.run.polish_start + 1)
        state = states[i]
        n = length(BRM._brm_svi_global_vector(state.run.q))
        @test length(state.run.adam.m) == length(state.run.adam.v) == n + 1
        @test svi_same_result(brm_svi_resume(m, state; ndraws=25), full)
        # A previous release stored just the parameter moments. Continuing
        # adds the missing pair on the working copy only.
        old = deepcopy(state)
        resize!(old.run.adam.m, n)
        resize!(old.run.adam.v, n)
        next = brm_svi_resume(m, old; stop_after=1, ndraws=0).diagnostics.optimizer
        @test length(next.run.adam.m) == length(next.run.adam.v) == n + 1
        @test length(old.run.adam.m) == length(old.run.adam.v) == n
    end
    # A cooperative interrupt passes the state of the window it stops at to
    # `save` before it propagates; the run continues from there.
    saved = BRMSVIOptimizerState[]
    interrupted = Treebars.with_progress(:state; description="SVI interrupt") do p
        try
            brm_svi_fit(m; rng=Xoshiro(202), controls..., checkpoint_every=30,
                    progress=p, ndraws=0) do s
                push!(saved, s)
                s.run.iteration == 30 && Treebars.request_interrupt!(p)
            end
        catch err
            err
        end
    end
    @test interrupted isa Treebars.ProgressInterrupted
    @test [s.run.iteration for s in saved] == [30, 40]
    @test svi_same_state(last(saved), states[40])
    @test svi_same_result(brm_svi_resume(m, last(saved); ndraws=25), full)
    # The default stream is the task's: a copy of it continues it.
    Random.seed!(203)
    default = brm_svi_fit(m; controls..., ndraws=25)
    Random.seed!(203)
    stopped = brm_svi_fit(m; controls..., stop_after=50, ndraws=5)
    @test svi_same_result(brm_svi_resume(m, stopped; ndraws=25), default)
end

@stestset "window fits continue with their streaming carry" begin
    initial = brm_svi_fit(svi_stream_model(svi_stream_data(Xoshiro(301), ["a", "b", "c"], 4));
        rng=Xoshiro(302), max_iterations=25, ndraws=0)
    carry = brm_svi_checkpoint(initial)
    data = svi_stream_data(Xoshiro(303), ["b", "c", "new"], 4)
    controls = (; batch_size=2, window=10, min_windows=4, patience=2,
        polish_windows=3, max_iterations=1000, stationarity=false)
    full = brm_svi_fit(carry, svi_stream_model(data); rng=Xoshiro(304), controls...,
        ndraws=20)
    @test full.diagnostics.converged
    saved = BRMSVIOptimizerState[]
    part = brm_svi_fit(s -> push!(saved, s), carry, svi_stream_model(data);
        rng=Xoshiro(304), controls..., stop_after=17, ndraws=0)
    @test [s.run.iteration for s in saved] == [10, 17]
    state = brm_svi_optimizer_checkpoint(part)
    @test svi_stream_same_factors(state.previous, carry)
    rest = brm_svi_resume(svi_stream_model(data), state; ndraws=20)
    @test svi_same_result(rest, full)
    @test svi_stream_same_factors(brm_svi_checkpoint(rest), brm_svi_checkpoint(full))
    # refused: another window's data is another target.
    other = svi_stream_data(Xoshiro(305), ["b", "c", "new"], 4)
    @test_throws "bound data" brm_svi_resume(svi_stream_model(other), state)
end

@stestset "a changed target or an inconsistent checkpoint is refused before any step" begin
    data = svi_gauss_data(Xoshiro(401), 8)
    m = brm_nlme_model(RKBRMI(svi_gauss_model(data)); ad_backend=NLME_AD)
    fit = brm_svi_fit(m; rng=Xoshiro(402), SVI_OPT..., stop_after=30, ndraws=0)
    state = brm_svi_optimizer_checkpoint(fit)
    before = brm_svi_optimizer_checkpoint(state)
    calls = Ref(0)
    tally(_) = (calls[] += 1)
    # The same model rebuilt from the same data resumes, through every input form.
    @test brm_svi_resume(svi_gauss_model(data), state; stop_after=0,
        ndraws=0).diagnostics.iterations == 30
    @test brm_svi_resume(RKBRMI(svi_gauss_model(data)), state; stop_after=0,
        ndraws=0).diagnostics.iterations == 30
    # refused: other data, another program.
    @test_throws "bound data" brm_svi_resume(tally,
        svi_gauss_model(svi_gauss_data(Xoshiro(403), 8)), state)
    @test_throws "emitted program" brm_svi_resume(tally, svi_gauss_changed_model(data), state)
    # refused: each identity part, and a factor or trace that does not fit.
    for (part, message) in ((:grouping, "groupings"), (:ownership, "each subject owns"),
            (:fixed, "fixed shared coordinates"))
        forged = BRMSVIOptimizerState(state.format,
            merge(state.identity, NamedTuple{(part,)}(("forged",))), state.previous,
            state.controls, state.run)
        @test_throws message brm_svi_resume(tally, m, forged)
    end
    short = brm_svi_optimizer_checkpoint(state)
    pop!(short.run.trace)
    @test_throws "inconsistent" brm_svi_resume(tally, m, short)
    wrong = brm_svi_optimizer_checkpoint(state)
    push!(wrong.run.q.μ, 0.0)
    @test_throws "inconsistent" brm_svi_resume(tally, m, wrong)
    @test calls[] == 0
    @test svi_same_state(state, before)
    # refused: the checkpoint fixes the controls, the stream and the start.
    @test_throws "unsupported options max_iterations" brm_svi_resume(m, state;
        max_iterations=10)
    @test_throws "unsupported options rng" brm_svi_resume(m, state; rng=Xoshiro(1))
    @test_throws "checkpoint function" brm_svi_fit(m; checkpoint_every=10)
    @test_throws ArgumentError brm_svi_fit(m; stop_after=-1)
    @test_throws "BRMI, an RKBRMI or a BRMNLMEModel" brm_svi_resume(data, state)
    # refused: the two checkpoints are different objects for different targets.
    @test_throws "holds no optimizer state" brm_svi_resume(m, brm_svi_checkpoint(fit))
    @test_throws "brm_svi_resume(model, state)" brm_svi_checkpoint(state)
end

@stestset "a generated function's identity is what it computes, not what names it" begin
    stable = BayesianRegressionModels._brm_stable_value
    transport = BayesianRegressionModels._brm_value_digest
    a, b = eval(:(x -> exp.(x) .+ 1)), eval(:(x -> exp.(x) .+ 1))
    @test typeof(a) !== typeof(b)
    @test stable(a) == stable(b)
    @test transport(a) != transport(b)
    @test stable(a) != stable(eval(:(x -> exp.(x) .+ 2)))
    # Another file and line.
    moved = include_string(Main, "\n\n\n\nx -> exp.(x) .+ 1", "another_driver.jl")
    @test stable(a) == stable(moved)
    # Captured values, whatever the local variable's name in the lowered code.
    @test stable(svi_shift_with(1.0)) == stable(svi_shift_with(1.0))
    @test stable(svi_shift_with(1.0)) != stable(svi_shift_with(2.0))
    @test stable(svi_shift_with(1.0)) != stable(svi_shift_with(1))
    # A closure type alone has no instance to query. Both methods count,
    # including the one whose body changes while the capture stays fixed.
    overloaded = :(let c = 1; f(x) = x + c; f(x, y) = x + y + c; f; end)
    changed = :(let c = 1; f(x) = x + c; f(x, y) = x - y + c; f; end)
    closure = eval(overloaded)
    @test !Base.issingletontype(typeof(closure))
    @test stable(typeof(closure)) == stable(typeof(eval(overloaded)))
    @test stable(typeof(closure)) != stable(typeof(eval(changed)))
    # Nested generated functions, keyword and optional arguments, recursion.
    for (same, other) in ((:(x -> map(y -> y + 1, x)), :(x -> map(y -> y + 2, x))),
            (:((x; s=1) -> x + s), :((x; s=2) -> x + s)),
            (:((x, s=1) -> x + s), :((x, s=2) -> x + s)),
            (:(let; f(n) = n < 2 ? n : f(n - 1); f; end),
             :(let; f(n) = n < 3 ? n : f(n - 1); f; end)))
        @test stable(eval(same)) == stable(eval(same))
        @test stable(eval(same)) != stable(eval(other))
    end
    # Held by another value, or as a type.
    @test stable(Base.Fix1(a, 1)) == stable(Base.Fix1(b, 1))
    @test stable(Base.Fix1(a, 1)) != stable(Base.Fix1(b, 2))
    @test stable(a ∘ exp) == stable(b ∘ exp)
    @test stable(Any[a, 1]) == stable(Any[b, 1])
    @test stable(typeof(a)) == stable(typeof(b))
    # A body in a module enters too, where serialization writes only its name.
    inner = Module(:SviIdentityProbe)
    @test stable(Core.eval(inner, :(x -> x + 1))) != stable(Core.eval(inner, :(x -> x + 2)))
    # Imported bindings resolve to their defining module, so identical anonymous
    # callables defined in Main and in separate modules (such as test/run.jl's
    # per-file wrapper) share one identity, including qualified module calls,
    # while shadowed definitions and aliased imports stay distinct.
    driver_a, driver_b = Module(:SviDriverA), Module(:SviDriverB)
    @test stable(a) == stable(Core.eval(driver_a, :(x -> exp.(x) .+ 1)))
    @test stable(Core.eval(driver_a, :(x -> exp.(x) .+ 1))) ==
        stable(Core.eval(driver_b, :(x -> exp.(x) .+ 1)))
    @test stable(eval(:(x -> Base.exp.(x) .+ 1))) ==
        stable(Core.eval(driver_a, :(x -> Base.exp.(x) .+ 1)))
    @test stable(eval(:(x -> Base.Math.exp.(x) .+ 1))) ==
        stable(Core.eval(driver_a, :(x -> Base.Math.exp.(x) .+ 1)))
    # On Julia 1.11, resolving an import while comparing the first function
    # can change how Julia lowers the next one. Include jumps to a read,
    # a backward jump and an exception handler so the targets must move too.
    for expr in (:(x -> exp.(x) .+ 1), :(x -> Base.Math.exp.(x) .+ 1),
            :(x -> x < 0 ? sin(x) : exp(x)),
            :(x -> begin while x > 0; x -= 1; end; x; end),
            :(x -> try exp(x) catch; sin(x) end))
        driver = Module(:SviLookupOrder)
        first_def, second_def = Core.eval(driver, expr), Core.eval(driver, expr)
        identity_before = stable(first_def)
        @test identity_before == stable(second_def)
        @test identity_before == stable(Core.eval(driver, expr))
    end
    resolved = Module(:SviResolved)
    getglobal(resolved, :exp)
    @test stable(a) == stable(Core.eval(resolved, :(x -> exp.(x) .+ 1)))
    @test stable(a) != stable(Core.eval(resolved, :(x -> exp.(x) .+ 2)))
    shared_holder = Module(:SviSharedHolder)
    Core.eval(shared_holder, :(module Shared; export helper; helper(x) = x + 1; end))
    Core.eval(shared_holder, :(module UserA; using ..Shared; f = x -> helper(x); end))
    Core.eval(shared_holder, :(module UserB; using ..Shared; f = x -> helper(x); end))
    @test stable(shared_holder.UserA.f) == stable(shared_holder.UserB.f)
    shadow = Module(:SviShadow)
    Core.eval(shadow, :(exp(x) = 2x))
    @test stable(a) != stable(Core.eval(shadow, :(x -> exp.(x) .+ 1)))
    alias_shadow = Module(:SviAliasShadow)
    Core.eval(alias_shadow, :(import Base: sin as cos))
    @test stable(Core.eval(alias_shadow, :(x -> cos(x)))) != stable(eval(:(x -> cos(x))))
    alias_a, alias_b = Module(:SviAliasA), Module(:SviAliasB)
    Core.eval(alias_a, :(import Base: sin as my_fn))
    Core.eval(alias_b, :(import Base: cos as my_fn))
    @test stable(Core.eval(alias_a, :(x -> my_fn(x)))) !=
        stable(Core.eval(alias_b, :(x -> my_fn(x))))
    # Everything without a generated function stays itself, so its bytes do too.
    for value in (sin, Float64, [1.0, 2.0], [[1.0], [2.0]], (; a=1), "s", :s,
            Base.Fix1(sin, 1), sum ∘ abs, Any[sin, Int])
        @test stable(value) === value
    end
end

@stestset "an anonymous callable resumes in another driver; a different one is named" begin
    B = BayesianRegressionModels
    data = svi_gauss_data(Xoshiro(801), 8)
    tag = "brm-svi-v1"
    rk = RKBRMI(svi_callable_model(data))
    # A rebuilt model holds an equal function under another generated name.
    # `svi_shift_slot` keeps the source text too, which the streaming id reads.
    global svi_shift_slot = eval(:(eta -> eta .+ 0.1))
    slot_a = RKBRMI(svi_callable_model(data, :svi_shift_slot))
    a_identity = B._brm_rk_binding_identity(slot_a, tag)
    a_source = B._brm_svi_source_id(slot_a)
    global svi_shift_slot = eval(:(eta -> eta .+ 0.1))
    slot_b = RKBRMI(svi_callable_model(data, :svi_shift_slot))
    @test B._brm_rk_binding_identity(slot_a, tag; stable=false) !=
        B._brm_rk_binding_identity(slot_b, tag; stable=false)
    @test a_identity == B._brm_rk_binding_identity(slot_b, tag)
    @test a_source == B._brm_svi_source_id(slot_b)
    @test a_identity == B._brm_rk_binding_identity(rk, tag)
    # The same model evaluated in another module (as `test/run.jl` wraps a file)
    # keeps the same binding identity, parts and streaming source id.
    other_mod = Module(:SviDriverResume)
    setglobal!(other_mod, :include, path -> Base.include(other_mod, path))
    setglobal!(other_mod, :eval, x -> Core.eval(other_mod, x))
    Base.include(other_mod, joinpath(@__DIR__, "nlme_svi_fixture.jl"))
    Core.eval(other_mod, :(const svi_shift = eta -> eta .+ 0.1))
    other_rk = Base.invokelatest(getglobal(other_mod, :RKBRMI),
        Base.invokelatest(getglobal(other_mod, :svi_callable_model), data))
    @test a_identity == B._brm_rk_binding_identity(other_rk, tag)
    @test B._brm_svi_source_id(rk) == B._brm_svi_source_id(other_rk)
    @test B._brm_svi_check_binding(other_rk, (; binding_parts=B._brm_rk_binding_parts(rk))) === nothing
    # A model with no generated function reads as it always did, but for its equal
    # arrays: with one row per subject, the subject column and its levels are two.
    # Its old checkpoints keep naming it.
    plain = RKBRMI(svi_gauss_model(data))
    old_identity = B._brm_rk_binding_identity(plain, tag; stable=false)
    @test B._brm_rk_binding_identity(plain, tag; by_value=false) == old_identity
    @test B._brm_rk_is_binding(plain, tag, old_identity)
    @test !B._brm_rk_is_binding(slot_a, tag, old_identity)

    controls = (; rng=Xoshiro(802), SVI_OPT..., ndraws=0)
    start = brm_svi_fit(rk; controls..., stop_after=10)
    full = brm_svi_fit(rk; controls..., rng=Xoshiro(802), stop_after=12)
    state = brm_svi_optimizer_checkpoint(start)
    resumed = brm_svi_resume(slot_b, state; stop_after=2, ndraws=0)
    @test svi_same_state(brm_svi_optimizer_checkpoint(resumed), brm_svi_optimizer_checkpoint(full))

    # Refused by name: another body, another captured value, other data.
    calls = Ref(0)
    tally(_) = (calls[] += 1)
    @test_throws "its callables (brm_value_function)" brm_svi_resume(tally,
        svi_callable_model(data, :svi_shift_other), state)
    captured = brm_svi_optimizer_checkpoint(brm_svi_fit(
        svi_callable_model(data, :svi_shift_captured); rng=Xoshiro(803), SVI_OPT...,
        stop_after=1, ndraws=0))
    @test_throws "its callables (brm_value_function)" brm_svi_resume(tally,
        svi_callable_model(data, :svi_shift_captured_other), captured)
    shifted = merge(data, (; x=[x .+ 1.0 for x in data.x]))
    refusal = try
        brm_svi_resume(tally, svi_callable_model(shifted), state)
        nothing
    catch error
        sprint(showerror, error)
    end
    @test occursin("bound data or frozen preprocessing", refusal)
    @test occursin("x", refusal) && !occursin("callables", refusal)
    @test calls[] == 0

    # Refused before preparation: an option preparation would refuse is not reached.
    @test_throws "no_such_group" brm_svi_fit(RKBRMI(svi_callable_model(data));
        subject_group=:no_such_group, stop_after=1, ndraws=0)
    @test_throws "its callables" brm_svi_resume(
        svi_callable_model(data, :svi_shift_other), state; subject_group=:no_such_group)

    # A checkpoint from before `binding_parts`: its old digest, or nothing to name.
    function legacy(binding)
        identity = Base.structdiff(state.identity, NamedTuple{(:binding_parts,)})
        BRMSVIOptimizerState(state.format, merge(identity, (; binding)), state.previous,
            state.controls, state.run)
    end
    old = legacy(B._brm_rk_binding_identity(rk, tag; stable=false))
    continued = brm_svi_resume(rk, old; stop_after=2, ndraws=0)
    @test continued.diagnostics.iterations == 12
    @test hasproperty(brm_svi_optimizer_checkpoint(continued).identity, :binding_parts)
    @test_throws "emitted program, its callables" brm_svi_resume(rk, legacy("forged"))

    # A fresh process, with another generated name, line and object numbers.
    script = joinpath(@__DIR__, "nlme_svi_optimizer_process.jl")
    julia = `$(Base.julia_cmd()) --project=$(dirname(Base.active_project())) $script`
    mktempdir() do dir
        input, output = joinpath(dir, "input.jls"), joinpath(dir, "output.jls")
        serialize(input, (; mode=:callable, data, state, stop_after=2))
        run(`$julia $input $output`)
        fresh = deserialize(output)
        @test fresh.callable != nameof(typeof(svi_shift))
        # Positive control: the digest of the generated name refuses this process.
        @test fresh.old_binding != B._brm_rk_binding_identity(rk, tag; stable=false)
        @test svi_same_state(fresh.state, brm_svi_optimizer_checkpoint(full))
    end
end

# Through 0.3.166 a model read its caller's rows, so subjects given one grid had one
# array for their rows of `x`, and the checkpoint's digest of `x` says so. A model
# now holds a copy of each row. Oracle: that digest, written out here.
@stestset "a checkpoint of rows that were one array continues" begin
    B = BayesianRegressionModels
    data = svi_gauss_data(Xoshiro(804), 8)
    grid = first(data.x)
    data = merge(data, (; x=fill(grid, length(data.x))))
    digest(x) = bytes2hex(B.sha256(sprint(serialize, x)))
    rk = RKBRMI(svi_gauss_model(data))
    controls = (; rng=Xoshiro(805), SVI_OPT..., ndraws=0)
    state = brm_svi_optimizer_checkpoint(brm_svi_fit(rk; controls..., stop_after=3))
    full = brm_svi_optimizer_checkpoint(brm_svi_fit(rk; controls..., rng=Xoshiro(805), stop_after=5))
    # `state` as that version stored it, its `x` digested as `x`.
    function stored(x)
        parts = Base.structdiff(state.identity.binding_parts, NamedTuple{(:data_as_one,)})
        entries = Pair{Symbol,String}[name => (name === :x ? digest(x) : saved) for (name, saved) in parts.data]
        BRMSVIOptimizerState(state.format, merge(state.identity,
            (; binding_parts=merge(parts, (; data=entries)))), state.previous, state.controls, state.run)
    end
    rows = rk_bound_data(rk).x
    @test rows == data.x && allunique(objectid.(rows))
    # The version that wrote it saw one array, today's model several.
    @test digest(convert(typeof(rows), data.x)) != digest(rows)
    for x in (convert(typeof(rows), data.x), rows)
        resumed = brm_svi_resume(rk, stored(x); stop_after=2, ndraws=0)
        @test svi_same_state(brm_svi_optimizer_checkpoint(resumed), full)
    end
    # Other values are still refused, equal rows or not.
    other = convert(typeof(rows), fill(grid .+ 1, length(rows)))
    @test_throws "frozen preprocessing (x)" brm_svi_resume(rk, stored(other); stop_after=2, ndraws=0)
end

# `a`'s law reads the regions' effects, so the `@brm` entry lowers it
# non-centered; `b`'s reads none, so it stays centred (a shared latent).
svi_mi_data(rng; regions=6, rows=8) = let n = regions * rows
    region = repeat(1:regions, inner=rows)
    a = Vector{Union{Missing,Float64}}(randn(rng, n))
    b = Vector{Union{Missing,Float64}}(exp.(0.5 .+ 0.3 .* randn(rng, n)))
    y = coalesce.(a, 0.0) .+ log.(coalesce.(b, 1.6)) .+ 0.3 .* randn(rng, n)
    a[rand(rng, n) .< 0.25] .= missing
    b[rand(rng, n) .< 0.25] .= missing
    (; region, a, b, y)
end
svi_mi_model(d) = @brm d begin
    sigma ~ Exponential(1)
    mu_a ~ 1 + (1 | region)
    mi(a) .~ Normal.(mu_a, 1.0)
    eta ~ 1 + a + (1 | region)
    y .~ Normal.(eta, sigma)
end
svi_mi_two_model(d) = @brm d begin
    sigma ~ Exponential(1)
    mu_a ~ 1 + (1 | region)
    mi(a) .~ Normal.(mu_a, 1.0)
    mi(b) .~ LogNormal.(0.5, 0.3)
    lb = log.(b)
    eta ~ 1 + a + lb + (1 | region)
    y .~ Normal.(eta, sigma)
end

@stestset "a @brm model resumes with its checkpoint's completion parametrization" begin
    B = BayesianRegressionModels
    data = svi_mi_data(Xoshiro(901))
    one = (; data.region, data.a, data.y)
    controls = (; rng=Xoshiro(902), SVI_OPT..., ndraws=0)
    start = brm_svi_fit(svi_mi_model(one); controls..., stop_after=10)
    state = brm_svi_optimizer_checkpoint(start)
    @test state.identity.completions === :noncentered
    full = brm_svi_fit(svi_mi_model(one); controls..., rng=Xoshiro(902), stop_after=12)
    resumed = brm_svi_resume(svi_mi_model(one), state; stop_after=2, ndraws=0)
    @test svi_same_state(brm_svi_optimizer_checkpoint(resumed), brm_svi_optimizer_checkpoint(full))

    # The comparison reads no grouping option: another model is named even
    # when a grouping option is wrong too; preparation then checks the groupings.
    calls = Ref(0)
    tally(_) = (calls[] += 1)
    shifted = merge(one, (; y=one.y .+ 1.0))
    @test_throws "bound data or frozen preprocessing" brm_svi_resume(tally,
        svi_mi_model(shifted), state; subject_group=:no_such_group)
    @test_throws "subject_group `no_such_group` is not `region`" brm_svi_resume(tally,
        svi_mi_model(one), state; subject_group=:no_such_group)
    # A source the checkpoint non-centred that the model does not sample.
    forged = BRMSVIOptimizerState(state.format, merge(state.identity, (; completions=(:a, :c))),
        state.previous, state.controls, state.run)
    @test_throws "samples the missing entries of `c`, this one does not" brm_svi_resume(tally,
        svi_mi_model(one), forged)
    @test calls[] == 0

    # A partial parametrization (only `a` of two completions) lowers to the
    # program the `@brm` entry chooses, without reading the groupings.
    two = svi_mi_two_model(data)
    entry = B._brm_nlme_lowered(two; subject_group=:region)
    @test B._rk_completion_mode(entry.plan) == (:a,)
    @test B._brm_rk_binding_parts(B._brm_svi_checkpoint_lowered(two, (:a,))) ==
        B._brm_rk_binding_parts(entry)

    # A checkpoint without the parametrization is lowered from the options, as
    # before: the same model resumes, and the grouping is read before the comparison.
    old = BRMSVIOptimizerState(state.format,
        Base.structdiff(state.identity, NamedTuple{(:completions,)}), state.previous,
        state.controls, state.run)
    continued = brm_svi_resume(svi_mi_model(one), old; stop_after=2, ndraws=0)
    @test svi_same_state(brm_svi_optimizer_checkpoint(continued), brm_svi_optimizer_checkpoint(full))
    @test_throws "subject_group `no_such_group` is not `region`" brm_svi_resume(tally,
        svi_mi_model(shifted), old; subject_group=:no_such_group)
    @test calls[] == 0
end

@stestset "a window and a slice bring their own missing entries" begin
    data = svi_mi_data(Xoshiro(911); regions=8)
    regions_of(regions) = let keep = in(regions).(data.region)
        (; region=data.region[keep], a=data.a[keep], y=data.y[keep])
    end
    early, late = regions_of(1:4), regions_of(5:8)
    missing_rows(d) = findall(ismissing, d.a)
    @test missing_rows(early) != missing_rows(late)
    few = (; SVI_OPT..., stop_after=3, ndraws=0)
    state = brm_svi_checkpoint(brm_svi_fit(svi_mi_model(early); rng=Xoshiro(912), few...))
    # A checkpoint of an earlier BRM does not record the rows with missing entries.
    older = deepcopy(state)
    delete!(older.preprocessing.fits, (:missing_rows, :a))
    prepared = RKBRMI(svi_mi_model(late), state.preprocessing; resample_groups=(:region,))
    for (from, window) in ((state, svi_mi_model(late)), (older, svi_mi_model(late)),
            (state, prepared))
        next = brm_svi_checkpoint(brm_svi_fit(from, window; rng=Xoshiro(913), few...))
        @test Set(keys(next.units)) == Set(1:8)
        for region in 1:4
            @test next.units[region].M == state.units[region].M
        end
        for region in 5:8
            entries = [key.level for key in next.units[region].keys
                if get(key, :coefficient, nothing) === :missing]
            # An entry is named by its unit and its place among the unit's rows.
            @test sort(entries) == [(; unit=region, row)
                for row in findall(ismissing, late.a[late.region .== region])]
        end
    end
    # A slice of the units, bound with the full model's preprocessing.
    full = brm_fitted_state(RKBRMI(svi_mi_model(regions_of(1:8)); completions=[:a]))
    for (slice, regions) in ((early, 1:4), (late, 5:8))
        rk = RKBRMI(svi_mi_model(slice), full; resample_groups=(:region,))
        fitted = brm_svi_checkpoint(brm_svi_fit(rk; rng=Xoshiro(914), few...))
        @test Set(keys(fitted.units)) == Set(regions)
        @test fitted.preprocessing.fits[(:missing_rows, :a)].rows == missing_rows(slice)
    end
end

@stestset "fixed shared values are part of the target" begin
    data = svi_spacetime_data(Xoshiro(501))
    rk = RKBRMI(svi_spacetime_model(
        :(hsgp(day; k=4, by=probe, cor=multigroup((probe_x, probe_y); k=3))))(data))
    point = first(BRM._brm_nlme_prior_median_point(brm_nlme_model(rk; ad_backend=NLME_AD)))
    fit = brm_svi_fit(rk; shared_point=point, rng=Xoshiro(502), batch_size=2,
        stop_after=3, ndraws=0)
    state = brm_svi_optimizer_checkpoint(fit)
    @test brm_svi_resume(rk, state; shared_point=point, stop_after=2,
        ndraws=0).diagnostics.iterations == 5
    moved = copy(point)
    shared = findall(==(:shared_latent), fit.diagnostics.model.view.role)
    @test !isempty(shared)
    moved[shared] .+= 0.1
    @test_throws "fixed shared coordinates" brm_svi_resume(rk, state; shared_point=moved)
end

@stestset "checkpoints hold no data and grow only by the ELBO trace" begin
    m = brm_nlme_model(RKBRMI(svi_gauss_model(svi_gauss_data(Xoshiro(601), 12)));
        ad_backend=NLME_AD)
    _, states = svi_reference(m; rng=Xoshiro(602), SVI_OPT..., ndraws=0)
    P = last(states).run.polish_start
    a, b = states[40], states[80]
    @test b.run.polish_start == 0
    @test svi_bytes(b) - svi_bytes(a) <= 8 * 40 + 16 * 2 + 32
    # Polishing adds one copy of the factors: the running average.
    c, d = states[P-1], states[P+1]
    @test svi_bytes(d) - svi_bytes(c) <= svi_bytes(c.run.q) + 8 * 2 + 16 + 64
    # Four times the observations per subject: the same checkpoint size.
    sizes = map((5, 20)) do nobs
        data = svi_gauss_data(Xoshiro(603), 12; nobs)
        fit = brm_svi_fit(svi_gauss_model(data); rng=Xoshiro(604), SVI_OPT...,
            stop_after=10, ndraws=0)
        svi_bytes(brm_svi_optimizer_checkpoint(fit))
    end
    @test sizes[1] == sizes[2]
end

@stestset "fresh processes continue after an abrupt termination mid-write" begin
    data = svi_gauss_data(Xoshiro(701), 10)
    controls = (; SVI_OPT..., family=LowRankGlobal(1))
    m = brm_nlme_model(RKBRMI(svi_gauss_model(data)); ad_backend=NLME_AD)
    full, states = svi_reference(m; rng=Xoshiro(702), controls..., ndraws=30)
    P = full.diagnostics.optimizer.run.polish_start
    @test full.diagnostics.converged && P % 20 == 0
    start = brm_svi_fit(svi_gauss_model(data); rng=Xoshiro(702), controls...,
        stop_after=37, ndraws=0)
    script = joinpath(@__DIR__, "nlme_svi_optimizer_process.jl")
    julia = `$(Base.julia_cmd()) --project=$(dirname(Base.active_project())) $script`
    mktempdir() do dir
        path = joinpath(dir, "svi.jls")
        input, output = joinpath(dir, "input.jls"), joinpath(dir, "output.jls")
        # Exploring from iteration 37, saving every 10, killed while writing
        # the checkpoint of iteration P + 20: the file holds iteration P + 10.
        serialize(input, (; mode=:until_killed, data,
            state=brm_svi_optimizer_checkpoint(start), every=10, kill_at=P + 20, path))
        killed = run(ignorestatus(`$julia $input $output`))
        @test killed.exitcode == 9
        @test any(startswith(".replace_file_"), readdir(dir))   # killed while writing
        committed = deserialize(path)
        @test committed.run.iteration == P + 10 && committed.run.polish_start == P
        @test svi_same_state(committed, states[P+10])
        serialize(input, (; mode=:finish, data, path, ndraws=30))
        run(`$julia $input $output`)
        resumed = deserialize(output)
        d = full.diagnostics
        @test resumed.draws == full.draws
        @test svi_same_q(resumed.q, d.q)
        @test resumed.elbo == d.elbo && resumed.elbo_windows == d.elbo_windows
        @test resumed.iterations == d.iterations && resumed.converged
        @test resumed.unit_gradient_calls == d.unit_gradient_calls
        @test svi_same_state(resumed.state, brm_svi_optimizer_checkpoint(full))
    end
end
