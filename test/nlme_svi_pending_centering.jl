# Learned centering that a streaming checkpoint saved before its activation: which
# controls still wait, and when a later window switches them on. First order only.
#
# RUN: julia --project=test test/nlme_svi_pending_centering.jl
include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "nlme_fixtures.jl"))
include(joinpath(@__DIR__, "nlme_svi_fixture.jl"))
include(joinpath(@__DIR__, "nlme_svi_streaming_fixture.jl"))
include(joinpath(@__DIR__, "nlme_svi_owned_fixture.jl"))
using Test, LinearAlgebra, Random
const SVIB = BayesianRegressionModels

const PENDING_FIT = (; batch_size=2, window=20, patience=3, min_windows=5, ndraws=0)
const PENDING_START = SVIB._brm_svi_control_logit(0.5)
pending_data(labels, seed) = svi_stream_data(Xoshiro(seed), labels, 8)
pending_window(state, labels, seed; kwargs...) = brm_svi_fit(state,
    svi_stream_model(pending_data(labels, seed)); PENDING_FIT..., max_iterations=600,
    rng=Xoshiro(seed + 1), kwargs...)
activation(fit) = fit.diagnostics.centering.activation_window
# Each unit's own logits, exact: rounding shows a learned control near 0 as 0.
logits(fit) = Dict(label => fit.diagnostics.q.centering.x[i]
    for (i, label) in enumerate(fit.diagnostics.model.view.levels))
same_record(a, b) = all(n -> isequal(getproperty(a, n), getproperty(b, n)), (:centering, :M, :Λ, :U))

@stestset "only whole blocks and vectors at their packed endpoint wait" begin
    none = Tuple{Int,Float64}[]
    block(cells) = SVIB._BRMSVICenteringBlock(1, collect(cells), cells, [none for _ in cells])
    unit = SVIB._BRMSVICenteringInstance[block(1:2), block(3:3),
        SVIB._BRMSVICenteringVector(1, 2, [4, 5], [1, 2], 4:5)]
    kinds = NamedTuple[(; kind=:ranef), (; kind=:ranef), (; kind=:hsgp), (; kind=:vector),
        (; kind=:vector), (; kind=:gmrf, position=6)]
    plan_at(start) = SVIB._BRMSVICenteringPlan(start, 0.05, false, (), NamedTuple[], [unit, unit],
        [6, 6], [kinds, kinds], NamedTuple[], Dict{Int,NTuple{3,Int}}(),
        Dict{Int,Tuple{Int,Int}}(), SVIB._BRMSVICenteringBlock[], nothing, nothing, Float64[])
    plan = plan_at(0.5)
    waits(x) = SVIB._brm_svi_pending_cells(plan, 1, x)
    hsgp = SVIB._brm_svi_control_logit(0.1)
    # A block waits at c = 0 and a vector at c = 1. The HSGP weight has learned from
    # the start, and the unlearned field state (cell 6, of no block) is fixed at Inf.
    saved = [-Inf, -Inf, hsgp, Inf, Inf, Inf]
    @test waits(saved) == [true, true, false, true, true, false]
    @test waits([0.3, -0.2, hsgp, Inf, Inf, Inf]) == [false, false, false, true, true, false]
    @test !any(waits([0.3, -0.2, -Inf, 0.1, 0.4, Inf]))
    # Learned logits so far out that their control rounds to 0 or 1 have learned.
    for far in (40.0, 800.0)
        @test SVIB._brm_svi_control(far) == 1
        @test !any(waits([-far, -far, hsgp, far, far, Inf]))
    end
    # The other end is no waiting frame.
    @test !any(waits([Inf, Inf, hsgp, -Inf, -Inf, Inf]))
    @test_throws "only 1 of the 2" waits([-Inf, 0.3, hsgp, Inf, Inf, Inf])
    @test_throws "only 1 of the 2" waits([-Inf, -Inf, hsgp, Inf, 40.0, Inf])

    # The first unit returns waiting and the second is new: it starts learning.
    controls(carried) = SVIB._brm_svi_centering_controls(plan; carried)
    mixed = controls([saved, nothing])
    @test mixed.active == [-1]
    @test isequal(mixed.x[1], saved)
    @test mixed.x[2] ≈ [0, 0, hsgp, 0, 0, 0] atol = 1e-12
    @test controls([[0.3, -0.2, hsgp, 0.1, 0.4, Inf], nothing]).active == [0]
    @test controls([nothing, nothing]).active == [0]
    partial = [-Inf, 0.3, hsgp, Inf, Inf, Inf]
    @test_throws "only 1 of the 2" controls([partial, nothing])
    # A partly waiting unit is refused also after one that waits as a whole.
    @test_throws "only 1 of the 2" controls([saved, partial])
    # A coordinate without a saved control (`NaN`) starts learning; it does not wait.
    unsaved = controls([[NaN, NaN, hsgp, 0.1, 0.4, Inf], nothing])
    @test unsaved.active == [0]
    @test unsaved.x[1] ≈ [0, 0, hsgp, 0.1, 0.4, Inf] atol = 1e-12
    beside = controls([[NaN, NaN, hsgp, Inf, Inf, Inf], nothing])
    @test beside.active == [-1]
    @test beside.x[1] ≈ [0, 0, hsgp, Inf, Inf, Inf] atol = 1e-12
    @test SVIB._brm_svi_centering_controls(plan; defer=true).active == [-1]

    # A start that rounds to 0 or 1 would read as waiting, so the stored value counts.
    for start in (big"1e-500", 1 - big"1e-30")
        @test_throws "start must lie strictly between 0 and 1 as a Float64" LearnedCentering(; start)
    end
    for step in (big"1e-500", big"1e500")
        @test_throws "step must be finite and positive as a Float64" LearnedCentering(; step)
    end
    for start in (nextfloat(0.0), prevfloat(1.0))
        fresh = SVIB._brm_svi_centering_controls(plan_at(LearnedCentering(; start).start))
        @test fresh.active == [0]
        @test all(x -> all(isfinite, x[1:5]), fresh.x)
    end
end

# Two units over fixed vector laws: cells 1:2 can wait, and cell 3 is tagged as an HSGP
# weight, which never does. Structured factors, so that each unit has its own Adam too.
@stestset "the switch restarts only the Adams of a unit that waited" begin
    unit() = SVIB._BRMSVICenteringInstance[SVIB._BRMSVICenteringVector(1, 2, [1, 2], [1, 2], 1:2),
        SVIB._BRMSVICenteringVector(1, 2, [3], [3], 3:3)]
    kinds() = NamedTuple[(; kind=:vector), (; kind=:vector), (; kind=:hsgp)]
    laws = (; mean=[2.0, -1.0, 0.5], scale=[4.0, 0.25, 3.0])
    plan = SVIB._BRMSVICenteringPlan(0.5, 0.05, false, (:mean, :scale), NamedTuple[],
        [unit(), unit()], [3, 3], [kinds(), kinds()], NamedTuple[], Dict{Int,NTuple{3,Int}}(),
        Dict{Int,Tuple{Int,Int}}(), SVIB._BRMSVICenteringBlock[], _ -> laws, nothing, zeros(1))
    t = (; centering=plan, units=[1:3, 4:6], globals=[1])
    factors = [SVIB._BRMSVILowRankUnit([0.1, -0.2, 0.3], reshape([0.5, 0.4, -0.3], 3, 1)) for _ in 1:2]
    adam(n) = (opt = SVIB._BRMSVIAdam(n, 0.05); opt.t = 4; opt.m .= 0.1; opt.v .= 0.2; opt)
    # A unit's precision and root share one factor, as in a fit.
    function start(x)
        own = deepcopy(factors)
        (; μ=[0.0], M=[fill(0.7, 3) for _ in 1:2], Λ=SVIB._BRMSVIUnitPrecision.(own),
            U=SVIB._BRMSVIUnitRoot.(own), unit_opt=[adam(9), adam(9)],
            centering=merge(SVIB._brm_svi_centering_controls(plan; carried=x),
                (; opt=[adam(3), adam(3)])))
    end
    q = start([[Inf, Inf, -1.3], [0.4, -40.0, 0.2]])
    was = deepcopy(q)
    SVIB._brm_svi_activate_centering!(q, t, 7)
    @test q.centering.active == [7]
    # The HSGP weight keeps its control and frame; its Adam restarts with its unit's.
    @test q.centering.x[1] ≈ [0, 0, -1.3] atol = 1e-12
    @test q.centering.opt[1].t == q.unit_opt[1].t == 0
    @test all(iszero, q.centering.opt[1].m) && all(iszero, q.unit_opt[1].m)
    C = [4.0^-0.5, 0.25^-0.5]
    @test q.M[1] ≈ [C .* 0.7 .+ (0.5 .- C) .* laws.mean[1:2]; 0.7]
    @test q.Λ[1].factor.ρ ≈ factors[1].ρ .+ [log.(C); 0]
    @test q.Λ[1].factor.Β ≈ factors[1].Β .* [C; 1]
    @test all(i -> q.U[i].factor === q.Λ[i].factor, 1:2)
    # The unit that had learned keeps its factor, controls and both Adams.
    @test q.M[2] == was.M[2] && q.centering.x[2] == was.centering.x[2]
    @test q.Λ[2].factor.ρ == factors[2].ρ && q.Λ[2].factor.Β == factors[2].Β
    @test svi_same_adam(q.centering.opt[2], was.centering.opt[2])
    @test svi_same_adam(q.unit_opt[2], was.unit_opt[2])
    # A partly waiting unit stops the switch before the unit ahead of it moves.
    bad = start([[Inf, Inf, -1.3], [0.4, -40.0, 0.2]])
    bad.centering.x[2][1] = Inf
    kept = deepcopy(bad)
    @test_throws "only 1 of the 2" SVIB._brm_svi_activate_centering!(bad, t, 7)
    @test bad.M == kept.M && bad.centering.x == kept.centering.x && bad.centering.active == [-1]
    @test all(i -> svi_same_adam(bad.centering.opt[i], kept.centering.opt[i]), 1:2)
    @test bad.Λ[1].factor.ρ == factors[1].ρ
end

@stestset "a returning unit that still waited is centred by its next window" begin
    first_model = svi_stream_model(pending_data(["a", "b", "c"], 31))
    short = brm_svi_fit(first_model; PENDING_FIT..., max_iterations=60, rng=Xoshiro(1))
    @test activation(short) === nothing
    state = brm_svi_checkpoint(short)
    @test all(u -> u.centering == [-Inf], values(state.units))

    # No iteration changes nothing: the units still wait, and a new one is at its start.
    zero = pending_window(state, ["a", "b", "d"], 33; max_iterations=0)
    @test activation(zero) === nothing
    kept = brm_svi_checkpoint(zero)
    @test all(label -> same_record(kept.units[label], state.units[label]), ("a", "b", "c"))
    @test logits(zero)["d"] ≈ [PENDING_START] atol = 1e-12

    whole = pending_window(state, ["a", "b", "d"], 33)
    w = activation(whole)
    @test w isa Int && w >= PENDING_FIT.min_windows
    @test all(x -> all(isfinite, x), values(logits(whole)))
    @test all(isfinite, whole.diagnostics.elbo)
    # An absent unit keeps its record and goes on waiting.
    @test same_record(brm_svi_checkpoint(whole).units["c"], state.units["c"])

    # Before the switch the new unit learns and the returning ones do not.
    before = pending_window(state, ["a", "b", "d"], 33; stop_after=(w - 1) * 20)
    @test activation(before) === nothing
    @test logits(before)["a"] == logits(before)["b"] == [-Inf]
    @test isfinite(only(logits(before)["d"])) && abs(only(logits(before)["d"])) > 1e-3
    # The window's last iteration switches them on at the start value; then they learn.
    at = pending_window(state, ["a", "b", "d"], 33; stop_after=w * 20)
    @test activation(at) == w
    @test logits(at)["a"] == logits(at)["b"] == [PENDING_START]
    @test all(label -> abs(only(logits(whole)[label]) - PENDING_START) > 1e-3, ("a", "b"))

    # The same window resumes bit for bit across the switch and after it.
    window_model = svi_stream_model(pending_data(["a", "b", "d"], 33))
    for part in (before, at)
        resumed = brm_svi_resume(window_model, brm_svi_optimizer_checkpoint(part); ndraws=0)
        @test activation(resumed) == w
        @test svi_same_q(resumed.diagnostics.q, whole.diagnostics.q)
        @test resumed.diagnostics.elbo == whole.diagnostics.elbo
    end
    # An interrupted window of an earlier BRM, which never switched, keeps its schedule.
    old = brm_svi_optimizer_checkpoint(before)
    old.run.q.centering.active .= 0
    unswitched = brm_svi_resume(window_model, old; ndraws=0)
    @test activation(unswitched) == 0
    @test logits(unswitched)["a"] == logits(unswitched)["b"] == [-Inf]

    # c returns after a window without it, beside the learned b and the new e.
    second = brm_svi_checkpoint(whole)
    third = pending_window(second, ["c", "b", "e"], 35)
    @test activation(third) isa Int && activation(third) > 0
    @test all(x -> all(isfinite, x), values(logits(third)))
    early = pending_window(second, ["c", "b", "e"], 35; stop_after=40)
    @test activation(early) === nothing && logits(early)["c"] == [-Inf]
    @test only(logits(early)["b"]) != only(second.units["b"].centering)
    @test isfinite(only(logits(early)["b"]))

    # Units that already learned have nothing to wait for.
    @test activation(pending_window(second, ["a", "b", "d"], 37; max_iterations=20)) == 0

    # The switch itself, on that mixed window: q's density over the packed draws and
    # the carried prior stay, and only the waiting unit changes.
    m = brm_nlme_model(RKBRMI(svi_stream_model(pending_data(["c", "b", "e"], 35)));
        ad_backend=NLME_AD)
    t, q = SVIB._brm_svi_initialize(SVIB._brm_svi_target(m), second, second.q.family;
        start=nothing, inits=nothing, global_scale=0.1, unit_scale=1.0)
    t, q = SVIB._brm_svi_with_centering(t, q, SVIB._brm_svi_saved_centering(second.layout.centering))
    term(q, i, u) = first(SVIB._brm_svi_centered_unit_term!(zeros(length(q.μ)),
        zeros(length(u)), t.centering, SVIB._brm_svi_centering_frame(t.centering, t, q.μ),
        t, q, i, q.μ, u, t.plan, first(t.work)))
    place = Dict(label => i for (i, label) in enumerate(SVIB._brm_svi_unit_levels(t)))
    foreach(opt -> (opt.t = 5; opt.m .= 0.1; opt.v .= 0.2), q.centering.opt)
    was, controls = deepcopy(q), deepcopy(t.prior.controls)
    y = q.M[place["c"]] .+ 0.3
    packed = term(q, place["c"], y)
    SVIB._brm_svi_activate_centering!(q, t, 9)
    @test q.centering.active == [9]
    for label in ("b", "e")
        i = place[label]
        @test (q.M[i], q.Λ[i], q.U[i], q.centering.x[i]) == (was.M[i], was.Λ[i], was.U[i], was.centering.x[i])
        @test svi_same_adam(q.centering.opt[i], was.centering.opt[i])
    end
    i = place["c"]
    C, b = let map = only(SVIB._brm_svi_centering_maps(t, q)[i])
        only(map.C), only(map.b)
    end
    @test abs(C - 1) > 1e-3
    @test q.centering.x[i] == [PENDING_START] && q.centering.opt[i].t == 0
    @test q.M[i] ≈ C .* was.M[i] .+ b
    @test q.Λ[i] ≈ was.Λ[i] ./ C^2
    @test isequal(t.prior.controls, controls) && t.prior.controls[i] == [-Inf]
    @test term(q, i, C .* y .+ b) + log(C) ≈ packed rtol = 1e-10
end

@stestset "waiting units return after a window without any of them" begin
    short = brm_svi_fit(svi_stream_model(pending_data(["a", "b", "c"], 31)); PENDING_FIT...,
        max_iterations=60, rng=Xoshiro(1))
    gap = pending_window(brm_svi_checkpoint(short), ["d", "e", "f"], 37; max_iterations=60)
    # None of this window's units waits, so it learns from its first iteration.
    @test activation(gap) == 0
    state = brm_svi_checkpoint(gap)
    @test all(label -> state.units[label].centering == [-Inf], ("a", "b", "c"))
    # Two windows too short to switch leave them waiting; a longer one switches.
    again = pending_window(state, ["a", "b", "c"], 39; max_iterations=60)
    @test activation(again) === nothing
    back = pending_window(brm_svi_checkpoint(again), ["a", "b", "c"], 41)
    @test activation(back) isa Int && activation(back) > 0
    @test all(x -> all(isfinite, x), values(logits(back)))
end

@stestset "authored vectors wait at the centred end" begin
    data = svi_owned_data(collect(1:6))
    later = merge(data, (; y=[0.05i .+ [0.3, 0.1, -0.2] .+ 0.4 .* randn(Xoshiro(40 + i), 3) for i in 1:6]))
    owned(d) = brm_nlme_model(RKBRMI(svi_owned_model(d)); ad_backend=NLME_AD)
    short = brm_svi_fit(owned(data); PENDING_FIT..., max_iterations=60, rng=Xoshiro(4))
    state = brm_svi_checkpoint(short)
    @test all(u -> count(==(Inf), u.centering) == 2 && count(==(-Inf), u.centering) == 1,
        values(state.units))
    next = brm_svi_fit(state, svi_owned_model(later); PENDING_FIT..., max_iterations=600,
        rng=Xoshiro(5))
    @test activation(next) isa Int && activation(next) > 0
    @test all(x -> all(isfinite, x), values(logits(next)))
    # A first fit that never waited leaves nothing to switch on.
    learned = brm_svi_fit(owned(data); PENDING_FIT..., max_iterations=60, rng=Xoshiro(4),
        centering=LearnedCentering(; delay=false))
    @test activation(brm_svi_fit(brm_svi_checkpoint(learned), svi_owned_model(later);
        PENDING_FIT..., max_iterations=20, rng=Xoshiro(5))) == 0
end
