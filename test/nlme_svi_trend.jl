# Exploration's trend test in minibatch SVI (src/nlme_svi.jl, BRM 0.2.264; snag
# brm-svi-fit-rkbr-f41cb255). Exploration used to end at the first window whose
# trimmed ELBO had not risen detectably since `patience` windows before. Two windows
# cannot see a rise below about twice their noise, and a global that meets every
# unit on a ridge climbs that slowly: a non-centred step `m + s z_i` that each unit's
# data pin only in sum lets the spread `s` fall only as fast as every `z_i` grows.
# Exploration now also needs the least-squares slope over the last `trend_windows`
# windows (default `4 patience + 1`) not to exceed twice its standard error.
#
# RUN: julia --project=test test/nlme_svi_trend.jl [testset-filter...]
include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "nlme_fixtures.jl"))
include(joinpath(@__DIR__, "nlme_svi_fixture.jl"))
using LinearAlgebra, Random, Statistics
import LogDensityProblems

# Windows of a run whose window centres are `c` and whose within-window variance
# (`spread`) is `v`, as `_brm_svi_window` reports them.
svi_trend_windows(c, v) = [(; mean=x, center=x, spread=v) for x in c]

# These synthetic runs have no centering controls. Exploration reads every window.
svi_trend_run(windows) = (; windows, q=(;))

@stestset "the trend test reads a slow rise two windows cannot see" begin
    W, P, L = 100, 10, 41
    c = (; window=W, patience=P, min_windows=40, trend_windows=L)
    # A rise of 0.4 nats per window under window noise of sd 2.5: over 10 windows
    # it rises 4 nats, below the two-window test's 2√(2 · 2.5²) ≈ 7.1, so that test
    # passes at the floor, but 41 windows' slope is about 15 of its standard errors.
    rng = Xoshiro(1)
    centres = -1000 .+ 0.4 .* (1:200) .+ 2.5 .* randn(rng, 200)
    ws = svi_trend_windows(centres, 2.5^2 * W)
    @test BRM._brm_svi_stalled(ws[40-P], ws[40], W)
    @test BRM._brm_svi_rising(ws, 40, L)
    @test !BRM._brm_svi_exploration_stalled(ws, 40, c)
    run = svi_trend_run(ws)
    @test BRM._brm_svi_explored(run, c) == 0
    # Off (`trend_windows = 0`) and in controls written before the keyword, the
    # two-window test alone decides, as in BRM 0.2.263.
    old = Base.structdiff(c, NamedTuple{(:trend_windows,)})
    first_pass = findfirst(w -> BRM._brm_svi_stalled(ws[w-P], ws[w], W), 40:200) + 39
    @test BRM._brm_svi_trend_windows(old) == 0
    @test BRM._brm_svi_explored(run, old) == first_pass
    @test BRM._brm_svi_explored(run, merge(c, (; trend_windows=0))) == first_pass
    # Once the rise stops, the test lets exploration end.
    flat = vcat(centres, fill(centres[end], 100) .+ 2.5 .* randn(rng, 100))
    fw = svi_trend_windows(flat, 2.5^2 * W)
    stop = BRM._brm_svi_explored(svi_trend_run(fw), c)
    @test 200 < stop <= 300
    @test !BRM._brm_svi_rising(fw, stop, L)
end

@stestset "a stationary ELBO ends exploration as before" begin
    W, P = 100, 10
    c = (; window=W, patience=P, min_windows=40, trend_windows=41)
    old = merge(c, (; trend_windows=0))
    # On stationary noise the trend test holds exploration past the two-window
    # test's stop only by its chance level: across 200 seeds the median delay is
    # 0 windows.
    delays = map(1:200) do seed
        rng = Xoshiro(seed)
        ws = svi_trend_windows(-1000 .+ 2.5 .* randn(rng, 400), 2.5^2 * W)
        BRM._brm_svi_explored(svi_trend_run(ws), c) - BRM._brm_svi_explored(svi_trend_run(ws), old)
    end
    @test all(>=(0), delays)
    @test median(delays) == 0
    @test mean(delays .> 0) < 0.1
    # Fewer than three windows, or an exact line, read as they should.
    ws = svi_trend_windows([1.0, 2.0], 1.0)
    @test !BRM._brm_svi_rising(ws, 2, 41)
    line = svi_trend_windows(collect(1.0:10.0), 1.0)
    @test BRM._brm_svi_rising(line, 10, 41)
    @test !BRM._brm_svi_rising(svi_trend_windows(fill(3.0, 10), 1.0), 10, 41)
    @test !BRM._brm_svi_rising(svi_trend_windows(collect(10.0:-1.0:1.0), 1.0), 10, 41)
end

# The windows of a start that climbs from far below: the first window 45,000 nats
# under the rest and the next two 600 under, as a downstream fit at 32 units started
# (snag brm-svi-fit-stop-4840e476).
svi_start_climb(c) = (c = copy(c); c[1] -= 4.5e4; c[2:3] .-= 600; c)

@stestset "the start's climb hides no trend" begin
    W, P, L = 100, 10, 41
    c = (; window=W, patience=P, min_windows=40, trend_windows=L, trend_skip=P)
    through_start = Base.structdiff(c, NamedTuple{(:trend_skip,)})
    two = merge(c, (; trend_windows=0))
    explored(ws, c) = BRM._brm_svi_explored(svi_trend_run(ws), c)
    # A rise of 0.4 nats per window under window noise of sd 2.5 that ends at window
    # 200. Through the first window, the start's residual swamps the slope's error,
    # so that line cannot see the rise and exploration ended where the two-window test
    # alone ends it. Without the first `patience` windows the line sees it.
    rng = Xoshiro(1)
    ws = svi_trend_windows(svi_start_climb(-1000 .+ min.(0.4 .* (1:400), 80) .+
        2.5 .* randn(rng, 400)), 2.5^2 * W)
    @test BRM._brm_svi_stalled(ws[40-P], ws[40], W)
    @test !BRM._brm_svi_rising(ws, 40, L)
    @test BRM._brm_svi_rising(ws, 40, L, P + 1)
    @test BRM._brm_svi_trending(ws, 40, c)
    @test explored(ws, through_start) == explored(ws, two) == 40
    @test 200 < explored(ws, c) <= 300
    # After the same start on stationary noise, exploration runs past the two-window
    # stop only by the test's chance level.
    delays = map(1:200) do seed
        rng = Xoshiro(seed)
        ws = svi_trend_windows(svi_start_climb(-1000 .+ 2.5 .* randn(rng, 400)), 2.5^2 * W)
        explored(ws, c) - explored(ws, two)
    end
    @test all(>=(0), delays)
    @test median(delays) == 0
    @test mean(delays .> 0) < 0.1
    # Either line rising holds exploration, so it never ends earlier than the line
    # through the start alone ended it: not after a start far below, nor after a
    # smooth climb whose first windows are evidence of the rise, nor on noise.
    starts = (svi_start_climb, c -> c .- 3000 .* exp.(-(1:length(c)) ./ 8), identity)
    @test all(Iterators.product(starts, 1:50)) do (start, seed)
        rng = Xoshiro(seed)
        ws = svi_trend_windows(start(-1000 .+ min.(0.1 .* (1:400), 20) .+
            2.5 .* randn(rng, 400)), 2.5^2 * W)
        explored(ws, c) >= explored(ws, through_start)
    end
    # Fresh controls also read the line without the first `patience` windows; controls
    # written before `trend_skip` existed read it through them alone, as they ran.
    @test BRM._brm_svi_trend_skip(through_start) == 0
    fresh = BRM._brm_svi_controls(8; batch_size=4, max_iterations=1, lr_global=0.01,
        unit_step=0.1, polish_lr=0.05, window=nothing, patience=P, min_windows=40,
        polish_windows=20)
    @test fresh.trend_skip == P
    # Too few windows from `first` on never rise.
    @test !BRM._brm_svi_rising(svi_trend_windows(collect(1.0:12.0), 1.0), 12, L, 11)
    @test BRM._brm_svi_rising(svi_trend_windows(collect(1.0:13.0), 1.0), 13, L, 11)
end

include(joinpath(@__DIR__, "nlme_svi_ridge_fixture.jl"))

# The trimmed ELBO of each fit's factor on one shared set of base draws (brm-use
# nlme.md, "What `q` is").
function svi_ridge_elbos(rk, fits; ndraws=400, rng=Xoshiro(7))
    ds = [f.diagnostics for f in fits]
    for (k, d) in enumerate(ds)
        d.coupling === nothing && error("ridge fit $k needs linear coupling")
        d.coupling.rank == 0 || error("ridge fit $k needs a rank-zero global factor")
        any(u -> !isempty(u.rows) && !isempty(u.columns), d.coupling.units) ||
            error("ridge fit $k has no unit coupled to a global")
        d.centering === nothing || error("ridge fit $k needs centering turned off")
        isempty(d.sparse_globals.coordinates) || error("ridge fit $k has sparse replacements")
        all(unit -> unit.family === :dense, d.unit_families) ||
            error("ridge fit $k needs dense unit roots")
    end
    p = rk_logdensity_problem(rk; ad_backend=NLME_AD)
    q1 = first(ds).q
    # Coupling shifts the conditional mean. The joint draw is block triangular,
    # so the shift contributes nothing to the log determinant.
    entropy(q) = sum(q.ρ) - sum(sum(log, diag(U)) for U in q.U; init=0.0)
    xs = [copy(first(fits).draws[:, 1]) for _ in fits]
    vals = [Float64[] for _ in fits]
    for _ in 1:ndraws
        ε = randn(rng, length(q1.μ))
        εu = [randn(rng, length(m)) for m in q1.M]
        for (k, d) in enumerate(ds)
            xs[k][d.globals] .= d.q.μ .+ exp.(d.q.ρ) .* ε
            for (i, blk) in enumerate(d.units)
                # M is the conditional mean at the global mean. Use the same
                # standard normals that generated this draw of the globals.
                u = d.coupling.units[i]
                z = d.q.M[i] .+ LowerTriangular(Matrix(d.q.U[i]))' \ εu[i]
                z[u.rows] .+= u.V * ε[u.columns]
                xs[k][blk] .= z
            end
            push!(vals[k], LogDensityProblems.logdensity(p, xs[k]) + entropy(d.q))
        end
    end
    trim(v) = (s = sort(v); k = floor(Int, 0.1length(v)); mean(s[k+1:end-k]))
    trim.(vals)
end

# These regressions isolate the earlier ELBO-only stopping rules. The default
# iterate gate has separate stationary, drift and checkpoint tests.
const SVI_RIDGE_OPT = (; subject_group=:unit, batch_size=4, ndraws=200,
    stationarity=false, centering=nothing)

@stestset "exploration runs on while a ridge still climbs" begin
    rk = RKBRMI(svi_ridge_model(svi_ridge_data(Xoshiro(101), 8)))
    a = brm_svi_fit(rk; rng=Xoshiro(1), SVI_RIDGE_OPT...)
    b = brm_svi_fit(rk; rng=Xoshiro(1), SVI_RIDGE_OPT..., trend_windows=0)
    long = brm_svi_fit(rk; rng=Xoshiro(1), SVI_RIDGE_OPT..., min_windows=400)
    sa, sb = a.diagnostics.stages, b.diagnostics.stages
    W = 100
    @test a.diagnostics.converged && b.diagnostics.converged
    # Both rules explore identically, to the bit, until the two-window test passes;
    # on this ridge it passes at the 40-window floor, where the trend still rises.
    @test sb.exploring == 40W
    @test a.diagnostics.elbo[1:sb.exploring] == b.diagnostics.elbo[1:sb.exploring]
    @test sa.exploring >= 2sb.exploring && sa.exploring % W == 0
    # The two-window stop leaves the step mean and spread far from where a
    # 400-window exploration puts them. Compare the trend stop with that long
    # run and with the two-window stop on the same base draws.
    gm(f) = median(exp.(rk_restore_draws(rk, f.draws).gain_mean))
    @test gm(b) < 1.0
    @test abs(gm(a) - gm(long)) < 0.01
    ea, eb, el = svi_ridge_elbos(rk, (a, b, long))
    @info("Trimmed ridge ELBOs", trend=ea, two_window=eb, long=el,
        trend_minus_two=ea - eb, trend_minus_long=ea - el)
    @test ea - eb > 10
    @test abs(ea - el) < 1
end

# The default iterate check's drift gate (src/nlme_svi_stationarity.jl, snag
# brm-svi-fit-unco-182711a4) holds exploration where the ELBO test ends it on the
# climb: here the two-window test alone (`trend_windows = 0`), which on this ridge
# passes at the 40-window floor with the step's spread still falling.
@stestset "the drift gate explores a ridge's descent past the ELBO stop" begin
    rk = RKBRMI(svi_ridge_model(svi_ridge_data(Xoshiro(101), 8)))
    opt = (; subject_group=:unit, batch_size=4, ndraws=200, centering=nothing,
        trend_windows=0, max_iterations=40_000)
    W = 100
    elbo_only = brm_svi_fit(rk; rng=Xoshiro(1), opt..., stationarity=false)
    gated = brm_svi_fit(rk; rng=Xoshiro(1), opt...)
    long = brm_svi_fit(rk; rng=Xoshiro(1), SVI_RIDGE_OPT..., min_windows=400)
    drift = gated.diagnostics.stationarity.exploration.drift
    @info "drift gate on the ridge" elbo_only=elbo_only.diagnostics.stages gated=gated.diagnostics.stages drift
    @test elbo_only.diagnostics.stages.exploring == 40W
    @test drift.held_windows > 0 && !drift.held
    # Held windows are those where the ELBO test passed; it may also fail in between.
    @test gated.diagnostics.stages.exploring >= (40 + drift.held_windows) * W
    @test gated.diagnostics.stages.exploring <= opt.max_iterations ÷ 2
    gm(f) = median(exp.(rk_restore_draws(rk, f.draws).gain_mean))
    @test gm(elbo_only) < 1.0
    @test abs(gm(gated) - gm(long)) < 0.02
end

@stestset "a checkpoint continues on its own rule; an older one on two windows" begin
    rk = RKBRMI(svi_ridge_model(svi_ridge_data(Xoshiro(101), 8)))
    full = brm_svi_fit(rk; rng=Xoshiro(1), SVI_RIDGE_OPT...)
    part = brm_svi_fit(rk; rng=Xoshiro(1), SVI_RIDGE_OPT..., stop_after=3000)
    state = brm_svi_optimizer_checkpoint(part)
    @test state.controls.trend_windows == 41
    @test state.controls.trend_skip == 10
    @test svi_same_result(brm_svi_resume(rk, state; subject_group=:unit, ndraws=200), full)
    # A checkpoint of BRM 0.2.263 or earlier records no `trend_windows`: it ends
    # exploration on the two-window test, as it would have.
    controls = Base.structdiff(state.controls, NamedTuple{(:trend_windows,)})
    old = BRMSVIOptimizerState(state.format, state.identity, state.previous, controls, state.run)
    @test svi_same_result(brm_svi_resume(rk, old; subject_group=:unit, ndraws=200),
        brm_svi_fit(rk; rng=Xoshiro(1), SVI_RIDGE_OPT..., trend_windows=0))
    # The keyword: nothing (4 patience + 1), 0, or at least 3 windows.
    c = brm_svi_optimizer_checkpoint(brm_svi_fit(rk; rng=Xoshiro(1), SVI_RIDGE_OPT...,
        patience=3, stop_after=1))
    @test c.controls.trend_windows == 13
    for bad in (-1, 1, 2, 2.5)
        @test_throws "trend_windows" brm_svi_fit(rk; SVI_RIDGE_OPT..., trend_windows=bad)
    end
    @test_throws "trend_windows" brm_svi_fit(rk; laplace=GaussianBlockLaplace(),
        trend_windows=41)
end
