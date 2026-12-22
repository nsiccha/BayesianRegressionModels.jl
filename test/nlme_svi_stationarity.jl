# Statistical and storage controls for the iterate gate; no model compilation.
# RUN: julia --project=test test/nlme_svi_stationarity.jl [testset-filter...]
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, BayesianRegressionModels, Random, Statistics, Serialization, LinearAlgebra
include(joinpath(@__DIR__, "testset_filter.jl"))
const BRM = BayesianRegressionModels

function svi_iterate_history(xs)
    h = BRM._BRMSVIIterates(size(xs, 1))
    for x in eachcol(xs)
        slot = BRM._brm_svi_iterate_slot!(h)
        slot === nothing || (slot .= x)
    end
    h
end

@stestset "stationarity settling uses the run budget unless explicitly capped" begin
    options = (; batch_size=4, max_iterations=100_000, lr_global=0.01,
        unit_step=1.0, polish_lr=0.05, window=nothing, patience=10,
        min_windows=40, polish_windows=20)
    guarded = BRM._brm_svi_controls(1000; options...)
    @test guarded.window == 250
    @test guarded.settle_windows == 400
    @test BRM._brm_svi_controls(1000; options..., stationarity=false).settle_windows == 100
    @test BRM._brm_svi_controls(1000; options..., settle_windows=3).settle_windows == 3
    @test BRM._brm_svi_controls(1000; options..., settle_windows=0).settle_windows == 0
    @test BRM._brm_svi_budget_polish_due(95_000, guarded)
    @test !BRM._brm_svi_budget_polish_due(94_750, guarded)
    old = Base.structdiff(guarded, NamedTuple{(:budget_polish,)})
    @test !BRM._brm_svi_budget_polish_due(100_000, old)
    @test !BRM._brm_svi_budget_polish_due(100_000,
        BRM._brm_svi_controls(1000; options..., stationarity=false))
end

@stestset "stationarity history is bounded and has an exact update clock" begin
    h = svi_iterate_history(reshape(collect(1.0:10000), 1, :))
    @test h.updates == 10000
    @test h.count <= size(h.values, 2) == 512
    @test h.values[1, 1:h.count] == collect(Float64(h.stride):h.stride:10000)
    io = IOBuffer()
    serialize(io, h); seekstart(io)
    copy = deserialize(io)
    @test isequal(h, copy)
    for i in 10001:10500
        a, b = BRM._brm_svi_iterate_slot!(h), BRM._brm_svi_iterate_slot!(copy)
        @test (a === nothing) == (b === nothing)
        a === nothing || (a .= i; b .= i)
    end
    @test isequal(h, copy)
end

@stestset "stationarity diagnostics handle constants, missing history, and bad moments" begin
    @test !BRM._brm_svi_stationarity_check(svi_iterate_history(zeros(2, 199))).passed
    @test BRM._brm_svi_stationarity_check(svi_iterate_history(zeros(2, 200))).passed
    @test !BRM._brm_svi_stationarity_check(svi_iterate_history(fill(Inf, 1, 200))).passed
    @test !BRM._brm_svi_stationarity_check(svi_iterate_history(fill(NaN, 1, 200))).passed
    @test BRM._brm_svi_stationarity_check(BRM._BRMSVIIterates(0)).passed
end

@stestset "a row that only moves by rounding error is settled, a small real drift is not" begin
    check(row) = BRM._brm_svi_stationarity_check(svi_iterate_history(reshape(row, 1, :)))
    ramp = range(0.0, 1.0; length=512)
    # Last-bit steps around a settled value, whose ranks trend: at 1, near 0 (where
    # they are large against the value itself), and at a large value.
    for (centre, step) in ((1.0, eps(1.0)), (0.0, eps(1.0)), (5000.0, eps(5000.0)))
        row = centre .+ step .* round.(6 .* ramp)
        @test !allequal(row)
        @test check(row).passed
        @test BRM._brm_svi_iterate_rhats(reshape(row, 1, :)) == [1.0]
        summary = BRM._brm_svi_history_summary(svi_iterate_history(reshape(row, 1, :)), 512, 1)
        @test summary.se2 == [0.0] && summary.dof == [Inf]
    end
    # The same trends a little above rounding error are drifts.
    for (centre, span) in ((1.0, 1e-11), (0.0, 1e-11), (5000.0, 1e-7))
        report = check(centre .+ span .* ramp)
        @test !report.passed && report.reason === :not_stationary
    end
    # One settled row does not hide a drifting one, and a non-finite one still fails.
    settled = 1.0 .+ eps(1.0) .* round.(6 .* ramp)
    both(row) = BRM._brm_svi_stationarity_check(svi_iterate_history(permutedims(hcat(settled, row))))
    @test !both(collect(ramp)).passed
    @test !both(vcat(fill(1.0, 511), NaN)).passed
    @test !both(vcat(fill(1.0, 511), Inf)).passed
end

function svi_stationary_ar(rng, d, n, rho)
    x = randn(rng, d, n)
    for j in 2:n
        x[:, j] .= rho .* view(x, :, j-1) .+ sqrt(1-rho^2) .* view(x, :, j)
    end
    x
end

@stestset "stationarity calibration covers autocorrelation and many coordinates" begin
    # Treat entire independent realizations as trials, not correlated time points.
    # The familywise maximum must be usable even at thousands of coordinates.
    for (d, n, rho) in ((1, 4096, 0.95), (32, 16384, 0.95), (1000, 512, 0.0))
        passed = map(vcat(1:20, 101:150)) do seed
            x = svi_stationary_ar(Xoshiro(seed), d, n, rho)
            BRM._brm_svi_stationarity_check(svi_iterate_history(x)).passed
        end
        @info "stationarity calibration" d n rho successes=sum(passed) trials=length(passed)
        @test mean(passed) >= 0.9
    end
    # A single moving coordinate cannot hide in a high quantile over stable ones.
    x = randn(Xoshiro(11), 1000, 512)
    x[end, :] .+= 0.05 .* (1:512)
    @test !BRM._brm_svi_stationarity_check(svi_iterate_history(x)).passed
    for seed in vcat(1:20, 101:150)
        x = svi_stationary_ar(Xoshiro(seed), 3, 4096, 0.9)
        x[2, :] .+= 0.003 .* (1:4096)
        @test !BRM._brm_svi_stationarity_check(svi_iterate_history(x)).passed
    end
end

# The drift gate of exploration's ELBO stop (src/nlme_svi_stationarity.jl, snag
# brm-svi-fit-unco-182711a4): `x` is the global history, D means then D log sds.
function svi_drift_gate(x; iteration=49_999, c=svi_drift_controls())
    D = size(x, 1) ÷ 2
    q = (; μ=zeros(D), ρ=zeros(D), Β=zeros(D, 0), M=[[0.0]], Λ=[ones(1, 1)])
    h = BRM._brm_svi_stationarity_state(q, c)
    h.globals = svi_iterate_history(x)
    run = (; iteration, windows=collect(1:iteration÷100), sampling=(; stationarity=h))
    BRM._brm_svi_exploration_drift(run, c), run
end
svi_drift_controls(; kw...) = merge((; stationarity=true, exploration_drift=true,
    window=100, min_windows=1, patience=1, settle_windows=10, max_iterations=100_000), kw)

@stestset "the drift gate holds exploration only while a global drifts steadily" begin
    # Stationary iterates, autocorrelated or many, almost never hold exploration
    # (0 of 70 realizations each, measured). A wander whose correlation time is a
    # fifth of the whole history (rho 0.99 at 512 samples) held 35 of 70: at that
    # length no window can tell it from a drift, and the averaging check's 1.1 fails
    # it too. The half-budget cap bounds what such a hold costs.
    for (d, n, rho) in ((2, 4096, 0.95), (64, 16384, 0.95), (2000, 512, 0.0))
        held = map(vcat(1:20, 101:150)) do seed
            first(svi_drift_gate(svi_stationary_ar(Xoshiro(seed), d, n, rho))).held
        end
        @info "drift gate calibration" d n rho holds=sum(held) trials=length(held)
        @test mean(held) <= 0.05
    end
    # A steady drift of one log sd, 25 noise sds over the history, holds it and is
    # named; the half-budget cap releases it.
    x = svi_stationary_ar(Xoshiro(7), 6, 512, 0.5)
    x[5, :] .+= 0.05 .* (1:512)
    drift, run = svi_drift_gate(x)
    @test drift.held && !drift.capped
    @test drift.rhat > BRM._BRM_SVI_DRIFT_RHAT
    @test first(drift.moving).index == 2 && first(drift.moving).moment === :log_sd
    capped, _ = svi_drift_gate(x; iteration=50_000)
    @test !capped.held && capped.capped
    # Each held window is counted on the current report.
    BRM._brm_svi_note_drift!(run, drift)
    BRM._brm_svi_note_drift!(run, drift)
    BRM._brm_svi_note_drift!(run, merge(drift, (; held=false)))
    @test run.sampling.stationarity.report.drift.held_windows == 2
    @test !run.sampling.stationarity.report.drift.held
    # A held reading is re-read only every tenth of the windows run so far.
    held, run = svi_drift_gate(x; iteration=20_000)
    BRM._brm_svi_note_drift!(run, held)
    at(w) = BRM._brm_svi_exploration_drift(merge(run, (; iteration=100w,
        windows=collect(1:w))), svi_drift_controls())
    @test at(219).window == 200 && at(219).held
    @test at(220).window == 220
    # Off: without the control (checkpoints written before it), without the iterate
    # check, and with no settling phase, where exploration waits for that check.
    for c in (Base.structdiff(svi_drift_controls(), NamedTuple{(:exploration_drift,)}),
            svi_drift_controls(; stationarity=false), svi_drift_controls(; settle_windows=0))
        @test first(svi_drift_gate(x; c)) === nothing
    end
    # Too short a history never holds exploration.
    @test !first(svi_drift_gate(x[:, 1:150])).held
    options = (; batch_size=4, max_iterations=100_000, lr_global=0.01,
        unit_step=1.0, polish_lr=0.05, window=nothing, patience=10,
        min_windows=40, polish_windows=20)
    @test BRM._brm_svi_controls(8; options...).exploration_drift
    @test !BRM._brm_svi_controls(8; options..., stationarity=false).exploration_drift
end

@stestset "stationarity reads marginal scales without dense low-rank covariance" begin
    rng = Xoshiro(4)
    q = (; μ=[0.2, -0.3], ρ=[-0.5, 400.0], Β=reshape([0.1, 0.0], 2, 1))
    h = BRM._BRMSVIIterates(4)
    BRM._brm_svi_record_global!(h, q)
    @test h.values[1:2, 1] == q.μ
    @test h.values[3, 1] ≈ log(sqrt(exp(-1) + 0.01))
    @test h.values[4, 1] == 400
    U = [2.0 0; 0.7 1.0]
    @test BRM._brm_svi_marginal_logsd(U*U') ≈ log.(diag(inv(U*U'))) ./ 2
    f = BRM._BRMSVILowRankUnit(randn(rng, 10000), randn(rng, 10000, 2))
    s = BRM._brm_svi_marginal_logsd(BRM._BRMSVIUnitPrecision(f))
    @test s ≈ log.(exp.(2f.ρ) .+ vec(sum(abs2, f.Β; dims=2))) ./ 2
end

@stestset "stationarity cannot certify an unvisited or drifting unit" begin
    c = (; stationarity=true, window=1, min_windows=1, patience=1, settle_windows=10)
    q = (; μ=[0.0], ρ=[0.0], Β=zeros(1,0), M=[[0.0]], Λ=[ones(1,1)])
    h = BRM._brm_svi_stationarity_state(q, c)
    h.globals = svi_iterate_history(randn(Xoshiro(3), 2, 512))
    run = (; iteration=512, q, sampling=(; stationarity=h))
    @test !BRM._brm_svi_stationary!(run, c)
    @test h.report.units[1].reason == :insufficient_history
    h.units[1] = svi_iterate_history(vcat(reshape(collect(1.0:512),1,:), zeros(1,512)))
    h.next_check = 512
    @test !BRM._brm_svi_stationary!(run, c)
    h.units[1] = svi_iterate_history(randn(Xoshiro(5), 2, 512))
    h.next_check = 512
    @test BRM._brm_svi_stationary!(run, c)
    @test h.report.passed
    # Mutating a delivered snapshot's diagnostic vector cannot reach the run.
    report = BRM._brm_svi_stationarity_report(run)
    report.current.units[1] = merge(report.current.units[1], (; passed=false))
    @test h.report.units[1].passed
    # New observations are required before another check can pass.
    @test !BRM._brm_svi_stationary!(run, c)
end

@stestset "stationarity passes many slowly wandering units together, not drifting ones" begin
    # 300 one-coordinate units whose iterates wander about 2% of the factor's sd with
    # autocorrelation 0.95: split-R̂ fails some units by chance, but the pooled drift
    # test finds nothing on the factor's scale, so the units pass.
    c = (; stationarity=true, window=1, min_windows=1, patience=1, settle_windows=10)
    N = 300
    q = (; μ=[0.0], ρ=[0.0], Β=zeros(1, 0), M=[[0.0] for _ in 1:N], Λ=[ones(1, 1) for _ in 1:N])
    rng = Xoshiro(11)
    centres = randn(rng, N)
    unit(i; trend=0.0) = vcat(
        reshape(centres[i] .+ 0.02 .* vec(svi_stationary_ar(rng, 1, 512, 0.95)) .+
            trend .* range(0, 1; length=512), 1, :),
        0.005 .* svi_stationary_ar(rng, 1, 512, 0.95))
    function check(units)
        h = BRM._brm_svi_stationarity_state(q, c)
        h.globals = svi_iterate_history(randn(Xoshiro(3), 2, 512))
        h.units .= svi_iterate_history.(units)
        BRM._brm_svi_stationary!((; iteration=512, q, sampling=(; stationarity=h)), c), h.report
    end
    units = [unit(i) for i in 1:N]
    @test !all(u -> BRM._brm_svi_stationarity_check(u).passed, svi_iterate_history.(units))
    passed, report = check(units)
    @test passed && report.unit_drift.agree && report.unit_drift.precise
    @test any(u -> u.reason === :negligible_drift, report.units)
    # One unit whose mean climbs 2 sds over its history reads a steady drift, which the
    # pooled test cannot rescue.
    passed, report = check([unit(i; trend=i == 7 ? 2.0 : 0.0) for i in 1:N])
    @test !passed && !report.units[7].passed && report.units[7].rhat > BRM._BRM_SVI_DRIFT_RHAT
    @test report.unit_drift === nothing
    # Noisier units that all moved 0.3 sds within their last half history: within the
    # per-coordinate tolerance, but not the mean square's, the signature of the units
    # moving along a ridge together.
    step(i) = vcat(reshape(centres[i] .+ 0.5 .* vec(svi_stationary_ar(rng, 1, 512, 0.95)) .+
            0.3 .* ((1:512) .> 384), 1, :),
        0.005 .* svi_stationary_ar(rng, 1, 512, 0.95))
    passed, report = check([step(i) for i in 1:N])
    @test !passed
    report.unit_drift === nothing ||
        @test !report.unit_drift.agree && report.unit_drift.mean_excess > report.unit_drift.mean_limit
    @info "units moving together" unit_drift=report.unit_drift
end

@stestset "stationarity detects changing coupling at constant marginal widths" begin
    c = (; stationarity=true, window=1, min_windows=1, patience=1)
    V = [1.0 0.0; 0.0 2.0]
    q = (; μ=zeros(2), ρ=zeros(2), Β=zeros(2, 0), M=[zeros(2)],
        Λ=[diagm([4.0, 9.0])], centering=(; x=[[0.1, 0.2]]),
        coupling=(; rows=[[1, 2]], V=[V]))
    h = BRM._brm_svi_stationarity_state(q, c).units[1]
    for _ in 1:512
        BRM._brm_svi_record_unit!(h, q, 1)
    end
    @test BRM._brm_svi_stationarity_check(h).passed
    @test size(h.values) == (10, 512)
    @test h.values[3:4, 1] ≈ log.([1/4 + 1, 1/9 + 4]) ./ 2
    @test h.values[5:6, 1] == BRM._brm_svi_unit_controls(q, 1)
    @test h.values[7:10, 1] == vec(V)

    moving = BRM._brm_svi_stationarity_state(q, c).units[1]
    for θ in range(0.0, pi/2; length=512)
        V .= [cos(θ) sin(θ); -2sin(θ) 2cos(θ)]
        BRM._brm_svi_record_unit!(moving, q, 1)
    end
    @test moving.values[3:4, :] ≈ repeat(h.values[3:4, 1:1], 1, 512)
    @test !BRM._brm_svi_stationarity_check(moving).passed

    uncoupled = merge(q, (; coupling=(; rows=[Int[]], V=[zeros(0, 2)])))
    empty = BRM._brm_svi_stationarity_state(uncoupled, c).units[1]
    BRM._brm_svi_record_unit!(empty, uncoupled, 1)
    @test empty.values[3:4, 1] ≈ log.([1/4, 1/9]) ./ 2
    @test size(empty.values, 1) == 6
end

# Settling's step ladder (src/nlme_svi_stationarity.jl, todo 03rfuds of
# BayesianRegressionModels:scaling-svi). A stage summary of the globals: each mean
# jitters around `mean` by `jitter` of its sd `exp(logsd)` as an AR(1) of correlation
# `rho`, each log sd by `jitter / 4` around `logsd`.
function svi_ladder_stage(rng, mean; logsd=0.0, n=512, rho=0.95, jitter=0.3)
    d = length(mean)
    logsd = fill(logsd, d)
    x = vcat(mean .+ jitter .* exp.(logsd) .* svi_stationary_ar(rng, d, n, rho),
        logsd .+ (jitter / 4) .* svi_stationary_ar(rng, d, n, rho))
    (; iteration=0, globals=BRM._brm_svi_history_summary(svi_iterate_history(x), n, 2d))
end

@stestset "the step ladder compares stage averages in sds, beyond their noise" begin
    # No bias, precise averages of autocorrelated iterates, up to 2,000 compared
    # coordinates: two stages agree, as often as the multiplicity-aware allowance
    # intends (70 realizations each; a disagreement would hold a stationary run for
    # another stage).
    for (d, rho, jitter) in ((2, 0.95, 0.1), (1000, 0.95, 0.1), (1000, 0.0, 0.3))
        agreed = map(vcat(1:20, 101:150)) do seed
            rng = Xoshiro(seed)
            g = randn(rng, d)
            BRM._brm_svi_ladder_compare(svi_ladder_stage(rng, g; rho, jitter),
                svi_ladder_stage(rng, g; rho, jitter)).agree
        end
        @info "ladder calibration" d rho jitter agreed=sum(agreed) trials=length(agreed)
        @test mean(agreed) >= 0.95
    end
    rng = Xoshiro(7)
    g = randn(rng, 1000)
    stage(g) = svi_ladder_stage(rng, g; jitter=0.1)
    a = stage(g)
    # One mean 0.7 sds away cannot hide among 2,000 stable coordinates. (At this noise,
    # an effective sample size of about 13 a stage, the t allowance is about 0.2 sd²,
    # so 0.5 sds sits at the detection limit.)
    r = BRM._brm_svi_ladder_compare(a, stage(g .+ ((1:1000) .== 2) .* 0.7))
    @test r.precise && !r.agree
    @test r.worst.coordinate == 2 && r.worst.moment === :mean
    # So neither can a log sd 0.3 away (0.42 of its 1/√2 scale).
    shifted = stage(g)
    shifted.globals.mean[1002] += 0.3
    r = BRM._brm_svi_ladder_compare(a, shifted)
    @test !r.agree && r.worst.coordinate == 2 && r.worst.moment === :log_sd
    # Names label the worst coordinate.
    @test BRM._brm_svi_ladder_compare(a, shifted; names=j -> Symbol(:g, j)).worst.coordinate === :g2
    # A bias of 0.12 sds in every mean and log sd passes the per-coordinate tolerance
    # but not the mean square's. Quieter stages keep the worst of 2,000 coordinates'
    # noise inside the tolerance: the noise adds to the bias, so at jitter 0.1 the
    # worst coordinate of a 0.18-sd bias already reads beyond it.
    quiet(g) = svi_ladder_stage(rng, g; jitter=0.05)
    biased = quiet(g .+ 0.12)
    biased.globals.mean[1001:2000] .+= 0.12 / sqrt(2)
    r = BRM._brm_svi_ladder_compare(quiet(g), biased)
    @test r.precise && r.worst.excess <= r.worst_limit
    @test r.mean_excess > r.mean_limit && !r.agree
    # Within tolerance: 0.05 sds everywhere.
    near = stage(g .+ 0.05)
    @test BRM._brm_svi_ladder_compare(a, near).agree
    # Unless the change before it was large: under a bias linear in the step, half the
    # previous change remains too. A previous change of 0.6 sds in the second mean
    # leaves 0.3, beyond the tolerance; one of 0.3 leaves 0.15, within it.
    r = BRM._brm_svi_ladder_compare(a, near)
    big = merge(r.change, (; z2=[(1:1000) .== 2; falses(1000)] .* 0.36))
    r = BRM._brm_svi_ladder_compare(a, near; previous=big)
    @test !r.agree && r.worst.coordinate == 2 && r.worst.z2 ≈ 0.09
    @test BRM._brm_svi_ladder_compare(a, near; previous=merge(big, (; z2=big.z2 ./ 4))).agree
    @test length(r.change.z2) == 2000 && r.change.z2[2] < 0.03
    # Each coordinate's allowance is a squared t quantile at the averages' effective
    # sample sizes, larger than the normal's, at one pooled degrees of freedom per
    # stage: a single coordinate's estimate ranges widely.
    @test all(>(BRM._brm_svi_chisq1_upper(0.01 / 2000)), r.change.allowance)
    @test all(d -> 1 <= d < 512, a.globals.dof[1:1000])
    @test 5 < BRM._brm_svi_pooled_dof(a.globals) < 40
    @test maximum(r.change.allowance) < 1.5minimum(r.change.allowance)
    # At the calibration runs' noise (rms standard error 0.12 sds of 2,000 coordinates)
    # a single coordinate is resolved only to its allowance, 0.6 sds or more, but the
    # mean square over 2,000 coordinates is precise enough to fail a change of 0.2 sds
    # in every one: the stages agree.
    r = BRM._brm_svi_ladder_compare(svi_ladder_stage(rng, g), svi_ladder_stage(rng, g))
    @test r.precise && r.agree
    @test r.worst.allowance * r.rms_error^2 > r.worst_limit
    # Two coordinates at that noise are not precise enough: the next stage starts.
    g2 = randn(rng, 2)
    r = BRM._brm_svi_ladder_compare(svi_ladder_stage(rng, g2; jitter=0.5),
        svi_ladder_stage(rng, g2; jitter=0.5))
    @test !r.precise && !r.agree && r.mean_limit >= r.worst_limit
    # A run with no globals agrees.
    empty = (; globals=(; mean=Float64[], se2=Float64[], dof=Float64[]))
    @test BRM._brm_svi_ladder_compare(empty, empty).agree
    @test BRM._brm_svi_chisq1_upper(0.05) ≈ 3.841458820694124
    @test BRM._brm_svi_t2_upper(10, 0.05) ≈ 2.2281388519649385^2
    @test BRM._brm_svi_t2_upper(Inf, 0.05) ≈ 3.841458820694124
    @test BRM._brm_svi_welch_dof(1.0, 10.0, 1.0, 10.0) ≈ 20.0
end

mutable struct SVILadderRun
    iteration::Int
    windows::Vector{Int}
    q::NamedTuple
    sampling::NamedTuple
    polish_start::Int
end
SVILadderRun(iteration, windows, q, sampling) = SVILadderRun(iteration, windows, q, sampling, 0)

@stestset "the step ladder halves the unit-side steps per stage and ends on agreement" begin
    options = (; batch_size=4, max_iterations=100_000, lr_global=0.01,
        unit_step=1.0, polish_lr=0.05, window=100, patience=2,
        min_windows=2, polish_windows=20)
    c = BRM._brm_svi_controls(10; options...)
    @test c.settle_ladder && BRM._brm_svi_ladder_enabled(c)
    @test !BRM._brm_svi_ladder_enabled(BRM._brm_svi_controls(10; options..., stationarity=false))
    @test !BRM._brm_svi_ladder_enabled(BRM._brm_svi_controls(10; options..., settle_windows=0))
    @test !BRM._brm_svi_ladder_enabled(BRM._brm_svi_controls(10; options..., settle_ladder=false))
    # Controls written before the ladder existed (a resumed checkpoint) settle in one stage.
    @test !BRM._brm_svi_ladder_enabled(Base.structdiff(c, NamedTuple{(:settle_ladder,)}))

    # A stand-in for `_BRMSVIRun` with what the ladder reads and writes.
    q = (; μ=[0.5, -1.0], ρ=zeros(2), Β=zeros(2, 0), M=[[0.2], [-0.3]],
        Λ=[ones(1, 1), ones(1, 1)])
    h = BRM._brm_svi_stationarity_state(q, c)
    h.explored = 5
    run = SVILadderRun(1000, collect(1:10), q, (; stationarity=h))
    @test BRM._brm_svi_ladder_factor(run) == 1 && BRM._brm_svi_stage_start(run) == 5
    report0 = (; passed=true, reason=:stationary, rhat=1.01, ess=100.0, samples=512,
        updates=512, stride=1)
    function stage!(run, shift; seed)
        rng = Xoshiro(seed)
        x = vcat(q.μ .+ shift .+ 0.01 .* randn(rng, 2, 512), 0.01 .* randn(rng, 2, 512))
        h.globals = svi_iterate_history(x)
        h.units = [svi_iterate_history(vcat(m .+ 0.01 .* randn(rng, 1, 512),
            0.01 .* randn(rng, 1, 512))) for m in q.M]
        h.report = (; passed=true, globals=report0, units=[report0, report0])
        BRM._brm_svi_ladder_step!(run, c)
    end
    # The first stage that passes its tests is only a summary: the next one halves
    # the unit-side steps and restarts the global history and its check schedule.
    # The units keep theirs: they passed their check in the first stage.
    @test !stage!(run, 0.0; seed=1)
    l = BRM._brm_svi_ladder(run)
    @test l.stage == 1 && l.start == 10 && isempty(l.comparisons)
    @test BRM._brm_svi_ladder_factor(run) == 0.5 && BRM._brm_svi_stage_start(run) == 10
    @test length(l.previous.globals.mean) == 4
    @test h.globals.count == 0 && all(u -> u.count == 512, h.units)
    @test h.next_check == run.iteration + c.window * (c.patience + 1)
    # A later stage's iterate check reads the globals alone and keeps the first
    # stage's unit reports, even where a unit's history would now fail its check.
    h.units[1] = svi_iterate_history(vcat(range(0.0, 10.0; length=512)', zeros(1, 512)))
    @test !BRM._brm_svi_stationarity_check(h.units[1]).passed
    h.globals = svi_iterate_history(vcat(q.μ .+ 0.01 .* randn(Xoshiro(9), 2, 512),
        0.01 .* randn(Xoshiro(10), 2, 512)))
    h.next_check = run.iteration
    @test BRM._brm_svi_stationary!(run, c)
    @test h.report.units == [report0, report0]
    controls = BRM._brm_svi_iteration_controls(run, c, :settling, 1001)
    @test controls.lr == c.polish_lr && controls.β == 0.5 * c.unit_step
    @test controls.site_step == 0.5 * BRM._brm_svi_site_step(c)
    @test BRM._brm_svi_iteration_controls(run, c, :exploring, 1001).lr == c.lr_global
    # A stage whose average moved 0.25 sds: another halving, which remembers the change.
    run.iteration, run.windows = 2000, collect(1:20)
    @test !stage!(run, 0.25; seed=2)
    l = BRM._brm_svi_ladder(run)
    @test l.stage == 2 && BRM._brm_svi_ladder_factor(run) == 0.25
    @test length(l.comparisons) == 1 && !only(l.comparisons).agreed
    @test only(l.comparisons).worst.moment === :mean
    @test l.change.z2[1:2] ≈ [0.0625, 0.0625] rtol=0.2
    @test !hasproperty(only(l.comparisons), :change)
    # The next stage agrees with it, half the previous change (0.125 sds) being within
    # both tolerances: settling ends there, at the same steps.
    run.iteration, run.windows = 3000, collect(1:30)
    @test stage!(run, 0.25; seed=3)
    l = BRM._brm_svi_ladder(run)
    @test l.stage == 2 && length(l.comparisons) == 2 && l.comparisons[end].agreed
    report = BRM._brm_svi_ladder_report(run)
    @test report.stage == 2 && report.step_factor == 0.25 && length(report.comparisons) == 2
    # Polishing decays from the last stage's steps.
    run.polish_start = 3000
    polish = BRM._brm_svi_iteration_controls(run, c, :polishing, 3001)
    @test polish.β ≈ 0.25 * c.unit_step / sqrt(1 + 1 / c.window)
    @test polish.lr ≈ c.polish_lr / sqrt(1 + 1 / c.window)
end

@stestset "a later ladder stage passes globals that barely move, not ones that wander" begin
    # Two globals: means, then marginal log sds (factor sd 0.1 for the first).
    rng = Xoshiro(17)
    n = 400
    function history(first_mean; second=0.5 .+ 0.05 .* randn(rng, n))
        logsd = fill(log(0.1), n) .+ 1e-5 .* randn(rng, n)
        svi_iterate_history(permutedims(hcat(first_mean, second, logsd,
            fill(log(0.05), n) .+ 0.01 .* randn(rng, n))))
    end
    # A mean that holds still between jumps of 0.005 (0.05 of its sd), with almost no
    # jitter: split-Rhat reads the steps as a drift.
    steps = 0.005 .* ((1:n) .÷ 100) .+ 1e-5 .* randn(rng, n)
    still = history(steps)
    report = BRM._brm_svi_stationarity_check(still)
    @test !report.passed && report.reason === :not_stationary
    band = BRM._brm_svi_global_band(still, report)
    @test band.passed && band.reason === :within_tolerance
    @test band.band.coordinate == 1 && band.band.moment === :mean
    @test 0.09 < band.band.range < 0.2
    @test band.samples == n ÷ 2
    # Jumps of 0.05 (half its sd) leave the band.
    jumps = history(0.05 .* ((1:n) .÷ 100) .+ 1e-5 .* randn(rng, n))
    report = BRM._brm_svi_stationarity_check(jumps)
    @test !BRM._brm_svi_global_band(jumps, report).passed
    # A noisy global drifting by 0.3 of its sd fails R̂ and the band both.
    drift = history(0.03 .* randn(rng, n) .+ range(0, 0.03; length=n);
        second=0.5 .+ 0.05 .* randn(rng, n) .+ range(0, 0.4; length=n))
    report = BRM._brm_svi_stationarity_check(drift)
    @test !report.passed
    @test BRM._brm_svi_global_band(drift, report) === report
    # A report that passed, or lacks samples, is left alone.
    passed = merge(report, (; passed=true, reason=:stationary))
    @test BRM._brm_svi_global_band(drift, passed) === passed
    @test BRM._brm_svi_global_band(BRM._BRMSVIIterates(4),
        BRM._brm_svi_stationarity_check(BRM._BRMSVIIterates(4))).reason !== :within_tolerance
end
