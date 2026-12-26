# `scale_centering = true` on BRM's adaptive-centering problems (snag
# adaptive-centeri-7c452666). With WarmupHMC >= 0.3.43, `completion_warmup_mcmc`
# and `adaptive_warmup_mcmc` sample a copy of the problem whose pairs can hold
# `ScaleCentered` sources, and they keep BRM's own `CandidateScoringPlan`. The
# plan therefore takes those sources and scores `ScaleCentered` candidates.
# For a one-term block its score is WarmupHMC's own per-pair score. For a
# correlated block a cell's score still uses no other cell's control (decision
# `1hn8wwu`). The reporter's shape, two one-term blocks over lots, samples end
# to end through `completion_warmup_mcmc(...; scale_centering = true)`, which
# BRM <= 0.3.0 refused before any chain started.
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test
using BayesianRegressionModels
using StanBlocks
using BridgeStan
using LinearAlgebra
using LogDensityProblems
using Distributions: Exponential, Normal
using WarmupHMC
using Enzyme
using DifferentiationInterface: AutoEnzyme
using Random: Xoshiro, randn

const BRM = BayesianRegressionModels
const AC_EXT = Base.get_extension(BRM, :BayesianRegressionModelsWarmupHMCExt)

include(joinpath(@__DIR__, "adaptive_scale_centering_checks.jl"))

const SC_DF = (; subject = repeat([11, 12], inner=3),
               x = collect(range(-1.0, 1.0, length=6)),
               t = repeat([0.0, 1.0, 2.0], 2),
               y = zeros(6))

const SC_INTERCEPT = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 | subject)
    y .~ Normal.(mu, sigma)
end

const SC_CORRELATED = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 + x + t | subject)
    y .~ Normal.(mu, sigma)
end

const SC_CORRELATED_NAMES = [
    "sigma", "pop_mu_beta_pop.1", "pop_mu_beta_pop.2",
    "r_mu_subject_L.1", "r_mu_subject_L.2", "r_mu_subject_L.3",
    "r_mu_subject_tau.1", "r_mu_subject_tau.2", "r_mu_subject_tau.3",
    (string("r_mu_subject_z_flat.", i) for i in 1:6)...,
]

@testset "one-term block: the plan scores ScaleCentered sources and candidates as WarmupHMC does" begin
    names = ["r_mu_subject_log_scale", "r_mu_subject_xi.1", "r_mu_subject_xi.2"]
    sb = SBBRMI(SC_INTERCEPT(SC_DF); total_groups=(), mod=@__MODULE__)
    block = only(adaptive_centering_blocks(sb, names))
    state, ir = AC_EXT._adaptive_centering_reparametrizer([block])
    plan = AC_EXT._candidate_scoring_plan(state)
    # The source is kept as a constant or a midpoint, never both.
    plan.synchronize!(scale_centered_copy(ir, [WarmupHMC.ScaleCentered(0.4),
                                               WarmupHMC.PartiallyCentered(0.3)]))
    @test isnan(state.sources[1]) && state.source_midpoints[1] == 0.4
    @test state.sources[2] == 0.3 && isnan(state.source_midpoints[2])
    for log_tau in (log(0.05), log(1.7), log(40.0))
        x = [log_tau, -0.4, 0.9]
        check_scale_centered_scores(plan, ir, x, [0.2, -1.1, 0.6])
    end
    # Handed the caller's pairs again, the state holds their constants.
    @test state.sources == [last(p).source.c for p in ir.pairs]
    @test all(isnan, state.source_midpoints)
end

# A source-frame draw of one correlated block whose cell `p` is in the frame of
# `sources[p]`, evaluated at the cell's scale `C[k, k]`: the innovations and the
# gradient with respect to them are given, the coordinates and their gradient
# follow (`x = c * m + s^c * z`, as in `source_observation` of
# adaptive_centering_warmuphmc.jl).
function scale_source_observation(x, block, sources, innovations, invariant_gradient)
    position = copy(x)
    gradient = zeros(eltype(x), length(x))
    C = BRM._adaptive_block_cholesky(x, block)
    K = block.ranef.n_terms
    p = 1
    for g in 1:block.ranef.n_groups
        A = zeros(eltype(x), K, K)
        for k in 1:K
            s = C[k, k]
            c = WarmupHMC.centering_at(sources[p], log(s)).c
            m = sum(C[k, l] * innovations[l, g] for l in 1:k-1; init=zero(eltype(x)))
            position[block.effects[k, g]] = c * m + s^c * innovations[k, g]
            A[k, k] = s^c
            for l in 1:k-1
                A[k, l] = c * C[k, l]
            end
            p += 1
        end
        gradient[block.effects[:, g]] .= transpose(A) \ invariant_gradient[:, g]
    end
    position, gradient
end

@testset "correlated block: a cell's score of any candidate uses no other cell's control" begin
    sb = SBBRMI(SC_CORRELATED(SC_DF); total_groups=(), mod=@__MODULE__)
    block = only(adaptive_centering_blocks(sb, SC_CORRELATED_NAMES))
    state, ir = AC_EXT._adaptive_centering_reparametrizer([block])
    plan = AC_EXT._candidate_scoring_plan(state)
    x = collect(range(-0.7, 0.9, length=length(SC_CORRELATED_NAMES)))
    x[block.cholesky_free] .= [0.2, -0.4, 0.7]
    x[block.log_scales] .= log.([0.5, 1.5, 3.0])
    innovations = [0.3 -0.8; 1.1 0.4; -0.6 1.3]
    invariant_gradient = [-0.4 0.9; 0.7 -1.2; 1.4 0.2]
    C = BRM._adaptive_block_cholesky(x, block)
    S = WarmupHMC.ScaleCentered
    P = WarmupHMC.PartiallyCentered
    source_sets = (
        fill(P(0.0), 6),
        [S(-0.5), P(0.6), S(1.0), S(0.2), P(0.1), S(-1.2)],
        [S(1.5), S(-0.3), S(0.4), S(2.0), S(-2.0), S(0.0)],
    )
    frames = map(source_sets) do sources
        position, gradient = scale_source_observation(
            x, block, sources, innovations, invariant_gradient)
        frame = plan.prepare(scale_centered_copy(ir, sources), position, gradient)
        # Each source is evaluated at its own cell's scale.
        for p in eachindex(sources)
            _, k, _ = AC_EXT._pair_location(state, p)
            @test frame.source[p] ≈ WarmupHMC.centering_at(sources[p], log(C[k, k])).c
        end
        frame
    end
    for frame in frames
        @test frame.innovation ≈ vec(innovations) atol=2e-15
        @test frame.invariant_gradient ≈ vec(invariant_gradient) atol=2e-15
    end
    for p in eachindex(ir.pairs), candidate in SCALE_CHECK_CANDIDATES
        idx, value = ir.pairs[p]
        observations = [plan.score(frame, p, idx, value, candidate) for frame in frames]
        baselines = [plan.score(frame, p, idx, value, P(0.0))[1] for frame in frames]
        for (obs, baseline) in zip(observations, baselines)
            @test obs[2] ≈ observations[1][2] atol=2e-15
            @test obs[3] ≈ observations[1][3] atol=2e-15
            # The source's Jacobian offset is the same for every candidate.
            @test obs[1] - baseline ≈ observations[1][1] - baselines[1] atol=2e-15
        end
    end
    plan.synchronize!(ir)
    @test all(isnan, state.source_midpoints)
end

@testset "scalar cells: the plan scores ScaleCentered sources and candidates as WarmupHMC does" begin
    # Two cells with a constant location and a raw log-scale coordinate each.
    state, ir = AC_EXT._scalar_centering_reparametrizer([3, 4], [1, 2], [0.7, 0.0], [1.0, 0.0])
    plan = AC_EXT._candidate_scoring_plan(state)
    for scales in ((-2.5, 0.4), (1.2, 3.0))
        check_scale_centered_scores(plan, ir, [scales..., 0.35, -1.4], [0.1, 0.2, -0.8, 1.3])
    end
    @test state.sources == [1.0, 0.0] && all(isnan, state.source_midpoints)
end

# The reporter's shape: two one-term blocks, here over seven lots and three sites.
const SC_LOTS = let rng = Xoshiro(0x7c452666)
    lot = repeat(1:7; inner=6)
    site = repeat(1:3; outer=14)
    x = randn(rng, 42)
    lot_effect, site_effect = 0.4 .* randn(rng, 7), 0.8 .* randn(rng, 3)
    y = [1.0 + 0.5 * x[i] + lot_effect[lot[i]] + site_effect[site[i]] + 0.3 * randn(rng)
         for i in 1:42]
    (; lot, site, x, y)
end

const SC_LOTS_SB = SBBRMI(@brm(SC_LOTS, begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 | lot) + (1 | site)
    y .~ Normal.(mu, sigma)
end); mod=@__MODULE__)

@testset "completion_warmup_mcmc(...; scale_centering = true) samples BRM's plan problem" begin
    cache = joinpath(tempdir(), "brm-adaptive-scale-centering")
    mkpath(cache)
    problem = StanBlocks.stan_instantiate(SC_LOTS_SB.model;
        path=joinpath(cache, string(hash(StanBlocks.stan_code(SC_LOTS_SB.model))) * ".stan"))
    problems = [adaptive_centering_problem(SC_LOTS_SB, problem, AutoEnzyme(); block_means=false) for _ in 1:3]
    wrapped = first(problems)
    @test WarmupHMC.candidate_scoring_plan(wrapped) isa WarmupHMC.CandidateScoringPlan
    ir = WarmupHMC.reparametrizer(wrapped)
    @test length(ir.pairs) == 10
    state = AC_EXT._centering_state(ir)
    before = WarmupHMC.reparam_sources(wrapped)

    # The plan scores the copy's sources and candidates as WarmupHMC does.
    x = 0.4 .* randn(Xoshiro(3), LogDensityProblems.dimension(problem))
    g = randn(Xoshiro(4), length(x))
    check_scale_centered_scores(WarmupHMC.candidate_scoring_plan(wrapped), ir, x, g)

    out = WarmupHMC.completion_warmup_mcmc([Xoshiro(71), Xoshiro(72), Xoshiro(73)], problems;
        n_draws=200, min_completed=3, scale_centering=true)
    @test out.completion.quorum_met
    @test length(out.results) == 3
    for r in out.results
        @test size(r.posterior_position, 2) >= 200
        @test all(isfinite, r.posterior_position)
        @test r.total_evaluation_counter > r.first_pass.total_evaluation_counter > 0
        @test first.(r.selected_centering) == first.(ir.pairs)
        @test all(c -> last(c) isa Union{WarmupHMC.PartiallyCentered,WarmupHMC.ScaleCentered},
                  r.selected_centering)
    end
    # The caller's problems, and their plans' states, hold their own pairs again.
    for p in problems
        @test WarmupHMC.reparam_sources(p) == before
        s = AC_EXT._centering_state(WarmupHMC.reparametrizer(p))
        @test s.sources == [last(q).source.c for q in WarmupHMC.reparametrizer(p).pairs]
        @test all(isnan, s.source_midpoints)
    end
    @test length(adaptive_centering_controls(wrapped, SC_LOTS_SB)) == 10
end
