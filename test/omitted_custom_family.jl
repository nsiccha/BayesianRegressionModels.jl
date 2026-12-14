# An unbound statement whose law is a caller's observation family written as a
# function, an `@lpxf` family or a family token with an RK law, is an omitted
# response on both backends, as an unbound `y ~ Poisson(mu)` is
# (snag omitted-response-a662a449).
#
#   julia --startup-file=no --project=test test/omitted_custom_family.jl
#
# Before, BRM's shared preparation read `y ~ masked_poisson(mu, observed)` as a
# formula predictor whose term is the family call. SBBRMI recovered when it
# emitted the statement; RKBRMI's prior draws died with "predictor `y` term
# `masked_poisson(mu, observed)` references `mu`, which is not a raw data
# column".

using Test
using BayesianRegressionModels, StanBlocks, Distributions
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, LogDensityProblems
using DifferentiationInterface: AutoEnzyme
using SpecialFunctions: loggamma

const BRM = BayesianRegressionModels

# Counts with a per-row mean, scored on the rows marked observed: the shape of
# examples/EpiRenewal's `nb_cases`, with a Poisson law.
StanBlocks.@deffun begin
    @lhs @lpxf masked_poisson_lpmf(y::int[N], lambda::vector[N], observed::int[N])::real = begin
        lp = 0.0
        for i in 1:N
            if observed[i] == 1
                lp += poisson_lpmf(y[i], lambda[i])
            end
        end
        lp
    end
    masked_poisson_lpmfs(y::int[N], lambda::vector[N], observed::int[N])::vector[N] = begin
        lp::vector[N]
        for i in 1:N
            lp[i] = observed[i] == 1 ? poisson_lpmf(y[i], lambda[i]) : 0.0
        end
        lp
    end
    masked_poisson_rng(int[N], lambda::vector[N], observed::int[N])::int[N] = begin
        out::int[N]
        for i in 1:N
            out[i] = poisson_rng(lambda[i])
        end
        out
    end
end
function BRM._rk_observation_source!(definitions, bindings, entry, ::typeof(masked_poisson))
    lgamma = Symbol(entry, :_loggamma)
    push!(bindings, lgamma => loggamma)
    push!(definitions, :(ReactiveKernels.@kernel $entry(value, lambda, observed) = begin
        lp = observed == 1 ? value * log(lambda) - lambda - $lgamma(value + 1.0) : 0.0
        return lp
    end))
    :done
end

# A family token with an RK law and no Stan form.
function rk_counts end
function BRM._rk_observation_source!(definitions, bindings, entry, ::typeof(rk_counts))
    lgamma = Symbol(entry, :_loggamma)
    push!(bindings, lgamma => loggamma)
    push!(definitions, :(ReactiveKernels.@kernel $entry(value, lambda) = begin
        lp = value * log(lambda) - lambda - $lgamma(value + 1.0)
        return lp
    end))
    :done
end

const custom = @brm begin
    a ~ Normal(0, 1)
    mu = exp.(a .+ x)
    y ~ masked_poisson(mu, observed)
end
const rk_only = @brm begin
    a ~ Normal(0, 1)
    mu = exp.(a .+ x)
    y ~ rk_counts(mu)
end
const builtin = @brm begin
    a ~ Normal(0, 1)
    mu = exp.(a .+ x)
    y .~ Poisson.(mu)
end
const mixed = @brm begin
    a ~ Normal(0, 1)
    mu = exp.(a .+ x)
    y1 .~ Poisson.(mu)
    y2 ~ masked_poisson(mu, observed)
end
const mixed_builtin = @brm begin
    a ~ Normal(0, 1)
    mu = exp.(a .+ x)
    y1 .~ Poisson.(mu)
    y2 .~ Poisson.(mu)
end

const DATA = (; x=[0.1, 0.2, 0.3], observed=[1, 1, 1])     # no response
const MIXED = (; DATA..., y1=[1, 2, 3])
roles(brmi) = Dict(op.name => op.role for op in BRM._brm_prepare_program(brmi).operations)

@testset "a registered family is a law, a formula function is not" begin
    @test BRM._brm_stan_observation_family(masked_poisson)
    @test BRM._rk_observation_family(masked_poisson)
    @test !BRM._brm_stan_observation_family(rk_counts)
    @test BRM._rk_observation_family(rk_counts)
    for f in (exp, log, +, *, Normal, Poisson)
        @test !BRM._brm_observation_family(f)
    end
    @test roles(custom(DATA))[:y] === :parameter
    @test roles(rk_only(DATA))[:y] === :parameter
    @test roles(custom((; DATA..., y=[2, 0, 5])))[:y] === :observation
    @test roles(mixed(MIXED))[:y2] === :parameter
end

# The same check as test/rk_prior_draws.jl's "the RK-native prior plan
# classifies as the Stan declaration plan does", on the caller's family.
@testset "the RK prior plan classifies the caller's family as the Stan plan does" begin
    for (label, brmi) in ("omitted" => custom(DATA), "bound and omitted" => mixed(MIXED))
        @testset "$label" begin
            sb = SBBRMI(brmi; mod=@__MODULE__)
            triage = BRM._sb_observation_triage(sb)
            @test isempty(BRM._rk_conditioned_names(BRM._brm_rk_plan(brmi))) == (triage.bound == 0)
            responses = BRM._rk_omitted_responses(brmi)
            @test Set(responses) == Set(t for t in triage.unbound if !occursin('.', string(t)))
            @test !isempty(responses)
            if triage.bound == 0
                plan = generative_plan(sb)
                @test responses == Tuple(d.target for d in plan.declarations
                    if d.role === :observation && isempty(d.context))
            end
        end
    end
end

@testset "RK prior draws of a caller's family match a Distributions family's" begin
    reference = RKBRMI(builtin(DATA))
    expected = rk_draw_values(reference, rk_prior_draws(reference, 8; seed=1), (:a, :mu))
    replay_design = (; x=[1.0, 2.0], observed=[1, 0])
    expected_replay = rk_draw_values(reprocess(reference, replay_design),
        rk_prior_draws(reference, 8; seed=1), (:mu,)).mu
    for model in (custom, rk_only)
        prior = RKBRMI(model(DATA))
        @test isempty(BRM._rk_conditioned_names(prior.plan))
        @test BRM._rk_omitted_column(prior.plan.columns[:y])
        draws = rk_prior_draws(prior, 8; seed=1)
        values = rk_draw_values(prior, draws, (:a, :mu))
        @test values.a == expected.a
        @test values.mu == expected.mu
        @test rk_draw_values(reprocess(prior, replay_design), draws, (:mu,)).mu == expected_replay
    end
end

@testset "a bound response fits beside an omitted caller-family response" begin
    ad_backend = AutoEnzyme(; mode=Enzyme.Reverse)
    fit = RKBRMI(mixed(MIXED))
    reference = RKBRMI(mixed_builtin(MIXED))
    @test BRM._rk_layout_coordinate_names(fit) == [:a]
    problem = rk_logdensity_problem(fit; ad_backend)
    reference_problem = rk_logdensity_problem(reference; ad_backend)
    for u in ([-0.4], [0.3])
        @test LogDensityProblems.logdensity(problem, u) ≈
            LogDensityProblems.logdensity(reference_problem, u)
    end
    U = [-0.4 0.3]
    @test rk_draw_values(fit, rk_generated_draws(fit, U; seed=3), (:mu,)).mu ==
        rk_draw_values(reference, rk_generated_draws(reference, U; seed=3), (:mu,)).mu
end

# SBBRMI draws the omitted response through the family's `_rng`, as it did
# before: the classification moved, the emitted program did not.
const SB_CODE = StanBlocks.stan_code(SBBRMI(custom(DATA); mod=@__MODULE__))
@testset "SBBRMI forward-simulates the caller's family through its _rng" begin
    flat = replace(SB_CODE, r"\s+" => "")
    @test occursin("parameters{}", flat)
    @test occursin("array[observed_n]inty=masked_poisson_int_rng(observed_n,mu,observed);", flat)
    @test occursin("array[observed_n]inty_gen=y;", flat)
    @test StanBlocks.stanc_check(SB_CODE; warn_pedantic=false).ok
end

# A declared value shape (brm-use "Whole-vector and matrix events") keeps the
# family's own Stan statement. Declared last: it changes this family for the
# rest of the session.
BRM.brm_distribution_type(::typeof(masked_poisson)) = Distributions.DiscreteUnivariateDistribution
@testset "a declared value shape keeps the family's own Stan statement" begin
    @test StanBlocks.stan_code(SBBRMI(custom(DATA); mod=@__MODULE__)) == SB_CODE
    prior = RKBRMI(custom(DATA))
    @test isempty(BRM._rk_conditioned_names(prior.plan))
    @test BRM._rk_omitted_column(prior.plan.columns[:y])
    reference = RKBRMI(builtin(DATA))
    @test rk_draw_values(prior, rk_prior_draws(prior, 8; seed=1), (:a,)).a ==
        rk_draw_values(reference, rk_prior_draws(reference, 8; seed=1), (:a,)).a
end
