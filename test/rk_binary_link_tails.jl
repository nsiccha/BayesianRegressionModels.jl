# RUN: julia --project=test test/rk_binary_link_tails.jl
#
# RKBRMI scores a Bernoulli or Binomial under a cloglog link from the linear
# predictor, as it does under logit. It called a copy of the inverse link, which
# ReactiveKernelsPPL does not recognise, so the response read the rounded
# probability: `1 - exp(-exp(3.7))` is 1 in Float64, and an observed 0 there had
# log density -Inf instead of `-exp(3.7) = -40.447` (snag
# `rk-cloglog-probi-13ea2885`).
#
# Oracle: the log probabilities written out in log space, and their derivatives.
using Test, BayesianRegressionModels, Distributions, LogDensityProblems
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsCpp, Enzyme
using DifferentiationInterface: AutoEnzyme
import LogExpFunctions
const BRM = BayesianRegressionModels
include(joinpath(@__DIR__, "testset_filter.jl"))

cloglog(p) = log(-log1p(-p))

const TAIL_DATA = (; y=[0, 1, 0], k=[0, 1, 3], n=[3, 3, 3], cexpexp=[0.0, 0.0, 0.0])

const TAIL_MODELS = (
    ("Bernoulli", :y, d -> @brm d begin
        cloglog(p) ~ 1
        y .~ Bernoulli.(p)
    end),
    ("Binomial", :k, d -> @brm d begin
        cloglog(p) ~ 1
        k .~ Binomial.(n, p)
    end))

# The log density of the intercept and the response, and its derivative.
function tail_reference(response, eta)
    one, zero = log(-expm1(-exp(eta))), -exp(eta)
    done, dzero = exp(eta - exp(eta)) / -expm1(-exp(eta)), -exp(eta)
    successes = getproperty(TAIL_DATA, response)
    trials = response === :k ? TAIL_DATA.n : fill(1, length(successes))
    value = logpdf(Normal(), eta) + sum(zip(successes, trials)) do (s, m)
        log(binomial(m, s)) + s * one + (m - s) * zero
    end
    value, -eta + sum(s * done + (m - s) * dzero for (s, m) in zip(successes, trials))
end

@stestset "binary responses keep their tails under cloglog" begin
    for (label, response, build) in TAIL_MODELS
        @testset "$label" begin
            rk = RKBRMI(build(TAIL_DATA))
            problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
            # 1 - p rounds to 0 from 3.7.
            for eta in (-2.0, 0.3, 3.6, 3.7, 5.0, 9.0)
                value, gradient = LogDensityProblems.logdensity_and_gradient(problem, [eta])
                want, slope = tail_reference(response, eta)
                @test value ≈ want rtol=1e-10
                @test only(gradient) ≈ slope rtol=1e-8
            end
            # The predictor-scale densities used to stop C++ emission at _LOG_HALF_EPS.
            source = cpp_source(rk; want=:sampler, name=:cloglog_lp)
            @test occursin("cloglog_lp", string(source))
        end
    end
end

@stestset "a data column named as the inverse link does not replace it" begin
    rk = RKBRMI(@brm TAIL_DATA begin
        cloglog(p) ~ 1 + cexpexp
        y .~ Bernoulli.(p)
    end)
    problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    @test LogDensityProblems.dimension(problem) == 2
    # The column is zero, so its coefficient adds only its own prior.
    value, gradient = LogDensityProblems.logdensity_and_gradient(problem, [4.0, 4.0])
    @test value ≈ first(tail_reference(:y, 4.0)) + logpdf(Normal(), 4.0) rtol=1e-10
    @test all(isfinite, gradient)
end

@stestset "emitted programs keep the name saved fits hold" begin
    rk = RKBRMI(@brm TAIL_DATA begin
        cloglog(p) ~ 1
        y .~ Bernoulli.(p)
    end)
    # The name BRM wrote before is now the function RKPPL recognises, so a
    # state, checkpoint or printed program of an earlier BRM is still this one.
    @test any(contains("brm_invcloglog.(cloglog_p)"), brm_fitted_state(rk).program)
    @test BRM.brm_invcloglog === LogExpFunctions.cexpexp
end
