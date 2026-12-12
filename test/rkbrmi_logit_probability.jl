# test/rkbrmi_logit_probability.jl — on RKBRMI, a beta-binomial or beta whose
# mean is the logistic of a predictor stays exact at large |x| (BRM snag
# betabinomial2-af-14b00c0f, ReactiveKernels snags rk-stable-rewrit-f6a60366
# and rk-0-1-409-logis-00ccd623).
#
#     julia --startup-file=no --project=test test/rkbrmi_logit_probability.jl
#
# `BetaBinomial2(n, p, phi)` and a written `Beta(mu * k, (1 - mu) * k)` form
# their second shape from `1 - p`. BRM emits that natural spelling to
# ReactiveKernelsPPL, and ReactiveKernels' stable rewrites compute
# `1 - logistic(x)` from `x` itself: for a mean with a covariate from 0.1.409,
# and for a scalar mean (every intercept-only model) and a predictor that adds
# a group effect gathered per row from 0.1.414. Before, these densities lost
# accuracy from x ≈ 20 and were -Inf from x ≈ 37, where `1 - logistic(x)`
# rounds to zero. Densities and Enzyme Reverse gradients are compared with
# 512-bit references. This is the RK twin of test/sbbrmi_logit_probability.jl.
#
# The models with a covariate or a group effect have more coordinates than
# the intercept. Those sit at 0 (slope 0, group offsets 0), so every row's
# predictor is the intercept x and the same one-coordinate reference applies:
# the other coordinates' priors are constant in x.
#
# Shape laws stay exact through |x| = 700; from |x| ≈ 745 a shape itself
# underflows to zero, so those points are not checked. Binomial and Bernoulli
# (BRM fuses them with a logit mean to BinomialLogit / BernoulliLogit) are the
# controls and are checked through ±800.

using Test
using BayesianRegressionModels
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, LogDensityProblems
using DifferentiationInterface: AutoEnzyme
using SpecialFunctions: loggamma

const BRM = BayesianRegressionModels

const PHI = 20.0
const KAPPA = 5.0
const DATA = (; y=[3, 30, 0, 57, 1], n=[10, 60, 12, 57, 400], PHI_=PHI,
    z=[0, 1, 1, 0, 1], prop=[0.2, 0.7, 0.4, 0.6, 0.3], KAPPA_=KAPPA,
    x=[0.3, -0.2, 0.5, 0.1, -0.4], district=["a", "b", "c"], pos=[1, 2, 3, 1, 2])

# Exact log densities of the intercept x (the linear predictor), up to an
# x-free constant, under the Normal(0, 1000) prior every model below puts on it.
setprecision(BigFloat, 512)
prior(x) = -x^2 / (2 * big(1000.0)^2)
logsig(x) = -log1p(exp(-x))
rising(a, k) = sum(log(a + i) for i in 0:k-1; init=big(0.0))
function exact_betabinomial(x::BigFloat)
    a = PHI / (1 + exp(-x)); b = PHI / (1 + exp(x))
    prior(x) + sum(rising(a, y) + rising(b, n - y) - rising(big(PHI), n)
        for (y, n) in zip(DATA.y, DATA.n))
end
exact_binomial(x::BigFloat) = prior(x) +
    sum(y * logsig(x) + (n - y) * logsig(-x) for (y, n) in zip(DATA.y, DATA.n))
exact_bernoulli(x::BigFloat) = prior(x) +
    sum(z == 1 ? logsig(x) : logsig(-x) for z in DATA.z)
function exact_beta(x::BigFloat)
    k = big(KAPPA)
    a = k / (1 + exp(-x)); b = k / (1 + exp(x))
    prior(x) + sum((a - 1) * log(big(v)) + (b - 1) * log1p(-big(v)) -
        (loggamma(a) + loggamma(b) - loggamma(k)) for v in DATA.prop)
end
exact_gradient(f, x) = (h = big(1e-30); (f(x + h) - f(x - h)) / (2h))

const MODERATE = (2.0, -2.0, 10.0, -10.0, 20.0, -20.0, 30.0, -30.0, 36.0,
    37.0, -37.0, 40.0, -40.0, 100.0, -100.0, 700.0, -700.0)
const EXTREME = (745.0, -745.0, 800.0, -800.0)

const AD = AutoEnzyme(; mode=Enzyme.Reverse)

# Each case: name, builder, exact density, points, and the intercept's
# coordinate name (`nothing` for a model whose one coordinate it is).
const CASES = [
    ("assigned p = logistic(eta) into BetaBinomial2", (@brm begin
        eta ~ 1
        effect(eta, Intercept) ~ Normal(0, 1000)
        p = logistic(eta)
        y .~ BetaBinomial2.(n, p, PHI_)
    end), exact_betabinomial, MODERATE, nothing),
    ("linked BetaBinomial2", (@brm begin
        logit(p) ~ 1
        effect(p, Intercept) ~ Normal(0, 1000)
        y .~ BetaBinomial2.(n, p, PHI_)
    end), exact_betabinomial, MODERATE, nothing),
    ("linked BetaBinomial2, literal precision", (@brm begin
        logit(p) ~ 1
        effect(p, Intercept) ~ Normal(0, 1000)
        y .~ BetaBinomial2.(n, p, 20.0)
    end), exact_betabinomial, MODERATE, nothing),
    ("inline BetaBinomial2", (@brm begin
        eta ~ 1
        effect(eta, Intercept) ~ Normal(0, 1000)
        y .~ BetaBinomial2.(n, logistic(eta), PHI_)
    end), exact_betabinomial, MODERATE, nothing),
    ("written 1 - mu in Beta shapes", (@brm begin
        logit(mu) ~ 1
        effect(mu, Intercept) ~ Normal(0, 1000)
        prop .~ Beta.(mu .* KAPPA_, (1 .- mu) .* KAPPA_)
    end), exact_beta, MODERATE, nothing),
    ("covariate: eta ~ 1 + x; p = logistic.(eta) into BetaBinomial2", (@brm begin
        eta ~ 1 + x
        effect(eta, Intercept) ~ Normal(0, 1000)
        effect(eta, x) ~ Normal(0, 1000)
        p = logistic.(eta)
        y .~ BetaBinomial2.(n, p, PHI_)
    end), exact_betabinomial, MODERATE, "pop_eta.beta_pop.1"),
    ("group gather: p = logistic.(when + place[pos]) into BetaBinomial2", (@brm begin
        place ~ 0 + (1 | district)
        when ~ 1 + x
        effect(when, Intercept) ~ Normal(0, 1000)
        effect(when, x) ~ Normal(0, 1000)
        p = logistic.(when + place[pos])
        y .~ BetaBinomial2.(n, p, PHI_)
    end), exact_betabinomial, MODERATE, "pop_when.beta_pop.1"),
    ("group gather: mu = logistic.(when + place[pos]) in Beta shapes", (@brm begin
        place ~ 0 + (1 | district)
        when ~ 1 + x
        effect(when, Intercept) ~ Normal(0, 1000)
        effect(when, x) ~ Normal(0, 1000)
        mu = logistic.(when + place[pos])
        prop .~ Beta.(mu .* KAPPA_, (1 .- mu) .* KAPPA_)
    end), exact_beta, MODERATE, "pop_when.beta_pop.1"),
    ("control: linked Binomial", (@brm begin
        logit(p) ~ 1
        effect(p, Intercept) ~ Normal(0, 1000)
        y .~ Binomial.(n, p)
    end), exact_binomial, (MODERATE..., EXTREME...), nothing),
    ("control: linked Bernoulli", (@brm begin
        logit(p) ~ 1
        effect(p, Intercept) ~ Normal(0, 1000)
        z .~ Bernoulli.(p)
    end), exact_bernoulli, (MODERATE..., EXTREME...), nothing),
]

@testset "RKBRMI logit-mean shape laws" begin
@testset "$name" for (name, builder, exact, points, coordinate) in CASES
    rk = RKBRMI(builder(DATA))
    problem = rk_logdensity_problem(rk; ad_backend=AD)
    dimension = LogDensityProblems.dimension(problem)
    index = if coordinate === nothing
        @test dimension == 1
        1
    else
        names = string.(coordinate_names(rk.model.layout))
        @test coordinate in names
        findfirst(==(coordinate), names)
    end
    at(x) = (u = zeros(dimension); u[index] = x;
        (lp, gradient) = LogDensityProblems.logdensity_and_gradient(problem, u);
        (lp, gradient[index]))
    lp0 = first(at(0.0))
    exact0 = exact(big(0.0))
    for x in points
        lp, gradient = at(x)
        reference = Float64(exact(big(x)) - exact0)
        reference_gradient = Float64(exact_gradient(exact, big(x)))
        @test isapprox(lp - lp0, reference; rtol=1e-12, atol=1e-9)
        @test isapprox(gradient, reference_gradient; rtol=1e-10)
    end
end
end
