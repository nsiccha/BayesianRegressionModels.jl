# `Beta` responses whose shapes are computed from model values, and `mi(y)`
# responses that score only their observed rows, on RKBRMI (todo 0i3j2qt).
# The checks hold whichever route plans a model. The full normalized log
# density, prior and Jacobian included, is compared with plain
# Distributions.jl, and the Enzyme reverse gradient with central differences of
# that independent calculation.
#
#     julia --project=test test/rk_beta_values.jl [testset substring ...]
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using LogExpFunctions: logistic, logit
using StatsFuns: normcdf

probit(p) = quantile(Normal(), p)

# Each predictor of a model reads its own column: two predictors on one design
# share a coefficient block, named for the design rather than the predictor.
const ROWS = (;
    x=[-1.0, -0.5, 0.0, 0.5, 1.0, 1.5],
    z=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    w=[0.3, -0.2, 0.1, 0.4, -0.5, 0.2],
    n=[1, 2, 1, 2, 1, 2],
    prop=[0.2, 0.7, 0.4, 0.6, 0.3, 0.8],
)

# The linear predictor `name ~ 1 + column` and the log density of its two
# `Normal(0, 1)` coefficients. A linked predictor's name carries its link.
function linear(names, u, name, column)
    intercept, slope = (u[coordinate(names, Symbol("pop_", name, ".beta_pop.", k))] for k in 1:2)
    intercept .+ slope .* column, logpdf(Normal(), intercept) + logpdf(Normal(), slope)
end

# A scalar `name ~ law` on (0, Inf), sampled on the log scale.
function positive(names, u, name, law)
    v = u[coordinate(names, name)]
    exp(v), logpdf(law, exp(v)) + v
end

# Two points away from the origin, with `at` fixing the coordinates a model
# needs inside its support.
function points(names, at)
    n = length(names)
    map((fill(0.13, n), collect(range(-0.4, 0.5; length=n)))) do u
        for (name, value) in at
            u[coordinate(names, name)] = value
        end
        u
    end
end

# `oracle(names, u)` is the model's log density written with Distributions.jl.
# `roundtrip=false` skips only the printed-source replay, whose fixed probes
# include the origin: these models have a nonpositive `Beta` shape there.
function check_density(oracle, brmi, ncoordinates; at=(), roundtrip=true)
    backend = RKBRMI(brmi)
    roundtrip && check_rk_source_roundtrip(backend)
    problem = rk_logdensity_problem(backend; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    names = coordinate_names(backend.model.layout)
    @test length(names) == ncoordinates
    for u in points(names, at)
        value, gradient = check_consumer_point(problem, u, v -> oracle(names, v))
        @test isfinite(value)
        @test all(isfinite, gradient)
    end
end

beta_rows(a, b) = logpdf.(Beta.(a, b), ROWS.prop)

@stestset "Beta with one concentration" begin
    # A sampled concentration.
    check_density((@brm ROWS begin
        logit(mu) ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        kappa ~ Gamma(2.0, 1000.0)
        prop .~ Beta.(mu * kappa, (1 .- mu) * kappa)
    end), 3) do names, u
        eta, prior = linear(names, u, :logit_mu, ROWS.x)
        kappa, kappa_prior = positive(names, u, :kappa, Gamma(2.0, 1000.0))
        mu = logistic.(eta)
        prior + kappa_prior + sum(beta_rows(mu .* kappa, (1 .- mu) .* kappa))
    end
    # A literal concentration, with the factors in either order.
    check_density((@brm ROWS begin
        logit(mu) ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        prop .~ Beta.(10.0 * mu, (1 .- mu) * 10.0)
    end), 2) do names, u
        eta, prior = linear(names, u, :logit_mu, ROWS.x)
        mu = logistic.(eta)
        prior + sum(beta_rows(10.0 .* mu, 10.0 .* (1 .- mu)))
    end
    # A modeled concentration, with the factors in either order.
    function modeled(names, u)
        eta, prior = linear(names, u, :logit_mu, ROWS.x)
        log_kappa, kappa_prior = linear(names, u, :log_kappa, ROWS.z)
        mu, kappa = logistic.(eta), exp.(log_kappa)
        prior + kappa_prior + sum(beta_rows(mu .* kappa, (1 .- mu) .* kappa))
    end
    check_density(modeled, (@brm ROWS begin
        logit(mu) ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        log(kappa) ~ 1 + z
        effect(kappa, Intercept) ~ Normal(0, 1)
        effect(kappa, z) ~ Normal(0, 1)
        prop .~ Beta.(mu .* kappa, (1 .- mu) .* kappa)
    end), 4)
    check_density(modeled, (@brm ROWS begin
        logit(mu) ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        log(kappa) ~ 1 + z
        effect(kappa, Intercept) ~ Normal(0, 1)
        effect(kappa, z) ~ Normal(0, 1)
        prop .~ Beta.(kappa .* mu, kappa .* (1 .- mu))
    end), 4)
end

@stestset "Beta under frequency weights" begin
    check_density((@brm ROWS begin
        logit(mu) ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        kappa ~ Gamma(2.0, 1000.0)
        prop .~ weighted.(Beta.(mu * kappa, (1 .- mu) * kappa), fweights(n))
    end), 3) do names, u
        eta, prior = linear(names, u, :logit_mu, ROWS.x)
        kappa, kappa_prior = positive(names, u, :kappa, Gamma(2.0, 1000.0))
        mu = logistic.(eta)
        prior + kappa_prior + sum(ROWS.n .* beta_rows(mu .* kappa, (1 .- mu) .* kappa))
    end
end

@stestset "Beta with another link on the mean or the concentration" begin
    check_density((@brm ROWS begin
        probit(mu) ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        kappa ~ Gamma(2.0, 1000.0)
        prop .~ Beta.(mu * kappa, (1 .- mu) * kappa)
    end), 3) do names, u
        eta, prior = linear(names, u, :probit_mu, ROWS.x)
        kappa, kappa_prior = positive(names, u, :kappa, Gamma(2.0, 1000.0))
        mu = normcdf.(eta)
        prior + kappa_prior + sum(beta_rows(mu .* kappa, (1 .- mu) .* kappa))
    end
    # An identity-linked concentration is positive only where the predictor is
    # (ReactiveKernelsPPL snag build-an-unslice-416d6602).
    check_density((@brm ROWS begin
        logit(mu) ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        kappa ~ 1 + z
        effect(kappa, Intercept) ~ Normal(0, 1)
        effect(kappa, z) ~ Normal(0, 1)
        prop .~ Beta.(mu .* kappa, (1 .- mu) .* kappa)
    end), 4; at=(Symbol("pop_kappa.beta_pop.1") => 4.0,), roundtrip=false) do names, u
        eta, prior = linear(names, u, :logit_mu, ROWS.x)
        kappa, kappa_prior = linear(names, u, :kappa, ROWS.z)
        mu = logistic.(eta)
        prior + kappa_prior + sum(beta_rows(mu .* kappa, (1 .- mu) .* kappa))
    end
    check_density((@brm ROWS begin
        logit(mu) ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        logit(kappa) ~ 1 + z
        effect(kappa, Intercept) ~ Normal(0, 1)
        effect(kappa, z) ~ Normal(0, 1)
        prop .~ Beta.(mu .* kappa, (1 .- mu) .* kappa)
    end), 4) do names, u
        eta, prior = linear(names, u, :logit_mu, ROWS.x)
        logit_kappa, kappa_prior = linear(names, u, :logit_kappa, ROWS.z)
        mu, kappa = logistic.(eta), logistic.(logit_kappa)
        prior + kappa_prior + sum(beta_rows(mu .* kappa, (1 .- mu) .* kappa))
    end
end

@stestset "Beta shapes outside the mean and concentration form" begin
    # Each position has its own concentration.
    check_density((@brm ROWS begin
        logit(mu) ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        kappa ~ Gamma(2.0, 1000.0)
        kappa2 ~ Gamma(2.0, 1000.0)
        prop .~ Beta.(mu * kappa, (1 .- mu) * kappa2)
    end), 4) do names, u
        eta, prior = linear(names, u, :logit_mu, ROWS.x)
        kappa, kappa_prior = positive(names, u, :kappa, Gamma(2.0, 1000.0))
        kappa2, kappa2_prior = positive(names, u, :kappa2, Gamma(2.0, 1000.0))
        mu = logistic.(eta)
        prior + kappa_prior + kappa2_prior +
            sum(beta_rows(mu .* kappa, (1 .- mu) .* kappa2))
    end
    # A sum in the first position.
    check_density((@brm ROWS begin
        logit(mu) ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        kappa ~ Gamma(2.0, 1000.0)
        prop .~ Beta.(mu .+ kappa, (1 .- mu) * kappa)
    end), 3) do names, u
        eta, prior = linear(names, u, :logit_mu, ROWS.x)
        kappa, kappa_prior = positive(names, u, :kappa, Gamma(2.0, 1000.0))
        mu = logistic.(eta)
        prior + kappa_prior + sum(beta_rows(mu .+ kappa, (1 .- mu) .* kappa))
    end
    # `logistic` written at the use site applies on top of the link's inverse.
    check_density((@brm ROWS begin
        logit(mu) ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        kappa ~ Gamma(2.0, 1000.0)
        prop .~ Beta.(logistic.(mu) * kappa, (1 .- logistic.(mu)) * kappa)
    end), 3) do names, u
        eta, prior = linear(names, u, :logit_mu, ROWS.x)
        kappa, kappa_prior = positive(names, u, :kappa, Gamma(2.0, 1000.0))
        p = logistic.(logistic.(eta))
        prior + kappa_prior + sum(beta_rows(p .* kappa, (1 .- p) .* kappa))
    end
    # The mean stands in for the concentration.
    check_density((@brm ROWS begin
        logit(mu) ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        prop .~ Beta.(mu .* mu, (1 .- mu) .* mu)
    end), 2) do names, u
        eta, prior = linear(names, u, :logit_mu, ROWS.x)
        mu = logistic.(eta)
        prior + sum(beta_rows(mu .* mu, (1 .- mu) .* mu))
    end
    # The complement reads the concentration, so `kappa` must stay below one.
    check_density((@brm ROWS begin
        logit(mu) ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        log(kappa) ~ 1 + z
        effect(kappa, Intercept) ~ Normal(0, 1)
        effect(kappa, z) ~ Normal(0, 1)
        prop .~ Beta.(mu .* kappa, (1 .- kappa) .* kappa)
    end), 4; at=(Symbol("pop_log_kappa.beta_pop.1") => -1.0,), roundtrip=false) do names, u
        eta, prior = linear(names, u, :logit_mu, ROWS.x)
        log_kappa, kappa_prior = linear(names, u, :log_kappa, ROWS.z)
        mu, kappa = logistic.(eta), exp.(log_kappa)
        prior + kappa_prior + sum(beta_rows(mu .* kappa, (1 .- kappa) .* kappa))
    end
    # The complement reads a third predictor, which must stay below one.
    check_density((@brm ROWS begin
        logit(mu) ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        log(kappa) ~ 1 + z
        effect(kappa, Intercept) ~ Normal(0, 1)
        effect(kappa, z) ~ Normal(0, 1)
        log(extra) ~ 1 + w
        effect(extra, Intercept) ~ Normal(0, 1)
        effect(extra, w) ~ Normal(0, 1)
        prop .~ Beta.(mu .* kappa, (1 .- extra) .* kappa)
    end), 6; at=(Symbol("pop_log_extra.beta_pop.1") => -1.0,), roundtrip=false) do names, u
        eta, prior = linear(names, u, :logit_mu, ROWS.x)
        log_kappa, kappa_prior = linear(names, u, :log_kappa, ROWS.z)
        log_extra, extra_prior = linear(names, u, :log_extra, ROWS.w)
        mu, kappa, extra = logistic.(eta), exp.(log_kappa), exp.(log_extra)
        prior + kappa_prior + extra_prior +
            sum(beta_rows(mu .* kappa, (1 .- extra) .* kappa))
    end
end

# An unread `mi(y)` has no coordinate for its missing entry: row 2 contributes
# nothing, and the other rows keep their own predictor values.
const OBSERVED = [1, 3, 4, 5, 6]

@stestset "mi(y) scores the observed rows" begin
    data = (; ROWS.x, ROWS.z, y=[0.5, missing, 0.1, 0.9, 1.4, 1.1])
    check_density((@brm data begin
        mu ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        s ~ Exponential(1)
        mi(y) .~ Normal.(mu, s)
    end), 3) do names, u
        mu, prior = linear(names, u, :mu, ROWS.x)
        s, s_prior = positive(names, u, :s, Exponential(1))
        prior + s_prior + sum(logpdf(Normal(mu[i], s), data.y[i]) for i in OBSERVED)
    end
    check_density((@brm data begin
        mu ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        log(s) ~ 1 + z
        effect(s, Intercept) ~ Normal(0, 1)
        effect(s, z) ~ Normal(0, 1)
        mi(y) .~ Normal.(mu, s)
    end), 4) do names, u
        mu, prior = linear(names, u, :mu, ROWS.x)
        log_s, s_prior = linear(names, u, :log_s, ROWS.z)
        prior + s_prior + sum(logpdf(Normal(mu[i], exp(log_s[i])), data.y[i]) for i in OBSERVED)
    end
    check_density((@brm data begin
        log(mu) ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        mi(y) .~ Gamma.(2.0, mu / 2.0)
    end), 2) do names, u
        log_mu, prior = linear(names, u, :log_mu, ROWS.x)
        prior + sum(logpdf(Gamma(2.0, exp(log_mu[i]) / 2.0), data.y[i]) for i in OBSERVED)
    end
    unit = (; ROWS.x, y=[0.2, missing, 0.7, 0.3, 0.6, 0.5])
    check_density((@brm unit begin
        logit(mu) ~ 1 + x
        effect(mu, Intercept) ~ Normal(0, 1)
        effect(mu, x) ~ Normal(0, 1)
        mi(y) .~ Beta.(mu * 5.0, (1 .- mu) * 5.0)
    end), 2) do names, u
        eta, prior = linear(names, u, :logit_mu, ROWS.x)
        mu = logistic.(eta)
        prior + sum(logpdf(Beta(5.0 * mu[i], 5.0 * (1 - mu[i])), unit.y[i]) for i in OBSERVED)
    end
end
