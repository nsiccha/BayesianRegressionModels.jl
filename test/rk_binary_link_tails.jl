# RUN: RK_JAX_PYTHON=<Python with JAX> julia --project=test test/rk_binary_link_tails.jl
#
# A Bernoulli or Binomial must read the predictor even when the probability
# rounds to 1 at 3.7 (cloglog) or 9 (probit). An observed zero used to give
# -Inf there (snag `rk-cloglog-probi-13ea2885`).
#
# Oracle: the log probabilities written out in log space, and their derivatives.
include("rk_jax_parity.jl")
using ReactiveKernelsCpp
import LogExpFunctions, StatsFuns
const BRM = BayesianRegressionModels

cloglog(p) = log(-log1p(-p))
probit(p) = quantile(Normal(), p)

const TAIL_DATA = (; y=[0, 1, 0], k=[0, 1, 3], n=[3, 3, 3], cexpexp=[0.0, 0.0, 0.0])

const TAIL_MODELS = (
    (:cloglog, :y, d -> @brm d begin
        cloglog(p) ~ 1
        y .~ Bernoulli.(p)
    end),
    (:cloglog, :k, d -> @brm d begin
        cloglog(p) ~ 1
        k .~ Binomial.(n, p)
    end),
    (:probit, :y, d -> @brm d begin
        probit(p) ~ 1
        y .~ Bernoulli.(p)
    end),
    (:probit, :k, d -> @brm d begin
        probit(p) ~ 1
        k .~ Binomial.(n, p)
    end))

function log_tails(::Val{:cloglog}, eta)
    p = -expm1(-exp(eta))
    log(p), -exp(eta), exp(eta - exp(eta)) / p, -exp(eta)
end

function log_tails(::Val{:probit}, eta)
    lp, lq = logcdf(Normal(), eta), logccdf(Normal(), eta)
    ld = logpdf(Normal(), eta)
    lp, lq, exp(ld - lp), -exp(ld - lq)
end

function tail_reference(link, response, eta)
    one, zero, done, dzero = log_tails(Val(link), eta)
    successes = getproperty(TAIL_DATA, response)
    trials = response === :k ? TAIL_DATA.n : fill(1, length(successes))
    value = logpdf(Normal(), eta) + sum(zip(successes, trials)) do (s, m)
        log(binomial(m, s)) + s * one + (m - s) * zero
    end
    value, -eta + sum(s * done + (m - s) * dzero for (s, m) in zip(successes, trials))
end

@stestset "binary responses keep their tails under cloglog and probit" begin
    @test cdf(Normal(), 9.0) == 1.0
    for (link, response, build) in TAIL_MODELS
        @testset "$link $response" begin
            rk = RKBRMI(build(TAIL_DATA))
            problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
            for eta in (-9.0, -2.0, 0.3, 3.6, 3.7, 5.0, 9.0)
                value, gradient = LogDensityProblems.logdensity_and_gradient(problem, [eta])
                want, slope = tail_reference(link, response, eta)
                @test value ≈ want rtol=1e-10
                @test only(gradient) ≈ slope rtol=1e-8
            end
            # The predictor-scale densities used to stop C++ emission at _LOG_HALF_EPS.
            source = cpp_source(rk; want=:sampler, name=:binary_lp)
            @test occursin("binary_lp", string(source))
            check_model(rk; us=[[9.0], [0.3], [-9.0]])
        end
    end
end

const GATHER_DATA = (; x=[-1.0, 1.0], rows=[2, 1, 2], y=[0, 1, 0], z=[0.6, 0.3])

function check_gather(rk, link, us)
    data = GATHER_DATA
    plan = rk_bound_plan(rk)
    @test any(contains("brm_inv$(link).("), brm_fitted_state(rk).program)
    probability = prepare_query(rk.model, plan, (:p,))
    likelihood = prepare_query(rk.model, plan, :likelihood)
    for u in us
        eta = u[1] .+ u[2] .* data.x
        p = link === :probit ? cdf.(Normal(), eta) : -expm1.(-exp.(eta))
        @test Base.invokelatest(probability, u) ≈ p
        binary = sum(zip(data.y, eta[data.rows])) do (y, t)
            lp, lq, _, _ = log_tails(Val(link), t)
            y == 0 ? lq : lp
        end
        @test Base.invokelatest(likelihood, u) ≈ binary + sum(logpdf.(Normal.(p, 1), data.z))
    end
    @test occursin("gather_lp", string(cpp_source(rk; want=:sampler, name=:gather_lp)))
    check_model(rk; values=(:p,), us)
end

@stestset "a gather reads the probit predictor and a Normal reads the probability" begin
    rk = RKBRMI(@brm GATHER_DATA begin
        norminvcdf(p) ~ 1 + x
        q = p[rows]
        y .~ Bernoulli.(q)
        z .~ Normal.(p, 1.0)
    end)
    check_gather(rk, :probit, [[4.0, 5.0], [0.2, 0.5]])
end

@stestset "a gather reads the cloglog predictor and a Normal reads the probability" begin
    rk = RKBRMI(@brm GATHER_DATA begin
        cloglog(p) ~ 1 + x
        q = p[rows]
        y .~ Bernoulli.(q)
        z .~ Normal.(p, 1.0)
    end)
    # Both zeros read the second row. At eta = 4 each contributes -exp(4).
    @test -expm1(-exp(4.0)) == 1.0
    check_gather(rk, :cloglog, [[1.5, 2.5], [0.2, 0.5]])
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
    @test value ≈ first(tail_reference(:cloglog, :y, 4.0)) + logpdf(Normal(), 4.0) rtol=1e-10
    @test all(isfinite, gradient)
end

@stestset "emitted programs keep the name saved fits hold" begin
    @test BRM.brm_invcloglog === LogExpFunctions.cexpexp
    @test BRM.brm_invprobit === StatsFuns.normcdf
    for (link, response, build) in TAIL_MODELS
        state = brm_fitted_state(RKBRMI(build(TAIL_DATA)))
        @test any(contains("brm_inv$(link).($(link)_p)"), state.program)
        replay = RKBRMI(build(TAIL_DATA), state)
        @test replay.fitted.state.program == state.program
        density = prepare_query(replay.model, rk_bound_plan(replay), :sampler)
        @test Base.invokelatest(density, [9.0]) ≈ first(tail_reference(link, response, 9.0))
    end
end
