# An infinite bound leaves a response's side open, as `nothing` does and as in
# `Distributions.truncated`: `truncated.(Normal.(mu, 1), 0.5, Inf)`. SBBRMI
# refused it ("bound `Inf` must be backed by observed data"), and a `@plate` cell
# with one did not transpile. RKBRMI refused a literal lower `-Inf` in a formula and
# dropped an impossible bound, a lower `Inf`: it fitted the law without it.
#
# Oracles: the Stan program of the same model written with `nothing`, and the
# density of each model from Distributions alone, on compiled Stan and on RKBRMI.
#
# Infinite entries of a bound column are in `infinite_censoring_bounds.jl` and
# `rk_infinite_censoring_bounds.jl`; here one stands beside a literal bound.
#
# Run: julia --startup-file=no --project=test test/open_response_bounds.jl [filter...]

include(joinpath(@__DIR__, "rk_consumer_support.jl"))

module OpenResponseBounds
using BayesianRegressionModels, Distributions, StanBlocks
model(statements...) = brm(Expr(:block, :(mu ~ 1 + x), :(effect(mu, Intercept) ~ Normal(0, 1)),
    :(effect(mu, x) ~ Normal(0, 1)), statements...); mod=@__MODULE__)
cell(statements...) = model(Expr(:macrocall, Symbol("@plate"), LineNumberNode(0),
    Expr(:for, :(i = eachindex(mu)), Expr(:block, statements...))))
end
const ORB = OpenResponseBounds

const X = [-1.0, 0.0, 1.0, 2.0]
const DATA = (; x=X, y=[0.6, 0.9, 0.7, 1.4], z=[0.6, 0.9, 1.4, 1.1], w=[0.7, 1.2, 0.8, 1.9],
    v=[0.4, 1.1, 0.9, 1.7], r=[0.2, -0.4, 1.3, 2.2],
    lo=[0.5, -Inf, 0.5, -Inf], hi=[Inf, 1.5, Inf, 2.0], k=[1, 2, 1, 3], code=[1, 2, 2, 1])
stan_program(model; data=DATA) = stan_code(SBBRMI(model(data); mod=ORB, total_groups=()))

# The log density of a model whose rows add `rows(i, Normal(mu[i], 1))`.
oracle(rows) = u -> sum(logpdf.(Normal(0, 1), u)) +
    sum(rows(i, Normal(u[1] + u[2] * X[i], 1.0)) for i in eachindex(X))
const POINTS = ([0.3, 0.2], [-0.6, 0.8])

function check_stan(model, name, density)
    stan = consumer_stan(model, name; mod=ORB).model
    for u in POINTS
        value, gradient = BridgeStan.log_density_gradient(stan, u; propto=false)
        @test value ≈ density(u) rtol=1e-10
        @test all(isfinite, gradient)
    end
end
function check_rk(model, density)
    _, problem = consumer_problem(model)
    for u in POINTS
        check_consumer_point(problem, u, density)
    end
end

const LAW = :(Normal.(mu, 1.0))
@stestset "an infinite bound writes the Stan program of `nothing`" begin
    response(law) = ORB.model(:(y .~ $law))
    for wrapper in (:truncated, :censored)
        @testset "$wrapper" begin
            for (infinite, open) in (
                    :($wrapper.($LAW, 0.6, Inf)) => :($wrapper.($LAW, 0.6, nothing)),
                    :($wrapper.($LAW, -Inf, 1.4)) => :($wrapper.($LAW, nothing, 1.4)),
                    :($wrapper.($LAW; lower=0.6, upper=Inf)) => :($wrapper.($LAW; lower=0.6)),
                    :($wrapper.($LAW; lower=-Inf, upper=1.4)) => :($wrapper.($LAW; upper=1.4)),
                    :($wrapper.($LAW, lo, Inf)) => :($wrapper.($LAW, lo, nothing)),
                    # Open on both sides, the law is its base law.
                    :($wrapper.($LAW, -Inf, Inf)) => LAW)
                @test stan_program(response(infinite)) == stan_program(response(open))
            end
        end
    end
    # Weights stay on a law that is open on both sides.
    weighted(law) = response(:(weighted.($law, fweights(k))))
    for (infinite, open) in (
            :(truncated.($LAW, 0.5, Inf)) => :(truncated.($LAW, 0.5, nothing)),
            :(truncated.($LAW, -Inf, Inf)) => LAW, :(censored.($LAW, -Inf, Inf)) => LAW)
        @test stan_program(weighted(infinite)) == stan_program(weighted(open))
    end
end

@stestset "an infinite bound on `family_by` writes the Stan program of `nothing`" begin
    by_row = :(family_by.(code, $LAW, Normal.(mu, 2.0)))
    response(law) = ORB.model(:(y .~ $law))
    parameter(law) = ORB.model(:(s ~ $law), :(y .~ Normal.(mu, s)))
    chosen = :(family_by(2, Gamma(2.0, 1.0), Normal(0, 2)))
    for (build, infinite, open) in (
            (response, :(truncated.($by_row, 0.5, Inf)), :(truncated.($by_row, 0.5, nothing))),
            (response, :(truncated.($by_row, -Inf, 2.0)), :(truncated.($by_row, nothing, 2.0))),
            (response, :(censored.($by_row, 0.6, Inf)), :(censored.($by_row, 0.6, nothing))),
            (parameter, :(truncated($chosen, 0.5, Inf)), :(truncated($chosen, 0.5, nothing))),
            # A bound of one law.
            (response, :(family_by.(code, truncated.($LAW, 0.5, Inf), $LAW)),
                :(family_by.(code, truncated.($LAW, 0.5, nothing), $LAW))),
            (response, :(family_by.(code, censored.($LAW, -Inf, Inf), $LAW)),
                :(family_by.(code, $LAW, $LAW))),
            (parameter, :(family_by(2, Gamma(2.0, 1.0), truncated(Normal(0, 2), 0.5, Inf))),
                :(family_by(2, Gamma(2.0, 1.0), truncated(Normal(0, 2), 0.5, nothing)))))
        @test stan_program(build(infinite)) == stan_program(build(open))
    end
end

@stestset "an infinite bound in a cell writes the Stan program of `nothing`" begin
    cell(law) = ORB.cell(:(y[i] ~ $law))
    law = :(Normal(mu[i], 1.0))
    for wrapper in (:truncated, :censored)
        @testset "$wrapper" begin
            for (infinite, open) in (
                    :($wrapper($law, 0.6, Inf)) => :($wrapper($law, 0.6, nothing)),
                    :($wrapper($law, -Inf, 1.4)) => :($wrapper($law, nothing, 1.4)),
                    :($wrapper($law; lower=0.6, upper=Inf)) => :($wrapper($law; lower=0.6)),
                    :($wrapper($law; lower=-Inf, upper=1.4)) => :($wrapper($law; upper=1.4)),
                    :($wrapper(normal, mu[i], 1.0; lower=0.6, upper=Inf)) =>
                        :($wrapper(normal, mu[i], 1.0; lower=0.6)),
                    :($wrapper($law, -Inf, Inf)) => law,
                    :($wrapper(normal, mu[i], 1.0; lower=-Inf, upper=Inf)) => :(normal(mu[i], 1.0)))
                @test stan_program(cell(infinite)) == stan_program(cell(open))
            end
        end
    end
end

@stestset "a response open above has the density of its one bound" begin
    model = ORB.model(:(y .~ truncated.($LAW, 0.5, Inf)), :(z .~ censored.($LAW, 0.6, Inf)),
        :(w .~ truncated.($LAW, 0.5, hi)))(DATA)
    density = oracle((i, d) -> logpdf(truncated(d, 0.5, nothing), DATA.y[i]) +
        logpdf(censored(d, 0.6, nothing), DATA.z[i]) +
        logpdf(truncated(d, 0.5, DATA.hi[i]), DATA.w[i]))
    check_stan(model, "open-response-above", density)
    check_rk(model, density)
end

@stestset "a response open below has the density of its one bound" begin
    model = ORB.model(:(y .~ truncated.($LAW, -Inf, 2.0)), :(z .~ censored.($LAW, -Inf, 1.4)),
        :(w .~ truncated.($LAW, lo, 2.0)),
        # RKBRMI plans a Gamma response on another path than a Gaussian one.
        :(v .~ truncated.(Gamma.(2.0, exp.(mu)), -Inf, 2.0)),
        :(r .~ weighted.(truncated.($LAW, -Inf, Inf), fweights(k))))(DATA)
    density = oracle((i, d) -> logpdf(truncated(d, nothing, 2.0), DATA.y[i]) +
        logpdf(censored(d, nothing, 1.4), DATA.z[i]) +
        logpdf(truncated(d, DATA.lo[i], 2.0), DATA.w[i]) +
        logpdf(truncated(Gamma(2.0, exp(mean(d))), nothing, 2.0), DATA.v[i]) +
        DATA.k[i] * logpdf(d, DATA.r[i]))
    check_stan(model, "open-response-below", density)
    check_rk(model, density)
end

@stestset "a cell's open sides have the density of its one bound" begin
    model = ORB.cell(:(y[i] ~ truncated(Normal(mu[i], 1.0), 0.5, Inf)),
        :(z[i] ~ censored(Normal(mu[i], 1.0); lower=-Inf, upper=1.4)),
        :(w[i] ~ truncated(Normal(mu[i], 1.0), 0.5, hi[i])))(DATA)
    density = oracle((i, d) -> logpdf(truncated(d, 0.5, nothing), DATA.y[i]) +
        logpdf(censored(d, nothing, 1.4), DATA.z[i]) +
        logpdf(truncated(d, 0.5, DATA.hi[i]), DATA.w[i]))
    check_stan(model, "open-response-cell", density)
    check_rk(model, density)
end

# A lower bound of `Inf` or an upper one of `-Inf` leaves no values: no open side.
# RKBRMI built several of these laws, with a density of `-Inf` everywhere.
const EMPTY_BELOW = "lower bound is `Inf`, which leaves no values"
const EMPTY_ABOVE = "upper bound is `-Inf`, which leaves no values"
rk_backend(model) = RKBRMI(model(DATA))

@stestset "the other infinity is refused" begin
    by_row = :(family_by.(code, $LAW, Normal.(mu, 2.0)))
    for wrapper in (:truncated, :censored), backend in (stan_program, rk_backend)
        for law in (LAW, :(Gamma.(2.0, exp.(mu))), by_row)
            response(law) = ORB.model(:(v .~ $law))
            for (bounded, message) in (
                    :($wrapper.($law, Inf, nothing)) => EMPTY_BELOW,
                    :($wrapper.($law, nothing, -Inf)) => EMPTY_ABOVE,
                    :($wrapper.($law; lower=Inf)) => EMPTY_BELOW,
                    :($wrapper.($law; lower=0.1, upper=-Inf)) => EMPTY_ABOVE)
                @test_throws message backend(response(bounded))
            end
        end
        # The name of the response is in the message.
        @test_throws "`v`" backend(ORB.model(:(v .~ $wrapper.($LAW, Inf, nothing))))
        # The data need not hold the response.
        for law in (LAW, :(Gamma.(2.0, exp.(mu))))
            @test_throws EMPTY_ABOVE backend(ORB.model(
                :(absent .~ $wrapper.($law, nothing, -Inf))))
        end
        # Weights do not hide the bound.
        @test_throws EMPTY_BELOW backend(ORB.model(
            :(v .~ weighted.($wrapper.($LAW, Inf, nothing), fweights(k)))))
        # A bound of one law of a `family_by`.
        for (first_law, message) in (:($wrapper.($LAW, Inf, nothing)) => EMPTY_BELOW,
                :($wrapper.($LAW, nothing, -Inf)) => EMPTY_ABOVE)
            @test_throws message backend(ORB.model(
                :(v .~ family_by.(code, $first_law, Normal.(mu, 2.0)))))
        end
        # In a cell, by position and by keyword.
        law = :(Normal(mu[i], 1.0))
        for (bounded, message) in (:($wrapper($law; lower=Inf)) => EMPTY_BELOW,
                :($wrapper($law, Inf, nothing)) => EMPTY_BELOW,
                :($wrapper($law; upper=-Inf)) => EMPTY_ABOVE,
                :($wrapper($law, 0.1, -Inf)) => EMPTY_ABOVE)
            @test_throws message backend(ORB.cell(:(y[i] ~ $bounded)))
        end
    end
end
