# A response's `family_by` with a `truncated` or `censored` law:
#     y .~ family_by.(code, truncated.(Normal.(mu, 1), 0.5, nothing), Normal.(mu, 1))
# RKBRMI built it. SBBRMI refused it ("truncated is missing `lpxf_expr`").
#
# Oracle: the density of each row's own law from Distributions alone, on compiled
# Stan and on RKBRMI. Stan's draws are compared with the law's bounds.
#
# Run: julia --startup-file=no --project=test test/family_by_bounded_laws.jl [filter...]

include(joinpath(@__DIR__, "rk_consumer_support.jl"))

module FamilyByBoundedLaws
using BayesianRegressionModels, Distributions, StanBlocks
model(statements...) = brm(Expr(:block, :(mu ~ 1 + x), :(effect(mu, Intercept) ~ Normal(0, 1)),
    :(effect(mu, x) ~ Normal(0, 1)), statements...); mod=@__MODULE__)
cell(statements...) = model(Expr(:macrocall, Symbol("@plate"), LineNumberNode(0),
    Expr(:for, :(i = eachindex(mu)), Expr(:block, statements...))))
end
const FBL = FamilyByBoundedLaws

const X = [-1.0, 0.0, 1.0, 2.0]
const POINTS = ([0.3, 0.2], [-0.6, 0.8])
stan_program(model, data) = stan_code(SBBRMI(model(data); mod=FBL, total_groups=()))

# The log density of a model whose row `i` adds `row(i, mu[i])`.
oracle(row) = u -> sum(logpdf.(Normal(0, 1), u)) +
    sum(row(i, u[1] + u[2] * X[i]) for i in eachindex(X))

function check_stan(model, name, density)
    stan = consumer_stan(model, name; mod=FBL).model
    for u in POINTS
        value, gradient = BridgeStan.log_density_gradient(stan, u; propto=false)
        @test value ≈ density(u) rtol=1e-10
        step = 1e-5
        numeric = [(density(u .+ step .* e) - density(u .- step .* e)) / 2step
            for e in ([1.0, 0.0], [0.0, 1.0])]
        @test gradient ≈ numeric rtol=1e-7
    end
end

function check_both(model, name, density)
    check_stan(model, name, density)
    _, problem = consumer_problem(model)
    foreach(u -> check_consumer_point(problem, u, density), POINTS)
end

const DATA = (; x=X, code=[1, 2, 2, 1], k=[1, 2, 1, 3], y=[0.6, -0.9, 0.2, 1.4],
    z=[2.4, 0.9, 1.4, -1.1], w=[0.7, 1.2, 0.8, 1.9], c=[0.5, 0.5, 2.6, 1.5],
    lo=[0.5, 3.0, 3.0, 0.1], hi=[9.0, 0.1, 0.1, 2.0])

const DATA_ABOVE = (; x=X, code=[1, 2, 2, 1], y=[0.6, -0.9, 0.2, 1.4])

@stestset "continuous laws with their own bounds" begin
    model = FBL.model(
        :(y .~ family_by.(code, truncated.(Normal.(mu, 1.0), 0.5, nothing), Normal.(mu, 1.0))),
        :(z .~ family_by.(code, Normal.(mu, 2.0), truncated.(Gamma.(2.0, exp.(mu)); upper=2.0))),
        # Bounds from data. Law 2 owns rows 2 and 3, whose bounds are out of order.
        :(w .~ family_by.(code, truncated.(Normal.(mu, 1.0), lo, hi), LogNormal.(mu, 1.0))),
        # Rows at both limits, and a row of law 2 outside them.
        :(c .~ family_by.(code, censored.(Normal.(mu, 1.0), 0.5, 1.5), Normal.(mu, 1.0))))(DATA)
    pick(i, a, b) = DATA.code[i] == 1 ? a : b
    check_both(model, "family-by-bounded-continuous", oracle() do i, m
        logpdf(pick(i, truncated(Normal(m, 1), 0.5, nothing), Normal(m, 1)), DATA.y[i]) +
        logpdf(pick(i, Normal(m, 2), truncated(Gamma(2, exp(m)), nothing, 2.0)), DATA.z[i]) +
        (DATA.code[i] == 1 ? logpdf(truncated(Normal(m, 1), DATA.lo[i], DATA.hi[i]), DATA.w[i]) :
            logpdf(LogNormal(m, 1), DATA.w[i])) +
        logpdf(pick(i, censored(Normal(m, 1), 0.5, 1.5), Normal(m, 1)), DATA.c[i])
    end)
end

const COUNTS = (; x=X, code=[1, 2, 2, 1], k=[1, 2, 1, 3], y=[1, 0, 3, 4], z=[2, 5, 1, 0],
    w=[1, 0, 9, 5])

@stestset "count laws with their own bounds" begin
    model = FBL.model(
        # A count of zero is excluded by the lower bound 1, which is included.
        :(y .~ family_by.(code, truncated.(Poisson.(exp.(mu)), 1, nothing), Poisson.(exp.(mu)))),
        :(z .~ family_by.(code, Poisson.(exp.(mu)), truncated.(Poisson.(exp.(mu)), 1, 5))),
        :(w .~ weighted.(family_by.(code, censored.(Poisson.(exp.(mu)), 1, 5),
            Poisson.(exp.(mu))), fweights(k))))(COUNTS)
    pick(i, a, b) = COUNTS.code[i] == 1 ? a : b
    check_both(model, "family-by-bounded-counts", oracle() do i, m
        logpdf(pick(i, truncated(Poisson(exp(m)), 1, nothing), Poisson(exp(m))), COUNTS.y[i]) +
        logpdf(pick(i, Poisson(exp(m)), truncated(Poisson(exp(m)), 1, 5)), COUNTS.z[i]) +
        COUNTS.k[i] * logpdf(pick(i, censored(Poisson(exp(m)), 1, 5), Poisson(exp(m))), COUNTS.w[i])
    end)
end

const OPEN = (; DATA..., lo=[0.5, 3.0, 3.0, -Inf], hi=[Inf, 0.1, 0.1, 2.0])

@stestset "one score type across open and closed rows" begin
    for base in (Normal(0.25, 1.1), Poisson(1.7)),
            (lo, hi) in ((-Inf, Inf), (-Inf, 4.0), (0.0, Inf), (1.0, 4.0))
        law = @inferred BRM._rk_family_by_truncated(base, lo, hi)
        expected = truncated(base, lo, hi)
        for f in (logpdf, cdf, ccdf, logcdf, logccdf)
            @test (@inferred f(law, 2.0)) ≈ f(expected, 2.0)
        end
        outer = @inferred BRM._rk_family_by_truncated(law, 1.0, 3.0)
        @test (@inferred logpdf(outer, 2.0)) ≈ logpdf(truncated(expected, 1.0, 3.0), 2.0)
    end
end

@stestset "open sides, count tails and two truncations" begin
    nb2(m, phi) = NegativeBinomial(phi, phi / (phi + m))
    data = (; OPEN..., n=[1, 5, 1, 0], b=[1.4, 0.2, 0.7, 0.9])
    model = FBL.model(
        :(w .~ family_by.(code, truncated.(Normal.(mu, 1.0), lo, hi), LogNormal.(mu, 1.0))),
        :(n .~ family_by.(code, Poisson.(exp.(mu)),
            truncated.(NegativeBinomial2.(exp.(mu), 1.5), 1, 5))),
        :(b .~ truncated.(family_by.(code, truncated.(Normal.(mu, 1.0), nothing, 1.5),
            Normal.(mu, 1.0)), 0.1, nothing)))(data)
    check_both(model, "family-by-bounded-stan", oracle() do i, m
        d = data.code[i] == 1 ? truncated(Normal(m, 1), nothing, 1.5) : Normal(m, 1)
        logpdf(truncated(d, 0.1, nothing), data.b[i]) + (data.code[i] == 1 ?
            logpdf(truncated(Normal(m, 1), data.lo[i], data.hi[i]), data.w[i]) +
                logpdf(Poisson(exp(m)), data.n[i]) :
            logpdf(LogNormal(m, 1), data.w[i]) +
                logpdf(truncated(nb2(exp(m), 1.5), 1, 5), data.n[i]))
    end)
end

@stestset "count probabilities and both NegativeBinomial2 parameters" begin
    for (d, base) in ((NegativeBinomial2(1.0, 1.5), NegativeBinomial(1.5, 0.6)),
                      (BetaBinomial2(7, 0.25, 4.0), BetaBinomial(7, 1.0, 3.0))),
            f in (cdf, ccdf, logcdf, logccdf), k in (0, 2, 3.5)
        @test f(d, k) ≈ f(base, k)
    end
    model = brm(quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        y .~ family_by.(code, truncated.(NegativeBinomial2.(exp(a), exp(b)), 0, 5),
            censored.(NegativeBinomial2.(exp(a), exp(b)), 1, 4))
    end; mod=FBL)
    data = (; code=[1, 2, 2, 1], y=[0, 1, 4, 3])
    function density(u)
        m, phi = exp.(u)
        d = NegativeBinomial(phi, phi / (phi + m))
        sum(logpdf.(Normal(), u)) + sum(logpdf(data.code[i] == 1 ?
            truncated(d, 0, 5) : censored(d, 1, 4), data.y[i]) for i in eachindex(data.y))
    end
    _, problem = consumer_problem(model(data))
    foreach(u -> check_consumer_point(problem, u, density), POINTS)
    unsupported = FBL.model(:(y .~ family_by.(code,
        truncated.(HurdlePoisson.(exp.(mu), 0.2), 1, 5), Poisson.(exp.(mu)))))
    @test_throws "needs a CDF" RKBRMI(unsupported(COUNTS))
end

# An outer bound reads the CDF of the truncated law, not of its base law.
@stestset "a bound around a truncated law" begin
    laws = :(family_by.(code, truncated.(Normal.(mu, 1.0), 0.5, 3.0), Normal.(mu, 1.0)))
    above = :(family_by.(code, truncated.(Normal.(mu, 1.0), 0.5, nothing), Normal.(mu, 1.0)))
    counts = :(family_by.(code, truncated.(Poisson.(exp.(mu)), 1, nothing), Poisson.(exp.(mu))))
    data = (; x=X, code=[1, 2, 2, 1], a=[1.4, -0.3, 1.4, 0.8],
        c=[0.6, 0.2, 1.1, 0.9], ends=[1.0, 0.9, 1.6, 2.5], n=[1, 0, 2, 4])
    model = FBL.model(:(a .~ censored.($laws, nothing, 1.4)),
        :(c .~ interval_censored.($above, ends)),
        :(n .~ censored.($counts, nothing, 4)))(data)
    law(i, bounded, base) = data.code[i] == 1 ? bounded : base
    check_both(model, "family-by-bounded-outer", oracle() do i, m
        d = Normal(m, 1)
        logpdf(censored(law(i, truncated(d, 0.5, 3.0), d), nothing, 1.4), data.a[i]) +
        Distributions.logdiffcdf(law(i, truncated(d, 0.5, nothing), d), data.ends[i], data.c[i]) +
        logpdf(censored(law(i, truncated(Poisson(exp(m)), 1, nothing), Poisson(exp(m))),
            nothing, 4), data.n[i])
    end)
    @test_throws "law 1 is `censored`" stan_program(FBL.model(:(a .~ truncated.(
        family_by.(code, censored.(Normal.(mu, 1.0), 0.5, nothing), Normal.(mu, 1.0)),
        nothing, 1.4))), data)
    # Open on both sides, a wrapper is no bound around the censored law.
    clamped = :(family_by.(code, censored.(Normal.(mu, 1.0), 0.5, nothing), Normal.(mu, 1.0)))
    for wrapper in (:truncated, :censored)
        @test stan_program(FBL.model(:(y .~ $wrapper.($clamped, -Inf, Inf))), DATA_ABOVE) ==
            stan_program(FBL.model(:(y .~ $clamped)), DATA_ABOVE)
    end
    # A law open on both sides is its base law, so an outer bound may go around it.
    plain = :(family_by.(code, Normal.(mu, 1.0), Normal.(mu, 2.0)))
    open = :(family_by.(code, censored.(Normal.(mu, 1.0), -Inf, Inf), Normal.(mu, 2.0)))
    for bounded in (law -> :(truncated.($law, -2.0, nothing)), law -> :(censored.($law, nothing, 1.4)),
            law -> :(interval_censored.($law, 3.0)))
        @test stan_program(FBL.model(:(y .~ $(bounded(open)))), DATA_ABOVE) ==
            stan_program(FBL.model(:(y .~ $(bounded(plain)))), DATA_ABOVE)
    end
    # An impossible side is named first.
    for law in (:(truncated.($clamped, Inf, nothing)), :(truncated.(family_by.(code,
            censored.(Normal.(mu, 1.0), Inf, nothing), Normal.(mu, 1.0)), 0.1, nothing)))
        @test_throws "which leaves no values" stan_program(FBL.model(:(y .~ $law)), DATA_ABOVE)
    end
end

# A row that an outer wrapper makes an event need only meet its law's bounds.
@stestset "events that reach outside a law's bounds" begin
    above = :(family_by.(code, truncated.(Normal.(mu, 1.0), 0.5, nothing), Normal.(mu, 1.0)))
    inside = :(family_by.(code, truncated.(Normal.(mu, 1.0), 0.5, 2.0), Normal.(mu, 1.0)))
    counts = :(family_by.(code, truncated.(Poisson.(exp.(mu)), 1, nothing), Poisson.(exp.(mu))))
    data = (; x=X, code=[1, 2, 2, 1],
        # Row 1 is the interval (0.2, 1.1] on a law from 0.5; row 4 of `b` holds all its mass.
        a=[0.2, 0.2, 1.1, 0.9], ends=[1.1, 0.9, 1.6, 2.5], b=[0.2, 0.4, 1.1, 0.1],
        tops=[1.1, 0.9, 1.6, 2.5],
        # Censored above at 0.2: certain for law 1, an event for law 2.
        c=[0.2, 0.2, -0.3, 0.2],
        # Censored below at 2.5, past the end of law 1.
        d=[2.5, 2.5, 3.0, 2.5],
        # The count 1 on (0, 1], and (0, 3].
        n=[0, 0, 2, 0], counts=[1, 1, 4, 3])
    model = FBL.model(:(a .~ interval_censored.($above, ends)),
        :(b .~ interval_censored.($inside, tops)),
        :(c .~ censored.($above, nothing, 0.2)), :(d .~ censored.($inside, 2.5, nothing)),
        :(n .~ interval_censored.($counts, counts)))
    row(i, m) = begin
        first_law = data.code[i] == 1
        d, p = Normal(m, 1), Poisson(exp(m))
        from, between = first_law ? (truncated(d, 0.5, nothing), truncated(d, 0.5, 2.0)) : (d, d)
        Distributions.logdiffcdf(from, data.ends[i], data.a[i]) +
        Distributions.logdiffcdf(between, data.tops[i], data.b[i]) +
        (data.c[i] == 0.2 ? logccdf(from, 0.2) : logpdf(from, data.c[i])) +
        (data.d[i] == 2.5 ? logcdf(between, 2.5) : logpdf(between, data.d[i])) +
        log(sum(pdf(first_law ? truncated(p, 1, nothing) : p, k)
            for k in data.n[i]+1:data.counts[i]))
    end
    check_both(model(data), "family-by-bounded-events", oracle(row))
    # An event without mass under the law is refused, with its row and law.
    stan(law; y, more...) = stan_program(FBL.model(:(y .~ $law)), (; data..., y, more...))
    @test_throws "row 1 of `y` observes the interval (0.1, 0.4]" stan(
        :(interval_censored.($above, u)); y=[0.1, 0.1, 0.1, 0.1], u=[0.4, 0.4, 0.4, 1.1])
    @test_throws "row 4 of `y` observes a value up to 0.3" stan(
        :(censored.($above, 0.3, nothing)); y=[0.6, 0.3, 0.3, 0.3])
    @test_throws "row 1 of `y` observes a value from 2.5" stan(
        :(censored.($inside, nothing, 2.5)); y=[2.5, 2.5, 0.3, 0.6])
    @test_throws "row 1 of `y` observes the interval (2.0, 3.0]" stan(
        :(interval_censored.($inside, 3.0)); y=[2.0, 2.0, 2.0, 0.1])
    # Counts reach their bounds: (0, 1] has mass on a law from 1, (-1, 0] has none.
    @test_throws "row 1 of `y` observes the interval (-1, 0]" stan(
        :(interval_censored.($counts, u)); y=[-1, -1, 1, 1], u=[0, 0, 2, 2])
    # Exact values keep their refusal, also inside an outer `truncated` and `weighted`,
    # and beside the censored rows of an outer `censored`.
    y = [0.2, 0.9, 0.9, 0.9]
    for law in (:(truncated.($above, 0.1, nothing)), :(weighted.($above, fweights(k))),
            :(censored.($above, nothing, 0.9)))
        @test_throws "outside its bounds, the first in row 1" stan(law; y, k=[1, 2, 1, 3])
    end
    @test_throws "discrete lower bounds must be integers" stan(:(censored.(family_by.(code,
        truncated.(Poisson.(exp.(mu)), 0.5, nothing), Poisson.(exp.(mu))), nothing, 4)); y=[1, 2, 3, 4])
end

@stestset "bounded laws in a cell" begin
    # One vector of rows per cell.
    laws = (:(y[i] ~ family_by(code[i], truncated(Normal(m, 1.0), 0.5, nothing), Normal(m, 1.0))),
        :(w[i] ~ family_by(code[i], truncated(Normal(m, 1.0); lower=lo[i], upper=hi[i]),
            LogNormal(m, 1.0))),
        :(c[i] ~ family_by(code[i], censored(Normal(m, 1.0), 0.5, 1.5), Normal(m, 1.0))),
        :(n[i] ~ family_by(code[i], truncated(Poisson(exp.(m)), 1, nothing), Poisson(exp.(m)))))
    cells(v) = [v[1:3], v[4:4]]
    flat = (; OPEN..., n=COUNTS.y)
    data = map(cells, flat)
    model = brm(Expr(:block, :(a ~ Normal(0, 1)), :(b ~ Normal(0, 1)),
        Expr(:macrocall, Symbol("@plate"), LineNumberNode(0), Expr(:for, :(i = eachindex(y)),
            Expr(:block, :(m = a .+ b .* x[i]), laws...)))); mod=FBL)
    law(i, bounded, base) = flat.code[i] == 1 ? bounded : base
    check_both(model(data), "family-by-bounded-cell", oracle() do i, m
        d = Normal(m, 1)
        logpdf(law(i, truncated(d, 0.5, nothing), d), flat.y[i]) +
        (flat.code[i] == 1 ? logpdf(truncated(d, flat.lo[i], flat.hi[i]), flat.w[i]) :
            logpdf(LogNormal(m, 1), flat.w[i])) +
        logpdf(law(i, censored(d, 0.5, 1.5), d), flat.c[i]) +
        logpdf(law(i, truncated(Poisson(exp(m)), 1, nothing), Poisson(exp(m))), flat.n[i])
    end)
    # One number per cell, on Stan.
    program(law) = stan_program(FBL.cell(
        :(y[i] ~ family_by(code[i], $law, Normal(mu[i], 1.0)))), DATA)
    @test program(:(truncated(Normal(mu[i], 1.0), 0.5, Inf))) ==
        program(:(truncated(Normal(mu[i], 1.0), 0.5, nothing)))
    @test program(:(truncated(Normal(mu[i], 1.0), -Inf, Inf))) == program(:(Normal(mu[i], 1.0)))
    @test_throws "which leaves no values" program(:(truncated(Normal(mu[i], 1.0), Inf, nothing)))
    clamped = :(family_by(code[i], censored(Normal(mu[i], 1.0); lower=0.5), Normal(mu[i], 1.0)))
    @test_throws "law 1 is `censored`" stan_program(
        FBL.cell(:(y[i] ~ truncated($clamped; upper=1.5))), DATA)
    @test stan_program(FBL.cell(:(y[i] ~ truncated($clamped; lower=-Inf, upper=Inf))), DATA) ==
        stan_program(FBL.cell(:(y[i] ~ $clamped)), DATA)
    outer(law) = stan_program(FBL.cell(:(y[i] ~ truncated(
        family_by(code[i], $law, Normal(mu[i], 1.0)); upper=1.5))), DATA)
    @test outer(:(censored(Normal(mu[i], 1.0), -Inf, Inf))) == outer(:(Normal(mu[i], 1.0)))
    @test_throws "which leaves no values" outer(:(censored(Normal(mu[i], 1.0); lower=Inf)))
    @test_throws "which leaves no values" stan_program(
        FBL.cell(:(y[i] ~ truncated($clamped; upper=-Inf))), DATA)
    # A repeated side, which only an `Expr` can hold.
    for first_bound in (Inf, 0.1, :nothing), sides in (:lower, :upper)
        twice = Expr(:call, :truncated, Expr(:parameters, Expr(:kw, sides, first_bound),
            Expr(:kw, sides, 0.5)), :(Normal(mu[i], 1.0)))
        @test_throws "repeats `$sides`" program(twice)
        @test_throws "repeats `$sides`" stan_program(FBL.cell(:(y[i] ~ $twice)), DATA)
    end
end

@stestset "one number per cell and dotted laws" begin
    plain = FBL.cell(:(y[i] ~ family_by(code[i], Normal(mu[i], 2.0), Normal(mu[i], 1.0))))
    dotted = FBL.cell(:(y[i] .~ family_by.(code[i], Normal.(mu[i], 2.0), Normal.(mu[i], 1.0))))
    @test stan_program(plain, DATA) == stan_program(dotted, DATA)
    density = oracle((i, m) -> logpdf(Normal(m, DATA.code[i] == 1 ? 2 : 1), DATA.y[i]))
    check_both(plain(DATA), "family-by-scalar-cell", density)
    _, problem = consumer_problem(dotted(DATA))
    foreach(u -> check_consumer_point(problem, u, density), POINTS)
    @test_throws "outside 1:2" RKBRMI(plain((; DATA..., code=[1, 2, 0, 1])))

    # Each law call is scalar in a row. Its arguments can still be broadcasts.
    cell(law) = brm(quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        @plate for i in eachindex(y)
            m = a .+ b .* x[i]
            $law
        end
    end; mod=FBL)
    nested = cell(:(y[i] ~ family_by(code[i], truncated(Normal(m, 1.0), lo[i], hi[i]),
        LocationScale(m, exp.(m), TDist(4.0)))))
    broadcast = cell(:(y[i] .~ family_by.(code[i], truncated.(Normal.(m, 1.0), lo[i], hi[i]),
        LocationScale.(m, exp.(m), TDist.(4.0)))))
    data = map(v -> [v[1:3], v[4:4]], OPEN)
    @test stan_program(nested, data) == stan_program(broadcast, data)
    # Row 2 does not use law 1 until its code changes.
    bad = (; data..., lo=[[0.5, Inf, Inf], [-Inf]])
    @test RKBRMI(broadcast(bad)) isa RKBRMI
    @test_throws "lower bound `lo` in cell 1, row 2" RKBRMI(
        broadcast((; bad..., code=[[1, 1, 2], [1]])))
    check_both(broadcast(data), "family-by-dotted-cell", oracle() do i, m
        d = OPEN.code[i] == 1 ? truncated(Normal(m, 1), OPEN.lo[i], OPEN.hi[i]) :
            LocationScale(m, exp(m), TDist(4.0))
        logpdf(d, OPEN.y[i])
    end)
end

@stestset "only a selected row needs a possible bound" begin
    for (side, bad) in ((:lower, Inf), (:upper, -Inf))
        bounds(value) = side === :lower ? (value, :nothing) : (:nothing, value)
        model = FBL.model(:(y .~ family_by.(code,
            truncated.(Poisson.(exp.(mu)), $(bounds(:limit)...)), Poisson.(exp.(mu)))))
        cell = FBL.cell(:(y[i] ~ family_by(code[i],
            truncated(Poisson(exp(mu[i])), $(bounds(:(limit[i]))...)), Poisson(exp(mu[i])))))
        data = (; x=X, y=[1, 2, 3, 4], limit=fill(bad, 4))
        @test RKBRMI(model((; data..., code=2))) isa RKBRMI
        for build in (model, cell)
            @test RKBRMI(build((; data..., code=fill(2, 4)))) isa RKBRMI
            @test_throws "$side bound `limit` in row 4" RKBRMI(
                build((; data..., code=[2, 2, 2, 1])))
        end
    end
end

@stestset "integer count bounds stored in Real columns" begin
    for wrapper in (:truncated, :censored), lower in (true, false)
        low, high = lower ? (:limit, :nothing) : (:nothing, :limit)
        bounded = :($wrapper.(Poisson.(exp.(mu)), $low, $high))
        for law in (bounded, :(family_by.(code, $bounded, Poisson.(exp.(mu)))))
            model = FBL.model(:(y .~ $law))
            n = lower ? 1 : 4
            data = (; x=X, y=[1, 2, 3, 4], code=[2, 2, 2, 1], limit=fill(n, 4))
            wide = (; data..., limit=Real[n, n, n, n])
            @test stan_program(model, wide) == stan_program(model, data)
            @test RKBRMI(model(wide)) isa RKBRMI
        end
    end
end

@stestset "one program for every code, and draws inside the bounds" begin
    model = FBL.model(
        :(y .~ family_by.(code, truncated.(Normal.(mu, 1.0), 0.5, 1.5), Normal.(mu, 0.1))))
    data(code) = (; x=X, y=[0.6, 0.9, 0.7, 1.4], code)
    @test stan_program(model, data([1, 2, 2, 1])) == stan_program(model, data([2, 1, 1, 2]))
    problem = consumer_stan(model(data([1, 1, 1, 2])), "family-by-bounded-draws"; mod=FBL)
    names = BridgeStan.param_names(problem.model; include_gq=true)
    rows = [findfirst(==("y_gen.$i"), names) for i in 1:4]
    rng = BridgeStan.StanRNG(problem.model, 1)
    draws = reduce(hcat, BridgeStan.param_constrain(problem.model, [-4.0, 0.0];
        include_gq=true, rng)[rows] for _ in 1:200)
    # The base law of rows 1 to 3 lies near -4; row 4 is that law, unbounded.
    @test all(0.5 .<= draws[1:3, :] .<= 1.5)
    @test all(<(0), draws[4, :])
end

@stestset "a bound that does not fit is refused by name" begin
    stan(law; data...) = stan_program(FBL.model(:(y .~ $law)), merge(DATA, (; data...)))
    bounded = :(family_by.(code, truncated.(Normal.(mu, 1.0), 0.5, nothing), Normal.(mu, 1.0)))
    # Only the rows of the law count: row 2 is outside its bounds and has law 2.
    @test stan(bounded) isa String
    @test_throws "values outside its bounds" stan(bounded; code=[1, 1, 2, 1])
    @test_throws "`y`" stan(bounded; code=[1, 1, 2, 1])
    @test_throws "lower bounds must not exceed upper bounds" stan(
        :(family_by.(code, truncated.(Normal.(mu, 1.0), 2.0, 1.0), Normal.(mu, 1.0))))
    # A law without rows is never evaluated: neither its order nor its support counts,
    # for numbers and columns alike. A bound without values stays an error.
    reversed = :(family_by.(code, truncated.(Normal.(mu, 1.0), 2.0, 1.0), Normal.(mu, 1.0)))
    columns = :(family_by.(code, truncated.(Normal.(mu, 1.0), high, low), Normal.(mu, 1.0)))
    ends = (; high=fill(2.0, 4), low=fill(1.0, 4))
    for (law, unused) in ((reversed, 2), (reversed, fill(2, 4)), (columns, 2), (columns, fill(2, 4)))
        @test stan(law; ends..., code=unused) isa String
        @test_throws "lower bounds must not exceed upper bounds" stan(law; ends..., code=1)
        @test_throws "lower bounds must not exceed upper bounds" stan(law; ends..., code=[2, 2, 2, 1])
    end
    @test_throws "which leaves no values" stan(:(family_by.(code,
        truncated.(Normal.(mu, 1.0), Inf, nothing), Normal.(mu, 1.0))); code=2)
    # So do a wrong type and a wrong length: the program reads the whole column.
    count_law(bound) = :(family_by.(code,
        truncated.(Poisson.(exp.(mu)), $bound, nothing), Poisson.(exp.(mu))))
    y = [1, 2, 3, 4]
    # Only row 2 is no integer, and no code below selects law 1 there.
    mixed = Real[1, 0.5, 1, 1]
    @test [v isa Integer for v in mixed] == [true, false, true, true]
    for code in (2, fill(2, 4), [2, 2, 2, 1])
        wide = Real[1, 1, 1, 1]
        @test stan(count_law(:low); low=wide, code, y) ==
            stan(count_law(:low); low=fill(1, 4), code, y)
        @test RKBRMI(FBL.model(:(y .~ $(count_law(:low))))((; x=X, low=wide, code, y))) isa RKBRMI
        for (bound, low) in ((0.5, fill(1, 4)), (:low, fill(0.5, 4)), (:low, mixed))
            @test_throws "discrete lower bounds must be integers" stan(count_law(bound); low, code, y)
        end
        @test_throws ArgumentError stan(count_law(:low); low=fill(1, 3), code, y)
    end
    @test_throws "law 1 of `y ~ family_by" stan(:(family_by.(code,
        truncated.(censored.(Normal.(mu, 1.0), 0.5, nothing), 0.1, nothing), Normal.(mu, 1.0))))
end
