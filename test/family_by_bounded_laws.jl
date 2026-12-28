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

# Laws RKBRMI does not differentiate or score yet, on Stan alone. Its gradient is `NaN`
# with `Inf` in a bound column of one law, and at the second point with a truncated law
# in a truncated `family_by`. `NegativeBinomial2` has no CDF there.
@stestset "laws RKBRMI does not take yet" begin
    nb2(m, phi) = NegativeBinomial(phi, phi / (phi + m))
    data = (; DATA..., hi=[Inf, 0.1, 0.1, 2.0], n=[1, 5, 1, 0], b=[1.4, 0.2, 0.7, 0.9])
    model = FBL.model(
        :(w .~ family_by.(code, truncated.(Normal.(mu, 1.0), lo, hi), LogNormal.(mu, 1.0))),
        :(n .~ family_by.(code, Poisson.(exp.(mu)),
            truncated.(NegativeBinomial2.(exp.(mu), 1.5), 1, 5))),
        :(b .~ truncated.(family_by.(code, truncated.(Normal.(mu, 1.0), nothing, 1.5),
            Normal.(mu, 1.0)), 0.1, nothing)))(data)
    check_stan(model, "family-by-bounded-stan", oracle() do i, m
        d = data.code[i] == 1 ? truncated(Normal(m, 1), nothing, 1.5) : Normal(m, 1)
        logpdf(truncated(d, 0.1, nothing), data.b[i]) + (data.code[i] == 1 ?
            logpdf(truncated(Normal(m, 1), data.lo[i], data.hi[i]), data.w[i]) +
                logpdf(Poisson(exp(m)), data.n[i]) :
            logpdf(LogNormal(m, 1), data.w[i]) +
                logpdf(truncated(nb2(exp(m), 1.5), 1, 5), data.n[i]))
    end)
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
end

@stestset "bounded laws in a cell" begin
    # One vector of rows per cell.
    laws = (:(y[i] ~ family_by(code[i], truncated(Normal(m, 1.0), 0.5, nothing), Normal(m, 1.0))),
        :(w[i] ~ family_by(code[i], truncated(Normal(m, 1.0); lower=lo[i], upper=hi[i]),
            LogNormal(m, 1.0))),
        :(c[i] ~ family_by(code[i], censored(Normal(m, 1.0), 0.5, 1.5), Normal(m, 1.0))),
        :(n[i] ~ family_by(code[i], truncated(Poisson(exp.(m)), 1, nothing), Poisson(exp.(m)))))
    cells(v) = [v[1:3], v[4:4]]
    flat = (; DATA..., n=COUNTS.y)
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
    @test_throws "law 1 is `censored`" stan_program(FBL.cell(:(y[i] ~ truncated(
        family_by(code[i], censored(Normal(mu[i], 1.0); lower=0.5), Normal(mu[i], 1.0));
        upper=1.5))), DATA)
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
    @test_throws "law 1 of `y ~ family_by" stan(:(family_by.(code,
        truncated.(censored.(Normal.(mu, 1.0), 0.5, nothing), 0.1, nothing), Normal.(mu, 1.0))))
end
