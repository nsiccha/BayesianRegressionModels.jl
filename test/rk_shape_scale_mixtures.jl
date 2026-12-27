# Mixtures of one family on RKBRMI's value route, which writes the native
# `MixtureModel` law as for components of different families:
# - `Gamma(shape, scale)` or `Beta(a, b)` beside another component of the same
#   family (snag rkbrmi-gamma-mix-40f5fbc7);
# - LogNormal, Exponential, Weibull, Cauchy and TDist components, and a response
#   wrapper around the mean spellings below (todo 0yhvrq1).
# An unwrapped mixture in the mean spellings `Gamma(alpha, mu / alpha)` and
# `Beta(mu * kappa, (1 - mu) * kappa)` keeps the formula route. Densities,
# Enzyme gradients, pointwise values and memberships are compared with
# Distributions' `MixtureModel` and with compiled Stan.
#
# The cases of one set are one model: each has its own parameters, response and data
# columns, so they are independent and one Stan build and one gradient serve them all.
# A failure names its case. The route is checked on each case's own model.
#
#     julia --project=test test/rk_shape_scale_mixtures.jl [testset substring ...]
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

plan_type(brmi) = typeof(BRM._brm_rk_plan(BRM._brm_evaluate_constants(
    BRM._brm_resolve_optional_priors(brmi)); inactive=()))

# Log density of a parameter read as `exp(u)` or `logistic(u)` under `prior`, and of
# the two-component `w ~ Dirichlet([a, b])`: `w = softmax([u, -u] / sqrt(2))`, as in
# Stan's simplex transform, so `w[1] = logistic(sqrt(2) * u)`.
positive_term(prior, u) = logpdf(prior, exp(u)) + u
function unit_term(prior, u)
    x = LogExpFunctions.logistic(u)
    logpdf(prior, x) + log(x) + log1p(-x)
end
weights(u) = (w = LogExpFunctions.logistic(sqrt(2) * u); [w, 1 - w])
function simplex_term(a, b, u)
    w = weights(u)
    logpdf(Beta(a, b), w[1]) + sum(log, w) + log(2) / 2
end

# One case: the statements of its model, whose names a joint model gives the suffix
# `_<label>`. `prior(at)` and `components(at, data, i)`, the component laws of row `i`,
# read the unconstrained coordinate called `name` as `at(name)`. `row(law, y, data, i)`
# is row `i`'s log likelihood: under a response wrapper, the evidence that row holds.
# `rebind` holds further data, and `coarse` the coordinates whose Stan derivative is
# itself inexact, with the bound `coarse_atol`.
mixture_case(label, statements, response, data; prior, components, row=nothing, rebind=(),
        coarse=(), coarse_atol=0.0) =
    (; label, statements, response, data, prior, components, row, rebind, coarse, coarse_atol)

const CASE_NAMES = (:a, :k, :m, :s, :w, :v, :p, :hi, :n)
renamed(label, x) = x
renamed(label, x::Symbol) = x in CASE_NAMES ? Symbol(x, :_, label) : x
renamed(label, x::Expr) = Expr(x.head, (renamed(label, a) for a in x.args)...)
renamed(label, data::NamedTuple) = (; (renamed(label, k) => v for (k, v) in pairs(data))...)
renamed_coordinate(label, name) = replace(string(name),
    r"^(b_|)(a|k|m|s|w)(?=$|[._])" => SubstitutionString("\\1\\2_$label"))

joint_data(cases, datas) = merge((renamed(c.label, data) for (c, data) in zip(cases, datas))...)
function joint_model(cases)
    source = Expr(:block, (s for c in cases for s in renamed(c.label, c.statements).args)...)
    data = joint_data(cases, map(c -> c.data, cases))
    model = brm(data, source; mod=@__MODULE__)
    # Check the bound columns, including responses. Before binding, the
    # builder also lists `nothing` in a one-sided response bound.
    @test BRM._brm_rk_raw_columns(model) == Set(keys(data))
    model
end

# The coordinates of `case` in the joint model, and its log density of data `d` at `u`.
case_reader(case, names, u) = name -> u[coordinate(names, renamed_coordinate(case.label, name))]
case_law(case, at, d, i) = MixtureModel(case.components(at, d, i), weights(at("w.1")))
function case_rows(case, names, d, u)
    at, y = case_reader(case, names, u), getproperty(d, case.response)
    [case.row === nothing ? logpdf(case_law(case, at, d, i), y[i]) :
        case.row(case_law(case, at, d, i), y[i], d, i) for i in eachindex(y)]
end
case_density(case, names, d, u) = case.prior(case_reader(case, names, u)) +
    sum(case_rows(case, names, d, u); init=0.0)

function check_gradient(case, names, d, u, gradient)
    own = findall(name -> occursin(Regex("_\\Q$(case.label)\\E(?=\$|[._])"), string(name)), names)
    @test !isempty(own)
    step = 1e-5
    expected = map(own) do j
        plus, minus = copy(u), copy(u)
        plus[j] += step; minus[j] -= step
        (case_density(case, names, d, plus) - case_density(case, names, d, minus)) / (2step)
    end
    @test gradient[own] ≈ expected atol=2e-8 rtol=2e-8
    own
end

function check_mixture_cases(group, cases)
    # A joint model takes the value route as soon as one response needs it.
    for case in cases
        @testset "$(case.label): route" begin
            @test plan_type(joint_model((case,))) <: BRM._RKValuePlan
        end
    end
    brmi = joint_model(cases)
    backend, problem = consumer_problem(brmi)
    names = String.(coordinate_names(backend.model.layout))
    n = length(names)
    points = (zeros(n), fill(0.13, n), collect(range(-0.4, 0.5; length=n)))
    responses = map(c -> renamed(c.label, c.response), cases)

    stan = consumer_stan(brmi, "shape-scale-mixture-" * group)
    transport = brm_coordinate_transport(backend, SBBRMI(brmi; total_groups=()),
        BridgeStan.param_unc_names(stan.model))
    mapping = [pair.rk => pair.stan for pair in transport.pairs]
    pointwise = prepare_query(backend.model, rk_bound_plan(backend), :pointwise)
    for u in points
        before = copy(u)
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        stan_value, stan_gradient = consumer_stan_gradient(stan, mapping, backend, u)
        @test isequal(u, before)
        @test value ≈ sum(c -> case_density(c, names, c.data, u), cases) atol=2e-11 rtol=2e-11
        @test value ≈ stan_value + transport.logdensity_offset atol=2e-11 rtol=2e-11
        evidence = pointwise(u)
        covered = Int[]
        for (case, response) in zip(cases, responses)
            @testset "$(case.label)" begin
                own = check_gradient(case, names, case.data, u, gradient)
                append!(covered, own)
                coarse = renamed_coordinate.(case.label, case.coarse)
                tight = filter(j -> !(names[j] in coarse), own)
                @test gradient[tight] ≈ stan_gradient[tight] atol=2e-10 rtol=2e-10
                loose = setdiff(own, tight)
                @test length(loose) == length(coarse)
                isempty(loose) ||
                    @test gradient[loose] ≈ stan_gradient[loose] atol=case.coarse_atol
                @test getproperty(evidence, response) ≈ case_rows(case, names, case.data, u) atol=2e-11
            end
        end
        @test sort(covered) == 1:n   # every coordinate belongs to one case
    end

    # The posterior probability of each component, `w_k f_k(y) / sum_j w_j f_j(y)`, for
    # the plain densities.
    U = permutedims(reduce(hcat, points))
    for (case, response) in zip(cases, responses)
        case.row === nothing || continue
        @testset "$(case.label): membership" begin
            membership = brm_output_draws(backend, U, names; logical=response, role=:membership)
            y = getproperty(case.data, case.response)
            for (s, u) in enumerate(points)
                expected = map(eachindex(y)) do i
                    law = case_law(case, case_reader(case, names, u), case.data, i)
                    exp.(log.(probs(law)) .+ logpdf.(components(law), y[i]) .- logpdf(law, y[i]))
                end
                @test reshape(membership[s, :], length(y), 2) ≈
                    permutedims(reduce(hcat, expected)) atol=1e-10
            end
        end
    end

    # The k-th rebinding gives every case its k-th further data, or its last.
    for k in 1:maximum(c -> length(c.rebind), cases)
        datas = map(c -> isempty(c.rebind) ? c.data : c.rebind[min(k, end)], cases)
        rebound = reprocess(backend, joint_data(cases, datas))
        @test rebound.model === backend.model
        rebound_problem = rk_logdensity_problem(rebound;
            ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
        u = last(points)
        value, gradient = LogDensityProblems.logdensity_and_gradient(rebound_problem, u)
        @test value ≈ sum(((c, d),) -> case_density(c, names, d, u), zip(cases, datas)) atol=2e-11 rtol=2e-11
        for (case, data) in zip(cases, datas)
            @testset "$(case.label): other data $k" begin
                check_gradient(case, names, data, u, gradient)
            end
        end
    end
end

const V = [0.12, 0.35, 0.8, 1.4, 0.05, 2.2, 0.6, 0.9, 0.3, 1.1, 0.07, 0.45]
const P = [0.12, 0.35, 0.8, 0.94, 0.05, 0.62, 0.6, 0.9, 0.3, 0.71, 0.07, 0.45]
const REAL = V .- 0.7   # responses on both sides of zero
const G = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]

# `s` is one sampled value every row shares.
shared_prior(at) = positive_term(Exponential(1.0), at(:s)) + simplex_term(19.0, 1.0, at("w.1"))
shared_case(label, statements, data, pair; rebind) = mixture_case(label, statements, :v, data;
    prior=shared_prior, components=(at, d, i) -> pair(exp(at(:s))), rebind)

@stestset "components shared by every row: Gamma, Beta, LogNormal, Exponential, Weibull, Cauchy, TDist" begin
    check_mixture_cases("shared", (
        shared_case("gamma", quote
                s ~ Exponential(1.0)
                w ~ Dirichlet([19.0, 1.0])
                v .~ MixtureModel([Gamma(1.0, s), Gamma(1.0, 0.25)], w)
            end, (; v=V), s -> [Gamma(1.0, s), Gamma(1.0, 0.25)];
            rebind=((; v=[0.6]), (; v=Float64[]), (; v=[0.02, 0.4, 3.1, 7.5]))),
        # A shape and scale beside a mean spelling.
        mixture_case("meangamma", quote
                a ~ Exponential(1.0)
                m ~ Exponential(1.0)
                w ~ Dirichlet([2.0, 3.0])
                v .~ MixtureModel([Gamma(a, m / a), Gamma(a, 0.25)], w)
            end, :v, (; v=V);
            prior=at -> positive_term(Exponential(1.0), at(:a)) +
                positive_term(Exponential(1.0), at(:m)) + simplex_term(2.0, 3.0, at("w.1")),
            components=(at, d, i) -> [Gamma(exp(at(:a)), exp(at(:m) - at(:a))),
                Gamma(exp(at(:a)), 0.25)]),
        mixture_case("beta", quote
                a ~ Exponential(1.0)
                w ~ Dirichlet([19.0, 1.0])
                p .~ MixtureModel([Beta(a, 2.0), Beta(5.0, 1.0)], w)
            end, :p, (; p=P);
            prior=at -> positive_term(Exponential(1.0), at(:a)) + simplex_term(19.0, 1.0, at("w.1")),
            components=(at, d, i) -> [Beta(exp(at(:a)), 2.0), Beta(5.0, 1.0)],
            rebind=((; p=[0.5, 0.99]),)),
        shared_case("lognormal", quote
                s ~ Exponential(1.0)
                w ~ Dirichlet([19.0, 1.0])
                v .~ MixtureModel([LogNormal(0.1, s), LogNormal(1.0, 0.25)], w)
            end, (; v=V), s -> [LogNormal(0.1, s), LogNormal(1.0, 0.25)];
            rebind=((; v=[0.02, 0.4, 3.1, 7.5]),)),
        shared_case("exponential", quote
                s ~ Exponential(1.0)
                w ~ Dirichlet([19.0, 1.0])
                v .~ MixtureModel([Exponential(s), Exponential(0.25)], w)
            end, (; v=V), s -> [Exponential(s), Exponential(0.25)];
            rebind=((; v=[0.02, 0.4, 3.1, 7.5]),)),
        shared_case("weibull", quote
                s ~ Exponential(1.0)
                w ~ Dirichlet([19.0, 1.0])
                v .~ MixtureModel([Weibull(1.5, s), Weibull(2.0, 0.25)], w)
            end, (; v=V), s -> [Weibull(1.5, s), Weibull(2.0, 0.25)];
            rebind=((; v=[0.02, 0.4, 3.1, 7.5]),)),
        shared_case("cauchy", quote
                s ~ Exponential(1.0)
                w ~ Dirichlet([19.0, 1.0])
                v .~ MixtureModel([Cauchy(0.1, s), Cauchy(1.0, 0.25)], w)
            end, (; v=REAL), s -> [Cauchy(0.1, s), Cauchy(1.0, 0.25)];
            rebind=((; v=[-4.0, 0.4, 3.1, 7.5]),)),
        shared_case("tdist", quote
                s ~ Exponential(1.0)
                w ~ Dirichlet([19.0, 1.0])
                v .~ MixtureModel([TDist(s), TDist(5.0)], w)
            end, (; v=REAL), s -> [TDist(s), TDist(5.0)];
            rebind=((; v=[-4.0, 0.4, 3.1, 7.5]),))))
end

# One linear predictor `m ~ 1 + (1 | g)` gives row `i` its own component. The cases
# share the column `g`, so every rebinding has the same groups.
row_group(name) = "b_m__g_g." * name
row_value(at, d, i) = at(:m_Intercept) + exp(at(row_group("tau.1"))) * at(row_group("z.$(d.g[i]).1"))
row_prior(at) = logpdf(Normal(), at(:m_Intercept)) +
    positive_term(Exponential(1), at(row_group("tau.1"))) +
    sum(k -> logpdf(Normal(), at(row_group("z.$k.1"))), 1:4) + simplex_term(19.0, 1.0, at("w.1"))
row_case(label, statements, v, pair) = mixture_case(label, statements, :v, (; v, g=G);
    prior=row_prior, components=(at, d, i) -> pair(row_value(at, d, i)),
    rebind=((; v=[0.4, 1.7, 0.2], g=[4, 1, 3]),))

@stestset "components with a value per row: Gamma, LogNormal, Exponential, Weibull, Cauchy, TDist" begin
    check_mixture_cases("rows", (
        row_case("gamma", quote
                log(m) ~ 1 + (1 | g)
                effect(m, Intercept) ~ Normal(0, 1)
                sd(m, g) ~ Exponential(1)
                w ~ Dirichlet([19.0, 1.0])
                v .~ MixtureModel.(vcat.(Gamma.(2.0, m), Gamma.(2.0, 0.25)), Ref(w))
            end, V, eta -> [Gamma(2.0, exp(eta)), Gamma(2.0, 0.25)]),
        row_case("lognormal", quote
                m ~ 1 + (1 | g)
                effect(m, Intercept) ~ Normal(0, 1)
                sd(m, g) ~ Exponential(1)
                w ~ Dirichlet([19.0, 1.0])
                v .~ MixtureModel.(vcat.(LogNormal.(m, 0.5), LogNormal.(1.0, 0.25)), Ref(w))
            end, V, eta -> [LogNormal(eta, 0.5), LogNormal(1.0, 0.25)]),
        row_case("exponential", quote
                log(m) ~ 1 + (1 | g)
                effect(m, Intercept) ~ Normal(0, 1)
                sd(m, g) ~ Exponential(1)
                w ~ Dirichlet([19.0, 1.0])
                v .~ MixtureModel.(vcat.(Exponential.(m), Exponential.(0.25)), Ref(w))
            end, V, eta -> [Exponential(exp(eta)), Exponential(0.25)]),
        row_case("weibull", quote
                log(m) ~ 1 + (1 | g)
                effect(m, Intercept) ~ Normal(0, 1)
                sd(m, g) ~ Exponential(1)
                w ~ Dirichlet([19.0, 1.0])
                v .~ MixtureModel.(vcat.(Weibull.(1.5, m), Weibull.(2.0, 0.25)), Ref(w))
            end, V, eta -> [Weibull(1.5, exp(eta)), Weibull(2.0, 0.25)]),
        row_case("cauchy", quote
                m ~ 1 + (1 | g)
                effect(m, Intercept) ~ Normal(0, 1)
                sd(m, g) ~ Exponential(1)
                w ~ Dirichlet([19.0, 1.0])
                v .~ MixtureModel.(vcat.(Cauchy.(m, 0.5), Cauchy.(1.0, 0.25)), Ref(w))
            end, REAL, eta -> [Cauchy(eta, 0.5), Cauchy(1.0, 0.25)]),
        row_case("tdist", quote
                log(m) ~ 1 + (1 | g)
                effect(m, Intercept) ~ Normal(0, 1)
                sd(m, g) ~ Exponential(1)
                w ~ Dirichlet([19.0, 1.0])
                v .~ MixtureModel.(vcat.(TDist.(m), TDist.(5.0)), Ref(w))
            end, REAL, eta -> [TDist(exp(eta)), TDist(5.0)])))
end

# The value route also carries a wrapper around the whole mixture. Each row's
# evidence is that of Distributions' mixture, from its own CDF.
const WRAPPED = [0.2, 0.35, 0.8, 1.4, 0.2, 2.2]
const WRAPPED_HI = [0.3, 0.6, 1.1, 2.0, 0.9, 4.0]
const WRAPPED_UNIT = [0.2, 0.35, 0.8, 0.94, 0.2, 0.62]
const WRAPPED_UNIT_HI = [0.3, 0.6, 0.85, 0.98, 0.9, 0.7]
const WRAPPED_N = [1, 2, 1, 3, 1, 2]
censored_row(law, y, d, i) = y == 0.2 ? log(cdf(law, 0.2)) : logpdf(law, y)
truncated_row(law, y, d, i) = logpdf(law, y) - log1p(-cdf(law, 0.05))
interval_row(law, y, d, i) = log(cdf(law, d.hi[i]) - cdf(law, y))
weighted_row(law, y, d, i) = d.n[i] * logpdf(law, y)
wrapped_prior(at) = positive_term(Exponential(1.0), at(:s)) + simplex_term(3.0, 2.0, at("w.1"))

@stestset "censored, truncated, interval-censored and weighted shape-scale mixtures" begin
    wrapped(label, statements, data, row) = mixture_case(label, quote
            s ~ Exponential(1.0)
            w ~ Dirichlet([3.0, 2.0])
            $statements
        end, :v, data; prior=wrapped_prior, row,
        components=(at, d, i) -> [Gamma(1.5, exp(at(:s))), Gamma(2.0, 0.25)])
    check_mixture_cases("wrapped", (
        wrapped("censored", :(v .~ censored.(MixtureModel([Gamma(1.5, s), Gamma(2.0, 0.25)], w),
            0.2, nothing)), (; v=WRAPPED), censored_row),
        wrapped("truncated", :(v .~ truncated.(MixtureModel([Gamma(1.5, s), Gamma(2.0, 0.25)], w),
            0.05, nothing)), (; v=WRAPPED), truncated_row),
        wrapped("interval", :(v .~ interval_censored.(MixtureModel([Gamma(1.5, s),
            Gamma(2.0, 0.25)], w), hi)), (; v=WRAPPED, hi=WRAPPED_HI), interval_row),
        wrapped("weighted", :(v .~ weighted.(MixtureModel([Gamma(1.5, s), Gamma(2.0, 0.25)], w),
            fweights(n))), (; v=WRAPPED, n=WRAPPED_N), weighted_row)))
end

# The same four wrappers around a mixture in the mean spellings, which without a
# wrapper keeps the formula route.
#
# Above the median Stan reads the interval from `gamma_lccdf`, whose derivative
# in the shape sums a series only to 1e-6 (`grad_reg_inc_gamma`). That leaves
# Stan's derivative in `a` 4e-5 off here, where RKBRMI's agrees with a 50-digit
# evaluation to 1e-14. The comparison with Distributions still covers `a`.
@stestset "response wrappers over a mean-spelled Gamma mixture" begin
    mean_gamma(label, statement, data, row; coarse...) = mixture_case(label, quote
            a ~ Exponential(1.0)
            m ~ Exponential(1.0)
            w ~ Dirichlet([3.0, 2.0])
            $statement
        end, :v, data; row, coarse...,
        prior=at -> positive_term(Exponential(1.0), at(:a)) +
            positive_term(Exponential(1.0), at(:m)) + simplex_term(3.0, 2.0, at("w.1")),
        components=(at, d, i) -> (a = exp(at(:a)); [Gamma(a, exp(at(:m)) / a), Gamma(a, 0.25 / a)]))
    check_mixture_cases("gamma-mean", (
        mean_gamma("censored", :(v .~ censored.(MixtureModel([Gamma(a, m / a),
            Gamma(a, 0.25 / a)], w), 0.2, nothing)), (; v=WRAPPED), censored_row),
        mean_gamma("truncated", :(v .~ truncated.(MixtureModel([Gamma(a, m / a),
            Gamma(a, 0.25 / a)], w), 0.05, nothing)), (; v=WRAPPED), truncated_row),
        mean_gamma("interval", :(v .~ interval_censored.(MixtureModel([Gamma(a, m / a),
            Gamma(a, 0.25 / a)], w), hi)), (; v=WRAPPED, hi=WRAPPED_HI), interval_row;
            coarse=(:a,), coarse_atol=1e-4),
        mean_gamma("weighted", :(v .~ weighted.(MixtureModel([Gamma(a, m / a),
            Gamma(a, 0.25 / a)], w), fweights(n))), (; v=WRAPPED, n=WRAPPED_N), weighted_row)))
end

@stestset "response wrappers over a mean-spelled Beta mixture" begin
    mean_beta(label, statement, data, row) = mixture_case(label, quote
            m ~ Beta(2, 2)
            k ~ Exponential(1.0)
            w ~ Dirichlet([3.0, 2.0])
            $statement
        end, :p, data; row,
        prior=at -> unit_term(Beta(2, 2), at(:m)) + positive_term(Exponential(1.0), at(:k)) +
            simplex_term(3.0, 2.0, at("w.1")),
        components=(at, d, i) -> (m = LogExpFunctions.logistic(at(:m)); k = exp(at(:k));
            [Beta(m * k, (1 - m) * k), Beta(0.3 * k, (1 - 0.3) * k)]))
    check_mixture_cases("beta-mean", (
        mean_beta("censored", :(p .~ censored.(MixtureModel([Beta(m * k, (1 - m) * k),
            Beta(0.3 * k, (1 - 0.3) * k)], w), 0.2, nothing)), (; p=WRAPPED_UNIT), censored_row),
        mean_beta("truncated", :(p .~ truncated.(MixtureModel([Beta(m * k, (1 - m) * k),
            Beta(0.3 * k, (1 - 0.3) * k)], w), 0.05, nothing)), (; p=WRAPPED_UNIT), truncated_row),
        mean_beta("interval", :(p .~ interval_censored.(MixtureModel([Beta(m * k, (1 - m) * k),
            Beta(0.3 * k, (1 - 0.3) * k)], w), hi)), (; p=WRAPPED_UNIT, hi=WRAPPED_UNIT_HI),
            interval_row),
        mean_beta("weighted", :(p .~ weighted.(MixtureModel([Beta(m * k, (1 - m) * k),
            Beta(0.3 * k, (1 - 0.3) * k)], w), fweights(n))), (; p=WRAPPED_UNIT, n=WRAPPED_N),
            weighted_row)))
end

@stestset "response wrappers over the other one-family mixtures" begin
    other(label, statement, data, pair, row) = mixture_case(label, quote
            s ~ Exponential(1.0)
            w ~ Dirichlet([3.0, 2.0])
            $statement
        end, :v, data; prior=wrapped_prior, row, components=(at, d, i) -> pair(exp(at(:s))))
    check_mixture_cases("other", (
        other("lognormal_censored", :(v .~ censored.(MixtureModel([LogNormal(0.1, s),
            LogNormal(1.0, 0.25)], w), 0.2, nothing)), (; v=WRAPPED),
            s -> [LogNormal(0.1, s), LogNormal(1.0, 0.25)], censored_row),
        other("exponential_truncated", :(v .~ truncated.(MixtureModel([Exponential(s),
            Exponential(0.25)], w), 0.05, nothing)), (; v=WRAPPED),
            s -> [Exponential(s), Exponential(0.25)], truncated_row),
        other("weibull_interval", :(v .~ interval_censored.(MixtureModel([Weibull(1.5, s),
            Weibull(2.0, 0.25)], w), hi)), (; v=WRAPPED, hi=WRAPPED_HI),
            s -> [Weibull(1.5, s), Weibull(2.0, 0.25)], interval_row),
        other("cauchy_censored", :(v .~ censored.(MixtureModel([Cauchy(0.1, s),
            Cauchy(1.0, 0.25)], w), 0.2, nothing)), (; v=WRAPPED),
            s -> [Cauchy(0.1, s), Cauchy(1.0, 0.25)], censored_row),
        other("tdist_weighted", :(v .~ weighted.(MixtureModel([TDist(s), TDist(5.0)], w),
            fweights(n))), (; v=WRAPPED, n=WRAPPED_N), s -> [TDist(s), TDist(5.0)], weighted_row)))
end

# Without a wrapper the formula route reads these spellings itself, in either
# factor order.
@stestset "mean spellings keep the formula route" begin
    for (builder, data) in (
        (@brm(begin
            a ~ Exponential(1.0)
            m ~ Exponential(1.0)
            w ~ Dirichlet([19.0, 1.0])
            v .~ MixtureModel([Gamma(a, m / a), Gamma(a, 0.25 / a)], w)
        end), (; v=V)),
        (@brm(begin
            m ~ Beta(2, 2)
            m2 ~ Beta(2, 2)
            k ~ Exponential(1.0)
            w ~ Dirichlet([19.0, 1.0])
            p .~ MixtureModel([Beta(m * k, (1 - m) * k), Beta(k * m2, k * (1 - m2))], w)
        end), (; p=P)))
        @test plan_type(builder(data)) <: BRM._RKStructuralPlan
    end
end
