# Mixtures of one family whose components state their own shape and scale:
# `Gamma(shape, scale)` or `Beta(a, b)` beside another component of the same
# family (snag rkbrmi-gamma-mix-40f5fbc7). RKBRMI writes the native
# `MixtureModel` law for them, as for components of different families; a
# mixture in the mean spellings `Gamma(alpha, mu / alpha)` and
# `Beta(mu * kappa, (1 - mu) * kappa)` keeps the formula route. Densities,
# Enzyme gradients, pointwise values and memberships are compared with
# Distributions' `MixtureModel` and with compiled Stan.
#
#     julia --project=test test/rk_shape_scale_mixtures.jl [testset substring ...]
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

const shape_scale_data = (;
    v=[0.12, 0.35, 0.8, 1.4, 0.05, 2.2, 0.6, 0.9, 0.3, 1.1, 0.07, 0.45],
    p=[0.12, 0.35, 0.8, 0.94, 0.05, 0.62, 0.6, 0.9, 0.3, 0.71, 0.07, 0.45],
    g=[1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4])

plan_type(brmi) = typeof(BRM._brm_rk_plan(BRM._brm_evaluate_constants(
    BRM._brm_resolve_optional_priors(brmi)); inactive=()))

# Log density of a parameter read as `exp(u)` under `prior`, and of the
# two-component `w ~ Dirichlet([a, b])`: `w = softmax([u, -u] / sqrt(2))`, as in
# Stan's simplex transform, so `w[1] = logistic(sqrt(2) * u)`.
positive_term(prior, u) = logpdf(prior, exp(u)) + u
weights(u) = (w = LogExpFunctions.logistic(sqrt(2) * u); [w, 1 - w])
function simplex_term(a, b, u)
    w = weights(u)
    logpdf(Beta(a, b), w[1]) + sum(log, w) + log(2) / 2
end

# One model on RKBRMI and SBBRMI. `prior(at)` and `mixture(at, data, i)`, the
# law of row `i`, read the unconstrained coordinate called `name` as `at(name)`.
# `row(law, y, data, i)` is row `i`'s log likelihood: under a response wrapper,
# the evidence that row holds. Memberships are checked for plain densities.
function check_shape_scale_mixture(builder, data, response, label; prior, mixture,
        row=nothing, rebind=())
    brmi = builder(data)
    backend, problem = consumer_problem(brmi)
    @test backend.plan isa BRM._RKValuePlan
    names = coordinate_names(backend.model.layout)
    reader(u) = name -> u[coordinate(names, name)]
    rows(d, u) = (at = reader(u); y = getproperty(d, response);
        [row === nothing ? logpdf(mixture(at, d, i), y[i]) :
            row(mixture(at, d, i), y[i], d, i) for i in eachindex(y)])
    oracle(d) = u -> prior(reader(u)) + sum(rows(d, u); init=0.0)
    n = length(names)
    points = (zeros(n), fill(0.13, n), collect(range(-0.4, 0.5; length=n)))

    stan = consumer_stan(brmi, "shape-scale-mixture-" * label)
    transport = brm_coordinate_transport(backend, SBBRMI(brmi; total_groups=()),
        BridgeStan.param_unc_names(stan.model))
    mapping = [pair.rk => pair.stan for pair in transport.pairs]
    pointwise = prepare_query(backend.model, rk_bound_plan(backend), :pointwise)
    for u in points
        check_consumer_point(problem, u, oracle(data))
        check_consumer_stan(problem, stan, mapping, backend, u;
            density_offset=transport.logdensity_offset)
        @test getproperty(pointwise(u), response) ≈ rows(data, u) atol=2e-11
    end

    row === nothing || return backend
    # The posterior probability of each component, `w_k f_k(y) / sum_j w_j f_j(y)`.
    U = permutedims(reduce(hcat, points))
    membership = brm_output_draws(backend, U, names; logical=response, role=:membership)
    y = getproperty(data, response)
    for (s, u) in enumerate(points)
        expected = map(eachindex(y)) do i
            law = mixture(reader(u), data, i)
            exp.(log.(probs(law)) .+ logpdf.(components(law), y[i]) .- logpdf(law, y[i]))
        end
        @test reshape(membership[s, :], length(y), 2) ≈
            permutedims(reduce(hcat, expected)) atol=1e-10
    end

    for new_data in rebind
        rebound = reprocess(backend, new_data)
        @test rebound.model === backend.model
        rebound_problem = rk_logdensity_problem(rebound;
            ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
        check_consumer_point(rebound_problem, last(points), oracle(new_data))
    end
    backend
end

@stestset "Gamma components shared by every row" begin
    builder = @brm begin
        s ~ Exponential(1.0)
        w ~ Dirichlet([19.0, 1.0])
        v .~ MixtureModel([Gamma(1.0, s), Gamma(1.0, 0.25)], w)
    end
    check_shape_scale_mixture(builder, (; shape_scale_data.v), :v, "gamma-shared";
        prior=at -> positive_term(Exponential(1.0), at(:s)) +
            simplex_term(19.0, 1.0, at(Symbol("w.1"))),
        mixture=(at, d, i) -> MixtureModel([Gamma(1.0, exp(at(:s))), Gamma(1.0, 0.25)],
            weights(at(Symbol("w.1")))),
        rebind=((; v=[0.6]), (; v=Float64[]), (; v=[0.02, 0.4, 3.1, 7.5])))
end

@stestset "Gamma components with a scale per row" begin
    builder = @brm begin
        log(scale_row) ~ 1 + (1 | g)
        effect(scale_row, Intercept) ~ Normal(0, 1)
        sd(scale_row, g) ~ Exponential(1)
        w ~ Dirichlet([19.0, 1.0])
        v .~ MixtureModel.(vcat.(Gamma.(2.0, scale_row), Gamma.(2.0, 0.25)), Ref(w))
    end
    group(name) = Symbol("b_scale_row__g_g.", name)
    check_shape_scale_mixture(builder, (; shape_scale_data.v, shape_scale_data.g), :v,
        "gamma-rows";
        prior=at -> logpdf(Normal(), at(:scale_row_Intercept)) +
            positive_term(Exponential(1), at(group("tau.1"))) +
            sum(k -> logpdf(Normal(), at(group("z.$k.1"))), 1:4) +
            simplex_term(19.0, 1.0, at(Symbol("w.1"))),
        mixture=(at, d, i) -> MixtureModel([Gamma(2.0, exp(at(:scale_row_Intercept) +
                exp(at(group("tau.1"))) * at(group("z.$(d.g[i]).1")))), Gamma(2.0, 0.25)],
            weights(at(Symbol("w.1")))),
        rebind=((; v=[0.4, 1.7, 0.2], g=[4, 1, 3]),))
end

@stestset "a Gamma shape and scale beside a mean spelling" begin
    builder = @brm begin
        a ~ Exponential(1.0)
        m ~ Exponential(1.0)
        w ~ Dirichlet([2.0, 3.0])
        v .~ MixtureModel([Gamma(a, m / a), Gamma(a, 0.25)], w)
    end
    check_shape_scale_mixture(builder, (; shape_scale_data.v), :v, "gamma-mixed";
        prior=at -> positive_term(Exponential(1.0), at(:a)) +
            positive_term(Exponential(1.0), at(:m)) +
            simplex_term(2.0, 3.0, at(Symbol("w.1"))),
        mixture=(at, d, i) -> MixtureModel([Gamma(exp(at(:a)), exp(at(:m) - at(:a))),
            Gamma(exp(at(:a)), 0.25)], weights(at(Symbol("w.1")))))
end

@stestset "Beta components with their own shapes" begin
    builder = @brm begin
        a ~ Exponential(1.0)
        w ~ Dirichlet([19.0, 1.0])
        p .~ MixtureModel([Beta(a, 2.0), Beta(5.0, 1.0)], w)
    end
    check_shape_scale_mixture(builder, (; shape_scale_data.p), :p, "beta-shared";
        prior=at -> positive_term(Exponential(1.0), at(:a)) +
            simplex_term(19.0, 1.0, at(Symbol("w.1"))),
        mixture=(at, d, i) -> MixtureModel([Beta(exp(at(:a)), 2.0), Beta(5.0, 1.0)],
            weights(at(Symbol("w.1")))),
        rebind=((; p=[0.5, 0.99]),))
end

# The value route also carries a wrapper around the whole mixture. Each row's
# evidence is that of Distributions' mixture, from its own CDF.
const wrapped_data = (; v=[0.2, 0.35, 0.8, 1.4, 0.2, 2.2], hi=[0.3, 0.6, 1.1, 2.0, 0.9, 4.0],
    n=[1, 2, 1, 3, 1, 2])
wrapped_prior(at) = positive_term(Exponential(1.0), at(:s)) +
    simplex_term(3.0, 2.0, at(Symbol("w.1")))
wrapped_mixture(at, d, i) = MixtureModel([Gamma(1.5, exp(at(:s))), Gamma(2.0, 0.25)],
    weights(at(Symbol("w.1"))))

@stestset "censored shape-scale mixture" begin
    builder = @brm begin
        s ~ Exponential(1.0)
        w ~ Dirichlet([3.0, 2.0])
        v .~ censored.(MixtureModel([Gamma(1.5, s), Gamma(2.0, 0.25)], w), 0.2, nothing)
    end
    check_shape_scale_mixture(builder, (; wrapped_data.v), :v, "gamma-censored";
        prior=wrapped_prior, mixture=wrapped_mixture,
        row=(law, y, d, i) -> y == 0.2 ? log(cdf(law, 0.2)) : logpdf(law, y))
end

@stestset "truncated shape-scale mixture" begin
    builder = @brm begin
        s ~ Exponential(1.0)
        w ~ Dirichlet([3.0, 2.0])
        v .~ truncated.(MixtureModel([Gamma(1.5, s), Gamma(2.0, 0.25)], w), 0.05, nothing)
    end
    check_shape_scale_mixture(builder, (; wrapped_data.v), :v, "gamma-truncated";
        prior=wrapped_prior, mixture=wrapped_mixture,
        row=(law, y, d, i) -> logpdf(law, y) - log1p(-cdf(law, 0.05)))
end

@stestset "interval-censored shape-scale mixture" begin
    builder = @brm begin
        s ~ Exponential(1.0)
        w ~ Dirichlet([3.0, 2.0])
        v .~ interval_censored.(MixtureModel([Gamma(1.5, s), Gamma(2.0, 0.25)], w), hi)
    end
    check_shape_scale_mixture(builder, (; wrapped_data.v, wrapped_data.hi), :v, "gamma-interval-censored";
        prior=wrapped_prior, mixture=wrapped_mixture,
        row=(law, y, d, i) -> log(cdf(law, d.hi[i]) - cdf(law, y)))
end

@stestset "weighted shape-scale mixture" begin
    builder = @brm begin
        s ~ Exponential(1.0)
        w ~ Dirichlet([3.0, 2.0])
        v .~ weighted.(MixtureModel([Gamma(1.5, s), Gamma(2.0, 0.25)], w), fweights(n))
    end
    check_shape_scale_mixture(builder, (; wrapped_data.v, wrapped_data.n), :v, "gamma-weighted";
        prior=wrapped_prior, mixture=wrapped_mixture,
        row=(law, y, d, i) -> d.n[i] * logpdf(law, y))
end

# The formula route reads these spellings itself, in either factor order.
@stestset "mean spellings keep the formula route" begin
    for (builder, data) in (
        (@brm(begin
            a ~ Exponential(1.0)
            m ~ Exponential(1.0)
            w ~ Dirichlet([19.0, 1.0])
            v .~ MixtureModel([Gamma(a, m / a), Gamma(a, 0.25 / a)], w)
        end), (; shape_scale_data.v)),
        (@brm(begin
            m ~ Beta(2, 2)
            m2 ~ Beta(2, 2)
            k ~ Exponential(1.0)
            w ~ Dirichlet([19.0, 1.0])
            p .~ MixtureModel([Beta(m * k, (1 - m) * k), Beta(k * m2, k * (1 - m2))], w)
        end), (; shape_scale_data.p)))
        @test plan_type(builder(data)) <: BRM._RKStructuralPlan
    end
end
