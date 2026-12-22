# Formula terms computed from a response the model observes: `raw` has a law of
# its own (`raw .~ LogNormal.(0, 1)`) and is also a covariate
# (`mu ~ 1 + standardize(raw)`). Every entry of `raw` is data, so the term is
# the one a plain data column gives, whether the law stands above or below the
# formula. RKBRMI refused it with the law above ("`standardize()` needs a raw
# data column", snag `bind-standardize-f5277b98`). Synthetic data.
# Run: julia --project=test test/rk_observed_response_terms.jl [filter ...]
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Statistics: mean, std

module ObservedResponseTerms
using BayesianRegressionModels, Distributions
reported(data) = @brm data begin
    raw .~ LogNormal.(0.0, 1.0)
    mu ~ 1 + standardize(raw)
    y .~ Normal.(mu, 1.0)
end
law_above(data) = @brm data begin
    loc ~ Normal(0, 1)
    raw .~ LogNormal.(loc, 1.0)
    k .~ Poisson.(2.0)
    mu ~ 1 + raw + standardize(raw) + center(log(raw)) + standardize(raw) & z +
        (0 + standardize(raw) | g) + (1 | k)
    sd(:, g) ~ Exponential(1)
    sd(:, k) ~ Exponential(1)
    y .~ Normal.(mu, 1.0)
end
law_below(data) = @brm data begin
    loc ~ Normal(0, 1)
    mu ~ 1 + raw + standardize(raw) + center(log(raw)) + standardize(raw) & z +
        (0 + standardize(raw) | g) + (1 | k)
    sd(:, g) ~ Exponential(1)
    sd(:, k) ~ Exponential(1)
    raw .~ LogNormal.(loc, 1.0)
    k .~ Poisson.(2.0)
    y .~ Normal.(mu, 1.0)
end
# Every other term shape, once over the responses `raw` and `k` and once over
# copies of them (`rawc`, `kc`) that no statement observes.
shapes(data) = @brm data begin
    raw .~ LogNormal.(0.0, 1.0)
    k .~ Poisson.(2.0)
    mu ~ 1 + log(raw) + raw * z + standardize(raw) & z + standardize(raw)[g] +
        offset(raw) + (1 + center(raw) | g)
    eta ~ 1 + factor(k) + mo(k) + k & z + (1 + k | g) + (1 | k) + hsgp(raw; k=4, c=1.5)
    y .~ Normal.(mu .+ eta, 1.0)
end
copied(data) = @brm data begin
    raw .~ LogNormal.(0.0, 1.0)
    k .~ Poisson.(2.0)
    mu ~ 1 + log(rawc) + rawc * z + standardize(rawc) & z + standardize(rawc)[g] +
        offset(rawc) + (1 + center(rawc) | g)
    eta ~ 1 + factor(kc) + mo(kc) + kc & z + (1 + kc | g) + (1 | kc) + hsgp(rawc; k=4, c=1.5)
    y .~ Normal.(mu .+ eta, 1.0)
end
# An integer response read bare is a factor, as any integer column is.
levels_above(data) = @brm data begin
    k .~ Poisson.(2.0)
    mu ~ 1 + k
    y .~ Normal.(mu, 1.0)
end
levels_below(data) = @brm data begin
    mu ~ 1 + k
    y .~ Normal.(mu, 1.0)
    k .~ Poisson.(2.0)
end
# A component's argument, read bare and through a transform.
@brm function level(v)
    out ~ 1 + v + standardize(v)
    return out
end
@brm function levels(v)
    out ~ 1 + v
    return out
end
levels_component(data) = @brm data begin
    k .~ Poisson.(2.0)
    mu ~ levels(k)
    y .~ Normal.(mu, 1.0)
end
levels_component_copied(data) = @brm data begin
    k .~ Poisson.(2.0)
    mu ~ levels(kc)
    y .~ Normal.(mu, 1.0)
end
component(data) = @brm data begin
    raw .~ LogNormal.(0.0, 1.0)
    mu ~ level(raw)
    y .~ Normal.(mu, 1.0)
end
component_copied(data) = @brm data begin
    raw .~ LogNormal.(0.0, 1.0)
    mu ~ level(rawc)
    y .~ Normal.(mu, 1.0)
end
# Terms that read an observed response beside a completed covariate.
completed(data) = @brm data begin
    raw .~ LogNormal.(0.0, 1.0)
    mi(w) .~ Normal.(0.0, 1.0)
    mu ~ 1 + standardize(exp(w) * raw) + w & raw
    y .~ Normal.(mu, 1.0)
end
completed_copied(data) = @brm data begin
    raw .~ LogNormal.(0.0, 1.0)
    mi(w) .~ Normal.(0.0, 1.0)
    mu ~ 1 + standardize(exp(w) * rawc) + w & rawc
    y .~ Normal.(mu, 1.0)
end
# Fragments that observe and read `raw`, merged in either order.
observing = @brm begin
    raw .~ LogNormal.(0.0, 1.0)
end
reading = @brm begin
    mu ~ 1 + standardize(raw)
    y .~ Normal.(mu, 1.0)
end
end
const OR = ObservedResponseTerms

const TRAIN = (; raw=[0.6, 1.1, 0.9, 1.7, 1.2, 0.4], z=[0.3, -0.2, 0.5, 0.9, -1.0, 0.1],
    g=[1, 1, 2, 2, 3, 3], k=[1, 2, 1, 3, 2, 3], y=[0.1, 0.2, 0.5, 0.9, 0.3, 0.4])
const COPIED = (; TRAIN..., rawc=copy(TRAIN.raw), kc=copy(TRAIN.k),
    w=[0.2, missing, 0.5, -0.3, missing, 0.9])
const NEW = (; TRAIN..., raw=[1.6, 0.1, 0.8, 0.7, 2.2, 0.3])

# An authored value of `rk`'s graph on its own bound data, at the origin.
function graph_value(rk, want)
    bound = rk_bound_data(rk)
    query = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, keys(bound)...), want=(want,), bound)
    value = Base.invokelatest(query, zeros(rk.model.layout.total))
    value isa Tuple ? only(value) : value
end
# The log density of `rk` at an unconstrained point, without a gradient.
density(rk) = ReactiveKernelsPPL.prepare_query(rk.model, rk_bound_plan(rk), :sampler)
at(names, name) = coordinate(names, Symbol(name))
population(names, u, K) = [u[at(names, "pop_mu.beta_pop.$k")] for k in 1:K]
anchored(values, fit) = (values .- mean(fit)) ./ std(fit)

@stestset "the reported model binds with fixed anchors" begin
    brmi = OR.reported(TRAIN)
    backend = RKBRMI(brmi)
    record = only(brm_transform_constants(backend))
    @test record.name === :standardize_raw && !record.observed_only
    @test record.center ≈ 0.9833333333333332 rtol=1e-15
    @test record.scale ≈ 0.462240918425302 rtol=1e-15
    reference = only(brm_transform_constants(SBBRMI(brmi; mod=@__MODULE__)))
    @test record.center ≈ reference.center rtol=1e-15
    @test record.scale ≈ reference.scale rtol=1e-15
    names = coordinate_names(backend.model.layout)
    @test length(names) == 2
    u = [0.3, -0.7]
    a, b = population(names, u, 2)
    @test density(backend)(u) ≈ sum(logpdf.(LogNormal(0, 1), TRAIN.raw)) +
        logpdf(Normal(), a) + logpdf(Normal(), b) +
        sum(logpdf.(Normal.(a .+ b .* anchored(TRAIN.raw, TRAIN.raw), 1), TRAIN.y)) rtol=1e-13
end

@stestset "the law may stand above or below the formula" begin
    above, problem = consumer_problem(OR.law_above(TRAIN))
    brmi_below = OR.law_below(TRAIN)
    below = RKBRMI(brmi_below)
    names = coordinate_names(above.model.layout)
    @test sort(names) == sort(coordinate_names(below.model.layout))
    order = [coordinate(coordinate_names(below.model.layout), name) for name in names]
    raw, z = TRAIN.raw, TRAIN.z
    iloc = at(names, "loc")
    itau, itau_k = at(names, "b_mu__g_g.tau.1"), at(names, "b_mu__k_k.tau.1")
    iz, iz_k = ([at(names, "b_mu__$(g)_$g.z.$j.1") for j in 1:3] for g in (:g, :k))
    function oracle(u)
        beta, tau, tau_k = population(names, u, 5), exp(u[itau]), exp(u[itau_k])
        standard = anchored(raw, raw)
        mu = beta[1] .+ beta[2] .* raw .+ beta[3] .* standard .+
            beta[4] .* (log.(raw) .- mean(log.(raw))) .+ beta[5] .* standard .* z .+
            tau .* u[iz][TRAIN.g] .* standard .+ tau_k .* u[iz_k][TRAIN.k]
        logpdf(Normal(), u[iloc]) + sum(logpdf.(LogNormal(u[iloc], 1), raw)) +
            sum(logpdf.(Poisson(2), TRAIN.k)) + sum(logpdf.(Normal(), beta)) +
            sum(logpdf.(Normal(), u[iz])) + sum(logpdf.(Normal(), u[iz_k])) +
            logpdf(Exponential(1), tau) + u[itau] +
            logpdf(Exponential(1), tau_k) + u[itau_k] +
            sum(logpdf.(Normal.(mu, 1), TRAIN.y))
    end
    u = collect(range(-0.4, 0.5; length=length(names)))
    value, gradient = check_consumer_point(problem, u, oracle)
    v = similar(u)
    v[order] = u
    @test density(below)(v) ≈ value rtol=1e-13

    # SBBRMI groups by a response only with its law below the formula.
    sb = SBBRMI(brmi_below; mod=@__MODULE__, total_groups=())
    stan = consumer_stan(brmi_below, "observed-response-terms")
    transport = brm_coordinate_transport(below, sb,
        String.(BridgeStan.param_unc_names(stan.model)))
    stan_value, stan_gradient = BridgeStan.log_density_gradient(stan.model,
        brm_rk_point_to_stan(transport, v); propto=false, jacobian=true)
    @test value ≈ stan_value rtol=2e-11
    @test gradient ≈ brm_stan_gradient_to_rk(transport, v, stan_gradient)[order] rtol=2e-10
end

@stestset "an integer response is a factor in either order" begin
    above, below = RKBRMI(OR.levels_above(TRAIN)), RKBRMI(OR.levels_below(TRAIN))
    names = coordinate_names(above.model.layout)
    @test names == coordinate_names(below.model.layout)
    @test length(names) == 3
    u = [0.3, -0.7, 0.4]
    a, b... = (u[at(names, name)] for name in ("mu_Intercept", "mu_k.1", "mu_k.2"))
    mu = a .+ [0.0, b...][TRAIN.k]
    expected = sum(logpdf.(Poisson(2), TRAIN.k)) + sum(logpdf.(Normal(), u)) +
        sum(logpdf.(Normal.(mu, 1), TRAIN.y))
    @test density(above)(u) ≈ expected rtol=1e-13
    @test density(below)(u) ≈ expected rtol=1e-13
end

@stestset "every shape is the term a plain copy of the column gives" begin
    for (observed, plain) in ((OR.shapes, OR.copied), (OR.component, OR.component_copied),
            (OR.levels_component, OR.levels_component_copied),
            (OR.completed, OR.completed_copied))
        rk, reference = RKBRMI(observed(COPIED)), RKBRMI(plain(COPIED))
        n = rk.model.layout.total
        @test n == reference.model.layout.total
        value, expected = density(rk), density(reference)
        for u in (fill(0.2, n), collect(range(-0.5, 0.6; length=n)))
            @test isfinite(value(u))
            @test value(u) ≈ expected(u) rtol=1e-13
        end
    end
end

@stestset "a component's anchors replay frozen" begin
    rk, reference = RKBRMI(OR.component(COPIED)), RKBRMI(OR.component_copied(COPIED))
    new = (; COPIED..., raw=NEW.raw, rawc=NEW.raw)
    u = [0.3, -0.4, 0.8]
    frozen, refit = map(freeze_constants -> density(reprocess(rk, new; freeze_constants))(u),
        (true, false))
    @test frozen ≈ density(reprocess(reference, new))(u) rtol=1e-13
    @test refit ≈ density(reprocess(reference, new; freeze_constants=false))(u) rtol=1e-13
    @test !isapprox(frozen, refit; rtol=1e-6)
    restored = RKBRMI(OR.component(new), brm_fitted_state(rk))
    @test density(restored)(u) ≈ frozen rtol=1e-13
end

@stestset "merged fragments read the response in either order" begin
    expected = only(brm_transform_constants(RKBRMI(OR.reported(TRAIN))))
    for merged in (merge(OR.observing(TRAIN), OR.reading(TRAIN)),
            merge(OR.reading(TRAIN), OR.observing(TRAIN)))
        @test only(brm_transform_constants(RKBRMI(merged))) == expected
    end
end

@stestset "replays keep, refit or restore the training anchors" begin
    rk = RKBRMI(OR.reported(TRAIN))
    @test graph_value(rk, :standardize_raw) ≈ anchored(TRAIN.raw, TRAIN.raw)
    for replay in (reprocess(rk, NEW), RKBRMI(OR.reported(NEW), brm_fitted_state(rk)))
        @test graph_value(replay, :standardize_raw) ≈ anchored(NEW.raw, TRAIN.raw)
        @test brm_transform_constants(replay) == brm_transform_constants(rk)
    end
    refit = reprocess(rk, NEW; freeze_constants=false)
    @test graph_value(refit, :standardize_raw) ≈ anchored(NEW.raw, NEW.raw)
end
