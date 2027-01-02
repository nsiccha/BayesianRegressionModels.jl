include(joinpath(@__DIR__, "rk_consumer_support.jl"))

module MonotonicBudgets
using BayesianRegressionModels, Distributions, StanBlocks

const data = (; c=[1, 1, 2, 3], x=[-0.6, 0.2, 0.4, 0.8], subject=[1, 2, 1, 2],
    ya=[0.2, -0.1, 0.4, 0.3], yb=[-0.3, 0.2, 0.1, 0.5])
const joint = @brm begin
    sigma ~ Exponential(1.0)
    mu_a ~ 1 + x + mo(c) + (1 | p | subject)
    mu_b ~ 1 + x + (1 | p | subject)
    sd(:, p) ~ r2d2(mean_R2=0.5, prec_R2=2.0, concentration=1.0,
        reference_scale=sigma, include=(:population,))
    ya .~ Normal.(mu_a, sigma)
    yb .~ Normal.(mu_b, sigma)
end
const repeated = @brm begin
    sigma ~ Exponential(1.0)
    mu_a ~ 1 + mo(c) + x
    mu_b ~ 1 + x + mo(c)
    effect(mu_a, :) ~ r2d2(R2=Beta(1, 1), tau_bsv=1.2)
    effect(mu_b, :) ~ r2d2(R2=Beta(1, 1), tau_bsv=0.7)
    ya .~ Normal.(mu_a, sigma)
    yb .~ Normal.(mu_b, sigma)
end
end

function prior_and_mean(rk, u)
    bound = rk_bound_data(rk)
    query = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, keys(bound)...), want=(:prior, :mu_a), bound)
    Base.invokelatest(query, u)
end

function check_monotonic_budget(builder, joint)
    data = MonotonicBudgets.data
    brmi = builder(data)
    rk, problem = consumer_problem(brmi)
    sb = SBBRMI(brmi; mod=MonotonicBudgets, total_groups=())
    stan = build_stan(sb, joint ? "joint-monotonic-budget" : "repeated-monotonic-budget")
    t = brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan.model))
    if joint
        @test count(p -> p.address.kind === :ranef_r2, t.pairs) == 1
        @test count(p -> p.address.kind === :ranef_shares, t.pairs) == 4
    else
        @test (:r2d2_mu_a_R2, :r2d2_mu_b_R2) ⊆ t.rk_names
    end
    function position(predictor, kind, key)
        p = only(p for p in t.pairs if p.address.kind === kind &&
            p.address.predictor === predictor && p.address[key] === :mo_c)
        coordinate(t.rk_names, p.rk)
    end
    beta = position(:mu_a, :population, :coefficient)
    increment = position(:mu_a, :simplex, :term)
    if !joint
        @test beta != position(:mu_b, :population, :coefficient)
        @test increment != position(:mu_b, :simplex, :term)
    end
    design = map(v -> v[3:3], data)
    replays = (reprocess(rk, design), RKBRMI(builder(design), brm_fitted_state(rk)))
    # On these four rows the contrast is [0, 0, a, 1]. Its sample variance
    # changes with a even though the codes and their frequencies stay fixed.
    for (a, variance) in ((0.25, 43/192), (0.75, 51/192))
        u = collect(range(-0.43, 0.51; length=length(t)))
        u[beta] = 0.61
        u[increment] = log(a / (1 - a)) / sqrt(2)
        draw = constrain(rk.model.layout, u)
        @test draw.mo_c.simplex_incr[1] ≈ a
        # Two margins, then mu_a's x and mo(c), then mu_b's x. In the
        # separate budgets mo(c) comes first for mu_a and last for mu_b.
        allocated = if joint
            r2 = draw.b_p_subject_r2d2_1_R2
            draw.sigma^2 * draw.b_p_subject_r2d2_1_phi[4] * r2 / (1 - r2)
        else
            1.2^2 * draw.r2d2_mu_a_phi[1] * draw.r2d2_mu_a_R2
        end
        prior, mu = prior_and_mean(rk, u)
        v = copy(u)
        v[beta] = 0.0
        @test first(prior_and_mean(rk, v)) - prior ≈ u[beta]^2 * variance / (2 * allocated)
        for replay in replays
            @test BRM._rk_layout_coordinate_names(replay) == t.rk_names
            replay_prior, replay_mu = prior_and_mean(replay, u)
            @test replay_prior ≈ prior atol=1e-12
            @test replay_mu ≈ mu[3:3] atol=1e-12
        end
        stan_u = brm_rk_to_stan(t, u)
        @test brm_stan_to_rk(t, stan_u) == u
        @test brm_check_coordinate_transport(t, rk, stan.model, u).max_error <= 1e-12
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        sv, sg = BridgeStan.log_density_gradient(stan.model, stan_u;
            propto=false, jacobian=true)
        @test value ≈ sv atol=2e-11 rtol=2e-11
        @test gradient ≈ brm_stan_gradient_to_rk(t, u, sg) atol=2e-10 rtol=2e-10
    end
end

@stestset "joint monotonic R2D2 budget" begin
    check_monotonic_budget(MonotonicBudgets.joint, true)
end
@stestset "repeated monotonic R2D2 budgets" begin
    check_monotonic_budget(MonotonicBudgets.repeated, false)
end
