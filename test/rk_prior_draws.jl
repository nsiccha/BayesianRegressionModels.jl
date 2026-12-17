using Test, BayesianRegressionModels, Distributions, StanBlocks
using ReactiveKernels, ReactiveKernelsPPL
using Statistics: mean, var
import BridgeStan

const BRM = BayesianRegressionModels
include(joinpath(@__DIR__, "testset_filter.jl"))

@stestset "seeded native prior draws preserve conditional laws across designs" begin
    model = @brm begin
        scale ~ Exponential(1.0)
        slope ~ Normal(0.0, scale)
        mu = slope * dose
        y .~ Normal.(mu, 1.0)
    end
    prior = RKBRMI(model((; dose=[1.0, 2.0])))
    draws = rk_prior_draws(prior, 2048; seed=839)
    sample = rk_draw_values(prior, draws, (:scale, :slope))
    @test length(draws) == length(sample.scale) == 2048
    @test all(>(0), sample.scale)
    @test mean(sample.scale) ≈ 1 atol=0.08
    z = sample.slope ./ sample.scale
    for selected in (sample.scale .< log(2), sample.scale .>= log(2))
        @test abs(mean(z[selected])) < 0.12
        @test abs(var(z[selected]) - 1) < 0.20
    end
    first_dose, second_dose = [2.0], [3.0, 7.0]
    a = reprocess(prior, (; dose=first_dose))
    b = reprocess(prior, (; dose=second_dose, y=[-12.0, 18.0]))
    read_mu(rk, batch) = rk_draw_values(rk, batch, (:mu,)).mu
    read_a, read_b = read_mu(a, draws), read_mu(b, draws)
    again = rk_prior_draws(prior, length(draws); seed=839)
    @test read_mu(b, again) == read_b
    @test read_mu(a, again) == read_a
    @test read_a == [s .* first_dose for s in sample.slope]
    @test read_b == [s .* second_dose for s in sample.slope]
    @test first(read_mu(a, rk_prior_draws(prior, 1; seed=840))) != first(read_a)
    @test_throws ArgumentError rk_prior_draws(prior, 0; seed=1)
    @test_throws ArgumentError rk_prior_draws(RKBRMI(model((; dose=[1.0], y=[2.0]))), 1; seed=1)
    @test isempty(coordinate_names(prior.model.layout))
end

@stestset "native prior draws compared to Stan at the same physical parameters" begin
    model = @brm begin
        sigma ~ Exponential(1.0)
        slope ~ Normal(0.0, sigma)
        mu = slope * dose
        y .~ Normal.(mu, sigma)
    end
    prior = RKBRMI(model((; dose=[1.0, 2.0])))
    batch = rk_prior_draws(prior, 4; seed=723)
    design = (; dose=[0.3, 3.0, 7.1], y=zeros(3))
    native = rk_draw_values(reprocess(prior, design), batch, (:mu, :slope, :sigma))
    sb = SBBRMI(model(design); mod=@__MODULE__)
    stan = StanBlocks.stan_instantiate(sb).model
    names = BridgeStan.param_names(stan; include_tp=false, include_gq=false)
    outputs = BridgeStan.param_names(stan; include_tp=true, include_gq=false)
    descriptor = brm_descriptor(sb)
    mu_indices = brm_output_coordinates(descriptor, :mu, outputs)
    @test Set(names) == Set(("slope", "sigma"))
    for i in 1:length(batch)
        theta = [getproperty(native, Symbol(name))[i] for name in names]
        u = BridgeStan.param_unconstrain(stan, theta)
        quantities = BridgeStan.param_constrain(stan, u; include_tp=true, include_gq=false)
        @test quantities[mu_indices] ≈ native.mu[i]
    end
end

@stestset "native prior draws refuse parameter-dependent restricted mass" begin
    moving_bounds = @brm begin
        center ~ Normal(0, 1)
        bounded ~ restricted(Normal(0.2, 0.7), center, center + 2)
        y ~ Normal(bounded, 0.8)
    end
    # This prior needs sampled coordinates, whose moving declaration bounds
    # the ordinary RK planner still explicitly refuses.
    @test_throws "sampled or assigned live bounds are unsupported" RKBRMI(moving_bounds((;)))
    model = @brm begin
        center ~ Normal(0, 1)
        bounded ~ restricted(Normal(center, 0.7), 0.0, 2.0)
        y ~ Normal(bounded, 0.8)
    end
    rk = RKBRMI(model((;)))
    @test_throws "keeps sampled parameters" rk_prior_draws(rk, 2; seed=23)
end

@stestset "native prior draws normalize a fixed-bound restriction" begin
    model = @brm begin
        bounded ~ restricted(Normal(0.2, 0.7), 0.0, 2.0)
        y ~ Normal(bounded, 0.8)
    end
    prior = RKBRMI(model((;)))
    draws = rk_prior_draws(prior, 2048; seed=72)
    values = rk_draw_values(prior, draws, (:bounded,)).bounded
    law = Distributions.truncated(Normal(0.2, 0.7), 0.0, 2.0)
    @test all(x -> 0 < x < 2, values)
    @test mean(values) ≈ mean(law) atol=0.04
    @test var(values) ≈ var(law) atol=0.025
end

@stestset "prior replay keeps the fitted HSGP basis on constant designs" begin
    model = @brm begin
        mu ~ 0 + hsgp(t; k=3)
        y .~ Normal.(mu, 1.0)
    end
    times = [-1.0, 0.5, 2.0, 3.0]
    prior = RKBRMI(model((; t=times)))
    draws = rk_prior_draws(prior, 4; seed=768)
    fitted = rk_draw_values(prior, draws, (:mu,)).mu
    for i in (2, 3)
        target = reprocess(prior, (; t=fill(times[i], 2)))
        @test isempty(coordinate_names(target.model.layout))
        repeated = rk_draw_values(target, draws, (:mu,)).mu
        for j in 1:length(draws)
            @test repeated[j] ≈ fill(fitted[j][i], 2)
        end
    end
end

@stestset "the prior's replay target reads the same hierarchical parameter points" begin
    model = @brm begin
        scale ~ Exponential(1.0)
        slope ~ Normal(0.0, scale)
        mu = slope * dose
        y .~ Normal.(mu, 1.0)
    end
    prior = RKBRMI(model((; dose=[1.0, 2.0])))
    # The batch's points are packed draws of the model conditioned on its
    # omitted response: the layout holds every parameter the response reads.
    batch = rk_prior_draws(prior, 2; seed=5)
    fit = rk_generated_replay(prior, batch).backend
    @test isempty(coordinate_names(prior.model.layout))
    @test BRM._rk_omitted_responses(parent(prior)) == (:y,)
    names = coordinate_names(fit.model.layout)
    @test Set(names) == Set((:scale, :slope))
    U = zeros(length(names), 2)
    U[only(findall(==(:scale), names)), :] = log.([0.5, 1.25])
    U[only(findall(==(:slope), names)), :] = [-1.0, 3.0]
    function read_design(dose)
        # Measured outcomes on a reporting design never change the prior fit.
        rk = reprocess(prior, (; dose, y=fill(11.0, length(dose))))
        @test isempty(coordinate_names(rk.model.layout))
        values = rk_generated_replay(rk, batch).backend
        @test values.model === fit.model
        rk_draw_values(values, U, (:scale, :slope, :mu))
    end
    a, b = [3.0, 4.0], [5.0]
    first_a, first_b = read_design(a), read_design(b)
    @test read_design(b) == first_b
    @test read_design(a) == first_a
    for (dose, values) in ((a, first_a), (b, first_b))
        @test values.scale ≈ [0.5, 1.25]
        @test values.slope == [-1.0, 3.0]
        @test values.mu == [-dose, 3 .* dose]
    end
end

@stestset "the prior's replay target retains shared group effects and cell readouts" begin
    model = @brm begin
        eta ~ 1 + (1 | p | subject)
        offset ~ 1 + (1 | p | subject)
        sd(:, p) ~ Exponential(1)
        cor(:, p) ~ LKJCholesky(2, 2)
        curve ~ kernel(dose, eta, offset, y) do d, a, b, obs
            location = b + d * exp(a)
            obs ~ normal(location, 1.0)
            location
        end
    end
    data = (; subject=["s2", "s1"], dose=[1.0, 2.0])
    prior = RKBRMI(model(data))
    @test isempty(coordinate_names(prior.model.layout))
    batch = rk_prior_draws(prior, 1; seed=5)
    fit = rk_generated_replay(prior, batch).backend
    U = reshape(collect(range(-0.4, 0.4; length=fit.model.layout.total)), :, 1)
    @test size(U, 1) > 4
    function values_on(dose)
        target = reprocess(prior, merge(data, (; dose, y=[0.5, 0.2])))
        values = rk_generated_replay(target, batch).backend
        map(only, rk_draw_values(values, U, (:eta, :offset, :curve)))
    end
    a, b = values_on(data.dose), values_on(2 .* data.dose)
    @test a.eta == b.eta
    @test a.offset == b.offset
    @test a.curve ≈ a.offset .+ data.dose .* exp.(a.eta)
    @test b.curve ≈ b.offset .+ 2 .* data.dose .* exp.(b.eta)
    draws = rk_prior_draws(prior, 4; seed=174)
    first_design = rk_draw_values(prior, draws, (:eta, :offset, :curve))
    doubled = 2 .* data.dose
    replay = reprocess(prior, merge(data, (; dose=doubled)))
    second_design = rk_draw_values(replay, draws, (:eta, :offset, :curve))
    @test first_design.eta == second_design.eta
    @test first_design.offset == second_design.offset
    for i in 1:length(draws)
        @test second_design.curve[i] ≈ first_design.offset[i] .+ doubled .* exp.(first_design.eta[i])
    end
end

# An RK program that binds no observation is the whole model, conditioned on
# nothing. Which of its declarations the sampler still fits is RKPPL's activity
# analysis: a restriction whose mass moves with a sampled value, and a measured
# covariate's latent values, which the measurement conditions. It must agree
# with the Stan backend's declaration plan on the same model: the parameters
# the Stan prior-only program still samples. BRM's own part is the shape of an
# omitted declaration: its omitted top-level responses (`_rk_omitted_responses`)
# are the Stan plan's top-level observation declarations.
@stestset "RKPPL's roles of a prior-only program are the Stan declaration plan's" begin
    model_regression = @brm begin
        sigma ~ Exponential(1)
        mu ~ 1 + x
        y .~ Normal.(mu, sigma)
    end
    model_direct = @brm begin
        a ~ Normal(0, 1)
        y ~ Normal(a, 1)
    end
    model_hierarchical_assignment = @brm begin
        scale ~ Exponential(1.0)
        slope ~ Normal(0.0, scale)
        mu = slope * dose
        y .~ Normal.(mu, 1.0)
    end
    model_scalar_constant_prior = @brm begin
        a ~ Normal(a0, 1)
        y ~ Normal(a, 1)
    end
    model_group_effects = @brm begin
        sigma ~ Exponential(1)
        mu ~ 1 + (1 | g)
        y .~ Normal.(mu, sigma)
    end
    model_hsgp = @brm begin
        mu ~ 0 + hsgp(t; k=3)
        y .~ Normal.(mu, 1.0)
    end
    model_restricted_moving = @brm begin
        center ~ Normal(0, 1)
        bounded ~ restricted(Normal(0.2, 0.7), center, center + 2)
        y ~ Normal(bounded, 0.8)
    end
    model_restricted_fixed = @brm begin
        bounded ~ restricted(Normal(0.2, 0.7), 0.0, 2.0)
        y ~ Normal(bounded, 0.8)
    end
    model_restricted_data_bound = @brm begin
        bounded ~ restricted(Normal(0.2, 0.7), lo, 2.0)
        y ~ Normal(bounded, 0.8)
    end
    model_observation_only_law = @brm begin
        y ~ Poisson(lambda0)
    end
    model_dirichlet = @brm begin
        p ~ Dirichlet(alpha)
        y ~ Categorical(p)
    end
    model_measurement_error = @brm begin
        mu ~ 1 + me(x, 0.5)
        latent(mu, me(x)) ~ Normal(0.5, 1.5)
        y .~ Normal.(mu, 1.0)
    end
    model_bound_and_omitted = @brm begin
        mu ~ 1 + x
        y1 .~ Normal.(mu, 1.0)
        y2 .~ Normal.(mu, 1.0)
    end
    cases = Pair{String,Any}[
        "regression" => model_regression((; x=[-0.2, 0.4, 0.8])),
        "direct" => model_direct((;)),
        "hierarchical-assignment" => model_hierarchical_assignment((; dose=[1.0, 2.0])),
        "scalar-constant-prior" => model_scalar_constant_prior((; a0=0.3)),
        "group-effects" => model_group_effects((; g=["a", "b", "a", "c"])),
        "hsgp" => model_hsgp((; t=[-1.0, 0.5, 2.0, 3.0])),
        "restricted-moving" => model_restricted_moving((;)),
        "restricted-fixed" => model_restricted_fixed((;)),
        "restricted-data-bound" => model_restricted_data_bound((; lo=0.0)),
        "observation-only-law" => model_observation_only_law((; lambda0=2.5)),
        "dirichlet" => model_dirichlet((; alpha=[1.0, 1.0, 1.0])),
        "measurement-error" => model_measurement_error((; x=[0.1, 0.5, 0.9])),
        "bound-and-omitted" => model_bound_and_omitted((; x=[0.0, 1.0], y1=[0.2, 0.4])),
    ]
    for (label, brmi) in cases
        @testset "$label" begin
            sb = SBBRMI(brmi; BRM._rk_cell_module(brmi)...)
            triage = BRM._sb_observation_triage(sb)
            responses = BRM._rk_omitted_responses(brmi)
            @test Set(responses) == Set(t for t in triage.unbound if !occursin('.', string(t)))
            # The planner refuses this model's sampled bounds on either route.
            label == "restricted-moving" && return
            rk = RKBRMI(brmi)
            unconditioned = isempty(BRM._rk_conditioned_names(rk.plan))
            @test unconditioned == (triage.bound == 0)
            if unconditioned
                plan = generative_plan(sb)
                @test responses == Tuple(d.target for d in plan.declarations
                    if d.role === :observation && isempty(d.context))
                stan_sampled = [o.name for o in StanBlocks.stan_descriptor(plan.model).outputs
                    if o.kind === :parameter]
                native = unique(BRM._rk_record_root.(coordinate_names(rk.model.layout)))
                @test isempty(native) == isempty(stan_sampled)
                @test all(n -> any(s -> startswith(string(s), string(n)), stan_sampled), native)
            end
        end
    end
    # A measured covariate conditions its latent true values, so prior draws
    # refuse the program rather than draw them from their prior alone.
    measured = RKBRMI(model_measurement_error((; x=[0.1, 0.5, 0.9])))
    @test_throws "keeps sampled parameters: me_x" rk_prior_draws(measured, 2; seed=3)
end
