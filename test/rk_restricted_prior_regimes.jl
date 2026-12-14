# A restricted prior's moving mass is part of the joint target even when
# every response is omitted. Ordinary unused priors still forward-generate.
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

@stestset "prior-only moving restrictions retain their sampled dependency closure" begin
    direct = @brm begin
        m ~ Normal(0, 1)
        a ~ restricted(Normal(m, 1); lower=lo)
        unused ~ Normal(0, 1)
        y ~ Normal(a, 1)
    end
    indirect = @brm begin
        scale ~ Exponential(1)
        m ~ Normal(0, scale)
        location = 2m
        a ~ restricted(Normal(location, 0.7); lower=lo)
        unused ~ Normal(0, 1)
        y ~ Normal(a, 1)
    end
    for (label, model, expected) in (("direct", direct, Set((:m, :a))),
            ("indirect", indirect, Set((:scale, :m, :a))))
        brmi = model((; lo=0.2))
        rk, problem = consumer_problem(brmi)
        names = coordinate_names(rk.model.layout)
        @test Set(names) == expected
        @test isempty(BRM._rk_conditioned_names(rk.plan))
        # The prior nothing reads leaves the sampler, as does the response.
        @test issubset((:unused, :y), authored_roles(BRM.rk_bound_plan(rk)).generated)
        @test_throws "keeps sampled parameters" rk_prior_draws(rk, 2; seed=23)
        sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
        stan = consumer_stan(brmi, "restricted-prior-" * label)
        transport = brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan.model))
        @test length(transport.pairs) == length(expected)
        oracle = function (u)
            m = u[coordinate(names, :m)]
            ua = u[coordinate(names, :a)]
            a = 0.2 + exp(ua)
            if label == "direct"
                return logpdf(Normal(0, 1), m) + logpdf(Normal(m, 1), a) + ua
            end
            us = u[coordinate(names, :scale)]
            scale = exp(us)
            logpdf(Exponential(1), scale) + us + logpdf(Normal(0, scale), m) +
                logpdf(Normal(2m, 0.7), a) + ua
        end
        for u in (zeros(length(names)), fill(0.13, length(names)),
                collect(range(-0.3, 0.4; length=length(names))))
            value, gradient = check_consumer_point(problem, u, oracle)
            sv, sg = BridgeStan.log_density_gradient(stan.model,
                brm_rk_to_stan(transport, u); propto=false, jacobian=true)
            @test value ≈ sv atol=2e-11 rtol=2e-11
            @test gradient ≈ brm_stan_to_rk(transport, sg) atol=2e-10 rtol=2e-10
        end
    end
end

@stestset "constant-mass prior restrictions still forward-generate" begin
    fixed = @brm begin
        a ~ restricted(Normal(0.2, 0.7), 0.0, 2.0)
        y ~ Normal(a, 1)
    end
    half = @brm begin
        scale ~ Exponential(1)
        a ~ restricted(Normal(0, scale); lower=0.)
        y ~ Normal(a, 1)
    end
    normalized = @brm begin
        m ~ Normal(0, 1)
        a ~ truncated(Normal(m, 1); lower=0.)
        y ~ Normal(a, 1)
    end
    for model in (fixed, half, normalized)
        rk = RKBRMI(model((;)))
        @test isempty(coordinate_names(rk.model.layout))
        problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, Float64[])
        @test value == 0.0
        @test isempty(gradient)
        draws = rk_prior_draws(rk, 3; seed=32)
        values = rk_draw_values(rk, draws, (:a,)).a
        @test all(>(0), values)
        @test length(values) == 3
    end
end
