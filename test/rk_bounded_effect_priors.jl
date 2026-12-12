# Run: julia --project=test test/rk_bounded_effect_priors.jl
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

const BOUNDED_EFFECT_DATA = (; y=[0.1, -0.3, 0.5, 0.2],
    ramp=[0.0, 0.2, 0.7, 1.0], lo=-1.3, hi=0.2, scale=0.4)

function bounded_effect_parity(brmi; stan=true, mapping=nothing)
    rk, problem = consumer_problem(brmi)
    if stan
        sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
        code = StanBlocks.stan_code(sb)
        @test StanBlocks.stanc_check(code; warn_pedantic=false).ok
        folder = joinpath(tempdir(), "brm-bounded-effects")
        mkpath(folder)
        sp = StanBlocks.stan_instantiate(sb; path=joinpath(folder, string(hash(code)) * ".stan"))
        transport = mapping === nothing ?
            brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(sp.model)) : nothing
        for u in (zeros(LogDensityProblems.dimension(problem)),
                [0.2sin(i) for i in 1:LogDensityProblems.dimension(problem)])
            if mapping !== nothing
                check_consumer_stan(problem, sp, mapping, rk, u)
                continue
            end
            value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
            su = brm_rk_point_to_stan(transport, u)
            sg = similar(su)
            sv, _ = BridgeStan.log_density_gradient!(sp.model, su, sg; propto=false, jacobian=true)
            @test value ≈ sv + transport.logdensity_offset atol=2e-10 rtol=2e-10
            @test gradient ≈ brm_stan_gradient_to_rk(transport, u, sg) atol=2e-8 rtol=2e-8
        end
    end
    rk, problem
end

@stestset "bounded formula coefficient spellings preserve support and density" begin
    builders = (
        @brm(begin
            mu ~ 0 + ramp
            effect(mu, ramp) ~ truncated(Normal(0, 0.4); upper=0)
            y .~ Normal.(mu, 1)
        end),
        @brm(begin
            mu ~ 0 + ramp
            effect(mu, ramp) ~ truncated(Normal(0, 0.4), -Inf, 0)
            y .~ Normal.(mu, 1)
        end),
        @brm(begin
            mu ~ 0 + ramp
            effect(mu, ramp) ~ restricted(Normal(0, 0.4); upper=0)
            y .~ Normal.(mu, 1)
        end),
        @brm(begin
            mu ~ 0 + ramp
            effect(mu, ramp) ~ Normal(0, 0.4; upper=0)
            y .~ Normal.(mu, 1)
        end))
    workaround = (@brm begin
        b ~ truncated(Normal(0, 0.4); upper=0)
        mu = b .* ramp
        y .~ Normal.(mu, 1)
    end)(BOUNDED_EFFECT_DATA)
    wrk, wp = consumer_problem(workaround)
    for (i, builder) in enumerate(builders)
        brmi = builder(BOUNDED_EFFECT_DATA)
        rk, problem = bounded_effect_parity(brmi)
        @test popcoefnames(brmi, :mu) == [:ramp]
        records = [r for r in BRM._rk_coordinate_records(rk.plan) if r.kind === :population]
        @test only(records).coefficient === :ramp
        @test LogDensityProblems.dimension(problem) == 1
        for z in (-0.8, 0.0, 0.7)
            oracle(u) = begin
                beta = -exp(only(u))
                logpdf(Normal(0, 0.4), beta) + (i <= 2 ? log(2) : 0) + only(u) +
                    sum(logpdf.(Normal.(beta .* BOUNDED_EFFECT_DATA.ramp, 1), BOUNDED_EFFECT_DATA.y))
            end
            value, gradient = check_consumer_point(problem, [z], oracle)
            wv, wg = LogDensityProblems.logdensity_and_gradient(wp, [z])
            @test value ≈ wv - (i <= 2 ? 0 : log(2)) atol=1e-12
            @test gradient ≈ wg atol=1e-12
        end
    end
    # The workaround has the same density, but no formula coefficient address.
    @test isempty([r for r in BRM._rk_coordinate_records(wrk.plan) if r.kind === :population])
end

@stestset "mixed bounded coefficients read runtime data and replay" begin
    builder = @brm begin
        mu ~ 1 + ramp
        effect(mu, ramp) ~ restricted(Normal(0.1, scale), lo, hi)
        y .~ Normal.(mu, 1)
    end
    before = deepcopy(BOUNDED_EFFECT_DATA)
    rk, problem = bounded_effect_parity(builder(before); stan=false)
    for u in ([0.2, -0.3], [-0.4, 0.6])
        oracle(v) = begin
            beta = uniform_value(v[2], before.lo, before.hi)
            logpdf(Normal(), v[1]) + logpdf(Normal(0.1, before.scale), beta) +
                uniform_logjac(v[2], before.lo, before.hi) +
                sum(logpdf.(Normal.(v[1] .+ beta .* before.ramp, 1), before.y))
        end
        check_consumer_point(problem, u, oracle)
    end
    moved = merge(before, (; lo=-2.0, hi=-0.1, scale=0.7))
    @test_throws "prior input" reprocess(rk, moved)
    replay = reprocess(rk, moved; freeze_constants=false)
    fresh = RKBRMI(builder(moved))
    rp = rk_logdensity_problem(replay; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    fp = rk_logdensity_problem(fresh; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    @test LogDensityProblems.logdensity(rp, [0.2, -0.3]) ≈
          LogDensityProblems.logdensity(fp, [0.2, -0.3])
    @test isequal(before, BOUNDED_EFFECT_DATA)
end

@stestset "bounded matrix coefficients read per-column data" begin
    data = merge(BOUNDED_EFFECT_DATA, (; X=[0.2 0.5; -0.3 0.7; 0.8 -0.1; 0.1 0.4],
        lows=[-1.0, -0.4], highs=[0.3, 0.8], scales=[0.5, 0.7]))
    builder = @brm begin
        mu ~ 1 + X
        effect(mu, X) .~ restricted.(Normal.(0, scales), lows, highs)
        y .~ Normal.(mu, 1)
    end
    before = deepcopy(data)
    rk, problem = bounded_effect_parity(builder(data); stan=false)
    oracle(u) = begin
        beta = [uniform_value(u[j+1], data.lows[j], data.highs[j]) for j in 1:2]
        logpdf(Normal(), u[1]) + sum(logpdf.(Normal.(0, data.scales), beta)) +
            sum(uniform_logjac(u[j+1], data.lows[j], data.highs[j]) for j in 1:2) +
            sum(logpdf.(Normal.(u[1] .+ data.X * beta, 1), data.y))
    end
    for u in ([0.2, -0.3, 0.1], [-0.4, 0.6, -0.2])
        check_consumer_point(problem, u, oracle)
    end
    @test isequal(data, before)
end

@stestset "bounded coefficient blocks and other real-line families" begin
    data = merge(BOUNDED_EFFECT_DATA, (; X=[0.2 0.5; -0.3 0.7; 0.8 -0.1; 0.1 0.4],
        g=["a", "b", "a", "b"], c=[1, 2, 3, 2], z=[0.3, -0.1, 0.4, 0.1],
        lows=[-1.0, -0.4], highs=[0.3, 0.8], scales=[0.5, 0.7]))
    cases = (
        @brm(begin
            mu ~ 1 + ramp
            effect(mu, ramp) ~ Uniform(-1.3, 0.2)
            y .~ Normal.(mu, 1)
        end),
        @brm(begin
            mu ~ 1 + X
            effect(mu, X) .~ truncated.(Normal.(0, scales), [-1.0, -0.4], [0.3, 0.8])
            y .~ Normal.(mu, 1)
        end),
        @brm(begin
            mu ~ 0 + factor(g)
            effect(mu, g) .~ restricted.(Normal.(0, scales), [-1.0, -0.4], [0.3, 0.8])
            y .~ Normal.(mu, 1)
        end),
        @brm(begin
            mu ~ 1 + mo(c)
            effect(mu, :) ~ truncated(Cauchy(0, 0.7), -1.3, 0.2)
            y .~ Normal.(mu, 1)
        end),
        @brm(begin
            mu ~ 1 + ramp
            nu ~ 1 + ramp
            effect(:, :) ~ truncated(Normal(0, 0.4), -1.3, 0.2)
            y .~ Normal.(mu, 1)
            z .~ Normal.(nu, 1)
        end),
        @brm(begin
            c .~ CategoricalLogit.(@brm(1 + ramp))
            effect(c, ramp) ~ restricted(Normal(0, 0.4), -1.3, 0.2)
        end))
    for (i, builder) in enumerate(cases)
        # Literal vector support metadata currently fails in StanBlocks'
        # descriptor (snag read-brm-descrip-3c2967c1). The compiled Stan target
        # remains an independent oracle, using a complete named coordinate map.
        mapping = i == 2 ? [Symbol("pop_mu.beta_pop_1") => "pop_mu_beta_pop.1",
            Symbol("pop_mu.beta_pop_2.1") => "pop_mu_beta_pop.2",
            Symbol("pop_mu.beta_pop_2.2") => "pop_mu_beta_pop.3"] : nothing
        rk, problem = bounded_effect_parity(builder(data); mapping, stan=i != 6)
        if i == 6
            # SBBRMI's concise class block currently accepts unbounded Normals
            # only. Check this RK class block against the categorical density.
            oracle(u) = begin
                beta = [uniform_value(u[j+2], data.lo, data.hi) for j in 1:2]
                prior = sum(logpdf.(Normal(), u[1:2])) +
                    sum(logpdf.(Normal(0, 0.4), beta)) +
                    sum(uniform_logjac(u[j+2], data.lo, data.hi) for j in 1:2)
                prior + sum(eachindex(data.c)) do row
                    logits = [0.0; u[1:2] .+ beta .* data.ramp[row]]
                    logits[data.c[row]] - LogExpFunctions.logsumexp(logits)
                end
            end
            check_consumer_point(problem, [0.2, -0.3, 0.1, 0.4], oracle)
        end
    end
    for family in (:(Laplace(0.2, 0.7)), :(Logistic(0.2, 0.7)),
            :(LocationScale(0.2, 0.7, TDist(4))))
        builder = brm(quote
            mu ~ 0 + ramp
            effect(mu, ramp) ~ truncated($family, -1.3, 0.2)
            y .~ Normal.(mu, 1)
        end; mod=@__MODULE__)
        bounded_effect_parity(builder(data))
    end
end

@stestset "bounded coefficient inputs are validated" begin
    builder = @brm begin
        mu ~ 0 + ramp
        effect(mu, ramp) ~ truncated(Normal(0, 1), lo, hi)
        y .~ Normal.(mu, 1)
    end
    @test_throws "lower < upper" RKBRMI(builder(merge(BOUNDED_EFFECT_DATA, (; lo=1.0, hi=0.0))))
    @test_throws "NaN" RKBRMI(builder(merge(BOUNDED_EFFECT_DATA, (; lo=NaN))))
    @test_throws "numeric constant or scalar data" RKBRMI((@brm begin
        bound ~ Normal(0, 1)
        mu ~ 0 + ramp
        effect(mu, ramp) ~ truncated(Normal(0, 1); upper=bound)
        y .~ Normal.(mu, 1)
    end)(BOUNDED_EFFECT_DATA))
end
