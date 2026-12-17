# julia --project=test test/julia_syntax_shared_laws.jl
# A scalar law has no row count. The observation supplies it, also on replay.
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

const fixed_law = @brm begin
    t ~ Normal(0, 1)
    y .~ Normal(0, 1)
end
const fixed_broadcast = @brm begin
    t ~ Normal(0, 1)
    y .~ Normal.(0, 1)
end
const sampled_law = @brm begin
    t ~ Normal(0, 1)
    y .~ Normal(t, 1)
end
const sampled_broadcast = @brm begin
    t ~ Normal(0, 1)
    y .~ Normal.(t, 1)
end

rows(n) = (; y=collect(1:n) ./ 3)
normal_terms(y, mu) = @. -(log(2π) + (y - mu)^2) / 2
stan_backend(model) = SBBRMI(model; mod=@__MODULE__, total_groups=())

function check_shared(rk, sb, u, terms, prior, gradient; grouped=false)
    # RK retains the individual terms within a cell. Stan reports their sum.
    stan_terms = grouped ? sum.(terms) : terms
    plan = rk_bound_plan(rk)
    per_row = Base.invokelatest(prepare_query(rk.model, plan, :pointwise), u)
    @test axes(per_row.y) == axes(terms)
    for (actual, expected) in zip(per_row.y, terms)
        @test actual ≈ expected atol=1e-12
    end
    @test Base.invokelatest(prepare_query(rk.model, plan, :likelihood), u) ≈
        sum(stan_terms) atol=1e-12
    problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    rk_pair = LogDensityProblems.logdensity_and_gradient(problem, u)

    stan = StanBlocks.stan_instantiate(sb).model
    @test BridgeStan.param_unc_num(stan) == length(u) == rk.model.layout.total
    stan_pair = BridgeStan.log_density_gradient(stan, u; propto=false, jacobian=true)
    names = BridgeStan.param_names(stan; include_tp=false, include_gq=true)
    values = BridgeStan.param_constrain(stan, u; include_tp=false, include_gq=true,
        rng=BridgeStan.StanRNG(stan, 1))
    @test values[startswith.(names, "y_likelihood.")] ≈ stan_terms atol=1e-12
    for (lp, grad) in (rk_pair, stan_pair)
        @test lp - prior ≈ sum(stan_terms) atol=1e-11
        @test grad ≈ gradient atol=1e-11
    end
end

@stestset "shared normal observation laws use the response length on both backends" begin
    t = 0.37
    for (label, build, sampled) in (("fixed", fixed_law, false),
            ("fixed dotted", fixed_broadcast, false), ("sampled", sampled_law, true),
            ("sampled dotted", sampled_broadcast, true))
        @testset "$label" begin
            model = build(rows(3))
            fit_rk = check_rk_source_roundtrip(RKBRMI(model))
            fit_sb = stan_backend(model)
            for n in (3, 1, 5)
                data = rows(n)
                rk = n == 3 ? fit_rk : reprocess(fit_rk, data)
                sb = n == 3 ? fit_sb : reprocess(fit_sb, data)
                @test rk.model === fit_rk.model
                @test StanBlocks.stan_code(sb) == StanBlocks.stan_code(fit_sb)
                if sampled
                    slope = sum(data.y) - n*t
                    check_shared(rk, sb, [t], normal_terms(data.y, t),
                        logpdf(Normal(), t), [slope - t])
                else
                    # The unused prior is simulated outside both targets.
                    check_shared(rk, sb, Float64[], normal_terms(data.y, 0.0),
                        0.0, Float64[])
                end
            end
        end
    end
    # Keep a nuisance coordinate in the target to test a zero likelihood slope.
    data = rows(3)
    model = @brm data begin
        t ~ Normal(0, 1)
        y .~ Normal(0 * t, 1)
    end
    check_shared(RKBRMI(model), stan_backend(model), [t], normal_terms(data.y, 0.0),
        logpdf(Normal(), t), [-t])
end

@stestset "one categorical law takes the probability vector whole" begin
    data = (; y=[1, 2, 2])
    # The two-part simplex has one unconstrained coordinate. Include its
    # Jacobian in the prior and the derivative of the transformed density.
    t = 0.37
    p = LogExpFunctions.logistic(sqrt(2) * t)
    probs = [p, 1-p]
    prior = logpdf(Dirichlet([2.0, 5.0]), probs) + log(sqrt(2) * p * (1-p))
    slope = sqrt(2) * (2 + count(==(1), data.y) - (7 + length(data.y)) * p)
    for model in (
        @brm(data, begin
            s ~ Dirichlet([2.0, 5.0])
            y .~ Categorical(s)
        end),
        @brm(data, begin
            s ~ Dirichlet([2.0, 5.0])
            y .~ Categorical.(Ref(s))
        end))
        check_shared(check_rk_source_roundtrip(RKBRMI(model)), stan_backend(model),
            [t], log.(probs[data.y]), prior, [slope])
    end
end

@stestset "a matching row count does not make a simplex elementwise" begin
    data = (; y=[1, 2], p=[0.3, 0.7])
    @test_throws DomainError Categorical.(data.p)
    @test_throws "Write `y .~ Categorical.(Ref(p))`" brm(data,
        "y .~ Categorical.(p)"; mod=@__MODULE__)
    @test_throws "Write `y .~ Categorical(p)`" brm(data,
        "y ~ Categorical(p)"; mod=@__MODULE__)
    @test_throws "Write `y .~ Categorical.(Ref(s))`" @brm data begin
        s ~ Dirichlet([2.0, 5.0])
        y .~ Categorical.(s)
    end
    @test_throws ArgumentError brm(rows(3), "y .~ MvNormal.(y, 1)"; mod=@__MODULE__)
end

@brm function measured(y, loc)
    y .~ Normal(loc, 1)
    return loc
end

@stestset "shared normal in a component and in ragged plate cells" begin
    data = rows(3)
    component = @brm data begin
        t ~ Normal(0, 1)
        block ~ measured(y, t)
    end
    t = 0.37
    slope = sum(data.y) - length(data.y) * t
    check_shared(check_rk_source_roundtrip(RKBRMI(component)), stan_backend(component),
        [t], normal_terms(data.y, t), logpdf(Normal(), t), [slope - t])

    ragged = (; y=[[0.1], [0.2, 0.4]])
    cells = @brm ragged begin
        t ~ Normal(0, 1)
        @plate for i in eachindex(y)
            y[i] .~ Normal.(t, 1)
        end
    end
    terms = [normal_terms(yi, t) for yi in ragged.y]
    slope = sum(sum, ragged.y) - sum(length, ragged.y) * t
    check_shared(check_rk_source_roundtrip(RKBRMI(cells)), stan_backend(cells),
        [t], terms, logpdf(Normal(), t), [slope - t]; grouped=true)
    @test_throws "write an elementwise cell law" macroexpand(@__MODULE__, :(@brm begin
        t ~ Normal(0, 1)
        @plate for i in eachindex(y)
            y[i] .~ Normal(t, 1)
        end
    end))
end

@stestset "a plate keeps the written law when a slice needs an alias" begin
    data = (; y=[[0.2, 0.5], [0.6]])
    @test_throws "Write `y[i] .~ Normal.(v[i] + sum(v), 1)`" @brm data begin
        v[1:2] .~ Normal.(0, 1)
        @plate for i in eachindex(y)
            y[i] ~ Normal(v[i] + sum(v), 1)
        end
    end
    model = @brm data begin
        v[1:2] .~ Normal.(0, 1)
        @plate for i in eachindex(y)
            y[i] .~ Normal.(v[i] + sum(v), 1)
        end
    end
    v = [0.1, 0.4]
    mu = v .+ sum(v)
    terms = [normal_terms(data.y[i], mu[i]) for i in eachindex(data.y)]
    # Each coordinate shifts the means of its own cell and of every cell.
    slopes = [sum(data.y[i] .- mu[i]) for i in eachindex(data.y)]
    check_shared(check_rk_source_roundtrip(RKBRMI(model)), stan_backend(model), v,
        terms, sum(logpdf.(Normal(), v)), slopes .+ sum(slopes) .- v; grouped=true)
end

@stestset "omitting a response on prediction replay" begin
    for build in (fixed_law, fixed_broadcast, sampled_law, sampled_broadcast)
        model = build(rows(3))
        fit = RKBRMI(model)
        # ReactiveKernelsPPL 0.2 binds a model that holds no data column, so
        # the replay with every response omitted is the fit's program and
        # graph, with `y` to predict. Through 0.3.14 `bind_data` refused it.
        replay = reprocess(fit, (;))
        @test replay.model === fit.model
        @test :y in keys(predictive_targets(replay.model, rk_bound_plan(replay)))
        code = StanBlocks.stan_code(reprocess(stan_backend(model), (;)))
        @test occursin("real y_gen = y;", code)
        @test !occursin("y_likelihood", code)
    end

    data = merge(rows(3), (; x=zeros(3)))
    model = @brm data begin
        t ~ Normal(0, 1)
        y .~ Normal.(t .+ x, 1)
    end
    design = (; x=collect(1:5) ./ 10)
    fit = RKBRMI(model)
    replay = reprocess(fit, design)
    @test replay.model === fit.model
    plan = rk_bound_plan(replay)
    @test predictive_targets(replay.model, plan).y.dims == (5,)
    t = 0.37
    laws = predictive_laws(prepare_predictive(replay.model, plan), [t]).y
    @test mean.(laws) ≈ design.x .+ t
    @test std.(laws) == ones(5)
    @test_throws ReactiveKernelsPPL.ContractValidationError Base.invokelatest(
        prepare_query(replay.model, plan, :likelihood), [t])

    sb = reprocess(stan_backend(model), design)
    @test !occursin("y_likelihood", StanBlocks.stan_code(sb))
    stan = StanBlocks.stan_instantiate(sb).model
    names = BridgeStan.param_names(stan; include_tp=false, include_gq=true)
    @test count(startswith("y_gen."), names) == 5
end
