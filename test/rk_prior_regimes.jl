include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random: Xoshiro

@stestset "a prior and its deterministic readout need no observation" begin
    single = @brm begin
        a ~ Normal(0, 1)
    end
    chain = @brm begin
        a ~ Normal(0, 1)
        y ~ Normal(a, 1)
        doubled = 2 * y
    end
    for (model, names) in ((single, (:a,)), (chain, (:a, :y, :doubled)))
        rk = RKBRMI(model((;)))
        bound = rk_bound_plan(rk)
        roles = authored_roles(bound)
        @test isempty(coordinate_names(rk.model.layout))
        @test isempty(roles.observed) && isempty(roles.fitted)
        @test issubset(names, roles.generated)
        draw = prepare_generated(bound)
        first = draw(Float64[], Xoshiro(12))
        @test first.a != draw(Float64[], Xoshiro(13)).a
        if :doubled in names
            @test first.doubled == 2 * first.y
        end
    end
end

@stestset "unconditioned BRM retains generated roles and zero fitted coordinates" begin
    regression = @brm begin
        sigma ~ Exponential(1)
        mu ~ 1 + x
        y .~ Normal.(mu, sigma)
    end
    direct = @brm begin
        a ~ Normal(0, 1)
        y ~ Normal(a, 1)
    end
    ragged_prior = @brm begin
        sigma_add ~ Exponential(1)
        sigma_prop ~ Exponential(1)
        log_CL ~ 1 + (1 | p | subject)
        obs = groups(obs_subject => subject)
        @plate for i in eachindex(log_CL)
            loc[i] = exp(log_CL[i]) .+ 0.0 .* obs_idx[obs[i]]
            pk_conc[obs[i]] .~ censored.(
                Normal.(loc[i], addprop(loc[i], sigma_add, sigma_prop)), pk_lloq[obs[i]], nothing)
        end
    end
    ragged_data = (;
        subject=["s2", "s1"],
        obs_subject=["s1", "s2", "s1", "s2", "s2", "s1", "s2"],
        obs_idx=collect(1.0:7.0),
        pk_lloq=[0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16])
    for (label, factory, data) in (
        ("prior-regression", regression, (; x=[-0.2, 0.4, 0.8])),
        ("prior-direct-no-data", direct, (;)),
        ("prior-ragged-bounds", ragged_prior, ragged_data))
        before = deepcopy(data)
        brmi = factory(data)
        backend = check_rk_source_roundtrip(RKBRMI(brmi))
        # The program is the whole model. It conditions on nothing, so RKPPL's
        # activity analysis finds no likelihood term and fits no declaration.
        @test isempty(coordinate_names(backend.model.layout))
        @test isempty(BRM._rk_conditioned_names(backend.plan))
        roles = authored_roles(BRM.rk_bound_plan(backend))
        @test isempty(roles.observed) && isempty(roles.fitted)
        response = label == "prior-ragged-bounds" ? :pk_conc : :y
        @test response in roles.generated
        @test BRM._rk_omitted_column(backend.plan.columns[response])
        # The omitted top-level responses are the ones the Stan backend's
        # declaration plan names; a cell's outcome (`pk_conc`) is the cell's.
        generated = generative_plan(SBBRMI(brmi; BRM._rk_cell_module(brmi)...))
        responses = BRM._rk_omitted_responses(brmi)
        @test responses == Tuple(d.target for d in generated.declarations
            if d.role === :observation && isempty(d.context))
        if label == "prior-ragged-bounds"
            @test isempty(responses)
        else
            @test responses == (:y,)
            label == "prior-regression" && @test backend.plan.columns[:x] == data.x
        end
        problem = rk_logdensity_problem(backend;
            ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, Float64[])
        @test value == 0.0
        @test isempty(gradient)
        stan = consumer_stan(brmi, label)
        @test BridgeStan.param_unc_num(stan.model) == 0
        sv, sg = BridgeStan.log_density_gradient(stan.model, Float64[];
            propto=false, jacobian=true)
        @test sv == value
        @test isempty(sg)
        # Both backends start at the empty point, and the coordinate
        # transport pairs the two empty layouts.
        sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
        for b in (:zero, :prior_median)
            base = b === :zero ? Float64[] : b
            @test brm_start(backend, (;); base) == Float64[]
            @test brm_start(sb, stan.model, (;); base) == Float64[]
        end
        # BridgeStan names this model's parameters `[""]`: none.
        t = brm_coordinate_transport(backend, sb, BridgeStan.param_unc_names(stan.model))
        @test isempty(t.pairs) && isempty(t.rk_names) && isempty(t.stan_names)
        @test brm_rk_to_stan(t, Float64[]) == Float64[]
        @test brm_start(sb, stan.model; rk=backend, chains=2) == [Float64[], Float64[]]
        given = Dict("prior-regression" => (; sigma=1.0),
            "prior-direct-no-data" => (; a=0.1),
            "prior-ragged-bounds" => (; sigma_add=0.2))[label]
        for start in (() -> brm_start(backend, given), () -> brm_start(sb, stan.model, given))
            err = try
                start()
            catch e
                e
            end
            @test err isa ErrorException
            @test occursin("zero sampled coordinates", err.msg)
            @test occursin("`$(only(keys(given)))`", err.msg)
        end
        artifact = BRM.emit_rk_artifact(brmi; case_id=label)
        rebuilt = build_kernel(BRM.rk_translate_artifact(artifact))
        @test isempty(coordinate_names(rebuilt.layout))
        @test isequal(data, before)
    end
end

# An unconditioned program samples nothing, so every start is the empty point
# and an initial value has no coordinate to set; snag unconditioned-br-7e674a7f
# (before, `brm_start` died in a MethodError on the plan's coordinate records).
@stestset "unconditioned BRM starts at the empty point and refuses initial values" begin
    declared = @brm begin
        z[1:n] .~ LogNormal.(mu, sd)
        y .~ Normal.(z, obs_sd)
    end
    grouped = @brm begin
        sigma ~ Exponential(1)
        mu ~ 1 + x + (1 | p | g)
        y .~ Normal.(mu, sigma)
    end
    for (label, brmi, inits, given) in (
        ("declared-vector", declared((; n=2, mu=-0.2, sd=0.3, obs_sd=1.0)),
            (; z=exp.([-0.3, 0.0])), ("`z`",)),
        ("declared-vector-zero-extent", declared((; n=0, mu=-0.2, sd=0.3, obs_sd=1.0)),
            (; z=Float64[]), ("`z`",)),
        ("grouped", grouped((; x=[-0.2, 0.4, 0.8, 0.1], g=["a", "b", "a", "c"])),
            (; mu=(; Intercept=0.1), sigma=1.2, p=(; sd=0.5)), ("`mu`", "`sigma`", "`p`")))
        rk = RKBRMI(brmi)
        @test isempty(coordinate_names(rk.model.layout))
        @test isempty(BRM._rk_coordinate_records(rk; term_starts=true))
        for base in (Float64[], :prior_median)
            @test brm_start(rk, (;); base) == Float64[]
        end
        @test brm_start(rk) == Float64[]
        @test brm_start(rk; chains=2) == [Float64[], Float64[]]
        err = try
            brm_start(rk, inits)
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("unconditioned program", err.msg)
        @test all(name -> occursin(name, err.msg), given)
    end
end

@stestset "bound baseline retains inference while absent endpoint forward-simulates" begin
    data = (; baseline=[0.1, -0.3, 0.5], x=[-0.2, 0.4, 0.8])
    original = deepcopy(data)
    for value_route in (false, true)
        brmi = if value_route
            @brm data begin
                a ~ Normal(0, 1)
                unused ~ Exponential(2)
                loc = a .+ x
                baseline .~ Normal.(a, 1)
                y .~ Normal.(loc, 1)
            end
        else
            @brm data begin
                a ~ Normal(0, 1)
                unused ~ Exponential(2)
                mu ~ 1
                baseline .~ Normal.(mu, 1)
                y ~ Normal(mu, 1)
            end
        end
        backend, problem = consumer_problem(brmi)
        @test length(coordinate_names(backend.model.layout)) == 1
        @test BRM._rk_conditioned_names(backend.plan) == (:baseline,)
        # The prior nothing reads and the omitted endpoint are generated
        # quantities of the one program.
        roles = authored_roles(BRM.rk_bound_plan(backend))
        @test roles.observed == [:baseline]
        @test issubset((:unused, :y), roles.generated)
        stan = consumer_stan(brmi, "prior-baseline-$value_route")
        @test BridgeStan.param_unc_num(stan.model) == 1
        oracle(u) = logpdf(Normal(), u[1]) +
            sum(logpdf.(Normal(u[1], 1), data.baseline))
        for u in ([0.0], [0.23], [-0.17])
            value, gradient = check_consumer_point(problem, u, oracle)
            sv, sg = BridgeStan.log_density_gradient(stan.model, u;
                propto=false, jacobian=true)
            @test value ≈ sv atol=2e-12 rtol=2e-12
            @test gradient ≈ sg atol=2e-12 rtol=2e-12
        end
        @test isequal(data, original)
    end
end
