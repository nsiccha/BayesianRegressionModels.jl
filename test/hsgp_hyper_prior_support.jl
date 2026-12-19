include(joinpath(@__DIR__, "rk_consumer_support.jl"))

# This public specimen is the unchanged reported grouped HSGP model. The
# override addresses its authored log intercept, rather than a positive scale.
const explicit_log_hyper_model = @brm begin
    mu ~ 1+hsgp(x;k=3,by=g)
    log(length_scale(hsgp(x))) ~ 1+(1|g)
    log(sd(hsgp(x))) ~ 1+(1|g)
    length_scale(:,hsgp(x)) ~ Normal(.2,.7)
    sd(:,hsgp(x)) ~ Normal(-.1,.8)
    y .~ Normal.(mu,1)
end

const ungrouped_log_hyper_model = @brm begin
    mu ~ 1+hsgp(x;k=3)
    log(length_scale(hsgp(x))) ~ 1
    log(sd(hsgp(x))) ~ 1
    length_scale(:,hsgp(x)) ~ Normal(.2,.7)
    sd(:,hsgp(x)) ~ Normal(-.1,.8)
    y .~ Normal.(mu,1)
end

const bounded_log_hyper_model = @brm begin
    mu ~ 1+hsgp(x;k=3,by=g)
    log(length_scale(hsgp(x))) ~ 1+(1|g)
    log(sd(hsgp(x))) ~ 1+(1|g)
    length_scale(:,hsgp(x)) ~ Uniform(-1.2,1.4)
    sd(:,hsgp(x)) ~ Normal(-.1,.8;lower=-.8,upper=1.6)
    y .~ Normal.(mu,1)
end

const truncated_log_hyper_model = @brm begin
    mu ~ 1+hsgp(x;k=3,by=g)
    log(length_scale(hsgp(x))) ~ 1+(1|g)
    log(sd(hsgp(x))) ~ 1+(1|g)
    length_scale(:,hsgp(x)) ~ truncated(Normal(.2,.7);lower=-1.,upper=.9)
    sd(:,hsgp(x)) ~ LogNormal(0.,.3)
    y .~ Normal.(mu,1)
end

function log_hyper_basis(x,k,c)
    center=sum(x)/length(x)
    width=c*maximum(abs.(x.-center))
    frequencies=[(j*pi/(2width))^2 for j in 1:k]
    phi=[sin(sqrt(frequencies[j])*(v-center+width))/sqrt(width) for v in x,j in 1:k]
    floor=4width/pi*sqrt(log(100)/(k^2-1))
    phi,frequencies,floor
end

function log_hyper_coordinate(u,lo,hi)
    if isnothing(lo) && isnothing(hi)
        return u,0.
    elseif isnothing(hi)
        return lo+exp(u),u
    end
    probability=1/(1+exp(-u))
    lo+(hi-lo)*probability,log(hi-lo)-log1p(exp(-u))-log1p(exp(u))
end

function log_hyper_printed_sampler(backend)
    emitted=BRM._rk_emit_ast(backend.plan)
    namespace=Module(gensym(:PrintedLogHyper))
    Core.eval(namespace,:(using ReactiveKernelsPPL))
    Core.eval(namespace,:(import ReactiveKernels))
    # The names emitted source spells directly, which the module a program is
    # lowered in imports (`_rk_emit_module`): a grouping's fitted levels are
    # `g_fit_levels = brm_fit_levels(g_fit)`.
    for (source,names) in pairs(BRM._RK_SOURCE_IMPORTS)
        Core.eval(namespace,Expr(:import,Expr(:(:),Expr(:.,source),
            (Expr(:.,name) for name in names)...)))
    end
    for (name,value) in emitted.bindings
        Core.eval(namespace,Expr(:const,Expr(:(=),name,QuoteNode(value))))
    end
    # An @rkppl submodel is written under its macro, BRM's docstring outside it.
    definitions=join(map(emitted.defs) do definition
        sprint(Base.show_unquoted,BRM._rk_definition_expression(definition))
    end,"
")
    Core.eval(namespace,Meta.parseall(definitions))
    body=Meta.parse(sprint(Base.show_unquoted,emitted.main))
    # BRM 0.2.461 states the HSGP law in the model and samples its
    # standardized weights through the overlay, as in rk_hsgp_domains.jl.
    model=Core.eval(namespace,Expr(:macrocall,Symbol("@rkppl"),LineNumberNode(0),body))
    overlay=BRM._rk_law_overlay(emitted)
    target=isnothing(overlay) ? model : merge(model,Meta.parse(sprint(Base.show_unquoted,overlay)))
    # Emitted assignments own prepared indices retained in the plan cache.
    inputs=BRM._rk_source_data_columns(backend.plan,emitted)
    bound=bind_data(lower_rkppl(target,inputs;
        conditioned=BRM._rk_observed_names(backend.plan)),inputs)
    built=build_kernel(bound)
    @test coordinate_names(built.layout)==coordinate_names(backend.model.layout)
    built,prepare_sampler(built,bound,zeros(built.layout.total);
        backend=AutoEnzyme(;mode=Enzyme.Reverse))
end

@stestset "explicit log HSGP intercept priors preserve support density and source" begin
    data=(;x=[-.5,0.,.5,1.],g=[1,1,2,2],y=[-1.,.1,1.,.4])
    original=deepcopy(data)
    cases=(
        ("original",explicit_log_hyper_model,true,Normal(.2,.7),Normal(-.1,.8),
            (nothing,nothing),(nothing,nothing)),
        ("ungrouped",ungrouped_log_hyper_model,false,Normal(.2,.7),Normal(-.1,.8),
            (nothing,nothing),(nothing,nothing)),
        ("declaration-bounds",bounded_log_hyper_model,true,Uniform(-1.2,1.4),Normal(-.1,.8),
            (-1.2,1.4),(-.8,1.6)),
        ("normalized-truncation",truncated_log_hyper_model,true,
            truncated(Normal(.2,.7);lower=-1.,upper=.9),LogNormal(0.,.3),
            (-1.,.9),(0.,nothing)))
    for (label,builder,grouped,rho_law,sigma_law,rho_bounds,sigma_bounds) in cases
        brmi=builder(data)
        backend,problem=consumer_problem(brmi)
        names=coordinate_names(backend.model.layout)
        position(name)=only(findall(==(Symbol(name)),names))
        intercept=position("mu_Intercept")
        G=grouped ? 2 : 1
        weights=grouped ? [position("hsgp_x.z.$g.$k") for g in 1:G,k in 1:3] :
            reshape([position("hsgp_x.z.$k") for k in 1:3],1,3)
        term=only(filter(t->t.kind===:hsgp,only(backend.plan.predictors).terms))
        phi,frequencies,floor=log_hyper_basis(data.x,3,term.options.c)
        mapping=Pair{Symbol,String}[:mu_Intercept=>"pop_mu_beta_pop.1"]
        for g in 1:G,k in 1:3
            target=grouped ? "zflat_hsgpw_x_g.$((g-1)*3+k)" : "hsgp_x_beta_raw.$k"
            push!(mapping,names[weights[g,k]]=>target)
        end
        for stem in ("rho","sigma")
            prefix=grouped ? "hsgp_x_by_g" : "hsgp_x"
            push!(mapping,Symbol("hsgp_x.$(stem)_Intercept")=>"$(prefix)_beta0_$stem")
            if grouped
                push!(mapping,Symbol("hsgp_x.$(stem)_sd")=>"$(prefix)_sd_$stem")
                for g in 1:G
                    push!(mapping,Symbol("hsgp_x.$(stem)_z.$g")=>"$(prefix)_z_$stem.$g")
                end
            end
        end
        function physical(u)
            prior=logpdf(Normal(),u[intercept])+sum(logpdf.(Normal(),u[weights]))
            hypers=map((("rho",rho_law,rho_bounds),("sigma",sigma_law,sigma_bounds))) do (stem,law,bounds)
                beta,jac=log_hyper_coordinate(u[position("hsgp_x.$(stem)_Intercept")],bounds...)
                prior+=logpdf(law,beta)+jac
                eta=fill(beta,G)
                if grouped
                    sd=position("hsgp_x.$(stem)_sd")
                    zs=[position("hsgp_x.$(stem)_z.$g") for g in 1:G]
                    prior+=logpdf(Normal(),exp(u[sd]))+u[sd]+sum(logpdf.(Normal(),u[zs]))
                    eta+=exp(u[sd]).*u[zs]
                end
                value=exp.(eta)
                stem=="rho" ? max.(value,floor) : value
            end
            rho,sigma=hypers
            group_index=grouped ? data.g : ones(Int,length(data.y))
            mu=[u[intercept]+sum(phi[i,k]*u[weights[group_index[i],k]]*
                sigma[group_index[i]]*sqrt(rho[group_index[i]]*sqrt(2pi))*
                exp(-rho[group_index[i]]^2*frequencies[k]/4) for k in 1:3)
                for i in eachindex(data.y)]
            prior+sum(logpdf.(Normal.(mu,1),data.y)),rho,sigma
        end
        oracle(u)=first(physical(u))
        sb=SBBRMI(brmi)
        code=StanBlocks.stan_code(sb)
        if label in ("original","ungrouped")
            prefix=grouped ? "hsgp_x_by_g" : "hsgp_x"
            for stem in ("rho","sigma")
                @test occursin("real $(prefix)_beta0_$stem",code)
                @test !occursin("real<lower=0.0> $(prefix)_beta0_$stem",code)
            end
        end
        stan=consumer_stan(brmi,"log-hyper-support-"*label)
        built,replay=log_hyper_printed_sampler(backend)
        replay_gradient=zeros(length(names))
        for delta in (-.6,.15,-.35)
            u=collect(range(-.4,.4;length=length(names)))
            u[position("hsgp_x.rho_Intercept")]=delta
            u[position("hsgp_x.sigma_Intercept")]=delta/2
            if grouped
                u[position("hsgp_x.rho_sd")]=-.7
                u[position("hsgp_x.rho_z.1")]=-.8
                u[position("hsgp_x.rho_z.2")]=3.2
                _,rho,sigma=physical(u)
                @test rho[1]==floor
                @test rho[2]>floor
                @test sigma[1]!=sigma[2]
            end
            value,gradient=check_consumer_point(problem,u,oracle)
            check_consumer_stan(problem,stan,mapping,backend,u)
            before=copy(u)
            replay_value,_=Base.invokelatest(sampler_value_and_gradient!,replay,replay_gradient,u)
            @test replay_value==value
            @test replay_gradient==gradient
            @test isequal(u,before)
        end
        @test isequal(data,original)
    end
end

import WarmupHMC

# Both predictors use the same raw site covariate. The two coefficients,
# two SDs and two level-effect vectors are independent.
const site_hyper_model = @brm begin
    mu ~ 1 + hsgp(x; k=3, by=g)
    log(length_scale(mu, hsgp(x))) ~ 1 + z + (1 | g)
    effect(length_scale(mu, hsgp(x)), z) ~ Normal(.2, .7)
    sd(length_scale(mu, hsgp(x)), g) ~ Exponential(2)
    log(sd(mu, hsgp(x))) ~ 1 + z + (1 | g)
    effect(sd(mu, hsgp(x)), z) ~ Normal(-.3, .4)
    sd(sd(mu, hsgp(x)), g) ~ Exponential(.5)
    y .~ Normal.(mu, 1)
end

site_data() = (; x=[-.15, -.05, .05, .15], g=[2, 1, 2, 1],
    z=[-.5, 1.5, -.5, 1.5], y=[-1., .1, 1., .4])

@stestset "site hyper-predictors check level values and target the named prior" begin
    data = site_data()
    wrong_slope = @brm data begin
        mu ~ 1 + hsgp(x; k=3, by=g)
        log(length_scale(mu, hsgp(x))) ~ 1 + z
        effect(length_scale(mu, hsgp(x)), other) ~ Normal(0, 1)
        y .~ Normal.(mu, 1)
    end
    wrong_group = @brm data begin
        mu ~ 1 + hsgp(x; k=3, by=g)
        log(sd(mu, hsgp(x))) ~ 1 + (1 | g)
        sd(sd(mu, hsgp(x)), other) ~ Exponential(1)
        y .~ Normal.(mu, 1)
    end
    no_such_predictor = @brm data begin
        mu ~ 1 + hsgp(x; k=3, by=g)
        effect(length_scale(mu, hsgp(x)), z) ~ Normal(0, 1)
        y .~ Normal.(mu, 1)
    end
    for build in (brmi -> SBBRMI(brmi; mod=@__MODULE__), RKBRMI)
        @test_throws "names no population slope" build(wrong_slope)
        @test_throws "names no random intercept" build(wrong_group)
        @test_throws "matches 0 hyper-predictors" build(no_such_predictor)
        for z in ([-.5, 1.5, .2, 1.5], [NaN, 1.5, NaN, 1.5], [Inf, 1.5, Inf, 1.5])
            @test_throws "hyper-predictor" build(site_hyper_model((; data..., z)))
        end
        @test_throws "contains `missing` values" build(
            site_hyper_model((; data..., z=[missing, 1.5, missing, 1.5])))
    end
    slope_only = @brm data begin
        mu ~ 1 + hsgp(x; k=3, by=g)
        log(length_scale(mu, hsgp(x))) ~ z
        log(sd(mu, hsgp(x))) ~ 1 + z
        y .~ Normal.(mu, 1)
    end
    @test occursin("beta_rho_z", StanBlocks.stan_code(SBBRMI(slope_only; mod=@__MODULE__)))
    names = coordinate_names(RKBRMI(slope_only).model.layout)
    @test Symbol("hsgp_x.rho_slope_z") in names
    @test !(Symbol("hsgp_x.rho_Intercept") in names)
end

@stestset "site hyper-predictors replay by label" begin
    data = site_data()
    brmi = site_hyper_model(data)
    sb = SBBRMI(brmi; mod=@__MODULE__)
    rk = RKBRMI(brmi)
    table(s::SBBRMI) = s.data[:hsgp_x_by_g_hyper_value_z]
    table(r::RKBRMI) = only(t for t in only(r.plan.predictors).terms if t.kind === :hsgp
        ).options.hyper_tables[:z]
    changed = (; data..., z=data.z .+ 1)
    sources = sb.model.derived.hsgp_x_by_g_hyper_value_z
    @test :z in sources
    @test :g in sources
    @test_throws "hsgp_x_by_g_hyper_value_z" sb.model(; z=changed.z)
    state = brm_fitted_state(rk)
    @test table(RKBRMI(site_hyper_model(map(reverse, data)), state)) == [1.5, -.5]
    @test_throws "freeze_constants=false" RKBRMI(site_hyper_model(changed), state)
    binder = rk_design_binder(rk)
    binder(data)
    @test_throws "freeze_constants=false" binder(changed)
    for model in (sb, rk)
        @test table(model) == [1.5, -.5]
        for rows in ([4, 3, 2, 1], [1, 3])
            replay = reprocess(model, map(v -> v[rows], data))
            @test table(replay) == table(model)
        end
        @test_throws "freeze_constants=false" reprocess(model, changed)
        fresh = reprocess(model, changed; freeze_constants=false)
        @test table(fresh) == [2.5, .5]
        @test table(reprocess(fresh, changed)) == [2.5, .5]
        @test_throws "freeze_constants=false" reprocess(fresh, data)
    end
end

@stestset "site hyper-predictors match a direct density, Stan, starts and centering" begin
    data = site_data()
    brmi = site_hyper_model(data)
    rk, problem = consumer_problem(brmi)
    names = coordinate_names(rk.model.layout)
    pos(name) = only(findall(==(Symbol(name)), names))
    term = only(filter(t -> t.kind === :hsgp, only(rk.plan.predictors).terms))
    phi, omega2, floor = log_hyper_basis(data.x, 3, term.options.c)
    z = [1.5, -.5]
    function direct(u)
        a = u[pos("mu_Intercept")]
        w = [u[pos("hsgp_x.z.$g.$k")] for g in 1:2, k in 1:3]
        lp = logpdf(Normal(), a) + sum(logpdf.(Normal(), w))
        function scale(stem, slope_law, sd_law)
            b = u[pos("hsgp_x.$(stem)_Intercept")]
            beta = u[pos("hsgp_x.$(stem)_slope_z")]
            log_sd = u[pos("hsgp_x.$(stem)_sd")]
            offsets = [u[pos("hsgp_x.$(stem)_z.$g")] for g in 1:2]
            lp += logpdf(Normal(), b) + logpdf(slope_law, beta) +
                logpdf(sd_law, exp(log_sd)) + log_sd + sum(logpdf.(Normal(), offsets))
            exp.(b .+ beta .* z .+ exp(log_sd) .* offsets)
        end
        raw = scale("rho", Normal(.2, .7), Exponential(2))
        rho = max.(raw, floor)
        sigma = scale("sigma", Normal(-.3, .4), Exponential(.5))
        for (i, g) in enumerate(data.g)
            mu = a + sum(phi[i,k] * w[g,k] * sigma[g] * sqrt(rho[g] * sqrt(2pi)) *
                exp(-rho[g]^2 * omega2[k] / 4) for k in 1:3)
            lp += logpdf(Normal(mu, 1), data.y[i])
        end
        (; lp, raw, rho, sigma)
    end
    sb = SBBRMI(brmi; mod=@__MODULE__, total_groups=())
    stan = consumer_stan(brmi, "site-hyper-slopes").model
    unc = BridgeStan.param_unc_names(stan)
    transport = brm_coordinate_transport(rk, sb, unc)
    r = brm_start(rk, (;); base=:prior_median)
    s = brm_start(sb, stan, (;); base=:prior_median)
    @test brm_rk_point_to_stan(transport, r) ≈ s
    @test r[pos("hsgp_x.rho_slope_z")] ≈ .2
    @test r[pos("hsgp_x.sigma_slope_z")] ≈ -.3
    @test exp(r[pos("hsgp_x.rho_sd")]) ≈ 2log(2)
    @test exp(r[pos("hsgp_x.sigma_sd")]) ≈ .5log(2)
    d = brm_descriptor(sb)
    rk_block = only(BRM._rk_adaptive_hsgp_level_blocks(rk))
    sb_block = only(BRM._adaptive_hsgp_level_centering_blocks(sb, unc))
    for delta in (-.6, .35)
        u = collect(range(-.3, .3; length=length(names)))
        u[pos("hsgp_x.rho_slope_z")] = delta
        u[pos("hsgp_x.sigma_slope_z")] = -delta
        expected = direct(u)
        value, gradient = check_consumer_point(problem, u, x -> direct(x).lp)
        q = brm_rk_point_to_stan(transport, u)
        grad = similar(q)
        lp, _ = BridgeStan.log_density_gradient!(stan, q, grad; propto=false, jacobian=true)
        @test value ≈ lp + transport.logdensity_offset atol=2e-10
        @test gradient ≈ brm_stan_gradient_to_rk(transport, u, grad) atol=2e-8
        draws = reshape(BridgeStan.param_constrain(stan, q), 1, :)
        boundary = hsgp_boundary_check(d, draws, BridgeStan.param_names(stan);
            predictor=:mu, term=:hsgp_x_by_g)
        @test boundary.mean_rho ≈ expected.raw
        ext = Base.get_extension(BRM, :BayesianRegressionModelsWarmupHMCExt)
        for (block, point) in ((rk_block, u), (sb_block, q))
            state = ext.BRMHSGPLevelCenteringState([block])
            for i in eachindex(state.pair_level)
                g, b = state.pair_level[i], state.pair_basis[i]
                @test ext._level_log_scale(point, state, only(state.terms), b, i) ≈
                    BRM._adaptive_hsgp_level_log_scale(point, block, g, b)
            end
            for g in 1:2
                @test BRM._adaptive_hsgp_level_log_sigma(point, block, g) ≈ log(expected.sigma[g])
                @test BRM._adaptive_hsgp_level_rho(point, block, g, 1) ≈ expected.rho[g]
            end
        end
    end
end
