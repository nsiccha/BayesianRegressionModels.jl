include(joinpath(@__DIR__, "rk_consumer_support.jl"))

# Independent tensor eigenbasis and normalized density. Formula boundaries
# stay fixed when rows change; this oracle never calls BRM basis helpers.
function fixed_hsgp_oracle(axes, K, domains)
    widths = [(hi-lo)/2 for (lo,hi) in domains]
    centers = [(lo+hi)/2 for (lo,hi) in domains]
    modes = collect(CartesianIndices(K))[:]
    omega2 = [(I[j]*pi/(2widths[j]))^2 for I in modes, j in eachindex(K)]
    PHI = [prod(sin(sqrt(omega2[b,j])*(axes[j][i]-centers[j]+widths[j])) /
        sqrt(widths[j]) for j in eachindex(K)) for i in eachindex(first(axes)), b in eachindex(modes)]
    floors = [K[j] == 1 ? 0.0 : (4widths[j]/pi)*sqrt(log(100)/(K[j]^2-1))
        for j in eachindex(K)]
    PHI, omega2, floors
end

# Inspect retained structure and outputs through RK's public inventory.
function hsgp_plate_depths(graph; depth=0)
    [depth + entry.depth for entry in recipe_inventory(graph) if entry.kind === :plate]
end

function hsgp_graph_outputs(graph)
    [repr(entry.recipe.outputs) for entry in recipe_inventory(graph)]
end

# Replay the complete printed definitions and body, preserving explicit
# bindings and observation metadata, in a fresh defining namespace.
function printed_hsgp_replay(backend)
    emitted=BRM._rk_emit_ast(backend.plan)
    namespace=Module(gensym(:PrintedHSGP))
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
    # The body states the HSGP law. Apply its printed overlay before
    # lowering to recover the coordinates the backend samples.
    model=Core.eval(namespace,Expr(:macrocall,Symbol("@rkppl"),LineNumberNode(0),body))
    overlay=BRM._rk_law_overlay(emitted)
    target=isnothing(overlay) ? model : merge(model,Meta.parse(sprint(Base.show_unquoted,overlay)))
    inputs=BRM._rk_source_data_columns(backend.plan,emitted)
    bound=bind_data(lower_rkppl(target,inputs;
        conditioned=BRM._rk_observed_names(backend.plan)),inputs)
    built=build_kernel(bound)
    sampler=prepare_sampler(built,bound,zeros(built.layout.total);
        backend=AutoEnzyme(;mode=Enzyme.Reverse))
    built,sampler
end

@stestset "fixed HSGP domain graphs retain basis, priors and normalized Stan density" begin
    data = (; x=[-0.7,0.0,0.6], w=[0.4,-0.2,0.7], y=[0.2,-0.1,0.4])
    cases = (
        ("original", (3,), ((-2.0,2.0),), true, @brm(data, begin
            location ~ 0 + hsgp(x;k=3,domain=(-2.0,2.0))
            y .~ Normal.(location,1.0)
        end)),
        ("single-mode", (1,), ((-2.0,2.0),), true, @brm(data, begin
            location ~ 0 + hsgp(x;k=1,domain=(-2.0,2.0))
            y .~ Normal.(location,1.0)
        end)),
        ("tensor-isotropic", (2,3), ((-2.0,2.0),(-1.5,2.5)), true, @brm(data, begin
            location ~ 0 + hsgp(x,w;k=(2,3),domain=((-2.0,2.0),(-1.5,2.5)))
            y .~ Normal.(location,1.0)
        end)),
        ("tensor-anisotropic", (2,3), ((-2.0,2.0),(-1.5,2.5)), false, @brm(data, begin
            location ~ 0 + hsgp(x,w;k=(2,3),iso=false,domain=((-2.0,2.0),(-1.5,2.5)))
            y .~ Normal.(location,1.0)
        end)))
    original_data = deepcopy(data)
    for (label,K,domains,iso,brmi) in cases
        backend, problem = consumer_problem(brmi)
        emitted = BRM._rk_emit_ast(backend.plan)
        text = join(sprint(Base.show_unquoted,d) for d in emitted.defs)
        @test !occursin("brm_hsgp_basis(",text)
        @test !occursin("brm_hsgp_sqrt_spd(",text)
        # Graph plates close over whole values; no do-block `Ref` operand
        # (todo 0t3q6dl).
        @test !occursin(r"(plate|scan)\([^\n]*Ref\(",text)
        inventory = hsgp_plate_depths(kernel_graph(backend.model.spec))
        @test !isempty(inventory)
        @test any(>(0),inventory)
        actual_outputs=join(hsgp_graph_outputs(kernel_graph(backend.model.spec)),"\n")
        # These are numerical intermediates in the built posterior, not
        # merely definitions in the emitted provider source.
        for intermediate in ("rows","omega2","weights")
            @test occursin(intermediate,actual_outputs)
        end
        # One graph serves any number of axes: the frequencies are one matrix,
        # a column per axis, never a vector per axis.
        @test occursin("frequencies",actual_outputs)
        for j in eachindex(K)
            @test !occursin("frequency_$j",actual_outputs)
        end
        PHI, omega2, floors = fixed_hsgp_oracle((data.x,data.w)[1:length(K)],K,domains)
        # Two main-block lines: the term's fitted basis, here its sizes and
        # fixed domain, and its effect on the axes, which computes the basis
        # matrix from both. The predictor is this one term, so the draw has
        # its name. There are no per-term basis graphs, endpoint reader
        # kernels or main-block basis values.
        main = sprint(Base.show_unquoted,emitted.main)
        id = "location"
        stan_id = length(K)==1 ? "hsgp_x" : "hsgp_x_w"
        columns = length(K)==1 ? "x" : "hcat(x, w)"
        effect = iso ? "brm_hsgp_effect" : "brm_hsgp_anisotropic_effect"
        @test occursin("$(id)_basis = brm_hsgp_fixed_basis($(id)_modes_fit, " *
            "$(id)_center_fit, $(id)_width_fit)",main)
        @test occursin("$(id) ~ $(effect)($(columns), $(id)_basis)",main)
        @test occursin("(PHI, omega2) = brm_hsgp_eigenfunctions(X, modes, center, width)",text)
        for retired in ("$(id)_basis_graph","basis_matrix()","length_scale_floor",
                "$(id)_PHI","$(id)_lambda","axis_1 =","s = sigma","_settings",stan_id)
            @test !occursin(retired,text*main)
        end
        ext = Base.get_extension(BRM,:BayesianRegressionModelsReactiveKernelsExt)
        mod = ext._rk_emit_module(emitted)
        owner = getfield(mod,:brm_hsgp_eigenfunctions)
        # The basis sizes and fixed domain are bound inputs of the program
        # (user principle `0ikeidi`), each under its own name.
        bound = rk_bound_data(backend)
        modes, center, width = bound[Symbol(id,"_modes_fit")], bound[Symbol(id,"_center_fit")],
            bound[Symbol(id,"_width_fit")]
        @test modes == collect(K)
        @test center == [(lo+hi)/2 for (lo,hi) in domains]
        @test width == [(hi-lo)/2 for (lo,hi) in domains]
        # One graph argument holds the axes: the axis itself, or a column each.
        stacked(axes) = length(axes) == 1 ? only(axes) : reduce(hcat,axes)
        basis = Base.invokelatest(owner,stacked((data.x,data.w)[1:length(K)]),modes,center,width)
        @test length(basis) == 2
        for (actual, expected) in zip(basis,(PHI,omega2))
            @test actual ≈ expected atol=2e-15 rtol=2e-15
        end
        # The validity floor is a graph over the fitted basis, which the effect
        # calls only where the truncated length-scale prior reads it.
        floor_graph = iso ? :brm_hsgp_rho_floor : :brm_hsgp_axis_rho_floors
        if all(==(1),K)
            @test !occursin("rho_floor",text*main)
        else
            # The floor reads the bound sizes and domain, not numbers of its own.
            @test occursin("rho_floor = $(floor_graph)(basis)",text)
            @test Base.invokelatest(getfield(mod,floor_graph),(modes,center,width)) ≈
                (iso ? maximum(floors) : floors) atol=2e-15 rtol=2e-15
        end
        new_axes = ([0.9,-0.8,0.1,0.3],[-0.7,0.2,0.4,-0.3])[1:length(K)]
        new_expected = first(fixed_hsgp_oracle(new_axes,K,domains))
        @test first(Base.invokelatest(owner,stacked(new_axes),modes,center,width)) ≈ new_expected atol=2e-15 rtol=2e-15
        @test first(Base.invokelatest(owner,stacked(map(x->view(x,:),new_axes)),modes,center,width)) ≈ new_expected atol=2e-15 rtol=2e-15
        names = coordinate_names(backend.model.layout)
        position(name) = only(findall(==(Symbol(name)),names))
        # The HSGP component owns its hyperparameters and basis weights.
        rpos = iso ? [position(id*".rho_iso")] : [position(id*".rho_$j") for j in eachindex(K)]
        spos = position(id*".sigma")
        zpos = [position(id*".beta_raw.$b") for b in 1:prod(K)]
        function oracle(u)
            lower = iso ? [maximum(floors)] : floors
            rhos = lower .+ exp.(u[rpos])
            sigma = exp(u[spos]); z = u[zpos]
            spectral = [sigma*prod(sqrt((iso ? only(rhos) : rhos[j])*sqrt(2pi)) for j in eachindex(K)) *
                exp(-0.25sum((iso ? only(rhos) : rhos[j])^2*omega2[b,j] for j in eachindex(K))) for b in 1:prod(K)]
            locations = PHI*(spectral.*z)
            sum(logpdf.(LogNormal(0,1),rhos)) + logpdf(LogNormal(0,1),sigma) +
                sum(logpdf.(Normal(),z)) + sum(logpdf.(Normal.(locations,1),data.y)) +
                sum(u[rpos]) + u[spos]
        end
        sb = SBBRMI(brmi)
        stan = StanBlocks.stan_instantiate(sb;path=joinpath(tempdir(),"brm-rk-consumer","domain-"*label*".stan"))
        mapping = Pair{Symbol,String}[names[spos]=>stan_id*"_sigma"]
        append!(mapping,[names[zpos[b]]=>stan_id*"_beta_raw.$b" for b in eachindex(zpos)])
        append!(mapping,[names[rpos[j]]=>(iso ? stan_id*"_rho_iso" : stan_id*"_rho.$j") for j in eachindex(rpos)])
        replayed,sampler=printed_hsgp_replay(backend)
        @test coordinate_names(replayed.layout)==names
        @test hsgp_plate_depths(kernel_graph(replayed.spec))==inventory
        for u in (zeros(length(names)),fill(0.13,length(names)),collect(range(-0.2,0.3;length=length(names))))
            check_consumer_point(problem,u,oracle)
            check_consumer_stan(problem,stan,mapping,backend,u)
            gradient=zeros(length(u))
            value,_=sampler_value_and_gradient!(sampler,gradient,u)
            expected,expected_gradient=LogDensityProblems.logdensity_and_gradient(problem,u)
            @test value≈expected atol=2e-12 rtol=2e-12
            @test gradient≈expected_gradient atol=2e-10 rtol=2e-10
        end
        artifact = BRM.emit_rk_artifact(brmi;case_id=label)
        rebuilt = build_kernel(BRM.rk_translate_artifact(artifact))
        @test hsgp_plate_depths(kernel_graph(rebuilt.spec)) == inventory
        @test isequal(data,original_data)
    end
end

@stestset "fixed HSGP explicit hyperpriors preserve stated support and Jacobians" begin
    data=(;x=[-.5,-.1,.4,.9],y=[.2,-.1,.4,.3])
    before=deepcopy(data)
    builders=(
        "lognormal"=>@brm(begin
            location ~ 0+hsgp(x;k=3,domain=(-2.,2.))
            length_scale(:,hsgp(x)) ~ LogNormal(0.,1.)
            sd(:,hsgp(x)) ~ LogNormal(0.,1.)
            y .~ Normal.(location,1.)
        end),
        "bounded"=>@brm(begin
            location ~ 0+hsgp(x;k=3,domain=(-2.,2.))
            length_scale(:,hsgp(x)) ~ Uniform(.2,2.)
            sd(:,hsgp(x)) ~ truncated(Normal(0.,1.);lower=0.)
            y .~ Normal.(location,1.)
        end))
    PHI,omega2,_=fixed_hsgp_oracle((data.x,),(3,),((-2.,2.),))
    for (label,builder) in builders
        brmi=builder(data)
        backend,problem=consumer_problem(brmi)
        names=coordinate_names(backend.model.layout)
        index(name)=only(findall(==(Symbol(name)),names))
        # The predictor is this one term, so its draw has the predictor's name.
        r=index("location.rho_iso");s=index("location.sigma")
        z=[index("location.beta_raw.$b") for b in 1:3]
        term=only(filter(t->t.kind===:hsgp,only(backend.plan.predictors).terms))
        @test !term.options.rho_truncated
        @test term.options.rho_stated && term.options.sigma_stated
        function oracle(u)
            p=1/(1+exp(-u[r]))
            rho=label=="bounded" ? .2+1.8p : exp(u[r])
            sigma=exp(u[s])
            rho_law=label=="bounded" ? Uniform(.2,2.) : LogNormal()
            sigma_law=label=="bounded" ? truncated(Normal(),0,Inf) : LogNormal()
            jac=label=="bounded" ? log(1.8)+log(p)+log1p(-p) : u[r]
            weights=[sigma*sqrt(rho*sqrt(2pi))*exp(-rho^2*omega2[b,1]/4) for b in 1:3]
            locations=PHI*(weights.*u[z])
            logpdf(rho_law,rho)+logpdf(sigma_law,sigma)+jac+u[s]+
                sum(logpdf.(Normal(),u[z]))+sum(logpdf.(Normal.(locations,1.),data.y))
        end
        stan=consumer_stan(brmi,"fixed-hsgp-"*label)
        mapping=Pair{Symbol,String}[Symbol("location.rho_iso")=>"hsgp_x_rho_iso",
            Symbol("location.sigma")=>"hsgp_x_sigma"]
        append!(mapping,[names[z[b]]=>"hsgp_x_beta_raw.$b" for b in 1:3])
        replayed,sampler=printed_hsgp_replay(backend)
        @test coordinate_names(replayed.layout)==names
        for u in (zeros(length(names)),fill(.13,length(names)),
                collect(range(-.2,.3;length=length(names))))
            check_consumer_point(problem,u,oracle)
            check_consumer_stan(problem,stan,mapping,backend,u)
            gradient=zeros(length(u))
            value,_=sampler_value_and_gradient!(sampler,gradient,u)
            expected,expected_gradient=LogDensityProblems.logdensity_and_gradient(problem,u)
            @test value≈expected atol=2e-12 rtol=2e-12
            @test gradient≈expected_gradient atol=2e-10 rtol=2e-10
        end
    end
    @test isequal(data,before)
end

@stestset "fixed grouped HSGP domains retain group weights and authored hypers" begin
    data=(;x=[-.5,-.1,.4,.9],w=[.2,.7,-.3,.4],g=[1,2,1,2],y=[.2,-.1,.4,.3])
    before=deepcopy(data)
    cases=(
        ("shared",(3,),((-2.,2.),),false,@brm(data,begin
            location ~ 0+hsgp(x;k=3,by=g,domain=(-2.,2.))
            y .~ Normal.(location,1.)
        end)),
        ("authored",(3,),((-2.,2.),),true,@brm(data,begin
            location ~ 0+hsgp(x;k=3,by=g,domain=(-2.,2.))
            log(length_scale(hsgp(x))) ~ 1+(1|g)
            log(sd(hsgp(x))) ~ 1+(1|g)
            y .~ Normal.(location,1.)
        end)),
        ("tensor",(2,3),((-2.,2.),(-1.5,2.5)),false,@brm(data,begin
            location ~ 0+hsgp(x,w;k=(2,3),by=g,domain=((-2.,2.),(-1.5,2.5)))
            y .~ Normal.(location,1.)
        end)))
    for (label,K,domains,authored,brmi) in cases
        backend,problem=consumer_problem(brmi)
        names=coordinate_names(backend.model.layout)
        # The predictor is this one term, so its draw has the predictor's name;
        # the Stan twin keeps the name of the term's axes.
        id="location"
        stan_id=length(K)==1 ? "hsgp_x" : "hsgp_x_w"
        index(name)=only(findall(==(Symbol(name)),names))
        B=prod(K);G=2
        actual_outputs=join(hsgp_graph_outputs(kernel_graph(backend.model.spec)),"\n")
        for intermediate in ("rows","omega2",authored ? "spectra" : "weights")
            @test occursin(intermediate,actual_outputs)
        end
        weights=[index("$(id).z.$g.$b") for g in 1:G,b in 1:B]
        PHI,omega2,floors=fixed_hsgp_oracle((data.x,data.w)[1:length(K)],K,domains)
        floor=maximum(floors)
        function oracle(u)
            prior=sum(logpdf.(Normal(),u[weights]))
            hypers=map(("rho","sigma")) do stem
                if authored
                    beta=index("$(id).$(stem)_Intercept")
                    sd=index("$(id).$(stem)_sd")
                    zs=[index("$(id).$(stem)_z.$g") for g in 1:G]
                    prior+=logpdf(Normal(),u[beta])+sum(logpdf.(Normal(),u[zs]))+
                        logpdf(Normal(),exp(u[sd]))+u[sd]
                    value=exp.(u[beta].+exp(u[sd]).*u[zs])
                    stem=="rho" ? max.(value,floor) : value
                else
                    q=index("$(id).$stem")
                    value=(stem=="rho" ? floor : 0.)+exp(u[q])
                    prior+=logpdf(LogNormal(),value)+u[q]
                    fill(value,G)
                end
            end
            rhos,sigmas=hypers
            locations=[sum(PHI[i,b]*u[weights[data.g[i],b]]*
                sigmas[data.g[i]]*(rhos[data.g[i]]*sqrt(2pi))^(length(K)/2)*
                exp(-rhos[data.g[i]]^2*sum(omega2[b,:])/4) for b in 1:B)
                for i in eachindex(data.y)]
            prior+sum(logpdf.(Normal.(locations,1.),data.y))
        end
        stan=consumer_stan(brmi,"fixed-grouped-hsgp-"*label)
        mapping=Pair{Symbol,String}[]
        stem=length(K)==1 ? "x" : "x_w"
        for g in 1:G,b in 1:B
            push!(mapping,names[weights[g,b]]=>"zflat_hsgpw_$(stem)_g.$((g-1)*B+b)")
        end
        for (hyper,shared_name) in (("rho","rho_iso"),("sigma","sigma"))
            if authored
                push!(mapping,Symbol("$(id).$(hyper)_Intercept")=>"$(stan_id)_by_g_beta0_$hyper")
                push!(mapping,Symbol("$(id).$(hyper)_sd")=>"$(stan_id)_by_g_sd_$hyper")
                for g in 1:G
                    push!(mapping,Symbol("$(id).$(hyper)_z.$g")=>"$(stan_id)_by_g_z_$hyper.$g")
                end
            else
                push!(mapping,Symbol("$(id).$hyper")=>"$(stan_id)_by_g_$shared_name")
            end
        end
        replayed,sampler=printed_hsgp_replay(backend)
        @test coordinate_names(replayed.layout)==names
        @test hsgp_plate_depths(kernel_graph(replayed.spec))==
            hsgp_plate_depths(kernel_graph(backend.model.spec))
        for u in (zeros(length(names)),fill(.13,length(names)),
                collect(range(-.2,.3;length=length(names))))
            check_consumer_point(problem,u,oracle)
            check_consumer_stan(problem,stan,mapping,backend,u)
            gradient=zeros(length(u))
            value,_=sampler_value_and_gradient!(sampler,gradient,u)
            expected,expected_gradient=LogDensityProblems.logdensity_and_gradient(problem,u)
            @test value≈expected atol=2e-12 rtol=2e-12
            @test gradient≈expected_gradient atol=2e-10 rtol=2e-10
        end
        @test isequal(data,before)
    end
end
