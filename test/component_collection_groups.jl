module CollectionGroupsTest

include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using ReactiveKernelsDistributionKernels

@brm function panel(settings)
    if settings.shared
        shift ~ 0 + (1 | parentblock(:p) | settings.site)
    else
        shift ~ 0 + (1 | p | settings.site)
    end
    return sum(shift)
end

@brm function independent(site)
    shift ~ 0 + (1 | p | site)
    return sum(shift)
end

const separate = @brm begin
    root ~ 0 + (1 | p | site)
    a ~ independent(a_site)
    b ~ independent(b_site)
    primary .~ Normal.(root, 1)
    ya .~ Normal.(a, 1)
    yb .~ Normal.(b, 1)
end

const panels = @brm begin
    root ~ 0 + (1 | p | site)
    for entry in records
        readings[entry.id] ~ panel(entry)
    end
    primary .~ Normal.(root, 1)
    y .~ Normal.(readings, 1)
end

const explicit = @brm begin
    root ~ 0 + (1 | p | site)
    a ~ 0 + (1 | p | a_site)
    b ~ 0 + (1 | p | b_site)
    primary .~ Normal.(root, 1)
    ya .~ Normal.(sum(a), 1)
    yb .~ Normal.(sum(b), 1)
end

const mixed = @brm begin
    root ~ 0 + (1 | p | site)
    a ~ 0 + (1 | p | a_site)
    b ~ independent(b_site)
    primary .~ Normal.(root, 1)
    ya .~ Normal.(sum(a), 1)
    yb .~ Normal.(b, 1)
end

@stestset "Explicit parent-block margins share the parent's factor" begin
    site = ["x","y"]
    records = [(id=:b, shared=true, site=["y","y","x"]),
               (id=:a, shared=true, site=["x","y"])]
    input = (; records, site, primary=[0.1,-0.1], y=[0.4,0.2])
    m = panels(input)
    twin = explicit((; site, input.primary, a_site=records[2].site,
        b_site=records[1].site, ya=[input.y[2]], yb=[input.y[1]]))
    sb = SBBRMI(m; mod=@__MODULE__, total_groups=())
    stan = consumer_stan(m, "collection-parent-block"; mod=@__MODULE__)
    ref = consumer_stan(twin, "explicit-parent-block"; mod=@__MODULE__)
    names = BridgeStan.param_unc_names(stan.model)
    @test names == BridgeStan.param_unc_names(ref.model)
    @test only(ranef_blocks(sb)).n_terms == 3
    points = (zeros(12), collect(range(-0.32,0.41; length=12)), [0.3sin(i) for i in 1:12])
    probes = map(points) do u
        value, grad = BridgeStan.log_density_gradient(stan.model, u; propto=false)
        ref_value, ref_grad = BridgeStan.log_density_gradient(ref.model, u; propto=false)
        @test value ≈ ref_value
        @test grad ≈ ref_grad
        (; u, value, grad)
    end
    d = brm_descriptor(sb)
    cnames = BridgeStan.param_names(stan.model)
    scales = [only(brm_ranef_sd_coordinates(d, :shift, cnames; id=:p,
        submodel=(:readings, key)).coordinates) for key in (:a,:b)]
    @test scales == [findfirst(==("b_p_site_tau.$i"), cnames) for i in (2,3)]
    rk, problem = consumer_problem(m)
    transport = brm_coordinate_transport(rk, sb, names)
    for probe in probes
        u = brm_stan_point_to_rk(transport, probe.u)
        rk_value, rk_grad = LogDensityProblems.logdensity_and_gradient(problem, u)
        @test rk_value ≈ brm_stan_logdensity_to_rk(transport,u,probe.value)
        @test rk_grad ≈ brm_stan_gradient_to_rk(transport,u,probe.grad)
    end
    more = vcat(records, [(; records[1]..., id=:c)])
    larger = panels((; input..., records=more, y=[input.y; 0.3]))
    @test stan_code(SBBRMI(larger; mod=@__MODULE__, total_groups=())) == stan_code(sb)
    small_program = BRM._rk_emit_ast(rk.plan)
    large_program = BRM._rk_emit_ast(RKBRMI(larger).plan)
    @test small_program.defs == large_program.defs
    @test small_program.main == large_program.main
end

@stestset "Local margins own one scale and two site innovations per fit" begin
    site = ["x","y"]
    records = [(id=:a, shared=false, site=["y","x"]),
               (id=:b, shared=false, site=["y","y","x"])]
    input = (; records, site, primary=[0.1,-0.1], y=[0.2,0.4])
    m = panels(input)
    reference = separate((; site, input.primary, a_site=records[1].site,
        b_site=records[2].site, ya=[input.y[1]], yb=[input.y[2]]))
    stan = consumer_stan(m, "collection-local-groups"; mod=@__MODULE__)
    twin = consumer_stan(reference, "explicit-local-groups"; mod=@__MODULE__)
    @test BridgeStan.param_unc_num(stan.model) == BridgeStan.param_unc_num(twin.model) == 9
    for u in (zeros(9), fill(0.27,9), fill(-0.34,9))
        value, grad = BridgeStan.log_density_gradient(stan.model, u; propto=false)
        expected, ref_grad = BridgeStan.log_density_gradient(twin.model, u; propto=false)
        @test value ≈ expected
        # A scoped call and a native plate pack the same local parameters in
        # different orders. A constant point is invariant under that permutation.
        @test sort(grad) ≈ sort(ref_grad)
    end
    rk, problem = consumer_problem(m)
    @test rk.model.layout.total == 9
    transport = brm_coordinate_transport(rk,
        SBBRMI(m; mod=@__MODULE__, total_groups=()), BridgeStan.param_unc_names(stan.model))
    ref_rk, ref_problem = consumer_problem(reference)
    for u in (zeros(9), fill(0.27,9))
        value, grad = LogDensityProblems.logdensity_and_gradient(problem, u)
        expected, ref_grad = LogDensityProblems.logdensity_and_gradient(ref_problem, u)
        @test value ≈ expected
        @test sort(grad) ≈ sort(ref_grad)
        stan_value, stan_grad = BridgeStan.log_density_gradient(stan.model,
            brm_rk_point_to_stan(transport, u); propto=false)
        @test value ≈ brm_stan_logdensity_to_rk(transport, u, stan_value)
        @test grad ≈ brm_stan_gradient_to_rk(transport, u, stan_grad)
        @test brm_check_coordinate_transport(transport, rk, stan.model, u).max_error < 1e-10
    end
end

@stestset "One member shares the parent block while another fits its own" begin
    site = ["x","y"]
    a = (id=:a, shared=true, site=["y","x"])
    b = (id=:b, shared=false, site=["x","y","y"])
    primary = [0.1,-0.1]
    y = [0.4,0.2]
    m = panels((;site,primary,records=[b,a],y))
    ref = mixed((;site,primary,a_site=a.site,b_site=b.site,ya=[y[2]],yb=[y[1]]))
    stan = consumer_stan(m, "collection-mixed-groups"; mod=@__MODULE__).model
    twin = consumer_stan(ref, "explicit-mixed-groups"; mod=@__MODULE__).model
    @test BridgeStan.param_unc_num(stan) == BridgeStan.param_unc_num(twin) == 10
    native, rp = consumer_problem(m)
    native_ref, twin_rp = consumer_problem(ref)
    @test native.model.layout.total == native_ref.model.layout.total == 10
    transport = brm_coordinate_transport(native,
        SBBRMI(m; mod=@__MODULE__, total_groups=()), BridgeStan.param_unc_names(stan))
    for x in (0., 0.23)
        u = fill(x,10)
        value, gradient = BridgeStan.log_density_gradient(stan,u;propto=false)
        expected, ref_gradient = BridgeStan.log_density_gradient(twin,u;propto=false)
        @test value ≈ expected
        @test sort(gradient) ≈ sort(ref_gradient)
        value, gradient = LogDensityProblems.logdensity_and_gradient(rp,u)
        expected, ref_gradient = LogDensityProblems.logdensity_and_gradient(twin_rp,u)
        @test value ≈ expected
        @test sort(gradient) ≈ sort(ref_gradient)
        stan_value, stan_grad = BridgeStan.log_density_gradient(stan,
            brm_rk_point_to_stan(transport, u); propto=false)
        @test value ≈ brm_stan_logdensity_to_rk(transport, u, stan_value)
        @test gradient ≈ brm_stan_gradient_to_rk(transport, u, stan_grad)
        @test brm_check_coordinate_transport(transport, native, stan, u).max_error < 1e-10
    end
end

# A member formula can carry its own terms beside the margin it puts in the
# parent's block. The member keeps its authored predictor, so its `effect`
# priors address it, as in a model that writes each member out.
@brm function centred_panel(settings)
    shift ~ 1 + (1 | parentblock(:p) | settings.site)
    effect(shift, Intercept) ~ Normal(settings.center, 0.7)
    return sum(shift)
end

const centred_panels = @brm begin
    root ~ 0 + (1 | p | site)
    for entry in records
        readings[entry.id] ~ centred_panel(entry)
    end
    primary .~ Normal.(root, 1)
    y .~ Normal.(readings, 1)
end

@brm function calibrated_panel(settings, center, width)
    shift ~ 1 + (1 | parentblock(:p) | settings.site)
    effect(shift, Intercept) ~ Normal(center, width)
    return sum(shift)
end

const calibrated_panels = @brm begin
    midpoint = constant(sum(samples) / length(samples))
    spread = constant(maximum(widths))
    root ~ 0 + (1 | p | site)
    for entry in records
        readings[entry.id] ~ calibrated_panel(entry, midpoint, spread)
    end
    primary .~ Normal.(root, 1)
    y .~ Normal.(readings, 1)
end

const supplied_panels = @brm begin
    root ~ 0 + (1 | p | site)
    for entry in records
        readings[entry.id] ~ calibrated_panel(entry, midpoint, spread)
    end
    primary .~ Normal.(root, 1)
    y .~ Normal.(readings, 1)
end

@stestset "Record member intercept priors read the caller's scalars on fit and replay" begin
    records(center) = [(; id=:a, site=["x", "y"], center),
                       (; id=:b, site=["y", "x", "y"], center)]
    data = (; site=["x", "y"], primary=[0.1, -0.1], y=[0.2, 0.4],
        records=records(0.5), samples=[0.0, 1.0], widths=[0.4, 0.7])
    design = merge(data, (; samples=[1.0, 2.0], widths=[1.2], records=records(1.5)))
    fit = RKBRMI(calibrated_panels(data))
    frozen = reprocess(fit, design)
    fresh = reprocess(fit, design; freeze_constants=false)
    fit_program = BRM._rk_emit_ast(fit.plan)
    fresh_program = BRM._rk_emit_ast(fresh.plan)
    @test fresh_program.main == fit_program.main
    @test fresh_program.defs == fit_program.defs
    fields = RKBRMI(centred_panels(data))
    supplied = RKBRMI(supplied_panels(merge(data, (; midpoint=0.5, spread=0.7))))
    new_scalars = reprocess(supplied, merge(design, (; midpoint=1.5, spread=1.2));
        freeze_constants=false)
    queries = map((fit, frozen, fresh, fields, supplied, new_scalars)) do rk
        @test coordinate_names(rk.model.layout) == coordinate_names(fit.model.layout)
        prepare_query(rk.model, rk_bound_plan(rk), :prior)
    end
    for intercept in (-0.25, 0.4)
        u = fill(intercept, fit.model.layout.total)
        lp, held, refit, field, scalar, moved_scalar =
            map(q -> Base.invokelatest(q, u), queries)
        @test held ≈ lp
        @test field ≈ lp
        @test scalar ≈ lp
        original = logpdf(Normal(0.5, 0.7), intercept)
        @test refit - lp ≈ 2 * (logpdf(Normal(1.5, 1.2), intercept) - original)
        @test moved_scalar ≈ refit
    end
end

const centred_explicit = @brm begin
    root ~ 0 + (1 | p | site)
    a ~ 1 + (1 | p | a_site)
    effect(a, Intercept) ~ Normal(0.3, 0.7)
    b ~ 1 + (1 | p | b_site)
    effect(b, Intercept) ~ Normal(-0.4, 0.7)
    primary .~ Normal.(root, 1)
    ya .~ Normal.(sum(a), 1)
    yb .~ Normal.(sum(b), 1)
end

@brm function dosed_panel(settings)
    shift ~ 1 + settings.dose + (1 | parentblock(:p) | settings.site)
    effect(shift, Intercept) ~ Normal(settings.center, 0.7)
    return sum(shift)
end

const dosed_panels = @brm begin
    root ~ 0 + (1 | p | site)
    for entry in records
        readings[entry.id] ~ dosed_panel(entry)
    end
    primary .~ Normal.(root, 1)
    y .~ Normal.(readings, 1)
end

const dosed_explicit = @brm begin
    root ~ 0 + (1 | p | site)
    a ~ 1 + a_dose + (1 | p | a_site)
    effect(a, Intercept) ~ Normal(0.3, 0.7)
    b ~ 1 + b_dose + (1 | p | b_site)
    effect(b, Intercept) ~ Normal(-0.4, 0.7)
    primary .~ Normal.(root, 1)
    ya .~ Normal.(sum(a), 1)
    yb .~ Normal.(sum(b), 1)
end

# The shared block's coordinates have the same names and positions in a
# collection and in the model that writes each member out.
function check_shared_block(names, twin_names, shared)
    @test length(names) == length(twin_names)
    block = findall(startswith("b_p_site"), names)
    @test length(block) == shared
    @test block == findall(startswith("b_p_site"), twin_names)
    @test names[block] == twin_names[block]
end

# The two lowerings of one model at the same unconstrained point. Members are
# fitted in key order, which is the order the explicit model declares them in,
# so the two parameter vectors line up once the shared block's names agree.
function check_member_twin(m, twin, name; shared)
    stan = consumer_stan(m, "collection-" * name; mod=@__MODULE__).model
    ref = consumer_stan(twin, "explicit-" * name; mod=@__MODULE__).model
    names = BridgeStan.param_unc_names(stan)
    n = length(names)
    check_shared_block(names, BridgeStan.param_unc_names(ref), shared)
    rk, problem = consumer_problem(m)
    rk_twin, twin_problem = consumer_problem(twin)
    @test rk.model.layout.total == n
    check_shared_block(string.(coordinate_names(rk.model.layout)),
        string.(coordinate_names(rk_twin.model.layout)), shared)
    for u in (zeros(n), collect(range(-0.32, 0.41; length=n)), [0.3sin(i) for i in 1:n])
        value, grad = BridgeStan.log_density_gradient(stan, u; propto=false)
        expected, ref_grad = BridgeStan.log_density_gradient(ref, u; propto=false)
        @test value ≈ expected
        @test grad ≈ ref_grad
        value, grad = LogDensityProblems.logdensity_and_gradient(problem, u)
        expected, ref_grad = LogDensityProblems.logdensity_and_gradient(twin_problem, u)
        @test value ≈ expected
        @test grad ≈ ref_grad
    end
    (; rk, stan)
end

@stestset "A member keeps its intercept beside its parent-block margin" begin
    site = ["x","y"]
    records = [(id=:b, center=-0.4, site=["y","y","x"]),
               (id=:a, center=0.3, site=["x","y"])]
    input = (; records, site, primary=[0.1,-0.1], y=[0.4,0.2])
    m = centred_panels(input)
    twin = centred_explicit((; site, input.primary, a_site=records[2].site,
        b_site=records[1].site, ya=[input.y[2]], yb=[input.y[1]]))
    (; rk, stan) = check_member_twin(m, twin, "parent-block-intercept"; shared=12)
    sb = SBBRMI(m; mod=@__MODULE__, total_groups=())
    @test only(ranef_blocks(sb)).n_terms == 3
    d = brm_descriptor(sb)
    cnames = BridgeStan.param_names(stan)
    scales = [only(brm_ranef_sd_coordinates(d, :shift, cnames; id=:p,
        submodel=(:readings, key)).coordinates) for key in (:a,:b)]
    @test scales == [findfirst(==("b_p_site_tau.$i"), cnames) for i in (2,3)]
    @test all(key -> length(brm_outputs(d; submodel=(:readings, key), logical=:shift)) == 1, (:a,:b))
    more = vcat(records, [(; records[1]..., id=:c)])
    larger = centred_panels((; input..., records=more, y=[input.y; 0.3]))
    @test stan_code(SBBRMI(larger; mod=@__MODULE__, total_groups=())) == stan_code(sb)
    small_program = BRM._rk_emit_ast(rk.plan)
    large_program = BRM._rk_emit_ast(RKBRMI(larger).plan)
    @test small_program.defs == large_program.defs
    @test small_program.main == large_program.main
    reordered = (; input..., records=reverse(records), y=reverse(input.y))
    @test stan_code(reprocess(sb, reordered)) == stan_code(sb)
    @test reprocess(rk, reordered) isa RKBRMI
end

@stestset "A member covariate and intercept sit beside its parent-block margin" begin
    site = ["x","y"]
    records = [(id=:b, center=-0.4, dose=[0.2,0.9,0.4], site=["y","y","x"]),
               (id=:a, center=0.3, dose=[0.7,0.1], site=["x","y"])]
    input = (; records, site, primary=[0.1,-0.1], y=[0.4,0.2])
    twin = dosed_explicit((; site, input.primary, a_site=records[2].site, a_dose=records[2].dose,
        b_site=records[1].site, b_dose=records[1].dose, ya=[input.y[2]], yb=[input.y[1]]))
    check_member_twin(dosed_panels(input), twin, "parent-block-covariate"; shared=12)
end

# One member written two ways: its intercept as a coefficient of the formula
# that also holds its parent-block margin, and as a scalar beside an
# intercept-free margin. Both return one value per site to the clause.
@brm function centred_reading(entry)
    base ~ 1 + (1 | parentblock(:p) | entry.site)
    effect(base, Intercept) ~ Normal(entry.center, 0.7)
    @observe s trajectory member begin
        entry.y[s] ~ Normal(member[entry.rows[s]] .+ trajectory, 0.5)
    end
    return base
end

@brm function shifted_reading(entry)
    centre ~ Normal(entry.center, 0.7)
    margin ~ 0 + (1 | parentblock(:p) | entry.site)
    base = centre .+ margin
    @observe s trajectory member begin
        entry.y[s] ~ Normal(member[entry.rows[s]] .+ trajectory, 0.5)
    end
    return base
end

observed_readings(component) = brm(quote
    level ~ 1 + (1 | p | site)
    effect(level, Intercept) ~ Normal(0.0, 1.0)
    for entry in records
        channels[entry.id] ~ $component(entry)
    end
    primary .~ Normal.(level, 1)
    @plate for i in eachindex(level)
        trajectory[i] = 0.5 * level[i]
        observe(channels, i, trajectory[i])
    end
end; mod=@__MODULE__)

# The same members in the explicit spelling that replaces the deprecated
# `@observe` clause: each takes the parent's trajectory as an argument and
# scores its readings in its own subject plate.
@brm function explicit_centred_reading(entry, trajectory)
    base ~ 1 + (1 | parentblock(:p) | entry.site)
    effect(base, Intercept) ~ Normal(entry.center, 0.7)
    @plate for s in eachindex(entry.y)
        entry.y[s] .~ Normal.(base[entry.rows[s]] .+ trajectory[s], 0.5)
    end
    return base
end

@brm function explicit_shifted_reading(entry, trajectory)
    centre ~ Normal(entry.center, 0.7)
    margin ~ 0 + (1 | parentblock(:p) | entry.site)
    base = centre .+ margin
    @plate for s in eachindex(entry.y)
        entry.y[s] .~ Normal.(base[entry.rows[s]] .+ trajectory[s], 0.5)
    end
    return base
end

explicit_observed_readings(component) = brm(quote
    level ~ 1 + (1 | p | site)
    effect(level, Intercept) ~ Normal(0.0, 1.0)
    primary .~ Normal.(level, 1)
    @plate for i in eachindex(level)
        trajectory[i] = 0.5 * level[i]
    end
    for entry in records
        channels[entry.id] ~ $component(entry, trajectory)
    end
end; mod=@__MODULE__)

@stestset "An observation clause reads a member's intercept and parent-block margin" begin
    site = ["s1","s2","s3"]
    reading(id, center, counts, shift) = (; id, center, site,
        rows=[fill(i, n) for (i, n) in enumerate(counts)],
        y=[shift .+ 0.1 .* collect(1:n) for n in counts])
    records = [reading(:late, -0.4, [2,0,1], 0.3), reading(:early, 0.3, [1,2,2], -0.2)]
    input = (; site, records, primary=[0.1,-0.2,0.4])
    legacy = check_member_twin(observed_readings(:centred_reading)(input),
        observed_readings(:shifted_reading)(input), "parent-block-observed"; shared=15)
    explicit = check_member_twin(explicit_observed_readings(:explicit_centred_reading)(input),
        explicit_observed_readings(:explicit_shifted_reading)(input),
        "parent-block-observed-explicit"; shared=15)
    # Both spellings give the same density at every coordinate.
    names = BridgeStan.param_unc_names(legacy.stan)
    @test BridgeStan.param_unc_names(explicit.stan) == names
    n = length(names)
    for u in (zeros(n), collect(range(-0.32, 0.41; length=n)), [0.3sin(i) for i in 1:n])
        value, gradient = BridgeStan.log_density_gradient(legacy.stan, u; propto=false)
        expected, reference = BridgeStan.log_density_gradient(explicit.stan, u; propto=false)
        @test value ≈ expected
        @test gradient ≈ reference
    end
end
end
