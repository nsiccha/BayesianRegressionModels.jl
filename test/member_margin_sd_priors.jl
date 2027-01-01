# SD priors a record component states for its own margin in the parent's block:
# `sd(base, parentblock(:p)) ~ ...`. The oracle is the same model with every
# member written out in the parent, where the block reads each member's scale as
# an ordinary `reference_scale`.
module MemberMarginSDPriorsTest

include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using ReactiveKernelsDistributionKernels
using Random

# A parent whose members are `component(entry, arguments...)`.
collection(component; arguments=(), block=()) = brm(quote
    sigma ~ Exponential(1)
    root ~ 1 + (1 | p | site)
    effect(root, Intercept) ~ Normal(0, 1)
    for entry in records
        panels[entry.id] ~ $component(entry, $(arguments...))
    end
    $(block...)
    primary .~ Normal.(root, sigma)
    y .~ Normal.(panels, 1)
end; mod=@__MODULE__)

# The same model with each member written out. `members` are in the block's
# margin order: `(; id, reference=<SD statement or nothing>, log, own)`.
function written_out(members; block=())
    statements = Any[]
    for (; id, statement, log, own) in members
        site, scale, y = Symbol(id, :_site), Symbol(id, :_scale), Symbol(id, :_y)
        append!(statements, (:($scale ~ LogNormal(log(0.5), 1)),
            :($(log ? :(log($id)) : id) ~ $(own ? 1 : 0) + (1 | p | $site)),
            :($y .~ Normal.(sum($id) + $scale, 1))))
        own && push!(statements, :(effect($id, Intercept) ~ Normal(0, 0.7)))
        append!(statements, statement)
    end
    brm(quote
        sigma ~ Exponential(1)
        root ~ 1 + (1 | p | site)
        effect(root, Intercept) ~ Normal(0, 1)
        $(block...)
        $(statements...)
        primary .~ Normal.(root, sigma)
    end; mod=@__MODULE__)
end
written(id, statement...; log=false, own=true) = (; id, statement, log, own)

function written_out_data(data)
    columns = Dict{Symbol,Any}(:site => data.site, :primary => data.primary)
    for (record, y) in zip(data.records, data.y)
        columns[Symbol(record.id, :_site)] = record.site
        columns[Symbol(record.id, :_sd)] = record.sd
        columns[Symbol(record.id, :_y)] = [y]
    end
    haskey(data, :common) && (columns[:common] = data.common)
    (; columns...)
end

# The position of each member-model coordinate in the written-out model. The
# shared block and the parent's own coordinates have the same names; a member's
# are addressed by its key.
function written_out_positions(names, twin_names, member_names)
    position(name) = something(findfirst(==(name), twin_names), 0)
    positions = map(name -> position(get(member_names, name, name)), names)
    @test sort(positions) == eachindex(twin_names)
    positions
end

function stan_member_names(sb, twin, names, twin_names, members)
    d, t = brm_descriptor(sb), brm_descriptor(twin)
    out = Dict{String,String}()
    for (; id, own) in members
        submodel = (:panels, id)
        out[names[only(brm_output_coordinates(d, :scale, names; submodel))]] = string(id, "_scale")
        own || continue
        at = brm_population_effect_coordinates(d, :base, names; coefficient=:Intercept, submodel)
        to = brm_population_effect_coordinates(t, id, twin_names; coefficient=:Intercept)
        out[names[only(at.coordinates)]] = twin_names[only(to.coordinates)]
    end
    out
end

rk_member_names(m) = Dict("$(last(axis.path)).$name.$i" => string(key, "_", twin)
    for axis in BRM._brm_collection_axes(m) for (i, key) in enumerate(axis.keys)
    for (name, twin) in ("scale" => "scale", "base_Intercept" => "Intercept"))

# The transport pairs the shared block's coordinates, whichever member states
# the scale of a margin.
function check_member_transport(transport, rk, problem, stan, points)
    for u in points
        stan_u = brm_rk_to_stan(transport, u)
        @test brm_check_coordinate_transport(transport, rk, stan, u).max_error <= 1e-12
        value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        expected, expected_gradient =
            BridgeStan.log_density_gradient(stan, stan_u; propto=false)
        @test value ≈ expected + transport.logdensity_offset rtol=1e-10
        @test gradient ≈ brm_stan_gradient_to_rk(transport, u, expected_gradient) rtol=1e-9
    end
end

# On each backend the member model and its written-out twin are one density at
# the same parameters.
function check_against_written_out(builder, data, members, name; block=())
    m, t = builder(data), written_out(members; block)(written_out_data(data))
    sb, twin = (SBBRMI(x; mod=@__MODULE__, total_groups=()) for x in (m, t))
    stan = consumer_stan(m, name; mod=@__MODULE__).model
    reference = consumer_stan(t, name * "-written-out"; mod=@__MODULE__).model
    names, twin_names = BridgeStan.param_unc_names(stan), BridgeStan.param_unc_names(reference)
    positions = written_out_positions(names, twin_names,
        stan_member_names(sb, twin, names, twin_names, members))
    rk, problem = consumer_problem(m)
    rk_twin, twin_problem = consumer_problem(t)
    rk_positions = written_out_positions(string.(coordinate_names(rk.model.layout)),
        string.(coordinate_names(rk_twin.model.layout)), rk_member_names(m))
    place(u, positions) = (v = similar(u); v[positions] = u; v)
    rng = Xoshiro(20261217)
    points = [zeros(length(names)), (0.6 .* randn(rng, length(names)) for _ in 1:2)...]
    for u in points
        value, gradient = BridgeStan.log_density_gradient(stan, u; propto=false)
        expected, expected_gradient =
            BridgeStan.log_density_gradient(reference, place(u, positions); propto=false)
        @test value ≈ expected rtol=1e-10
        @test gradient ≈ expected_gradient[positions] rtol=1e-9
        rk_value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
        expected, expected_gradient =
            LogDensityProblems.logdensity_and_gradient(twin_problem, place(u, rk_positions))
        @test rk_value ≈ expected rtol=1e-10
        @test gradient ≈ expected_gradient[rk_positions] rtol=1e-9
        # The origin is one point on both backends.
        iszero(u) && @test rk_value ≈ value rtol=1e-10
    end
    check_member_transport(brm_coordinate_transport(rk, sb, names), rk, problem, stan, points)
    (; sb, twin, stan, reference, rk, points, twin_points=[place(u, positions) for u in points])
end

constrained(stan, points) = (
    names=BridgeStan.param_names(stan; include_tp=true),
    draws=reduce(vcat, permutedims(BridgeStan.param_constrain(stan, u; include_tp=true)) for u in points))

const SHARED_BUDGET = (:(sd(:, p) ~ r2d2(mean_R2=0.5, prec_R2=2.0, concentration=1.0, reference_scale=sigma)),)

@brm function assay(entry, floor_sd)
    scale ~ LogNormal(log(0.5), 1)
    if entry.log
        log(base) ~ 1 + (1 | parentblock(:p) | entry.site)
        sd(base, parentblock(:p)) ~ r2d2(reference_scale=scale)
    else
        base ~ 1 + (1 | parentblock(:p) | entry.site)
        if entry.reference == "parameter"
            sd(base, parentblock(:p)) ~ r2d2(reference_scale=scale)
        elseif entry.reference == "expression"
            sd(base, parentblock(:p)) ~ r2d2(reference_scale=2 * scale / entry.sd)
        elseif entry.reference == "field"
            sd(base, parentblock(:p)) ~ r2d2(reference_scale=entry.sd)
        elseif entry.reference == "input"
            sd(base, parentblock(:p)) ~ r2d2(reference_scale=floor_sd)
        end
    end
    effect(base, Intercept) ~ Normal(0, 0.7)
    return sum(base) + scale
end

const SITES = ["s1", "s2"]
record(id, sd, site; kwargs...) = (; id, sd, site=SITES[site], kwargs...)
const ASSAYS = let
    assay(id, reference, sd, site; log=false) = record(id, sd, site; reference, log)
    (; site=SITES, primary=[0.3, -0.4], common=0.8, y=[0.2, -0.5, 0.9, 0.1, -0.3, 0.6, 0.4],
        records=[assay(:linked, "parameter", 1.0, [2, 1]; log=true),
            assay(:south, "parameter", 1.0, [1, 2, 2]), assay(:silent, "none", 1.0, [2, 1]),
            assay(:field, "field", 1.3, [1, 2]), assay(:north, "parameter", 1.0, [2, 2, 1]),
            assay(:input, "input", 1.0, [2, 1]), assay(:expression, "expression", 0.7, [1, 1, 2])])
end

@stestset "Each member's margin is measured against the reference it states" begin
    reference(id, value) = :(sd($id, p) ~ r2d2(reference_scale=$value))
    members = [written(:silent), written(:input, reference(:input, :common)),
        written(:field, reference(:field, :field_sd)),
        written(:expression, :(expression_reference = 2 * expression_scale / expression_sd),
            reference(:expression, :expression_reference)),
        written(:north, reference(:north, :north_scale)),
        written(:south, reference(:south, :south_scale)),
        written(:linked, reference(:linked, :linked_scale); log=true)]
    fit = check_against_written_out(collection(:assay; arguments=(:common,), block=SHARED_BUDGET),
        ASSAYS, members, "member-margin-references"; block=SHARED_BUDGET)

    # The readers report each margin on its member's predictor, whichever way
    # the block holds it.
    d, t = brm_descriptor(fit.sb), brm_descriptor(fit.twin)
    (; names, draws) = constrained(fit.stan, fit.points)
    twin_draws = constrained(fit.reference, fit.twin_points)
    block = only(brm_ranef_draws(d, draws, names; id=:p))
    expected = only(brm_ranef_draws(t, twin_draws.draws, twin_draws.names; id=:p))
    @test block.levels == expected.levels
    @test block.sd ≈ expected.sd
    @test block.cor ≈ expected.cor
    @test block.effects ≈ expected.effects
    for (k, (; id)) in enumerate(members)
        submodel = (:panels, id)
        both = brm_ranef_sd_coordinates(d, :base, names; id=:p, submodel, relative=true)
        tau = draws[:, only(both.coordinates)]
        if id in (:silent, :input, :field)
            @test both.reference === nothing
            @test only(brm_ranef_sd_coordinates(d, :base, names; id=:p, submodel).coordinates) ==
                only(both.coordinates)
            @test tau ≈ expected.sd[:, k + 1]
        else
            @test both.reference.submodel == submodel
            id === :expression || @test both.reference.name === :scale
            @test tau .* draws[:, only(both.reference.coordinates)] ≈ expected.sd[:, k + 1]
            @test_throws "product of two posterior coordinates" brm_ranef_sd_coordinates(
                d, :base, names; id=:p, submodel)
        end
    end
    # Adaptive centering rebuilds the block's own scales, in which a margin
    # measured in a member parameter has reference one.
    unconstrained = BridgeStan.param_unc_names(fit.stan)
    centering = only(adaptive_centering_blocks(fit.sb, unconstrained))
    for (k, (; id)) in enumerate(members)
        tau = only(brm_ranef_sd_coordinates(d, :base, names; id=:p, submodel=(:panels, id),
            relative=true).coordinates)
        @test [exp(BRM._adaptive_log_scale(u, centering.table, k + 1)) for u in fit.points] ≈
            draws[:, tau]
    end
    @test length(only(adaptive_centering_blocks(fit.rk)).scales) == length(members) + 1

    # The reference is one of the member's own parameters, so it has to be among the draws.
    kept = findall(!endswith("scale.1"), names)
    @test_throws "measures its margin in" brm_ranef_draws(d, draws[:, kept], names[kept]; id=:p)

    # New rows for the same members keep the program. RKBRMI does not freeze any
    # random-effect R2D2 budget yet, so there the preprocessing is refitted.
    rows = merge(ASSAYS, (; records=[merge(r, (; site=reverse(r.site))) for r in ASSAYS.records]))
    @test stan_code(reprocess(fit.sb, rows)) == stan_code(fit.sb)
    wider = reprocess(fit.rk, merge(rows, (; common=1.1)); freeze_constants=false)
    @test BRM._rk_emit_ast(wider.plan).main == BRM._rk_emit_ast(fit.rk.plan).main
end

@brm function alone(entry)
    sd(base, parentblock(:p)) ~ r2d2(mean_R2=0.4, prec_R2=3, concentration=1, reference_scale=scale)
    base ~ 0 + (1 | parentblock(:p) | entry.site)
    scale ~ LogNormal(log(0.5), 1)
    return sum(base) + scale
end

@stestset "Without a block-wide budget a member's R2D2 statement is its own" begin
    data = (; site=SITES, primary=[0.3, -0.4], y=[0.2, -0.5],
        records=[record(:b, 1.0, [1, 2, 2]), record(:a, 1.0, [2, 1])])
    own(id, scale) = written(id, :(sd($id, p) ~ r2d2(mean_R2=0.4, prec_R2=3, concentration=1,
        reference_scale=$scale)); own=false)
    check_against_written_out(collection(:alone), data, [own(:a, :a_scale), own(:b, :b_scale)],
        "member-margin-own-share")
end

@brm function direct(entry, common)
    scale ~ LogNormal(log(0.5), 1)
    base ~ 1 + (1 | parentblock(:p) | entry.site)
    effect(base, Intercept) ~ Normal(0, 0.7)
    width = 2 * entry.sd
    if entry.law == "field"
        sd(base, parentblock(:p)) ~ Exponential(width)
    elseif entry.law == "input"
        sd(:, parentblock(:p)) ~ Gamma(2, common)
    elseif entry.law == "known"
        sd(base, parentblock(:p)) = entry.sd
    end
    return sum(base) + scale
end

@stestset "A direct law and a known SD read record fields and inputs" begin
    data = (; site=SITES, primary=[0.3, -0.4], common=0.8, y=[0.2, -0.5, 0.9, 0.1, -0.3],
        records=[record(:known, 0.9, [1, 2, 2]; law="known"), record(:silent, 1.0, [2, 1]; law="none"),
            record(:wide, 1.4, [1, 2]; law="field"), record(:input, 1.0, [2, 1]; law="input"),
            record(:narrow, 0.3, [2, 1]; law="field")])
    members = [written(:silent), written(:known, :(sd(known, p) = known_sd)),
        written(:input, :(sd(input, p) ~ Gamma(2, common))),
        written(:narrow, :(sd(narrow, p) ~ Exponential(2 * narrow_sd))),
        written(:wide, :(sd(wide, p) ~ Exponential(2 * wide_sd)))]
    check_against_written_out(collection(:direct; arguments=(:common,)), data, members,
        "member-margin-direct-laws")
end

@brm function covariate_assay(entry)
    scale ~ LogNormal(log(0.5), 1)
    base ~ 1 + entry.dose + (1 | parentblock(:p) | entry.site)
    sd(base, parentblock(:p)) ~ r2d2(reference_scale=scale)
    return sum(base) + scale
end
@brm function smooth_assay(entry)
    scale ~ LogNormal(log(0.5), 1)
    base ~ 1 + hsgp(entry.dose; k=4) + (1 | parentblock(:p) | entry.site)
    sd(base, parentblock(:p)) ~ r2d2(reference_scale=scale)
    return sum(base) + scale
end
@brm function plain_assay(entry)
    scale ~ LogNormal(log(0.5), 1)
    base ~ 1 + (1 | parentblock(:p) | entry.site)
    sd(base, parentblock(:p)) ~ r2d2(reference_scale=scale)
    return sum(base) + scale
end

@stestset "A budget with include= needs no reference for members without coefficients" begin
    data = (; site=SITES, primary=[0.3, -0.4], y=[0.2, -0.5],
        records=[record(id, 1.0, [1, 2, 2]; dose=[0.1, 0.5, 0.9]) for id in (:a, :b)])
    budget(include) = (:(sd(:, p) ~ r2d2(mean_R2=0.5, prec_R2=2.0, reference_scale=sigma, include=$include)),)
    both = :((:population, :contrasts))
    for component in (:plain_assay, :smooth_assay)
        m = collection(component; block=budget(both))(data)
        names = coordinate_names(RKBRMI(m).model.layout)
        # Root and two members share the simplex; no coefficient takes a share.
        @test count(name -> occursin("phi", String(name)), names) == 2
        @test occursin("dirichlet", stan_code(SBBRMI(m; mod=@__MODULE__, total_groups=())))
    end
    m = collection(:covariate_assay; block=budget(both))(data)
    @test_throws r"sample the coefficients of `base` \(`[a-z_]*dose`\)" RKBRMI(m)
    @test_throws r"sample the coefficients of `base` \(`[a-z_]*dose`\)" SBBRMI(m;
        mod=@__MODULE__, total_groups=())
    # Contrasts alone leave the covariate's own prior in place.
    @test RKBRMI(collection(:covariate_assay; block=budget(QuoteNode(:contrasts)))(data)) isa RKBRMI
end

# A component with one SD statement on its margin.
member(statement) = brm(:(function probe(entry, common)
    scale ~ LogNormal(log(0.5), 1)
    ratio = scale / 2
    base ~ 1 + (1 | parentblock(:p) | entry.site)
    $statement
    return sum(base) + scale
end); mod=@__MODULE__)

@stestset "Statements the parent cannot apply are refused with the reason" begin
    data = (; site=SITES, primary=[0.3, -0.4], common=0.8, y=[0.2, -0.5],
        records=[record(:a, 1.0, [1, 2]), record(:b, -1.0, [2, 1])])
    bind(statement; block=SHARED_BUDGET) =
        collection(member(statement); arguments=(:common,), block)(data)
    # The parent samples the SD before the member's parameters exist.
    for (statement, name) in ((:(sd(base, parentblock(:p)) ~ Exponential(scale)), "scale"),
            (:(sd(base, parentblock(:p)) ~ Exponential(ratio)), "scale"),
            (:(sd(base, parentblock(:p)) = ratio), "scale"))
        @test_throws "reads `$name`, which each member of `panels` declares itself" bind(statement; block=())
    end
    @test_throws "owns the one R² and concentration" bind(
        :(sd(base, parentblock(:p)) ~ r2d2(mean_R2=0.4, prec_R2=3, reference_scale=scale)))
    @test_throws "needs `reference_scale=`" bind(:(sd(base, parentblock(:p)) ~ r2d2()))
    @test_throws "strictly positive" bind(:(sd(base, parentblock(:p)) ~ r2d2(reference_scale=entry.sd)))
    @test_throws "one number per member" bind(:(sd(base, parentblock(:p)) ~ r2d2(reference_scale=entry.site)))
    @test_throws "matches no margin of this member" bind(:(sd(other, parentblock(:p)) ~ r2d2(reference_scale=scale)))
    @test_throws "matches no margin of this member" bind(:(sd(base, parentblock(:q)) ~ r2d2(reference_scale=scale)))
    @test_throws "one margin in its parent's block" bind(
        :(sd(base, parentblock(:p), dose) ~ r2d2(reference_scale=scale)))
    # A component reads only its inputs: a name it does not declare captures
    # neither the parent's parameter nor its data.
    limited = merge(data, (; limit=0.8))
    for (statement, name) in ((:(sd(base, parentblock(:p)) ~ r2d2(reference_scale=sigma)), "sigma"),
            (:(sd(base, parentblock(:p)) ~ r2d2(reference_scale=2 * limit)), "limit"),
            (:(sd(base, parentblock(:p)) ~ r2d2(reference_scale=sqrt(scale * sigma))), "sigma"))
        model = collection(member(statement); arguments=(:common,), block=SHARED_BUDGET)
        @test_throws "reads undeclared input `$name`" SBBRMI(model(limited); mod=@__MODULE__, total_groups=())
        @test_throws "reads undeclared input `$name`" RKBRMI(model(limited))
    end
    @test_throws "reads undeclared input `limit`" collection(
        member(:(sd(base, parentblock(:p)) ~ Exponential(limit))); arguments=(:common,))(limited)
    # One block has direct SDs or derived ones.
    @test_throws "mixes" SBBRMI(bind(:(sd(base, parentblock(:p)) ~ Exponential(1)));
        mod=@__MODULE__, total_groups=())
    @test_throws "mixes" RKBRMI(bind(:(sd(base, parentblock(:p)) ~ Exponential(1))))
    # The parent owns the block's correlation and its law.
    @test_throws "owns its one correlation" member(:(cor(:, parentblock(:p)) ~ LKJCholesky(3, 2)))
end

module Elsewhere
using BayesianRegressionModels, Distributions
const Rate = Exponential
@brm function away(entry)
    scale ~ LogNormal(log(0.5), 1)
    base ~ 1 + (1 | parentblock(:p) | entry.site)
    if entry.own
        sd(base, parentblock(:p)) ~ r2d2(R2=Beta(2, 3), reference_scale=scale)
    else
        sd(base, parentblock(:p)) ~ Rate(2 * entry.sd)
    end
    return sum(base) + scale
end
end
@brm function nearby(entry)
    scale ~ LogNormal(log(0.5), 1)
    base ~ 1 + (1 | parentblock(:p) | entry.site)
    if entry.own
        sd(base, parentblock(:p)) ~ r2d2(R2=Beta(2, 3), reference_scale=scale)
    else
        sd(base, parentblock(:p)) ~ Exponential(2 * entry.sd)
    end
    return sum(base) + scale
end

@stestset "A statement means the same wherever its component is defined and called" begin
    for (own, block) in ((true, ()), (false, (:(sd(root, p) ~ Exponential(1)),)))
        data = (; site=SITES, primary=[0.3, -0.4], y=[0.2, -0.5],
            records=[record(:a, 1.0, [1, 2]; own), record(:b, 0.6, [2, 1]; own)])
        sb(component, data) = SBBRMI(collection(component; block)(data); mod=@__MODULE__, total_groups=())
        rk(component, data) = BRM._rk_emit_ast(RKBRMI(collection(component; block)(data)).plan).main
        expected = sb(nearby, data)
        # The caller's own `scale` column is not the member's `scale`.
        for (component, columns) in ((Elsewhere.away, data), (nearby, merge(data, (; scale=[1.0, 2.0]))))
            model = sb(component, columns)
            @test stan_code(model) == stan_code(expected)
            @test BRM.ranef_effect_priors(model.parent) == BRM.ranef_effect_priors(expected.parent)
            @test rk(component, columns) == rk(nearby, data)
        end
    end
end
end
