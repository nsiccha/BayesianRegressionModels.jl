# The renderer consumes semantic outputs and the prepared population design.
# These names describe the model the user wrote, independent of how RK packs
# several coefficients together or splits a parameter across coordinates.
struct _RKDescription
    id::String
    columns::Tuple
    inputs::Tuple
    outputs::Vector{NamedTuple}
    plan::NamedTuple
end

_brmd_module(::_RKDescription) = nothing
_brmd_binding(x::Symbol, ::Nothing) = x
_brmd_covariance_factor_binding(::_RKDescription, owner) = nothing
_brmd_inclusions(::_RKDescription, env, id) = env, ()
_brmd_role(::_RKDescription, op, key) = op.role
_brmd_total_bindings(::_RKDescription) = ()
_brmd_ranef_level_correlation(::_RKDescription, b) = nothing

function _rk_description_context(rk, descriptor, program)
    brmi = brm_source(rk)
    context = program.context
    outputs = NamedTuple[]
    bindings = Dict{Symbol,NamedTuple}()
    preproc = Dict{Symbol,NamedTuple}()
    predictors = _rk_regression(rk.plan).predictors
    names = Tuple(p.name for p in predictors)
    for p in predictors
        for term in p.terms
            term.kind in (:intercept, :continuous, :offset, :factor, :ranef_gather) ||
                throw(ArgumentError("brm_description: unsupported RK term $(term.kind) in $(p.name)"))
        end
        prior_sources = Any[]
        geometry = _rk_model_predictor_geometry(brmi, context, p.name;
            available_predictors=names, tolerant_default=true, prior_sources)
        design = geometry.component.design
        bindings[p.name] = (; role=:population_effect, logical=p.name,
            design_columns=design.columns, priors=geometry.priors, prior_sources)
        for column in design.columns
            prep = column.preprocess
            isnothing(prep) && continue
            preproc[column.label] = (; prep.kind, prep.const_, prep.raw_ref, dim_coupled=false)
        end
    end
    for op in program.operations
        op.role === :prior_modifier && continue
        op.expression isa NamedColumn && parent(op.expression) isa DataColumn && continue
        op.role in (:predictor, :observation, :assignment, :parameter) ||
            throw(ArgumentError("brm_description: unsupported RK declaration $(op.name)"))
        name = something(_brm_lp_logical_name(brmi, op.name), op.name)
        role = op.role === :predictor ? :linear_predictor : op.role
        if role === :linear_predictor && !haskey(bindings, name)
            throw(ArgumentError("brm_description: no prepared RK design for $name"))
        end
        value = get(context.data, name, nothing)
        dims = role === :linear_predictor ? (rk.plan.n_obs,) :
            isnothing(value) ? () : size(value)
        push!(outputs, (; name, logical=name, role, kind=op.role, size=dims, segments=nothing))
    end
    plan = (; parent=brmi, data=context.data, bindings, preproc, descriptor.held_out)
    _RKDescription(descriptor.id, descriptor.columns, descriptor.inputs, outputs, plan)
end

function _rk_description_groups(rk)
    blocks = _rk_report_blocks(rk)
    buckets = _rk_regression(rk.plan).ranef_buckets
    length(blocks) == length(buckets) || throw(ArgumentError(
        "brm_description: incomplete RK random-effect inventory"))
    groups = NamedTuple[]
    for (index, (r, bucket)) in enumerate(zip(blocks, buckets))
        r.kind === :ranef && r.id === bucket.id && r.group === bucket.group &&
            r.margin_keys == Tuple(_brm_ranef_margin_key.(bucket.margins)) &&
            !haskey(r, :level_correlation) && isnothing(bucket.decomposition) ||
            throw(ArgumentError("brm_description: unsupported RK block $(r.group)"))
        levels = _rk_adaptive_levels(rk, r)
        margins = _rk_report_margins(r)
        K = length(margins)
        key = (:random_effect, isnothing(r.id) ? (:independent,index) : r.id, r.group)
        block = (; binding=_rk_adaptive_binding(r), family=r.bucket_kind, r.group, r.id,
            by=nothing, n_terms=K, n_groups=length(levels), noncentered=true, levels)
        sd_prior = copy(bucket.sd_priors)
        # The RK intercept's default is sampled directly on the SD scale.
        if r.bucket_kind === :intercept1 && isnothing(only(sd_prior))
            sd_prior[1] = ExprColumn(LogNormal, 0.0, 1.0)
        end
        cfg = (; sd_prior, bucket.dist, bucket.known_cor, bucket.lkj_eta,
            sd_configured=map(!isnothing, bucket.sd_priors),
            correlation_configured=!isnothing(bucket.eta_input))
        push!(groups, (; key, block, margins, configuration=cfg, correlated=K>1,
            correlation=_brmd_block_correlation(K, cfg),
            shared=length(unique(m.predictor for m in margins))>1))
    end
    groups
end

function _rk_description_priors(d, program, groups, anchors, notation, texts)
    priors = BRMPriorDescription[]
    for op in program.operations
        op.role === :predictor || continue
        name = something(_brm_lp_logical_name(d.plan.parent, op.name), op.name)
        b = d.plan.bindings[name]
        for (i, c) in enumerate(b.design_columns)
            expression = something(b.priors[i], _brmd_default_normal())
            prior = isempty(b.prior_sources) ? nothing : b.prior_sources[i]
            source = isnothing(prior) ? (; kind=:default) :
                (; kind=:selector, selector=prior.spelling, specificity=prior.rank)
            id = (:population, name, c.label)
            p = c.preprocess
            if !isnothing(p) && p.kind === :population_factor_dummy
                cellmeans = c.label in c.effect_addresses
                reference = cellmeans ? nothing : _brm_population_level_value(c, 1)
                level = _brm_population_level_value(c)
                coding = cellmeans ? :cellmeans : :treatment
                source = merge(source, (; predictor=c.source, level, reference, coding))
                position = cellmeans ? p.const_.level : p.const_.level - 1
                id = (:population, name, c.effect_block, :level, position)
            end
            push!(priors, _brmd_prior(d, id, expression, _brmd_support(getf(expression)),
                source, anchors, notation, texts))
        end
    end
    _brmd_ranef_priors!(priors, d, groups, anchors, notation, texts)
    for op in program.operations
        op.role === :parameter || continue
        law = last(getargs(op.expression, 2))
        law isa ExprColumn && getf(law) in (_brm_vector_prior, _brm_matrix_prior) &&
            (law = last(getargs(law)))
        law isa ExprColumn || throw(ArgumentError("brm_description: unsupported RK prior for $(op.name)"))
        push!(priors, _brmd_prior(d, (:parameter, op.name), law, _brmd_support(getf(law)),
            (; kind=:declaration, family=getf(law)), anchors, notation, texts))
    end
    Tuple(priors)
end

"""
    brm_description(rk::RKBRMI; hooks=(), labels=Dict(), prior_anchors=Dict(), texts=description_texts())

Describe an RK regression using its declaration, prepared design, effective
coefficient priors and fitted group levels. Uses the same logical prior IDs,
hooks, notation and translations as the descriptor method. Supports ordinary
population terms, offsets, factors, scalar parameters and plain grouped
effects. Unsupported plans and structured priors raise an error. Check
`complete` and `diagnostics` for unrendered calls within a supported plan.
"""
function brm_description(rk::RKBRMI; hooks=(), labels=Dict(), prior_anchors=Dict(),
        texts::BRMDescriptionTexts=_BRMD_EN_TEXTS)
    plan = rk.plan
    plan isa _RKStructuralPlan && isempty(plan.r2d2_priors) &&
        isempty(plan.horseshoe_priors) || throw(ArgumentError(
        "brm_description: expected an RK regression without shrinkage allocations"))
    brmi = brm_source(rk)
    program = _brm_prepare_program(brmi)
    d = _rk_description_context(rk, brm_descriptor(rk), program)
    groups = _rk_description_groups(rk)
    notation = _brmd_block_notation(_brmd_notation(d, labels), groups, labels, texts)
    constants = _brmd_constants(d.plan)
    priors = _rk_description_priors(d, program, groups, prior_anchors, notation, texts)
    roots = collect(_brmd_components(d, priors, constants, notation, texts; groups))
    parts = _brmd_finish_parts!(roots, d, priors, constants, notation, texts, groups)
    _brmd_render(d.id, brm_documentation(brmi), parts, hooks, texts)
end
