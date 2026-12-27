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

# One parameter a structured term owns: its name in the term, its law, the
# bounds the term declares it with and its dimension.
_rk_term_parameter_law(name, law, bounds=NamedTuple(), dimension=()) =
    (; name, law, bounds, dimension)
_rk_term_scale(name, law; lower=0.0, dimension=()) =
    _rk_term_parameter_law(name, law, (; lower), dimension)
_rk_term_share(name, law) = _rk_term_parameter_law(name, law, (; lower=0.0, upper=1.0))
_rk_term_flat(name, n) =
    _rk_term_parameter_law(name, ExprColumn(_brmd_flat_prior), NamedTuple(), (n,))
_rk_term_standardized(name, n) =
    _rk_term_parameter_law(name, ExprColumn(_brmd_standard_normal_prior), NamedTuple(), (n,))

# The parameters of a prepared term, in the order and under the names its Stan
# submodel declares them (`_sb_car_bym2`, `_sb_s_generic`, …), so both backends
# describe one term with one set of prior ids. A term whose parameters are not
# listed here answers with its name instead, and is refused by it: a description
# that left out its hyperpriors would be wrong.
_rk_term_parameters(term) = string(nameof(term.callable))

function _rk_term_parameters(term::_BRMPreparedTerm{typeof(car)})
    st = term.state
    scale = _rk_term_scale(:sigma, st.sd_prior)
    field = _rk_term_parameter_law(:phi, ExprColumn(brm_icar, st.node1, st.node2,
        st.comp_start, st.comp_size), NamedTuple(), (st.n_struct,))
    st.type === :bym2 && return (scale, _rk_term_share(:rho, st.mixing_prior), field,
        _rk_term_standardized(:theta, length(st.nodes)))
    _brm_car_scaled_icar(st) && return (scale, field,
        _rk_term_standardized(:theta, st.n_island))
    (scale, field)
end

_rk_term_parameters(term::_BRMPreparedTerm{typeof(s)}) = (
    _rk_term_flat(:b_fixed, size(term.state.Xnull, 2)),
    _rk_term_scale(:sd_pen, term.state.sd_prior; dimension=(1,)),
    _rk_term_standardized(:b_pen_raw, size(term.state.Zpen, 2)))

function _rk_term_parameters(term::_BRMPreparedTerm{typeof(t2)})
    st = term.state
    # The three smoothing scales are one vector with one prior.
    allequal(st.sd_priors) || return "t2 with a prior per smoothing scale"
    (_rk_term_flat(:b_fixed, size(st.Xfixed, 2)),
     _rk_term_scale(:sd_pen, first(st.sd_priors); dimension=(3,)),
     _rk_term_standardized(:b_rr_raw, size(st.Zrr, 2)),
     _rk_term_standardized(:b_rn_raw, size(st.Zrn, 2)),
     _rk_term_standardized(:b_nr_raw, size(st.Znr, 2)))
end

function _rk_term_parameters(term::_BRMPreparedTerm{typeof(gp)})
    st = term.state
    length_scales = st.iso ? () : (length(term.source),)
    (_rk_term_scale(:rho, st.rho_prior; dimension=length_scales),
     _rk_term_scale(:sigma, st.sigma_prior),
     _rk_term_standardized(:z, size(st.X, 1)))
end

# An ungrouped, non-centred HSGP. Grouped weights, partial centering and the
# space × period basis declare other parameters, which are not listed here.
function _rk_term_parameters(term::_BRMPreparedTerm{typeof(hsgp)})
    st = term.state
    haskey(st, :by) || return "hsgp with periodic="
    isnothing(st.by) || return "hsgp with by="
    all(iszero, st.centeredness) || return "hsgp with partial centering"
    n_basis = st.cov === :periodic ? 2 * only(st.K) : prod(st.K)
    (_rk_term_scale(st.iso ? :rho_iso : :rho, st.rho_prior; lower=st.rho_lower,
        dimension=st.iso ? () : (length(term.source),)),
     _rk_term_scale(:sigma, st.sigma_prior),
     _rk_term_standardized(:beta_raw, n_basis))
end

# A trajectory of one time point is zero: it has no innovation to scale.
function _rk_term_parameters(term::_BRMPreparedTerm{typeof(dar)})
    st = term.state
    n = length(st.time)
    n < 2 && return ()
    (_rk_term_share(:beta, st.ar_prior), _rk_term_scale(:sigma, st.sd_prior),
     _rk_term_standardized(:z, n - 1))
end

# The sum-to-zero walks sample other coordinates than their Stan twins.
function _rk_term_parameters(term::_BRMPreparedTerm{typeof(rw)})
    st = term.state
    st.sum_to_zero && return "rw with sum_to_zero=true"
    (_rk_term_scale(:sigma, st.sd_prior), _rk_term_standardized(:z, st.n_steps - 1))
end

_rk_term_parameters(term::_BRMPreparedTerm{typeof(cdar)}) = (
    _rk_term_scale(:sigma, term.state.sd_prior), _rk_term_share(:rho, term.state.ar_prior),
    _rk_term_standardized(:eta, term.state.n_groups * term.state.n_steps))

# One level leaves no increment, so the term is zero.
function _rk_term_parameters(term::_BRMPreparedTerm{typeof(mo1)})
    n = length(term.state.levels) - 1
    n < 1 && return ()
    (_rk_term_parameter_law(:simplex_incr, term.state.simplex_prior,
        (; domain=:simplex), (n,)),)
end

# The name a term's parameters are listed under: its Stan carrier's
# (`_sb_unique_structured_term_names`). A walk, an areal field and a tensor
# smooth always name their predictor, by its link-scale name (`log_sigma`);
# the others name it on a repeat.
function _rk_term_carrier!(taken, term, target)
    family = nameof(term.callable)
    axes = term.callable === cdar ? string(first(term.source)) :
        join(term.source isa Tuple ? term.source : (term.source,), "_")
    scoped = string(family, "_", target, "_", axes)
    name = Symbol(term.callable in (car, rw, cdar, dar, t2) ? scoped :
        string(family, "_", axes))
    name in taken && (name = Symbol(scoped))
    serial = 2
    while name in taken
        name = Symbol(scoped, "_", serial)
        serial += 1
    end
    push!(taken, name)
    name
end

const _RK_DESCRIBED_TERM_KINDS = (:intercept, :continuous, :offset, :factor, :ranef_gather,
    :car, :spline, :gp, :hsgp, :dar, :rw, :cdar, :monotonic_summand)
_rk_refuse_described_term(what, predictor) = throw(ArgumentError(
    "brm_description: unsupported RK term $what in $predictor"))

# The described terms of one predictor: each one's name and parameters.
function _rk_description_terms!(taken, preproc, brmi, geometry, predictor)
    isempty(geometry.terms) && return ()
    scope = geometry.predictor.emitted_name
    hyper = any(plan -> plan.lp === predictor, _sb_collect_hyper_plans(brmi))
    # The terms as written, in the order the geometry prepared them.
    raw = Tuple(t for t in _brm_additive_terms(
        last(getargs(linear_predictor_op(brmi, predictor), 2))) if _brm_prepares_term(t))
    map(geometry.terms, raw) do term, written
        parameters = _rk_term_parameters(term)
        parameters isa String && _rk_refuse_described_term(parameters, predictor)
        # A hyper-predictor replaces the length scale or the SD it names.
        term.callable === hsgp && hyper &&
            _rk_refuse_described_term("hsgp with a hyper-predictor", predictor)
        name = _rk_term_carrier!(taken, term, scope)
        # The approximation domain is part of an HSGP's description.
        if term.callable === hsgp && !term.state.latent
            preproc[Symbol(:PHI_, name)] = (; kind=:hsgp, raw_ref=term.source,
                const_=(; fits=get(term.state, :fits, nothing), term.state.K, term.state.cov),
                dim_coupled=false, term_key=_brm_term_full_key(written))
        end
        (; name, parameters)
    end
end

function _rk_description_context(rk, descriptor, program)
    brmi = brm_source(rk)
    context = program.context
    outputs = NamedTuple[]
    bindings = Dict{Symbol,NamedTuple}()
    preproc = Dict{Symbol,NamedTuple}()
    predictors = _rk_regression(rk.plan).predictors
    names = Tuple(p.name for p in predictors)
    carriers = Set{Symbol}()
    for p in predictors
        for term in p.terms
            term.kind in _RK_DESCRIBED_TERM_KINDS || _rk_refuse_described_term(term.kind, p.name)
        end
        prior_sources = Any[]
        geometry = _rk_model_predictor_geometry(brmi, context, p.name;
            available_predictors=names, tolerant_default=true, prior_sources)
        design = geometry.component.design
        # The renderer writes a factor from its levels' priors, so its indicator
        # columns are no design columns of the equation: listed there as well,
        # every level would appear twice.
        bindings[p.name] = (; role=:population_effect, logical=p.name,
            design_columns=Tuple(c for c in design.columns if isnothing(c.preprocess) ||
                c.preprocess.kind !== :population_factor_dummy),
            prior_columns=design.columns, priors=geometry.priors, prior_sources,
            terms=_rk_description_terms!(carriers, preproc, brmi, geometry, p.name))
        for column in design.columns
            prep = column.preprocess
            isnothing(prep) && continue
            preproc[column.label] = (; prep.kind, prep.const_, prep.raw_ref, dim_coupled=false)
        end
    end
    for op in program.operations
        op.role === :prior_modifier && continue
        # A name the formula reads (a data column, `nothing`, `Inf`) is no
        # declaration. RKBRMI has already refused a name it cannot resolve.
        _brm_is_read_binding(op.expression) && continue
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

_rk_term_prior_id(carrier, name) = (:parameter, carrier, name)
# A `Uniform` law states its own ends; any other law is restricted to the
# bounds the term declares the parameter with.
_rk_term_support(law, bounds) = getf(law) isa Type && getf(law) <: Uniform ? NamedTuple() :
    merge(_brmd_support(getf(law)), map(_brmd_snapshot, bounds))

# The priors of one term: improper ones, then values held fixed, then sampled
# parameters, as the descriptor method lists them. A value computed from other
# quantities (`sd(mu, s(x)) = 2 * tau`) is no parameter and has no prior.
function _rk_description_term_priors!(priors, d, term, anchors, notation, texts)
    listed = filter(p -> !_brm_is_derived_term_value(p.law), term.parameters)
    known(p) = _brm_is_known_term_value(p.law)
    flat(p) = !known(p) && getf(p.law) === _brmd_flat_prior
    sampled(p) = !known(p) && !flat(p)
    bindings = Tuple((; name=last(id), role=:parameter, path=Base.tail(id),
            value=BRMDescriptionReference(last(id), :scalar, id), prior_ids=())
        for id in (_rk_term_prior_id(term.name, p.name) for p in listed if sampled(p)))
    for keep in (flat, known, sampled), p in listed
        keep(p) || continue
        id = _rk_term_prior_id(term.name, p.name)
        law, support, source = if known(p)
            ExprColumn(Dirac, p.law.value), NamedTuple(), (; kind=:known)
        elseif flat(p)
            p.law, NamedTuple(), (; kind=:flat, proper=false, p.dimension)
        else
            p.law, _rk_term_support(p.law, p.bounds),
                (; kind=:generated, family=getf(p.law), p.dimension, binding_id=id)
        end
        push!(priors, _brmd_prior(d, id, law, support, source, anchors, notation, texts;
            bindings))
    end
end

function _rk_description_priors(d, program, groups, anchors, notation, texts)
    priors = BRMPriorDescription[]
    for op in program.operations
        op.role === :predictor || continue
        name = something(_brm_lp_logical_name(d.plan.parent, op.name), op.name)
        b = d.plan.bindings[name]
        for (i, c) in enumerate(b.prior_columns)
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
        if op.role === :predictor
            name = something(_brm_lp_logical_name(d.plan.parent, op.name), op.name)
            for term in d.plan.bindings[name].terms
                _rk_description_term_priors!(priors, d, term, anchors, notation, texts)
            end
        end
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
    brm_description(rk::RKBRMI; hooks=(), labels=Dict(), prior_anchors=Dict(), texts=description_texts(), digits=4)

Describe an RK regression using its declaration, prepared design, effective
coefficient priors and fitted group levels. Uses the same logical prior IDs,
hooks, notation, translations and number of digits as the descriptor method.

Supports population terms, offsets, factors, scalar parameters, plain grouped
effects and these structured terms with the priors of all their parameters:
`car`, `s`, `t2`, `gp`, `hsgp`, `dar`, `rw`, `cdar` and `mo1`. An error names a
term it cannot describe completely: `mo`, `me`, `ar` and `gmrf`, a
sum-to-zero `rw`, and an `hsgp` with `by=`, partial centering, a hyper-predictor
or a space × period field (`periodic=`; `cov=:periodic` is described).
Shrinkage priors raise an error too. Check `complete` and
`diagnostics` for unrendered calls within a supported plan.
"""
function brm_description(rk::RKBRMI; hooks=(), labels=Dict(), prior_anchors=Dict(),
        texts::BRMDescriptionTexts=_BRMD_EN_TEXTS, digits=_BRMD_DIGITS)
    plan = rk.plan
    plan isa _RKStructuralPlan && isempty(plan.r2d2_priors) &&
        isempty(plan.horseshoe_priors) || throw(ArgumentError(
        "brm_description: expected an RK regression without shrinkage allocations"))
    brmi = brm_source(rk)
    texts = _brmd_written_with(texts, digits, _brm_shown_names(brmi))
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
