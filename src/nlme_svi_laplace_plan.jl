# Structural certificate for the initial, whole-window Gaussian collapse.
# No numerical derivative checks participate in eligibility. Unknown expression
# routes are refused rather than inferred affine from sampled evaluations.
_brm_svi_gaussian_error(message) = throw(ArgumentError("GaussianBlockLaplace: " * message))
_brm_svi_gaussian_require(ok, message) = ok || _brm_svi_gaussian_error(message)

_brm_svi_gaussian_literal(x) = x isa Real && isfinite(x)
# A prior argument's number: a literal, or a data scalar the program reads by name.
_brm_svi_gaussian_number(x, reg) = x isa Symbol ? get(reg.inputs, x, nothing) : x
_brm_svi_gaussian_args(args, reg) = map(arg -> _brm_svi_gaussian_number(arg, reg), args)
function _brm_svi_gaussian_fixed_prior(prior)
    # The random-effect emitter's missing override is its literal default
    # LogNormal(0, 1), not a model-dependent prior expression.
    prior === nothing && return true
    p = _brm_prepare_expr(prior)
    p isa _BRMPreparedExpr || return false
    all(_brm_svi_gaussian_literal, p.args) &&
        all(_brm_svi_gaussian_literal, values(p.kwargs))
end

function _brm_svi_gaussian_scale(scale, parameters)
    scale isa Real && return isfinite(scale) && scale > 0
    scale isa _BRMPreparedRef && return scale.axis in (:scalar, :whole) &&
        _brm_svi_gaussian_scale(scale.name, parameters)
    scale isa Symbol && return scale in parameters
    false
end

# A cell can draw a series after fitting if its column is absent and no
# measured response uses the cell's calculations. Keep the refusal for
# measured series, component calls (which can observe data themselves)
# and statements whose effects we cannot classify.
function _brm_svi_gaussian_unread_body(kernel, observed)
    all(o -> _rk_omitted_column(get(kernel.columns, o.source, nothing)),
        kernel.scan_observed) || return false
    bound = Set{Symbol}()
    for statement in kernel.body
        if _rk_is_cell_component(statement)
            return false
        elseif Meta.isexpr(statement, :(=)) || _is_brm_scan(statement)
            union!(bound, _rk_cell_statement_writes(statement))
        elseif !isxcall(statement, :~)
            return false
        end
    end
    reads = Set{Symbol}()
    for o in kernel.observations
        o.source in observed || continue
        foreach(arg -> arg isa _BRMPreparedRef ? push!(reads, arg.name) :
            _brm_cell_value_refs!(reads, arg), o.arguments)
    end
    isdisjoint(bound, reads)
end

function _brm_svi_gaussian_kernel(kernel::_RKPreparedKernelAssignment, predictors, parameters,
        observed)
    _brm_svi_gaussian_require(kernel.collected === nothing && isempty(kernel.outputs) &&
        _brm_svi_gaussian_unread_body(kernel, observed),
        "UncertifiedPlateBody: only direct observation-only plates are certified")
    routes = Dict{Symbol,NamedTuple}()
    for o in kernel.observations
        o.source in observed || continue
        _brm_svi_gaussian_require((o.callable === Normal || _brm_stan_family(o.callable) === :normal) &&
            length(o.arguments) == 2 && o.weight === nothing && o.modifier === nothing && isempty(o.bounds),
            "UnsupportedObservation: plate requires an unmodified Normal law")
        mean, scale = o.arguments
        k = mean isa Symbol ? findfirst(==(mean), kernel.params) : nothing
        _brm_svi_gaussian_require(k !== nothing,
            "UncertifiedMean: plate location must directly read a predictor input")
        input = kernel.inputs[k]
        _brm_svi_gaussian_require(input.source in predictors && input.kind in (:gather, :element),
            "UncertifiedMean: plate input is not a certified predictor")
        if input.kind === :gather
            rows = get(kernel.columns, input.rows, nothing)
            _brm_svi_gaussian_require(rows isa AbstractVector &&
                all(r -> r isa AbstractVector && all(i -> i isa Integer, r), rows),
                "UncertifiedIndex: predictor gather must use fixed integer rows")
        end
        scale_name = scale isa Symbol ? scale : scale isa _BRMPreparedRef ? scale.name : nothing
        _brm_svi_gaussian_require(!(scale_name in kernel.params) &&
            _brm_svi_gaussian_scale(scale, parameters),
            "UncertifiedScale: plate scale must be a positive literal or independent scalar")
        _brm_svi_gaussian_require(!haskey(routes, o.source), "AmbiguousObservation: repeated plate response")
        argument_routes = Tuple(_rk_kernel_cell_argument(kernel, name, arg)
            for (name, arg) in zip(o.argument_names, o.arguments))
        refs = Tuple(a.ref for a in argument_routes)
        cells = Dict(a.ref => a.ref for a in argument_routes if a.route in (:input, :plate))
        routes[o.source] = (; refs, cells, nested=o.nested, predictor=input.source, callable=o.callable)
    end
    routes
end
_brm_svi_gaussian_kernel(kernel, predictors, parameters, observed) =
    _brm_svi_gaussian_error("UncertifiedAssignment: only direct observation plates are certified")

# Abstract dependence on the integrated coordinates: false is independent,
# true is affine, and nothing is unknown/nonlinear. This reads the prepared
# value graph; it neither runs a callable nor samples a density.
_brm_svi_gaussian_affine(x::Real, values) = isfinite(x) ? false : nothing
_brm_svi_gaussian_affine(x::Symbol, values) = get(values, x, nothing)
_brm_svi_gaussian_affine(x::_BRMPreparedRef, values) = get(values, x.name, nothing)
_brm_svi_gaussian_affine(x, values) = nothing
function _brm_svi_gaussian_affine(x::_BRMPreparedExpr, values)
    args = map(a -> _brm_svi_gaussian_affine(a, values), x.args)
    kwargs = map(a -> _brm_svi_gaussian_affine(a, values), Base.values(x.kwargs))
    any(isnothing, args) && return nothing
    any(isnothing, kwargs) && return nothing
    # A leaf with only independent inputs is a conditional offset, even when
    # its computation is nonlinear. A model value hidden behind an unknown
    # reference does not reach this branch.
    !any(args) && !any(kwargs) && return false
    isempty(kwargs) || return nothing
    # A broadcast, also one over the cells of a collection or a plate, applies its
    # function to what the operands hold for each row.
    f = x.callable isa _BRMBroadcastCall ? x.callable.f : x.callable
    (f === (+) || f === (-)) && return true
    # Row-wise products preserve the unit factorization used by carry moments.
    # A matrix product can mix units and needs a separate locality proof.
    if f === (*) || f === _brm_dotted_product || f isa _BRMRowScale
        return count(identity, args) == 1 ? true : nothing
    elseif f === (/) && length(args) == 2
        return args[2] ? nothing : args[1]
    elseif x.callable === getindex && !isempty(args)
        return any(Base.tail(args)) ? nothing : first(args)
    end
    nothing
end

function _brm_svi_gaussian_values(plan::_RKValuePlan, predictors, parameters)
    # Model bindings take precedence over a same-named data column.
    assigned = Set(a.name for a in plan.assignments)
    static = setdiff(union(Set(keys(plan.columns)), keys(plan.regression.inputs)),
        predictors, parameters, assigned)
    values = Dict{Symbol,Bool}(name => false for name in static)
    merge!(values, Dict(name => false for name in parameters))
    merge!(values, Dict(name => true for name in predictors))
    values
end

# An entire cell may stay conditional, including its non-Gaussian priors.
# Its prepared input/global edges cover both the member's law and its return.
# A cell that reads any integrated predictor needs the observation-only proof
# above instead. Do not adopt ordinary SVI's repartition of cell coordinates.
function _brm_svi_gaussian_conditional(kernel::_RKPreparedKernelAssignment, values)
    all(kernel.inputs) do input
        input.kind in (:element, :gather) || return false
        get(values, input.source, nothing) === false || return false
        input.kind === :element && return true
        rows = get(kernel.columns, input.rows, nothing)
        rows isa AbstractVector &&
            all(r -> r isa AbstractVector && all(i -> i isa Integer, r), rows)
    end && all(name -> get(values, name, nothing) === false, kernel.globals)
end

function _brm_svi_gaussian_assignment!(values, conditional, routes,
        assignment::_BRMPreparedAssignment, context)
    affine = _brm_svi_gaussian_affine(assignment.expression, values)
    _brm_svi_gaussian_require(affine !== nothing,
        "UncertifiedAssignment: $(assignment.name) is not structurally affine")
    values[assignment.name] = affine
end
function _brm_svi_gaussian_assignment!(values, conditional, routes,
        kernel::_RKPreparedKernelAssignment, context)
    (; predictors, parameters, outputs, observed) = context
    if _brm_svi_gaussian_conditional(kernel, values)
        push!(conditional, kernel.name)
        for name in (kernel.name, kernel.cells, outputs[kernel.name]...)
            values[name] = false
        end
        # These are the argument bindings emitted by this independent cell.
        for o in kernel.observations
            o.source in observed || continue
            for (name, arg) in zip(o.argument_names, o.arguments)
                values[_rk_kernel_cell_argument(kernel, name, arg).ref] = false
            end
        end
    else
        current = _brm_svi_gaussian_kernel(kernel, predictors, parameters, observed)
        _brm_svi_gaussian_require(isempty(intersect(keys(routes), keys(current))),
            "AmbiguousObservation: multiple plate routes")
        merge!(routes, current)
    end
end
_brm_svi_gaussian_assignment!(values, conditional, routes, assignment, context) =
    _brm_svi_gaussian_error("UncertifiedAssignment: $(assignment.name) has no dependency certificate")

function _brm_svi_gaussian_observations(plan::_RKValuePlan, predictors, parameters,
        unfitted, observed)
    _brm_svi_gaussian_require(isempty(plan.completions), "UnsupportedCompletion: missing-value completion")
    routes = Dict{Symbol,NamedTuple}()
    values = _brm_svi_gaussian_values(plan, predictors, parameters)
    conditional = Set{Symbol}()
    # A plate can emit both measured and generated responses. Its routes
    # and the lowered observations must use the same activity selection.
    context = (; predictors, parameters, outputs=_rk_kernel_output_names(plan), observed)
    for assignment in plan.assignments
        # A plate can also contain observations. Only skip a plain definition.
        assignment isa _BRMPreparedAssignment && assignment.name in unfitted && continue
        _brm_svi_gaussian_assignment!(values, conditional, routes, assignment, context)
    end
    used = Set{Symbol}()
    observations = filter(o -> o.name in observed, plan.observations)
    _brm_svi_gaussian_require(!isempty(observations), "MissingObservation: no Gaussian observations")
    for o in observations
        _brm_svi_gaussian_require(!(o isa _RKScanObservation), "UnsupportedObservation: scan")
        d = o.distribution
        _brm_svi_gaussian_require(d isa _BRMPreparedExpr &&
            (d.callable === Normal || _brm_stan_family(d.callable) === :normal) &&
            length(d.args) == 2 && isempty(d.kwargs) && o.modifier === nothing &&
            o.weight === nothing && o.missing_response === nothing,
            "UnsupportedObservation: requires an unmodified Normal law")
        if haskey(routes, o.name)
            route = routes[o.name]
            _brm_svi_gaussian_require(d.callable === route.callable &&
                all(a -> a isa _BRMPreparedRef, d.args) &&
                Tuple(a.name for a in d.args) == route.refs,
                "UncertifiedObservationRoute: lowered plate arguments differ")
            _brm_svi_gaussian_require(route.nested ?
                (o isa _RKNestedObservation && o.cells == route.cells) : !(o isa _RKNestedObservation),
                "UncertifiedObservationRoute: lowered plate indexing differs")
            push!(used, o.name)
        else
            mean, scale = d.args
            _brm_svi_gaussian_require(!(o isa _RKNestedObservation) &&
                _brm_svi_gaussian_affine(mean, values) !== nothing,
                "UncertifiedMean: location must be structurally affine in the integrated coordinates")
            _brm_svi_gaussian_require(scale isa Real ? _brm_svi_gaussian_scale(scale, parameters) :
                _brm_svi_gaussian_affine(scale, values) === false,
                "UncertifiedScale: scale depends on an uncertified expression")
        end
    end
    _brm_svi_gaussian_require(used == Set(keys(routes)), "UncertifiedObservationRoute: unused plate observation")
    conditional
end
function _brm_svi_gaussian_observations(plan::_RKStructuralPlan, predictors, parameters,
        unfitted, observed)
    responses = filter(o -> o.response in observed, plan.responses)
    _brm_svi_gaussian_require(!isempty(responses), "MissingObservation: no Gaussian observations")
    for o in responses
        _brm_svi_gaussian_require(o.family === :gaussian && o.link === :identity &&
            o.predictor in predictors && o.scale_predictor === nothing && o.weights === nothing &&
            o.evidence.kind === :none && o.interval === nothing,
            "UnsupportedObservation: requires direct unmodified Gaussian regression")
        _brm_svi_gaussian_require(_brm_svi_gaussian_scale(o.scale, parameters),
            "UncertifiedScale: scale depends on an uncertified expression")
    end
    Set{Symbol}()
end
_brm_svi_gaussian_observations(plan, predictors, parameters, unfitted, observed) =
    _brm_svi_gaussian_error("UnsupportedPlan: held-out or unknown observation plan")

"""Certify an affine Gaussian block without evaluating a density or its derivatives.

`latent`, `globals`, `field`, and `unit_blocks` use full sampler indices.
`prior_mean` and diagonal `prior_precision` are aligned with `latent`.
Collection coordinates stay in `globals` when the member law and return are
independent of the integrated block; their priors need not be Gaussian.
The certificate covers initial whole-window inference, not streaming carry.
"""
function _brm_svi_gaussian_certificate(backend::RKBRMI, view::BRMNLMEView)
    reg = _rk_regression(backend.plan)
    # Frozen fitting twins are bound data, emitted without any sampler
    # expression. HSGP axes/coordinates/group levels need these even in the
    # direct affine model. Other derived-expression routes remain uncertified.
    fit_inputs=all(reg.derived) do d
        Meta.isexpr(d.expression,:_rk_fit_input,1) &&
            only(d.expression.args) isa AbstractVector &&
            haskey(reg.columns,d.name) && isequal(reg.columns[d.name],only(d.expression.args))
    end
    # Check every prior and definition except those RKPPL explicitly
    # excludes from the fit. A fitted declaration can have zero coordinates.
    roles = _rk_bound_roles(backend)
    unfitted = _rk_unfitted_names(roles)
    _brm_svi_gaussian_require(all(a -> a.name in unfitted, reg.assignments) && fit_inputs &&
        isempty(reg.r2d2_priors) && isempty(reg.horseshoe_priors) &&
        all(p -> p.name in unfitted, reg.vector_parameters),
        "UncertifiedRegression: only bound fit inputs may be derived; structured priors are unsupported")
    parameters = Set{Symbol}()
    for p in reg.parameters
        p.name in unfitted && continue
        bounds = p.support_override
        _brm_svi_gaussian_require(all(_brm_svi_gaussian_literal, _brm_svi_gaussian_args(p.args, reg)) &&
            (bounds === nothing || bounds isa Symbol || (bounds isa Tuple &&
                all(x -> x isa Real, _brm_svi_gaussian_args(Base.tail(bounds), reg)))),
            "UncertifiedPrior: scalar prior must have literal arguments")
        push!(parameters, p.name)
    end
    predictors = Set(p.name for p in reg.predictors)
    for p in reg.predictors
        # The activity split also accounts for uses on the link scale.
        p.name in reg.inactive && continue
        _brm_svi_gaussian_require(p.link === :identity, "NonAffinePredictor: predictor link must be identity")
        for t in p.terms
            _brm_svi_gaussian_term(t, p.name, reg)
        end
    end
    for b in reg.ranef_buckets
        all(m -> m.predictor in reg.inactive, b.margins) && continue
        _brm_svi_gaussian_require(b.dist === nothing && b.decomposition === nothing &&
            b.level_cor === nothing && b.grouping.form === :plain && b.grouping.by === nothing &&
            all(_brm_svi_gaussian_fixed_prior, b.sd_priors),
            "UnsupportedUnitPrior: requires Gaussian plain groups with independent fixed-argument scale priors")
        for margin in b.margins
            z = margin.z
            _brm_svi_gaussian_require(z.kind === :ones || (z.kind === :column &&
                haskey(reg.columns, z.column) && all(_brm_svi_gaussian_literal, reg.columns[z.column])),
                "UncertifiedUnitDesign: requires fixed intercept or continuous column")
        end
    end
    conditional = _brm_svi_gaussian_observations(backend.plan, predictors, parameters,
        unfitted, Set(roles.observed))
    records = _rk_coordinate_records(backend)
    prior = Dict{Int,Tuple{Float64,Float64}}()
    field = Int[]
    for r in records
        if r.kind in (:cell_component, :cell_latent)
            _brm_svi_gaussian_require(r.kernel in conditional,
                "UncertifiedConditionalPrior: $(r.declaration) reads an integrated coordinate")
            continue
        end
        _brm_svi_gaussian_record!(prior, field, r, reg, view)
    end
    units = sort!(unique(reduce(vcat, view.subject_coordinates; init=Int[])))
    _brm_svi_gaussian_require(all(i -> haskey(prior, i), units), "UncertifiedUnitPrior: uncovered unit coordinates")
    latent = sort!(collect(keys(prior)))
    _brm_svi_gaussian_require(!isempty(latent), "MissingGaussianBlock: no certified Gaussian coordinates")
    globals = setdiff(collect(eachindex(view.coordinates)), latent)
    (; globals, latent, field=sort!(field), prior_mean=[prior[i][1] for i in latent],
        prior_precision=[prior[i][2] for i in latent], unit_blocks=deepcopy(view.subject_coordinates),
        scope=(; likelihood=:affine_gaussian, integration=:joint_conditional_gaussian,
            window=:whole, streaming=false, spectral_bound=:prior_precision))
end

function _brm_svi_gaussian_term(t, predictor, reg)
    if t.kind in (:intercept, :continuous)
        nrows = t.kind === :intercept ? reg.n_obs :
            length(get(reg.columns, only(t.columns), ()))
        _brm_svi_gaussian_require(_brm_nlme_population_column(reg, predictor, t.addressee, nrows) !== nothing,
            "UncertifiedPopulationDesign: requires a fixed scalar design column")
    elseif t.kind === :ranef_gather
        _brm_svi_gaussian_require(any(b -> b.group === t.options.bucket_group && b.id === t.options.bucket_id,
            reg.ranef_buckets), "UncertifiedUnitDesign: unmatched random-effect gather")
    elseif t.kind === :hsgp
        o = t.options
        cor = get(o, :level_cor, nothing)
        _brm_svi_gaussian_require(cor isa _BRMMultigroupCoordinates && cor.method === :hsgp &&
            cor.lambda isa Real && isfinite(cor.lambda) && cor.lambda > 0 && isempty(cor.positions) &&
            all(isfinite, cor.coordinates) && !get(o, :latent, true) && isempty(get(o, :hyper_plans, ())) &&
            get(o, :anchor, nothing) === nothing && get(o, :mask, nothing) === nothing &&
            get(o, :orthogonal, nothing) === nothing && get(o, :cov, :exp_quad) === :exp_quad &&
            all(c -> haskey(reg.columns, c) && all(_brm_svi_gaussian_literal, reg.columns[c]), t.columns) &&
            _brm_svi_gaussian_fixed_prior(o.rho_prior) && _brm_svi_gaussian_fixed_prior(o.sigma_prior),
            "UnsupportedSharedField: requires fixed-coordinate multigroup HSGP with scalar hyperpriors")
    else
        _brm_svi_gaussian_error("UncertifiedTerm: $(t.kind)")
    end
end

function _brm_svi_gaussian_record!(prior, field, r, reg, view)
    if r.kind === :population
        ps = filter(p -> p.predictor === r.predictor && p.addressee === r.coefficient, reg.population_priors)
        args = length(ps) == 1 ? _brm_svi_gaussian_args(only(ps).args, reg) : ()
        _brm_svi_gaussian_require(length(ps) == 1 && only(ps).family === :Normal &&
            length(args) == 2 && all(_brm_svi_gaussian_literal, args) && args[2] > 0,
            "UnsupportedPopulationPrior: requires an unbounded literal Normal prior")
        indices = findall(n -> _brm_nlme_owned(n, r.declaration), view.coordinates)
        _brm_svi_gaussian_require(length(indices) == 1, "UnsupportedPopulationPrior: nonscalar coefficient")
        mu, sd = args
        precision = inv(Float64(sd)^2)
        _brm_svi_gaussian_require(isfinite(precision) && precision > 0,
            "UnsupportedPopulationPrior: precision is not representable as positive finite Float64")
        prior[only(indices)] = (Float64(mu), precision)
    elseif r.kind === :ranef
        for i in findall(n -> _brm_nlme_owned(n, r.z), view.coordinates)
            prior[i] = (0., 1.)
        end
    elseif r.kind === :hsgp
        _brm_svi_gaussian_require(r.grouped && r.level_correlation && r.locals !== nothing,
            "UnsupportedSharedField: field is not shared across groups")
        weights = Symbol(r.declaration, ".", r.locals.weights)
        indices = findall(n -> _brm_nlme_owned(n, weights), view.coordinates)
        _brm_svi_gaussian_require(!isempty(indices), "MissingSharedField: standardized weights not found")
        append!(field, indices)
        for i in indices
            prior[i] = (0., 1.)
        end
    elseif r.kind !== :scalar
        _brm_svi_gaussian_error("UnsupportedCoordinateBlock: $(r.kind)")
    end
end
