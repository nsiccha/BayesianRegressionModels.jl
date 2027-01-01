"""
    _BRMPreparedRef(name, axis)

A logical reference in a prepared model expression. `axis` is `:scalar`,
`:observation`, `:observation_row`, or `:whole`; it makes row indexing a property of the formula
reference rather than a guess based on the value's Julia container type.
"""
struct _BRMPreparedRef
    name::Symbol
    axis::Symbol
    function _BRMPreparedRef(name::Symbol, axis::Symbol)
        axis in (:scalar, :observation, :observation_row, :whole) || throw(ArgumentError(
            "prepared reference axis must be :scalar, :observation, :observation_row, or :whole"))
        new(name, axis)
    end
end

"""A callable expression retained from an `ExprColumn`, including keywords.

As for [`ExprColumn`](@ref), the arguments and keywords are not type
parameters: they would spell the expression tree in the type of every
prepared node above them, and planning would compile once per tree."""
struct _BRMPreparedExpr{F}
    callable::F
    args::Tuple
    kwargs::NamedTuple
    _BRMPreparedExpr(@nospecialize(callable), @nospecialize(args::Tuple),
        @nospecialize(kwargs::NamedTuple)) = new{typeof(callable)}(callable, args, kwargs)
end

# Row gathers of a broadcast law must leave a shared numeric input intact.
# The same axis applies to a free data reference in a component.
_brm_data_reference_axis(::Number) = :scalar
_brm_data_reference_axis(_) = :observation

_brm_has_row_ref(@nospecialize(x)) = false
_brm_has_row_ref(x::_BRMPreparedRef) =
    x.axis in (:observation, :observation_row)
_brm_has_row_ref(@nospecialize(x::Tuple)) = any(_brm_has_row_ref, _brm_operands(x))
_brm_has_row_ref(@nospecialize(x::_BRMPreparedExpr)) =
    any(_brm_has_row_ref, _brm_operands(x.args)) ||
    any(_brm_has_row_ref, _brm_operands(x.kwargs))

struct _BRMPreparedParameter{P,S}
    name::Symbol
    prior::P
    support::S
    normalized::Bool
end

struct _BRMPreparedPredictor{E,L,P,D}
    name::Symbol
    expression::E
    link::L
    term_priors::P
    dependencies::D
end

"""
An assignment of the model: `name = expression`.

The expression and the dependencies are not type parameters. With them a
model's assignments had one type per kind of expression and number of
dependencies. Every function and closure that received an assignment was
compiled once for each of those types, and a tuple of a model's assignments
had a type that belonged to that model alone.
"""
struct _BRMPreparedAssignment
    name::Symbol
    expression::Any
    dependencies::Any
    _BRMPreparedAssignment(name::Symbol, @nospecialize(expression),
        @nospecialize(dependencies)) = new(name, expression, dependencies)
end

struct _BRMPreparedObservation{L,E,Y,M,W,MI}
    name::Symbol
    lhs::L
    distribution::E
    response::Y
    modifier::M
    weight::W
    missing_response::MI
end
_BRMPreparedObservation(name, lhs, distribution, response, modifier, weight) =
    _BRMPreparedObservation(name, lhs, distribution, response, modifier, weight,
        _brm_missing_response_plan(lhs; prefix="BRM preparation"))

# Like the source program, this is a planning snapshot rather than a numeric
# executor. Keep model-sized heterogeneous tuples out of its type signature.
"""
Backend-neutral semantic program. Backends may prepare only the operation
classes they consume; `source_operations` always retains the complete ordered
BRMI program so unsupported backend features are not discarded.
"""
struct _BRMPreparedModel{G}
    program::G
    parameters::Tuple
    predictors::Tuple
    assignments::Tuple
    observations::Tuple
    # A tuple's type belongs to one model. Building the snapshot is not compiled
    # for it, and nothing loops over it with its type (`_brm_statements`).
    _BRMPreparedModel(program::G, @nospecialize(parameters::Tuple),
        @nospecialize(predictors::Tuple), @nospecialize(assignments::Tuple),
        @nospecialize(observations::Tuple)) where {G} =
        new{G}(program, parameters, predictors, assignments, observations)
end

function Base.getproperty(model::_BRMPreparedModel, field::Symbol)
    field === :context && return getfield(model, :program).context
    field === :order && return getfield(model, :program).order
    field === :source_operations &&
        return getfield(model, :program).context.parent.operations
    getfield(model, field)
end


"""
    _brm_prepare_model(brmi; program=_brm_prepare_program(brmi))

Prepare the backend-neutral ordered expression graph without deciding which
operations a backend can execute. This intentionally retains exotic terms and
joint responses in `source_operations`; backend-specific preparation can add
geometry while sharing the same identities and dependency order.
"""
Base.@nospecializeinfer function _brm_prepare_model(@nospecialize(brmi::BRMI);
                            program=_brm_prepare_program(brmi),
                            additional_parameters=(), observation_overrides=Dict())
    context = program.context
    axes = Dict{Symbol,Symbol}(key => _brm_data_reference_axis(value)
        for (key, value) in context.data)
    parameters = Any[]
    predictors = Any[]
    assignments = Any[]
    observations = Any[]
    operations_by_name = Dict(operation.name => operation
                              for operation in program.operations)
    # Seed declaration shapes before preparing expressions. Implicit family
    # parameters (for example ordinal cutpoints) use the same preparation as
    # explicitly declared priors.
    raw_parameters = Pair{Symbol,Any}[key => prior for (key, prior) in additional_parameters]
    implicit_names = Set(first.(raw_parameters))
    for key in program.order
        operation = operations_by_name[key]
        if operation.role === :parameter && !(key in implicit_names)
            push!(raw_parameters, key => last(getargs(operation.expression)))
        elseif operation.role === :predictor
            axes[key] = :observation
        end
    end
    for (key, prior) in raw_parameters
        axes[key] = _brm_parameter_reference_axis(prior)
    end
    prior_axes = copy(axes)
    foreach(key -> prior_axes[key] = :whole, keys(context.data))
    for (key, prior) in raw_parameters
        push!(parameters, _BRMPreparedParameter(
            key, _brm_prepare_expr(_brm_prior_broadcasts(prior), prior_axes), :distribution, true))
    end
    for operation_name in program.order
        prepared_operation = operations_by_name[operation_name]
        key = prepared_operation.name
        operation = prepared_operation.expression
        if prepared_operation.role === :assignment
            lhs, rhs = getargs(operation, 2)
            target = lhs isa NamedColumn ? name(lhs) : key
            prepared = _brm_prepare_expr(rhs, axes)
            refs = _brm_prepared_references(prepared)
            axes[target] = any(ref -> get(axes, ref, :scalar) in
                                      (:observation, :observation_row), refs) ?
                           :observation : :scalar
            push!(assignments, _BRMPreparedAssignment(
                target, prepared, refs))
            continue
        end
        operation isa ExprColumn{typeof(~)} || continue
        lhs, rhs = getargs(operation, 2)
        response_data_name = _brm_observation_name(lhs)
        if !isnothing(response_data_name)
            # An observation keeps its declaration identity. Joint outcomes
            # have a separate synthetic carrier for their materialized data.
            observation_name = key
            override = get(observation_overrides, observation_name, nothing)
            if !isnothing(override)
                push!(observations, _BRMPreparedObservation(
                    observation_name, lhs, _brm_prepare_expr(override.distribution, axes),
                    override.response, override.modifier, override.weight,
                    override.missing_response))
                continue
            end
            delay = _brm_censored_delay_observation_plan(rhs)
            response = get(context.data, response_data_name, nothing)
            if !isnothing(delay) && response isa AbstractVector
                n = length(response)
                _brm_censored_delay_check(delay, observation_name, response,
                    x -> x isa Real ? x : _brm_materialize_response_bound(
                        x, context.data, n, :bound; prefix="BRM preparation");
                    prefix="BRM preparation")
            end
            rhs = _brm_canonical_censored_delay(rhs)
            prepared = _brm_prepare_expr(rhs, axes)
            weight = isnothing(response) ? nothing :
                _brm_observation_weight_plan(rhs, observation_name, response;
                    prefix="BRM preparation")
            base = isnothing(weight) ? rhs : weight.distribution
            modifier = _brm_response_modifier_plan(base;
                prefix="BRM preparation: response `$observation_name`")
            push!(observations, _BRMPreparedObservation(
                observation_name, lhs, prepared, response, modifier, weight))
            continue
        end
        if prepared_operation.role === :parameter
            continue
        end
        peeled = _peel_lp_lhs(lhs)
        isnothing(peeled) && continue
        target = last(peeled)
        axes[target] = :observation
        push!(predictors, _BRMPreparedPredictor(
            target, rhs, first(peeled),
            get(context.term_priors, target, Dict{Symbol,Dict{Symbol,Any}}()),
            prepared_operation.dependencies))
    end
    _BRMPreparedModel(
        program, Tuple(parameters), Tuple(predictors), Tuple(assignments), Tuple(observations))
end

# Logit-scale likelihood families consume their linear predictor on the
# UNLINKED (linear) scale. A linked predictor's public name is already on the
# inverse-link scale (`logit(p) ~ ...` binds `p = logistic(eta)`), so feeding
# it to one of these families applies the link twice — silently fitting
# `bernoulli_logit(logistic(eta))`, whose expressible probabilities collapse
# to [0.5, 0.731] (snag logit-link-predi-e5d55be7). RK rejects this shape at
# its own seam (`_rk_classify_response`); sbimpl uses this
# backend-neutral validator, calling it with its own prefix right after
# `_brm_prepare_model`. Only DIRECT predictor references are checked: an
# explicit re-link (`Normal(log(Vc), sigma)`, a documented brm-use pattern)
# maps back to the linear scale and keeps working, while nested arithmetic on
# a linked public name stays unchecked.
_brm_logit_scale_positions(::Type{<:BernoulliLogit}, nargs) =
    nargs >= 1 ? (1,) : ()
_brm_logit_scale_positions(::Type{<:BinomialLogit}, nargs) =
    nargs >= 2 ? (2,) : ()
_brm_logit_scale_positions(::Type{<:CategoricalLogit}, nargs) =
    ntuple(identity, nargs)
_brm_logit_scale_positions(_, _) = ()

_brm_logit_family_remedy(::Type{<:BernoulliLogit}, predictor) =
    "Write `Bernoulli($predictor)` to consume the probability, or drop the " *
    "link (`$predictor ~ ...`) so `BernoulliLogit` consumes linear-scale logits"
_brm_logit_family_remedy(::Type{<:BinomialLogit}, predictor) =
    "Write `Binomial(n, $predictor)` to consume the probability, or drop " *
    "the link (`$predictor ~ ...`) so `BinomialLogit` consumes " *
    "linear-scale logits"
_brm_logit_family_remedy(::Type{<:CategoricalLogit}, predictor) =
    "Drop the link (`$predictor ~ ...`) so `$predictor` stays on the linear " *
    "(logit) scale"

function _brm_validate_logit_family_links(prepared; prefix="BRM")
    links = Dict{Symbol,Any}(
        predictor.name => predictor.link for predictor in _brm_statements(prepared.predictors))
    isempty(links) && return nothing
    for observation in _brm_statements(prepared.observations)
        _brm_validate_logit_expr!(
            observation.distribution, observation.name, links, prefix)
    end
    nothing
end

_brm_validate_logit_expr!(_x, _response, _links, _prefix) = nothing
function _brm_validate_logit_expr!(xs::Tuple, response, links, prefix)
    foreach(x -> _brm_validate_logit_expr!(x, response, links, prefix), xs)
    nothing
end
function _brm_validate_logit_expr!(expr::_BRMPreparedExpr, response, links, prefix)
    _brm_validate_logit_expr!(expr.args, response, links, prefix)
    for value in values(expr.kwargs)
        _brm_validate_logit_expr!(value, response, links, prefix)
    end
    callable = expr.callable
    positions = _brm_logit_scale_positions(callable, length(expr.args))
    isempty(positions) && return nothing
    for position in positions
        arg = expr.args[position]
        arg isa _BRMPreparedRef || continue
        link = get(links, arg.name, identity)
        link === identity && continue
        error("$prefix: response `$response` applies `$(nameof(callable))` " *
              "to `$(nameof(link))`-link predictor `$(arg.name)` (double " *
              "link): `$(arg.name)` is on the inverse-`$(nameof(link))` " *
              "scale, not linear-scale logits. " *
              _brm_logit_family_remedy(callable, arg.name) * ".")
    end
    nothing
end

_brm_prepared_nodes(model::_BRMPreparedModel) =
    (model.parameters..., model.predictors..., model.assignments..., model.observations...)

# One dependency closure, including resolved prior claims, serves all lowering
# passes. Data references terminate naturally; no backend reclassifies them.
function _brm_reachable_operations(program::_BRMPreparedProgram, roots)
    byname = Dict(operation.name => operation for operation in program.operations)
    found = Set{Symbol}()
    function visit(key)
        key in found && return
        push!(found, key)
        operation = get(byname, key, nothing)
        isnothing(operation) || foreach(visit, operation.dependencies)
    end
    foreach(visit, roots)
    found
end

function _brm_prepared_references!(out::Set{Symbol}, @nospecialize(x))
    x isa _BRMPreparedRef && (push!(out, x.name); return out)
    x isa _BRMPreparedExpr || return out
    for arg in _brm_operands(x.args)
        _brm_prepared_references!(out, arg)
    end
    for arg in _brm_operands(x.kwargs)
        _brm_prepared_references!(out, arg)
    end
    out
end
function _brm_prepared_references!(out::Set{Symbol}, @nospecialize(values::Tuple))
    for value in _brm_operands(values)
        _brm_prepared_references!(out, value)
    end
    out
end
_brm_prepared_references(@nospecialize(x)) =
    Tuple(sort!(collect(_brm_prepared_references!(Set{Symbol}(), x))))

# The law of a declared parameter with a dotted call as Julia's broadcast of its
# function where the undotted call means something else (`p .* A`, `exp.(q)`).
# Elsewhere the plain node of `*` or `exp` already stands for the dotted call
# (`_brm_is_elementwise_builtin`); a prior's plain nodes are evaluated and
# written undotted. A dotted call that the undotted one equals (`2 .* q`) stays
# plain, so that a fit saved by an earlier BRM still finds its program.
_brm_prior_broadcasts(x) = x
_brm_prior_broadcasts(x::Union{Tuple,AbstractVector{<:ExprColumn}}) = map(_brm_prior_broadcasts, x)
function _brm_prior_broadcasts(x::ExprColumn)
    args, kwargs = map(_brm_prior_broadcasts, getargs(x)), map(_brm_prior_broadcasts, getkwargs(x))
    f = getf(x)
    _brm_is_dotted(x) && isempty(kwargs) && _brm_is_elementwise_builtin(f) &&
        !_brm_undotted_agrees(f, getargs(x)) &&
        return ExprColumn(_BRMBroadcastCall(f, nameof(f)), args...)
    all(splat(===), zip(args, getargs(x))) && all(splat(===), zip(values(kwargs), values(getkwargs(x)))) ?
        x : _brm_respelled(x, args...; kwargs...)
end
# Whether Julia's undotted `f(args...)` is its dotted call for operands of these
# shapes. An operand whose shape stays unknown leaves that open: `false`.
function _brm_undotted_agrees(f, args)
    shapes = map(args) do arg
        shape = _brm_quiet_operand_shape(arg)
        shape isa Tuple ? shape : _brm_quiet_probed_shape(arg)
    end
    all(shape -> shape isa Tuple{Vararg{Int}}, shapes) &&
        _brm_julia_meaning(f, Any[_BRMShapeOnly(shape) for shape in shapes], (;)) in (:scalar, :entrywise)
end

function _brm_prepare_expr(@nospecialize(x), axes::AbstractDict{Symbol,Symbol})
    if x isa NamedColumn
        # Keep a literal open endpoint out of the prepared input list.
        _brm_is_nothing_column(x) && return nothing
        key = name(x)
        fallback = parent(x) isa DataColumn ? _brm_data_reference_axis(parent(parent(x))) :
            parent(x) isa _BRMComponentInput ? _brm_component_input_axis(parent(x)) : :scalar
        axis = get(axes, key, fallback)
        if axis === :observation && parent(x) isa DataColumn &&
           parent(parent(x)) isa AbstractMatrix
            axis = :observation_row
        end
        return _BRMPreparedRef(key, axis)
    elseif x isa ExprColumn
        return _brm_prepare_call_expr(getf(x), x, axes)
    elseif x isa Tuple
        return _brm_map_operands((@nospecialize(value)) -> _brm_prepare_expr(value, axes), x)
    elseif x isa AbstractArray
        elements = Tuple(_brm_prepare_expr(value, axes) for value in x)
        vector = _BRMPreparedExpr(_brm_list_callable(x, elements), elements, (;))
        return ndims(x) == 1 ? vector :
            _BRMPreparedExpr(reshape, (vector, size(x)...), (;))
    end
    x
end

_brm_prepare_expr(x; axes=Dict{Symbol,Symbol}()) = _brm_prepare_expr(x, axes)

# A prepared law holds `Inf` as a reference and `-Inf` as a call on it.
_brm_open_endpoint(value::_BRMPreparedRef, endpoint) = value.name === :Inf && endpoint == Inf
_brm_open_endpoint(value::_BRMPreparedExpr{F}, endpoint) where {F<:Union{typeof(+),typeof(-)}} =
    length(value.args) == 1 && _brm_open_endpoint(only(value.args), value.callable(endpoint))

# Through 0.3.0 RKBRMI wrote a list with an entry computed from a data column as
# `vcat.(a, b)`. For numbers that is the list `[a, b]`, so a fit saved then is
# the same model: the replay writes such lists that way again to compare the
# saved program (`_rk_checked_fitted_state`). For whole vectors it was another
# value, which no current spelling may stand for, so only entries known to be
# numbers are written so.
const _BRM_ROW_LISTS = gensym(:row_lists)
_brm_row_lists() = get(task_local_storage(), _BRM_ROW_LISTS, false)::Bool
function _brm_row_list end
_brm_list_callable(x, elements) = _brm_row_lists() && _brm_has_row_ref(elements) &&
    all(value -> _brm_entry_shape(value) === (), x) ? _brm_row_list : Base.vect

function _brm_prepare_call_expr(@nospecialize(callable), @nospecialize(expression), axes)
    prepare(@nospecialize(value)) = _brm_prepare_expr(value, axes)
    args = _brm_map_operands(prepare, _brm_semantic_args(expression))
    kwargs = _brm_map_operands(prepare, getkwargs(expression))
    _BRMPreparedExpr(callable, args, kwargs)
end

# A data vector used as a mathematical vector argument is one whole value.
# Matrices supply one vector per observation row; parameter references keep
# their resolved shape and expressions retain their explicit construction.
function _brm_prepare_vector_argument(argument, axes)
    if argument isa NamedColumn && parent(argument) isa DataColumn &&
       parent(parent(argument)) isa AbstractVector{<:Real}
        return _BRMPreparedRef(name(argument), :whole)
    end
    _brm_prepare_expr(argument, axes)
end

function _brm_prepare_call_expr(callable::Type{<:Multinomial}, expression, axes)
    raw = getargs(expression)
    args = Tuple(index == 2 ? _brm_prepare_vector_argument(argument, axes) :
                 _brm_prepare_expr(argument, axes) for (index, argument) in enumerate(raw))
    _BRMPreparedExpr(callable, args,
        map(value -> _brm_prepare_expr(value, axes), getkwargs(expression)))
end

# The law says whether its rows share one list of weights, as Julia reads it:
# they do in an undotted law and under `Ref(weights)`, and any other weights are
# one list per row, `vcat.(1 .- w, w)`. The axis of what the weights read
# carries that to the emitter. Which data a weight was computed from says
# nothing: `w = logistic(a + b * sum(x))` is one number.
function _brm_prepare_call_expr(callable::Type{MixtureModel}, expression, axes)
    by_row = _brm_is_dotted(expression) && !_brm_is_shared(expression, 2)
    args = Tuple(index == 2 ?
        _brm_prepare_mixture_weights(_brm_prepare_vector_argument(argument, axes), by_row) :
        _brm_prepare_expr(argument, axes) for (index, argument) in enumerate(getargs(expression)))
    _BRMPreparedExpr(callable, args,
        map(value -> _brm_prepare_expr(value, axes), getkwargs(expression)))
end

_brm_prepare_mixture_weights(weights, by_row::Bool) =
    !by_row ? _brm_map_references(ref -> ref.axis in (:observation, :observation_row) ?
        _BRMPreparedRef(ref.name, :whole) : ref, weights) :
    _brm_has_row_ref(weights) ? weights :
    _brm_map_references(ref -> _BRMPreparedRef(ref.name, :observation), weights)
_brm_map_references(_f, x) = x
_brm_map_references(f, x::_BRMPreparedRef) = f(x)
_brm_map_references(f, x::Tuple) = map(value -> _brm_map_references(f, value), x)
_brm_map_references(f, x::_BRMPreparedExpr) = _BRMPreparedExpr(x.callable,
    _brm_map_references(f, x.args), map(value -> _brm_map_references(f, value), x.kwargs))

function _brm_prepare_call_expr(callable::Type{<:MvNormal}, expression, axes)
    args = Tuple(if index > 1 && argument isa NamedColumn &&
                    parent(argument) isa DataColumn &&
                    parent(parent(argument)) isa AbstractMatrix
                     _BRMPreparedRef(name(argument), :whole)
                 else
                     _brm_prepare_vector_argument(argument, axes)
                 end for (index, argument) in enumerate(getargs(expression)))
    _BRMPreparedExpr(callable, args,
        map(value -> _brm_prepare_expr(value, axes), getkwargs(expression)))
end

# This evaluator is for preparation/replay diagnostics. Executable backends
# lower `_BRMPreparedExpr` to native code and do not call it in density loops.
_brm_eval_prepared_expr(x, _values, _row=nothing) = x
# The name in a field read, `settings.n`.
_brm_eval_prepared_expr(x::QuoteNode, _values, _row=nothing) = x.value
function _brm_eval_prepared_expr(x::_BRMPreparedRef, values, row=nothing)
    value = getproperty(values, x.name)
    x.axis === :observation_row ? view(value, row, :) :
        x.axis === :observation ? value[row] : value
end
function _brm_eval_prepared_expr(x::_BRMPreparedExpr, values, row=nothing)
    args = map(arg -> _brm_eval_prepared_expr(arg, values, row), x.args)
    kwargs = map(arg -> _brm_eval_prepared_expr(arg, values, row), x.kwargs)
    x.callable(args...; kwargs...)
end

struct _BRMPopulationComponent{P<:_BRMPopulationPredictor,
                                  D<:_BRMPopulationDesign,
                                  B<:AbstractVector,R<:Tuple}
    predictor::P
    design::D
    beta_location::B
    beta_scale::B
    random_effects::R
end

struct _BRMPreparedPredictorGeometry{C,P,T,R}
    component::C
    priors::P
    terms::T
    r2d2::R
end
_BRMPreparedPredictorGeometry(component, priors, terms) =
    _BRMPreparedPredictorGeometry(component, priors, terms, nothing)
function Base.getproperty(p::_BRMPreparedPredictorGeometry, field::Symbol)
    field in (:component, :priors, :terms, :r2d2) ? getfield(p, field) :
        getproperty(getfield(p, :component), field)
end

# An mm block's group is a generated name. Each member column spans its
# rows, and _brm_prepare_mm has already checked that their lengths agree.
_brm_group_row_source(plan::_BRMRandomEffectPlan) = plan.group
_brm_group_row_source(plan::_BRMMultiMembershipPlan) = first(plan.groups)

Base.@nospecializeinfer function _brm_prepare_predictor_geometry(
        @nospecialize(brmi::BRMI), context::_BRMBackendContext, predictor::Symbol;
        available_predictors=(predictor,), training=nothing,
        tolerant_default::Bool=false, matched_defaults=nothing,
        population_columns=_brm_design_columns, prior_sources=nothing,
        random_effect_columns=_brm_random_effect_columns,
        prepare_term=_brm_prepare_term,
        fallback_row_source=nothing)
    random_effects = _brm_simple_random_effect_plans(
        brmi, predictor, context; required=true, random_effect_columns)
    op = linear_predictor_op(brmi, predictor)
    lhs, rhs = getargs(op, 2)
    link_lhs_fn, name = _peel_lp_lhs(lhs)
    raw_terms = _brm_additive_terms(rhs)
    structured_terms = if isnothing(training)
        Tuple(term for term in raw_terms if _brm_prepares_term(term))
    else
        Tuple(term for term in raw_terms if term isa ExprColumn &&
            any(old -> old.callable === getf(term), training.terms))
    end
    prepared_terms = if isnothing(training)
        Tuple(prepare_term(term, predictor, context)
              for term in structured_terms)
    else
        length(structured_terms) == length(training.terms) || error(
            "BRM replay: prepared term set changed for `$predictor`")
        Tuple(_brm_replay_term(old, fresh, context)
              for (old, fresh) in zip(training.terms, structured_terms))
    end
    ordinary_terms = Tuple(term for term in raw_terms
                           if !(term in structured_terms))
    row_source = isempty(prepared_terms) ? _brm_declared_row_axis(context, name) : begin
        source = first(prepared_terms).source
        candidate = source isa Tuple ? first(source) : source
        haskey(context.data, candidate) ? candidate :
            get(context.target_obs, name, nothing)
    end
    # Crossed and nested groups can share an axis. Keep the existing source
    # of fitted designs: plain groups take precedence over covariates, while
    # membership supplies rows only if no population term does.
    membership_source = nothing
    if isnothing(row_source) && !isempty(random_effects)
        groups = unique(_brm_group_row_source(plan) for plan in random_effects)
        if all(g -> haskey(context.data, g), groups) &&
                allequal(length(context.data[g]) for g in groups)
            if any(plan -> plan isa _BRMMultiMembershipPlan, random_effects)
                membership_source = first(groups)
            else
                row_source = first(groups)
            end
        end
    end
    design = _brm_population_design(
        name, ordinary_terms, context.data, get(context.target_obs, name, nothing);
        required=true, row_source, membership_source, fallback_row_source, population_columns,
        implicit_intercept=name in _brm_threshold_located_predictors(brmi))
    predictor_plan = _BRMPopulationPredictor(
        name, link_lhs_fn, _brm_lp_emitted_name(name, link_lhs_fn), design)
    priors = _brm_simple_population_effect_overrides(
        brmi, design; prefix="BRM preparation", available_predictors,
        tolerant_default, matched_defaults, prior_sources)
    isnothing(priors) && (priors = Any[nothing for _ in design.columns])
    defaults = zeros(Float64, length(priors)), ones(Float64, length(priors))
    component = _BRMPopulationComponent(
        predictor_plan, design, defaults..., random_effects)
    r2plan = _brm_whole_predictor_r2d2(
        brmi, design, priors; prefix="BRM preparation", available_predictors)
    stored_priors = design.columns isa Tuple ? Tuple(priors) : priors
    _BRMPreparedPredictorGeometry(component, stored_priors, prepared_terms, r2plan)
end
