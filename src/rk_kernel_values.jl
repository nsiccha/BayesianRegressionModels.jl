# Whole-array source graphs for group-local deterministic kernels. Each
# positional input retains its own inner axis; latent inputs are sliced from
# their original predictor, and explicit ragged joins use prepared row indices.
struct _RKPreparedKernelAssignment
    name::Symbol
    params::Vector{Symbol}
    body::Vector{Any}
    collected::Any
    scope::Module
    inputs::Tuple
    globals::Vector{Symbol}
    columns::Dict{Symbol,Any}
    group_values::Any
    observations::Tuple
    # The graph value holding the collected value of each subject, which a
    # per-subject observation reads entry by entry.
    cells::Symbol
    # Responses the cell observes entry by entry, in a `@scan` block or by an
    # indexed statement of its own, as `(; param, source, dotted)`: the plate
    # observes them in place (`y[i][t] ~ …`, `y[i][1] ~ …`). `dotted` marks a
    # response without data whose entries the cell states with `.~`.
    scan_observed::Tuple
    # The raw column whose rows label the cells (a random-effect grouping or a
    # `ragged(x, group => cells)` label column), or `nothing`.
    cell_column::Union{Nothing,Symbol}
    # The cell's other indexed outputs (`conc[i] = …` beside the collected
    # one): cell values the plate also collects, each as a graph value of its
    # own name when that name is free (`_rk_kernel_output_names`).
    outputs::Tuple{Vararg{Symbol}}
end

# The authored cell's lexical namespace is a stable callable authority, not
# per-chain state. Julia deliberately refuses to deepcopy a Module; copy the
# plan's mutable payload while retaining that namespace by identity.
function Base.deepcopy_internal(x::_RKPreparedKernelAssignment, stack::IdDict)
    _RKPreparedKernelAssignment(x.name,
        Base.deepcopy_internal(x.params, stack),
        Base.deepcopy_internal(x.body, stack),
        Base.deepcopy_internal(x.collected, stack),
        x.scope,
        Base.deepcopy_internal(x.inputs, stack),
        Base.deepcopy_internal(x.globals, stack),
        Base.deepcopy_internal(x.columns, stack),
        Base.deepcopy_internal(x.group_values, stack),
        Base.deepcopy_internal(x.observations, stack),
        x.cells,
        Base.deepcopy_internal(x.scan_observed, stack),
        x.cell_column, x.outputs)
end
_rk_kernel_column_name(column::NamedColumn) = name(column)

# One observed array per subject. A multivariate law observes the whole array;
# a scalar law observes its entries independently. `cells` maps each value
# read per subject to the graph value holding
# its per-subject cells; every other value is shared by all subjects.
struct _RKNestedObservation{O}
    observation::O
    cells::Dict{Symbol,Symbol}
    axis::Symbol
    first_axis::Bool
end
_RKNestedObservation(observation, cells, axis) =
    _RKNestedObservation(observation, cells, axis, false)
Base.getproperty(observation::_RKNestedObservation, field::Symbol) =
    field in (:observation, :cells, :axis, :first_axis) ? getfield(observation, field) :
        getproperty(getfield(observation, :observation), field)

# A response a kernel cell's `@scan` observes entry by entry. RKPPL computes
# its densities in the cell (rkppl-use §5 "Observing a carried array"): the
# program conditions on it by name and emits no observation statement for it.
struct _RKScanObservation{Y}
    name::Symbol
    response::Y
end

function _rk_joint_observation(callable)
    type = brm_distribution_type(callable)
    type isa Type && (type <: Distribution{Multivariate} ||
        type <: Distribution{Matrixvariate})
end

_rk_plate_iterator(axis, first_axis) = first_axis ?
    Expr(:call, :axes, axis, 1) : Expr(:call, :eachindex, axis)

_rk_observation_statement(observation, base, taken; joint=false) =
    Expr(:call, joint ? :~ : :.~, observation.name, base)
function _rk_observation_statement(observation::_RKNestedObservation, base, taken;
        joint=false)
    # Every plate reuses the authored loop name `i` unless the cell reads it.
    read = union!(_rk_source_symbols!(Set{Symbol}(), base), values(observation.cells))
    index = :i
    while index in taken || index in read || index === observation.axis
        index = Symbol(index, :_)
    end
    cell = Expr(:call, joint ? :~ : :.~, Expr(:ref, observation.name, index),
        _rk_ast_index_cells(base, observation.cells, index))
    iterator = _rk_plate_iterator(observation.axis, observation.first_axis)
    Expr(:macrocall, Symbol("@plate"), LineNumberNode(0),
        Expr(:for, Expr(:(=), index, iterator), Expr(:block, cell)))
end
_rk_ast_index_cells(value::Symbol, cells, index) =
    haskey(cells, value) ? Expr(:ref, cells[value], index) : value
_rk_ast_index_cells(value::Expr, cells, index) =
    Expr(value.head, (_rk_ast_index_cells(arg, cells, index) for arg in value.args)...)
_rk_ast_index_cells(value, cells, index) = value

# A nested observation reads its own per-subject cells, so the row alignment
# of a flattened response does not apply.
_rk_align_kernel_observation_arguments!(defs, statements, bindings, taken, plan,
    observation::_RKNestedObservation, distribution) = distribution

function _rk_kernel_observation_callee(scope, expression, kernel)
    Meta.isexpr(expression, :call) || error(
        "RK backend: kernel `$kernel` observation needs a constructor call")
    head = first(expression.args)
    (head isa Symbol || head isa GlobalRef || Meta.isexpr(head, :.)) || error(
        "RK backend: kernel `$kernel` observation needs a named constructor")
    _rk_kernel_binding(scope, head)
end

# SLIC's unqualified built-in family tokens need not be exported into the
# caller module. A caller's actual binding still takes precedence.
# The name is read, never evaluated: while a package image is generated, every
# module but the package being precompiled is closed to `eval`, and a model
# may be defined in one of its dependencies.
function _rk_kernel_binding(scope, head)
    value = _sb_cell_binding(scope, head)
    value isa _BRMCellODE && return value
    name = value isa Function ? nameof(value) : head
    if name isa Symbol && (name in (:ode_adams, :ode_adams_tol, :ode_ckrk, :ode_ckrk_tol) ||
            startswith(string(name), "pmx_solve_"))
        token = _brm_stan_token(name)
        if value === nothing || (token !== nothing && value === token)
            throw(ArgumentError("RKBRMI: `$name` is a Stan-only solver. Use SBBRMI for this cell."))
        end
    end
    if head isa Symbol && !isdefined(scope, head)
        token = _brm_stan_token(head)
        token === nothing || return token
    end
    value === nothing && error("RK backend: `$head` names nothing in module `$scope`")
    value
end

# `y ~ HiddenMarkov(initial, transition, emissions)` in a cell observes
# `_BRMHiddenMarkovLaw{…}(initial, transition, arguments...)` (hidden_markov.jl);
# `nothing` for any other law.
function _rk_kernel_hidden_markov(scope, law, kernel)
    Meta.isexpr(law, :call) || return nothing
    _rk_kernel_observation_callee(scope, law, kernel) === HiddenMarkov || return nothing
    spec = _brm_hmm_call(law, head -> _rk_kernel_binding(scope, head);
        context="RK backend: kernel `$kernel`")
    (; law=_brm_hmm_law(spec.emission, spec.log_weights),
       values=(spec.initial, spec.transition,
           Iterators.flatten(spec.emission.arguments)...))
end

# In-cell distribution combinators take a family token as their first
# positional (`weighted(normal, w, mu, sigma)`), never a data argument.
_rk_kernel_weighted(callable) = callable === weighted || _brm_stan_family(callable) === :weighted
_rk_kernel_bounded(callable) = _rk_kernel_bounded_kind(callable) !== nothing
function _rk_kernel_bounded_kind(callable)
    stan = _brm_stan_family(callable)
    callable == censored || stan === :censored ? :censored :
    callable == truncated || stan === :truncated ? :truncated :
    callable == interval_censored || stan === :interval_censored ? :interval_censored :
    callable === coarsened ? :coarsened :
    nothing
end

function _rk_kernel_observation_family(scope, expression, kernel)
    callable = _rk_kernel_observation_callee(scope, expression, kernel)
    _rk_kernel_weighted(callable) && error(
        "RK backend: kernel `$kernel` observation nests `weighted` in its family; " *
        "write one `weighted(family, weight, args...)`")
    _rk_kernel_bounded(callable) && error(
        "RK backend: kernel `$kernel` in-cell `$(nameof(callable))(family, ...)` " *
        "needs a scalar base family with `lower=`/`upper=` bounds; " *
        "nested response wrappers are not supported")
    _brm_stan_family(callable) === :normal && return Normal
    callable
end

# A cell writes the same bounded scalar law as a formula response — censored,
# truncated or interval-censored — but its bounds may read cell locals and
# grouped inputs. Keep those expressions beside the constructor arguments so
# the authored plate computes them on its axis.
function _rk_kernel_observation_law(scope, expression, kernel)
    callable = _rk_kernel_observation_callee(scope, expression, kernel)
    kind = _rk_kernel_bounded_kind(callable)
    kind === nothing && return expression, nothing
    expression = _brm_cell_bound_arguments(callable, expression)
    kind === :coarsened && return _rk_kernel_coarsened_law(scope, expression, kernel)
    args = expression.args[2:end]
    parameters = filter(arg -> Meta.isexpr(arg, :parameters), args)
    length(parameters) <= 1 || error(
        "RK backend: kernel `$kernel` `$kind` has repeated keyword groups")
    bounds = Dict{Symbol,Any}()
    for keyword in (isempty(parameters) ? () : only(parameters).args)
        Meta.isexpr(keyword, :kw) && first(keyword.args) in (:lower, :upper) || error(
            "RK backend: kernel `$kernel` `$kind` accepts only `lower` and `upper` bounds")
        haskey(bounds, first(keyword.args)) && error(
            "RK backend: kernel `$kernel` `$kind` repeats `$(first(keyword.args))`")
        bounds[first(keyword.args)] = last(keyword.args)
    end
    positional = filter(arg -> !Meta.isexpr(arg, :parameters), args)
    isempty(positional) && error(
        "RK backend: kernel `$kernel` `$kind` needs a scalar family")
    family = first(positional)
    base = if Meta.isexpr(family, :call) && length(positional) == 1
        family
    elseif (family isa Symbol || family isa GlobalRef || Meta.isexpr(family, :.)) &&
            length(positional) > 1
        Expr(:call, positional...)
    else
        error("RK backend: kernel `$kernel` `$kind` needs a family call or token")
    end
    # The ordinary observation emitter selects the family's RK implementation
    # and its CDF/CCDF. Censoring does not need a second family catalogue here;
    # only a joint event cannot be bounded entry by entry. `family_by` keeps
    # selecting and bounding the law of each row (rk_family_by.jl).
    family = _rk_kernel_observation_family(scope, base, kernel)
    _rk_joint_observation(family) && error(
        "RK backend: kernel `$kernel` in-cell `$kind` needs a scalar CDF/CCDF; " *
        "`$(first(base.args))` has joint value shape")
    lower = get(bounds, :lower, nothing)
    upper = get(bounds, :upper, nothing)
    lower === :nothing && (lower = nothing)
    upper === :nothing && (upper = nothing)
    lower === nothing && upper === nothing && error(
        "RK backend: kernel `$kernel` `$kind` needs a non-nothing bound")
    # The observed value is an interval's lower endpoint.
    kind === :interval_censored && (lower === nothing && upper !== nothing || error(
        "RK backend: kernel `$kernel` `interval_censored` takes `upper=` only; the " *
        "observed value is the interval's lower endpoint"))
    kind === :interval_censored ||
        _brm_refuse_empty_bounds(lower, upper, "RK backend: kernel `$kernel` `$kind`")
    base, (; kind, lower, upper)
end

# `y_min[rows[e]] ~ coarsened(Ordinal(structure, link, eta, thresholds[, d]);
# upper = y_max[rows[e]])` in a cell (snag ordinal-explicit-149b4a5f): the
# in-cell explicit-threshold `Ordinal` (`_rk_kernel_ordinal_values`) observed
# through RKPPL's `interval_censored` event `(lower, upper]`. Both columns hold
# category codes 1:(length(thresholds) + 1), as the in-cell `Ordinal`'s
# response does; the response binds as its code minus one
# (`_rk_coarsened_cell_below`), and `upper` is a cell value like any bound.
function _rk_kernel_coarsened_law(scope, expression, kernel)
    usage = "write `coarsened(Ordinal(structure, link, eta, thresholds[, " *
        "discrimination]); upper = y_max[...])`"
    keyword(arg) = Meta.isexpr(arg, (:parameters, :kw))
    args = expression.args[2:end]
    keywords = Any[k for arg in filter(keyword, args)
        for k in (Meta.isexpr(arg, :parameters) ? arg.args : (arg,))]
    positional = filter(!keyword, args)
    length(positional) == 1 && length(keywords) == 1 &&
        Meta.isexpr(only(keywords), :kw, 2) && first(only(keywords).args) === :upper ||
        error("RK backend: kernel `$kernel` in-cell `coarsened` takes one " *
              "`Ordinal(...)` base and exactly the `upper` keyword; $usage")
    base = only(positional)
    Meta.isexpr(base, :call) &&
        _rk_kernel_observation_callee(scope, base, kernel) === Ordinal || error(
        "RK backend: kernel `$kernel` in-cell `coarsened` observes an `Ordinal(...)` " *
        "base, got `$base`; $usage")
    base, (; kind=:coarsened, lower=nothing, upper=last(only(keywords).args))
end

# The response of in-cell coarsened evidence as RKPPL's open lower end: each
# category code minus one, per cell.
_rk_coarsened_cell_below(response::_BRMAbsentResponse) = response
_rk_coarsened_cell_below(response::AbstractVector{<:AbstractVector}) =
    [_rk_coarsened_cell_below(cell) for cell in response]
_rk_coarsened_cell_below(response::AbstractVector) = response .- 1

# SLIC's observation weighting `weighted(family, weight, args...)` is a power
# likelihood: each row's `family(args...)` log density is scaled by its
# weight. StanBlocks' call form `weighted(family(args...), weight, extra...)`
# splices the family call's arguments after the remaining positionals, so it
# names the same observation as `weighted(family, weight, extra..., args...)`.
# A bounded combinator as the family weights that combinator's law, and its
# bounds stay its own: on the family call in `weighted(censored(Normal(m, s);
# lower=l), w)`, on `weighted` in the token form `weighted(censored, w, normal,
# m, s; lower=l)`. `_rk_kernel_observation_law` then reads the bounded law.
function _rk_kernel_observation_weight(scope, expression, kernel)
    _rk_kernel_weighted(_rk_kernel_observation_callee(scope, expression, kernel)) ||
        return expression, nothing
    keyword(arg) = Meta.isexpr(arg, (:parameters, :kw))
    positional(args) = any(keyword, args) && error(
        "RK backend: kernel `$kernel` `weighted(family, weight, args...)` " *
        "takes positional arguments only")
    args = expression.args[2:end]
    keywords = filter(keyword, args)
    values = filter(!keyword, args)
    length(values) >= 2 || error(
        "RK backend: kernel `$kernel` observation needs `weighted(family, weight, args...)`")
    family, weight, rest = values[1], values[2], values[3:end]
    call = Meta.isexpr(family, :call)
    if _rk_kernel_bounded(_rk_kernel_binding(scope, call ? first(family.args) : family))
        call || return Expr(:call, family, _rk_kernel_keyword_group(keywords)..., rest...), weight
        isempty(rest) && isempty(keywords) || error(
            "RK backend: kernel `$kernel` `weighted($(first(family.args))(...), weight)` " *
            "takes no further arguments; bounds belong on `$(first(family.args))`")
        return family, weight
    end
    positional(keywords)
    call || return Expr(:call, family, rest...), weight
    positional(family.args[2:end])
    Expr(:call, first(family.args), rest..., family.args[2:end]...), weight
end

# One `;` keyword group from call keywords written after `;` or after a comma.
_rk_kernel_keyword_group(keywords) = isempty(keywords) ? () :
    (Expr(:parameters, (arg for keyword in keywords
        for arg in (Meta.isexpr(keyword, :parameters) ? keyword.args : (keyword,)))...),)

function _rk_kernel_observation_distribution(observation, names=observation.argument_names)
    arguments = map(name -> _BRMPreparedRef(name, :whole), names)
    # The original Stan scalar family is emitted through RKPPL's exact
    # StudentT(nu, location, scale) spelling, retaining its argument order.
    # Julia's `LocationScale(location, scale, TDist(nu))` keeps its own order
    # (`_rk_kernel_student_t_values`) and reaches the same law.
    student_t = _brm_stan_family(observation.callable) === :student_t
    if student_t || observation.callable === LocationScale
        length(arguments) == 3 || error("RK backend: student_t needs nu, location and scale")
        nu, location, scale = student_t ? arguments :
            (arguments[3], arguments[1], arguments[2])
        return _BRMPreparedExpr(LocationScale,
            (location, scale, _BRMPreparedExpr(TDist, (nu,), (;))), (;))
    end
    shape = get(observation, :family_by, nothing)
    shape === nothing || return _rk_kernel_family_by_distribution(shape, arguments)
    # A cell's `Ordinal` is the explicit-threshold record a formula response
    # prepares (`_brm_prepare_explicit_ordinal`): its tags, then the eta and
    # thresholds the cell computes, and its discrimination.
    tags = get(observation, :ordinal, nothing)
    if tags !== nothing
        eta, thresholds, discrimination = arguments
        return _BRMPreparedExpr(Ordinal, (tags..., eta, thresholds), (; discrimination))
    end
    _BRMPreparedExpr(observation.callable, arguments, (;))
end

# `Ordinal(structure, link, eta, thresholds[, discrimination])` in a cell, as
# the cell values it reads: the eta, the thresholds and the discrimination (the
# fifth argument or `discrimination=`, one by default). The structure and link
# are the law's tags, resolved by the callable the cell's module binds, exactly
# as `TDist` is the law of an in-cell `LocationScale`.
function _rk_kernel_ordinal_values(scope, values, kernel)
    usage = "write `Ordinal(Cumulative() | StoppingRatio(), LogitLink() | " *
        "ProbitLink() | CloglogLink(), eta, thresholds[, discrimination])`"
    keyword(v) = Meta.isexpr(v, :parameters) || Meta.isexpr(v, :kw)
    positional = filter(!keyword, collect(values))
    keywords = Pair{Symbol,Any}[]
    for v in filter(keyword, collect(values))
        for k in (Meta.isexpr(v, :parameters) ? v.args : (v,))
            Meta.isexpr(k, :kw, 2) && k.args[1] === :discrimination || error(
                "RK backend: kernel `$kernel` in-cell `Ordinal` takes only the " *
                "`discrimination` keyword, got `$k`")
            push!(keywords, :discrimination => k.args[2])
        end
    end
    length(positional) in (4, 5) || error(
        "RK backend: kernel `$kernel` in-cell `Ordinal` observation takes its " *
        "thresholds explicitly (the cell has no fitted level table to allocate them " *
        "from); $usage")
    length(positional) + length(keywords) <= 5 || error(
        "RK backend: kernel `$kernel` in-cell `Ordinal` got its discrimination twice, " *
        "as the fifth argument and as `discrimination=`")
    tag(arg, expected) = begin
        bound = Meta.isexpr(arg, :call) && length(arg.args) == 1 ?
            _rk_kernel_binding(scope, first(arg.args)) : nothing
        bound isa Type && bound <: expected || error(
            "RK backend: kernel `$kernel` in-cell `Ordinal` needs a `$expected` tag " *
            "call, got `$arg`; $usage")
        _brm_ordinal_tag(bound, expected; prefix="RK backend")
    end
    discrimination = length(positional) == 5 ? positional[5] :
        isempty(keywords) ? 1.0 : last(only(keywords))
    (; values=(positional[3], _brm_cell_thresholds(scope, positional[4]), discrimination),
       tags=(tag(positional[1], OrdinalStructure), tag(positional[2], OrdinalLink)))
end

# Julia's Student-t observation, `LocationScale(location, scale, TDist(nu))`, as
# the three values a cell computes: the location, the scale and the degrees of
# freedom, each a scalar or one per entry. The `TDist` is the law, not a value
# of the cell, exactly as the top-level response lowers it
# (`_rk_ast_value_distribution`), so the cell never stores a distribution.
function _rk_kernel_student_t_values(scope, values, kernel)
    spelled = "write `LocationScale(location, scale, TDist(nu))`"
    length(values) == 3 || error("RK backend: kernel `$kernel` in-cell `LocationScale` " *
        "needs a location, a scale and a base law; $spelled")
    location, scale, base = values
    base = _brm_cell_base_call(base)
    Meta.isexpr(base, :call) && length(base.args) == 2 &&
        !Meta.isexpr(base.args[2], :parameters) &&
        _rk_kernel_binding(scope, first(base.args)) === TDist || error(
        "RK backend: kernel `$kernel` in-cell `LocationScale` observes Student-t only, " *
        "as a top-level response does: its base law `$base` must be `TDist(nu)`; $spelled")
    (location, scale, base.args[2])
end

function _rk_kernel_observation_modifier(observation, distribution, bound_names)
    observation.modifier === nothing && return nothing
    function bound(label)
        index = findfirst(entry -> entry.label === label, observation.bounds)
        index === nothing ? nothing : _BRMPreparedRef(bound_names[index], :whole)
    end
    _BRMResponseModifierPlan(observation.modifier.kind, distribution,
        bound(:lower), bound(:upper))
end

_rk_kernel_coarsened(observation) = observation.modifier !== nothing &&
    observation.modifier.kind === :coarsened

# A bounded in-cell observation is checked against its data when the model is
# built, as a formula response is: every entry of the response within its
# bounds, and an interval's lower endpoint below its upper one. A bound the
# cell computes from parameters is the law's own business at evaluation.
_rk_validate_cell_bounds(kernel, observation, ::_BRMAbsentResponse, data) = nothing
function _rk_validate_cell_bounds(kernel, observation, response, data)
    observation.modifier === nothing && return
    response isa AbstractVector{<:AbstractVector} || return
    values = Dict{Symbol,Any}()
    function bound(label)
        index = findfirst(entry -> entry.label === label, observation.bounds)
        index === nothing && return nothing
        expression = observation.bounds[index].expression
        expression isa Real && return expression
        expression isa Symbol || return missing
        slice = _rk_kernel_value_slice(kernel, expression)
        if isempty(slice.inputs) && isempty(slice.body)
            value = get(data, expression, nothing)
            return value isa Real ? value : missing
        end
        isempty(slice.body) && length(slice.inputs) == 1 || return missing
        input = only(slice.inputs)
        flat = get(kernel.columns, input.source, nothing)
        flat === nothing && return missing
        cells = input.kind === :gather ? _brm_gather_cells(flat, kernel.columns[input.rows]) : flat
        cells isa AbstractVector{<:AbstractVector} &&
            length.(cells) == length.(response) || return missing
        key = Symbol(:bound_, label)
        values[key] = brm_flatten_cells(cells)
        NamedColumn(key, DataColumn(values[key]))
    end
    lower, upper = bound(:lower), bound(:upper)
    (lower === missing || upper === missing) && return
    if observation.modifier.kind === :coarsened
        # Both ends are category codes; each row's upper code must not be
        # below its lower one (`_brm_coarsened_explicit_codes`).
        lo = brm_flatten_cells(response)
        hi = upper isa Real ? fill(upper, length(lo)) : parent(parent(upper))
        _brm_coarsened_explicit_codes(observation.source, lo, hi,
            only(entry.expression for entry in observation.bounds); prefix="RK backend")
        return
    end
    spec = _BRMResponseModifierPlan(observation.modifier.kind, nothing, lower, upper)
    validate = spec.kind === :interval_censored ? _brm_materialize_interval_response :
        _brm_materialize_bounded_response
    validate(spec, observation.source, brm_flatten_cells(response), values;
        prefix="RK backend")
    nothing
end

# How the graph computes a ragged join's row partition from its bound raw
# columns (`brm_ragged_rows`), or `nothing` when no column labels the cells
# (a `groups(g)` plate): the partition is then a planned input. The axis
# columns checked against `group` are an LP's data columns, each once however
# often the LP reads it, or the joined column itself unless it is a response,
# which a design may omit. `observed` marks a response, whose design check
# refuses an entry in no cell.
function _rk_kernel_partition_source!(columns, value, group, cell_column, order,
        is_lp::Bool, observed::Bool)
    cell_column === nothing && return nothing
    raw(column) = parent(parent(column))
    axes = is_lp && parent(value) isa ExprColumn ? _brm_kernel_lp_data_columns(value) :
        observed || !(parent(value) isa DataColumn) ? Tuple{Symbol,Any}[] :
        Tuple{Symbol,Any}[(name(value), raw(value))]
    order_name = order === nothing ? nothing : name(order)
    for (column, values) in ((name(group), raw(group)), (name(cell_column), raw(cell_column)),
            (order === nothing ? () : ((order_name, raw(order)),))..., axes...)
        get!(columns, column, values)
    end
    (; x=name(value), group=name(group), cell=name(cell_column), order=order_name,
        axes=unique(Symbol[first(axis) for axis in axes]), observed)
end

# Each data input's subject count; an absent replay response has none.
_rk_push_outer_length!(lengths, values) = push!(lengths, length(values))
_rk_push_outer_length!(lengths, ::_BRMAbsentResponse) = lengths

# Whether a cell's positional argument is a response with no data: an unbound
# name, or a `ragged` join of one. A name another cell writes is that cell's
# output instead.
_rk_kernel_omitted_response(argument, output_reads) = argument isa NamedColumn &&
    parent(argument) isa MissingColumn && !(_rk_kernel_column_name(argument) in output_reads)
_rk_kernel_omitted_response(argument::ExprColumn, output_reads) = getf(argument) === ragged &&
    _rk_kernel_omitted_response(first(getargs(argument)), output_reads)

Base.@nospecializeinfer function _rk_prepare_kernel_value(@nospecialize(brmi::BRMI), program, name, rhs)
    parts = _sb_kernel_lambda_parts(first(getargs(rhs)))
    parts === nothing && error("RK backend: kernel `$name` requires an inline cell body")
    params, raw_body = parts
    # A simplex latent whose concentration the model samples takes the stick
    # frame (cell_total_coordinates.jl).
    raw_body = _brm_mark_stick_cell_latents(raw_body, _brm_stick_cell_latents(brmi, rhs))
    # A cell ending in `nothing` has no collected value (`collected === nothing`).
    resultless = _brm_cell_has_no_result(raw_body)
    resultless && (raw_body = _brm_cell_without_result(raw_body))
    arguments = getargs(rhs)[2:end]
    length(params) == length(arguments) || error(
        "RK backend: kernel `$name` cell and positional argument counts disagree")
    isempty(getkwargs(rhs)) || error("RK backend: kernel `$name` has unsupported control keywords")
    scope = _brm_inline_scope(first(getargs(rhs)))
    output_reads = _brm_kernel_output_reads(brmi)
    first_axis = _brm_kernel_first_axis(first(getargs(rhs)), arguments)
    direct_lps = [argument for (i, argument) in enumerate(arguments)
        if !(first_axis && i == 1) && argument isa NamedColumn &&
            parent(argument) isa ExprColumn{typeof(~)} && !_brm_kernel_value_input(argument)]
    # Assignments, components and producer plates own their result axes;
    # walking their shared inputs as formula columns invents a row count.
    value_inputs = first_axis || any(_brm_kernel_value_input, arguments)
    ragged_cols = [argument for argument in arguments
        if argument isa ExprColumn && getf(argument) === ragged]
    buckets = _sb_kernel_lp_buckets(direct_lps; ragged_cols)
    groups = [bucket for bucket in buckets if bucket !== nothing]
    # The column whose rows label the plate's cells, when one does: ragged
    # joins then compute their row partitions in the graph from it.
    cell_column = nothing
    group_values = if isempty(groups)
        # Without a subject predictor, `ragged(x, group => cells)` inputs label
        # the cells by their explicit cell label column (district totals over
        # facility predictors are the shape), and a `groups(g)` plate by the
        # labels of `g`.
        if isempty(ragged_cols)
            nothing
        else
            cells = _brm_kernel_plate_cells(ragged_cols; prefix="RK backend")
            cells.distinct || (cell_column = cells.column)
            cells.values
        end
    else
        length(unique(group.key for group in groups)) == 1 || error(
            "RK backend: kernel `$name` predictor inputs disagree on subject grouping")
        column = first(groups).column
        cell_column = column
        _brm_kernel_check_cell_labels(ragged_cols, _rk_kernel_column_name(column); prefix="RK backend")
        _brm_kernel_subject_values(parent(parent(column)), _rk_kernel_column_name(column); prefix="RK backend")
    end
    columns = Dict{Symbol,Any}()
    inputs = Any[]
    outer_lengths = Int[]
    observed = _rk_kernel_observed_columns(brmi, params, arguments, raw_body)
    scanned = _rk_scan_observed_params(raw_body, params)
    scan_observed = Any[]
    # Neither the original omission nor the conditioned replay target has
    # an entry to inspect. Both need the dots from the authored statements.
    dotted(param, column) = columns[column] isa _BRMAbsentResponse &&
        param in _brm_cell_dotted_params(first(getargs(rhs)))
    for (i, argument) in enumerate(arguments)
        if first_axis && i == 1
            source = _rk_kernel_column_name(argument)
            column = nothing
            if parent(argument) isa DataColumn
                column = source
                columns[source] = parent(parent(argument))
                push!(outer_lengths, size(columns[source], 1))
            end
            push!(inputs, (; source, kind=:first_axis, rows=nothing, column))
        elseif argument isa ExprColumn && getf(argument) === ragged
            value, group = _brm_kernel_ragged_args(argument; prefix="RK backend")
            value isa NamedColumn || error("RK backend: ragged input must name a column or predictor")
            if _rk_kernel_omitted_response(argument, keys(output_reads)) &&
                    (params[i] in scanned || _sb_cell_param_observed(raw_body, params[i]))
                # A long-format response with no data, as the unbound input below.
                push!(inputs, (; source=_rk_kernel_column_name(value), kind=:omitted,
                    rows=nothing, column=nothing))
                continue
            end
            (; into, order, matrix_rows) = _brm_kernel_ragged_options(argument; prefix="RK backend")
            # Coverage and raw-response ports belong to this cell's
            # observations. Reading a completion or a response observed
            # elsewhere must instead read its value, without observing it again.
            cell_observed = _sb_cell_param_observed(raw_body, params[i])
            partition = _brm_kernel_ragged_rows(value, group, group_values;
                prefix="RK backend", order,
                observed=cell_observed, output_reads=keys(output_reads))
            if params[i] in scanned && parent(value) isa DataColumn
                # A response a scan observes is bound one series per subject
                # and read in place, as RKPPL observes it.
                column = _rk_kernel_scan_response(name, value, observed)
                columns[column] = _brm_gather_cells(parent(parent(value)), partition.rows)
                push!(inputs, (; source=column, kind=:element, rows=nothing, column))
                # Its series' rows on the `group` axis attribute each cell's
                # density to the subject owning them (`brm_nlme_view`).
                push!(scan_observed, (; param=params[i], source=column,
                    dotted=dotted(params[i], column),
                    rows=partition.rows, group=_rk_kernel_column_name(group)))
                continue
            end
            rows = Symbol(name, :_rows_, i)
            columns[rows] = partition.rows
            column = _rk_kernel_column_name(value)
            source = !isnothing(into) ? Symbol(name, :_index_, column) :
                cell_observed && column in observed ? Symbol(name, :_input_, column) : column
            if !isnothing(into)
                # Rebased positions under their own port: the raw row numbers
                # stay available to any other reader of the column.
                columns[source] = _brm_kernel_ragged_index_values(
                    value, group, into; prefix="RK backend")
            elseif parent(value) isa DataColumn
                columns[source] = parent(parent(value))
            end
            push!(inputs, (; source, kind=:gather, rows, column=nothing, matrix_rows,
                group=_rk_kernel_column_name(group),
                partition=_rk_kernel_partition_source!(columns, value, group,
                    cell_column, order, partition.is_lp, cell_observed)))
        elseif argument isa NamedColumn && parent(argument) isa DataColumn
            # A data input is read through its own column. Only a response,
            # whose column is flattened for the likelihood under its own name,
            # keeps its original nested values in a separate port; that port
            # is also the response's raw source (`_rk_kernel_input_port`).
            column = _rk_kernel_column_name(argument)
            scan = params[i] in scanned
            source = scan ? _rk_kernel_scan_response(name, argument, observed) :
                column in observed ? Symbol(name, :_input_, column) : column
            values = parent(parent(argument))
            values isa AbstractVector || error("RK backend: kernel input `$source` must be an array")
            columns[source] = values
            _rk_push_outer_length!(outer_lengths, values)
            push!(inputs, (; source, kind=:element, rows=nothing, column))
            scan && push!(scan_observed,
                (; param=params[i], source, dotted=dotted(params[i], source)))
        elseif argument isa NamedColumn && (parent(argument) isa Union{ExprColumn,_BRMComponentInput} ||
                parent(argument) isa MissingColumn && haskey(output_reads, _rk_kernel_column_name(argument)))
            # A predictor or another cell's output, collected or not, is read
            # through the graph value of its name.
            push!(inputs, (; source=_rk_kernel_column_name(argument), kind=:element,
                rows=nothing, column=nothing))
        elseif argument isa NamedColumn && parent(argument) isa MissingColumn &&
                (params[i] in scanned || any(statement -> Meta.isexpr(statement, :call) &&
                    length(statement.args) == 3 && first(statement.args) === :~ &&
                    statement.args[2] === params[i], raw_body))
            # An unbound in-cell response is generated by Stan, but contributes
            # no RK likelihood. Keep its formal position so slices of the
            # deterministic cell can omit it without shifting later inputs.
            push!(inputs, (; source=_rk_kernel_column_name(argument), kind=:omitted,
                rows=nothing, column=nothing))
        else
            error("RK backend: kernel `$name` input must be a data column, predictor or ragged join")
        end
    end
    # The cell's subject plate iterates these inputs in lockstep. Without a
    # random-effect LP or a pre-grouped data input, the per-subject columns the
    # LPs read supply the count.
    group_values === nothing && isempty(outer_lengths) && foreach(
        lp -> append!(outer_lengths, last.(_brm_kernel_lp_data_lengths(lp))), direct_lps)
    nsubjects = group_values === nothing ?
        (isempty(outer_lengths) ? (value_inputs ? nothing :
            error("RK backend: kernel `$name` needs a subject input")) : first(outer_lengths)) :
        length(group_values)
    all(==(nsubjects), outer_lengths) || error(
        "RK backend: kernel `$name` positional inputs disagree on subject count")
    # The plate may loop over the port of a response this design omits.
    for input in inputs
        port = input.kind === :element ? get(columns, input.source, nothing) : nothing
        port isa _BRMAbsentResponse && (columns[input.source] = _brm_with_cells(port, nsubjects))
    end
    for (lp, bucket) in zip(direct_lps, buckets)
        bucket === nothing && _brm_kernel_check_subject_frame_lp(
            lp, nsubjects; prefix="RK backend")
    end
    # A `gmrf` cell formula becomes its field marker (rk_gmrf.jl).
    raw_body = _rk_kernel_cell_formulas(brmi, program, name, scope, raw_body, params,
        inputs, columns, group_values)
    body = Any[]
    observations = Any[]
    # Keep the inputs of every observation, including omitted responses.
    observed = Any[]
    collected = nothing
    for statement in raw_body
        statement isa LineNumberNode && continue
        if Meta.isexpr(statement, :call) && length(statement.args) == 3 &&
                first(statement.args) === :~
            lhs, distribution = statement.args[2:end]
            index = findfirst(==(lhs), params)
            if index === nothing
                # An entry of a cell input observed outside a `@scan`
                # (`y[1] ~ …`) is an observation, not a cell latent: RKPPL
                # observes it in the cell, the response in place
                # (rkppl-use §13 "Some entries").
                if Meta.isexpr(lhs, :ref) && first(lhs.args) in scanned
                    push!(body, statement)
                    continue
                end
                if _brm_component_cell_head(distribution, scope) !== nothing
                    lhs isa Symbol || error("RK backend: a component cell binding needs a local name")
                    reserved = union!(Set{Symbol}(keys(columns)), keys(program.context.data),
                        (op.name for op in program.operations))
                    captures = _rk_cell_scalar_captures(brmi, first(getargs(rhs)))
                    prepared = _rk_prepare_cell_component!(lhs, distribution, scope, name,
                        params, inputs, columns, reserved, captures)
                    push!(body, Expr(:(=), lhs, Expr(:call, _rk_cell_component, distribution, prepared)))
                    continue
                end
                push!(body, _rk_kernel_cell_latent(scope, lhs, distribution, name,
                    raw_body, program))
                continue
            end
            argument = arguments[index]
            _rk_kernel_omitted_response(argument, keys(output_reads)) && continue
            # The emitter calls the AR(1) submodel in the cell, which observes
            # the response in place (`scan_observed`).
            _is_brm_ar1_normal(statement) && (push!(body, statement); continue)
            source = argument isa NamedColumn ? _rk_kernel_column_name(argument) :
                (argument isa ExprColumn && getf(argument) === ragged ?
                    _rk_kernel_column_name(first(getargs(argument))) : nothing)
            source === nothing && error("RK backend: kernel `$name` observed cell needs a named response")
            if _rk_kernel_weighted(_rk_kernel_observation_callee(scope, distribution, name))
                # A weight may call a cell-local helper that `scope` does not bind.
                binding(head) = head isa Symbol && !isdefined(scope, head) &&
                    _brm_stan_token(head) === nothing ? nothing : _rk_kernel_binding(scope, head)
                distribution = _brm_cell_typed_weight(binding,
                    distribution, "RK backend: kernel `$name`";
                    normal=c -> c === Normal || _brm_stan_family(c) === :normal)
            end
            distribution, weight = _rk_kernel_observation_weight(scope, distribution, name)
            distribution, modifier = _rk_kernel_observation_law(scope, distribution, name)
            # A hidden Markov sequence observes its internal law, whose
            # arguments are the weights and the emission arguments.
            hidden = _rk_kernel_hidden_markov(scope, distribution, name)
            callable = hidden === nothing ?
                _rk_kernel_observation_family(scope, distribution, name) : hidden.law
            values = hidden === nothing ? Tuple(distribution.args[2:end]) : hidden.values
            # An `Ordinal`'s structure and link are tags, not cell values.
            ordinal = callable === Ordinal ?
                _rk_kernel_ordinal_values(scope, values, name) : nothing
            ordinal === nothing || (values = ordinal.values)
            # A `family_by`'s laws are its shape; their arguments are cell values.
            selected = callable === family_by ?
                _rk_kernel_family_by_values(scope, values, name) : nothing
            selected === nothing || (values = selected.values)
            any(value -> Meta.isexpr(value, :parameters), values) && error(
                "RK backend: kernel `$name` observation constructor keywords need explicit argument lowering")
            callable === LocationScale &&
                (values = _rk_kernel_student_t_values(scope, values, name))
            argument_names = Tuple(Symbol(name, :_argument_, source, :_, i)
                for i in eachindex(values))
            weight_name = weight === nothing ? nothing : Symbol(name, :_weight_, source)
            bounds = modifier === nothing ? () : Tuple((;
                name=Symbol(name, :_, label, :_, source), expression=bound, label)
                for (label, bound) in pairs(modifier) if label !== :kind && bound !== nothing)
            # A response holding one array per subject is observed per subject
            # (RKPPL nested plates).
            input = inputs[index]
            input.kind === :element && haskey(columns, input.source) &&
                (columns[input.source] = _rk_cell_response_values(columns[input.source], callable))
            nested = input.kind === :gather || (input.kind === :element &&
                get(columns, input.source, nothing) isa AbstractVector{<:AbstractArray})
            push!(observations, (; source, param=lhs, callable,
                arguments=values, argument_names, weight, weight_name, nested,
                modifier, bounds, input,
                ordinal=ordinal === nothing ? nothing : ordinal.tags,
                family_by=selected === nothing ? nothing : selected.shape))
            push!(observed, statement)
            continue
        end
        push!(body, statement)
        resultless && continue
        collected = Meta.isexpr(statement, :(=)) ? first(statement.args) :
            Meta.isexpr(statement, :return) ? only(statement.args) : statement
    end
    resultless || collected !== nothing || error("RK backend: kernel `$name` has no collected value")
    # The final value expression is returned once. An assignment stays in the
    # body and returns its newly bound name.
    !resultless && !isempty(body) && !Meta.isexpr(last(body), :(=)) && pop!(body)
    locals = Set{Symbol}(params)
    for statement in body
        _rk_source_outputs!(locals, statement)
    end
    # Collect the outer names the body and its observations read.
    referenced = Set{Symbol}()
    foreach(statement -> _brm_cell_value_refs!(referenced, statement), [body; observed])
    collected === nothing || _brm_cell_value_refs!(referenced, collected)
    available = union(Set(keys(program.context.data)), Set(op.name for op in program.operations))
    globals = sort!(collect(intersect(setdiff(referenced, locals), available)))
    cells = _rk_ast_fresh_name(string(name, "_cells"), union(available, keys(columns)))
    # An `@plate for` cell's indexed outputs other than the collected one, as
    # far as the body still binds them (a pruned response may have taken one).
    outputs = Tuple(output for output in _brm_inline_outputs(first(getargs(rhs)))
        if output !== name && output in locals && !(output in params))
    _RKPreparedKernelAssignment(name, params, body, collected, scope, Tuple(inputs),
        globals, columns, group_values, Tuple(observations), cells, Tuple(scan_observed),
        cell_column === nothing ? nothing : _rk_kernel_column_name(cell_column), outputs)
end

# A formula observation of kernel output whose response holds one array per
# subject is observed per subject when every value its law and bounds read is
# either per subject (a kernel's cells, grouped data with one array per
# subject) or shared (a number, scalar data, a scalar parameter), through BRM's
# elementwise arithmetic and row-local callables. Returns the per-subject
# cells, or `nothing` to keep the flattened route: weights, missing entries,
# keyword laws and other callables.
function _rk_nested_kernel_cells(observation, layout, kernels, columns, parameters)
    layout.lengths === nothing && return nothing
    observation.weight === nothing && observation.missing_response === nothing ||
        return nothing
    modifier = observation.modifier
    distribution = modifier === nothing ? observation.distribution :
        _brm_prepare_expr(modifier.base)
    distribution isa _BRMPreparedExpr && isempty(distribution.kwargs) || return nothing
    cells = Dict{Symbol,Symbol}()
    context = (; kernels, columns, parameters, name=observation.name,
        lengths=layout.lengths)
    _rk_nested_law_cells!(cells, distribution.callable, distribution, context) || return nothing
    modifier === nothing && return cells
    all(bound -> bound === nothing ||
            _rk_nested_cells!(cells, _brm_prepare_expr(bound), context),
        (modifier.lower, modifier.upper)) || return nothing
    cells
end

# Data bounds read per subject are validated as the flattened route validates
# them, on their concatenated values. `response` holds one array of observed
# values per subject, in the bounds' row order.
# An absent replay response has no values to compare with its bounds; RKPPL
# still validates the bounds themselves.
_rk_validate_nested_bounds(observation, ::_BRMAbsentResponse, data) = nothing
function _rk_validate_nested_bounds(observation, response, data)
    modifier = observation.modifier
    modifier === nothing && return
    modifier.kind === :coarsened && error(
        "RK backend: response `$(observation.name)` holds one array per subject; " *
        "`coarsened` evidence takes a flat response")
    bounds = (modifier.lower, modifier.upper)
    all(b -> b === nothing || b isa Real || (b isa NamedColumn && parent(b) isa DataColumn),
        bounds) || return
    flat = Dict{Symbol,Any}(name(b) => brm_flatten_cells(parent(parent(b))) for b in bounds
        if b isa NamedColumn && parent(parent(b)) isa AbstractVector{<:AbstractVector})
    materialize = modifier.kind === :interval_censored ?
        _brm_materialize_interval_response : _brm_materialize_bounded_response
    materialize(modifier, observation.name, brm_flatten_cells(response),
        merge(Dict{Symbol,Any}(data), flat); prefix="RK backend")
    nothing
end

# A flat bounded response on the value route (an `=` location, or one a kernel
# observes) is checked against its data bounds with the same response/row
# attribution as structural observations. An absent replay response has no
# values to compare with its bounds, as on the nested route above.
_rk_validate_flat_bounds(modifier, response, ::_BRMAbsentResponse, data) = nothing
function _rk_validate_flat_bounds(modifier, response, values, data)
    # Coarsened labels are checked against the fitted levels when planned.
    modifier.kind === :coarsened && return nothing
    bounds = (modifier.lower, modifier.upper)
    all(b -> b === nothing || b isa Real || (b isa NamedColumn && parent(b) isa DataColumn),
        bounds) || return
    materialize = modifier.kind === :interval_censored ?
        _brm_materialize_interval_response : _brm_materialize_bounded_response
    materialize(modifier, response, values, data; prefix="RK backend")
    nothing
end

_rk_nested_law_cells!(cells, callable, distribution, context) =
    all(argument -> _rk_nested_cells!(cells, argument, context), distribution.args)
# Student-t reads its degrees of freedom through `TDist(nu)`.
function _rk_nested_law_cells!(cells, ::Type{LocationScale}, distribution, context)
    length(distribution.args) == 3 || return false
    location, scale, base = distribution.args
    base isa _BRMPreparedExpr && base.callable === TDist && length(base.args) == 1 &&
        all(argument -> _rk_nested_cells!(cells, argument, context),
            (location, scale, only(base.args)))
end

_rk_nested_cells!(cells, value, context) = false
_rk_nested_cells!(cells, value::Number, context) = true
function _rk_nested_cells!(cells, value::_BRMPreparedRef, context)
    index = findfirst(kernel -> kernel.name === value.name, context.kernels)
    if index !== nothing
        cells[value.name] = context.kernels[index].cells
        return true
    end
    data = get(context.columns, value.name, nothing)
    if data isa AbstractVector{<:AbstractVector}
        _rk_check_argument_groups(context.name, value.name, data, context.lengths)
        cells[value.name] = value.name
        return true
    end
    data isa Real || (value.axis === :scalar && value.name in context.parameters)
end
function _rk_nested_cells!(cells, value::_BRMPreparedExpr, context)
    isempty(value.kwargs) && _rk_rowwise_callable(value.callable) &&
        all(argument -> _rk_nested_cells!(cells, argument, context), value.args)
end

# A callable whose output entry `k` depends only on entry `k` of its
# row-aligned inputs (and on shared values), so a subject cell may evaluate it
# on that subject's rows alone, and a model-scope call reads a plate's flattened
# rows rather than its cells. BRM's elementwise arithmetic is row-wise; any other
# callable opts in by method (`addprop`, `src/sbimpl.jl`).
_rk_rowwise_callable(callable) = haskey(_RK_DERIVED_BINOPS, callable) ||
    haskey(_RK_DERIVED_CMP, callable) || haskey(_RK_DERIVED_MATH, callable)

# The data columns observed by a likelihood: every authored response, and
# every kernel input this cell observes. Each is flattened under its own name.
# The cell parameters whose entries the cell observes, `y[1] ~ …` with `y` a
# cell slice: in a `@scan` block (`y[t] ~ …` too) or as a cell statement of its
# own. RKPPL observes such an array in place, one per subject (rkppl-use §5
# "Observing a carried array", §13 "Some entries").
function _rk_scan_observed_params(raw_body, params)
    observed = Symbol[]
    entry!(s) = if isxcall(s, :~) && Meta.isexpr(s.args[2], :ref)
        param = first(s.args[2].args)
        param in params && !(param in observed) && push!(observed, param)
    end
    for statement in raw_body
        # `y ~ AR1Normal(...)` observes `y` through the AR(1) submodel's scan.
        if _is_brm_ar1_normal(statement)
            param = statement.args[2]
            param in params && !(param in observed) && push!(observed, param)
        elseif _is_brm_scan(statement)
            foreach(entry!, _brm_plate_flat_statements(Any[statement]))
        else
            entry!(statement)
        end
    end
    observed
end

# Whether a response's entries hold one value per margin: each subject's series
# holds vectors (`y::Vector{Vector{Vector{Float64}}}`, `y[i][t]` a vector).
_rk_margin_entries(values, gathered) = values isa AbstractVector && any(values) do series
    series isa AbstractVector && any(entry -> entry isa AbstractArray, series)
end
# A response without values has only its element type: one row's entry where a
# ragged join gathers the rows, one subject's series otherwise. The first
# design that omits a response has no type to go by, and declares numbers;
# there the cell's own dots decide (`_brm_cell_dotted_params`).
_rk_margin_entries(::_BRMAbsentResponse{T}, gathered) where {T} =
    (gathered ? T : eltype(T)) <: AbstractArray

# A cell observes the entries of `margins` one law per margin. BRM's cell
# draws keep the law undotted (`_brm_cell_draw` strips the outer broadcast);
# RKPPL observes a vector entry per margin only when every seed and step is
# dotted, `y[i][t] .~ Normal.(…)`, and reads an undotted constructor as one law
# all margins share (rkppl-use §5 "Margins").
function _rk_margin_observations(statement, margins, scope, kernel)
    statement isa Expr && !isempty(margins) || return statement
    if isxcall(statement, :~)
        lhs, law = statement.args[2:3]
        Meta.isexpr(lhs, :ref) && first(lhs.args) in margins || return statement
        response = first(lhs.args)
        Meta.isexpr(law, :call) || error("RK backend: kernel `$kernel` observes the vector " *
            "entries of `$response` with `$law`; observe each margin under its own law, " *
            "`.~ Family.(…)`")
        family = first(law.args)
        _rk_joint_observation(_rk_kernel_binding(scope, family)) && error(
            "RK backend: kernel `$kernel` observes the vector entries of `$response` under " *
            "the joint law `$family`; RKBRMI observes each margin of a vector entry under " *
            "its own law, `.~ Family.(…)` (SBBRMI takes a joint law per step)")
        return Expr(:call, :.~, lhs, Expr(:., family, Expr(:tuple, law.args[2:end]...)))
    end
    _is_brm_scan(statement) || Meta.isexpr(statement, (:block, :for)) || return statement
    Expr(statement.head, (_rk_margin_observations(arg, margins, scope, kernel)
        for arg in statement.args)...)
end

# The `@rkppl` submodels `AR1Normal` calls in a cell (`ar1_normal.jl`): the
# exact AR(1) density over one series, given one mean, scale and persistence
# per step, at the recorded integer times or one step apart. The carried
# array they return is the response, which the call observes in place.
const _RK_AR1_NORMAL_SUBMODELS = (
    timed=:(brm_ar1_normal(mu, sigma, phi, time) = begin
        @scan begin
            y[1] ~ Normal(mu[1], sigma[1] / sqrt(1 - phi[1] ^ 2))
            for t in 2:length(time)
                k = time[t] - time[t - 1]
                y[t] ~ Normal(mu[t] + phi[t] ^ k * (y[t - 1] - mu[t - 1]),
                    sigma[t] * sqrt((1 - phi[t] ^ (2 * k)) / (1 - phi[t] ^ 2)))
            end
        end
        return y
    end),
    stepped=:(brm_ar1_normal_steps(mu, sigma, phi) = begin
        @scan begin
            y[1] ~ Normal(mu[1], sigma[1] / sqrt(1 - phi[1] ^ 2))
            for t in 2:length(mu)
                y[t] ~ Normal(mu[t] + phi[t] * (y[t - 1] - mu[t - 1]), sigma[t])
            end
        end
        return y
    end),
)
const _RK_AR1_NORMAL_DOCS = (
    timed=@_rk_definition_doc("""
        One series of an `AR1Normal` response observed at integer times `time`.

        The exact stationary AR(1) density: `y[1] ~ Normal(mu[1], sigma[1] / sqrt(1 - phi[1]^2))`,
        then for a gap of `k = time[t] - time[t - 1]` steps
        `y[t] ~ Normal(mu[t] + phi[t]^k * (y[t - 1] - mu[t - 1]), sigma[t] * sqrt((1 - phi[t]^(2k)) / (1 - phi[t]^2)))`.
        `mu`, `sigma` and `phi` give the mean, innovation scale and persistence per step.
        Returns the series `y`, which the caller observes."""),
    stepped=@_rk_definition_doc("""
        One series of an `AR1Normal` response observed one step apart.

        The exact stationary AR(1) density: `y[1] ~ Normal(mu[1], sigma[1] / sqrt(1 - phi[1]^2))`,
        then `y[t] ~ Normal(mu[t] + phi[t] * (y[t - 1] - mu[t - 1]), sigma[t])`.
        `mu`, `sigma` and `phi` give the mean, innovation scale and persistence per step.
        Returns the series `y`, which the caller observes."""),
)

# A `~` on a bare cell name that is no formal and no `=`-bound local declares a
# latent of the cell (brm-use kernel.md "Latents in a cell"): one draw per cell,
# one per entry where the law's arguments are arrays. The prepared body keeps it
# as the local assignment `name = _rk_cell_latent(law)`, so slicing and local
# naming treat it as the cell local the rest of the cell reads;
# `_rk_emit_kernel_plate!` declares it at model scope as RKPPL's dotted cell
# latent (rkppl-use §13, "One latent array per index"). A `T::shares(total)`
# latent's marker also carries its bijection, its total and, in the plate, its
# length: `_rk_cell_latent(law, :shares, total, n)`, declared as one joint
# latent per index ("One joint latent per index"). A declared cell vector's
# marker carries its declared range, `_rk_cell_latent(law, 1:n)`
# (`_rk_declared_cell_vector`), declared as RKPPL's sized cell array.
_rk_cell_latent(law, rest...) = error("RK backend: internal: a cell latent marker was evaluated")
_rk_is_cell_latent(statement) = Meta.isexpr(statement, :(=), 2) &&
    Meta.isexpr(last(statement.args), :call) &&
    first(last(statement.args).args) === _rk_cell_latent

function _rk_kernel_cell_latent(scope, lhs, law, kernel, raw_body, program)
    lhs isa Symbol || error(
        "RK backend: kernel `$kernel` declares a cell latent on `$lhs`; a latent is a bare cell name")
    any(statement -> Meta.isexpr(statement, :(=)) && first(statement.args) === lhs, raw_body) &&
        error("RK backend: kernel `$kernel` observes its cell local `$lhs`; a cell latent " *
            "needs a name no `=` in the cell binds")
    (haskey(program.context.data, lhs) || any(op -> op.name === lhs, program.operations)) &&
        error("RK backend: kernel `$kernel` declares a cell latent `$lhs`, which already " *
            "names a model value")
    _rk_kernel_latent_family(scope, law, kernel, lhs)
    Expr(:(=), lhs, Expr(:call, _rk_cell_latent, law))
end

# The names an expression reads as values: a call's or broadcast's function
# and a property name are not values.
function _rk_value_symbols!(found, x)
    if x isa Symbol
        push!(found, x)
    elseif Meta.isexpr(x, :call)
        foreach(arg -> _rk_value_symbols!(found, arg), x.args[2:end])
    elseif Meta.isexpr(x, :., 2) && Meta.isexpr(x.args[2], :tuple)
        foreach(arg -> _rk_value_symbols!(found, arg), x.args[2].args)
    elseif Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode
        _rk_value_symbols!(found, x.args[1])
    elseif Meta.isexpr(x, :kw, 2)
        _rk_value_symbols!(found, x.args[2])
    elseif x isa Expr
        foreach(arg -> _rk_value_symbols!(found, arg), x.args)
    end
    found
end

# A cell latent's law: a univariate Distributions family with positional
# arguments, broadcast over them per cell. A `T::shares(total)` latent's law
# carries its bijection as an internal keyword (cell_total_coordinates.jl).
function _rk_kernel_latent_family(scope, law, kernel, lhs)
    spec = _brm_cell_bijection(law)
    spec === nothing || (law = spec.law)
    bounded = spec === nothing ? nothing : _brm_cell_lower_parts(law, scope)
    if bounded !== nothing
        F = _sb_cell_binding(scope, first(bounded.base.args))
        _brm_lower_floor(F)
        return _BRMLowerLaw{F,bounded.normalized}
    end
    callable = _rk_kernel_observation_callee(scope, law, kernel)
    callable === family_by && _brm_cell_latent_family_by_error("RK backend", kernel, lhs)
    spec === nothing && _rk_kernel_latent_stan_spelling(law, callable, kernel, lhs)
    _brm_stan_family(callable) === :normal && (callable = Normal)
    # A simplex per cell (`theta ~ Dirichlet(K, a)`, cell_total_coordinates.jl).
    if spec !== nothing && _brm_is_simplex_bijection(spec.bijection)
        _brm_check_cell_bijection_family(spec.bijection, callable, lhs)
        return callable
    end
    callable isa Type && callable <: UnivariateDistribution || error(
        "RK backend: kernel `$kernel` cell latent `$lhs` needs a univariate " *
        "Distributions family such as `Normal(…)` or `LogNormal(…)`; got `$(first(law.args))`")
    any(arg -> Meta.isexpr(arg, (:parameters, :kw)), law.args[2:end]) && error(
        "RK backend: kernel `$kernel` cell latent `$lhs` takes positional law arguments only")
    spec === nothing || _brm_check_shares_family(callable, lhs)
    callable
end

# A cell latent whose law is StanBlocks' language: an `@slic` submodel, or a
# SLIC family token sized by its `n` keyword (`z ~ std_normal(; n = K)`). A
# cell body is Julia on RKBRMI (brm-use kernel "Cell bodies are Julia"; user
# principle `julian-model-syntax`), and each has a Julia declaration with the
# same latent and the same priors, which the refusal names: a BRM component
# called in the cell, and the declared cell vector `z[1:K] .~ F.(args...)`.
# Any other law returns `nothing` here.
function _rk_kernel_latent_stan_spelling(law, callable, kernel, lhs)
    head = first(law.args)
    written = sprint(Base.show_unquoted, Expr(:call, :~, lhs, law))
    _brm_stan_submodel(callable) && error(
        "RK backend: kernel `$kernel` cell latent `$written` calls a StanBlocks " *
        "`@slic` submodel, which RKBRMI does not run: a cell body is Julia. Define " *
        "it as a BRM component, `@brm function $head(…) … end`, declaring its " *
        "parameters in Julia (`loc[1:m] .~ Normal.(0.0, 1.0)`), and call it in the " *
        "cell as `$lhs ~ $head(…)`; each call owns its cell's parameters " *
        "(brm-use fitting, \"Reusable components with local parameters\")")
    head isa Symbol && callable === _brm_stan_token(head) || return nothing
    keywords = _rk_call_keywords(law.args[2:end])
    keywords === nothing && return nothing
    width = findfirst(keyword -> first(keyword) === :n, keywords)
    width === nothing && return nothing
    declared = Expr(:ref, lhs, Expr(:call, :(:), 1, last(keywords[width])))
    positional = filter(!_rk_is_keyword_argument, law.args[2:end])
    # The exact rewrite where the Distributions family takes the token's own
    # arguments; any other token is named by the declaration's shape.
    family = length(keywords) > 1 ? nothing :
        head === :std_normal && isempty(positional) ? Expr(:., :Normal, Expr(:tuple, 0.0, 1.0)) :
        _brm_stan_family(callable) === :normal && length(positional) == 2 ?
            Expr(:., :Normal, Expr(:tuple, positional...)) : nothing
    rewrite = family === nothing ?
        "`$(sprint(Base.show_unquoted, declared)) .~ F.(…)` with the Distributions family `F`" :
        "`$(sprint(Base.show_unquoted, Expr(:call, :.~, declared, family)))`"
    error("RK backend: kernel `$kernel` cell latent `$written` is StanBlocks' vector " *
        "spelling, which RKBRMI does not read: a cell body is Julia. Declare the cell " *
        "vector by its width instead: $rewrite")
end

# A declared cell vector `z[1:n] .~ F.(args...)` reaches the backends as
# `z ~ F(args...)` whose arguments carry its width (`_brm_cell_draw`): each
# non-literal argument as `_brm_cell_vector_arg(a, n)`, a leading literal as
# `fill(a, n)`. RKPPL sizes a declared cell array from its extent,
# `z[i][1:n] .~ F.(args...)` (rkppl-use §13), so its arguments need no shape
# that follows from data. A literal or a model scalar parameter (`scalars`) is
# shared by every entry as written; any other argument keeps
# `_brm_cell_vector_arg`, which broadcasts it into the declared width and
# refuses one that does not fit. Returns the extent `n` and the arguments, or
# `nothing` for a law without a declared width.
function _rk_declared_cell_vector(law, scope, scalars)
    widened(arg) = Meta.isexpr(arg, :call, 3) &&
        _sb_cell_binding(scope, first(arg.args)) === _brm_cell_vector_arg
    position = findfirst(widened, law.args[2:end])
    position === nothing && return nothing
    extent = law.args[1 + position].args[3]
    args = map(enumerate(law.args[2:end])) do (j, arg)
        if widened(arg)
            value = arg.args[2]
            value isa Number || value isa Symbol && value in scalars ? value : arg
        elseif j == 1 && Meta.isexpr(arg, :call, 3) && arg.args[1] === :fill &&
                arg.args[2] isa Number && arg.args[3] == extent
            arg.args[2]
        else
            arg
        end
    end
    (; extent, args)
end

# A cell statement in the emitted program: its calls bound, and an
# `AR1Normal` observation calling the AR(1) submodel, added to the program's
# definitions once. A cell latent keeps its marker, with its family named and
# its arguments' calls bound, for `_rk_emit_kernel_plate!` to declare.
# `scalars` names the model scalar parameters the cell reads.
function _rk_kernel_cell_statement(statement, kernel, defs, bindings, taken, statements;
        laws=nothing, scalars=Set{Symbol}())
    _rk_is_cell_component(statement) &&
        return _rk_component_cell_statement(statement, kernel, defs, bindings, taken, statements; laws)
    _is_brm_ar1_normal(statement) &&
        return _rk_kernel_ar1_normal_call!(statement, kernel, defs, bindings, taken)
    _rk_is_cell_latent(statement) || return _rk_kernel_bind_calls(statement,
        kernel.scope, bindings, taken; defs)
    lhs, marker = statement.args
    law = only(marker.args[2:end])
    callable = _rk_kernel_latent_family(kernel.scope, law, kernel.name, lhs)
    spec = _brm_cell_bijection(law)
    # A latent through `shares(total)` is drawn from `_BRMShares{Family}`, the
    # family a type parameter of the law (rkppl-use §13).
    family = _rk_value_callee!(bindings, spec === nothing ? callable :
        spec.bijection === :simplex ? _BRMCellDirichlet :
        spec.bijection === :stick_simplex ? _BRMCellStickDirichlet :
        _brm_lower_family(callable) ? _BRMLowerShares{callable} : _BRMShares{callable}, taken)
    plain = spec === nothing ? law : spec.law
    bounded = spec === nothing ? nothing : _brm_cell_lower_parts(plain, kernel.scope)
    if bounded !== nothing
        F = _brm_lower_base(callable)
        floor = _brm_lower_floor(F)
        lower = floor == -Inf ? bounded.lower : Expr(:., :max, Expr(:tuple, bounded.lower, floor))
        plain = Expr(:call, first(bounded.base.args),
            lower, bounded.base.args[2:end]...)
    end
    declared = spec === nothing ? _rk_declared_cell_vector(plain, kernel.scope, scalars) : nothing
    if declared !== nothing
        args = Any[_rk_kernel_bind_calls(arg, kernel.scope, bindings, taken; defs)
            for arg in declared.args]
        width = _rk_kernel_bind_calls(Expr(:call, :(:), 1, declared.extent),
            kernel.scope, bindings, taken; defs)
        return Expr(:(=), lhs, Expr(:call, _rk_cell_latent, Expr(:call, family, args...), width))
    end
    args = Any[_rk_kernel_bind_calls(arg, kernel.scope, bindings, taken; defs)
        for arg in plain.args[2:end]]
    # A latent through a bijection keeps it and its total on the marker for
    # the plate.
    bijection = spec === nothing ? () : (QuoteNode(spec.bijection),
        _rk_kernel_bind_calls(spec.total, kernel.scope, bindings, taken; defs))
    Expr(:(=), lhs, Expr(:call, _rk_cell_latent, Expr(:call, family, args...), bijection...))
end

function _rk_kernel_ar1_normal_call!(statement, kernel, defs, bindings, taken)
    defs === nothing && error(
        "RK backend: internal: kernel `$(kernel.name)` emits an `AR1Normal` cell " *
        "without the program's definitions")
    spec = _brm_kernel_ar1_normal(statement, kernel.params, kernel.body)
    variant = spec.time === nothing ? :stepped : :timed
    submodel = _rk_shared_definition!(defs, taken, _RK_AR1_NORMAL_SUBMODELS[variant];
        doc=_RK_AR1_NORMAL_DOCS[variant])
    arguments = Any[_brm_ar1_normal_series(spec, :fill)...]
    spec.time === nothing || push!(arguments, spec.time)
    bound = Any[_rk_kernel_bind_calls(argument, kernel.scope, bindings, taken; defs)
        for argument in arguments]
    Expr(:call, :~, spec.response, Expr(:call, submodel, bound...))
end

# The name of a definition in `defs` with the template's signature and body,
# adding it under a name free in the program when absent. A `kernel`
# template is defined as a ReactiveKernels `@kernel`, an `@rkppl` submodel
# otherwise.
function _rk_shared_definition!(defs, taken, template; kernel::Bool=false, doc=nothing)
    call, body = template.args
    for definition in defs
        definition = _brm_undoc(definition)
        Meta.isexpr(definition, :macrocall) == kernel || continue
        kernel && (definition = last(definition.args))
        Meta.isexpr(definition, :(=), 2) || continue
        signature = first(definition.args)
        Meta.isexpr(signature, :call) && isequal(signature.args[2:end], call.args[2:end]) &&
            isequal(last(definition.args), body) && return first(signature.args)
    end
    name = _rk_ast_fresh_name(string(first(call.args)), taken)
    definition = Expr(:(=), Expr(:call, name, call.args[2:end]...), body)
    push!(defs, _rk_documented_definition(
        kernel ? :(ReactiveKernels.@kernel $definition) : definition, doc))
    name
end

# A scan-observed response is conditioned under its own column name, which the
# cell reads in place, so nothing else may observe it.
function _rk_kernel_scan_response(kernel, value, observed)
    column = _rk_kernel_column_name(value)
    column in observed && error(
        "RK backend: kernel `$kernel` observes response `$column` in a `@scan` " *
        "block and again in another statement; observe each response once")
    column
end

Base.@nospecializeinfer function _rk_kernel_observed_columns(@nospecialize(brmi), params, arguments, raw_body)
    observed = Set{Symbol}()
    for (_, node) in _brm_operation_entries(brmi)
        node isa NamedColumn && parent(node) isa ExprColumn{typeof(~)} || continue
        response = _brm_observation_name(first(getargs(parent(node))))
        response === nothing || push!(observed, response)
    end
    for statement in raw_body
        Meta.isexpr(statement, :call) && length(statement.args) == 3 &&
            first(statement.args) === :~ || continue
        # The AR(1) submodel observes its response in place (`scan_observed`).
        _is_brm_ar1_normal(statement) && continue
        index = findfirst(==(statement.args[2]), params)
        index === nothing && continue
        argument = arguments[index]
        argument isa NamedColumn && !(parent(argument) isa MissingColumn) &&
            push!(observed, _rk_kernel_column_name(argument))
        if argument isa ExprColumn && getf(argument) === ragged
            value = first(getargs(argument))
            value isa NamedColumn && parent(value) isa DataColumn &&
                push!(observed, _rk_kernel_column_name(value))
        end
    end
    observed
end

# The separate port a kernel reads a response's nested values from, if any.
function _rk_kernel_input_port(kernels, column)
    ports = unique(Symbol[input.source for kernel in kernels for input in kernel.inputs
        if input.kind === :element && input.column === column && input.source !== column])
    isempty(ports) ? nothing : first(ports)
end

# A kernel-observed response: its flat values, and its per-subject lengths
# when it holds one array per subject.
_rk_observed_layout(response) = (; values=response, lengths=nothing)
_rk_observed_layout(response::AbstractVector{<:AbstractVector}) =
    (; values=brm_flatten_cells(response), lengths=length.(response))
# An absent array-per-index response keeps the fitted nested route; each cell
# takes its shape from the data it reads, so it has no lengths to check.
_rk_observed_layout(response::_BRMAbsentResponse{<:AbstractVector}) =
    (; values=response, lengths=response)

# The per-subject lengths fix likelihood geometry; the flat values are produced
# from the original response port by the emitted numerical graph. A flat bound
# of a per-subject response is one group of rows. A kernel port already holding
# the raw response (`port`) is that source, so the nested values enter the
# graph once.
function _rk_prepare_kernel_observed_values!(columns, taken, derived, name, layout, raw;
        port=nothing)
    columns[name] = layout.values
    layout.lengths === nothing && return
    source = port !== nothing && isequal(get(columns, port, nothing), raw) ? port :
        _rk_ast_fresh_name(string(name, "_raw_response"), taken)
    columns[source] = raw
    expression = if raw isa AbstractVector{<:AbstractVector}
        Expr(:_rk_data_preparation, :brm_flatten_response, source)
    else
        groups = _rk_ast_fresh_name(string(name, "_rows"), taken)
        columns[groups] = [collect(eachindex(raw))]
        Expr(:_rk_data_preparation, :brm_gather_response, source, groups)
    end
    push!(derived, _RKDerivedSpec(name, expression, name))
    nothing
end

# The bound port whose groups fix a kernel-observed response's rows: its
# per-subject cells. Argument readers derive their row geometry from it, so new
# data of the same body rebinds it.
function _rk_observation_geometry_port(plan, observation)
    expressions = [spec.expression for spec in plan.regression.derived
        if spec.name === observation.name && spec.expression.head === :_rk_data_preparation]
    length(expressions) == 1 || error(
        "RK backend: internal: response `$(observation.name)` needs one row-geometry preparation")
    recipe, source = only(expressions).args
    recipe === :brm_flatten_response && return source
    error("RK backend: internal: response `$(observation.name)` row geometry " *
        "comes from unknown preparation `$recipe`")
end

# Only the likelihood receives these row views. Keep original data ports for
# kernels, readers and other responses, and perform the gather in printed RK
# source rather than replacing their bound values during preparation.
_rk_observation_argument_rows!(defs, statements, taken, observation, layout,
    geometry, argument, raw) = argument

# Grouped argument data broadcasts against its response subject by subject: one
# array per subject, each as long as the response's or a single value.
_rk_check_argument_groups(response, argument, raw, ::_BRMAbsentResponse) = nothing
function _rk_check_argument_groups(response, argument, raw, expected)
    lengths = length.(raw)
    length(lengths) == length(expected) &&
        all(pair -> first(pair) == last(pair) || first(pair) == 1,
            zip(lengths, expected)) || error(
        "RK backend: response `$response` argument `$argument` " *
        "has group lengths $lengths; expected $expected")
    nothing
end

function _rk_observation_argument_rows!(defs, statements, taken, observation, layout,
        geometry, argument, raw::AbstractVector{<:AbstractVector})
    lengths = length.(raw)
    _rk_check_argument_groups(observation.name, argument.name, raw, layout.lengths)
    name = _rk_ast_fresh_name("$(observation.name)_rows_$(argument.name)", taken)
    source = argument.name
    # Arguments as long as the response flatten in the argument kernel; a
    # singleton per subject repeats over its rows in a subject plate.
    if lengths == layout.lengths
        push!(statements, :($name = brm_flatten_cells($source)))
    else
        reader = _rk_ast_fresh_name("$(name)_reader", taken)
        push!(defs, :(ReactiveKernels.@kernel $reader(raw, groups) = begin
            cells = ReactiveKernels.plate(raw, groups) do value, rows
                ones(length(rows)) .* value
            end
            values = brm_flatten_cells(cells)
            return values
        end))
        push!(statements, Expr(:(=), name, Expr(:call, reader, source, geometry())))
    end
    _BRMPreparedRef(name, :whole)
end

_rk_align_observation_argument!(defs, statements, taken, columns, observation, layout,
    geometry, aligned, argument) = argument

function _rk_align_observation_argument!(defs, statements, taken, columns, observation,
        layout, geometry, aligned, argument::_BRMPreparedRef)
    argument.axis in (:observation, :observation_row) || return argument
    argument.name === observation.name && return argument
    get!(aligned, argument.name) do
        _rk_observation_argument_rows!(defs, statements, taken, observation, layout,
            geometry, argument, get(columns, argument.name, nothing))
    end
end

function _rk_align_observation_argument!(defs, statements, taken, columns, observation,
        layout, geometry, aligned, argument::_BRMPreparedExpr)
    # BRM arithmetic is elementwise. Whole-array reader calls retain their
    # original input axes and remain responsible for their returned row values.
    callable = argument.callable
    (haskey(_RK_DERIVED_BINOPS, callable) || haskey(_RK_DERIVED_CMP, callable) ||
        haskey(_RK_DERIVED_MATH, callable)) || return argument
    args = map(argument.args) do value
        _rk_align_observation_argument!(defs, statements, taken, columns, observation,
            layout, geometry, aligned, value)
    end
    _BRMPreparedExpr(callable, args, argument.kwargs)
end

function _rk_align_kernel_observation_arguments!(defs, statements, bindings, taken, plan,
        observation, distribution)
    kernels = Tuple(a for a in _brm_statements(plan.assignments) if a isa _RKPreparedKernelAssignment)
    isempty(kernels) && return distribution
    layout = _rk_observed_layout(observation.response)
    layout.lengths === nothing && return distribution
    # Prepare the constructor's arguments together in authored source. A
    # data-only model assignment is evaluated by RKPPL at binding; keeping
    # these operations in one argument kernel retains the complete source
    # graph beside the live location/scale and avoids that preprocessing path.
    inputs = Any[]
    params = Symbol[]
    columns = Dict{Symbol,Any}()
    refs = Dict{Symbol,_BRMPreparedRef}()
    function local_argument(argument)
        if argument isa _BRMPreparedExpr &&
                (haskey(_RK_DERIVED_BINOPS, argument.callable) ||
                 haskey(_RK_DERIVED_CMP, argument.callable) ||
                 haskey(_RK_DERIVED_MATH, argument.callable))
            return _BRMPreparedExpr(argument.callable,
                map(local_argument, argument.args), argument.kwargs)
        elseif argument isa _BRMPreparedRef || argument isa _BRMPreparedExpr
            argument isa _BRMPreparedRef && haskey(refs, argument.name) &&
                return refs[argument.name]
            param = _rk_ast_fresh_name("$(observation.name)_input_$(length(params) + 1)", taken)
            push!(params, param)
            push!(inputs, _rk_value_expr!(bindings, argument, taken))
            axis = argument isa _BRMPreparedRef ? argument.axis : :whole
            local_ref = _BRMPreparedRef(param, axis)
            if argument isa _BRMPreparedRef
                columns[param] = get(plan.columns, argument.name, nothing)
                argument.name === observation.name &&
                    (local_ref = _BRMPreparedRef(param, :whole))
                refs[argument.name] = local_ref
            end
            return local_ref
        end
        argument
    end
    local_args = map(local_argument, distribution.args)
    # The argument kernel's row geometry enters as one more input, on first use.
    geometry_param = nothing
    function geometry()
        geometry_param === nothing || return geometry_param
        geometry_param = _rk_ast_fresh_name(
            "$(observation.name)_input_$(length(params) + 1)", taken)
        push!(params, geometry_param)
        push!(inputs, _rk_observation_geometry_port(plan, observation))
        geometry_param
    end
    body = Any[]
    aligned = Dict{Symbol,_BRMPreparedRef}()
    args = map(local_args) do argument
        _rk_align_observation_argument!(defs, body, taken, columns,
            observation, layout, geometry, aligned, argument)
    end
    isempty(body) && return distribution
    prepared = map(args) do argument
        value = _rk_ast_fresh_name("$(observation.name)_prepared_argument", taken)
        push!(body, Expr(:(=), value, _rk_value_expr!(bindings, argument, taken)))
        value
    end
    reader = _rk_ast_fresh_name("$(observation.name)_observation_arguments", taken)
    returned = length(prepared) == 1 ? only(prepared) : Expr(:tuple, prepared...)
    definition = Expr(:(=), Expr(:call, reader, params...),
        Expr(:block, body..., Expr(:return, returned)))
    push!(defs, Expr(:macrocall,
        Expr(:., :ReactiveKernels, QuoteNode(Symbol("@kernel"))),
        LineNumberNode(0), definition))
    names = [_rk_ast_fresh_name("$(observation.name)_argument_$i", taken)
        for i in eachindex(args)]
    target = length(names) == 1 ? only(names) : Expr(:tuple, names...)
    push!(statements, Expr(:(=), target, Expr(:call, reader, inputs...)))
    outputs = map(name -> _BRMPreparedRef(name, :whole), names)
    _BRMPreparedExpr(distribution.callable, Tuple(outputs), distribution.kwargs)
end

function _rk_kernel_response_modifier!(columns, taken, derived, observation, layout)
    modifier = observation.modifier
    (modifier === nothing || layout.lengths === nothing) && return modifier
    function gather(bound, label)
        bound isa NamedColumn && parent(bound) isa DataColumn || return bound
        raw = parent(parent(bound))
        raw isa Real && return bound
        grouped = if raw isa AbstractVector{<:AbstractVector}
            length.(raw) == layout.lengths || error(
                "RK backend: response `$(observation.name)` $label bound `$(name(bound))` " *
                "has group lengths $(length.(raw)); expected $(layout.lengths)")
            convert(Vector{Float64}, brm_flatten_cells(raw))
        else
            raw isa AbstractVector{<:Real} || error(
                "RK backend: response `$(observation.name)` $label bound must be numeric")
            length(raw) == length(layout.values) || error(
                "RK backend: response `$(observation.name)` $label bound has " *
                "$(length(raw)) rows; expected $(length(layout.values))")
            collect(raw)
        end
        # Keep the flat bound available on its original axis for other formula
        # terms. Only this likelihood consumes the gathered bound column.
        key = _rk_ast_fresh_name(
            "$(observation.name)_$(label)_$(name(bound))_grouped", taken)
        bound_layout = (; values=grouped, lengths=layout.lengths)
        _rk_prepare_kernel_observed_values!(columns, taken, derived, key, bound_layout, raw)
        NamedColumn(key, DataColumn(grouped))
    end
    _BRMResponseModifierPlan(modifier.kind, modifier.base,
        gather(modifier.lower, :lower), gather(modifier.upper, :upper))
end

function _rk_prepare_kernel_values(program)
    brmi = program.context.parent
    prepared = _RKPreparedKernelAssignment[]
    for (name, rhs) in _rk_kernel_ops(brmi)
        push!(prepared, _rk_prepare_kernel_value(brmi, program, name, rhs))
    end
    Tuple(prepared)
end

Base.@nospecializeinfer function _brm_rk_composed_kernel_plan(@nospecialize(brmi::BRMI),
        @nospecialize(data_assignments))
    program = _rk_prepare_program(brmi, data_assignments)
    kernels = _rk_prepare_kernel_values(program)
    direct = Any[(; key, lhs=getargs(parent(node))[1], rhs=getargs(parent(node))[2])
        for (key, node) in _brm_operation_entries(brmi) if node isa NamedColumn &&
            parent(node) isa ExprColumn{typeof(~)} &&
            _brm_observation_name(first(getargs(parent(node)))) !== nothing]
    submodels = _rk_prepare_submodel_values(program)
    plan = _brm_rk_value_plan(brmi, program, direct; kernels, submodels)
    _rk_with_kernel_observations(plan, kernels, program)
end

# An omitted response has no rows to index. A groups(g) plate already has
# a row partition. Preserve a matrix's row domain. Otherwise use a design
# vector or predictor, skipping responses even when observed in another cell.
function _rk_nested_design_axis(kernel, observation, responses)
    observation.input.kind === :gather && return observation.input.rows, false
    for input in kernel.inputs
        name = input.source
        name in responses && continue
        input.kind === :first_axis && return name, true
        input.kind === :element || continue
        if input.column !== nothing
            name === input.column || continue
            data = get(kernel.columns, name, nothing)
            data isa AbstractVector && !(data isa _BRMAbsentResponse) || continue
        end
        return name, false
    end
    throw(ArgumentError("RK backend: omitted response `$(observation.source)` needs an " *
        "independent plate axis. Use `eachindex(x)` or `axes(X, 1)` on a design input."))
end

function _rk_with_kernel_observations(plan, kernels, program)
    observations = Any[plan.observations...]
    responses = Set{Symbol}(_rk_observed_names(plan))
    for kernel in kernels
        union!(responses, (o.source for o in kernel.observations))
        union!(responses, (o.source for o in kernel.scan_observed))
    end
    taken = union(Set{Symbol}(keys(plan.columns)),
        Set(spec.name for spec in plan.regression.derived),
        Set(assignment.name for assignment in _brm_statements(plan.assignments)),
        Set(kernel.cells for kernel in kernels))
    _rk_plan_cell_gmrf!(kernels, plan, program.context.data, taken)
    for kernel in kernels, observation in kernel.observations
        raw = program.context.data[observation.source]
        get(observation, :ordinal, nothing) === nothing ||
            (raw = _brm_ordinal_codes(observation.source, raw; prefix="RK backend"))
        response = observation.input.kind === :gather ?
            _brm_gather_cells(raw, kernel.columns[observation.input.rows]) :
            observation.nested ? _rk_cell_response_values(raw, observation.callable) : raw
        if observation.callable === family_by
            _rk_check_cell_family_by(kernel, observation, response, program.context.data)
        end
        weight = observation.weight === nothing ? nothing :
            _BRMPreparedRef(observation.weight_name, :whole)
        if observation.nested
            # The response stays one array per subject. Each argument and the
            # weight is read per subject or shared, as the cell reads it.
            _rk_validate_cell_bounds(kernel, observation, response, program.context.data)
            _rk_kernel_coarsened(observation) &&
                (response = _rk_coarsened_cell_below(response))
            plan.columns[observation.source] = response
            routes = [_rk_kernel_cell_argument(kernel, name, argument) for (name, argument)
                in zip(observation.argument_names, observation.arguments)]
            bound_routes = [_rk_kernel_cell_argument(kernel, entry.name, entry.expression)
                for entry in observation.bounds]
            observation.weight === nothing || push!(routes,
                _rk_kernel_cell_argument(kernel, observation.weight_name, observation.weight))
            arguments = Tuple(route.ref for route in routes[eachindex(observation.arguments)])
            distribution = _rk_kernel_observation_distribution(observation, arguments)
            modifier = _rk_kernel_observation_modifier(observation, distribution,
                Tuple(route.ref for route in bound_routes))
            weight = observation.weight === nothing ? nothing :
                _BRMPreparedRef(last(routes).ref, :whole)
            prepared = _BRMPreparedObservation(observation.source,
                NamedColumn(observation.source, DataColumn(response)), distribution, response,
                modifier, weight)
            # A labelled plate has one row per cell, even when it has no
            # measurements. Index that design so prediction can run on its own.
            axis = something(kernel.cell_column, observation.source)
            first_axis = false
            if kernel.cell_column !== nothing
                get!(plan.columns, axis, program.context.data[axis])
            elseif _rk_omitted_column(response)
                axis, first_axis = _rk_nested_design_axis(kernel, observation, responses)
            end
            cells = Dict{Symbol,Symbol}(route.ref => route.ref
                for route in (routes..., bound_routes...) if route.route in (:input, :plate))
            push!(observations, _RKNestedObservation(prepared, cells, axis, first_axis))
            continue
        end
        # A flat response's bounds are not read per entry here; coarsened
        # evidence's ranges are checked where the cell reads them per cell.
        _rk_kernel_coarsened(observation) &&
            (raw = _rk_coarsened_cell_below(raw))
        layout = raw isa AbstractVector{<:AbstractVector} ?
            (; values=brm_flatten_cells(raw), rows=nothing, lengths=length.(raw)) :
            (; values=raw, rows=nothing, lengths=nothing)
        _rk_prepare_kernel_observed_values!(plan.columns, taken, plan.regression.derived,
            observation.source, layout, raw;
            port=_rk_kernel_input_port((kernel,), observation.source))
        distribution = _rk_kernel_observation_distribution(observation)
        modifier = _rk_kernel_observation_modifier(observation, distribution,
            Tuple(entry.name for entry in observation.bounds))
        push!(observations, _BRMPreparedObservation(observation.source,
            NamedColumn(observation.source, DataColumn(plan.columns[observation.source])),
            distribution, raw, modifier, weight))
    end
    for kernel in kernels, entry in kernel.scan_observed
        push!(observations, _RKScanObservation(entry.source, plan.columns[entry.source]))
    end
    _RKValuePlan(plan.regression, plan.assignments, Tuple(observations), plan.columns,
        plan.completions)
end

_rk_kernel_inv_logit(x) = logistic(x)
_rk_kernel_inv_logit(x::AbstractArray) = logistic.(x)

# StanBlocks declares Stan's builtins as functions without Julia methods. A
# cell that calls one through its StanBlocks binding runs its Julia equivalent
# on RK (the table is in the ReactiveKernels extension); every other callable
# runs as bound. `_rk_kernel_function_arguments` names the positional
# arguments a builtin takes as functions. Both are asked through `invokelatest`,
# because StanBlocks' extension adds methods (see src/stan_vocabulary.jl).
_rk_kernel_stan_builtin(callable) = callable
_rk_kernel_function_arguments(callable) = ()
_rk_kernel_named(value) = value isa Symbol || value isa GlobalRef || Meta.isexpr(value, :.)

# Stan broadcasts scalar addition/subtraction over vectors and matrices.
# Julia's undotted operators require matching array operands, so a cell's
# undotted binary `+`/`-` takes Stan's meaning while all other operands keep
# Julia's. Unary `+`/`-` mean the same in both languages and keep their
# authored spelling, and so does a broadcast `(+).(x, y)`, which already
# combines a scalar with each entry.
#
# Each binary call is the program's `stan_add`/`stan_sub` kernel below, which
# ReactiveKernels splices into the cell, so the type test and both arms are in
# the graph rather than behind a helper returning a fresh array RK cannot own
# (snag `rk-kernel-stan-a-cf3a16d7`). RK keeps the selected `x .+ y` arm as
# cheap as an authored `x .+ y` once it lowers a branch that concrete types
# decide as that arm (snag `type-decided-bra-2686ef6f`); until then the
# branch costs one array per call. Only a splatted operand list, whose count
# is unknown when emitting, calls the helper methods below.
const _RK_STAN_BINARY_KERNELS = Dict{Symbol,Expr}(
    :+ => :(stan_add(x, y) = begin
        value = (typeof(x) <: Number && typeof(y) <: AbstractArray) ||
            (typeof(x) <: AbstractArray && typeof(y) <: Number) ? x .+ y : x + y
        return value
    end),
    :- => :(stan_sub(x, y) = begin
        value = (typeof(x) <: Number && typeof(y) <: AbstractArray) ||
            (typeof(x) <: AbstractArray && typeof(y) <: Number) ? x .- y : x - y
        return value
    end))
const _RK_STAN_BINARY_DOCS = Dict{Symbol,Any}(
    :+ => @_rk_definition_doc("""
        Stan's `x + y`. A scalar and an array add entrywise, as `x .+ y`; any
        other operands add as Julia's `x + y`."""),
    :- => @_rk_definition_doc("""
        Stan's `x - y`. A scalar and an array subtract entrywise, as `x .- y`;
        any other operands subtract as Julia's `x - y`."""))

# A cell's undotted `+`/`-` call with two or more operands, as Stan reads
# it: the program's kernel for each operand pair, folded left
# (`a + b + c` is `stan_add(stan_add(a, b), c)`). A splatted operand list,
# or a call emitted without the program's definitions, binds the helper.
# A saved-program comparison can request the pre-0.2.359 spelling, when
# every such call bound the same helper. The executable program stays current.
const _RK_LEGACY_CELL_ARITHMETIC = gensym(:legacy_cell_arithmetic)
# A cell follows Julia (`julia_cells.jl`): its `+`/`-` is emitted as written,
# and a number added to an array is refused when the model is built. Only the
# comparison with a program saved by BRM 0.2.x reads a cell's undotted binary
# `+`/`-` as Stan's.
const _RK_STAN_CELL_ARITHMETIC = gensym(:stan_cell_arithmetic)
_rk_legacy_cell_spelling() = get(task_local_storage(), _RK_LEGACY_CELL_ARITHMETIC, nothing)
_rk_stan_cell_arithmetic() = get(task_local_storage(), _RK_STAN_CELL_ARITHMETIC, false) ||
    !isnothing(_rk_legacy_cell_spelling())
function _rk_kernel_stan_arithmetic(defs, bindings, taken, head, operands)
    if defs === nothing || any(operand -> Meta.isexpr(operand, :...), operands) ||
            !isnothing(_rk_legacy_cell_spelling())
        helper = head === :+ ? _rk_kernel_stan_add : _rk_kernel_stan_sub
        return Expr(:call, _rk_value_callee!(bindings, helper, taken), operands...)
    end
    callee = _rk_shared_definition!(defs, taken, _RK_STAN_BINARY_KERNELS[head];
        kernel=true, doc=_RK_STAN_BINARY_DOCS[head])
    foldl((x, y) -> Expr(:call, callee, x, y), operands)
end

_rk_kernel_stan_add(x) = +x
_rk_kernel_stan_add(x, y) = x + y
_rk_kernel_stan_add(x::Number, y::AbstractArray) = x .+ y
_rk_kernel_stan_add(x::AbstractArray, y::Number) = x .+ y
_rk_kernel_stan_add(x, y, z, rest...) =
    _rk_kernel_stan_add(_rk_kernel_stan_add(x, y), z, rest...)
_rk_kernel_stan_sub(x) = -x
_rk_kernel_stan_sub(x, y) = x - y
_rk_kernel_stan_sub(x::Number, y::AbstractArray) = x .- y
_rk_kernel_stan_sub(x::AbstractArray, y::Number) = x .- y
_rk_kernel_stan_sub(x, y, z, rest...) =
    _rk_kernel_stan_sub(_rk_kernel_stan_sub(x, y), z, rest...)

# One plain operand: `-x`, or the broadcast `(-).(x)`.
function _rk_kernel_unary_call(value)
    operands = value.head === :call ? value.args[2:end] : value.args[2].args
    length(operands) == 1 && !Meta.isexpr(only(operands), :...)
end

# Indices and range endpoints are integer arithmetic: Stan's scalar-array
# broadcasting does not apply there, and RKPPL recognises a scan's lag reads
# (`h[t - 1]`) and loop starts by their authored operators. `index` marks
# such a position. A model-scope comprehension (`julia=true`) keeps Julia's
# `+`/`-` even when we reproduce a saved 0.2.x cell program for comparison.
# Only that comparison adds the old binary arithmetic kernels to `defs`.
function _rk_kernel_bind_calls(value, scope, bindings, taken; index=false, julia=false,
        defs=nothing)
    value isa Expr || return value
    # Before 0.2.359 a mixed scalar/vector sum called a bound helper.
    # Julia parses a + b + c as one call but a .+ b .+ c as two. Restore
    # that arity only when comparing the entire older program.
    if !index && !julia && _rk_legacy_cell_spelling() === :broadcast &&
            Meta.isexpr(value, :call) && first(value.args) in (:.+, :.-) &&
            !_rk_kernel_unary_call(value)
        op = first(value.args) === :.+ ? :+ : :-
        operands = value.args[2:end]
        while op === :+ && isxcall(first(operands), :.+)
            operands = Any[first(operands).args[2:end]..., operands[2:end]...]
        end
        value = Expr(:call, op, operands...)
    end
    if Meta.isexpr(value, :call)
        head = first(value.args)
        solver = _sb_cell_binding(scope, head)
        if solver isa _BRMCellODE
            operands = value.args[2:end]
            if _brm_ode_stan_times(operands)
                # Preserve the fitted RK program's callable for legacy cells.
                legacy = _brm_stan_builtin_ref(nameof(solver))
                value = Expr(:call, legacy, operands...)
            else
                value = Expr(:call, head, _brm_ode_operands(solver, operands)...)
            end
        end
        call = _rk_statistic_call_parts(value, scope)
        if call !== nothing
            statistic = _rk_distribution_statistic!(
                x -> _rk_kernel_bind_calls(x, scope, bindings, taken; index, julia, defs),
                bindings, call.callable, call.args, call.kwargs, taken, scope)
            statistic === nothing || return statistic
        end
    end
    integer = value.head === :ref || (value.head === :call && first(value.args) === :(:))
    args = Any[_rk_kernel_bind_calls(arg, scope, bindings, taken;
        index=index || (integer && i > 1), julia, defs) for (i, arg) in enumerate(value.args)]
    # A broadcast `f.(args...)` carries its callee in the same first slot.
    if value.head === :call || _brm_is_broadcast_call(value)
        head = first(value.args)
        if head === :rep_vector
            args[1] = :fill
        elseif value.head === :call && head in (:+, :-) && !index && !julia &&
                !_rk_kernel_unary_call(value) && _rk_stan_cell_arithmetic()
            return _rk_kernel_stan_arithmetic(defs, bindings, taken, head, args[2:end])
        elseif head === :inv_logit && !isdefined(scope, head)
            # Stan's vectorized primitive need not be defined in the cell's
            # Julia scope. Bind its scalar and array Julia equivalent. A
            # module that binds StanBlocks' own `inv_logit` reaches the same
            # function through `_rk_kernel_stan_builtin` below; a caller's own
            # `inv_logit` runs as bound.
            args[1] = _rk_value_callee!(bindings, _rk_kernel_inv_logit, taken)
        elseif head isa Symbol && (Base.isoperator(head) ||
                (startswith(string(head), ".") &&
                 Base.isoperator(Symbol(string(head)[2:end]))))
            args[1] = head
        elseif head isa Symbol && isdefined(Base, head) &&
                isdefined(scope, head) && getfield(scope, head) === getfield(Base, head)
            args[1] = head
        elseif _rk_kernel_named(head)
            callable = _rk_kernel_binding(scope, head)
            args[1] = _rk_value_callee!(bindings,
                Base.invokelatest(_rk_kernel_stan_builtin, callable), taken)
            # A function passed by name (an ODE right-hand side) is bound as a
            # callable, not read as a value of the program.
            for position in Base.invokelatest(_rk_kernel_function_arguments, callable)::Tuple
                position + 1 <= length(args) &&
                    !any(arg -> Meta.isexpr(arg, :...), args[2:position + 1]) &&
                    _rk_kernel_named(args[position + 1]) || continue
                args[position + 1] = _rk_value_callee!(bindings,
                    _rk_kernel_binding(scope, args[position + 1]), taken)
            end
        end
    end
    Expr(value.head, args...)
end

# The authored cell, once, as an RKPPL `@plate for` in the model body. Its
# statements are sliced to what the program reads from it, and each such value
# is one indexed write `<cells>[i] = value`, so every subject's cell runs once
# per evaluation however many values the program reads. Each per-subject input
# is read at the subject index (`t[i]`; a ragged join gathers its subject's
# rows, `x[rows[i]]`), and the model values the cell reads stay shared.
#
# The plate iterates the authored range input unless that is a live value
# beside a bound data input: then it iterates the data input, the same subjects
# in the same order, because RK prepares a cell's data-only work once only when
# bound data fix the plate's domain (rkppl-use §13 "Arrays per index").
function _rk_emit_kernel_plate!(statements, bindings, taken, kernel, outputs;
        rendered=(), defs=nothing, coordinates=nothing, documentation=(),
        scalar_parameters=Set{Symbol}(), laws=nothing, design_axis=nothing)
    # `rendered` outputs are already emitted program expressions (hoisted
    # observation arguments): their calls are bound, not cell source.
    written = Any[outputs..., rendered...]
    # A response a scan observes is observed in the cell itself.
    scanned = Any[entry.param for entry in kernel.scan_observed]
    # Keep every draw and component call, even in a plate with no collected
    # output. RKPPL decides which declarations contribute to the density.
    latents = Symbol[first(statement.args) for statement in kernel.body
        if _rk_is_cell_latent(statement)]
    components = Symbol[first(statement.args) for statement in kernel.body
        if _rk_is_cell_component(statement)]
    roots = Expr(:tuple, last.(written)..., scanned..., latents..., components...)
    isempty(roots.args) && return
    slice = _rk_kernel_value_slice(kernel, roots)
    any(input -> input.kind === :omitted, slice.inputs) && error(
        "RK backend: kernel `$(kernel.name)` reads an unbound in-cell response outside its observation")
    # Cell fields fit their supports at model scope, before the plate.
    selected = _rk_emit_cell_gmrf_supports!(statements, bindings, taken, slice.body)
    # A response observed in place whose entries are vectors is observed one
    # law per margin. One drawn from dotted laws keeps its dots: RKPPL then
    # takes each entry's shape from its laws, a number for a single law.
    margins = Set(entry.param for entry in kernel.scan_observed if entry.dotted ||
        _rk_margin_entries(kernel.columns[entry.source], haskey(entry, :rows)))
    # Plate-scoped cell locals keep their names unless a model name, which the
    # plate also reads or writes, already spells them.
    locals = Set{Symbol}()
    foreach(statement -> _rk_source_outputs!(locals, statement), slice.body)
    setdiff!(locals, slice.params)
    # A model scalar parameter the cell reads, unless a cell name shadows it.
    scalars = setdiff(scalar_parameters, locals, slice.params)
    cell = Any[[_rk_kernel_cell_statement(
            _rk_margin_observations(statement, margins, kernel.scope, kernel.name),
            slice, defs, bindings, taken, statements; laws, scalars)
        for statement in slice.body];
        [Expr(:(=), cells, _rk_kernel_bind_calls(value, kernel.scope, bindings, taken; defs))
            for (cells, value) in outputs];
        [Expr(:(=), cells, value) for (cells, value) in rendered]]
    # An omitted response's port holds no values and is never bound
    # (`_rk_bind_source_column!`), so it is no axis.
    bound(input) = input.kind === :gather || haskey(kernel.columns, input.source) &&
        !_rk_omitted_column(kernel.columns[input.source])
    authored = first(input for input in kernel.inputs if input.kind !== :omitted)
    data = filter(bound, Any[slice.inputs..., kernel.inputs...])
    # Share an omitted response's domain with the calculation that feeds it.
    # A measured sibling's private port can disappear on replay.
    axis = if design_axis !== nothing
        design_axis
    elseif authored.kind === :first_axis || bound(authored) || isempty(data)
        authored
    else
        first(data)
    end
    inputs = Dict(zip(slice.params, slice.inputs))
    # A ragged join computes its row partition in the graph from bound raw
    # columns, and the plate then iterates the bound cell label column. A join
    # without a cell label column (a `groups(g)` plate) keeps its partition as
    # a bound input.
    graph_partition(input) = input.kind === :gather &&
        get(input, :partition, nothing) !== nothing
    for input in slice.inputs
        graph_partition(input) && _rk_emit_kernel_partition!(statements, input)
    end
    range = axis.kind !== :gather ? axis.source :
        graph_partition(axis) ? axis.partition.cell : axis.rows
    model = union!(Set{Symbol}(), taken, _rk_source_symbols!(Set{Symbol}(), statements),
        (input.kind === :gather ? input.rows : input.source for input in values(inputs)),
        (input.source for input in values(inputs)), slice.globals, first.(written), (range,))
    # A cell latent is declared at model scope under its authored name when no
    # model name spells it (its coordinates then read `name.<cell>…`); the cell
    # local of that name reads the cell's own entry back.
    declared = Dict{Symbol,Symbol}(latent => _rk_ast_fresh_name(string(latent), model)
        for latent in (latents..., components...))
    union!(taken, values(declared))
    # Its coordinate record names the authored latent (its `brm_start` and
    # descriptor address), the cell it belongs to, and the bijection it is
    # sampled through (`nothing` for its own coordinates).
    bijections = Dict{Symbol,Any}()
    for statement in slice.body
        _rk_is_cell_latent(statement) || continue
        spec = _brm_cell_bijection(only(last(statement.args).args[2:end]))
        bijections[first(statement.args)] = spec === nothing ? nothing : spec.bijection
    end
    for latent in latents
        _rk_coordinate_record!(coordinates, (; kind=:cell_latent,
            declaration=declared[latent], name=latent, kernel=kernel.name,
            bijection=bijections[latent]))
    end
    # A collection member's own records (`members`) name what its program
    # declares, which the coordinate transport pairs per member.
    members = Dict{Symbol,Any}(first(statement.args) => _rk_prepared_cell_component(statement)
        for statement in slice.body if _rk_is_cell_component(statement))
    for component in components
        _rk_coordinate_record!(coordinates, (; kind=:cell_component,
            declaration=declared[component], name=component, kernel=kernel.name,
            members=members[component].coordinates, member_plans=members[component].plans,
            member_adaptive=members[component].adaptive, member_fits=members[component].fitted_names,
            member_levels=members[component].levels))
    end
    # A latent through a bijection is one joint draw per cell whose length the
    # cell's data decide. Broadcasts may read scalar parameters, but their
    # extents must follow from data alone. The law checks compatible lengths.
    if any(statement -> _rk_is_cell_latent(statement) &&
            length(last(statement.args).args) == 4, cell)
        known = union(Set{Symbol}(slice.params), locals, slice.globals)
        data = Set{Symbol}(param for (param, input) in inputs if bound(input))
        union!(data, (name for name in slice.globals if haskey(kernel.columns, name)))
        reads_only_data(x) = all(name -> !(name in known) || name in data,
            _rk_value_symbols!(Set{Symbol}(), x))
        sizes_cell(x) = reads_only_data(x) &&
            !isempty(intersect(_rk_value_symbols!(Set{Symbol}(), x), data))
        cell = map(cell) do statement
            Meta.isexpr(statement, :(=), 2) && statement.args[1] isa Symbol || return statement
            if _rk_is_cell_latent(statement)
                marker = last(statement.args)
                length(marker.args) == 4 || return statement
                lhs, law = first(statement.args), marker.args[2]
                # A simplex `Dirichlet(K, a)` has `K` entries (RKPPL refuses at
                # binding a `K` that reads a sampled value); `Dirichlet(alpha)`
                # has `length(alpha)`.
                if marker.args[3] isa QuoteNode && _brm_is_simplex_bijection(marker.args[3].value)
                    # RKPPL binds a shared data vector whole and checks that
                    # the geometry's size can be evaluated from bound data.
                    size = length(law.args) == 3 ? law.args[2] :
                        Expr(:call, :length, law.args[2])
                    return Expr(:(=), lhs, Expr(:call, marker.args..., size))
                end
                sizers = Any[]
                for arg in law.args[2:end]
                    extent = _rk_cell_shares_extent(arg, sizes_cell, scalar_parameters)
                    extent === nothing || push!(sizers, extent)
                end
                (isempty(sizers) || all(==(1), sizers)) && error(
                    "RK backend: kernel `$(kernel.name)` cell latent " *
                    "`$(_brm_cell_bijection_shown(lhs, marker.args[3].value))` takes its length from a law " *
                    "argument with an extent determined by the cell's data, such as " *
                    "`LogNormal(log.(mu[i]), s)`; `$law` has none")
                size = length(sizers) == 1 ? only(sizers) : Expr(:call, :max, sizers...)
                return Expr(:(=), lhs, Expr(:call, marker.args..., size))
            end
            reads_only_data(statement.args[2]) && push!(data, statement.args[1])
            statement
        end
    end
    cell_names = _rk_source_symbols!(Set{Symbol}(slice.params), cell)
    avoid = union(model, cell_names)
    reads = Dict{Symbol,Any}(l => _rk_ast_fresh_name(string(l, "_cell"), avoid)
        for l in sort!(collect(intersect(locals, model))))
    union!(taken, (get(reads, l, l) for l in locals))
    index = :i
    while index in avoid
        index = Symbol(index, :_)
    end
    for (param, input) in inputs
        # Whole rows of a matrix value (`G[p, :]`) read as `G[rows[i], :]`.
        reads[param] = input.kind === :gather ?
            (get(input, :matrix_rows, false) ?
                Expr(:ref, input.source, Expr(:ref, input.rows, index), :(:)) :
                Expr(:ref, input.source, Expr(:ref, input.rows, index))) :
            Expr(:ref, input.source, index)
    end
    body = Any[_brm_plate_bind_index(_rk_kernel_cell_reads(statement, reads), index)
        for statement in cell]
    for (k, (cells, _)) in enumerate(written)
        body[end - length(written) + k].args[1] = Expr(:ref, cells, index)
    end
    # `name = _rk_cell_latent(Family(args...))` becomes the cell's draw,
    # `<declared>[i] .~ Family.(args...)`, and its local `name = <declared>[i]`.
    # With a declared width, `_rk_cell_latent(Family(args...), 1:n)`, it is
    # RKPPL's sized cell array `<declared>[i][1:n] .~ Family.(args...)`.
    # Through `shares(total)` it is one joint draw,
    # `<declared>[i] ~ _BRMShares{Family}(n, total, args...)`.
    locals_of = Dict{Symbol,Symbol}(get(reads, latent, latent) => declared[latent]
        for latent in (latents..., components...))
    # A named-return component's field is a local of this cell's call:
    # `cell.component_result_lo` reads `<declared>[i].component_result_lo`.
    component_locals = Set{Symbol}(get(reads, c, c) for c in components)
    field_read(x) = !(x isa Expr) ? x :
        Meta.isexpr(x, :., 2) && x.args[1] in component_locals && x.args[2] isa QuoteNode ?
            Expr(:., Expr(:ref, locals_of[x.args[1]], index), x.args[2]) :
            Expr(x.head, map(field_read, x.args)...)
    isempty(component_locals) || (body = Any[field_read(statement) for statement in body])
    body = mapreduce(vcat, body; init=Any[]) do statement
        if _rk_is_cell_component(statement)
            lhs, marker = statement.args
            entry = Expr(:ref, locals_of[lhs], index)
            call = marker.args[2]
            if any(arg -> Meta.isexpr(arg, :brm_collection_slice), call.args)
                call = Expr(:call, (Meta.isexpr(arg, :brm_collection_slice) ?
                    Expr(:ref, only(arg.args), index) : arg for arg in call.args)...)
            end
            return Any[Expr(:call, :~, entry, call), Expr(:(=), lhs, entry)]
        end
        _rk_is_cell_gmrf(statement) && return _rk_expand_cell_gmrf(statement, index, selected,
            defs, bindings, taken, avoid, coordinates, kernel.name)
        _rk_is_cell_latent(statement) || return Any[statement]
        lhs, marker = statement.args
        law = marker.args[2]
        entry = Expr(:ref, locals_of[lhs], index)
        dotted = Expr(:., first(law.args), Expr(:tuple, law.args[2:end]...))
        draw = length(marker.args) == 2 ? Expr(:call, :.~, entry, dotted) :
            length(marker.args) == 3 ? Expr(:call, :.~, Expr(:ref, entry, marker.args[3]), dotted) :
            Expr(:call, :~, entry, Expr(:call, first(law.args), marker.args[5], marker.args[4],
                law.args[2:end]...))
        Any[draw, Expr(:(=), lhs, entry)]
    end
    names = Dict{Symbol,Symbol}(local_name => get(reads, local_name, local_name)
        for local_name in locals)
    merge!(names, declared)
    documented_body = _rk_documentation_block(Expr(:block, body...), documentation;
        path=(kernel.name,), names)
    iterator = _rk_plate_iterator(range, axis.kind === :first_axis)
    push!(statements, Expr(:macrocall, Symbol("@plate"), LineNumberNode(0),
        Expr(:for, Expr(:(=), index, iterator), documented_body)))
end

# A broadcast's extent can follow from data even when its entries read a
# scalar parameter, e.g. `log.(mu[i]) .+ s`. Emit only the data dimensions;
# never evaluate a sampled value while constructing the joint geometry.
function _rk_cell_shares_extent(x, sizes_cell, scalar_parameters)
    (x isa Number || x isa Symbol && x in scalar_parameters) && return 1
    sizes_cell(x) && return Expr(:call, :length, x)
    arguments = _brm_is_broadcast_call(x) ? x.args[2].args :
        Meta.isexpr(x, :call) && first(x.args) isa Symbol &&
        startswith(string(first(x.args)), ".") ? x.args[2:end] : nothing
    arguments === nothing && return nothing
    extents = map(a -> _rk_cell_shares_extent(a, sizes_cell, scalar_parameters), arguments)
    any(isnothing, extents) && return nothing
    length(extents) == 1 ? only(extents) : Expr(:call, :max, extents...)
end

# `<rows> = brm_ragged_rows([x, group, cell, axes...], group, cell, (axes...,))`
# (`brm_ragged_rows_ordered` with `order=`), once per join: a column read
# through a join (its group, cell and order columns) that an earlier statement
# of the program already partitions reads that partition,
# `<rows> = brm_ragged_rows_shared(<earlier rows>, [x, group, axes...], group, (axes...,))`,
# which checks only its own axes. A cell reading several columns through one
# `groups(g => labels)` binding thus computes the partition once per
# evaluation, not once per column. A partition without a graph source stays a
# planned input. The axes travel as one tuple: the helpers keep a fixed arity,
# which `jax_source` needs to read their source (`ragged_rows.jl`).
function _rk_emit_kernel_partition!(statements, input)
    source = get(input, :partition, nothing)
    source === nothing && return
    any(s -> Meta.isexpr(s, :(=)) && first(s.args) === input.rows, statements) && return
    ordered = source.order !== nothing
    key = (source.group, source.cell, source.order)
    earlier = findfirst(s -> _rk_partition_join(s) == key, statements)
    if earlier !== nothing
        push!(statements, Expr(:(=), input.rows, Expr(:call, :brm_ragged_rows_shared,
            first(statements[earlier].args),
            Expr(:vect, QuoteNode.(Symbol[source.x, source.group, source.axes...])...),
            source.group, Expr(:tuple, source.axes...))))
        return
    end
    names = Symbol[source.x, source.group, source.cell,
        (ordered ? (source.order,) : ())..., source.axes...]
    push!(statements, Expr(:(=), input.rows, Expr(:call,
        ordered ? :brm_ragged_rows_ordered : :brm_ragged_rows,
        Expr(:vect, QuoteNode.(names)...), source.group, source.cell,
        (ordered ? (source.order,) : ())..., Expr(:tuple, source.axes...))))
end

# The join `(group, cell, order)` a partition statement computes, `nothing`
# for any other statement (and for a shared read, which computes none).
function _rk_partition_join(statement)
    Meta.isexpr(statement, :(=), 2) && Meta.isexpr(statement.args[2], :call) ||
        return nothing
    call = statement.args[2]
    head = first(call.args)
    head === :brm_ragged_rows && return (call.args[3], call.args[4], nothing)
    head === :brm_ragged_rows_ordered && return (call.args[3], call.args[4], call.args[5])
    nothing
end

# A cell statement as the plate reads it: each name in `reads` (a per-subject
# formal, a renamed local) is replaced in value positions only. Call heads,
# field and keyword names, and names an inner function or generator binds keep
# their meaning.
_rk_kernel_cell_reads(value, reads) = value
_rk_kernel_cell_reads(value::Symbol, reads) = get(reads, value, value)
function _rk_kernel_cell_reads(value::Expr, reads)
    recur(arg) = _rk_kernel_cell_reads(arg, reads)
    args = value.args
    if value.head === :call || _brm_is_broadcast_call(value)
        return Expr(value.head, first(args), map(recur, args[2:end])...)
    elseif value.head === :. && length(args) == 2 && last(args) isa QuoteNode
        return Expr(:., recur(first(args)), last(args))
    elseif value.head === :kw
        return Expr(:kw, first(args), recur(last(args)))
    elseif value.head === :->
        bound = _rk_source_symbols!(Set{Symbol}(), first(args))
        inner = filter(pair -> !(first(pair) in bound), reads)
        return Expr(:->, first(args), _rk_kernel_cell_reads(last(args), inner))
    elseif value.head === :generator
        specs = args[2:end]
        bound = Set{Symbol}()
        for spec in specs, s in (Meta.isexpr(spec, :filter) ? spec.args[2:end] : (spec,))
            Meta.isexpr(s, :(=)) && _rk_source_symbols!(bound, first(s.args))
        end
        inner = filter(pair -> !(first(pair) in bound), reads)
        ranges(spec) = Meta.isexpr(spec, :(=)) ?
            Expr(:(=), first(spec.args), recur(last(spec.args))) :
            Meta.isexpr(spec, :filter) ? Expr(:filter,
                _rk_kernel_cell_reads(first(spec.args), inner), map(ranges, spec.args[2:end])...) :
            spec
        return Expr(:generator, _rk_kernel_cell_reads(first(args), inner), map(ranges, specs)...)
    end
    Expr(value.head, map(recur, args)...)
end

# How a per-subject observation reads one in-cell argument (`name` holds its
# value): a model value or whole-model expression the cell reads is shared by
# every subject; a per-subject input read as is stays its bound port; anything
# else is written per subject by the cell's plate.
function _rk_kernel_cell_argument(kernel, name, argument)
    slice = _rk_kernel_value_slice(kernel, argument)
    if isempty(slice.params) && isempty(slice.body) && !_brm_plate_has_index(argument)
        return (; route=argument isa Symbol ? :shared : :value,
            ref=argument isa Symbol ? argument : name)
    end
    if argument isa Symbol && isempty(slice.body) && only(slice.inputs).kind === :element
        return (; route=:input, ref=only(slice.inputs).source)
    end
    (; route=:plate, ref=name)
end

# A plate's cells, concatenated in cell order as `brm_flatten_cells` does.
# RKPPL definitions are calls, so the branch on the cells' element type lives
# in a kernel whose graph ReactiveKernels splices in: it plans only the live
# arm and keeps `reduce(vcat, cells)` in a lane slot of a position-batched
# reader (RK `207b0e056`, reactivekernels-use §4c). Behind the opaque helper
# the reader allocated the flat value at every position (snag
# brm-flatten-cell-0dce6ee7). Cells of any other element type keep the helper.
const _RK_FLATTEN_CELLS_KERNEL = :(flatten_cells(cells) = begin
    values = eltype(cells) <: Number ? cells :
        eltype(cells) <: AbstractVector ?
            (isempty(cells) ? eltype(eltype(cells))[] : reduce(vcat, cells)) :
        brm_flatten_cells(cells)
    return values
end)
const _RK_FLATTEN_CELLS_DOC = @_rk_definition_doc """
    A plate's cell values, concatenated in cell order.

    Scalar cells are returned as they are; vector cells are joined with
    `reduce(vcat, cells)` (an empty vector when there are no cells)."""
_rk_flatten_cells!(defs, taken, cells) =
    Expr(:call, _rk_shared_definition!(defs, taken, _RK_FLATTEN_CELLS_KERNEL; kernel=true,
        doc=_RK_FLATTEN_CELLS_DOC), cells)

# An offset whose declared row axis is the plate's cell axis consumes scalar
# cells unchanged. A vector-valued cell has a different (possibly ragged) axis;
# even an accidentally equal flattened length must not establish alignment.
# Keep the type test in the graph so the live scalar arm remains an identity
# for selected-row queries and reverse gradients.
const _RK_OFFSET_CELLS_KERNEL = :(offset_cells(cells) = begin
    values = eltype(cells) <: Real ? cells : throw(ArgumentError(
        "RK backend: offset of a plate output requires one real scalar per cell; " *
        "vector-valued cells need an explicit row selection"))
    return values
end)

function _rk_offset_scalar_cells!(defs, statements, taken, plan, cells,
        computed=Dict{Symbol,Vector{Symbol}}())
    outputs = Set{Symbol}()
    for predictor in plan.regression.predictors, term in predictor.terms
        _rk_model_offset(term) && !_rk_scalar_model_offset(term) || continue
        union!(outputs, get(term.options.axis, :scalar_cells, ()))
    end
    isempty(outputs) && return nothing
    # A value computed from an output's cells reads them past the output's own
    # entries, so it carries the same check.
    for (name, sources) in computed
        any(in(outputs), sources) && push!(outputs, name)
    end
    callee = _rk_shared_definition!(defs, taken, _RK_OFFSET_CELLS_KERNEL; kernel=true,
        doc=@_rk_definition_doc("""
            A plate output used as an offset: its cells, one real scalar per cell.

            Raises an `ArgumentError` for vector-valued cells, which need an explicit
            row selection."""))
    for statement in statements
        Meta.isexpr(statement, :(=), 2) && statement.args[1] in outputs || continue
        output = statement.args[1]
        statement.args[2] = Expr(:call, callee, cells[output])
    end
    _rk_component_offset_cells!(defs, plan, outputs, callee)
    nothing
end

# A plate output at model scope is one value per cell, as the Julia loop leaves
# it: `out[i]` is cell `i`'s value and `sum(out)` adds the cells. The graph
# value of the output's name is its cells concatenated, which formula terms and
# observations read; indexing, reductions and whole-value helpers read the
# cells instead (snag `sum-a-vector-pla-812e04d2`, decision `09e0gc5`). `cells` maps each output
# the kernel collected (the last one, and the other indexed outputs in
# `graph_outputs`) to the graph value of its cells: the argument of the
# `<output> = flatten_cells(<cells>)` statement that defines it.
function _rk_plate_output_cells!(cells, statements, kernel::_RKPreparedKernelAssignment,
        graph_outputs=())
    outputs = (kernel.name, graph_outputs...)
    for statement in statements
        Meta.isexpr(statement, :(=), 2) && statement.args[1] in outputs &&
            Meta.isexpr(statement.args[2], :call, 2) &&
            statement.args[2].args[2] isa Symbol || continue
        output, source = statement.args[1], statement.args[2].args[2]
        (output === kernel.name ? source === kernel.cells : true) || continue
        cells[output] = source
    end
    cells
end
# An assignment respelled as the broadcast over a plate output's cells
# (`cell_values.jl`), `q = pred .* x`. Its cells are a graph value of their own,
# as a plate output's are, and `q` holds them end to end. A second name for an
# output has that output's cells.
_rk_computes_cells(@nospecialize(_assignment)) = false
_rk_computes_cells(@nospecialize(assignment::_BRMPreparedAssignment)) =
    assignment.expression isa _BRMPreparedExpr && _brm_gives_cells(assignment.expression.callable)
function _rk_emit_computed_cells!(defs, statements, bindings, taken,
        @nospecialize(assignment::_BRMPreparedAssignment), cells, computed)
    name, expression = assignment.name, assignment.expression
    alias = expression.callable.f === identity ? only(expression.args) : nothing
    sources = Symbol[]
    for read in assignment.dependencies
        haskey(cells, read) && append!(sources, get(computed, read, (read,)))
    end
    computed[name] = unique!(sources)
    if alias isa _BRMPreparedRef && haskey(cells, alias.name)
        push!(statements, Expr(:(=), name, _rk_value_expr!(bindings, alias, taken)))
        cells[name] = cells[alias.name]
        return nothing
    end
    value = _rk_value_expr!(bindings, _rk_plate_cell_reads(expression, cells), taken)
    own = _rk_ast_fresh_name(string(name, "_cells"), taken)
    push!(statements, Expr(:(=), own, value),
        Expr(:(=), name, _rk_flatten_cells!(defs, taken, own)))
    cells[name] = own
    nothing
end
# `bind` receives each read rewritten to the cells and returns what stands in
# its place: the read itself in a model-scope assignment, a graph value of its
# own in an observation's arguments (an observation location composes named
# values, not reads of a plate's cell array).
_rk_plate_cell_reads(@nospecialize(x), cells, bind=identity) = x
_rk_plate_cell_reads(@nospecialize(x::Tuple), cells, bind=identity) =
    _brm_map_operands((@nospecialize(value)) -> _rk_plate_cell_reads(value, cells, bind), x)
_rk_plate_cell_reads(@nospecialize(x::_BRMPreparedAssignment), cells, bind=identity) =
    _BRMPreparedAssignment(x.name, _rk_plate_cell_reads(x.expression, cells, bind),
        x.dependencies)
function _rk_plate_cell_reads(@nospecialize(x::_BRMPreparedExpr), cells, bind=identity)
    read = _rk_plate_cell_read(x, cells, bind)
    read === nothing || return bind(read)
    _rk_plate_cell_arguments(x, cells, bind)
end
function _rk_plate_cell_arguments(@nospecialize(x::_BRMPreparedExpr), cells, bind=identity)
    reads(@nospecialize(value)) = _rk_plate_cell_reads(value, cells, bind)
    _BRMPreparedExpr(x.callable, _brm_map_operands(reads, x.args),
        _brm_map_operands(reads, x.kwargs))
end
# A whole-value call reads the original cells, including their inner array
# axes. A row-wise callable and a direct distribution argument keep their
# row-aligned representation.
_rk_plate_cell_read(@nospecialize(x::_BRMPreparedExpr), cells, bind) =
    (!isempty(x.args) || !isempty(x.kwargs)) ?
        _rk_plate_cell_read(x.callable, x, cells, bind) : nothing
_rk_plate_cell_read(@nospecialize(callable), @nospecialize(x), cells, bind) =
    _rk_plate_whole_cell_read(callable, x, cells, bind)
_rk_plate_cell_read(::Type{<:Distribution}, @nospecialize(x), cells, bind) = nothing
# `sum.(pred .* x)` and `maximum.(selected)` give one number for each entry of a
# list, and `ifelse.(p .< q, a, b)` one for each comparison of cells. RKPPL has no
# such call in an observation location, and none written as `broadcast(f, …)`, so
# all of it is one read.
_rk_is_one_read(@nospecialize(_callable), _args) = false
_rk_is_one_read(callable::_BRMBroadcastCall, args) =
    _brm_is_cell_call(callable) ? callable.head.column :
    _brm_is_one_of(callable.f, _brm_whole_reductions()) ||
        callable.f === ifelse && any(_rk_compares_cells, _brm_operands(args))
_rk_compares_cells(@nospecialize(_x)) = false
_rk_compares_cells(@nospecialize(x::_BRMPreparedExpr)) =
    _brm_is_cell_call(x.callable) && x.callable.head.numbers
function _rk_plate_whole_cell_read(@nospecialize(callable), @nospecialize(x), cells, bind)
    isempty(x.kwargs) && _rk_rowwise_callable(callable) && return nothing
    any(arg -> _rk_plate_cells_ref(arg, cells) !== nothing, Any[x.args..., x.kwargs...]) ||
        return _rk_is_one_read(callable, x.args) ? _rk_plate_cell_arguments(x, cells) : nothing
    argument(@nospecialize(arg)) = let ref = _rk_plate_cells_ref(arg, cells)
        ref === nothing ? _rk_plate_cell_reads(arg, cells, bind) : ref
    end
    _BRMPreparedExpr(callable, _brm_map_operands(argument, x.args),
        _brm_map_operands(argument, x.kwargs))
end
function _rk_plate_cell_read(::typeof(getindex), @nospecialize(x), cells, bind)
    operands = _brm_operands(x.args)
    ref = _rk_plate_cells_ref(first(operands), cells)
    ref === nothing && return nothing
    rest = Any[_rk_plate_cell_reads(operand, cells, bind) for operand in operands[2:end]]
    _BRMPreparedExpr(getindex, (ref, rest...), x.kwargs)
end
function _rk_plate_cell_read(::typeof(sum), @nospecialize(x), cells, bind)
    length(x.args) == 1 && isempty(x.kwargs) ||
        return _rk_plate_whole_cell_read(sum, x, cells, bind)
    inner = only(x.args)
    ref = _rk_plate_cells_ref(inner, cells)
    ref === nothing || return _BRMPreparedExpr(sum, (ref,), x.kwargs)
    inner isa _BRMPreparedExpr && isempty(inner.kwargs) || return nothing
    selected = _rk_plate_cell_read(inner.callable, inner, cells, bind)
    selected === nothing ? nothing : _BRMPreparedExpr(sum, (selected,), x.kwargs)
end
_rk_plate_cells_ref(@nospecialize(x), cells) = nothing
_rk_plate_cells_ref(x::_BRMPreparedRef, cells) =
    haskey(cells, x.name) ? _BRMPreparedRef(cells[x.name], x.axis) : nothing
# An observation argument's read becomes a graph value of its own.
function _rk_plate_cell_value!(statements, bindings, taken, read)
    name = _rk_ast_fresh_name("plate_read", taken)
    push!(statements, Expr(:(=), name, _rk_value_expr!(bindings, read, taken)))
    _BRMPreparedRef(name, :whole)
end

# An in-cell observation's response as its cells are read. An empty column
# whose element type is erased (`Any[]`, which `DataColumn` cannot narrow) has
# no cells to say what they hold; the cell's law does. It is read as an empty
# column of the arrays that law observes per cell, of the law's value type, as
# the same empty data written typed would be: a matrix per cell for a
# matrix-variate law, otherwise a vector (a vector event, or an array of scalar
# draws), of `Int` for a discrete law and `Float64` otherwise. The plate then
# runs zero cells over concretely typed data: zero likelihood, the priors kept,
# and a type-stable program for native reverse AD.
_rk_cell_response_values(values, callable) = values
function _rk_cell_response_values(values::AbstractVector{Any}, callable)
    isempty(values) || return values
    type = brm_distribution_type(callable)
    law = type isa Type && type <: Distribution
    T = law && type <: Distribution{<:VariateForm,Discrete} ? Int : Float64
    (law && type <: Distribution{Matrixvariate} ? Matrix{T} : Vector{T})[]
end

# Whether a flattened in-cell observation's response holds one value per cell
# (a totals cell's `total[i]`), read from the response's own port.
_rk_kernel_scalar_response(kernel, observation) =
    get(kernel.columns, observation.input.source, nothing) isa AbstractVector{<:Real}

# The kernel's value is its subject cells; formula terms read them
# concatenated, a per-subject observation reads them cell by cell. The cell's
# plate also writes every in-cell observation argument the observations read
# per subject: a per-subject observation reads it cell by cell, a flattened one
# reads one value per response row. Each other indexed output in
# `graph_outputs` is collected the same way, as a graph value of its own name;
# RKPPL runs it only in a query that reads it.
function _rk_emit_value_assignment!(defs, statements, bindings, taken,
        kernel::_RKPreparedKernelAssignment; arguments=nothing, coordinates=nothing,
        graph_outputs=(), cell_sources=Dict{Symbol,Symbol}(), documentation=(),
        scalar_parameters=Set{Symbol}(), laws=nothing, omitted=Dict{Symbol,_RKNestedObservation}())
    arguments === nothing || (kernel = _rk_kernel_with_arguments(kernel, arguments))
    kernel = _rk_kernel_input_cells(kernel, cell_sources)
    # Collect the requested outputs in addition to the cell's own declarations.
    outputs, after = kernel.collected === nothing ? (Any[], Any[]) : (
        Any[(kernel.cells, kernel.collected)],
        Any[Expr(:(=), kernel.name, _rk_flatten_cells!(defs, taken, kernel.cells))])
    for output in graph_outputs
        cells = _rk_ast_fresh_name(string(output, "_cells"), taken)
        push!(outputs, (cells, output))
        push!(after, Expr(:(=), output, _rk_flatten_cells!(defs, taken, cells)))
    end
    design_axis = nothing
    for observation in kernel.observations
        if kernel.cell_column === nothing && observation.input.kind === :element &&
                haskey(omitted, observation.source)
            nested = omitted[observation.source]
            design_axis = (; source=get(cell_sources, nested.axis, nested.axis),
                kind=nested.first_axis ? :first_axis : :element)
        end
        named = Any[zip(observation.argument_names, observation.arguments)...]
        append!(named, ((entry.name, entry.expression) for entry in observation.bounds))
        observation.weight === nothing ||
            push!(named, (observation.weight_name, observation.weight))
        for (name, argument) in named
            if observation.nested
                # Each cell broadcasts against its own response array.
                route = _rk_kernel_cell_argument(kernel, name, argument)
                if route.route === :plate
                    push!(outputs, (name, argument))
                elseif route.route === :value
                    push!(after, Expr(:(=), name,
                        _rk_kernel_bind_calls(argument, kernel.scope, bindings, taken; defs)))
                end
                continue
            end
            if _rk_kernel_scalar_response(kernel, observation)
                # One response value per cell: the cells are the argument's
                # values, observed as they are, so RK attributes response row
                # `j` to cell `j` and a cell query computes that cell alone.
                push!(outputs, (name, argument))
                continue
            end
            cells = _rk_ast_fresh_name(string(name, "_cells"), taken)
            push!(outputs, (cells, Expr(:call, :.*,
                Expr(:call, :ones, Expr(:call, :length, observation.param)), argument)))
            push!(after, Expr(:(=), name, _rk_flatten_cells!(defs, taken, cells)))
        end
    end
    _rk_emit_kernel_plate!(statements, bindings, taken, kernel, outputs;
        rendered=arguments === nothing ? () : arguments.outputs, defs, coordinates,
        documentation, scalar_parameters, laws, design_axis)
    append!(statements, after)
end

# An indexed input from an earlier plate reads that plate's complete cell,
# including its inner vector axis. The flattened name remains available to
# formula expressions; it cannot stand in for `output[i]` in another cell.
function _rk_kernel_input_cells(kernel::_RKPreparedKernelAssignment, cells)
    inputs = map(kernel.inputs) do input
        input.kind === :element && haskey(cells, input.source) ?
            merge(input, (; source=cells[input.source])) : input
    end
    _RKPreparedKernelAssignment(kernel.name, kernel.params, kernel.body,
        kernel.collected, kernel.scope, inputs, kernel.globals, kernel.columns,
        kernel.group_values, kernel.observations, kernel.cells,
        kernel.scan_observed, kernel.cell_column, kernel.outputs)
end

_rk_observation_input_cells(observation, cells) = observation
function _rk_observation_input_cells(observation::_RKNestedObservation, cells)
    axis = get(cells, observation.axis, observation.axis)
    _RKNestedObservation(observation.observation, Dict{Symbol,Symbol}(
        name => get(cells, source, source) for (name, source) in observation.cells),
        axis, observation.first_axis)
end

# A per-subject observation reads its kernel's cells entry by entry, and RK's
# cell query runs the kernel's plate at one subject only while every reader of
# those cells reads them at that subject. RKPPL lowers a law argument computed
# from per-subject values (`addprop(pred, a, b)`, `pred - offset`) as a
# separate plate that reads them whole, so such an argument is computed in the
# kernel's plate instead, as an in-cell observation's arguments are, and the
# observation reads it cell by cell. In the plate the kernel's own value is
# bound once, and each per-subject data column the argument reads is one more
# input read at the subject. An argument reading several kernels, or a shared
# name the cell also binds, keeps its place in the observation.
function _rk_nested_kernel_arguments(plan, bindings, taken)
    kernels = Dict{Symbol,_RKPreparedKernelAssignment}(a.name => a
        for a in _brm_statements(plan.assignments) if a isa _RKPreparedKernelAssignment)
    homes = Dict{Symbol,Any}()
    reads = Dict{Symbol,Dict{Int,Symbol}}()
    omitted = Dict{Symbol,_RKNestedObservation}()
    for observation in _brm_statements(plan.observations)
        observation isa _RKNestedObservation || continue
        _rk_omitted_column(observation.response) && (omitted[observation.name] = observation)
        law = _rk_observation_law(observation)
        law isa _BRMPreparedExpr || continue
        owners = sort!([n for n in keys(observation.cells) if haskey(kernels, n)])
        isempty(owners) && continue
        positions = law.callable === LocationScale ? (1, 2) : eachindex(law.args)
        for k in positions
            argument = law.args[k]
            argument isa _BRMPreparedExpr || continue
            names = _rk_prepared_refs!(Set{Symbol}(), argument)
            owned = filter(n -> haskey(kernels, n), names)
            data = filter(n -> haskey(observation.cells, n) && !haskey(kernels, n), names)
            isempty(owned) && isempty(data) && continue
            length(owned) > 1 && continue
            home = isempty(owned) ? first(owners) : only(owned)
            kernel = kernels[home]
            state = get!(homes, home) do
                locals = Set{Symbol}(kernel.params)
                foreach(statement -> _rk_source_outputs!(locals, statement), kernel.body)
                value = kernel.collected isa Symbol && kernel.collected in locals ?
                    kernel.collected :
                    _rk_ast_fresh_name(string(home, "_value"), union(taken, locals))
                (; value, locals, params=Symbol[], inputs=Any[], outputs=Any[],
                    sources=Dict{Symbol,Symbol}())
            end
            isdisjoint(setdiff(names, owned, data), state.locals) || continue
            renames = Dict{Symbol,Any}(home => state.value)
            for n in data
                source = observation.cells[n]
                renames[n] = get!(state.sources, source) do
                    param = _rk_ast_fresh_name(string(source, "_cell"),
                        union(taken, state.locals, state.params))
                    push!(state.params, param)
                    push!(state.inputs, (; source, kind=:element, rows=nothing, column=nothing))
                    param
                end
            end
            name = _rk_ast_fresh_name(string(home, "_argument_", observation.name, "_", k), taken)
            push!(state.outputs, (name, _rk_kernel_cell_reads(
                _rk_value_expr!(bindings, argument, taken), renames)))
            get!(reads, observation.name, Dict{Int,Symbol}())[k] = name
        end
    end
    (; kernels=homes, reads, omitted)
end

# The law a value-plan observation is emitted from (a bounded response's base
# law), and the names its prepared values read.
_rk_observation_law(observation) = observation.modifier === nothing ?
    observation.distribution : _brm_prepare_expr(observation.modifier.base)
_rk_prepared_refs!(names, value) = names
_rk_prepared_refs!(names, value::_BRMPreparedRef) = push!(names, value.name)
function _rk_prepared_refs!(names, value::_BRMPreparedExpr)
    foreach(arg -> _rk_prepared_refs!(names, arg), value.args)
    foreach(arg -> _rk_prepared_refs!(names, arg), values(value.kwargs))
    names
end

# The observation as it reads its hoisted arguments: each by its kernel output,
# cell by cell.
function _rk_nested_observation_reads(observation, distribution, reads)
    hoisted = get(reads, observation.name, nothing)
    hoisted === nothing && return observation, distribution
    args = Tuple(haskey(hoisted, k) ? _BRMPreparedRef(hoisted[k], :whole) : argument
        for (k, argument) in enumerate(distribution.args))
    cells = merge(observation.cells, Dict{Symbol,Symbol}(n => n for n in values(hoisted)))
    _RKNestedObservation(observation.observation, cells, observation.axis, observation.first_axis),
        _BRMPreparedExpr(distribution.callable, args, distribution.kwargs)
end

# The names a cell reads: its statements, its collected value and its observations.
function _rk_kernel_reads(kernel::_RKPreparedKernelAssignment)
    reads = Set{Symbol}()
    foreach(statement -> _brm_cell_value_refs!(reads, statement), kernel.body)
    kernel.collected === nothing || _brm_cell_value_refs!(reads, kernel.collected)
    for observation in kernel.observations
        push!(reads, observation.param)
        foreach(argument -> _brm_cell_value_refs!(reads, argument), observation.arguments)
        observation.weight === nothing || _brm_cell_value_refs!(reads, observation.weight)
        foreach(bound -> _brm_cell_value_refs!(reads, bound.expression), observation.bounds)
    end
    reads
end

# The program names a kernel depends on, for the plan's reachability: its own
# dependencies except the positional sources only an omitted response's
# observation reads (a source another kept statement reads stays one).
function _rk_kernel_dependencies(kernel::_RKPreparedKernelAssignment, dependencies)
    reads = _rk_kernel_reads(kernel)
    unread = Set{Symbol}(input.source for (param, input) in zip(kernel.params, kernel.inputs)
        if input.kind !== :first_axis && !(param in reads))
    setdiff!(unread, reads)
    union(setdiff(Set{Symbol}(dependencies), unread), kernel.globals)
end

# The kernel with its value bound to the plate local the hoisted arguments
# read, and the per-subject data they read as more inputs.
function _rk_kernel_with_arguments(kernel::_RKPreparedKernelAssignment, arguments)
    body = kernel.collected === arguments.value ? kernel.body :
        Any[kernel.body..., Expr(:(=), arguments.value, kernel.collected)]
    _RKPreparedKernelAssignment(kernel.name, [kernel.params; arguments.params], body,
        arguments.value, kernel.scope, (kernel.inputs..., arguments.inputs...),
        kernel.globals, kernel.columns, kernel.group_values, kernel.observations,
        kernel.cells, kernel.scan_observed, kernel.cell_column, kernel.outputs)
end

# The names a cell statement binds. Any other statement (an AR(1) submodel call
# observing its response) binds none, and stays with everything it reads.
_rk_cell_statement_writes(statement) = Meta.isexpr(statement, :(=)) ?
    _rk_source_outputs!(Set{Symbol}(), statement) :
    _is_brm_scan(statement) ? _rk_scan_writes(statement) : Set{Symbol}()

# The cell restricted to what `value` reads: the body statements producing
# its names, and the positional inputs and globals those statements read.
# Only an assignment whose every recognized output is unread is left out; any
# other statement is kept with everything it reads.
function _rk_kernel_value_slice(kernel::_RKPreparedKernelAssignment, value)
    needed = _brm_cell_value_refs!(Set{Symbol}(), value)
    body = Any[]
    for statement in Iterators.reverse(kernel.body)
        outputs = _rk_cell_statement_writes(statement)
        !isempty(outputs) && isdisjoint(outputs, needed) && continue
        pushfirst!(body, statement)
        _brm_cell_value_refs!(needed, statement)
    end
    kept = [i for (i, param) in enumerate(kernel.params) if param in needed]
    _RKPreparedKernelAssignment(kernel.name, kernel.params[kept], body, value,
        kernel.scope, kernel.inputs[kept], filter(in(needed), kernel.globals),
        kernel.columns, kernel.group_values, (), kernel.cells, (), kernel.cell_column, ())
end

# The arrays and step locals a `@scan` block writes, and the responses it
# observes (`y[t] ~ …` writes `y`'s entries).
function _rk_scan_writes(scan)
    names = Set{Symbol}()
    for statement in _brm_plate_flat_statements(Any[scan])
        Meta.isexpr(statement, :(=), 2) || isxcall(statement, :~) || continue
        lhs = Meta.isexpr(statement, :(=)) ? first(statement.args) : statement.args[2]
        Meta.isexpr(lhs, :ref) && (lhs = first(lhs.args))
        lhs isa Symbol && push!(names, lhs)
    end
    names
end
