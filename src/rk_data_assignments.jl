# In `x = log.(yp) .+ x` the last x is a raw column, as is a read above
# the assignment. Give those reads a distinct graph input before substitution
# makes the result a DataColumn too. The builder still takes the original names.
struct _RKRawAssignmentInputs <: _BRMRebindPass
    names::Dict{Symbol,Symbol}
    rebuilt::_BRMRebuiltDeclarations
end
function _brm_rebind_value(x::NamedColumn, pass::_RKRawAssignmentInputs)
    payload = parent(x)
    if payload isa DataColumn
        key = get(pass.names, name(x), name(x))
        return key === name(x) ? x : NamedColumn(key, payload)
    end
    payload isa MissingColumn && return x
    # An argument of a component that its caller computes: the name is the
    # component's, what it holds is the caller's.
    payload isa _BRMComponentInput &&
        return NamedColumn(get(pass.names, name(x), name(x)), payload)
    _brm_rebuild_declaration(x, pass, pass.rebuilt)
end
# Keep the constant's fitted outcome while renaming its inputs.
function _brm_rebind_value(x::ExprColumn{typeof(constant)}, pass::_RKRawAssignmentInputs)
    inputs = map(input -> _brm_rebind_value(input, pass), Base.tail(getargs(x)))
    ExprColumn(constant, first(getargs(x)), inputs...)
end
# The graph input of each data field whose name an assignment reuses
# (`x => :x_raw`).
Base.@nospecializeinfer function _rk_raw_assignment_names(@nospecialize(brmi::BRMI))
    names = Dict{Symbol,Symbol}()
    assigned = Symbol[]
    for (key, op) in _brm_operation_entries(brmi)
        assignment = _brm_assignment_column(op)
        assignment === nothing && continue
        _brm_is_constant_declaration(parent(assignment)) || push!(assigned, key)
    end
    isempty(assigned) && return names
    raw = Dict{Symbol,Any}()
    seen = _BRMVisitedDeclarations()
    for op in _brm_operation_values(brmi)
        _rk_raw_data_columns!(raw, op, seen)
    end
    filter!(key -> haskey(raw, key), assigned)
    isempty(assigned) && return names
    taken = union!(Set{Symbol}(_brm_operation_names(brmi)), keys(raw))
    foreach(key -> names[key] = _rk_ast_fresh_name(string(key, "_raw"), taken), assigned)
    names
end
Base.@nospecializeinfer function _rk_separate_assignment_inputs(@nospecialize(brmi::BRMI))
    names = _rk_raw_assignment_names(brmi)
    isempty(names) && return brmi
    _brm_rebind_brmi(brmi, _RKRawAssignmentInputs(names, _BRMRebuiltDeclarations()))
end
# The same for one call of a component, on either backend: the submodel takes
# each argument its body assigns to as `v_raw`, whether the call passes a column,
# a number or a model value. One name for both would leave the body reading the
# argument where it names the result.
function _brm_separate_component_inputs(component::BRMComponent, @nospecialize(instance::BRMI))
    names = Dict{Symbol,Symbol}()
    taken = union!(Set{Symbol}(component.inputs), _brm_operation_names(instance))
    for input in component.inputs
        _brm_has_operation(instance, input) &&
            !isnothing(_brm_assignment_column(_brm_operation(instance, input))) || continue
        names[input] = _rk_ast_fresh_name(string(input, "_raw"), taken)
    end
    isempty(names) && return instance, component.inputs
    _brm_rebind_brmi(instance, _RKRawAssignmentInputs(names, _BRMRebuiltDeclarations())),
        map(input -> get(names, input, input), component.inputs)
end

# A data-only assignment (`_brm_resolve_data_assignments`, user decision
# `1tb1jrg`) is planned as a data column, so every site that reads a raw column
# reads it. The graph then computes it from its own inputs: each one the
# program reads becomes a definition of its right-hand side, which
# `_rk_source_data_columns` leaves unbound, so a design binds only raw columns.
# A fit read off one (`standardize(tt)`) reads a fit-role twin defined over its
# inputs' fit-role copies (`tt_fit = f(t_fit)`), and a `constant(...)` its
# right-hand side reads is computed from fit-role copies of the constant's
# inputs, so a replay freezes both at their fitted values
# (`_rk_fitted_definitions`). The structural emitter writes these definitions
# first, in this order (`:_rk_data_assignment`).
# `scalar_constants=false` writes a scalar field a constant reads into the program
# as its value. A set of input names does so for those inputs alone.
function _rk_attach_data_assignments!(plan, @nospecialize(assignments),
        @nospecialize(constants);
        scalar_constants::Union{Bool,AbstractSet{Symbol}}=true)
    isempty(assignments) && return plan
    _rk_attach_data_assignments!(_rk_regression(plan).derived, plan.columns,
        _rk_plan_taken(plan), assignments, constants; scalar_constants)
    plan
end
_rk_scalar_constant(scalar::Bool, _input) = scalar
_rk_scalar_constant(literal::AbstractSet{Symbol}, input) =
    !(input isa NamedColumn && name(input) in literal)

_rk_plan_taken(plan::_RKStructuralPlan) = union!(Set{Symbol}(keys(plan.columns)),
    keys(_rk_input_bindings(plan)), keys(_rk_generated_inputs(plan)),
    (d.name for d in plan.derived), (p.name for p in _brm_statements(plan.parameters)),
    (p.name for p in _brm_statements(plan.predictors)), (a.name for a in _brm_statements(plan.assignments)),
    (v.name for v in plan.vector_parameters),
    (first(binding) for binding in _rk_extent_bindings(plan)))
_rk_plan_taken(plan::_RKValuePlan) = union!(_rk_plan_taken(plan.regression),
    keys(plan.columns), (a.name for a in _brm_statements(plan.assignments)))

function _rk_attach_data_assignments!(derived::Vector{_RKDerivedSpec}, columns,
        taken::Set{Symbol}, @nospecialize(assignments), @nospecialize(constants);
        scalar_constants::Union{Bool,AbstractSet{Symbol}}=true)
    # An observed literal (`target = 0.0`, then `target ~ …`) reads nothing the
    # graph could compute it from: it is bound as the data it is.
    assignments = Any[a for a in _brm_statements(assignments) if !isempty(a.inputs)]
    constants = _brm_statements(constants)
    by_name = Dict{Symbol,Any}(a.name => a for a in assignments)
    constant_nodes = Dict{Symbol,Any}(c.name => c.node for c in constants)
    constant_values = Dict{Symbol,Any}(c.name => c.value for c in constants)
    reads(name) = (input for input in by_name[name].inputs if haskey(by_name, input))
    closure(roots) = let found = Set{Symbol}()
        visit(name) = name in found || (push!(found, name); foreach(visit, reads(name)))
        foreach(visit, roots)
        found
    end
    # The assignments the program reads, directly or through a fit.
    twinned = closure(t for spec in derived
        if Meta.isexpr(spec.expression, :_rk_fit_input)
        for t in (_rk_fit_twinned(spec.label),) if t !== nothing && haskey(by_name, t))
    needed = union(closure(a.name for a in assignments if haskey(columns, a.name)), twinned)
    isempty(needed) && return
    order = Symbol[]
    place(name) = name in order ||
        (foreach(place, reads(name)); push!(order, name))
    foreach(place, (a.name for a in assignments if a.name in needed))

    raw = Dict{Symbol,Any}()
    used_constants = Symbol[]
    lowered = Dict(name => _rk_lower_data_assignment(by_name[name].node, by_name,
        constant_nodes, raw, used_constants) for name in order)
    # A masked HSGP already defines its numeric axis from a raw source. An
    # authored assignment supplies that source, preserving its missing values
    # for validation and for other assignments that read it. Defining the axis
    # a second time would both lose that distinction and violate single assignment.
    masked = Dict(spec.name => spec.expression.args[2] for spec in derived
        if haskey(by_name, spec.name) && Meta.isexpr(spec.expression, :_rk_data_preparation) &&
            first(spec.expression.args) === :brm_hsgp_masked_axis)
    live(x::Symbol) = get(masked, x, x)
    live(x::Expr) = Expr(x.head, map(live, x.args)...)
    live(x) = x
    # Every constant first: it reads fit-role inputs alone.
    for key in unique(used_constants)
        node = constant_nodes[key]
        spec = first(getargs(node))
        inputs = map(input -> _rk_constant_fit_input!(derived, columns, taken, input;
                scalar=_rk_scalar_constant(scalar_constants, input)), Base.tail(getargs(node)))
        evaluate = _RKConstantEvaluator(key, spec.evaluate, constant_values[key])
        push!(derived, _RKDerivedSpec(key, Expr(:_rk_data_assignment,
            Expr(:call, _rk_whole_call(evaluate, length(inputs), ()), inputs...)), key))
    end
    for (key, value) in raw
        value isa AbstractArray && !haskey(columns, key) && (columns[key] = value)
    end
    # A fit-role twin reads the fit-role copy of every column and assignment.
    fit_twins = Dict{Symbol,Symbol}()
    twin(x::Symbol) = haskey(fit_twins, x) ? fit_twins[x] :
        !haskey(raw, x) ? x :
        raw[x] isa AbstractArray ?
            _rk_fit_input!(derived, columns, taken, x, _brm_fit_input_source(x, raw[x])) :
        _rk_fit_scalar!(derived, columns, taken, x, raw[x])
    twin(x::Expr) = Expr(x.head, map(twin, x.args)...)
    twin(x) = x
    # A formula term's column of the same name is planned already.
    for spec in derived
        spec.name in order && !Meta.isexpr(spec.expression,
            (:_rk_data_assignment, :_rk_data_preparation, :_rk_fit_input)) &&
            _brm_generated_name_taken("RK backend", spec.name)
    end
    for name in order
        push!(derived, _RKDerivedSpec(live(name),
            Expr(:_rk_data_assignment, live(lowered[name])), name))
        name in twinned || continue
        label = _rk_fit_label(name)
        index = findfirst(spec -> spec.label === label, derived)
        twin_name = index === nothing ? _rk_fit_name!(derived, columns, taken, name) :
            derived[index].name
        index === nothing || deleteat!(derived, index)
        raw_twin = haskey(masked, name) ?
            _rk_mint_generated!(taken, columns, string(masked[name], "_fit")) : twin_name
        push!(derived, _RKDerivedSpec(raw_twin,
            Expr(:_rk_data_assignment, twin(lowered[name])),
            haskey(masked, name) ? _rk_fit_label(masked[name]) : label))
        raw_twin === twin_name || push!(derived, _RKDerivedSpec(twin_name,
            Expr(:_rk_data_preparation, :brm_hsgp_masked_axis, raw_twin), label))
        fit_twins[name] = raw_twin
    end
    nothing
end

# What a prior reads from a data array is an input of the program, and the graph
# computes the prior's value from it (user principles `0ikeidi` and `0pde95i`). An
# array only priors read is the generated input `prior_input_m`, defined as
# `prior_m = copy(prior_input_m)` (as a known correlation's factor), and a reduction
# of it is a definition over that (`prior_sum_m = sum(prior_m)`). A frozen replay
# compares the input beside the program (`_rk_generated_statements`). A design
# column a prior reads is read from its fit-role copy, as `standardize(x)`'s anchors
# are (`prior_mean_x = mean(x_fit)`, `prior_x = copy(x_fit)`): a replay on other rows
# and a prediction design keep the fit's value, and a fitted state holds what the
# graph computes from it, as `frozen_values` record it.
# An absent response has an array type for binding. Its values come from the
# model, so a prior reading it must keep the original expression.
function _rk_data_array(name::Symbol, data::AbstractDict)
    value = get(data, name, nothing)
    value isa AbstractArray{<:Real} && !(value isa _BRMAbsentResponse)
end
_rk_prior_summary_name(reduction, source::Symbol) = Symbol(:prior_, nameof(reduction), :_, source)
_rk_prior_array_name(source::Symbol) = Symbol(:prior_, source)
_rk_prior_array_input(source::Symbol) = Symbol(:prior_input_, source)

# The data array a reduction summarizes, or `nothing`.
_rk_prior_summary_source(node::_BRMPreparedExpr, data) =
    node.callable in _RK_ASSIGNMENT_REDUCTIONS && length(node.args) == 1 &&
        only(node.args) isa _BRMPreparedRef && _rk_data_array(only(node.args).name, data) ?
    only(node.args).name : nothing

# A prior's expression as the program reads it.
_rk_prior_read_expr(node, _data) = node
_rk_prior_read_expr(node::_BRMPreparedRef, data) = _rk_data_array(node.name, data) ?
    _BRMPreparedRef(_rk_prior_array_name(node.name), node.axis) : node
function _rk_prior_read_expr(node::_BRMPreparedExpr, data)
    source = _rk_prior_summary_source(node, data)
    source === nothing || return _BRMPreparedRef(
        _rk_prior_summary_name(node.callable, source), :scalar)
    _BRMPreparedExpr(node.callable, map(arg -> _rk_prior_read_expr(arg, data), node.args),
        node.kwargs)
end

# Resolving tt = t .+ t2 replaces tt by a column for planning. Keep its
# original inputs so a prior on mean(t) still reads the training t when
# the predictor uses tt. The graph computes tt from the current rows.
Base.@nospecializeinfer function _rk_prepare_program(@nospecialize(brmi::BRMI),
        @nospecialize(assignments))
    context = _brm_backend_context(brmi; retain_mm_sources=true)
    if !isempty(assignments)
        inputs = Dict{Symbol,Set{Symbol}}()
        for assignment in assignments
            inputs[assignment.name] = assignment.inputs
        end
        context.prepass[:data_assignment_inputs] = inputs
    end
    _brm_prepare_program(brmi; context)
end

# The data a statement other than a prior reads: what a design supplies. A route's
# columns cannot tell, since the value route binds whatever a prior reads as well.
function _rk_design_reads(prepared)
    design = union!(Set{Symbol}(observation.name for observation in _brm_statements(prepared.observations)),
        (dependency for op in prepared.program.operations if op.role !== :parameter
            for dependency in op.dependencies))
    inputs = get(prepared.context.prepass, :data_assignment_inputs, nothing)
    inputs === nothing && return design
    replay = _brm_frozen_replay()
    pending = [name for name in keys(inputs) if name in design]
    while !isempty(pending)
        for source in inputs[pop!(pending)]
            source in design && continue
            # Earlier exports recorded indirect sources as checked prior
            # inputs. Keep their original spelling and value check.
            replay !== nothing && replay.fits !== nothing &&
                haskey(replay.fits, (:prior_input, source)) && continue
            push!(design, source)
            haskey(inputs, source) && push!(pending, source)
        end
    end
    design
end

# Defines what the priors as authored read from data arrays in `derived`, whose
# data assignments the emitter writes first, and returns the generated inputs, each
# with the data array it copies.
function _rk_prior_read_values!(derived, columns, inputs, taken, prepared, data::AbstractDict, population_priors)
    arrays, summaries = Set{Symbol}(), Dict{Symbol,Tuple{Any,Symbol}}()
    law_inputs = Set{Symbol}()
    for parameter in _brm_statements(prepared.parameters)
        prior = parameter.prior
        _rk_collect_prior_reads!(arrays, summaries, prior, data)
        # A declaration's leading arguments size its vector or matrix. Only
        # the last argument is the law. An input may serve both purposes.
        declared = prior isa _BRMPreparedExpr &&
            (prior.callable === _brm_vector_prior || prior.callable isa _BRMMatrixMarker)
        _brm_prepared_references!(law_inputs, declared ? last(prior.args) : prior)
    end
    refs = Set(arg.args[1] for prior in population_priors for arg in prior.args
        if Meta.isexpr(arg, :ref, 2))
    for source in keys(data)
        _rk_prior_array_name(source) in refs || continue
        push!(arrays, source)
        push!(law_inputs, source)
    end
    isempty(arrays) && isempty(summaries) && return Dict{Symbol,Any}()
    design = _rk_design_reads(prepared)
    # A reduction of an array only priors read sums the array's definition.
    for (_reduction, source) in Base.values(summaries)
        source in design || push!(arrays, source)
    end
    # The fit copy of prior_z and the prior's copy of z_fit would both
    # be prior_z_fit. Give the fit input a fresh name in that case.
    union!(taken, keys(summaries))
    for source in arrays
        push!(taken, _rk_prior_array_name(source))
        source in design || push!(taken, _rk_prior_array_input(source))
    end
    function fit_copy(source)
        value = _brm_fit_input_source(source, data[source])
        _rk_fit_input!(derived, value isa AbstractVector ? columns : inputs, taken, source, value)
    end
    values, generated = Dict{Symbol,Any}(), Symbol[]
    for source in sort!(collect(arrays); by=string)
        name = _rk_prior_array_name(source)
        operand = if source in design
            fit_copy(source)
        else
            input = _rk_prior_array_input(source)
            # Keep the generated copy for the whole program. If only an
            # extent reads the array, the copy can stay fitted while the
            # declaration takes its size from the current window.
            checked = source in law_inputs
            value = checked ? data[source] : _brm_fit_input_source(source, data[source])
            values[input] = (; source, value, checked)
            push!(generated, input)
            input
        end
        push!(generated, name)
        push!(derived, _RKDerivedSpec(name,
            Expr(:_rk_data_assignment, Expr(:call, :copy, operand)), name))
    end
    for name in sort!(collect(keys(summaries)); by=string)
        reduction, source = summaries[name]
        operand = source in design ? fit_copy(source) : _rk_prior_array_name(source)
        push!(generated, name)
        push!(derived, _RKDerivedSpec(name, Expr(:_rk_data_assignment,
            Expr(:call, _rk_whole_call(reduction, 1, ()), operand)), name))
    end
    for name in generated
        haskey(data, name) || haskey(prepared.source_operations, name) || continue
        error("RK backend: a prior reads a data array through the generated name " *
            "`$name`, which the model also uses; rename that field or declaration")
    end
    values
end
_rk_collect_prior_reads!(_arrays, _summaries, _node, _data) = nothing
function _rk_collect_prior_reads!(arrays, _summaries, node::_BRMPreparedRef, data)
    _rk_data_array(node.name, data) && push!(arrays, node.name)
    nothing
end
function _rk_collect_prior_reads!(arrays, summaries, node::_BRMPreparedExpr, data)
    source = _rk_prior_summary_source(node, data)
    if source !== nothing
        summaries[_rk_prior_summary_name(node.callable, source)] = (node.callable, source)
        return nothing
    end
    foreach(arg -> _rk_collect_prior_reads!(arrays, summaries, arg, data), node.args)
    foreach(arg -> _rk_collect_prior_reads!(arrays, summaries, arg, data),
        Base.values(node.kwargs))
    nothing
end

# The data arrays only a prior reads, which travel with the fit's scalars: a replay
# or a fitted state rebuilds its prior from them. A design column a prior reads is
# a fit-role input instead, whose fitted values the state records.
_rk_prior_arrays(_plan, _training) = Dict{Symbol,Any}()
_rk_prior_arrays(plan::_RKValuePlan, training) = _rk_prior_arrays(plan.regression, training)
_rk_prior_arrays(plan::_RKStructuralPlan, training) = Dict{Symbol,Any}(
    entry.source => deepcopy(training[entry.source])
    for entry in Base.values(plan.prior_reads) if haskey(training, entry.source))

# A data scalar a statement reads by name is a bound input of the program
# (`_RKStructuralPlan.inputs`, user principle `0ikeidi`). What else a prior reads
# by name has no such input: an assignment holding a literal (`rate = 1.7`) folded
# out of the plan, or a data vector, whose whole value a component's prior reads
# (`b ~ brm_group_effects(g, v[1])`). Define those in the main block: such a value
# stays in the fitted program, no design binds it, and a replay that changes it
# fails the program identity check. The value plan binds its columns instead
# (`_brm_rk_value_plan`).
_rk_define_read_scalars!(plan, _known) = plan
function _rk_define_read_scalars!(plan::_RKStructuralPlan, known)
    (; consts, aliases, parameters, assignments, data) = known
    # Whether a statement reads one by name takes an emission to tell. A model
    # all of whose data are columns or inputs, with no folded assignment, has
    # none. Prior dependencies cannot decide it: they omit an R2D2 `reference_scale`.
    candidate(name) = !haskey(plan.columns, name) && !haskey(plan.inputs, name) &&
        (haskey(consts, name) || haskey(aliases, name) || haskey(data, name))
    any(candidate, Iterators.flatten((keys(consts), keys(aliases), keys(data)))) ||
        return plan
    emitted = _rk_emit_ast(plan)
    main = emitted.main
    defined = Set{Symbol}(keys(plan.columns))
    union!(defined, (first(binding) for binding in _rk_extent_bindings(plan)))
    for statement in main.args
        _rk_source_assignments!(defined, statement)
        _rk_source_outputs!(defined, statement)
    end
    reads = _rk_program_value_reads(emitted)
    for name in sort!(collect(setdiff(reads, defined)); by=string)
        candidate(name) || continue
        expression = if haskey(consts, name) || haskey(aliases, name)
            _, value = _rk_resolve_use_ref(name, consts, aliases, parameters,
                assignments, "assignment `$name`")
            value isa Symbol ? _BRMPreparedRef(value, :scalar) : value
        else
            value = data[name]
            value isa AbstractVector{<:Real} || error(
                "RK backend: a random-effect or term prior reads data field " *
                "`$name`, a $(typeof(value)); its inputs must be numeric scalars " *
                "or numeric vectors")
            collect(value)
        end
        push!(plan.assignments, _RKAssignmentSpec(name, expression, name))
    end
    plan
end

# The names a program reads as values: its main block's, and its submodels' free
# reads.
function _rk_program_value_reads(emitted)
    reads = _rk_value_reads!(Set{Symbol}(), emitted.main)
    foreach(definition -> _rk_free_reads!(reads, definition), emitted.defs)
    reads
end

# What a submodel reads from its caller: a block's law reads a prior's input
# freely (`_RKBlockBody`), so it is neither an argument nor a local of the block.
# A `@kernel` or an ordinary function reads only what it is passed.
function _rk_free_reads!(names, definition)
    _rk_source_definition(definition).kind === :rkppl || return names
    (; parameters, statements) = _rk_definition_parts(definition)
    locals = _rk_source_symbols!(Set{Symbol}(), collect(Any, parameters))
    _rk_source_assignments!(locals, statements)
    _rk_source_outputs!(locals, statements)
    union!(names, setdiff(_rk_value_reads!(Set{Symbol}(), statements), locals))
end

# The names a statement reads as values: not call heads, keyword names or the
# targets of `=` and `~`. A data scalar may share its name with a callee.
_rk_value_reads!(names, _value) = names
_rk_value_reads!(names, value::Symbol) = push!(names, value)
function _rk_value_reads!(names, value::Expr)
    skip = value.head === :call && first(value.args) in (:~, :.~) ? 2 :
        value.head in (:call, :(=), :kw, :., :macrocall) ? 1 : 0
    foreach(arg -> _rk_value_reads!(names, arg), value.args[skip+1:end])
    names
end

# A right-hand side with the model-scope semantics of `_rk_value_expr!`:
# arithmetic, comparisons and built-in math per element, indexing and vector
# literals as written, any other call on whole arrays. A data column, another
# data-only assignment and a numeric scalar data field are read by name.
_rk_lower_data_assignment(x, _assignments, _constants, _raw, _used) = x
# The whole dimension of an index, `d[:, 2]`, as written.
_rk_lower_data_assignment(::Colon, _assignments, _constants, _raw, _used) = :(:)
function _rk_lower_data_assignment(x::NamedColumn, assignments, constants, raw, used)
    key = name(x)
    key === :end && return key
    backing = parent(x)
    value = _brm_julia_data(x)
    if !isnothing(value)
        haskey(constants, key) && (push!(used, key); return key)
        value isa AbstractArray || _rk_scalar_value(value) || return value
        raw[key] = value
        return key
    end
    backing isa ExprColumn{typeof(assign)} || error(
        "RK backend: internal: data-only assignment reads `$key`, which is not data")
    haskey(assignments, key) && return key
    # A scalar assignment (`m = mean(x)`) or a literal (`n = 3`) is not a data
    # column: it is computed where it is read, so a design recomputes it too.
    _rk_lower_data_assignment(last(getargs(backing, 2)), assignments, constants, raw, used)
end
function _rk_lower_data_assignment(@nospecialize(x::ExprColumn), assignments, constants, raw, used)
    lower(arg) = _rk_lower_data_assignment(arg, assignments, constants, raw, used)
    f = getf(x)
    operands = _brm_operands(getargs(x))
    f === getindex && (operands = _rk_end_positions(operands))
    args = Any[lower(arg) for arg in operands]
    kwargs = getkwargs(x)
    if isempty(kwargs)
        f === getindex && return Expr(:ref, args...)
        f === _rk_range && return Expr(:call, :(:), args...)
        f === Base.vect && return Expr(:vect, args...)
        # Negation of data is `-x`: RKPPL admits the dotted `.-` as
        # subtraction only. No derivative reads data, so unlike a model value
        # (`_rk_value_expr!`) it need not fuse with the calls around it.
        f === (-) && length(args) == 1 && return Expr(:call, :-, only(args))
        haskey(_RK_DERIVED_BINOPS, f) && return Expr(:call, _RK_DERIVED_BINOPS[f], args...)
        haskey(_RK_DERIVED_CMP, f) && return Expr(:call, _RK_DERIVED_CMP[f], args...)
        haskey(_RK_DERIVED_MATH, f) && return _rk_ast_dotted(_RK_DERIVED_MATH[f], args...)
    end
    Expr(:call, _rk_whole_call(f, length(args), Tuple(keys(kwargs))), args...,
        Any[lower(value) for value in _brm_operands(kwargs)]...)
end

# A call on whole arrays: no input broadcasts (`_rk_ast_data_expr!`).
_rk_whole_call(f, npos::Int, keywords::Tuple) =
    _RKDataCall(f, npos, keywords, ntuple(_ -> false, npos + length(keywords)))

# One input of a constant computed in the graph: the fit-role copy of a column or
# of a numeric scalar field (the training value on a frozen replay), any other
# field's fitted value, or a builder-scope value. The scalar is data, so one
# program, and the kernel construction RKPPL stores for it, serves every value
# (RKPPL's `KernelBuildCache` takes a number in the source as part of the program).
_rk_constant_fit_input!(_derived, _columns, _taken, input::_BRMConstantScopeValue; scalar) =
    input.value
function _rk_constant_fit_input!(derived, columns, taken, input::NamedColumn; scalar::Bool)
    key = name(input)
    backing = parent(input)
    # A replay that does not carry the input restores the constant's fitted
    # value without reading it.
    values = backing isa DataColumn ? parent(backing) : Float64[]
    values = _brm_fit_input_source(key, values)
    scalar && _rk_scalar_value(values) && return _rk_fit_scalar!(derived, columns, taken, key, values)
    values isa AbstractVector || return values
    _rk_fit_input!(derived, columns, taken, key, values)
end

# The constants of a plan that read scalar fields as data, each with the value of
# those fit-role inputs by name.
function _rk_constant_scalar_inputs(plan)
    inputs = Dict{Symbol,Dict{Symbol,Any}}()
    derived = _rk_regression(plan).derived
    fitted = Dict{Symbol,Any}(spec.name => only(spec.expression.args) for spec in derived
        if Meta.isexpr(spec.expression, :_rk_fit_input, 1))
    for spec in derived
        Meta.isexpr(spec.expression, :_rk_data_assignment, 1) || continue
        call = only(spec.expression.args)
        Meta.isexpr(call, :call) && first(call.args) isa _RKDataCall &&
            first(call.args).callable isa _RKConstantEvaluator || continue
        scalars = Dict{Symbol,Any}(first(arg.args) => only(fitted[first(arg.args)])
            for arg in Iterators.drop(call.args, 1) if _rk_fit_scalar_read(arg))
        isempty(scalars) || (inputs[spec.name] = scalars)
    end
    inputs
end
_rk_fit_scalar_read(_x) = false
_rk_fit_scalar_read(x::Expr) = Meta.isexpr(x, :ref, 2) && first(x.args) isa Symbol &&
    last(x.args) === 1

# `emitted`, the program of `plan`, as an earlier BRM wrote it: each scalar
# field a constant reads as its value instead of as data. A saved fit of that
# spelling is compared with it (`_rk_recognised_fitted_state`), and every identity
# a checkpoint or a carried posterior stores is computed from it
# (`_rk_identity_program`), so those written earlier stay valid and two fits with
# different constants stay different models. Returns `emitted` itself when no
# constant reads a scalar.
function _rk_constant_literals(emitted::_RKEmittedProgram, plan)
    constants = _rk_constant_scalar_inputs(plan)
    isempty(constants) && return emitted
    args = map(emitted.main.args) do statement
        scalars = get(constants, _rk_assigned_name(statement), nothing)
        scalars === nothing ? statement : _rk_scalar_literals(statement, scalars)
    end
    _rk_with_main(emitted, Expr(emitted.main.head, args...))
end
_rk_assigned_name(statement) = let bare = _brm_undoc(statement)
    Meta.isexpr(bare, :(=), 2) ? first(bare.args) : nothing
end
_rk_scalar_literals(x, _scalars) = x
_rk_scalar_literals(x::Expr, scalars) = _rk_fit_scalar_read(x) && haskey(scalars, first(x.args)) ?
    scalars[first(x.args)] : Expr(x.head, (_rk_scalar_literals(arg, scalars) for arg in x.args)...)

# `candidate`, or its literal spelling when the saved `program` does not state every
# such constant as `candidate` does.
function _rk_constants_as_stored(program, candidate::_RKEmittedProgram, plan)
    literal = _rk_constant_literals(candidate, plan)
    literal === candidate && return candidate
    constants = _rk_constant_scalar_inputs(plan)
    all(candidate.main.args) do statement
        !haskey(constants, _rk_assigned_name(statement)) || _rk_statement_text(statement) in program
    end ? candidate : literal
end

# Fit-role inputs introduced by writing constants over scalar data. A scalar
# also read elsewhere in the literal program already had a fit-role input.
function _rk_literal_unused_inputs(literal, plan)
    scalars = Set{Symbol}(name for inputs in values(_rk_constant_scalar_inputs(plan))
        for name in keys(inputs))
    isempty(scalars) || setdiff!(scalars, _rk_source_symbols!(Set{Symbol}(), literal.main))
    scalars
end

# The bound data beside that spelling, for the identities that hash it: the data
# bound to that program (`_rk_literal_bound_data`), which reads none of the inputs
# only such constants read. A binding lists its columns in the order of the `Dict`
# that holds them, and that order follows how the `Dict` grew while it was filled
# (a twenty-column model reads them in another order with two inputs more), so
# only binding that program gives the order an identity written earlier hashed.
function _rk_identity_data(rk)
    # Captured functions enter the identity through the program's callables.
    # Exclude their graph inputs in both the current and literal spellings.
    data = _rk_data_inputs(rk)
    literal = _rk_constant_literals(_rk_retained_program(rk), rk.plan)
    added = _rk_literal_unused_inputs(literal, rk.plan)
    any(in(added), keys(data)) || return data
    _rk_literal_bound_data(rk, literal)
end
# Defined by the ReactiveKernels extension: `rk`'s data bound to `literal`.
function _rk_literal_bound_data end

# A constant computed in the graph calls its evaluator there, and RK infers
# every value that reads it from that call. A `brm(source; mod)` evaluator is
# an interpreted closure (`_BRMClosure`), whose result Julia cannot infer, so
# those values would dispatch at run time on every evaluation (snag
# `constant-of-a-sc-942369d4`). The graph's value is the constant's value as
# planning admits it (`_brm_constant_value`), of the type of the value the
# plan resolved from the same inputs, and the call states that type.
struct _RKConstantEvaluator{T,F} <: Function
    name::Symbol
    evaluate::F
end
_RKConstantEvaluator(name::Symbol, evaluate, value) =
    _RKConstantEvaluator{typeof(value),typeof(evaluate)}(name, evaluate)
function (f::_RKConstantEvaluator{T})(args...) where {T}
    _rk_constant_result(T, f.name, f.evaluate(args...))
end

# The graph admits the value as planning did: of the planned type `T`, an
# array copied into a fresh `Array` (never aliasing an input), every entry
# finite. `jax_source` translates the emitted entry that calls this into the
# module's `prepare_data` (snag `jax-source-canno-e77e6b61`), so each step is
# in what RK translates on the host: the planned type is decided by dispatch,
# which RK resolves while emitting (each method's body is straight-line), and
# the finiteness check is an `@_brm_source` definition
# (`src/traceable_definitions.jl`).
_rk_constant_result(::Type{T}, name, result) where {T} =
    _brm_constant_finite(name, _rk_constant_typed(T, name, result))::T
_rk_constant_typed(::Type{T}, _name, value::T) where {T<:Real} = value
_rk_constant_typed(::Type{T}, name, value::AbstractArray) where {T<:Array} =
    _rk_constant_array(T, name, collect(value))
_rk_constant_typed(::Type{T}, name, value) where {T} =
    _rk_constant_type_refused(T, name, value)
_rk_constant_array(::Type{T}, _name, value::T) where {T} = value
# Another element type (`Any[...]`) is promoted as planning promotes it.
function _rk_constant_array(::Type{T}, name, value) where {T}
    admitted = _brm_constant_value(value)
    admitted isa T || _rk_constant_type_refused(T, name, value)
    admitted::T
end
@noinline _rk_constant_type_refused(T, name, value) = error(
    "RK backend: `$name = constant(...)` evaluated to $(repr(value)) " *
    "(::$(typeof(value))) in the graph, but to a $T when the model was planned " *
    "from the same inputs")
@_brm_source function _brm_constant_finite(name::Symbol, value)
    finite = true
    if typeof(value) <: AbstractArray
        for k in eachindex(value)
            if !isfinite(value[k])
                finite = false
            end
        end
    else
        finite = isfinite(value)
    end
    if !finite
        throw(ErrorException("RK backend: `$name = constant(...)` evaluated to \
            $(value) in the graph; a constant is one finite real number or an array \
            of them"))
    end
    value
end

# Emit the expression as ordinary Julia so RK can compile it once with its
# local bindings. Interpreting the AST on each call would fail RK's strict
# inference check even if the result type were asserted.
function _rk_callable_source!(definitions, bindings, entry,
        f::_RKConstantEvaluator{T,<:_BRMClosure}) where {T}
    closure = f.evaluate
    names = _brm_body_names!(Set{Symbol}(), closure.body)
    # Julia lowers a dotted operator through its undotted binding.
    for name in collect(names)
        text = string(name)
        if startswith(text, '.') && length(text) > 1 && Base.isoperator(Symbol(text[2:end]))
            push!(names, Symbol(text[2:end]))
        end
    end
    taken = union(copy(names), closure.parameters, [entry])
    module_name = _rk_ast_fresh_name(string(entry, "_scope"), taken)
    type_name = _rk_ast_fresh_name(string(entry, "_type"), taken)
    push!(bindings, module_name => closure.scope.mod, type_name => T)
    aliases = Expr[]
    for name in sort!(collect(names); by=string)
        name in closure.parameters && continue
        owner = _brm_binding_scope(closure.scope, name)
        if owner !== nothing
            capture = _rk_ast_fresh_name(string(entry, "_capture_", name), taken)
            push!(bindings, capture => owner.vars[name])
            push!(aliases, Expr(:(=), name, capture))
        elseif isdefined(closure.scope.mod, name)
            push!(aliases, Expr(:(=), name, Expr(:., module_name, QuoteNode(name))))
        end
    end
    # An outer let preserves inner lambda/comprehension bindings, including
    # those that shadow a global. Only referenced captures leave the scope.
    body = Expr(:let, Expr(:block, aliases...),
        _rk_constant_source_body!(bindings, entry, taken, closure.body))
    checked = Expr(:call, GlobalRef(@__MODULE__, :_rk_constant_result),
        type_name, QuoteNode(f.name), body)
    push!(definitions, Expr(:function, Expr(:call, entry, closure.parameters...),
        Expr(:block, checked)))
    true
end

# A compiled evaluator (`@brm`) gets the same entry: it calls the evaluator,
# bound as a leaf, and admits the result. `jax_source` reads neither the
# wrapper's fields nor its call, so without an entry the constant stays a
# module input (snag `jax-source-canno-e77e6b61`); with one, RK translates the
# evaluator from its lowered code and the admission as above.
function _rk_callable_source!(definitions, bindings, entry,
        f::_RKConstantEvaluator{T}) where {T}
    candidates = methods(f.evaluate)
    length(candidates) == 1 && !only(candidates).isva || return nothing
    formals = Base.method_argnames(only(candidates))[2:end]
    all(Base.isidentifier, formals) || return nothing
    taken = Set{Symbol}([formals; entry])
    type_name = _rk_ast_fresh_name(string(entry, "_type"), taken)
    expression = _rk_ast_fresh_name(string(entry, "_expression"), taken)
    push!(bindings, type_name => T, expression => f.evaluate)
    checked = Expr(:call, GlobalRef(@__MODULE__, :_rk_constant_result),
        type_name, QuoteNode(f.name), Expr(:call, expression, formals...))
    push!(definitions, Expr(:function, Expr(:call, entry, formals...),
        Expr(:block, checked)))
    true
end

# Interpolated functions, arrays and modules are values, not printable Julia
# syntax. Keep their identities as leaf bindings, just like captured locals.
_rk_constant_source_body!(_bindings, _entry, _taken,
    x::Union{Symbol,LineNumberNode,Number,AbstractString,Char,Nothing}) = x
function _rk_constant_source_body!(bindings, entry, taken, x::Expr)
    x.head === :quote && return x
    Expr(x.head, map(a -> _rk_constant_source_body!(bindings, entry, taken, a), x.args)...)
end
function _rk_constant_source_body!(bindings, entry, taken, x::GlobalRef)
    mod = _rk_constant_source_body!(bindings, entry, taken, x.mod)
    Expr(:., mod, QuoteNode(x.name))
end
function _rk_constant_source_body!(bindings, entry, taken, x::QuoteNode)
    x.value isa Symbol && return x
    _rk_constant_source_literal!(bindings, entry, taken, x.value)
end
_rk_constant_source_body!(bindings, entry, taken, x) =
    _rk_constant_source_literal!(bindings, entry, taken, x)
function _rk_constant_source_literal!(bindings, entry, taken, x)
    name = _rk_ast_fresh_name(string(entry, "_literal"), taken)
    push!(bindings, name => x)
    name
end
