# A component is prepared by the ordinary BRM compiler, then embedded in the
# backend's native submodel scope. Inputs and prepared data are explicit;
# source module identities never cross from one backend's implementation to
# the other.
brm_components(model::Union{SBBRMI,RKBRMI}) = brm_components(brm_source(model))
brm_collections(model::Union{SBBRMI,RKBRMI}) = brm_collections(brm_source(model))
function _brm_component_input_axis(input::_BRMComponentInput)
    value = input.value
    if value isa NamedColumn
        backing = parent(value)
        backing isa _BRMComponentInput && return _brm_component_input_axis(backing)
        backing isa ExprColumn{typeof(~)} &&
            _brm_prior_expression(last(getargs(backing))) &&
            return _brm_parameter_reference_axis(last(getargs(backing)))
        backing isa ExprColumn{typeof(assign)} &&
            return _brm_component_input_axis(_BRMComponentInput(last(getargs(backing))))
    end
    prepared = _brm_prepare_expr(value)
    prepared isa _BRMPreparedRef ? prepared.axis : :scalar
end

function _rk_model_value_axis(column::NamedColumn, input::_BRMComponentInput, context)
    axis = _rk_model_value_axis(input.value, context)
    axis === nothing && return nothing
    if _rk_scalar_axis(axis)
        isempty(_rk_scalar_reductions(axis)) && return ()
        # A formal argument is the actual reduced value. Its scalar proof
        # belongs at this scope's read, not at an inaccessible outer definition.
        return (; scalar_reductions=((scope=(),
            expression=_BRMPreparedRef(name(column), :scalar)),))
    end
    # A formal input's conditional cell proof belongs to its actual argument.
    # Recover it when substituting the component's output axis below.
    (; source=name(column), nrows=axis.nrows)
end

function _brm_component_output_axis(target, component, call, context;
        result=component.result)
    # A component returning named values has no single row axis; each field
    # read (`target.field`) supplies its own local `result`.
    result isa Symbol || return nothing
    instance = _brm_component_instance(component, call)
    inner = _brm_backend_context(instance; retain_mm_sources=true)
    axis = _rk_model_value_axis(_brm_operation(instance, result), inner)
    axis === nothing && return nothing
    proofs = Tuple((; proof..., scope=(target, proof.scope...))
        for proof in _rk_scalar_reductions(axis))
    if _rk_scalar_axis(axis)
        return isempty(proofs) ? () : (; scalar_reductions=proofs)
    end
    index = findfirst(==(axis.source), component.inputs)
    argument = index === nothing ? nothing : _brm_component_arguments(component, call)[index]
    mapped = index === nothing ? axis : _rk_model_value_axis(argument, context)
    if mapped === nothing && !isempty(get(axis, :scalar_cells, ())) &&
            argument isa NamedColumn && parent(argument) isa DataColumn &&
            parent(parent(argument)) isa AbstractVector
        # The inner authored plate explicitly declares this argument's cell
        # axis, including a vector of vectors. Its guard still has to prove
        # that the returned cells are scalar before treating them as rows.
        mapped = (; source=name(argument), nrows=axis.nrows)
    elseif mapped === nothing && argument isa NamedColumn &&
            parent(argument) isa DataColumn && parent(parent(argument)) isa AbstractVector &&
            length(parent(parent(argument))) == axis.nrows
        # A grouping input's label column (`(1 | p | unit)` inside the
        # component) has one row per entry whatever its element type.
        mapped = (; source=name(argument), nrows=axis.nrows)
    end
    (mapped === nothing || _rk_scalar_axis(mapped)) && return mapped
    local_cells = Tuple(Symbol(target, ".", output) for output in get(axis, :scalar_cells, ()))
    external_cells = index === nothing ? () : get(mapped, :scalar_cells, ())
    scalar_cells = Tuple(unique((external_cells..., local_cells...)))
    mapped = isempty(scalar_cells) ? mapped : (; mapped..., scalar_cells)
    external = index === nothing ? () : mapped
    _rk_axis_reductions(mapped, (external, (; scalar_reductions=proofs)))
end

# `kin.recovery` reads one returned field of a component call. Its rows are
# those of the component's local result for that field.
function _brm_component_field_read(value::ExprColumn{typeof(getproperty)})
    object, field = getargs(value)
    object isa NamedColumn || return nothing
    backing = parent(object)
    backing isa ExprColumn{typeof(~)} || return nothing
    rhs = last(getargs(backing))
    rhs isa ExprColumn && getf(rhs) isa BRMComponent || return nothing
    component = getf(rhs)
    fields = _brm_component_fields(component)
    fields === nothing && return nothing
    key = field isa QuoteNode ? field.value : field
    haskey(fields, key) || throw(ArgumentError(
        "component call `$(name(object))` reads field `$key`, but `$(component.name)` " *
        "returns only $(join(("`$f`" for f in keys(fields)), ", "))"))
    (; target=name(object), component, call=rhs, result=fields[key])
end
# A returned field read is prepared with its private label; every other
# property read keeps its authored field.
function _brm_prepare_call_expr(callable::typeof(getproperty), expression, axes)
    read = _brm_component_field_read(expression)
    object, field = getargs(expression)
    read === nothing && return _BRMPreparedExpr(callable,
        (_brm_prepare_expr(object, axes), field),
        map(value -> _brm_prepare_expr(value, axes), getkwargs(expression)))
    _BRMPreparedExpr(_brm_component_field,
        (_brm_prepare_expr(object, axes), QuoteNode(read.result)), (;))
end

# A component returning named values is read one field at a time: the call
# itself is not a value. Refuse a bare read and an unknown field before
# either backend lowers the model.
Base.@nospecializeinfer function _brm_check_component_reads(@nospecialize(model::BRMI))
    entries = _brm_operation_entries(model)
    named = Dict{Symbol,BRMComponent}()
    for (target, column) in entries
        operation = column isa NamedColumn ? parent(column) : column
        operation isa ExprColumn{typeof(~)} || continue
        rhs = last(getargs(operation))
        rhs isa ExprColumn && getf(rhs) isa BRMComponent || continue
        _brm_component_fields(getf(rhs)) === nothing || (named[target] = getf(rhs))
    end
    isempty(named) && return nothing
    function visit(value, reader)
        if value isa ExprColumn{typeof(getproperty)}
            object = first(getargs(value))
            if object isa NamedColumn && haskey(named, name(object))
                _brm_component_field_read(value)
                return
            end
        end
        if value isa NamedColumn
            haskey(named, name(value)) || return
            component = named[name(value)]
            fields = keys(_brm_component_fields(component))
            throw(ArgumentError("`$reader` reads `$(name(value))` as one value, but " *
                "component `$(component.name)` returns the named values " *
                "$(join(("`$f`" for f in fields), ", ")); read one field, such as " *
                "`$(name(value)).$(first(fields))`"))
        end
        value isa ExprColumn || return
        foreach(arg -> visit(arg, reader), getargs(value))
        foreach(arg -> visit(arg, reader), values(getkwargs(value)))
    end
    for (target, column) in entries
        haskey(named, target) && continue
        visit(column isa NamedColumn ? parent(column) : column, target)
    end
    nothing
end

function _rk_model_value_axis(value::ExprColumn{typeof(getproperty)}, context)
    read = _brm_component_field_read(value)
    read === nothing && return nothing
    _brm_component_output_axis(read.target, read.component, read.call, context;
        result=read.result)
end

_sb_emit!(statements, data, key, ::_BRMComponentInput; kwargs...) = nothing
_sb_prior_arg_named(value::NamedColumn, ::_BRMComponentInput) = _sb_stored_name(value)
_sb_records_submodel_hook(::BRMComponent) = false

# Follow a returned binding's aliases to a local plate output, or to a value
# computed from one by cell (`_brm_mark_cells`). A component returns the authored
# collection of cells, not its backend's flat storage. Nested component calls
# already return that collection at their own boundary.
function _brm_component_cell_output(value::NamedColumn)
    _sb_kernel_producer(value) !== nothing && return name(value)
    _brm_is_computed_cells(value) || return parent(value) isa ExprColumn{typeof(assign)} ?
        _brm_component_cell_output(last(getargs(parent(value)))) : nothing
    call = last(getargs(parent(value)))
    source = getf(call).f === identity ? _brm_component_cell_output(only(getargs(call))) : nothing
    something(source, name(value))
end
_brm_component_cell_output(value) = nothing
_brm_returns_given_matrices(instance, result) = _brm_has_operation(instance, result) &&
    _brm_names_given_matrices(_brm_operation(instance, result))
_brm_names_given_matrices(@nospecialize(_x)) = false
_brm_names_given_matrices(x::NamedColumn) = !isnothing(_brm_input_cells(x)) ?
    _brm_has_matrix_cells(_brm_input_cells(x)) :
    parent(x) isa ExprColumn{typeof(assign)} && _brm_names_given_matrices(last(getargs(parent(x))))
_brm_is_computed_cells(value) = false
function _brm_is_computed_cells(value::NamedColumn)
    parent(value) isa ExprColumn{typeof(assign)} || return false
    call = last(getargs(parent(value)))
    call isa ExprColumn && _brm_gives_cells(getf(call))
end
# Each returned binding that holds cells, with the local value they are of. One
# number per cell is stored as the cells already, so a returned field that holds
# such cells keeps its statement, and with it the stored fits of the model.
_brm_component_cell_outputs(component::BRMComponent, instance) =
    Pair{Symbol,Symbol}[result => source for result in _brm_component_results(component)
        if component.result isa Symbol || _brm_has_operation(instance, result) &&
            _brm_is_computed_cells(_brm_operation(instance, result))
        for source in (_brm_component_cell_output(_brm_operation(instance, result)),)
        if source !== nothing]

struct _BRMComponentReplay
    component::BRMComponent
    target::Symbol
    rhs::ExprColumn
    fitted::SBBRMI
    columns::Dict{Symbol,Symbol}
    # The names `fitted` takes the call's arguments by
    # (`_brm_separate_component_inputs`).
    inputs::Tuple{Vararg{Symbol}}
end
Base.deepcopy_internal(record::_BRMComponentReplay, ::IdDict) = record

# A component call in a `@plate` cell whose body owns data: a declared
# vector's length, or a value computed from literals and the enclosing model's
# scalar data (`captures`). `columns` names each datum in the enclosing model, and
# `outputs` and `flags` what the call reads by cell and of true/false values.
struct _BRMComponentCellReplay
    component::BRMComponent
    call::Expr
    scope::Module
    captures::Dict{Symbol,Any}
    fitted::SBBRMI
    columns::Dict{Symbol,Symbol}
    outputs::Set{Symbol}
    flags::Dict{Symbol,Any}
    kinds::Dict{Symbol,Any}
    single::Set{Symbol}
end
Base.deepcopy_internal(record::_BRMComponentCellReplay, ::IdDict) = record
_brm_component_replay_key(target) = Symbol(:__brm_component__, target)

# Inputs consulted only to select declarations belong to the builder. Avoid
# sending an unused settings record to Stan while retaining a column that a
# different statement of the parent model actually reads.
function _sb_prune_guard_inputs!(data, preproc, statements)
    read = nothing
    for entry in values(preproc)
        entry.kind === :brm_component || continue
        record = entry.const_
        record.component.builder.f isa _BRMGuardedComponentBody || continue
        read === nothing && (read = _rk_source_symbols!(Set{Symbol}(), Expr(:block, statements...)))
        for arg in _brm_component_arguments(record.component, record.rhs)
            arg isa NamedColumn && !(name(arg) in read) && delete!(data, name(arg))
        end
    end
end


function _sb_replay_component!(new_data, new_preproc, handled, key, entry, sb, df, freeze)
    record = entry.const_
    scalars = _sb_hook_scalar_columns!(Dict{Symbol,Any}(), record.rhs)
    if !freeze
        for name in collect(keys(scalars))
            fitted = get(sb.preproc, name, nothing)
            if fitted isa PreprocEntry && fitted.kind === :constant
                scalars[name] = new_data[name]
            elseif _brm_df_has_column(df, name)
                delete!(scalars, name)
            end
        end
    end
    rhs = _brm_rebind_value(record.rhs, _BRMReplayData(df, scalars))
    args = _brm_component_arguments(record.component, rhs)
    body = record.component.builder.f
    if body isa _BRMGuardedComponentBody
        original = _brm_component_arguments(record.component, record.rhs)
        before = _brm_guarded_statements(body, Dict(zip(body.inputs, original)))
        supplied = Dict(input => (value isa NamedColumn && _brm_df_has_column(df, name(value)) ?
            _brm_df_column(df, name(value)) : value)
            for (input, value) in zip(body.inputs, args))
        after = _brm_guarded_statements(body, supplied)
        before == after || throw(ArgumentError(
            "component `$(record.target)` has different declarations for these settings; build a new model"))
    end
    inputs = Dict{Symbol,Any}()
    for (input, value) in zip(record.inputs, args)
        backing = value isa NamedColumn ? parent(value) : value
        backing isa DataColumn && (inputs[input] = parent(backing))
        value isa AbstractColumn || (inputs[input] = value)
        # A declared length can read an argument written as an expression.
        backing isa Union{ExprColumn,_BRMComponentInput} && !freeze || continue
        computed = _brm_extent_value(value)
        isnothing(computed) || (inputs[input] = computed)
    end
    replay = reprocess(record.fitted, _brm_owned_columns(inputs); freeze_constants=freeze)
    for (inner, outer) in record.columns
        haskey(replay.data, inner) || error(
            "component `$(record.target)` replay lost prepared input `$inner`")
        new_data[outer] = replay.data[inner]
        push!(handled, outer)
    end
    new_preproc[key] = PreprocEntry(:brm_component,
        _BRMComponentReplay(record.component, record.target, rhs, replay, record.columns,
            record.inputs),
        entry.raw_ref, entry.dim_coupled)
    nothing
end

# What a replayed component call's rows are read with after planning: the call's
# levels, anchors and constants of the fit, under the component's own names
# (`_brm_component_replay_scope`). `nothing` outside a replay.
function _rk_member_replay()
    frozen = _brm_frozen_replay()
    frozen === nothing ? nothing :
        _BRMFrozenReplay(frozen.training, frozen.resample, frozen.fits, nothing)
end

# State keys for repeated component calls use the fitted member order.
_brm_member_fit_prefix(target, position) = string(target, ".", position, ".")

function _brm_component_replay_scope(build, target, component, call; cell=nothing)
    frozen = _brm_frozen_replay()
    frozen === nothing && return build()
    raw = Dict{Symbol,Any}()
    # The body's terms read an observed response passed here as its data column.
    args = map(value -> _brm_rebind_value(value, _RKObservedInputs(Ref(false))),
        _brm_component_arguments(component, call))
    foreach(value -> _rk_raw_data_columns!(raw, value), args)
    outer_training = frozen.training
    outer_resample = frozen.resample
    if cell !== nothing
        outer_training = copy(outer_training)
        outer_resample = copy(outer_resample)
        for (local_name, source) in cell.sources
            haskey(frozen.training, source) &&
                (outer_training[local_name] = frozen.training[source][cell.position])
            source in frozen.resample && push!(outer_resample, local_name)
        end
    end
    frame = _BRMReplayData((; raw...), outer_training)
    training = Dict{Symbol,Any}()
    resample = Set{Symbol}()
    for (input, value) in zip(component.inputs, args)
        rebound = _brm_rebind_value(value, frame)
        data = _brm_data_assignment_value(rebound,
            _BRMDataAssignments("BRM component replay"), Set{Symbol}())
        data === nothing || (training[input] = data)
        refs = _brm_operation_references!(Set{Symbol}(), value)
        isempty(intersect(refs, outer_resample)) || push!(resample, input)
    end
    # Fits use the same local names as the component body, but a fitted-state
    # export owns each call's fits under its full enclosing component path.
    prefix = cell === nothing ? string(target, ".") : _brm_member_fit_prefix(target, cell.position)
    fits = frozen.fits === nothing ? nothing : Dict{Tuple{Symbol,Symbol},Any}(
        (tag, Symbol(chop(string(name); head=length(prefix), tail=0))) => value
        for ((tag, name), value) in frozen.fits if startswith(string(name), prefix))
    record = frozen.record === nothing ? nothing : Dict{Tuple{Symbol,Symbol},Any}()
    scoped = _BRMFrozenReplay(training, resample, fits, record)
    result = _brm_with_frozen_replay(build, scoped)
    if record !== nothing
        for ((tag, name), value) in record
            frozen.record[(tag, Symbol(prefix, name))] = value
        end
    end
    result
end

# `member`: the call is one member of a component repeated over records, whose
# smooth terms are named as their Stan twin's (`_rk_member_smooth_names`).
# `collection_cell` follows nested calls too: their declarations need cell
# extents even though they are not themselves record members.
function _brm_component_rk_plan(component, call; member::Bool=false, collection_cell::Bool=member)
    instance = _brm_component_instance(component, call)
    # The body is model code: a call on its plate outputs, or on an input it is
    # given by cell, reads the cells as at model scope.
    isnothing(_brm_cell_sources(_brm_operation_entries(instance))) ||
        (instance = _brm_julia_values(instance; final=true, backend=:reactive,
            returned=_brm_component_results(component)))
    instance = _brm_resolve_prior_addresses(instance)
    instance, inputs = _brm_separate_component_inputs(component, instance)
    frozen = _brm_frozen_replay()
    _rk_rename_replay_inputs!(frozen, component.inputs, inputs)
    function fitted_constant(name, _source)
        frozen === nothing && return nothing
        node = last(getargs(parent(_brm_operation(instance, name))))
        _brm_frozen_fit(frozen, (:constant, name)) do
            # A named call holds the value the fit used. Only an unbound
            # constant still needs the original training arguments.
            if isnothing(first(getargs(node)).outcome)
                raw = _rk_training_columns(instance)
                node = _brm_rebind_value(node, _BRMReplayData((; raw...), frozen.training))
            end
            _brm_evaluate_constant(name, node; prefix="BRM component")
        end
    end
    instance, constants = _brm_resolve_constants(instance;
        fitted=fitted_constant, prefix="BRM component")
    instance, assignments = _brm_resolve_data_assignments(instance; prefix="BRM component")
    instance = _rk_read_observed_terms(instance)
    _rk_component_assigned_training!(frozen, assignments, constants)
    program = _rk_prepare_program(instance, assignments)
    submodels = _rk_prepare_submodel_values(program; collection_cell)
    kernels = _rk_prepare_kernel_values(program)
    observations = _brm_direct_observation_list(instance;
        prefix="BRM component", require_observation=false)
    planned() = _brm_rk_value_plan(instance, program, observations;
        kernels, submodels, value_roots=_brm_component_results(component),
        external_inputs=inputs)
    plan = member ? _rk_with_member_smooth_names(planned) : planned()
    isempty(kernels) || (plan = _rk_with_kernel_observations(plan, kernels, program))
    # Such an input would be a port of the component's own kernel, so a scalar its
    # constants read stays part of the program, except in a collection whose
    # members' numbers differ (`_rk_component_constants_as_data`). There a
    # constant reads it as data where the call passes a named value (`entry`). A
    # literal or computed argument (`f(x, 2.0)`) has no column of the caller to
    # stand for, so its number stays.
    literal = Set{Symbol}(input for (input, argument) in
        zip(inputs, _brm_component_arguments(component, call)) if !(argument isa NamedColumn))
    _rk_attach_data_assignments!(plan, assignments, constants;
        scalar_constants=_rk_component_constants_as_data() ? literal : false)
    plan, instance, inputs, Set{Symbol}(constant.name for constant in constants)
end

# `_brm_component_replay_scope` files a call's training values under the
# arguments' written names.
_rk_rename_replay_inputs!(::Nothing, _written, _inputs) = nothing
function _rk_rename_replay_inputs!(frozen::_BRMFrozenReplay, written, inputs)
    for (from, to) in zip(written, inputs)
        from === to && continue
        haskey(frozen.training, from) && (frozen.training[to] = pop!(frozen.training, from))
        from in frozen.resample && push!(delete!(frozen.resample, from), to)
    end
end

# A fit reads a column the component computes (`zscale(lv)`, `lv = log.(v)`) at
# its training value, as `_rk_frozen_training` gives it for the model itself.
# A data-free replay holds the fits instead.
_rk_component_assigned_training!(::Nothing, _assignments, _constants) = nothing
function _rk_component_assigned_training!(frozen::_BRMFrozenReplay, assignments, constants)
    (isempty(assignments) || frozen.fits !== nothing) && return
    values = Dict{Symbol,Any}(constant.name => constant.value for constant in constants)
    frame = _BRMReplayData((;), merge!(values, frozen.training))
    state = _BRMDataAssignments("BRM component replay")
    for assignment in assignments
        value = _brm_data_assignment_value(_brm_rebind_value(assignment.node, frame),
            state, Set{Symbol}())
        isnothing(value) || (frozen.training[assignment.name] = value)
    end
end

# A record member's grouped HSGP sizes its rows by the member's fitted level
# table (`_rk_collection_smooth_inputs!`), so its grouping's level twin
# (`group_fit_source`) passes nothing unless another part of the member reads it.
function _rk_drop_unread_level_twins!(fit_inputs, plan, emitted)
    read = _rk_source_symbols!(Set{Symbol}(), emitted.main)
    for predictor in _rk_regression(plan).predictors, term in predictor.terms
        twin = get(term.options, :group_fit_source, nothing)
        term.kind === :hsgp && haskey(term.options, :collection_levels) &&
            twin !== nothing && !(twin in read) && delete!(fit_inputs, twin)
    end
    fit_inputs
end

# What each input a component's plan binds for itself holds, as
# `brm_descriptor(::RKBRMI)` reports it: the kind of a value BRM generates,
# `:constant` for a value the component states, or an extent. The caller binds
# these inputs under names of its own, where nothing else says what they are.
# `constants` names the component's `constant(...)` declarations, which its
# resolved `instance` no longer shows.
function _rk_component_input_labels(plan, instance, constants)
    labels = _rk_plan_component_labels(plan)
    foreach(name -> labels[name] = (; transform=:constant, derived=false),
        union(first(_brm_rk_assigned_names(instance)), constants))
    for (name, entry) in _rk_generated_input_entries(plan)
        labels[name] = (; transform=entry.kind, derived=false)
    end
    for (name, _) in _rk_extent_bindings(plan)
        labels[name] = (; transform=nothing, derived=true)
    end
    # A record member's own level table (`_rk_collection_smooth_inputs!`).
    for predictor in _rk_regression(plan).predictors, term in predictor.terms
        levels = get(term.options, :collection_levels, nothing)
        levels === nothing || (labels[levels] = (; transform=:levels, derived=false))
    end
    labels
end

function _rk_submodel_rhs!(definitions, statements, data, bindings,
        target::Symbol, component::BRMComponent, call; reserved=(), cell=nothing,
        collection_cell::Bool=cell !== nothing)
    plan, instance, formals, constants, transforms, replay = _brm_component_replay_scope(
            target, component, call; cell) do
        plan, instance, formals, constants = _brm_component_rk_plan(component, call;
            member=cell !== nothing, collection_cell)
        plan, instance, formals, constants,
            isnothing(cell) ? nothing : _rk_member_transform_plan(plan, instance),
            _rk_member_replay()
    end
    collection_cell && _rk_collection_smooth_inputs!(plan)
    cells = Dict{Symbol,Symbol}()
    coordinates = Any[]
    # The component's statements become the body of its own submodel. Its
    # helper definitions are kept in both spellings: non-centred (every law era
    # before 5, or 7 for a collection cell) and stated as their law. The stated
    # body is the law era being emitted: a block of a later era than the
    # component's own (a stratified block, era 9) stays non-centred inside an
    # older spelling's component, as that era emitted it.
    emitted = _rk_emit_ast(plan; cell_sources=cells, coordinates, collection_cell,
        documentation=brm_documentation(instance), laws=nothing)
    stated = _rk_emit_ast(plan; cell_sources=Dict{Symbol,Symbol}(), coordinates=Any[],
        collection_cell, documentation=brm_documentation(instance), laws=Dict{Symbol,Any}())
    isempty(stated.laws) && (stated = nothing)
    if cell === nothing
        _rk_strip_adaptive_records!(coordinates)
    else
        # Record members retain their R2D2 scale recipes for centering.
        # Multi-membership blocks still have no member chart.
        filter!(r -> r.kind !== :mm_ranef, coordinates)
    end
    cell_outputs = _brm_component_cell_outputs(component, instance)
    for (result, cell_output) in cell_outputs, program in (emitted, stated)
        # Keep the raw cells in the returned binding. Its public local plate
        # value retains the ordinary flattened representation for other reads.
        program === nothing && continue
        returned = [plain for statement in program.main.args
            for plain in (_brm_undoc(statement),)
            if Meta.isexpr(plain, :(=), 2) && plain.args[1] === result]
        length(returned) == 1 || error("component emission lost returned binding `$result`")
        only(returned).args[2] = cells[cell_output]
    end
    taken = union(Set{Symbol}(formals), Set(_brm_operation_names(instance)),
        Set{Symbol}(reserved))
    # Helpers are module-level definitions. Give each instantiated subprogram
    # its own helper names; sampled and deterministic locals remain native
    # submodel locals, under the call's logical path.
    renames = Dict{Symbol,Symbol}()
    for key in (_rk_source_definition(d).name for d in emitted.defs)
        renames[key] = _rk_ast_fresh_name(string(target, "_component_", key), taken)
    end
    for (key, value) in emitted.bindings
        # Native distribution vocabulary is also used by local priors. A
        # bound observation constructor must not rename those prior heads
        # into opaque external constructors. Shared compiler bindings retain
        # their exact identity; component-specific callables get private names.
        shared = isdefined(@__MODULE__, key) && getfield(@__MODULE__, key) === value
        renamed = shared ? key : _rk_ast_fresh_name(string(target, "_component_", key), taken)
        shared || (renames[key] = renamed)
        push!(bindings, renamed => value)
    end
    append!(definitions, (_rk_rename_symbols(definition, renames) for definition in emitted.defs))
    stated_definitions = stated === nothing ? nothing :
        _rk_component_stated_definitions(stated, emitted, renames, taken, target)
    # Fitted graph summaries belong to this call, but are named in the parent
    # graph so its ordinary frozen-values export can retain them. Their native
    # computations still execute at binding time; no Julia-side fitting or
    # sampled value is substituted for them.
    fit_inputs = _rk_plan_fit_inputs(plan)
    collection_cell && _rk_drop_unread_level_twins!(fit_inputs, plan, emitted)
    fitted = _rk_fitted_definitions(emitted, plan, Set{Symbol}(keys(fit_inputs)))
    for key in sort!(collect(keys(fitted)))
        renames[key] = _rk_ast_fresh_name(string(target, "_component_", key), taken)
    end
    local_statements = [statement for statement in emitted.main.args
        if _rk_fitted_definition(statement, fitted) === nothing]
    body = _rk_rename_symbols(Expr(:block, local_statements...), renames)
    push!(body.args, _rk_component_return(component))
    arguments = _brm_component_arguments(component, call)
    # A configuration record can select declarations without being a numeric
    # input of the resulting PPL program. Keep its value on the original call
    # for rebuilding the model, and pass only the selected body's inputs.
    used = component.builder.f isa _BRMGuardedComponentBody ?
        findall(input -> _brm_has_operation(instance, input), component.inputs) :
        eachindex(component.inputs)
    # mi(v) declares the completed v locally. Only its values and presence
    # mask are inputs of the submodel.
    completed = Set{Symbol}(c.source for c in plan.completions)
    used = filter(i -> !(formals[i] in completed), used)
    params = Symbol[formals[i] for i in used]
    written(i) = i <= length(getargs(call)) || haskey(getkwargs(call), component.inputs[i])
    args = Any[_rk_component_argument!(bindings, arguments[i], _brm_call_cells(call), taken;
        written=written(i)) for i in used]
    columns = merge(_rk_source_data_columns(plan, emitted), Dict(_rk_extent_bindings(plan)))
    column_names = Dict{Symbol,Any}(input => arg for (input, arg) in zip(params, args))
    local_reads = _rk_source_symbols!(Set{Symbol}(), body)
    own_labels = _rk_component_input_labels(plan, instance, constants)
    labels = _RKComponentLabels()
    for (key, value) in sort!(collect(columns); by=first)
        key in formals && continue
        outer = _rk_ast_fresh_name(string(target, "_component_", key), taken)
        data[outer] = value
        column_names[key] = outer
        haskey(own_labels, key) && (labels[outer] = own_labels[key])
        if key in local_reads
            push!(params, key)
            push!(args, outer)
        end
    end
    hoisted_names = merge(renames, column_names)
    for statement in emitted.main.args
        _rk_fitted_definition(statement, fitted) === nothing && continue
        push!(statements, _rk_rename_symbols(statement, hoisted_names))
    end
    for key in sort!(collect(keys(fitted)))
        # A collection passes only summaries read by the member body. Passing
        # unused intermediate fit vectors would make them terminal values of
        # the parent plate and retain one entry per training row on export.
        cell !== nothing && !(renames[key] in local_reads) && continue
        push!(params, renames[key])
        push!(args, renames[key])
    end
    entry = _rk_ast_fresh_name(string(target, "_component"), taken)
    header = _brm_component_header(component)
    definition = Expr(:(=), Expr(:call, entry, params...), body)
    push!(definitions, _brm_documented_statement(definition, header))
    law = stated === nothing ? nothing : (; entry,
        definitions=push!(stated_definitions, _brm_documented_statement(definition, header)),
        overlay=Any[_rk_rename_symbols(statement, renames) for statement in
            _rk_law_overlay(stated).args if !(statement isa LineNumberNode)])
    # A component that indexes a graph argument in its own plate needs one
    # complete cell per index. The caller knows the producer's emitted name.
    cell_inputs = Set(input.source for kernel in _rk_plan_kernels(plan) for input in kernel.inputs
        if input.kind === :element && input.column === nothing)
    call_args = [formal in cell_inputs && arg isa Symbol ? Expr(:brm_component_cells, arg) : arg
        for (formal, arg) in zip(params, args)]
    push!(statements, Expr(:call, :~, target, Expr(:call, entry, call_args...)))
    # Each fit-role input under the caller's name, by the caller's column it
    # twins. Some fitted inputs, such as HSGP mode counts and boundaries, are
    # model settings without a raw data column in the enclosing program: they
    # twin themselves.
    outer_fits = Dict{Symbol,Symbol}(column_names[input] =>
        get(column_names, source, column_names[input]) for (input, source) in fit_inputs)
    # Condition on an input under its caller's name, or on a computed
    # response (mi(v)'s observed entries) under its submodel path. Passing
    # the latter as data would redefine the local graph value.
    observed = Tuple(get(column_names, name, Symbol(target, ".", name))
        for name in _rk_observed_names(plan))
    # Each local plate output with the graph value of its cells.
    row_cells = Dict{Symbol,Any}()
    returned_as = Dict{Symbol,Symbol}(source => result for (result, source) in cell_outputs)
    for (output, raw) in cells
        returned = get(returned_as, output, output)
        row_cells[Symbol(target, ".", output)] = (; definition=entry,
            output=get(renames, returned, returned),
            cells=get(renames, raw, raw))
    end
    for assignment in _brm_statements(plan.assignments)
        assignment isa _RKPreparedSubmodelAssignment || continue
        assignment.component === nothing && continue
        for (path, record) in assignment.component.row_cells
            row_cells[Symbol(target, ".", path)] =
                NamedTuple{keys(record)}(Tuple(get(renames, value, value) for value in values(record)))
        end
    end
    # A plate invocation lifts these same fit computations over the collection
    # in the parent graph. Its caller supplies their per-member summaries.
    # Its coordinate records let transport pair declarations by meaning. Keep
    # each member's plan for the levels of its own random-effect blocks.
    cell === nothing || return (; fits=outer_fits, labels, coordinates, transforms, observed, plan,
        source=instance, replay, fitted_names=Dict(key => renames[key] for key in keys(fitted)),
        levels=_rk_member_level_records(plan, emitted, renames, column_names, coordinates), law,
        row_cells)
    # The caller's name for each input the call passes a named value to
    # (`kin ~ f(subject)`): the NLME view reads a block the component groups by
    # that input as a block over the caller's column (`_brm_nlme_records`).
    inputs = Dict{Symbol,Symbol}(input => name(value)
        for (input, value) in zip(formals, arguments) if value isa NamedColumn)
    # The other arguments (`kin ~ f(subject, 2 .* eta)`), whose unit draws that view
    # traces into the component.
    expressions = Dict{Symbol,Any}(formals[i] => _brm_prepare_expr(arguments[i])
        for i in used if !(arguments[i] isa NamedColumn))
    metadata = (; definition=component, source=instance, plan, entry, renames, row_cells,
        coordinates, inputs, expressions, formals, replay)
    (; kind=:component, fit_inputs=outer_fits, labels, observed, component=metadata, law)
end

# One argument of a component's call. `cells` names the values it reads by cell
# (`_brm_component_cells`): the statement states each as `brm_component_cells`,
# which the parent program replaces with that value's own cells.
function _rk_component_argument!(bindings, @nospecialize(argument), cells, taken; written=true)
    prepared = _brm_prepare_expr(argument)
    (; names, matrices) = cells
    isempty(names) && return _rk_value_expr!(bindings, prepared, taken)
    stand_ins = Dict{Symbol,Symbol}(name =>
        _rk_ast_fresh_name(string(name, "_component_cells"), taken) for name in sort!(collect(names)))
    expression = _rk_value_expr!(bindings, _rk_cell_operands(prepared, stand_ins, matrices, written), taken)
    _rk_component_cells(expression, Dict(own => name for (name, own) in stand_ins))
end
_brm_is_vcat(x::_BRMPreparedRef) = x.name === :vcat
_rk_cell_operands(@nospecialize(x), stand_ins, _matrices, _written) = x
_rk_cell_operands(x::_BRMPreparedRef, stand_ins, _matrices, _written) =
    haskey(stand_ins, x.name) ? _BRMPreparedRef(stand_ins[x.name], x.axis) : x
_rk_cell_operands(@nospecialize(x::Tuple), stand_ins, matrices, written) =
    _brm_map_operands((@nospecialize(value)) -> _rk_cell_operands(value, stand_ins, matrices, written), x)
_rk_reads_any(@nospecialize(_x), _names) = false
_rk_reads_any(x::_BRMPreparedRef, names) = x.name in names
_rk_reads_any(@nospecialize(x::Tuple), names) = any(value -> _rk_reads_any(value, names), x)
_rk_reads_any(@nospecialize(x::_BRMPreparedExpr), names) =
    any(value -> _rk_reads_any(value, names), x.args) || any(value -> _rk_reads_any(value, names), values(x.kwargs))
function _rk_cell_operands(@nospecialize(x::_BRMPreparedExpr), stand_ins, matrices, written)
    # `reduce(vcat, pred)` is the value RKBRMI stores under the name already, unless
    # its cells are matrices.
    # `_brm_mark_cells` has respelled a written operand whose entries differ.
    if x.callable === reduce && length(x.args) == 2 && isempty(x.kwargs) && _brm_is_vcat(first(x.args)) &&
            !_rk_reads_any(last(x.args), matrices)
        cells = last(x.args)
        (cells isa _BRMPreparedRef || written && cells isa _BRMPreparedExpr &&
            _rk_rowwise_callable(cells.callable)) && return x
    end
    operands(@nospecialize(value)) = _rk_cell_operands(value, stand_ins, matrices, written)
    _BRMPreparedExpr(x.callable, _brm_map_operands(operands, x.args),
        _brm_map_operands(operands, x.kwargs))
end
_rk_component_cells(@nospecialize(x), _names) = x
_rk_component_cells(x::Symbol, names) =
    haskey(names, x) ? Expr(:brm_component_cells, names[x]) : x
_rk_component_cells(x::Expr, names) =
    Expr(x.head, Any[_rk_component_cells(arg, names) for arg in x.args]...)

# The helper definitions of a component stated as their law (`stated`), named
# as its non-centred ones (`emitted`) are. Only helpers may differ: the
# component's main block and its bindings are those of the non-centred
# emission. A helper only the law states (an HSGP term's submodel inlines its
# effect, law era 3) gets its own private name, as the others did.
function _rk_component_stated_definitions(stated, emitted, renames, taken, target)
    stated.main == emitted.main && first.(stated.bindings) == first.(emitted.bindings) ||
        error("RK backend: internal: component `$target` stated as its law differs " *
            "from its non-centred program beyond its helper definitions")
    names = Dict{Symbol,Symbol}()
    for key in (_rk_source_definition(d).name for d in stated.defs)
        names[key] = get(renames, key) do
            _rk_ast_fresh_name(string(target, "_component_", key), taken)
        end
    end
    Expr[_rk_rename_symbols(definition, merge(renames, names)) for definition in stated.defs]
end

# The caller's offset can require a row proof inside a component. Retained
# emission records identify the exact local output and its unflattened cells;
# no output length or private-name parsing establishes this correspondence.
function _rk_component_offset_cells!(definitions, plan, outputs, callee)
    definitions_by_name = Dict(_rk_source_definition(d).name => d for d in definitions)
    assignments_by_definition = Dict{Symbol,Dict{Symbol,Vector{Expr}}}()
    for assignment in _brm_statements(plan.assignments)
        assignment isa _RKPreparedSubmodelAssignment || continue
        metadata = assignment.component
        metadata === nothing && continue
        for output in intersect(outputs, keys(metadata.row_cells))
            record = metadata.row_cells[output]
            assignments = get!(assignments_by_definition, record.definition) do
                body = last(_brm_undoc(definitions_by_name[record.definition]).args)
                by_name = Dict{Symbol,Vector{Expr}}()
                for statement in body.args
                    plain = _brm_undoc(statement)
                    Meta.isexpr(plain, :(=), 2) && first(plain.args) isa Symbol || continue
                    push!(get!(Vector{Expr}, by_name, first(plain.args)), plain)
                end
                by_name
            end
            selected = get(assignments, record.output, Expr[])
            length(selected) == 1 || error("component row proof lost local output `$output`")
            only(selected).args[2] = Expr(:call, callee, record.cells)
        end
    end
    nothing
end
