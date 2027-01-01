# A cell has symbolic inputs at preparation time. Its scalar component uses
# the same compiler and native local scope as a model-level component; the
# plate owns replication of the resulting submodel call.
function _brm_component_cell_head(call, scope)
    Meta.isexpr(call, :call) || return nothing
    callee = _sb_cell_binding(scope, first(call.args))
    callee isa BRMComponent ? callee : nothing
end

# A component called inside a plate cell may return named values; the cell
# reads each as a property of its call, `cell.recovery`. Both backends read the
# field through its private local result (`_brm_component_field_read`):
# StanBlocks through the Stan tuple's label, RK through the call's per-cell
# local (`_rk_emit_kernel_plate!`). The call itself is not a value, and an
# unknown field names the returned ones.
function _brm_cell_component_reads(statements, scope, field_expr)
    named = Dict{Symbol,BRMComponent}()
    function collect!(x)
        x isa Expr || return
        if Meta.isexpr(x, :call, 3) && x.args[1] === :~ && x.args[2] isa Symbol
            component = _brm_component_cell_head(x.args[3], scope)
            component === nothing || _brm_component_fields(component) === nothing ||
                (named[x.args[2]] = component)
        end
        foreach(collect!, x.args)
    end
    foreach(collect!, statements)
    isempty(named) && return statements
    function rewrite(x)
        if x isa Symbol && haskey(named, x)
            fields = keys(_brm_component_fields(named[x]))
            throw(ArgumentError("a `@plate` cell reads `$x` as one value, but component " *
                "`$(named[x].name)` returns the named values " *
                "$(join(("`$f`" for f in fields), ", ")); read one field, such as `$x.$(first(fields))`"))
        end
        x isa Expr || return x
        if Meta.isexpr(x, :., 2) && x.args[1] isa Symbol && haskey(named, x.args[1]) &&
                x.args[2] isa QuoteNode
            component = named[x.args[1]]
            fields = _brm_component_fields(component)
            field = x.args[2].value
            haskey(fields, field) || throw(ArgumentError(
                "a `@plate` cell reads field `$field` of `$(x.args[1])`, but " *
                "`$(component.name)` returns only $(join(("`$f`" for f in keys(fields)), ", "))"))
            return field_expr(x.args[1], fields, fields[field])
        end
        # The call's own binding is not a read.
        Meta.isexpr(x, :call, 3) && x.args[1] === :~ && x.args[2] isa Symbol &&
            haskey(named, x.args[2]) && _brm_component_cell_head(x.args[3], scope) !== nothing &&
            return Expr(:call, :~, x.args[2], rewrite(x.args[3]))
        Expr(x.head, map(rewrite, x.args)...)
    end
    Any[rewrite(statement) for statement in statements]
end

# `outputs` names the plate outputs that the arguments read by cell, `flags` what they
# read of true/false values (`_sb_flags`), and `kinds` their types (`_sb_kinds`).
function _brm_component_cell_ir(component, call, scope, captures=(;), outputs=(), flags=(;), kinds=(;), single=())
    cells = _BRMCallCells()
    call = _brm_cell_call_arguments!(cells, component, call)
    locals = _BRMScope(scope)
    # The `:` of `D[:, 1:2]` is no name.
    refs = delete!(_brm_cell_value_refs!(Set{Symbol}(), call), :(:))
    for name in refs
        held = name in outputs || name in cells.names ? Some(nothing) : nothing
        locals.vars[name] = get(captures, name, NamedColumn(name, _BRMComponentInput(name, held;
            flags=Some(get(flags, name, nothing)), kinds=get(kinds, name, nothing))))
    end
    rhs = _brm_interpret(_brm_expand(_x(call), scope), locals)
    isempty(cells.names) && isempty(cells.inputs) && isempty(cells.shapes) && return rhs
    # A default that is another input holds its cells too, and so does an entrywise call of one.
    arguments = _brm_component_arguments(component, rhs)
    for values in (cells.inputs, cells.shapes), (i, input) in enumerate(component.inputs)
        haskey(values, input) && continue
        held = _brm_default_cells(arguments[i], Any[arguments[j] => Some(values[name])
            for (j, name) in enumerate(component.inputs) if haskey(values, name)])
        isnothing(held) || (values[input] = something(held))
    end
    union!(cells.single, single)
    _brm_with_component_cells(rhs, cells)
end
# The inputs of a cell's call that receive one number, as `k[i]` does, and those that
# receive `pred[index]` with an index that can be a list.
function _sb_cell_single_inputs(component, call, scope)
    single, unsure = Set{Symbol}(), Set{Symbol}()
    function given(input, x)
        _sb_is_single(x, scope) && return push!(single, input)
        Meta.isexpr(x, :ref, 2) && x.args[1] isa Symbol && x.args[1] in scope.outputs &&
            !_sb_is_single(x.args[2], scope) && !_sb_cell_scalar_index(x.args[2], scope) &&
            push!(unsure, input)
    end
    keyword(x) = x isa Symbol ? given(x, x) : Meta.isexpr(x, :kw, 2) && given(x.args...)
    position = 0
    for arg in call.args[2:end]
        if Meta.isexpr(arg, :parameters)
            foreach(keyword, arg.args)
        elseif Meta.isexpr(arg, :kw)
            keyword(arg)
        elseif (position += 1) <= length(component.inputs)
            given(component.inputs[position], arg)
        end
    end
    (; single, unsure)
end
function _brm_default_cells(@nospecialize(x), held)
    for (argument, cells) in held
        argument === x && return cells
    end
    x isa ExprColumn && !isnothing(_brm_entrywise_callable(getf(x))) || return nothing
    for operand in getargs(x)
        cells = _brm_default_cells(operand, held)
        isnothing(cells) || return cells
    end
    nothing
end
# A default that computes from cells holding arrays acts on their numbers end to end in
# Stan. An argument of the call is respelled by cell; a default stands in the component.
# It is taken where these numbers are Julia's, and refused where they are not or BRM
# cannot tell.
function _sb_check_cell_defaults(component, @nospecialize(call), single=Dict{Symbol,Bool}())
    cells = _brm_call_cells(call)
    isempty(cells.inputs) && return call
    arguments = _brm_component_arguments(component, call)
    given(i) = i <= length(getargs(call)) || haskey(getkwargs(call), component.inputs[i])
    held = Any[arguments[i] => Some(cells.inputs[input]) for (i, input) in enumerate(component.inputs)
        if given(i) && haskey(cells.inputs, input)]
    for (i, input) in enumerate(component.inputs)
        given(i) || _sb_check_cell_default(arguments[i], input, held, single, true)
    end
    call
end
_sb_check_cell_default(@nospecialize(_x), _input, _held, _single, _whole) = nothing
function _sb_check_cell_default(@nospecialize(x::ExprColumn), input, held, single, whole)
    f = _brm_entrywise_callable(getf(x))
    isnothing(f) || isnothing(_brm_default_cells(x, held)) || whole && _sb_default_entries_agree(x, f, held, single) ||
        _brm_unsupported_cells("SBBRMI", x, "it is the default of the component input `$input`, which " *
            "the Stan code BRM writes would compute from the numbers of all cells together",
            "Fill an array with these values by cell in a `@plate`, and pass it as `$input`")
    foreach(child -> _sb_check_cell_default(child, input, held, single, whole && !isnothing(f)), _brm_cell_children(x))
end
function _sb_default_entries_agree(@nospecialize(x::ExprColumn), f, held, single)
    operands = _brm_operands(getargs(x))
    cells = Any[_brm_default_cells(arg, held) for arg in operands]
    all(i -> !isnothing(cells[i]) || _sb_is_one_number(operands[i], held, single), eachindex(operands)) || return false
    values = Any[isnothing(held) ? 1.0 : something(held) for held in cells]
    # Scaling by a number acts on entries whatever the cells hold.
    any(isnothing, values) && return count(!isnothing, cells) == 1 && (f === (*) || f === (/) && !isnothing(first(cells)))
    _brm_cells_align(Any[values[i] for i in eachindex(cells) if !isnothing(cells[i])]) &&
        first(_brm_cell_meaning(f, values)) === :entrywise
end
# Whether a value that a cell gives a component is one number. `single` tells it of the
# cell's own names, which hide the model's, and `held` has the inputs that hold cells.
_sb_is_one_number(@nospecialize(x), _held, _single) = x isa Number
function _sb_is_one_number(x::NamedColumn, _held, single)
    given = parent(x) isa _BRMComponentInput && parent(x).value isa Symbol ? parent(x).value : nothing
    haskey(single, given) && return single[given]
    names = _sb_flag_names()
    _brm_quiet_operand_shape(isnothing(given) || isnothing(names) ? x : get(names.declared, given, x)) === ()
end
function _sb_is_one_number(@nospecialize(x::ExprColumn), held, single)
    f, args = _sb_cell_function(getf(x)), getargs(x)
    f === length && return true
    cells = isempty(args) ? nothing : _brm_default_cells(first(args), held)
    if !isempty(args) && (isnothing(cells) ? _sb_names_numbers(first(args), single) : something(cells) isa AbstractVector{<:Real})
        (f in (sum, mean, maximum, minimum) || f === getindex && length(args) == 2 && last(args) isa Integer) && return true
    end
    isnothing(cells) || return false
    _sb_number_of_numbers(f, length(args)) && all(arg -> _sb_is_one_number(arg, held, single), args) ||
        f === getindex && _brm_quiet_operand_shape(x) === ()
end
# A name of the model for a list of numbers: data, or an array that a plate fills. One
# whose cells hold arrays is among the inputs that hold cells.
_sb_names_numbers(@nospecialize(_x), _single) = false
function _sb_names_numbers(x::NamedColumn, single)
    names = _sb_flag_names()
    given = parent(x) isa _BRMComponentInput ? parent(x).value : nothing
    given isa Symbol && !haskey(single, given) && !isnothing(names) || return false
    haskey(names.writers, given) && return true
    column = get(names.declared, given, nothing)
    column isa NamedColumn && (_brm_is_plate_declaration(parent(column)) || _sb_is_number_list(column))
end
# A function of Julia's libraries that gives one number for numbers.
_sb_number_of_numbers(@nospecialize(f), n) = f isa Function && _brm_is_julia_library(f) &&
    (T = Base.promote_op(f, ntuple(_ -> Float64, n)...); T !== Union{} && T <: Real)
# The same for a cell's source: its parameters at first, then each name it gives a value.
_sb_cell_singles(names, params, data) = Dict{Symbol,Bool}(
    param => _sb_lists_numbers(key, data) for (key, param) in zip(names, params))
function _sb_lists_numbers(key, data)
    haskey(data, key) && return data[key] isa AbstractVector{<:Real}
    names = _sb_flag_names()
    !isnothing(names) && haskey(names.declared, key) && !_sb_names_plate_output(key, data) &&
        !haskey(names.writers, key) && _sb_is_number_list(names.declared[key])
end
# Whether each entry is a number, and not an array: data, a drawn vector, or a call that
# computes its entries from such lists.
_sb_is_number_list(@nospecialize(x)) = x isa AbstractVector{<:Real}
_sb_is_number_list(x::NamedColumn) = _sb_is_number_list(parent(x), x)
_sb_is_number_list(@nospecialize(_backing), _column) = false
_sb_is_number_list(x::DataColumn, _column) = parent(x) isa AbstractVector{<:Real}
_sb_is_number_list(x::ExprColumn{typeof(assign)}, _column) = _sb_is_number_list(last(getargs(x)))
function _sb_is_number_list(x::ExprColumn{typeof(~)}, column)
    law = last(getargs(x))
    !_brm_is_plate_declaration(x) && !(law isa ExprColumn && getf(law) isa BRMComponent) &&
        _brm_quiet_operand_shape(column) isa Tuple{Any}
end
_sb_is_number_list(@nospecialize(x::ExprColumn)) = !isnothing(_brm_entrywise_callable(getf(x))) &&
    any(_sb_is_number_list, getargs(x)) &&
    all(arg -> arg isa Number || _sb_is_number_list(arg) || _brm_quiet_operand_shape(arg) === (), getargs(x))
function _sb_note_single!(scope::_SBCellScope, @nospecialize(statement))
    x = _sb_cell_unwrap_local(statement)
    if Meta.isexpr(x, :(=), 2) && x.args[1] isa Symbol
        scope.single[x.args[1]] = _sb_is_single(x.args[2], scope)
    elseif isxcall(x, :~) && x.args[2] isa Symbol
        law = x.args[3]
        get!(scope.single, x.args[2], Meta.isexpr(law, :call) &&
            _sb_draws_one_number(_sb_cell_binding(scope, first(law.args))) &&
            all(arg -> _sb_is_single(arg, scope), law.args[2:end]))
    else
        # A name that a `@scan` or another block gives is not followed.
        foreach(name -> scope.single[name] = false, _sb_given_names(x))
    end
    scope
end
_sb_draws_one_number(@nospecialize(_f)) = false
_sb_draws_one_number(::Type{<:Distribution{Univariate}}) = true
# Calls `f` with what each statement, loop and generator of `x` gives a value.
_sb_each_target(_f, @nospecialize(_x)) = nothing
function _sb_each_target(f, x::Expr)
    target = Meta.isexpr(x, :(=), 2) ? x.args[1] : isxcall(x, :~) ? x.args[2] : nothing
    isnothing(target) || f(target)
    foreach(arg -> _sb_each_target(f, arg), x.args)
end
function _sb_given_names(@nospecialize(x))
    names = Set{Symbol}()
    _sb_each_target(target -> Meta.isexpr(target, :ref) || _brm_bound_symbols!(names, target), x)
    names
end
_sb_is_single(@nospecialize(x), _scope) = x isa Number
function _sb_is_single(x::Symbol, scope::_SBCellScope)
    names = _sb_flag_names()
    get(scope.single, x) do
        !isnothing(names) && haskey(names.declared, x) && _brm_quiet_operand_shape(names.declared[x]) === ()
    end
end
function _sb_is_single(x::Expr, scope::_SBCellScope)
    if Meta.isexpr(x, :ref) && x.args[1] isa Symbol && !haskey(scope.single, x.args[1])
        return all(index -> _sb_cell_scalar_index(index, scope), x.args[2:end]) &&
            get(scope.data, x.args[1], nothing) isa AbstractArray{<:Real,length(x.args)-1}
    end
    Meta.isexpr(x, :call) || return false
    f = first(x.args) isa Function ? first(x.args) : _sb_cell_function(_sb_cell_binding(scope, first(x.args)))
    _sb_number_of_numbers(f, length(x.args) - 1) && all(arg -> _sb_is_single(arg, scope), x.args[2:end])
end

# The call without the marks of its arguments that hold cells or are a matrix
# (`_brm_cell_component_call`), which go to `cells`.
function _brm_cell_call_arguments!(cells::_BRMCallCells, component, call)
    plain(@nospecialize(x)) = x
    function plain(x::Expr)
        Meta.isexpr(x, :brm_component_cells, 1) || return Expr(x.head, map(plain, x.args)...)
        push!(cells.names, only(x.args))
        push!(cells.matrices, only(x.args))
        only(x.args)
    end
    function argument(input, x)
        if Meta.isexpr(x, :brm_matrix_argument, 2)
            cells.shapes[input] = something(x.args[2])
            return plain(x.args[1])
        end
        Meta.isexpr(x, :brm_cell_argument, 2) || return plain(x)
        cells.inputs[input] = something(x.args[2])
        plain(x.args[1])
    end
    keyword(x) = Meta.isexpr(x, :kw, 2) ? Expr(:kw, x.args[1], argument(x.args[1], x.args[2])) : x
    position = 0
    args = map(call.args[2:end]) do arg
        Meta.isexpr(arg, :parameters) && return Expr(:parameters, map(keyword, arg.args)...)
        Meta.isexpr(arg, :kw) && return keyword(arg)
        position += 1
        position <= length(component.inputs) ? argument(component.inputs[position], arg) : plain(arg)
    end
    Expr(:call, first(call.args), args...)
end

# Preserve the enclosing model's named scalar data, including resolved fitted
# constants, for a component's prior checks. Cell formals and locals are
# excluded by the same free-reference walk as the enclosing operation.
function _rk_cell_scalar_captures(@nospecialize(brmi::BRMI), cell)
    captures = Dict{Symbol,Any}()
    for key in _brm_operation_references!(Set{Symbol}(), cell)
        _brm_has_operation(brmi, key) || continue
        column = _brm_operation(brmi, key)
        _brm_data_scalar_name(column) === nothing || (captures[key] = column)
    end
    captures
end


_rk_cell_component(call) = error("RK backend: internal: a component marker was evaluated")
_rk_is_cell_component(statement) = Meta.isexpr(statement, :(=), 2) &&
    Meta.isexpr(last(statement.args), :call) &&
    first(last(statement.args).args) === _rk_cell_component
_rk_prepared_cell_component(statement) = statement.args[2].args[3]
_rk_cell_component_observations(statement) = get(_rk_prepared_cell_component(statement), :observed, ())

# Each record has its own fitted group labels. Both the row lookup and the
# number of coefficient rows read that input of the shared submodel.
function _rk_collection_smooth_inputs!(plan)
    taken = Set{Symbol}(keys(plan.columns))
    for predictor in plan.regression.predictors, (i, term) in pairs(predictor.terms)
        term.kind === :hsgp && haskey(term.options, :group_index) || continue
        levels = _rk_ast_fresh_name(string(term.options.id, "_fitted_levels"), taken)
        plan.columns[levels] = term.options.group_levels
        options = merge(term.options, (; collection_levels=levels))
        predictor.terms[i] = _RKTermSpec(term.kind, term.columns, options, term.addressee, term.label)
    end
end

# Prepare cell inputs with the enclosing plan. A cached emitted program can
# then bind a new design without emitting again or mutating a kernel's columns.
function _rk_prepare_cell_component!(lhs, call, scope, kernel_name, params, inputs,
        kernel_columns, reserved, captures)
    component = _brm_component_cell_head(call, scope)
    rhs = _brm_component_cell_ir(component, call, scope, captures)
    defs, statements = Expr[], Expr[]
    columns, bound = Dict{Symbol,Any}(), Pair{Symbol,Any}[]
    sliced = Set{Symbol}()
    fit_inputs = Dict{Symbol,Symbol}()
    input_labels = _RKComponentLabels()
    level_records = NamedTuple[]
    sources = Dict(param => input.source for (param, input) in zip(params, inputs)
        if haskey(kernel_columns, input.source))
    calls = nothing
    records = ()
    plans = ()
    adaptive = NamedTuple[]
    transforms = ()
    observed = ()
    member_axis = nothing
    law = nothing
    for axis in values(kernel_columns)
        axis isa _BRMCollectionAxis && !isempty(axis.path) && last(axis.path) === lhs || continue
        raw = Dict(param => kernel_columns[source] for (param, source) in sources)
        calls = _brm_collection_cell_calls(component, rhs, raw, length(axis))
        isnothing(calls) || _brm_check_member_budgets(axis, component, first(calls))
        member_axis = axis
        break
    end
    if isnothing(calls)
        claimed = _rk_submodel_rhs!(defs, statements, columns, bound, lhs, component, rhs)
        law = claimed.law
        called = (claimed.component.plan,)
        records_of_call, row_cells = claimed.component.coordinates, claimed.component.row_cells
        merge!(input_labels, claimed.labels)
    else
        member_programs() = map(eachindex(calls)) do i
            defs, body = Expr[], Expr[]
            data, bindings = Dict{Symbol,Any}(), Pair{Symbol,Any}[]
            member = _brm_collection_member_context(member_axis, i) do
                _rk_submodel_rhs!(defs, body, data, bindings, lhs, component, calls[i];
                    cell=(; sources, position=i))
            end
            (; defs, body, data, bindings, member.fits, member.labels, member.coordinates, member.transforms,
                member.observed, member.plan, member.levels, member.law,
                member.source, member.replay, member.fitted_names, member.row_cells)
        end
        shared(programs) = (head = first(programs); all(p -> p.defs == head.defs &&
            p.body == head.body && keys(p.data) == keys(head.data) &&
            p.bindings == head.bindings && p.fits == head.fits && p.law == head.law, programs))
        programs = member_programs()
        # Members whose constants read different numbers read them as data, and
        # then share one program. An older spelling replays as it was written.
        if !shared(programs) && !_rk_number_component_inputs() && !_rk_component_constants_as_data()
            programs = task_local_storage(member_programs, _RK_COMPONENT_CONSTANTS_AS_DATA, true)
        end
        head = first(programs)
        shared(programs) ||
            throw(_rk_number_component_inputs() ? _RKMembersDiffer() :
                ArgumentError("component `$(component.name)` has different programs within a collection variant"))
        append!(defs, head.defs)
        append!(statements, head.body)
        append!(bound, head.bindings)
        merge!(fit_inputs, head.fits)
        merge!(input_labels, head.labels)
        # Transport shares the declarations without adaptive-only records.
        # Centering needs each member's own levels, scales and predictor geometry.
        records = _rk_strip_adaptive_records!(copy(head.coordinates))
        level_records = head.levels
        records_of_call, row_cells = head.coordinates, head.row_cells
        plans = called = Tuple(p.plan for p in programs)
        project = any(r -> r.kind in (:ranef, :stratified_ranef, :r2d2_ranef), head.coordinates)
        if project || any(r -> r.kind === :hsgp, records)
            for p in programs
                push!(adaptive, (; source=project ? p.source : nothing,
                    replay=project ? p.replay : nothing, p.coordinates))
            end
        end
        observed = head.observed
        law = head.law
        transforms = map(p -> p.transforms, programs)
        for key in keys(head.data)
            columns[key] = [p.data[key] for p in programs]
            push!(sliced, key)
        end
    end
    fields = Dict{Symbol,Symbol}()
    for (name, value) in sort!(collect(columns); by=first)
        outer = _rk_ast_fresh_name(string(kernel_name, "_", name), reserved)
        fields[name] = outer
        kernel_columns[outer] = value
    end
    preparations = statements[1:end-1]
    for statement in preparations
        name = first(_brm_undoc(statement).args)
        fields[name] = _rk_ast_fresh_name(string(kernel_name, "_", name), reserved)
        isnothing(calls) || push!(sliced, name)
    end
    fits = Dict{Symbol,Symbol}(fields[input] => get(fields, source, get(sources, source, source))
        for (input, source) in fit_inputs)
    labels = _RKComponentLabels(fields[input] => label for (input, label) in input_labels)
    responses = Tuple(get(fields, key, get(sources, key, key)) for key in observed)
    levels = [(; r..., level_set=get(fields, r.level_set, r.level_set),
        columns=Tuple(get(fields, c, get(sources, c, c)) for c in r.columns))
        for r in level_records]
    # The fitted basis of a smooth is lifted twice, first out of its
    # component and then over the plate. Keep the actual names at both steps.
    fitted_names = isempty(adaptive) ? Dict{Symbol,Symbol}() :
        Dict(key => fields[name] for (key, name) in head.fitted_names)
    # Whether a design's values must be compared with fitted levels
    # (`_rk_plan_compared_levels`). They stand in each cell's own rows here.
    compares = any(plan -> !isempty(_rk_plan_compared_levels(plan)), called)
    (; defs, statement=last(statements), preparations, bound, fields, sliced, fits, labels,
        coordinates=records, plans, adaptive, fitted_names, transforms, observed=responses, levels,
        compares, law=_rk_canonical_component_law(law),
        # What finds the call's own values in the graph (`_rk_component_calls`).
        call=(; plans=called, coordinates=records_of_call, row_cells))
end

# Lift the member's existing fitted recipes over its input cells. Each named
# summary remains a data-only graph value, so RKPPL can freeze it independently
# of the training columns. Mapping a recipe preserves ragged results and uses
# each member's own fit; no preprocessing is evaluated by this emitter.
function _rk_component_fitted_cells!(statements, definitions, taken, prepared, renames)
    sliced = Set(renames[name] for name in prepared.sliced)
    for original in prepared.preparations
        statement = _rk_rename_symbols(original, renames)
        name, rhs = _brm_undoc(statement).args
        inputs = sort!(collect(intersect(_rk_source_symbols!(Set{Symbol}(), rhs), sliced)))
        if isempty(inputs)
            push!(statements, statement)
            continue
        end
        recipe = _rk_ast_fresh_name(string(name, "_by_member"), taken)
        scalar = Expr(:->, Expr(:tuple, inputs...), rhs)
        body = Expr(:block, Expr(:return, Expr(:call, :map, scalar, inputs...)))
        definition = Expr(:function, Expr(:call, recipe, inputs...), body)
        push!(definitions, _rk_documented_definition(definition,
            @_rk_definition_doc("Compute each collection member's fitted summary from its own inputs.")))
        push!(statements, Expr(:(=), name, Expr(:call, recipe, inputs...)))
    end
end

function _rk_component_cell_statement(statement, kernel, definitions, bindings, taken, statements;
        laws=nothing)
    lhs, marker = statement.args
    prepared = marker.args[3]
    law = prepared.law
    stated = laws !== nothing && _rk_law_spelling() >= 7 && law !== nothing
    defs = stated ? law.definitions : prepared.defs
    renames = copy(prepared.fields)
    for name in (_rk_source_definition(def).name for def in defs)
        renames[name] = _rk_ast_fresh_name(string(kernel.name, "_", name), taken)
    end
    for (name, value) in prepared.bound
        # Keep compiler-known callables under their native names, including
        # distribution heads that also occur in a prior inside the cell.
        shared = isdefined(@__MODULE__, name) && getfield(@__MODULE__, name) === value
        outer = shared ? name : _rk_ast_fresh_name(string(kernel.name, "_", name), taken)
        shared || (renames[name] = outer)
        push!(bindings, outer => value)
    end
    append!(definitions, (_rk_rename_symbols(def, renames) for def in defs))
    _rk_component_fitted_cells!(statements, definitions, taken, prepared, renames)
    stated && _rk_record_law!(laws, renames[law.entry],
        Any[_rk_rename_symbols(s, renames) for s in law.overlay])
    emitted = _rk_rename_symbols(prepared.statement, renames)
    apply = emitted.args[3]
    if !isempty(prepared.sliced)
        outer = Set(renames[key] for key in prepared.sliced)
        apply = Expr(:call, apply.args[1], (arg in outer ?
            Expr(:brm_collection_slice, arg) : arg for arg in apply.args[2:end])...)
    end
    Expr(:(=), lhs, Expr(:call, _rk_cell_component, apply))
end
