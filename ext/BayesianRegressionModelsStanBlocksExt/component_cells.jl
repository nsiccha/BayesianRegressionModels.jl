# Moved from src/component_cells.jl: the definitions that use StanBlocks.

# One cell's call of a component, compiled with the enclosing model's scalar
# data (`captures`) at its values and every other input symbolic.
function _sb_component_cell_fit(component, call, scope::Module, captures, outputs=(), flags=(;),
        kinds=(;), ones=(), single=nothing)
    rhs = _brm_component_cell_ir(component, call, scope, captures, outputs, flags, kinds, ones)
    # A replay with new data has the call that the build has checked.
    isnothing(single) || _sb_check_cell_defaults(component, rhs, single)
    instance, formals = _brm_separate_component_inputs(component,
        _brm_component_instance(component, rhs))
    compiled = SBBRMI(instance; mod=component.scope, total_groups=(),
        _component_output=_brm_component_results(component))
    (; rhs, compiled, formals)
end

# The enclosing model owns the data of the component's body (a declared
# vector's length, a data-only argument), as it does for a model-scope call
# (`_sb_submodel_rhs!`), and the call passes each one by keyword. StanBlocks
# sizes a cell's parameters outside the cell, where a datum of the submodel
# itself has no name.
function _sb_component_cell_call(component, call, scope::_SBCellScope, lhs)
    (; data, captures, plate) = scope
    outputs, flags, kinds = copy(scope.outputs), copy(scope.flags), _sb_argument_kinds(component, call, scope)
    ones, unsure = _sb_cell_single_inputs(component, call, scope)
    (; rhs, compiled, formals) = _sb_component_cell_fit(component, call, scope.mod, captures,
        outputs, flags, kinds, ones, scope.single)
    result = _sb_component_cell_return!(scope, component, compiled.parent, lhs)
    # StanBlocks stores no true/false array in a cell.
    if _sb_returns_mask(result) || _sb_returns_mask(compiled.model)
        throw(ArgumentError("SBBRMI: component `$(component.name)`, or one it calls, returns a " *
            "true/false array in a cell, which the Stan code BRM writes does not keep. Return " *
            "the positions, `findall(mask)`"))
    end
    body = Expr(:block, compiled.model.model.args..., result)
    read = _sb_component_reads(compiled, body)
    passed(input, value) = input in unsure ? Expr(:call, brm_passed_cells, _sb_typed_cells(value)) :
        value isa Symbol && value in scope.returned ? Expr(:call, brm_collected_cells, value) :
        _sb_typed_cells(value)
    inputs = Any[Expr(:kw, input, passed(input, _sb_unmasked(_sb_scalar_expr(value, data))))
        for (input, value) in zip(formals, _brm_component_arguments(component, rhs))
        if input in read]
    columns = Dict{Symbol,Symbol}()
    stem = string(plate, "_", something(_sb_bound_name(lhs), component.name), "_component_")
    taken = union!(get(data, _SB_COMPONENT_NAMES_KEY, Set{Symbol}()), keys(data))
    for (key, value) in sort!(collect(compiled.data); by=first)
        (key in formals || !(key in read)) && continue
        outer = _rk_ast_fresh_name(string(stem, key), taken)
        data[outer] = value
        columns[key] = outer
        push!(inputs, Expr(:kw, key, outer))
    end
    isempty(columns) || _sb_record_preproc!(data,
        _brm_component_replay_key(_rk_ast_fresh_name(string(stem, "call"), taken)),
        PreprocEntry(:component_cell, _BRMComponentCellReplay(component, call, scope.mod,
            captures, compiled, columns, outputs, flags, kinds, ones), nothing, true))
    model = _sb_slic(body, Dict{Symbol,Any}(), compiled.model)
    Expr(:call, model, Expr(:parameters, inputs...))
end

# A component that a cell calls reads what it is given by its type in Stan, which is right
# for one cell and, after `brm_passed_cells`, for a list.
_sb_typed_cells(@nospecialize(x)) = x
_sb_typed_cells(x::Expr) = Expr(x.head, (arg === brm_unsure_cells ? brm_plate_cell : _sb_typed_cells(arg)
    for arg in x.args)...)

# The cell stores what it names as numbers, and `scope` keeps what each one holds: the
# value of `lhs`, or its fields by the private names of the component's results, by which
# the cell reads them (`_brm_cell_component_reads`).
function _sb_component_cell_return!(scope, component, parent, lhs)
    result = _sb_component_return(component, parent)
    lhs isa Symbol || return result
    names = _brm_component_results(component)
    single = length(names) == 1
    held = [_sb_flags(parent, name) for name in names]
    _sb_name_flags!(scope, lhs, single ? only(held) : _sb_record_flags(names, held))
    # What a plate of the component filled is read by cell, as an output of the model is.
    if single && _sb_returns_cells(component, parent, only(names))
        push!(scope.outputs, lhs)
        push!(scope.returned, lhs)
    end
    single && return Expr(:return, _sb_stored_numbers(only(result.args)))
    fields = only(only(result.args).args).args
    Expr(:return, Expr(:tuple, Expr(:parameters,
        (Expr(:kw, field.args[1], _sb_stored_numbers(field.args[2])) for field in fields)...)))
end
_sb_stored_numbers(@nospecialize(x)) = _sb_unmasked(x) === x ? x : _sb_mask_numbers(x)
_sb_returns_mask(@nospecialize(_x)) = false
_sb_returns_mask(x::StanBlocks.SlicModel) = _sb_returns_mask(x.model)
_sb_returns_mask(x::Expr) = x.head === :return ? _sb_holds_mask(x) : any(_sb_returns_mask, x.args)
_sb_holds_mask(@nospecialize(x)) = x === brm_mask
_sb_holds_mask(x::Expr) = any(_sb_holds_mask, x.args)

# A frozen replay keeps the fitted values. A refit replay takes the scalar
# data the new frame supplies, and computes the component's data from them.
function _sb_replay_component_cell!(new_data, new_preproc, handled, key, entry, sb, df, freeze)
    record = entry.const_
    captures = freeze ? record.captures : Dict{Symbol,Any}(
        name => NamedColumn(name, DataColumn(
            _sb_refit_scalar(name, _brm_data_value(column), sb, new_data, df)))
        for (name, column) in record.captures)
    fitted = record.fitted
    if any(name -> !isequal(_brm_data_value(captures[name]),
            _brm_data_value(record.captures[name])), keys(captures))
        fitted = _sb_component_cell_fit(record.component, record.call, record.scope,
            captures, record.outputs, record.flags, record.kinds, record.single).compiled
        _sb_cell_formula_syntax(fitted.model.model) ==
            _sb_cell_formula_syntax(record.fitted.model.model) || throw(ArgumentError(
            "component `$(record.component.name)` has different declarations for these " *
            "scalar data; build a new model"))
    end
    for (inner, outer) in record.columns
        new_data[outer] = deepcopy(fitted.data[inner])
        push!(handled, outer)
    end
    new_preproc[key] = PreprocEntry(:component_cell, _BRMComponentCellReplay(record.component,
        record.call, record.scope, captures, fitted, record.columns, record.outputs,
        record.flags, record.kinds, record.single), entry.raw_ref,
        entry.dim_coupled)
    nothing
end

# A scalar's value on a refit replay: a resolved `constant(...)` as evaluated on
# the new frame, a scalar field the frame supplies, or the fitted value.
function _sb_refit_scalar(name, value, sb, new_data, df)
    fitted = get(sb.preproc, name, nothing)
    fitted isa PreprocEntry && fitted.kind === :constant && return new_data[name]
    _brm_df_has_column(df, name) ? _brm_df_column(df, name) : value
end
