# Row provenance and scalar result types are separate facts. An opaque
# operator's vector has no declared rows, but a whole-value reduction can
# still supply a scalar offset. Check that result in the graph, at the exact
# reduction, before composing it with row values. No sampled values are
# invented, and a vector-valued sum never borrows a neighbouring vector's axis.
const _RK_OFFSET_SCALAR_KERNEL = :(offset_scalar(value) = begin
    result = value isa Real ? value : throw(ArgumentError(
        "RK backend: an offset reduction must return one real scalar; " *
        "a vector-valued reduction needs an explicit row selection"))
    return result
end)

_rk_offset_value_expr!(bindings, value, taken) = value
function _rk_offset_value_expr!(bindings, value::Expr, taken)
    value.head === :brm_offset_value &&
        return _rk_value_expr!(bindings, only(value.args), taken)
    Expr(value.head, (_rk_offset_value_expr!(bindings, arg, taken) for arg in value.args)...)
end

_rk_offset_predictors(plan::_RKStructuralPlan) = plan.predictors
_rk_offset_predictors(plan::_RKValuePlan) = plan.regression.predictors

# Callable aliases differ across component scopes. Compare their actual
# bindings, keeping variable names local to the selected scope.
function _rk_reduction_key(value, bindings)
    value isa Expr || return value
    args = map(arg -> _rk_reduction_key(arg, bindings), value.args)
    if value.head === :call && !isempty(args) && first(args) isa Symbol
        args[1] = get(bindings, first(args), first(args))
    elseif value.head === :. && length(args) == 2 && Meta.isexpr(args[2], :tuple) &&
            first(args) isa Symbol
        args[1] = get(bindings, first(args), first(args))
    end
    Expr(value.head, args...)
end

function _rk_reduction_matches(value, key, bindings)
    value isa Expr && key isa Expr || return isequal(value, key)
    value.head === key.head && length(value.args) == length(key.args) || return false
    callable = value.head === :call || (value.head === :. && length(value.args) == 2 &&
        Meta.isexpr(value.args[2], :tuple))
    all(eachindex(value.args)) do i
        arg = value.args[i]
        i == 1 && callable && arg isa Symbol && (arg = get(bindings, arg, arg))
        _rk_reduction_matches(arg, key.args[i], bindings)
    end
end

function _rk_guard_reduction(value, keys, expression, bindings, callee, found)
    if !(value isa Expr)
        any(key -> isequal(value, key), keys) || return value
        found[] = true
        return Expr(:call, callee, expression)
    end
    # The same expression can witness more than one offset. Keep one guard.
    if Meta.isexpr(value, :call, 2) && first(value.args) === callee
        any(key -> _rk_reduction_matches(last(value.args), key, bindings), keys) && (found[] = true)
        return value
    end
    if any(key -> _rk_reduction_matches(value, key, bindings), keys)
        found[] = true
        return Expr(:call, callee, expression)
    end
    # LHS declarations and callable heads are names, not reads of a formal
    # input. This also keeps component signatures intact for a scalar proof
    # on an argument whose reduction happened outside the component.
    start = value.head in (:(=), :function, :call) ? 2 : 1
    Expr(value.head, (i < start ? arg :
        _rk_guard_reduction(arg, keys, expression, bindings, callee, found)
        for (i, arg) in enumerate(value.args))...)
end

# Resolve an authored component path through retained emission metadata,
# not by guessing private definition names. Locals keep their names; helper
# bindings and fitted inputs follow the component's recorded renames.
function _rk_reduction_scope(plan, scope, cells)
    entry = nothing
    renames = Dict{Symbol,Symbol}()
    for target in scope
        assignment = only(a for a in plan.assignments
            if a isa _RKPreparedSubmodelAssignment && a.name === target)
        metadata = assignment.component
        entry = get(renames, metadata.entry, metadata.entry)
        local_names = Dict(key => get(renames, val, val) for (key, val) in metadata.renames)
        merge!(renames, local_names)
        cells = Dict{Symbol,Symbol}()
        prefix = string(target, ".")
        for (path, record) in metadata.row_cells
            startswith(string(path), prefix) || continue
            output = Symbol(chopprefix(string(path), prefix))
            cells[output] = get(renames, record.cells, record.cells)
        end
        plan = metadata.plan
    end
    (; entry, renames, cells)
end

function _rk_offset_scalar_reductions!(defs, statements, bindings, taken, plan,
        cells=Dict{Symbol,Symbol}())
    proofs = [proof for predictor in _rk_offset_predictors(plan) for term in predictor.terms
        if _rk_model_offset(term) for proof in _rk_scalar_reductions(term.options.axis)]
    isempty(proofs) && return nothing
    callee = _rk_shared_definition!(defs, taken, _RK_OFFSET_SCALAR_KERNEL; kernel=true,
        doc=@_rk_definition_doc("""
            A whole-value reduction used as a scalar formula offset.

            Returns a real scalar unchanged and rejects vector-valued results.
            This establishes no row alignment for the operator's input."""))
    for proof in proofs
        scope = _rk_reduction_scope(plan, proof.scope, cells)
        prepared = _rk_plate_cell_reads(proof.expression, scope.cells)
        expression = _rk_rename_symbols(_rk_value_expr!(bindings, prepared, taken), scope.renames)
        # Inline offset expressions were emitted with the regression before
        # the plate's cell bindings existed; named assignments already use
        # those bindings. Both spellings must check the same whole-cell value.
        inline = _rk_rename_symbols(_rk_value_expr!(bindings, proof.expression, taken), scope.renames)
        callable_bindings = Dict(bindings)
        keys = (_rk_reduction_key(expression, callable_bindings),
            _rk_reduction_key(inline, callable_bindings))
        found = Ref(false)
        if scope.entry === nothing
            map!(value -> _rk_guard_reduction(value, keys, expression, callable_bindings, callee, found),
                statements, statements)
        else
            index = findfirst(def -> _rk_source_definition(def).name === scope.entry, defs)
            index === nothing && error("offset scalar proof lost component `$(scope.entry)`")
            defs[index] = _rk_guard_reduction(defs[index], keys, expression, callable_bindings, callee, found)
        end
        found[] || error("RK backend: offset scalar proof lost its reduction `$expression`")
    end
    nothing
end
