# Moved from src/component_backends.jl: the definitions that use StanBlocks.

# mi(v) declares v locally. The submodel receives its observed entries and
# row indices, even when the caller supplied a complete vector.
function _sb_component_reads(compiled, body)
    reads = _rk_source_symbols!(Set{Symbol}(), body)
    for entry in values(compiled.preproc)
        entry.kind === :missing_response && delete!(reads, entry.raw_ref)
    end
    reads
end

# Whether a result holds cells: of the component's plate, or matrix cells that the call
# gave it, returned as they are.
_sb_returns_cells(component::BRMComponent, parent, result) =
    any(output -> first(output) === result, _brm_component_cell_outputs(component, parent)) ||
    _brm_returns_given_matrices(parent, result)

# The caller reads a returned value by cell, also where Stan stores the cells as
# matrix columns.
function _sb_return_cells!(result, component::BRMComponent, compiled)
    held = Set{Symbol}(filter(result -> _sb_returns_cells(component, compiled.parent, result),
        collect(_brm_component_results(component))))
    wrap(x) = x
    wrap(x::Symbol) = x in held ? Expr(:call, brm_collected_cells, x) : x
    wrap(x::Expr) = Meta.isexpr(x, :kw, 2) ? Expr(:kw, first(x.args), wrap(last(x.args))) :
        Expr(x.head, map(wrap, x.args)...)
    map!(wrap, result.args, result.args)
    result
end

function _sb_submodel_rhs!(statements, data, target::Symbol,
        component::BRMComponent, call)
    instance, formals = _brm_separate_component_inputs(component,
        _brm_component_instance(component, call))
    compiled = SBBRMI(instance; mod=component.scope, total_groups=(),
        _component_output=_brm_component_results(component))
    args = _brm_component_arguments(component, call)
    # Pass only the inputs the compiled body reads. A grouping input's labels
    # are prepared into the component's own index data (`unit_idx`), and the
    # raw label column is not Stan data in the parent.
    read = _sb_component_reads(compiled, compiled.model.model)
    inputs = Pair{Symbol,Any}[input => _sb_scalar_expr(value, data)
        for (input, value) in zip(formals, args) if input in read]
    columns = Dict{Symbol,Symbol}()
    taken = get(data, _SB_COMPONENT_NAMES_KEY, Set{Symbol}())
    union!(taken, keys(data))
    for (key, value) in sort!(collect(compiled.data); by=first)
        key in formals && continue
        outer = _rk_ast_fresh_name(string(target, "_component_", key), taken)
        data[outer] = value
        columns[key] = outer
        push!(inputs, key => outer)
    end
    result = _sb_component_return(component, compiled.parent)
    _sb_return_cells!(result, component, compiled)
    body = Expr(:block, compiled.model.model.args..., result)
    submodel = _sb_slic(body, Dict{Symbol,Any}(), compiled.model)
    keywords = Expr(:parameters, (Expr(:kw, key, value) for (key, value) in inputs)...)
    push!(statements, Expr(:call, :~, target, Expr(:call, submodel, keywords)))
    # A nested call can take a number the enclosing call computes. Its replay
    # reads that number by the enclosing input's name.
    recorded = _brm_bind_data_inputs(value -> value isa Real, call)
    _sb_record_preproc!(data, _brm_component_replay_key(target), PreprocEntry(
        :brm_component, _BRMComponentReplay(component, target, recorded, compiled, columns,
            formals), target, true))
    :component
end
