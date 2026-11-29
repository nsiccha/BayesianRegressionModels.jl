# Moved from src/component_backends.jl: the definitions that use StanBlocks.

function _sb_submodel_rhs!(statements, data, target::Symbol,
        component::BRMComponent, call)
    instance = _brm_component_instance(component, call)
    compiled = SBBRMI(instance; mod=component.scope, total_groups=(),
        _component_output=_brm_component_results(component))
    args = _brm_component_arguments(component, call)
    # Pass only the inputs the compiled body reads. A grouping input's labels
    # are prepared into the component's own index data (`unit_idx`), and the
    # raw label column is not Stan data in the parent.
    read = _rk_source_symbols!(Set{Symbol}(), compiled.model.model)
    inputs = Pair{Symbol,Any}[input => _sb_scalar_expr(value, data)
        for (input, value) in zip(component.inputs, args) if input in read]
    columns = Dict{Symbol,Symbol}()
    taken = get(data, _SB_COMPONENT_NAMES_KEY, Set{Symbol}())
    union!(taken, keys(data))
    for (key, value) in sort!(collect(compiled.data); by=first)
        key in component.inputs && continue
        outer = _rk_ast_fresh_name(string(target, "_component_", key), taken)
        data[outer] = value
        columns[key] = outer
        push!(inputs, key => outer)
    end
    result = _sb_component_return(component)
    if _brm_component_cell_output(component, instance) !== nothing
        result.args[1] = Expr(:call, brm_plate_cells, component.result)
    end
    body = Expr(:block, compiled.model.model.args..., result)
    submodel = _sb_slic(body, Dict{Symbol,Any}(), component.scope,
        compiled.model.observations)
    keywords = Expr(:parameters, (Expr(:kw, key, value) for (key, value) in inputs)...)
    push!(statements, Expr(:call, :~, target, Expr(:call, submodel, keywords)))
    _sb_record_preproc!(data, _brm_component_replay_key(target), PreprocEntry(
        :brm_component, _BRMComponentReplay(component, target, call, compiled, columns),
        target, true))
    :component
end
