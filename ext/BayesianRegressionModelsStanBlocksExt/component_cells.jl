# Moved from src/component_cells.jl: the definitions that use StanBlocks.

function _sb_component_cell_call(component, call, scope)
    rhs = _brm_component_cell_ir(component, call, scope)
    instance, formals = _brm_separate_component_inputs(component,
        _brm_component_instance(component, rhs))
    compiled = SBBRMI(instance; mod=component.scope, total_groups=(),
        _component_output=_brm_component_results(component))
    data = Dict(k => v for (k, v) in compiled.data if !(k in formals))
    body = Expr(:block, compiled.model.model.args..., _sb_component_return(component))
    model = _sb_slic(body, data, compiled.model)
    read = _rk_source_symbols!(Set{Symbol}(), compiled.model.model)
    inputs = Expr(:parameters, (Expr(:kw, input, _sb_scalar_expr(value, data))
        for (input, value) in zip(formals, _brm_component_arguments(component, rhs))
        if input in read)...)
    Expr(:call, model, inputs)
end
