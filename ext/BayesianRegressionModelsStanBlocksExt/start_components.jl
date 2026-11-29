# Moved from src/start_components.jl: the definitions that use StanBlocks.

function _brm_sb_component_scope(scope, path, names, parent_d)
    prefix = _brm_sb_component_prefix(path)
    plan = _brm_plan_of(scope.fitted)
    model = plan.model
    typed = _sb_slic(model.model,
        merge(model.data, _brm_sb_component_input_placeholders(scope, path, model, parent_d)),
        model.mod, model.observations)
    own = Base.invokelatest(StanBlocks.stan_descriptor, typed)
    kinds = Dict(o.name => o.kind for o in parent_d.stan.outputs)
    outputs = map(own.outputs) do o
        kind = get(kinds, Symbol(prefix, o.name), o.kind)
        kind === o.kind ? o : _brm_with_field(o, :kind, kind)
    end
    stan = _brm_with_field(own, :outputs, outputs)
    d = _brm_descriptor(plan, stan, Dict{Symbol,Any}(), Dict{Symbol,String}(), ())
    (; d, prefix, names=_brm_sb_component_local_names(names, prefix))
end
