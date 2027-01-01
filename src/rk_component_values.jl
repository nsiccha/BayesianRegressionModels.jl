# Where the graph of an RKBRMI holds the values of one component call, by the
# address `submodel=` takes on an SBBRMI descriptor: a call's target, its
# `(path..., target)` tuple, or `(collection, key)` for a record's member.
# RKPPL names a call's local by its path (`left.part.b`). A `@plate` calls its
# component once per index, so one graph value holds that local of every index,
# and the members of a collection variant are the indices of one such plate.

# Each component call of `rk`: its `path`, the graph name `value` of the call,
# the entry `member` of that value which belongs to a keyed member (`nothing`
# for a call that owns the whole value), and what resolves the call's locals.
function _rk_component_calls(rk::RKBRMI)
    # The inventory before the fit's activity analysis: a call nothing observes
    # has generated quantities, and no fitted declaration.
    records = _rk_once!(_rk_complete_records, rk.plan, rk.prepared.coordinates)
    _rk_component_calls!(NamedTuple[], rk.plan, records, (), "", nothing,
        _brm_collection_paths(brm_source(rk)))
end

_rk_component_calls!(calls, _plan, _records, _path, _scope, _member, _axes) = calls
function _rk_component_calls!(calls, plan::_RKValuePlan, records, path, scope, member, axes)
    for assignment in _brm_statements(plan.assignments)
        if assignment isa _RKPreparedSubmodelAssignment
            call = assignment.component
            call === nothing && continue
            address = (path..., assignment.name)
            value = string(scope, assignment.name)
            push!(calls, (; path=address, value, member, target=assignment.name,
                call.definition, call.row_cells, returned=Dict{Symbol,Symbol}()))
            _rk_component_calls!(calls, call.plan, call.coordinates, address,
                string(value, "."), member, axes)
        elseif assignment isa _RKPreparedKernelAssignment
            _rk_cell_component_calls!(calls, plan, assignment, records, path, scope, member, axes)
        end
    end
    calls
end

function _rk_cell_component_calls!(calls, plan, kernel, records, path, scope, member, axes)
    for statement in kernel.body
        _rk_is_cell_component(statement) || continue
        target = first(statement.args)
        definition = _brm_component_cell_head(statement.args[2].args[2], kernel.scope)
        call = _rk_prepared_cell_component(statement).call
        # The plate declares the call under a name no model value has.
        value = string(scope, only(r.declaration for r in records
            if r.kind === :cell_component && r.kernel === kernel.name && r.name === target))
        # Collections are declared at model scope only.
        axis = isempty(path) ? get(axes, (kernel.name, target), nothing) : nothing
        members = axis === nothing ? (((path..., kernel.name, target), member),) :
            Tuple(((axis.collection, key), i) for (i, key) in enumerate(axis.keys))
        returned = axis === nothing ? Dict{Symbol,Symbol}() :
            _rk_collection_return_outputs(plan, axis)
        for (i, (address, entry)) in enumerate(members)
            push!(calls, (; path=address, value, member=entry, target, definition,
                call.row_cells, returned))
            _rk_component_calls!(calls, call.plans[i], call.coordinates, address,
                string(value, "."), entry, axes)
        end
    end
end

function _rk_component_call(rk::RKBRMI, address, caller)
    calls = _rk_component_calls(rk)
    found = if address isa Symbol
        filter(call -> last(call.path) === address, calls)
    elseif address isa Tuple{Vararg{Union{Int,Symbol}}}
        filter(call -> call.path == address, calls)
    else
        throw(ArgumentError("$caller: `submodel=` takes a call's target `Symbol`, its " *
            "`(path..., target)` tuple or a record member's `(collection, key)`; " *
            "got `$(repr(address))`"))
    end
    length(found) == 1 && return only(found)
    spelled(calls) = join((repr(call.path) for call in calls), ", ")
    isempty(found) || throw(ArgumentError("$caller: `submodel=$(repr(address))` names " *
        "$(length(found)) component calls; pass the full address of one: $(spelled(found))"))
    throw(ArgumentError("$caller: the model has no component call `$(repr(address))`; " *
        (isempty(calls) ? "it calls none" : "its calls are $(spelled(calls))")))
end

# The value `name` of `call`, as `(; output, source, port)`. `output` is the name
# the program lists. For a `@plate` output, `source` holds its cells and `output`
# their entries end to end. `port` is the graph value to read: `source`, except
# for the field a component's RKPPL return states (`_rk_component_return`), which
# the graph holds as the value of the call. A generated draw has the call's record
# under that name instead. A returned field is read before a local of the same
# name. `roles` lists the program's names, and `cells` the model's plate outputs.
function _rk_component_value(call, name::Symbol, roles, cells, caller)
    if haskey(call.returned, name)
        output = call.returned[name]
        source = get(cells, output, output)
        return (; output, source, port=source)
    end
    names = Set{Symbol}(Iterators.flatten(values(roles)))
    scoped(x) = Symbol(call.value, ".", x)
    fields = _brm_component_fields(call.definition)
    local_name = fields === nothing ? name : get(fields, name, name)
    output = scoped(local_name)
    if output in names
        local_name === first(_brm_component_results(call.definition)) &&
            return (; output, source=output, port=Symbol(call.value))
        record = get(call.row_cells, Symbol(call.target, ".", local_name), nothing)
        raw = record === nothing ? output : scoped(record.cells)
        source = raw in names ? raw : output
        return (; output, source, port=source)
    end
    available = _rk_component_value_names(call, names)
    throw(ArgumentError("$caller: the component call `$(repr(call.path))` has no graph value " *
        "`$name`; it has " * (isempty(available) ? "none" : join(available, ", "))))
end

# The values of `call` a caller can ask for, in the order of the program: what
# its component returns and the locals its source names.
function _rk_component_value_names(call, names)
    written = _rk_source_names!(Set{Symbol}(), brm_source(call.definition))
    prefix = string(call.value, ".")
    found = Symbol[]
    for name in names
        text = string(name)
        startswith(text, prefix) || continue
        local_name = Symbol(chopprefix(text, prefix))
        local_name in written && push!(found, local_name)
    end
    fields = _brm_component_fields(call.definition)
    fields === nothing || append!(found, (field for (field, local_name) in pairs(fields)
        if haskey(call.returned, field) || Symbol(prefix, local_name) in names))
    sort!(unique!(found); by=string)
end
_rk_source_names!(names, _x) = names
_rk_source_names!(names, x::Symbol) = push!(names, x)
function _rk_source_names!(names, x::Expr)
    foreach(arg -> _rk_source_names!(names, arg), x.args)
    names
end

# The type of a graph value, or `Any` for one the fitted graph does not hold.
# Implemented by the ReactiveKernels extension.
function _rk_graph_value_type end
_rk_output_type(@nospecialize(T)) = T <: Integer ? :int : T <: Real ? :real :
    T <: AbstractVector{<:Real} ? :vector : T <: AbstractMatrix{<:Real} ? :matrix :
    T <: AbstractArray ? :array : :unknown

function _rk_component_output(rk::RKBRMI, submodel, logical::Symbol)
    call = _rk_component_call(rk, submodel, :brm_output)
    roles = _rk_bound_roles(rk)
    (; output, source, port) = _rk_component_value(call, logical, roles, _rk_read_cell_names(rk),
        :brm_output)
    generated = source in roles.generated || output in roles.generated
    graph = generated ? source : port
    T = _rk_graph_value_type(rk, graph)
    type = _rk_output_type(call.member !== nothing && T <: AbstractArray ? eltype(T) : T)
    BRMOutput(graph, generated ? :generated_quantity : :replayed, type, (), (;), :derived,
        nothing, :component_value, nothing, logical, nothing, nothing, nothing, nothing, (),
        nothing, call.member)
end
