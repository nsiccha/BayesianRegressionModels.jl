# Source-level preparation is independent of any backend's supported term set.
# Every operation survives this pass, including extension-owned formula nodes.
using DataStructures: BinaryMinHeap

# Operation metadata has one carrier type; storing the original expression as
# a value still lets leaf dispatch specialize on that expression's actual type.
struct _BRMPreparedOperation
    name::Symbol
    role::Symbol
    expression::Any
    dependencies::Tuple
end

# Keep both lists as vectors so every model width shares the same traversals.
# Reversing a tuple of all declaration names recurses once per name on Julia 1.10.
struct _BRMPreparedProgram{C}
    context::C
    operations::Vector{_BRMPreparedOperation}
    order::Vector{Symbol}
end

"""
    brm_distribution_type(constructor)

Describe the distribution returned by a callable used in a BRM formula.
Distribution types describe themselves. A factory function can extend this
trait, for example `brm_distribution_type(::typeof(my_prior)) = Normal`, so
BRM recognizes a sampled declaration and its scalar/vector shape without
executing the factory before its sampled arguments exist. The original call,
including its keywords, is retained. Return `nothing` for non-distribution
callables. Stan emission additionally requires the factory's Stan translation.
"""
brm_distribution_type(::Type{D}) where {D<:Distribution} = D
brm_distribution_type(::Type{D}) where {D<:LocationScale} = D
brm_distribution_type(::typeof(primary_censored)) = PrimaryCensored
brm_distribution_type(::typeof(double_interval_censored)) = DoubleIntervalCensored
brm_distribution_type(_) = nothing

_brm_prior_constructor(constructor) =
    !isnothing(brm_distribution_type(constructor)) || _brm_observation_family(constructor)
_brm_prior_constructor(::Type{Horseshoe}) = true

# A caller's observation family that is a function rather than a Distribution
# type, such as an `@lpxf` family (`nb_cases`) or a family token with an RK law,
# is a law too. Each backend registers its own family. So an unbound
# `y ~ nb_cases(mu, ...)` is a sampled declaration (an omitted response) on
# every backend, not a formula term, as an unbound `y ~ Poisson(mu)` is. The
# registration says nothing about its value shape: `brm_distribution_type`
# still declares a whole-vector or matrix event.
_brm_observation_family(constructor) =
    _brm_stan_observation_family(constructor) || _rk_observation_family(constructor)
_brm_prior_constructor(::typeof(LKJCovarianceFactor)) = true
_brm_prior_expression(@nospecialize(x)) = false
_brm_prior_expression(@nospecialize(x::ExprColumn)) = _brm_prior_constructor(getf(x))

function _brm_operation_role(@nospecialize(op::ExprColumn{typeof(~)}))
    lhs, rhs = getargs(op, 2)
    isnothing(_brm_observation_name(lhs)) || return :observation
    lhs isa ExprColumn && getf(lhs) === effect && return :prior_modifier
    lhs isa NamedColumn && _brm_prior_expression(rhs) ? :parameter : :predictor
end
_brm_operation_role(@nospecialize(_op::ExprColumn{typeof(assign)})) = :assignment
_brm_operation_role(@nospecialize(_op)) = :extension

_brm_operation_references!(refs, @nospecialize(_node)) = refs
_brm_operation_references!(refs, @nospecialize(node::NamedColumn)) = (push!(refs, name(node)); refs)
function _brm_operation_references!(refs, body::_BRMInlineBody)
    lambda = _brm_inline_expr(body)
    # Whole model values captured by a cell are dependencies just like its
    # sliced inputs. The lambda's formals, locals and scan state belong to the
    # cell, even when a model declaration happens to have the same name.
    captured = _brm_cell_value_refs!(Set{Symbol}(), lambda.args[2])
    bound = _brm_cell_bound_names!(Set{Symbol}(), lambda)
    union!(refs, setdiff(captured, bound))
end
function _brm_operation_references!(refs, @nospecialize(node::ExprColumn))
    _brm_foreach_child((@nospecialize(arg)) -> _brm_operation_references!(refs, arg), node)
    refs
end
function _brm_operation_references!(refs, @nospecialize(values::Union{Tuple,NamedTuple}))
    _brm_foreach_item((@nospecialize(value)) -> _brm_operation_references!(refs, value), values)
    refs
end
function _brm_operation_references!(refs, @nospecialize(values::AbstractArray))
    foreach(value -> _brm_operation_references!(refs, value), values)
    refs
end
# A constant reads fields of the data, never a model value, so it depends on no
# declaration: `V = constant(var(y))` reads the column `y`, not the observation.
_brm_operation_references!(refs, @nospecialize(_node::ExprColumn{typeof(constant)})) = refs
# A sampled Student-t degrees-of-freedom name is a prior-value dependency of
# its random-effect block, exactly like a name inside a prior expression.
_brm_operation_references!(refs, node::_BRMRanefStudentT) =
    _brm_operation_references!(refs, node.nu)
function _brm_operation_references!(refs, mapping::AbstractDict)
    foreach(value -> _brm_operation_references!(refs, value), values(mapping))
    refs
end

# A component's model-valued input is the caller's value, bound by name: its
# operation is the input's `NamedColumn`, and the call passes the value in, as
# it does for a scalar prior (`a ~ Normal(center, 0.2)`).
_brm_component_input_operation(@nospecialize(_expression)) = false
_brm_component_input_operation(expression::NamedColumn) =
    parent(expression) isa _BRMComponentInput

# Backends that allocate group/structured blocks before their ordinary walk
# still consume model values in the common graph's dependency order.
function _brm_prior_value_dependencies(program::_BRMPreparedProgram, roots)
    byname = Dict(operation.name => operation for operation in program.operations)
    required = Set{Symbol}()
    function visit(name)
        name in required && return
        haskey(byname, name) || error("BRM preparation: prior references unknown model value `$name`")
        operation = byname[name]
        # `Inf` or `nothing` in a bound (`truncated(Normal(0, 1), 0, Inf)`) is
        # Julia's value: the builder binds the unread name to a placeholder,
        # and every backend reads it as the literal.
        operation.role === :extension &&
            (haskey(program.context.data, name) || _brm_is_literal_name(name) ||
             _brm_component_input_operation(operation.expression)) && return
        operation.role in (:parameter, :assignment) || error(
            "BRM preparation: model-level prior references `$name`, a $(operation.role); " *
            "it requires a sampled parameter, deterministic model value, or data")
        push!(required, name)
        foreach(visit, operation.dependencies)
    end
    foreach(visit, roots)
    Tuple(name for name in program.order if name in required)
end

function _brm_operation_dependencies(@nospecialize(op), names, key, role, output_reads)
    role === :prior_modifier && return ()
    op isa ExprColumn || return ()
    args = getargs(op)
    length(args) == 2 || return ()
    refs = _brm_operation_references!(Set{Symbol}(), last(args))
    # A captured side output may have no operation of its own. Its producer
    # must still precede the reader, including when fragments are composed in
    # reader-first order.
    for ref in collect(refs)
        haskey(output_reads, ref) && push!(refs, output_reads[ref])
    end
    # Preserve source order between independent nodes. References retain their
    # callable expression in the operation; this list only orders declarations.
    Tuple(name for name in names if name != key && name in refs)
end

# `cyclic=:error` reports a cycle; `cyclic=:nothing` answers `nothing` for one.
function _brm_operation_order(operations; cyclic::Symbol=:error)
    pending = Int[length(op.dependencies) for op in operations]
    readers = Dict{Symbol,Vector{Int}}()
    for (index, op) in enumerate(operations), dependency in op.dependencies
        push!(get!(Vector{Int}, readers, dependency), index)
    end
    # Always take the first ready declaration in source order, including one
    # just released by its final dependency. A FIFO would change that order.
    # Each edge is visited once, without rescanning or deleting remaining nodes.
    ready = BinaryMinHeap(findall(iszero, pending))
    order = Symbol[]
    sizehint!(order, length(operations))
    while !isempty(ready)
        op = operations[pop!(ready)]
        push!(order, op.name)
        for index in pop!(readers, op.name, ())
            pending[index] -= 1
            iszero(pending[index]) && push!(ready, index)
        end
    end
    length(order) == length(operations) && return order
    cyclic === :nothing && return nothing
    error("BRM preparation: cyclic model declarations: " *
        join((string(op.name) for (index, op) in enumerate(operations)
              if pending[index] > 0), ", "))
end

# An assignment that reads a column the data hold reads the data, as Julia
# does at that line, also where a later statement observes that column
# (`up = shift(y)` above `y .~ interval_censored.(law, up)`). Such a read
# orders nothing between declarations. It is dropped only where the
# declarations would otherwise be cyclic, so every other model keeps its order.
function _brm_operation_order!(operations, data)
    order = _brm_operation_order(operations; cyclic=:nothing)
    order === nothing || return order
    for (index, op) in enumerate(operations)
        op.role === :assignment || continue
        kept = Tuple(name for name in op.dependencies if !haskey(data, name))
        length(kept) == length(op.dependencies) ||
            (operations[index] = _BRMPreparedOperation(op.name, op.role, op.expression, kept))
    end
    _brm_operation_order(operations)
end

"""
    _brm_prepare_program(brmi; data=Dict{Symbol,Any}())

Collect shared data/row-axis facts and a stable dependency order over the full
BRMI source. Formula terms and distribution calls remain typed `ExprColumn`
values: this pass neither selects a likelihood family nor emits backend code.
"""
Base.@nospecializeinfer function _brm_prepare_program(@nospecialize(brmi::BRMI); data=Dict{Symbol,Any}(),
                              context=_brm_backend_context(brmi; data))
    _brm_check_component_reads(brmi)
    # Loop over erased entries: a closure capturing `brmi` would make this
    # mapping compile again for every model's operation NamedTuple.
    entries = _brm_operation_entries(brmi)
    names = first.(entries)
    # A model-scope read of a cell's non-collected indexed output depends on
    # that cell, as a read of its collected output does through its name.
    output_reads = _brm_kernel_output_reads(brmi)
    operations = Vector{_BRMPreparedOperation}(undef, length(entries))
    for (index, (key, raw)) in enumerate(entries)
        op = _named_op(raw)
        isnothing(op) && (op = raw)
        role = _brm_operation_role(op)
        dependencies = haskey(output_reads, key) ? (output_reads[key],) :
            _brm_operation_dependencies(op, names, key, role, output_reads)
        operations[index] = _BRMPreparedOperation(key, role, op, dependencies)
    end
    order = _brm_operation_order!(operations, context.data)
    byname = Dict(op.name => op for op in operations)
    # An assignment preserves its consumers' observation axis. Propagate this
    # through assignments only: structured predictor terms may intentionally
    # change axes (for example subject-local kernels over ragged events).
    for key in Iterators.reverse(order)
        operation = byname[key]
        operation.role === :assignment || continue
        observation = get(context.target_obs, key, nothing)
        isnothing(observation) && continue
        for dependency in operation.dependencies
            get!(context.target_obs, dependency, observation)
        end
    end
    program = _BRMPreparedProgram(context, operations, order)
    claims = Pair{Symbol,Tuple}[
        target => Tuple(entry.spec.expression
            for per_term in values(terms) for entry in values(per_term))
        for (target, terms) in context.term_priors]
    isempty(claims) ? program : _brm_with_prior_dependencies(program, claims)
end

Base.@nospecializeinfer function _brm_is_prior_declaration(@nospecialize(brmi::BRMI), key::Symbol)
    _brm_has_operation(brmi, key) || return false
    op = _named_op(_brm_operation(brmi, key))
    !isnothing(op) && _brm_operation_role(op) === :parameter
end

"""
Attach the dependencies of resolved coefficient, group, or term priors to the
operation that owns their sample sites. Callers supply the expressions selected
by common prior-address resolution; this pass never repeats wildcard matching.
"""
function _brm_with_prior_dependencies(program::_BRMPreparedProgram, claims)
    names = [operation.name for operation in program.operations]
    additions = Dict{Symbol,Set{Symbol}}()
    for (owner, priors) in claims
        owner in names || error("BRM preparation: prior owner `$owner` has no model operation")
        refs = get!(additions, owner, Set{Symbol}())
        _brm_operation_references!(refs, priors)
    end
    operations = map(program.operations) do operation
        refs = union(Set(operation.dependencies), get(additions, operation.name, Set{Symbol}()))
        dependencies = Tuple(name for name in names if name in refs)
        _BRMPreparedOperation(operation.name, operation.role,
                              operation.expression, dependencies)
    end
    _BRMPreparedProgram(program.context, operations, _brm_operation_order(operations))
end
