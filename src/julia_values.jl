# ---- model code follows Julia ---------------------------------------------------
#
# In a model-scope value (the right-hand side of `=`, an argument of a law or
# a prior, an `offset(...)`), an undotted operator or function call means what
# Julia makes of that call for its operands, and a dotted one applies per
# entry. Nothing else: no shape decides between two meanings, nothing
# broadcasts without a dot (user decision
# `BayesianRegressionModels:snag.rkbrmi-data-matr-1e10eb6b/decisions/2026-12-11T14-15-43-216-0qvzfus`).
# Predictor formulas are the one exception: in `mu ~ 1 + x*z + (1 | g)` the
# operators are formula operators.
#
# The backends read an operator's or a math function's node as the entrywise
# call (`_brm_is_elementwise_builtin`): that is what a dotted call means, and
# what Julia's own method does for `a + b` on equal shapes, `-v`, `2 * v` and
# `v / 2`. This pass reads every undotted call of a finished model once and
# asks Julia about it, with data as bound and each model value as a placeholder
# of its shape (the probe of `preparation_shapes.jl`):
#
# - Julia has no method for the operands (`v + 1`, `v * w`, `exp(v)`, `abs(v)`,
#   `Normal(mu, sigma)` with a vector `mu`): the model is refused, and the
#   message names the dotted spelling.
# - Julia's method is the entrywise operation: the node stays as it is.
# - Julia's method is a whole-array one (`M ^ 2`, `exp(M)`, `v / w`, `v == w`):
#   the node becomes that call (`_BRMJuliaCall`), which RKBRMI runs as written
#   and SBBRMI emits where Stan has the same operation, and refuses otherwise.
#
# Scalars need no reading: every call on numbers alone is Julia's already.

# The functions whose methods are Julia's own, so that Julia having no method
# for some operands says the call is not Julia. A caller's function, or one a
# backend alone defines (a StanBlocks `@deffun`), is its own authority.
const _BRM_JULIA_LIBRARIES = (:Base, :Core, :LinearAlgebra, :Statistics,
    :LogExpFunctions, :StatsFuns, :SpecialFunctions, :IrrationalConstants)
_brm_is_julia_library(@nospecialize(_f)) = false
_brm_is_julia_library(@nospecialize(f::Function)) =
    !(f isa _BRMJuliaCall) && !(f isa _BRMBroadcastCall) &&
    nameof(Base.moduleroot(parentmodule(f))) in _BRM_JULIA_LIBRARIES

# Binding a declaration for inspection must not invoke a caller's helper to
# discover its result. Both backends repeat this pass with final=true, when
# the result can be used to check the surrounding arithmetic and laws.
# The interpreter also runs inside comprehensions and nested plate probes.
const _BRM_BINDING_SYNTAX = gensym(:brm_binding_syntax)
# Base's `task_local_storage(f, key, value)` in two halves, for a caller whose
# `f` would capture a model: that closure's type spells the model's columns, so
# Base's method would compile once per model (snag `brm-methods-spec-39436695`).
function _brm_enter_task_local!(key::Symbol, @nospecialize(value))
    storage = task_local_storage()
    previous = haskey(storage, key) ? Some{Any}(storage[key]) : nothing
    storage[key] = value
    previous
end
function _brm_leave_task_local!(key::Symbol, previous::Union{Nothing,Some{Any}})
    storage = task_local_storage()
    previous === nothing ? delete!(storage, key) : (storage[key] = something(previous))
    nothing
end
struct _BRMDeferredCall <: Exception end
_brm_probe_builtin(f::Union{_BRMBroadcastCall,_BRMJuliaCall,Base.BroadcastFunction}) =
    _brm_probe_builtin(f.f)
function _brm_probe_builtin(@nospecialize(f))
    f isa Base.Callable || return false
    root = Base.moduleroot(parentmodule(f))
    root === (@__MODULE__) || root === Distributions || nameof(root) in _BRM_JULIA_LIBRARIES
end
function _brm_check_probe_call(@nospecialize(f), @nospecialize(args), @nospecialize(kwargs))
    get(task_local_storage(), _BRM_BINDING_SYNTAX, false) || return
    # A caller's function may also be passed as an argument to map or reduce.
    deferred(arg) = arg isa Function && !_brm_probe_builtin(arg)
    keywords = kwargs isa AbstractVector ? (last(pair) for pair in kwargs) : values(kwargs)
    (!_brm_probe_builtin(f) || any(deferred, args) || any(deferred, keywords)) &&
        throw(_BRMDeferredCall())
    nothing
end

# What Julia makes of the undotted `f(values...)`: `:scalar` when no operand is
# an array, `:entrywise` or `:whole` for a call Julia defines, the exception
# for one it does not, and `:unknown` where the operands cannot be stood in for.
function _brm_julia_meaning(@nospecialize(f), values::Vector{Any}, kwargs)
    # A replay can omit a response. Even its length is unavailable, so
    # neither shorten it nor probe the call with invented observations.
    any(x -> x isa _BRMAbsentResponse, Iterators.flatten((values, Base.values(kwargs)))) &&
        return :unknown
    any(_brm_julia_is_array, values) || any(_brm_julia_is_array, Base.values(kwargs)) ||
        return :scalar
    operands = _brm_julia_stand_ins(values)
    isnothing(operands) && return :unknown
    any(value -> value isa _BRMShapeOnly || value isa AbstractArray &&
        length(value) > _BRM_JULIA_PROBE_LENGTH, Base.values(kwargs)) && return :unknown
    try
        _brm_check_probe_call(f, operands, kwargs)
        Base.invokelatest(f, operands...; kwargs...)
    catch err
        err isa _BRMDeferredCall && return :unknown
        _brm_julia_rejects(err, f) && return err
        # Any other failure is about the stand-in values (a singular matrix, a
        # domain, an index past a shortened array), not about whether Julia
        # defines the call.
    end
    isempty(kwargs) && _brm_julia_entrywise(f, operands) ? :entrywise : :whole
end
# Julia not defining the call. For an operator or a math function: no method
# for these operands (`v + 1`, `exp(v)`, also `min(v, 1)`, whose missing method
# is `isless`), an array where one value is needed (`ifelse(v .> 1, a, b)`), or
# shapes that do not fit. For any other function only its own missing method
# counts: its size and inner errors concern the stand-in values
# (`reshape(x, 2, 3)` of a shortened `x`) and wait for the first evaluation.
_brm_julia_rejects(err, @nospecialize(f)) =
    f === (*) || _brm_is_elementwise_builtin(f) || f === ifelse ?
        err isa Union{MethodError,TypeError,DimensionMismatch} :
        err isa MethodError && err.f === f

# A model value known by its shape alone.
struct _BRMShapeOnly
    size::Tuple{Vararg{Int}}
end
_brm_julia_is_array(@nospecialize(x)) =
    x isa AbstractArray || x isa _BRMShapeOnly && !isempty(x.size)

# Julia decides a call from its operands' types and from which of their
# extents are equal, which are 1 and which are 0, so the question is put on
# arrays of at most a few entries: `v / w` of two columns of 10⁵ rows would
# otherwise build a 10⁵ × 10⁵ matrix to learn that Julia defines it.
const _BRM_JULIA_PROBE_LENGTH = 64
_brm_julia_needs_stand_in(@nospecialize(value)) =
    value isa _BRMShapeOnly ? prod(value.size) > _BRM_JULIA_PROBE_LENGTH :
    value isa AbstractArray && length(value) > _BRM_JULIA_PROBE_LENGTH
function _brm_julia_stand_ins(values::Vector{Any})
    short = !any(_brm_julia_needs_stand_in, values)
    # Each distinct extent becomes a distinct short one; 0 and 1 stay.
    extents = short ? nothing : Dict{Int,Int}(0 => 0, 1 => 1)
    operands = Any[]
    for value in values
        operand = _brm_julia_stand_in(value, extents)
        isnothing(operand) && return nothing
        push!(operands, operand)
    end
    operands
end
_brm_julia_extents(size::Tuple, ::Nothing) = size
_brm_julia_extents(size::Tuple, extents::Dict{Int,Int}) =
    map(extent -> get!(extents, extent, length(extents)), size)
_brm_julia_stand_in(@nospecialize(x), _extents) = x
_brm_julia_stand_in(x::_BRMShapeOnly, extents) = isempty(x.size) ? _BRM_PROBE_PLACEHOLDER :
    fill(_BRM_PROBE_PLACEHOLDER, _brm_julia_extents(x.size, extents))
_brm_julia_stand_in(x::AbstractArray, ::Nothing) = x
function _brm_julia_stand_in(x::Union{Array,BitArray,AbstractRange}, extents::Dict{Int,Int})
    index = findfirst(!ismissing, x)
    isnothing(index) && return nothing
    fill(x[index], _brm_julia_extents(size(x), extents))
end
function _brm_julia_stand_in(x::Union{Transpose{<:Any,<:Array},Adjoint{<:Any,<:Array}},
        extents::Dict{Int,Int})
    inner = _brm_julia_stand_in(parent(x), extents)
    isnothing(inner) ? nothing : x isa Transpose ? transpose(inner) : adjoint(inner)
end
# Any other array type keeps its own methods only as itself.
_brm_julia_stand_in(::AbstractArray, ::Dict{Int,Int}) = nothing

# Where Julia's own array method is the entrywise operation: sums and
# differences (Julia defines them for equal shapes only), negation, and scaling
# by numbers.
_brm_julia_entrywise(@nospecialize(_f), _values) = false
_brm_julia_entrywise(::Union{typeof(+),typeof(-)}, values) =
    all(value -> value isa Union{Number,AbstractArray}, values)
_brm_julia_entrywise(::typeof(*), values) =
    all(value -> value isa Union{Number,AbstractArray}, values) &&
    count(value -> value isa AbstractArray, values) == 1
_brm_julia_entrywise(::typeof(/), values) =
    length(values) == 2 && values[1] isa AbstractArray && values[2] isa Number

# One statement of a model that does not follow Julia, or (while a 0.2.x
# source is being migrated) one whose meaning Julia changes.
struct _BRMSyntaxIssue
    # `:refused`: Julia does not define the call. `:meaning`: Julia defines
    # it with a whole-array meaning, where BRM 0.2.x applied it per entry.
    # `:law`: a scalar law over arrays. `:unread`: an operator or math call
    # whose operands this pass could not read when a backend was built, which
    # the report lists and nothing refuses.
    kind::Symbol
    key::Symbol
    statement::String
    written::String
    replacement::String
    detail::String
    # Where the statement is, when it is not a statement of the model's block
    # (a `@plate` cell's): the block's statements are placed by `key`.
    file::String
    line::Int
end
_BRMSyntaxIssue(kind, key, statement, written, replacement, detail) =
    _BRMSyntaxIssue(kind, key, statement, written, replacement, detail, "", 0)

# The operands evaluated so far. A name is found by its declaration. A call or
# a literal array is found by an address it keeps (a column is copied when it is
# read, its arguments are not) and then by `===`, which compares the arguments'
# addresses before their content.
struct _BRMOperandValues
    declared::_BRMDeclarationTable{Any}
    nodes::Dict{Ptr{Cvoid},Vector{Tuple{Any,Any}}}
end
_BRMOperandValues() = _BRMOperandValues(_BRMDeclarationTable{Any}(),
    Dict{Ptr{Cvoid},Vector{Tuple{Any,Any}}}())
_brm_operand_address(@nospecialize(_x)) = nothing
_brm_operand_address(x::ExprColumn) =
    ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), getfield(x, :args))
_brm_operand_address(x::Array) = ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), x)
Base.get!(f::Base.Callable, table::_BRMOperandValues, x::NamedColumn) =
    get!(f, table.declared, x)
function Base.get!(f::Base.Callable, table::_BRMOperandValues, @nospecialize(x))
    address = _brm_operand_address(x)
    isnothing(address) && return f()
    for (node, value) in get(table.nodes, address, ())
        node === x && return value
    end
    value = f()
    push!(get!(Vector{Tuple{Any,Any}}, table.nodes, address), (x, value))
    value
end

mutable struct _BRMJuliaValues
    probe::_BRMShapeProbe
    # Each declaration, mapped to the definition this pass leaves.
    payloads::_BRMDeclarationTable{Any}
    issues::Vector{_BRMSyntaxIssue}
    operands::_BRMOperandValues
    # Each declaration's shape.
    shapes::_BRMDeclarationTable{Any}
    key::Symbol
    statement::Any
    # A read no statement binds yet: a fragment's, decided once it is merged.
    pending::Bool
    # A backend is being built: every read is bound, or never will be.
    final::Bool
    # Each statement written `restricted(...)`, as written, by name: this pass
    # reads its declaration-bound law (`_brm_restricted_operations`).
    restricted::Dict{Symbol,Any}
    # The model's `@plate` outputs and component calls (`_BRMCellSources`),
    # `nothing` without any.
    cells::Any
end

# The probe of a finished model: every declaration by name, so that a read
# above its declaration and a `@plate` output both have their shapes.
function _brm_model_shape_probe(entries)
    probe = _brm_plate_shape_probe(entries)
    isnothing(probe) || return probe
    declarations = Dict{Symbol,Any}()
    for (key, op) in entries
        op isa NamedColumn && !(parent(op) isa MissingColumn) && (declarations[key] = op)
    end
    _BRMShapeProbe(_BRMDeclarationTable{Any}(), declarations, Dict{Symbol,Any}(),
        _BRMDeclarationTable{Any}(), Main, Set{Symbol}())
end

# Component outputs have the shape of the returned expression. A component
# may reduce its input, return several different shapes, or call another
# component. Resolve its local names in its own scope at backend construction.
# While a finished model is checked: the value of each declared component call. A
# component that reads two fields of the one before reaches it on two paths, and so on
# down a chain.
const _BRM_COMPONENT_VALUES = gensym(:brm_component_values)
function _brm_probe_component(x::NamedColumn, call::ExprColumn)
    storage = task_local_storage()
    values = get(storage, _BRM_COMPONENT_VALUES, nothing)
    isnothing(values) || get(storage, _BRM_BINDING_SYNTAX, true) ? _brm_probe_component(call) :
        get!(() -> _brm_probe_component(call), values, x)
end
function _brm_probe_component(call::ExprColumn)
    get(task_local_storage(), _BRM_BINDING_SYNTAX, true) && return nothing
    component = getf(call)
    instance = _brm_component_instance(component, call)
    probe = _brm_model_shape_probe(_brm_operation_entries(instance))
    result(key) = _brm_probe_value(_brm_operation(instance, key), probe)
    fields = _brm_component_fields(component)
    isnothing(fields) ? result(component.result) : map(result, fields)
end

# An operand's value for the question put to Julia: data as bound, a computed
# value as the probe evaluates it (data keeps its element type, a model value
# is a placeholder of its shape), else its declared shape alone. `missing`
# while a read is unbound, `nothing` where no shape can be told.
function _brm_julia_operand(@nospecialize(x), state::_BRMJuliaValues)
    x isa Union{Number,AbstractArray{<:Number}} && return x
    data = _brm_julia_data(x)
    # An absent response has a declared element type but no readable extent.
    data isa _BRMAbsentResponse && return nothing
    isnothing(data) || return data
    # The table's function holds the operand untyped. One that named the
    # operand's type would have the table's lookup compiled for each call.
    held = Ref{Any}(x)
    get!(() -> _brm_julia_probed_operand(held[], state), state.operands, x)
end
function _brm_julia_probed_operand(@nospecialize(x), state::_BRMJuliaValues)
    value = try
        _brm_probe_value(x, state.probe)
    catch
        nothing
    end
    isnothing(value) || return value
    shape = _brm_quiet_operand_shape(x, state.shapes)
    ismissing(shape) ? missing : shape isa Tuple{Vararg{Int}} ? _BRMShapeOnly(shape) : nothing
end
# The data a name holds: a column, or the observed response of a statement
# that reads it below its likelihood.
_brm_julia_data(@nospecialize(_x)) = nothing
function _brm_julia_data(x::NamedColumn)
    backing = parent(x)
    backing isa DataColumn && return parent(backing)
    backing isa ExprColumn{typeof(~)} || return nothing
    lhs = first(getargs(backing))
    lhs isa NamedColumn && parent(lhs) isa DataColumn ? parent(parent(lhs)) : nothing
end

# ---- reading a model ----------------------------------------------------------

# The definition this pass leaves `x`, which the model declares as `key`.
function _brm_julia_payload(key::Symbol, x::NamedColumn, state::_BRMJuliaValues)
    known = get(state.payloads, x, nothing)
    isnothing(known) || return known
    payload = parent(x)
    # A statement that reads its own name keeps that read as it is.
    state.payloads[x] = payload
    outer_key, outer_statement = state.key, state.statement
    state.key, state.statement = key, payload
    resolved = try
        _brm_julia_statement(payload, state)
    finally
        state.key, state.statement = outer_key, outer_statement
    end
    state.payloads[x] = resolved
end

_brm_julia_statement(@nospecialize(payload), ::_BRMJuliaValues) = payload
function _brm_julia_statement(payload::ExprColumn{typeof(assign)}, state::_BRMJuliaValues)
    args = getargs(payload)
    length(args) == 2 || return payload
    lhs, rhs = args
    # A constant's expression is Julia source that Julia itself evaluates.
    rhs isa ExprColumn{typeof(constant)} && return payload
    value = _brm_julia_value(rhs, state)
    value === rhs ? payload : ExprColumn(assign, lhs, value; getkwargs(payload)...)
end
function _brm_julia_statement(payload::ExprColumn{typeof(~)}, state::_BRMJuliaValues)
    args = getargs(payload)
    length(args) == 2 || return payload
    # A `@plate` cell is Julia source of its own (`_brm_julia_cells`).
    _brm_is_plate_declaration(payload) && return payload
    lhs, rhs = args
    # An observed assignment, `ly = log(y)` then `ly ~ Normal(mu, sigma)`,
    # carries the assignment on its left.
    target = lhs isa NamedColumn ? _brm_julia_value(lhs, state) : lhs
    law = _brm_julia_is_law(rhs)
    value = law || rhs isa ExprColumn && getf(rhs) === _brm_known ?
        _brm_julia_value(rhs, state) : _brm_julia_formula(rhs, state)
    # Give each named call its own place for constants when binding the
    # model. Both backends must retain the very same parent declaration.
    if !state.final && value isa ExprColumn{BRMComponent}
        value = _brm_respelled_as(value, _BRMComponentCall(getf(value)),
            getargs(value)...; getkwargs(value)...)
    end
    law && _brm_julia_law!(state, target, value,
        get(getkwargs(payload), :broadcast_observation, false), rhs)
    target === lhs && value === rhs ? payload :
        ExprColumn(~, target, value; getkwargs(payload)...)
end

# Whether a statement's right side is a law. `coarsened(law; upper)` and
# `interval_censored(law; upper)` are laws whenever their base is
# (`_brm_prior_expression`).
_brm_julia_is_law(@nospecialize(rhs)) = rhs isa ExprColumn && _brm_prior_expression(rhs)

# A predictor formula is formula language throughout: its operators and its
# calls on columns (`log(x)`, `offset(log(n))`) apply by row. Only what its
# reads declare is model code.
_brm_julia_formula(@nospecialize(x), ::_BRMJuliaValues) = x
_brm_julia_formula(x::NamedColumn, state::_BRMJuliaValues) = _brm_julia_value(x, state)
_brm_julia_formula(@nospecialize(x::Tuple), state::_BRMJuliaValues) =
    _brm_julia_tuple(_brm_julia_formula, x, state)
function _brm_julia_formula(@nospecialize(x::ExprColumn), state::_BRMJuliaValues)
    f = getf(x)
    (f === assign || f === (~) || f === kernel) && return x
    _brm_julia_rebuilt(_brm_julia_formula, x, state)
end

_brm_julia_value(@nospecialize(x), ::_BRMJuliaValues) = x
function _brm_julia_value(x::NamedColumn, state::_BRMJuliaValues)
    payload = parent(x)
    payload isa ExprColumn{<:Union{typeof(assign),typeof(~)}} || return x
    resolved = _brm_julia_payload(name(x), x, state)
    resolved === payload ? x : NamedColumn(name(x), resolved)
end
_brm_julia_value(@nospecialize(x::Tuple), state::_BRMJuliaValues) =
    _brm_julia_tuple(_brm_julia_value, x, state)
function _brm_julia_value(x::AbstractArray, state::_BRMJuliaValues)
    # A literal such as `[a, b]` holds model columns until the builder binds it.
    x isa AbstractArray{<:Number} && return x
    any(value -> value isa AbstractColumn, x) || return x
    values = Any[_brm_julia_value(value, state) for value in x]
    all(index -> values[index] === x[index], eachindex(values)) ? x :
        reshape(values, size(x))
end
function _brm_julia_value(@nospecialize(x::ExprColumn), state::_BRMJuliaValues)
    f = getf(x)
    # A statement is read through its name; a term and a cell are not values.
    (f === assign || f === (~) || f === kernel || f === constant ||
        _brm_is_term_head(f)) && return x
    _brm_julia_call(_brm_julia_rebuilt(_brm_julia_value, x, state), state, x)
end

function _brm_julia_tuple(read, @nospecialize(x::Tuple), state::_BRMJuliaValues)
    written = _brm_operands(x)
    values = Any[]
    for value in written
        push!(values, read(value, state))
    end
    _brm_same_operands(values, written) ? x : (values...,)
end
# `x` with each operand read by `read`; `x` itself when no operand changes, so
# that a model this pass leaves alone keeps every node it had.
function _brm_julia_rebuilt(read, @nospecialize(x::ExprColumn), state::_BRMJuliaValues)
    args = _brm_operands(getargs(x))
    kwargs = getkwargs(x)
    keywords = _brm_operands(kwargs)
    new_args = Any[]
    for arg in args
        push!(new_args, read(arg, state))
    end
    new_keywords = Any[]
    for value in keywords
        push!(new_keywords, read(value, state))
    end
    _brm_same_operands(new_args, args) && _brm_same_operands(new_keywords, keywords) && return x
    isempty(keywords) && return _brm_respelled(x, new_args...)
    _brm_respelled(x, new_args...;
        NamedTuple{fieldnames(typeof(kwargs))}((new_keywords...,))...)
end

# The call Julia is asked about: the operator a product marker stands for, or
# the callable itself.
_brm_julia_callable(@nospecialize(f)) = f
_brm_julia_callable(::_BRMMatrixProduct) = *

# `x` is the call over operands this pass has read, `written` the call as the
# model wrote it. A refused call comes back dotted, so that what encloses it is
# asked about, and spelled in its own replacement, with that fix made.
function _brm_julia_call(@nospecialize(x::ExprColumn), state::_BRMJuliaValues,
        @nospecialize(written::ExprColumn=x))
    cells = _brm_julia_cell_call(x, state, written)
    isnothing(cells) || return cells
    _brm_is_dotted(x) && return x
    marker = getf(x)
    f = _brm_julia_callable(marker)
    _brm_is_julia_library(f) || return x
    args = _brm_operands(getargs(x))
    kwargs = getkwargs(x)
    # A call on scalars alone is Julia's already, whatever it is.
    scalars = true
    for arg in args
        scalars = isequal(_brm_quiet_operand_shape(arg, state.shapes), ())
        scalars || break
    end
    scalars && isempty(kwargs) && return x
    values = Any[]
    for arg in args
        push!(values, _brm_julia_operand(arg, state))
    end
    keywords = _brm_map_operands((@nospecialize(value)) -> _brm_julia_operand(value, state), kwargs)
    if any(ismissing, values) || any(ismissing, Base.values(keywords))
        state.pending = true
        return _brm_julia_unread(x, f, state, written, "an operand no statement binds")
    end
    (any(isnothing, values) || any(isnothing, Base.values(keywords))) &&
        return _brm_julia_unread(x, f, state, written, "an operand of unknown shape")
    meaning = _brm_julia_meaning(f, values, keywords)
    meaning === :unknown &&
        return _brm_julia_unread(x, f, state, written, "operands Julia could not be asked about")
    (meaning === :scalar || meaning === :entrywise) && return x
    if meaning === :whole
        # A function no backend reads per entry is the whole-array call already.
        _brm_is_elementwise_builtin(marker) || return x
        return _brm_julia_whole(x, f, values, state, written)
    end
    shortened = any(_brm_julia_needs_stand_in, values)
    _brm_julia_issue!(state, :refused, written, x, f, values,
        "Julia does not define `$(_brm_julia_name(f))` for " *
        "$(_brm_julia_operands_text(values)) ($(_brm_julia_error_text(meaning, shortened)))")
    _brm_spelled_column(f, getargs(x), getkwargs(x), _BRM_DOTTED)
end

# A call this pass could not put to Julia. For an operator or math function,
# which the backends read by entry, the report of a backend's build says so.
function _brm_julia_unread(@nospecialize(x::ExprColumn), @nospecialize(f),
        state::_BRMJuliaValues, @nospecialize(written::ExprColumn), reason::String)
    state.final && !_brm_julia_reporting() && return x
    state.final && (f === (*) || _brm_is_elementwise_builtin(f)) || return x
    push!(state.issues, _BRMSyntaxIssue(:unread, state.key,
        _brm_julia_statement_text(state.key, state.statement),
        sprint(_show_bare, written), sprint(_show_bare, written), reason))
    x
end

# Julia's whole-array call of an operator the backends read per entry.
function _brm_julia_whole(@nospecialize(x::ExprColumn), @nospecialize(f), values,
        state::_BRMJuliaValues, @nospecialize(written::ExprColumn=x))
    # A report names it for the migration of 0.2.x code, which read it by entry.
    _brm_julia_reporting() && _brm_julia_issue!(state, :meaning, written, x, f, values,
        "Julia's `$(_brm_julia_name(f))` of $(_brm_julia_operands_text(values)) " *
        "acts on the whole array; BRM 0.2.x applied it to each entry")
    f === (*) && length(getargs(x)) == 2 && return ExprColumn(_brm_matvec, getargs(x)...)
    ExprColumn(_BRMJuliaCall(f), getargs(x)...)
end

# ---- laws -----------------------------------------------------------------------
#
# `lhs ~ Family(args...)` reads as it does in Julia: `Family(args...)` is one
# law, which Julia builds from those arguments, and `lhs` is one draw from it.
# So a scalar family takes numbers and draws a number. One law per entry is the
# broadcast `lhs .~ Family.(args...)`, in which an argument every entry shares
# whole is written `Ref(arg)` (user decision
# `BayesianRegressionModels:julia-syntax/decisions/2026-12-11T14-34-28-218-020nslb`).
# Laws of a whole value (`MvNormal(mu, Sigma)`, `Dirichlet(alpha)`), prior
# addresses (`effect(lp, x) ~ ...`) and joint responses keep their statements.

# What a law's arguments do not fit, in words.
struct _BRMLawProblem
    detail::String
end

# The wrappers of a scalar law: the law they modify, then numbers (or a primary
# window law) of one entry.
_brm_is_law_wrapper(@nospecialize(f)) = f === truncated || f === censored ||
    f === weighted || f === restricted || f === coarsened || f === interval_censored ||
    f === primary_censored || f === double_interval_censored

_brm_julia_size(@nospecialize(x)) = x isa AbstractArray ? size(x) :
    x isa _BRMShapeOnly ? x.size : ()
# One entry of an operand, as one entry's law receives it.
_brm_julia_entry(@nospecialize(x)) = x
_brm_julia_entry(x::_BRMShapeOnly) = _BRM_PROBE_PLACEHOLDER
function _brm_julia_entry(x::AbstractArray)
    index = findfirst(!ismissing, x)
    isnothing(index) ? _BRM_PROBE_PLACEHOLDER : x[index]
end
# An operand passed whole, at a size Julia can be asked about.
_brm_julia_whole_operand(@nospecialize(x)) =
    _brm_julia_needs_stand_in(x) || x isa _BRMShapeOnly ?
        something(_brm_julia_stand_ins(Any[x]), Any[x])[1] : x

# The shape of the laws `law` builds: `()` for one law, the broadcast shape of
# a dotted one. `missing` while a read is unbound, `nothing` where an operand
# has no known shape, a `_BRMLawProblem` where Julia builds no such law.
function _brm_julia_law_shape(@nospecialize(law::ExprColumn), state::_BRMJuliaValues;
        dotted::Bool=_brm_is_dotted(law))
    f = getf(law)
    f isa Type && f <: MixtureModel && any(arg -> arg isa Tuple, getargs(law)) &&
        return _BRMLawProblem("Julia's `MixtureModel` takes its components and its " *
            "weights as vectors `[...]`, not as tuples")
    shapes = Any[]
    entries = Any[]
    reported = Any[]
    unknown = false
    unknown_args = Bool[]
    for (i, arg) in enumerate(getargs(law))
        if _brm_julia_is_nothing(arg)
            # A bound left out: `censored.(law, lower, nothing)`.
            push!(shapes, ())
            push!(entries, nothing)
            push!(reported, nothing)
            push!(unknown_args, false)
            continue
        end
        if _brm_is_law_list(arg)
            # The components of a mixture. Dotted and not in `Ref`, the list
            # is `vcat.(laws...)`: one list per entry.
            stacked = dotted && !_brm_is_shared(law, i)
            shape = _brm_julia_stack_shape(arg, state, stacked)
            if isnothing(shape)
                unknown = true
                push!(shapes, ())
                push!(entries, _BRM_PROBE_PLACEHOLDER)
                push!(reported, _BRMUnreadOperand())
                push!(unknown_args, true)
                continue
            end
            shape isa Tuple || return shape
            push!(shapes, shape)
            push!(entries, _BRM_PROBE_PLACEHOLDER)
            push!(reported, _BRM_PROBE_PLACEHOLDER)
            push!(unknown_args, false)
            continue
        end
        if _brm_julia_is_law(arg)
            # The law a wrapper modifies (or a primary-event window law).
            shape = _brm_julia_law_shape(arg, state)
            if isnothing(shape)
                unknown = true
                push!(shapes, ())
                push!(entries, _BRM_PROBE_PLACEHOLDER)
                push!(reported, _BRMUnreadOperand())
                push!(unknown_args, true)
                continue
            end
            shape isa Tuple || return shape
            shared = dotted && _brm_is_shared(law, i)
            push!(shapes, dotted && !shared ? shape : ())
            if (dotted && !shared) || isempty(shape)
                push!(entries, _BRM_PROBE_PLACEHOLDER)
                push!(reported, _BRMLawOperand())
            else
                push!(entries, fill(_BRM_PROBE_PLACEHOLDER, 2))
                push!(reported, _BRMShapeOnly(shape))
            end
            push!(unknown_args, false)
            continue
        end
        value = _brm_julia_operand(arg, state)
        ismissing(value) && return missing
        if isnothing(value)
            unknown = true
            push!(shapes, ())
            push!(entries, _BRM_PROBE_PLACEHOLDER)
            push!(reported, _BRMUnreadOperand())
            push!(unknown_args, true)
            continue
        end
        if dotted && !_brm_is_shared(law, i)
            push!(shapes, _brm_julia_size(value))
            entry = _brm_julia_entry(value)
            push!(entries, _brm_julia_whole_operand(entry))
            push!(reported, entry)
        else
            push!(shapes, ())
            push!(entries, _brm_julia_whole_operand(value))
            push!(reported, value)
        end
        push!(unknown_args, false)
    end
    # Categorical accepts a vararg of probabilities, so a method check alone
    # misses the scalar call Categorical.(p) makes for each element of p.
    # This still splits the simplex if its length equals the response length.
    if dotted && f === Categorical && length(entries) == 1 &&
            !isempty(only(shapes)) && only(entries) isa Number
        return _BRMLawProblem("each call of `Categorical.(...)` gets one number " *
            "from the probability vector, but BRM needs the whole vector")
    end
    if dotted && f === Ordinal && length(entries) in (4, 5) &&
            !unknown_args[4] && entries[4] isa Number
        return _BRMLawProblem("each `Ordinal` needs a vector of thresholds, " *
            "but the fourth argument supplies one number to each call")
    end
    problem = _brm_julia_law_entry(state, f, entries, dotted, reported, unknown)
    isnothing(problem) || return problem
    # One law's weights are one number per component; weights that differ by
    # entry are a list per entry, `vcat.(1 .- w, w)`.
    if f isa Type && f <: MixtureModel && length(reported) >= 2 &&
            (!dotted || _brm_is_shared(law, 2)) && reported[2] isa AbstractVector &&
            any(weight -> weight isa AbstractArray, reported[2])
        weights = getargs(law)[2]
        held = weights isa NamedColumn ? "`$(name(weights))` holds" : "these weights are"
        return _BRMLawProblem("Julia's `MixtureModel` takes one number per component " *
            "as its weights, and $held $(length(reported[2])) lists" *
            (weights isa NamedColumn ? "; each entry's list of weights is " *
                "`$(name(weights)) = vcat.(...)` of their entries" : ""))
    end
    if dotted && f isa Type && f <: MixtureModel && length(shapes) >= 2 &&
            !_brm_is_shared(law, 2) && !isempty(shapes[2]) && !(entries[2] isa AbstractVector)
        return _BRMLawProblem("each entry of `MixtureModel.(...)` would get one number " *
            "of the weights; all of them go to every entry as `Ref(weights)`")
    end
    if dotted || !isempty(_brm_julia_row_arguments(f))
        # A keyword goes to each call whole, including on an undotted law
        # inside a dotted wrapper. Recover the positional argument's axis.
        positional = _brm_positional_keyword(law)
        for (key, kwarg) in pairs(getkwargs(law))
            # The threshold design is a tuple of columns for the formula
            # planner. That planner also validates malformed designs.
            f === Ordinal && key === :per_threshold && continue
            _brm_julia_is_nothing(kwarg) && continue
            if _brm_julia_is_law(kwarg)
                kw_shape = _brm_julia_law_shape(kwarg, state)
                ismissing(kw_shape) && return missing
                kw_shape isa _BRMLawProblem && return kw_shape
                extent = kw_shape isa Tuple ? kw_shape : ()
            else
                value = _brm_julia_operand(kwarg, state)
                ismissing(value) && return missing
                extent = isnothing(value) ? () : _brm_julia_size(value)
            end
            if key === positional
                if key === :discrimination && _brm_is_shared(law, 5)
                    isempty(extent) || return _BRMLawProblem(
                        "one `Ordinal` needs one discrimination, but `Ref` passes the whole vector")
                else
                    push!(shapes, extent)
                end
                continue
            end
            key === :discrimination && f === Ordinal && !isempty(extent) &&
                return _BRMLawProblem("each `Ordinal` needs one discrimination, but " *
                    "`discrimination=` passes all $(prod(extent)) entries to each call")
            noun = key in (:lower, :upper) ? "bound" :
                key in (:primary_event, :interval) ? "window" : "value"
            !dotted && !isempty(extent) && return _BRMLawProblem(
                "one `$(_brm_julia_law_name(f))` needs one `$key` $noun, " *
                "but it would get $(prod(extent)) entries")
            isempty(extent) || return _BRMLawProblem(
                "a broadcast passes a keyword whole, so each entry of " *
                "`$(_brm_julia_law_name(f)).(...)` would get all $(prod(extent)) " *
                "entries of `$key`; a $noun that differs by entry is an argument")
        end
    end
    unknown && all(isempty, shapes) && return nothing
    # No arguments (`Arcsine()`): one law.
    isempty(shapes) && return ()
    try
        Base.Broadcast.broadcast_shape(shapes...)
    catch err
        err isa DimensionMismatch || rethrow()
        _BRMLawProblem("the arguments of `$(_brm_julia_law_name(f))` have " *
            join(("$(prod(shape)) $(prod(shape) == 1 ? "entry" : "entries")"
                for shape in shapes if !isempty(shape)), " and ") * ", which do not line up")
    end
end

_brm_julia_law_name(@nospecialize(f)) = sprint(_show_call_head, f)

# The shape of a list of laws. `stacked`: the list is `vcat.(laws...)`, one
# list per entry, and has the broadcast shape of its laws. Otherwise it is one
# list, and each of its laws is one law.
function _brm_julia_stack_shape(laws::AbstractVector, state::_BRMJuliaValues, stacked::Bool)
    shapes = Any[]
    # A law over a value of unknown size (an intercept-only predictor) leaves
    # the list's shape to its other laws.
    unknown = false
    for law in laws
        shape = _brm_julia_law_shape(law, state)
        isnothing(shape) && (unknown = true; continue)
        shape isa Tuple || return shape
        push!(shapes, shape)
    end
    unknown && all(isempty, shapes) && return nothing
    if !stacked
        all(isempty, shapes) && return ()
        return _BRMLawProblem("a list of laws takes one law in each place, and " *
            "`$(sprint(_show_bare, first(law for (law, shape) in zip(laws, shapes) if !isempty(shape))))` " *
            "is one law per entry; `vcat.(laws...)` is each entry's list")
    end
    # Julia's `vcat.` of single values is one plain vector, which the enclosing
    # broadcast would then walk.
    all(isempty, shapes) && return _BRMLawProblem(
        "`vcat.(...)` of single laws is one list, which the broadcast would take " *
        "apart; a list every entry shares is `Ref([laws...])`")
    try
        Base.Broadcast.broadcast_shape(shapes...)
    catch err
        err isa DimensionMismatch || rethrow()
        _BRMLawProblem("the laws of the list have " *
            join((string(prod(shape)) for shape in shapes if !isempty(shape)), " and ") *
            " entries, which do not line up")
    end
end
_brm_julia_is_nothing(@nospecialize(x)) =
    x === nothing || x isa NamedColumn && _brm_is_nothing_column(x)

# Keywords that become positional arguments when their values vary by row.
_brm_julia_row_arguments(@nospecialize(f)) =
    f === Ordinal ? (:discrimination,) :
    f === double_interval_censored ? _BRM_DOUBLE_INTERVAL_CENSORED_SLOTS :
    _brm_julia_bound_arguments(f)
_brm_julia_bound_arguments(@nospecialize(f)) =
    f === truncated || f === censored || f === restricted ? (:lower, :upper) :
    _brm_keyword_bound_wrapper(f) ? (:upper,) : ()
# The positional arguments, keywords and spelling of a suggested dotted call.
function _brm_julia_positional_arguments(state::_BRMJuliaValues, @nospecialize(f),
        args::Vector{Any}, kwargs::NamedTuple)
    if f === Ordinal
        haskey(kwargs, :discrimination) && _brm_julia_has_array(state, kwargs.discrimination) ||
            return args, kwargs, 0x00
        length(args) == 3 && return args, kwargs, _BRM_POSITIONAL_KEYWORD
        if length(args) == 4
            push!(args, kwargs.discrimination)
            return args, Base.structdiff(kwargs, (; discrimination=nothing)), 0x00
        end
        return args, kwargs, 0x00
    end
    if f === double_interval_censored
        isempty(kwargs) && return args, kwargs, 0x00
        slots = _BRM_DOUBLE_INTERVAL_CENSORED_SLOTS
        all(in(slots), keys(kwargs)) || return args, kwargs, 0x00
        already = length(args) - 1
        already >= 0 && already < length(slots) || return args, kwargs, 0x00
        any(i -> haskey(kwargs, slots[i]), 1:already) && return args, kwargs, 0x00
        last_varying = 0
        for i in (already + 1):length(slots)
            key = slots[i]
            haskey(kwargs, key) || continue
            val = kwargs[key]
            !_brm_julia_is_nothing(val) && _brm_julia_arg_has_array(state, val) &&
                (last_varying = i)
        end
        last_varying == 0 && return args, kwargs, 0x00
        promoted = copy(args)
        for i in (already + 1):last_varying
            key = slots[i]
            val = get(kwargs, key, nothing)
            if _brm_julia_is_law(val)
                val = _brm_julia_dotted_law(state, val, false)
            end
            push!(promoted, val)
        end
        remaining_keys = Tuple(key for key in keys(kwargs)
            if findfirst(==(key), slots) > last_varying)
        remaining = NamedTuple{remaining_keys}(Tuple(kwargs[k] for k in remaining_keys))
        return promoted, remaining, 0x00
    end
    names = _brm_julia_bound_arguments(f)
    (isempty(names) || length(args) != 1 || isempty(kwargs) ||
        !all(in(names), keys(kwargs))) && return args, kwargs, 0x00
    any(value -> !_brm_julia_is_nothing(value) && _brm_julia_has_array(state, value),
        Base.values(kwargs)) || return args, kwargs, 0x00
    # `interval_censored` keeps the keyword its readers know (`_brm_dotted_law`).
    _brm_keyword_bound_wrapper(f) && return args, kwargs, _BRM_POSITIONAL_KEYWORD
    Any[args[1], (get(kwargs, key, nothing) for key in names)...], (;), 0x00
end

# Whether Julia builds one entry's law from these arguments. `entries` holds
# the short stand-ins probed against Julia; `reported` keeps the original
# operand shapes for the refusal message.
function _brm_julia_law_entry(state::_BRMJuliaValues, @nospecialize(f), entries::Vector{Any},
        dotted::Bool, reported::Vector{Any}, unknown::Bool)
    any(entry -> entry isa AbstractArray, entries) || return nothing
    told = dotted ? "each entry of `$(_brm_julia_law_name(f)).(...)` would get " :
        "Julia has no `$(_brm_julia_law_name(f))` of "
    if _brm_is_law_wrapper(f)
        return _BRMLawProblem(told * _brm_julia_operands_text(reported))
    end
    # A caller's family (a function) says nothing of its arguments here.
    _brm_julia_is_family(f) && !(f <: MixtureModel) || return nothing
    if unknown || !(f <: Distributions.Distribution)
        # An argument whose shape BRM cannot read leaves the law open, unless
        # Julia has no such law of the arrays it can read, whatever the other
        # arguments are. Earlier versions accepted every such law, and every
        # `LocationScale`.
        _brm_julia_new_fit(state) || return nothing
        return _brm_julia_has_law(f, map(entry -> entry isa AbstractArray, entries), entries) ?
            nothing : _BRMLawProblem(told * _brm_julia_operands_text(reported))
    end
    try
        Base.invokelatest(f, entries...)
    catch err
        err isa MethodError && (err.f === f || err.f isa Type && err.f <: f) &&
            return _BRMLawProblem(told * _brm_julia_operands_text(reported))
    end
    nothing
end

# Whether calling `f` builds a distribution. `LocationScale` is an alias of a
# family that drops the bounds of its type parameters, which makes it no subtype
# of `Distribution` itself.
_brm_julia_is_family(@nospecialize(_f)) = false
_brm_julia_is_family(@nospecialize(f::Type)) = f <: Distributions.Distribution ||
    Base.unwrap_unionall(f) isa DataType &&
    Base.typename(f).wrapper <: Distributions.Distribution

# An argument BRM cannot read, in a message.
struct _BRMUnreadOperand end

# Whether a backend is being built for a new fit. What earlier versions accepted
# is refused only then, not when data are bound and not on the replay of a
# stored fit, whose model must bind and replay as it was written.
_brm_julia_new_fit(state::_BRMJuliaValues) = state.final &&
    _brm_frozen_replay() === nothing && !_brm_stan_replay()

# A replay on RKBRMI plans under `_brm_with_frozen_replay`. One on SBBRMI emits the
# fitted model again from its records, and what it builds on the way, components
# included, is built under this marker.
const _BRM_STAN_REPLAY = :BayesianRegressionModels_stan_replay
_brm_stan_replay() = get(task_local_storage(), _BRM_STAN_REPLAY, false)::Bool
Base.@nospecializeinfer function _brm_with_stan_replay(@nospecialize(f))
    previous = _brm_enter_task_local!(_BRM_STAN_REPLAY, true)
    try
        return f()
    finally
        _brm_leave_task_local!(_BRM_STAN_REPLAY, previous)
    end
end

# A law, in a message that lists the arguments of another one.
struct _BRMLawOperand end

# Whether Julia has a method of the family `f` for the arguments `values`, of
# which it knows those marked in `known`: `Normal` has none for a vector and
# anything else, `DiscreteNonParametric` has one.
_brm_julia_has_law(@nospecialize(f), known, values) = !isempty(methods(f,
    Tuple{(use ? _brm_julia_argument_type(value) : Any for (use, value) in zip(known, values))...}))
# An empty array of no numeric type (a computed slice without rows) says that
# it is an array and not of what.
_brm_julia_argument_type(@nospecialize(value)) = typeof(value)
_brm_julia_argument_type(value::AbstractArray{T,N}) where {T,N} =
    isempty(value) && !(T <: Number && T !== Union{}) ? AbstractArray{<:Any,N} : typeof(value)

# The statement's target: its name as written, whether it is observed, and its
# size where known. `nothing` for a target that is not one value of the model
# (a prior address, a joint response), whose statement is formula language.
function _brm_julia_law_target(@nospecialize(lhs), state::_BRMJuliaValues)
    column = lhs isa ExprColumn{<:Union{typeof(mi),typeof(ragged)}} && !isempty(getargs(lhs)) ?
        first(getargs(lhs)) : lhs
    column isa NamedColumn || return nothing
    backing = parent(column)
    backing isa MissingColumn && return (; name=name(column), observed=false, size=nothing)
    value = backing isa DataColumn ? parent(backing) : _brm_julia_operand(column, state)
    # A prediction replay keeps the fitted response role but has no observed
    # array to measure. Its new row count can come from the law's arguments.
    (value isa _BRMAbsentResponse || ismissing(value) || isnothing(value)) &&
        return (; name=name(column), observed=true, size=nothing)
    (; name=name(column), observed=true, size=_brm_julia_size(value))
end

# `law` is the law over arguments this pass has read, `written` the law as the
# model wrote it.
function _brm_julia_law!(state::_BRMJuliaValues, @nospecialize(lhs),
        @nospecialize(law::ExprColumn), explicit::Bool, @nospecialize(written::ExprColumn=law))
    f = getf(law)
    # A declared vector's element law is a broadcast of its own.
    if f === _brm_vector_prior || f === _brm_matrix_prior
        return _brm_julia_declared_law!(state, lhs, law)
    end
    family = try
        _brm_distribution_shape(law)
    catch
        nothing
    end
    # A mixture of a tuple has no shape here, and no method in Julia.
    tupled = f isa Type && f <: MixtureModel && any(arg -> arg isa Tuple, getargs(law))
    tupled || !isnothing(family) && first(family) === Distributions.Univariate || return nothing
    target = _brm_julia_law_target(lhs, state)
    isnothing(target) && return nothing
    shape = _brm_julia_law_shape(law, state; dotted=_brm_is_dotted(law))
    if ismissing(shape)
        state.pending = true
        return nothing
    end
    detail = _brm_julia_law_detail(target, f, shape, explicit)
    isnothing(detail) && return nothing
    restricted = get(state.restricted, state.key, nothing)
    isnothing(restricted) || return _brm_julia_restricted_law!(state, law, target, restricted)
    # Dots cannot fix a mismatch between the law and the response axes.
    statement = _brm_julia_law_text(lhs, written, explicit, nothing)
    hint = _brm_julia_grouped_hint(state, lhs, law)
    replacement = if (explicit && shape isa Tuple) || !isempty(hint)
        ""
    else
        proposed = _brm_julia_law_suggestion(state, lhs, law, target)
        proposed == statement ? "" : proposed
    end
    push!(state.issues, _BRMSyntaxIssue(:law, state.key, statement, statement,
        replacement, detail * hint))
    nothing
end

# What the target of laws of `shape` does not fit, in words, or `nothing`.
function _brm_julia_law_detail(target, @nospecialize(f), @nospecialize(shape), explicit::Bool)
    shape isa _BRMLawProblem && return shape.detail
    (!target.observed || isnothing(target.size)) && return nothing
    entries = "`$(target.name)` has $(prod(target.size)) " *
        (prod(target.size) == 1 ? "entry" : "entries")
    if !explicit
        isempty(target.size) ? nothing :
            entries * ", and one draw of `$(_brm_julia_law_name(f))` is a number"
    elseif shape isa Tuple && !_brm_broadcasts_to(shape, target.size)
        entries * " and the laws have $(prod(shape))"
    else
        nothing
    end
end

# A statement written `restricted(D, lower, upper)` is read here as its
# declaration-bound law `D(...; lower, upper)` (`_brm_restricted_operations`),
# and that law does not fit its target. The refusal quotes the statement as
# written. If `D` fits the target without the bounds, the bounds are what does
# not: `restricted` bounds a parameter's declaration, so its bounds can differ
# by entry only on a declared vector, and a response's bounds are a truncation.
function _brm_julia_restricted_law!(state::_BRMJuliaValues, law::ExprColumn, target,
        statement::ExprColumn)
    text = _brm_julia_statement_text(state.key, statement)
    lhs, written = getargs(statement, 2)
    kwargs = getkwargs(law)
    unbounded = _brm_respelled(law, getargs(law)...;
        (key => kwargs[key] for key in keys(kwargs) if !(key in (:lower, :upper)))...)
    shape = _brm_julia_law_shape(unbounded, state; dotted=_brm_is_dotted(unbounded))
    if ismissing(shape)
        state.pending = true
        return nothing
    end
    detail = _brm_julia_law_detail(target, getf(law), shape,
        get(getkwargs(statement), :broadcast_observation, false))
    isnothing(detail) && (detail = _brm_julia_restricted_detail(lhs, written, target))
    push!(state.issues, _BRMSyntaxIssue(:law, state.key, text, text, "", detail))
    nothing
end

# Why the bounds of `lhs ~ restricted(...)` do not fit, with the statements
# that say what the model means: a truncation for a response, a declared size
# for a vector parameter. Both are a change to the model, not a respelling, so
# they stay out of the syntax report's replacement.
function _brm_julia_restricted_detail(@nospecialize(lhs), written::ExprColumn, target)
    base, bounds = _brm_restricted_parts(written)
    args = (base, get(bounds, :lower, nothing), get(bounds, :upper, nothing))
    spelling = _brm_spelling(written) | _BRM_DOTTED
    wrapped(f) = _brm_spelled_column(f, args, (;), spelling)
    truncation = "a truncation, which renormalizes the law on them: " *
        "`$(_brm_julia_law_text(lhs, wrapped(truncated), true, nothing))`"
    target.observed && !isnothing(target.size) && return "`restricted` bounds a " *
        "parameter's declaration, and `$(target.name)` is data. A response's bounds are " *
        truncation
    "`restricted` bounds a parameter's declaration, and `$(target.name)` declares no " *
        "size, so its bounds cannot differ by entry. As a vector parameter, " *
        "`$(target.name)` declares its size `n`: " *
        "`$(_brm_julia_law_text(lhs, wrapped(restricted), true, "[1:n]"))`. " *
        "As a response, its bounds are " * truncation
end

# A single broadcast over a vector of vectors passes one vector to each
# constructor. Grouping and concatenation are different model edits, so keep
# this advice out of the syntax report's automatic replacement field.
function _brm_julia_grouped_hint(state::_BRMJuliaValues, @nospecialize(lhs), law::ExprColumn)
    y = _brm_julia_data(lhs)
    # A prediction replay's omitted response has no entries to group by.
    y isa _BRMAbsentResponse && return ""
    y isa AbstractVector && !isempty(y) && lhs isa NamedColumn || return ""
    groups = Pair{Symbol,Any}[]
    names = Set{Symbol}((name(lhs),))
    refused = Ref(false)
    _brm_julia_law_groups!(groups, names, refused, law, state) || return ""
    refused[] || return ""
    sort!(groups; by=first)
    # Check the inner lengths too. The number of groups can coincide with
    # the number of observations even when some groups are empty.
    lengths = length.(last(first(groups)))
    lined_up = all(group -> length.(last(group)) == lengths, groups)
    if lined_up && all(v -> v isa AbstractVector, y) && length.(y) == lengths
        index = :i
        while index in names
            index = Symbol(index, :_)
        end
        cell = _brm_julia_law_text(Symbol(name(lhs), "[", index, "]"),
            _brm_julia_group_value(law, Set(first.(groups)), index), true, nothing)
        return ". Inside `@plate for $index in eachindex($(name(lhs)))`, use `$cell`"
    elseif lined_up && all(v -> v isa Number, y) && length(y) == sum(lengths)
        return ". For the flat response `$(name(lhs))`, concatenate the groups " *
            "with " * join(("`reduce(vcat, $column)`" for column in first.(groups)), " and ")
    end
    ". Check the lengths of the groups in " *
        join(("`$column`" for column in first.(groups)), " and ") * " against `$(name(lhs))`"
end

# Collect the lists of groups that `x`, a law or an argument of one, reads into
# `groups` and every name into `names`. False where some part of `x` is not a
# number, a list of groups or a call that works on one group as it does on all
# of them, so that the same text need not hold inside a cell. `refused`: Julia
# has no law of a group in one of the places that read one.
_brm_julia_law_groups!(_groups, _names, _refused, @nospecialize(x), _state) =
    x isa Number || isnothing(x)
function _brm_julia_law_groups!(groups, names, refused, x::NamedColumn, state)
    push!(names, name(x))
    _brm_julia_is_nothing(x) && return true
    value = _brm_julia_operand(x, state)
    value isa Number && return true
    value isa AbstractVector && !isempty(value) &&
        all(v -> v isa AbstractVector{<:Number}, value) || return false
    any(group -> first(group) === name(x), groups) || push!(groups, name(x) => value)
    true
end
function _brm_julia_law_groups!(groups, names, refused, x::ExprColumn, state)
    f = getf(x)
    law = _brm_julia_is_law(x)
    law || _rk_rowwise_callable(f) || f === _brm_dotted_product || f === _brm_julia_product ||
        return false
    isempty(getkwargs(x)) || return false
    grouped = Bool[]
    for (i, arg) in enumerate(getargs(x))
        inner = Pair{Symbol,Any}[]
        _brm_julia_law_groups!(inner, names, refused, arg, state) || return false
        # `Ref(loc)` hands the whole list to every entry.
        isempty(inner) || !_brm_is_shared(x, i) || return false
        foreach(group -> any(known -> first(known) === first(group), groups) ||
            push!(groups, group), inner)
        push!(grouped, !isempty(inner) && !_brm_julia_is_law(arg))
    end
    law || return true
    if _brm_is_law_wrapper(f)
        any(grouped) && (refused[] = true)
        return true
    end
    _brm_julia_is_family(f) || return false
    any(grouped) && !_brm_julia_has_law(f, grouped, fill([_BRM_PROBE_PLACEHOLDER], length(grouped))) &&
        (refused[] = true)
    _brm_julia_has_law(f, map(!_brm_julia_is_law, getargs(x)),
        fill(_BRM_PROBE_PLACEHOLDER, length(grouped)))
end

# `x` inside the cell of one group: each list of `columns` read at `index`, and
# each law that reads one dotted, since it is one law per entry of the group.
_brm_julia_group_value(@nospecialize(x), _columns, _index) = x
_brm_julia_group_value(x::NamedColumn, columns, index) = name(x) in columns ?
    NamedColumn(Symbol(name(x), "[", index, "]"), MissingColumn()) : x
function _brm_julia_group_value(x::ExprColumn, columns, index)
    args = map(arg -> _brm_julia_group_value(arg, columns, index), getargs(x))
    all(i -> args[i] === getargs(x)[i], eachindex(args)) && return x
    _brm_spelled_column(getf(x), Tuple(args), getkwargs(x),
        _brm_julia_is_law(x) ? _brm_spelling(x) | _BRM_DOTTED : _brm_spelling(x))
end

function _brm_julia_declared_law!(state::_BRMJuliaValues, @nospecialize(lhs), marker::ExprColumn)
    extents = getargs(marker)[1:end-1]
    law = last(getargs(marker))
    law isa ExprColumn || return nothing
    shape = _brm_julia_law_shape(law, state)
    ismissing(shape) && (state.pending = true; return nothing)
    declared = map(_brm_data_value, extents)
    all(extent -> extent isa Real && isinteger(extent), declared) || (declared = nothing)
    detail = if shape isa _BRMLawProblem
        shape.detail
    elseif shape isa Tuple && !isnothing(declared) &&
            !_brm_broadcasts_to(shape, Tuple(Int.(declared)))
        "the declared size is $(join(Int.(declared), " × ")) and the laws have " *
        "$(join(shape, " × ")) entries"
    else
        nothing
    end
    isnothing(detail) && return nothing
    statement = _brm_julia_statement_text(state.key, state.statement)
    push!(state.issues, _BRMSyntaxIssue(:law, state.key, statement, statement, "", detail))
    nothing
end

# The statement `lhs .~ Family.(args...)` that says one law per entry, with
# each argument an entry's law needs whole wrapped in `Ref`. A name the data
# does not hold keeps its spelling: it is a response left out, or a vector the
# arguments size, and reads the same either way.
_brm_julia_law_suggestion(state::_BRMJuliaValues, @nospecialize(lhs), law::ExprColumn, target) =
    _brm_julia_law_text(lhs, _brm_julia_dotted_law(state, law, true,
        isnothing(target) ? nothing : target.size), true, nothing)
_brm_julia_has_array(state::_BRMJuliaValues, @nospecialize(arg)) =
    !isempty(_brm_julia_size(something(_brm_julia_operand(arg, state), 0.0)))
_brm_julia_arg_has_array(state::_BRMJuliaValues, @nospecialize(arg)) =
    _brm_julia_is_law(arg) ? _brm_julia_law_has_array(state, arg) :
    _brm_is_law_list(arg) ? any(entry -> _brm_julia_law_has_array(state, entry), arg) :
        _brm_julia_has_array(state, arg)
function _brm_julia_law_has_array(state::_BRMJuliaValues, law::ExprColumn)
    # A varying endpoint or primary window can be the only array in a nested law,
    # as in weighted(interval_censored(Normal(0, 1); upper=hi), weights(w)) or
    # double_interval_censored(LogNormal(mu, sigma); primary_event=Uniform(0, pwindow)).
    names = _brm_julia_row_arguments(getf(law))
    any(key -> key in names && _brm_julia_arg_has_array(state, getkwargs(law)[key]),
        keys(getkwargs(law))) && return true
    any(arg -> _brm_julia_arg_has_array(state, arg), getargs(law))
end
# A list of values some of which differ by entry, as per-row mixture weights
# `[1 .- w, w]` are: under a broadcast, each entry's list is `vcat.(1 .- w, w)`.
_brm_julia_entry_list(state::_BRMJuliaValues, @nospecialize(arg)) =
    arg isa AbstractVector && !isempty(arg) && !_brm_is_law_list(arg) &&
        any(entry -> _brm_julia_has_array(state, entry), arg)
function _brm_julia_held_lists(state::_BRMJuliaValues, @nospecialize(arg))
    value = _brm_julia_operand(arg, state)
    value isa AbstractVector && any(entry -> entry isa AbstractArray, value)
end
# Whether a law of a list is one law per entry: an argument of it is an array,
# or a model value whose size is not known here.
_brm_julia_law_varies(state::_BRMJuliaValues, law::ExprColumn) =
    _brm_julia_law_has_array(state, law) || any(getargs(law)) do arg
        arg isa Union{Number,AbstractArray{<:Number}} && return false
        arg isa ExprColumn && _brm_prior_expression(arg) && return _brm_julia_law_varies(state, arg)
        value = _brm_julia_operand(arg, state)
        ismissing(value) || isnothing(value)
    end
# `outer`: the statement's own law is dotted whatever its arguments are; a law
# inside it (`TDist(5.0)` in `LocationScale.(mu, sigma, TDist(5.0))`) is one
# law for every entry unless an argument of its own is an array.
# `target`: the size of the statement's target where known; the laws have to
# broadcast to it. A law none of whose arguments differs by entry is one law,
# which every entry is drawn from: it stays undotted under `.~`
# (`b .~ Categorical(p)`).
function _brm_julia_dotted_law(state::_BRMJuliaValues, law::ExprColumn, outer::Bool,
        target=nothing)
    outer || _brm_julia_law_has_array(state, law) || return law
    f = getf(law)
    mixture = f isa Type && f <: MixtureModel
    raw = mixture ? Any[arg isa Tuple ? Any[arg...] : arg for arg in getargs(law)] :
        getargs(law)
    args = Any[_brm_julia_is_law(arg) ?
            _brm_julia_dotted_law(state, arg, false) :
        _brm_is_law_list(arg) ? [_brm_julia_law_varies(state, entry) ?
            _brm_julia_dotted_law(state, entry, true) : entry for entry in arg] :
        _brm_julia_entry_list(state, arg) ? _brm_dotted_call(:vcat, vcat, arg...) :
            arg for arg in raw]
    args, kwargs, positional = _brm_julia_positional_arguments(state, f, args, getkwargs(law))
    # Weights a name holds as one list per component are read per entry once
    # the name is assigned `vcat.(...)`: every entry shares the components.
    if mixture && length(args) >= 2 && args[2] isa NamedColumn &&
            _brm_julia_held_lists(state, args[2]) && _brm_is_law_list(args[1]) &&
            !any(entry -> _brm_julia_law_varies(state, entry), args[1])
        return _brm_spelled_column(f, Tuple(args), kwargs, _BRM_DOTTED | (_BRM_DOTTED << 1) | positional)
    end
    # A law of no arguments (`Arcsine()`) is the one law every entry is drawn from.
    isempty(args) && isempty(kwargs) && return law
    # The arguments that may have to be passed whole: arrays, and a list of laws.
    arrays = [i for (i, arg) in enumerate(args) if i <= 7 && !_brm_julia_is_nothing(arg) &&
        !_brm_julia_is_law(arg) &&
        (_brm_is_law_list(arg) || _brm_julia_has_array(state, arg))]
    # The fewest arguments passed whole with which Julia builds each entry.
    for count in 0:length(arrays), wrapped in _brm_julia_subsets(arrays, count)
        spelling = reduce(|, (_BRM_DOTTED << i for i in wrapped); init=_BRM_DOTTED | positional)
        candidate = _brm_spelled_column(getf(law), Tuple(args), kwargs, spelling)
        shape = _brm_julia_law_shape(candidate, state)
        shape isa Tuple || continue
        isnothing(target) || _brm_broadcasts_to(shape, target) || continue
        # Preserve a shared law already written undotted. For an incorrect
        # dotted call the candidate adds the missing Ref around its argument.
        outer && isempty(shape) && !isempty(wrapped) && !_brm_is_dotted(law) && return law
        return candidate
    end
    _brm_spelled_column(getf(law), Tuple(args), kwargs, _BRM_DOTTED | positional)
end
_brm_julia_subsets(items::Vector{Int}, count::Int) = count == 0 ? (Int[],) :
    (Int[items[i] for i in 1:length(items) if (mask >> (i - 1)) & 1 == 1]
        for mask in 0:(2^length(items) - 1) if count_ones(mask) == count)

function _brm_julia_law_text(@nospecialize(lhs), law::ExprColumn, explicit::Bool, declared)
    io = IOBuffer()
    _show_bare(io, lhs)
    isnothing(declared) || print(io, declared)
    print(io, explicit ? " .~ " : " ~ ")
    _show_bare(io, law)
    String(take!(io))
end

# ---- reporting ------------------------------------------------------------------

_brm_julia_name(@nospecialize(f)) = string(nameof(f))

_brm_julia_value_text(::Number) = "a number"
_brm_julia_value_text(x::AbstractArray) = _brm_julia_size_text(size(x))
_brm_julia_value_text(x::Union{Transpose{<:Any,<:AbstractVector},Adjoint{<:Any,<:AbstractVector}}) =
    "a row of $(length(x)) $(length(x) == 1 ? "entry" : "entries")"
_brm_julia_value_text(x::_BRMShapeOnly) = isempty(x.size) ? "a number" : _brm_julia_size_text(x.size)
_brm_julia_value_text(::_BRMUnreadOperand) = "a value whose shape BRM cannot read"
_brm_julia_value_text(::_BRMLawOperand) = "a law"
_brm_julia_value_text(::Nothing) = "`nothing`"
_brm_julia_value_text(x) = "a $(nameof(typeof(x)))"
_brm_julia_size_text(size::Tuple{Int}) =
    "a vector of $(only(size)) $(only(size) == 1 ? "entry" : "entries")"
_brm_julia_size_text(size::Tuple{Int,Int}) = "a $(size[1]) × $(size[2]) matrix"
_brm_julia_size_text(size::Tuple) = "an array of size $(join(size, " × "))"
function _brm_julia_operands_text(values)
    texts = String[_brm_julia_value_text(value) for value in values]
    length(texts) == 1 ? only(texts) :
        join(texts[1:end-1], ", ") * " and " * texts[end]
end
# Julia's own words, first line only: the method table that follows a
# `MethodError` is not about the model. When the probe ran on shortened
# stand-in arrays, a `DimensionMismatch`'s message names those stand-in
# extents rather than the operands' real sizes, so keep only its type name.
function _brm_julia_error_text(err, shortened::Bool=false)
    shortened && err isa DimensionMismatch && return "DimensionMismatch"
    text = first(split(sprint(showerror, err), '\n'))
    endswith(text, '.') ? chop(text) : text
end

function _brm_julia_statement_text(key::Symbol, @nospecialize(payload))
    payload isa ExprColumn{<:Union{typeof(assign),typeof(~)}} || return string(key)
    try
        sprint(_show_top, key, payload)
    catch
        string(key)
    end
end

# `written` is the call as the model wrote it, which the report quotes; `x`
# the same call over the operands this pass has read, which the replacement
# dots. Operands that do not broadcast have no dotted spelling either, so the
# message says that and proposes nothing.
function _brm_julia_issue!(state::_BRMJuliaValues, kind::Symbol,
        @nospecialize(written::ExprColumn), @nospecialize(x::ExprColumn), @nospecialize(f),
        values, detail::String)
    broadcasts = _brm_shapes_broadcast(map(_brm_julia_size, values)...)
    replacement = broadcasts ?
        sprint(_show_bare, _brm_spelled_column(f, getargs(x), getkwargs(x), _BRM_DOTTED)) : ""
    issue = _BRMSyntaxIssue(kind, state.key,
        _brm_julia_statement_text(state.key, state.statement),
        sprint(_show_bare, f === getf(written) ? written :
            ExprColumn(f, getargs(written)...; getkwargs(written)...)),
        replacement, broadcasts ? detail :
            detail * ", and these shapes do not broadcast for an elementwise call either")
    # A call written twice in a statement (`[(1 - w) / 2, (1 - w) / 2, w]`) is
    # one rewrite.
    issue in state.issues || push!(state.issues, issue)
    nothing
end

# Whether a report of the statements 0.2.x code spelled otherwise is asked for.
_brm_julia_reporting() = !isempty(get(ENV, "BRM_SYNTAX_REPORT", ""))

# `BRM_SYNTAX_REPORT=<file>` appends one line per issue, as tab-separated
# `kind`, `file`, `line`, the statement's name, the call or statement as
# written, its explicit spelling and the reason: the input of
# `tools/explicit_syntax.jl`, which writes the explicit spellings into the
# sources.
# What this process has written to each report. A model that is built is read
# again when it is merged and when each backend is built: a statement the
# report already places in its block is not listed again from such a later
# reading, which knows only the line that built the backend. A statement that
# is refused ends its model's build, so nothing reads it later: it is listed
# wherever it is found, also when another model wrote the same statement.
const _BRM_JULIA_REPORTED = Set{UInt}()
_brm_julia_read_again(issue::_BRMSyntaxIssue) = !(issue.kind in (:refused, :law))
function _brm_julia_report(issues, locations)
    path = get(ENV, "BRM_SYNTAX_REPORT", "")
    isempty(path) && return nothing
    clean(text) = replace(text, '\t' => ' ', '\n' => ' ')
    open(path, "a") do io
        caller = nothing
        for issue in issues
            # One listing per report file: a new file starts over.
            what = hash((path, issue.kind, issue.key, issue.written, issue.replacement))
            file, line = _brm_julia_location(issue, locations)
            if isempty(string(file))
                _brm_julia_read_again(issue) && what in _BRM_JULIA_REPORTED && continue
                # A statement no block locates (`@brm y ~ ...` on one line, a
                # model put together by a program): the caller's line.
                caller === nothing && (caller = _brm_julia_caller())
                file, line = caller
            else
                push!(_BRM_JULIA_REPORTED, what)
            end
            entry = hash((what, string(file), line))
            entry in _BRM_JULIA_REPORTED && continue
            push!(_BRM_JULIA_REPORTED, entry)
            println(io, join((string(issue.kind), clean(string(file)), string(line),
                string(issue.key), clean(issue.written), clean(issue.replacement),
                clean(issue.detail)), '\t'))
        end
    end
    nothing
end
_brm_julia_location(issue::_BRMSyntaxIssue, locations) = issue.line == 0 ?
    _brm_julia_location(issue.key, locations) : (issue.file, issue.line)
function _brm_julia_location(key::Symbol, locations)
    for (name, file, line) in locations
        name === key && return (something(file, ""), line)
    end
    ("", 0)
end
# The first frame outside this package: where the model was written or built.
function _brm_julia_caller()
    own = dirname(@__DIR__)
    for frame in stacktrace()
        file = string(frame.file)
        (startswith(file, own) || !isabspath(file) || frame.line <= 0 ||
            occursin("/julia/base/", file) || occursin("/stdlib/", file)) && continue
        return (file, Int(frame.line))
    end
    ("", 0)
end

function _brm_julia_message(issues, locations)
    lines = String[]
    for issue in issues
        file, line = _brm_julia_location(issue, locations)
        where_ = line == 0 ? "" : " ($(basename(string(file))):$line)"
        hint = isempty(issue.replacement) ? "" : " Write `$(issue.replacement)`" *
            (issue.kind === :law ? "." : " to apply it to each entry.")
        push!(lines, "`$(issue.statement)`$where_: $(issue.detail)." * hint)
    end
    head = "@brm: model code follows Julia: an undotted call means what Julia makes " *
        "of it for its operands, and a dotted one applies to each entry."
    length(lines) == 1 ? head * " " * only(lines) :
        head * "\n" * join(("  $index. $line" for (index, line) in enumerate(lines)), "\n")
end

# The statements `_brm_julia_values` is about to read, `(key, file, line)` each.
# `tools/syntax_harvest.jl` replaces this method to learn which written `@brm`
# blocks a finished model reads, and so leaves `_brm_julia_values` itself, whose
# keywords change with the pass, as it is here: keep this one argument.
_brm_julia_values_reads(@nospecialize(locations)) = nothing

"""
    _brm_julia_values(brmi; locations=(), restricted=Dict()) -> BRMI

Read every model-scope value of the finished model `brmi` as Julia reads it
(this file's header): refuse the calls Julia does not define, with their dotted
spellings, and give the whole-array calls Julia's meaning. A model whose code
is Julia's already is returned as it is. `locations` names the source line of
each statement, `(key, file, line)`, for the message, and `restricted` each
statement written `restricted(...)`, as written, by name. `final` says a backend
is being built from `brmi`, so that no read is left for a later merge to bind,
and `backend` which one (`:reactive` or `:stan`): it stores the cells of a
`@plate` output in its own way, so what reads them is respelled for it
(`cell_values.jl`). `returned` names the values a component returns, whose
cells its caller reads.
"""
Base.@nospecializeinfer function _brm_julia_values(@nospecialize(brmi::BRMI); locations=(),
        final::Bool=false, restricted::Dict{Symbol,Any}=Dict{Symbol,Any}(),
        backend::Symbol=:none, returned=())
    _brm_julia_values_reads(locations)
    previous = _brm_enter_task_local!(_BRM_BINDING_SYNTAX, !final)
    values = _brm_enter_task_local!(_BRM_COMPONENT_VALUES,
        get(_BRMDeclarationTable{Any}, task_local_storage(), _BRM_COMPONENT_VALUES))
    try
        return _brm_check_julia_values(brmi, locations, final, restricted, backend, returned)
    finally
        _brm_leave_task_local!(_BRM_COMPONENT_VALUES, values)
        _brm_leave_task_local!(_BRM_BINDING_SYNTAX, previous)
    end
end
Base.@nospecializeinfer function _brm_check_julia_values(@nospecialize(brmi::BRMI),
        @nospecialize(locations), final::Bool, restricted::Dict{Symbol,Any}, backend::Symbol,
        @nospecialize(returned))
    entries = _brm_operation_entries(brmi)
    probe = _brm_model_shape_probe(entries)
    state = _BRMJuliaValues(probe, _BRMDeclarationTable{Any}(),
        _BRMSyntaxIssue[], _BRMOperandValues(), _BRMDeclarationTable{Any}(),
        :model, nothing, false, final, restricted,
        _brm_cell_sources(entries, final ? probe : nothing))
    resolved = Any[]
    for (key, op) in entries
        if op isa NamedColumn && parent(op) isa ExprColumn{<:Union{typeof(assign),typeof(~)}}
            payload = _brm_julia_payload(key, op, state)
            push!(resolved, payload === parent(op) ? op : NamedColumn(name(op), payload))
        else
            push!(resolved, op)
        end
    end
    _brm_julia_cells!(state, entries, resolved)
    if !isempty(state.issues)
        _brm_julia_report(state.issues, locations)
        # `:meaning` and `:unread` issues are listed in a report alone.
        refused = filter(issue -> issue.kind === :refused || issue.kind === :law, state.issues)
        isempty(refused) || throw(ArgumentError(_brm_julia_message(refused, locations)))
    end
    backend === :none || _brm_check_matrix_slices(
        zip(first.(entries), resolved), state.cells, state.probe)
    # RK reads what a component returned as the list of cells it is.
    sources = backend === :none ? nothing :
        backend === :stan ? state.cells : _brm_cell_sources(entries)
    if !isnothing(sources)
        read = Any[key => op for ((key, _), op) in zip(entries, resolved)]
        marked = _brm_mark_cells(read, sources, state.probe, backend === :stan, returned)
        marked === read || (resolved = Any[last(entry) for entry in marked])
    end
    all(index -> resolved[index] === last(entries[index]), eachindex(resolved)) && return brmi
    BRMI(NamedTuple{Tuple(first.(entries))}(Tuple(resolved)), getfield(brmi, :documentation))
end
