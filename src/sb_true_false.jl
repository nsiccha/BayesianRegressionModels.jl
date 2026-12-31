# ---- True/false values on StanBlocks -----------------------------------------
#
# Stan has no true/false type and stores such values as the numbers 0 and 1. Julia's
# index of true/false values selects the true entries, where Stan would read entries 0
# and 1. StanBlocks selects the true ones where an index is a plain true/false vector,
# but it gives a column or row of a true/false matrix, one cell's part of a ragged
# column, and selected entries as numbers. So BRM follows which values are true/false,
# and `brm_mask` says so again where one is an index.
#
# `_sb_flags` is the Julia type of a value as far as that is concerned:
#
# - `nothing`: it holds no true/false values;
# - `Bool`, `Vector{Bool}`, `Matrix{Bool}`, or a list of such arrays;
# - `_SBFlagRead`: one of them or a vector, which StanBlocks' types tell apart;
# - `Any`: it is made from true/false values, and BRM cannot tell what it holds.
#
# Only a vector of them is an index. BRM refuses the others (`_sb_check_index`).
const _SBFlagRead = Union{Bool,Vector{Bool}}
_sb_holds_flags(@nospecialize(T)) = !isnothing(T) && T !== Any
_sb_is_mask(@nospecialize(T)) = _sb_holds_flags(T) && T <: _SBFlagRead && T !== Bool

_sb_data_flags(@nospecialize(_x)) = nothing
_sb_data_flags(::Bool) = Bool
_sb_data_flags(x::AbstractArray{Bool}) = Array{Bool,ndims(x)}
_sb_data_flags(::AbstractVector{Bool}) = Vector{Bool}
function _sb_data_flags(x::AbstractVector)
    isempty(x) && return eltype(x) <: AbstractArray{Bool} && isconcretetype(eltype(x)) ?
        Vector{Array{Bool,ndims(eltype(x))}} : nothing
    any(value -> value isa AbstractArray{Bool}, x) || return nothing
    flags = unique(map(_sb_data_flags, x))
    length(flags) == 1 ? Vector{only(flags)} : Any
end

# One entry of a list, one value of an array.
_sb_item_flags(@nospecialize(T)) = !_sb_holds_flags(T) ? T : T === Bool ? Any :
    T !== _SBFlagRead && eltype(T) <: AbstractArray ? eltype(T) : Bool
# What `value[indices...]` holds. Each index reads `:one` entry or `:many`, and is
# `nothing` where BRM cannot tell.
function _sb_read_flags(@nospecialize(T), reads)
    _sb_holds_flags(T) || return T
    (T === Bool || isempty(reads)) && return Any
    if T !== _SBFlagRead && eltype(T) <: AbstractArray
        length(reads) == 1 || return Any
        return only(reads) === :many ? T : eltype(T)
    end
    nothing in reads && return _SBFlagRead
    many = count(==(:many), reads)
    many == 0 ? Bool : Array{Bool,many}
end

# Calls whose value is true/false, whatever they read.
const _SB_FLAG_TESTS = (==, !=, <, <=, >, >=, ===, !==, isequal, isless, !, xor, in, iszero,
    isone, isfinite, isinf, isnan, isodd, iseven, isinteger, signbit, any, all, isempty)
# Calls of whole arrays that give numbers for true/false values.
const _SB_FLAG_COUNTS = (findall, findfirst, findlast, sum, count, length, size, ndims, axes,
    eachindex, firstindex, lastindex, argmax, argmin, sortperm, cumsum, mean, var, std, dot,
    Base.Colon(), range, _brm_julia_product)
# What a call holds for the `flags` of its arguments. For a function that is not named
# above, Julia's inference tells, also for one that the model's author wrote.
function _sb_call_flags(@nospecialize(f), dotted::Bool, flags)
    f in _SB_FLAG_TESTS && return dotted ? _SBFlagRead : Bool
    all(isnothing, flags) && return nothing
    f === ifelse && length(flags) == 3 && return _sb_same_flags(flags[2:3])
    !dotted && f in _SB_FLAG_COUNTS && return nothing
    entrywise = _brm_entrywise_callable(f)
    if !dotted && isnothing(entrywise)
        return f isa Function ? _sb_type_flags(Base.promote_op(f, (isnothing(T) ? Any : T for T in flags)...)) : Any
    end
    f = something(entrywise, Some(f))
    (isnothing(f) || any(T -> T === Any || !isnothing(T) && !(T <: Union{Bool,AbstractArray{Bool}}), flags)) && return Any
    # By entry it is what the function gives for `Bool`, beside a number of either kind.
    results = unique(_sb_type_flags(Base.promote_op(f, (isnothing(T) ? number : Bool for T in flags)...))
        for number in (Float64, Int))
    length(results) == 1 || return Any
    only(results) === Bool && !all(==(Bool), flags) ? _SBFlagRead : only(results)
end
function _sb_type_flags(@nospecialize(T))
    T === Union{} && return Any
    T === Bool && return Bool
    T <: AbstractVector{Bool} && return Vector{Bool}
    T <: AbstractMatrix{Bool} && return Matrix{Bool}
    held = T <: AbstractArray ? eltype(T) : T
    held <: Number && typeintersect(held, Bool) === Union{} ? nothing : Any
end
# One of several values, as a ternary gives it.
_sb_same_flags(flags) = allequal(flags) ? first(flags) :
    all(T -> _sb_holds_flags(T) && T <: _SBFlagRead, flags) ? _SBFlagRead : Any

_sb_index_text(@nospecialize(x)) = _brm_cell_text(x)
_sb_index_text(@nospecialize(x::AbstractColumn)) = sprint(_show_bare, x)
function _sb_check_index(@nospecialize(T), text)
    isnothing(T) || _sb_is_mask(T) || throw(ArgumentError("SBBRMI: the index `$(text())` is made " *
        "from true/false values, and " * (T === Any ?
            "BRM cannot tell whether it selects entries or names their positions" :
            "Julia selects entries by a vector of them only") *
        ". Write the positions, such as `findall(mask)`, or the true/false vector itself"))
end

# ---- Model values
_sb_flags(@nospecialize(_x)) = nothing
_sb_flags(::Bool) = Bool
_sb_flags(x::NamedColumn) = _sb_source_flags(parent(x))
_sb_source_flags(@nospecialize(_x)) = nothing
_sb_source_flags(x::DataColumn) = _sb_data_flags(parent(x))
_sb_source_flags(x::_BRMComponentInput) = x.flags
_sb_source_flags(x::ExprColumn{typeof(assign)}) = _sb_flags(last(getargs(x)))
_sb_source_flags(x::ExprColumn{typeof(~)}) = _sb_result_flags(last(getargs(x)))
# A component that is given true/false values may return some.
_sb_result_flags(@nospecialize(_x)) = nothing
function _sb_result_flags(@nospecialize(x::ExprColumn))
    component = getf(x)
    component isa BRMComponent || return nothing
    results = _brm_component_results(component)
    length(results) == 1 ? _sb_result_flags(component, x, only(results)) : nothing
end
function _sb_result_flags(component::BRMComponent, @nospecialize(call), result::Symbol)
    any(!isnothing, map(_sb_flags, _brm_component_arguments(component, call))) || return nothing
    _sb_flags(_brm_component_instance(component, call), result)
end
function _sb_field_flags(@nospecialize(x))
    read = _brm_component_field_read(x)
    isnothing(read) ? nothing : _sb_result_flags(read.component, read.call, read.result)
end
_sb_flags(model::BRMI, name::Symbol) =
    _brm_has_operation(model, name) ? _sb_flags(_brm_operation(model, name)) : nothing
function _sb_flags(@nospecialize(x::ExprColumn))
    f, args = getf(x), getargs(x)
    f === getindex && return _sb_read_flags(_sb_flags(first(args)), map(_sb_index_reads, Base.tail(args)))
    f === getproperty && return _sb_field_flags(x)
    f isa BRMComponent && return nothing
    f isa _BRMBroadcastCall && return _sb_call_flags(f.f, true, map(_sb_flags, args))
    _sb_call_flags(_sb_cell_function(f), _brm_is_dotted(x), map(_sb_flags, args))
end
_sb_index_reads(@nospecialize(_x)) = nothing
_sb_index_reads(::Integer) = :one
_sb_index_reads(::Union{Colon,AbstractVector}) = :many
_sb_index_reads(x::NamedColumn) = parent(x) isa DataColumn ?
    (parent(parent(x)) isa AbstractArray ? :many : :one) : nothing
_sb_index_reads(@nospecialize(x::ExprColumn)) = getf(x) === Base.Colon() || getf(x) === findall ? :many : nothing

# ---- Cells: the same for source, where `scope.flags` has the names.
_sb_flags(@nospecialize(_x), _scope) = nothing
_sb_flags(::Bool, _scope) = Bool
_sb_flags(x::Symbol, scope::_SBCellScope) = get(scope.flags, x, nothing)
function _sb_flags(x::Expr, scope::_SBCellScope)
    each(values) = Any[_sb_flags(value, scope) for value in values if !(value isa LineNumberNode)]
    if x.head === :ref
        return _sb_read_flags(_sb_flags(x.args[1], scope),
            Any[_sb_cell_index_reads(index, scope) for index in x.args[2:end]])
    elseif x.head === :call
        head = first(x.args)
        dotted = head isa Symbol && startswith(string(head), '.') && !startswith(string(head), "..")
        f = _sb_cell_function(_sb_cell_binding(scope, dotted ? Symbol(string(head)[2:end]) : head))
        f === getindex && return _sb_flags(Expr(:ref, x.args[2:end]...), scope)
        f isa BRMComponent && return Any
        return _sb_call_flags(f isa Base.Broadcast.BroadcastFunction ? f.f : f,
            dotted || f isa Base.Broadcast.BroadcastFunction, each(x.args[2:end]))
    elseif _brm_is_broadcast_call(x)
        f = _sb_cell_function(_sb_cell_binding(scope, first(x.args)))
        return _sb_call_flags(f, true, each(x.args[2].args))
    elseif x.head === :. && length(x.args) == 2 && x.args[2] isa QuoteNode
        return get(scope.flags, x.args[2].value, _sb_any_flags(each(x.args[1:1])))
    elseif x.head in (:if, :elseif)
        return _sb_same_flags(each(x.args[2:end]))
    elseif x.head in (:&&, :||)
        return Bool
    elseif x.head === :comparison
        return any(op -> startswith(string(op), '.'), x.args[2:2:end]) ? _SBFlagRead : Bool
    elseif x.head === :vect
        flags = each(x.args)
        return !isempty(flags) && all(==(Bool), flags) ? Vector{Bool} : _sb_any_flags(flags)
    elseif x.head === :generator
        flags = _sb_flags(x.args[1], _sb_generator_scope(scope, x))
        return flags === Bool ? Vector{Bool} : isnothing(flags) ? nothing : Any
    elseif x.head === :comprehension
        return _sb_flags(only(x.args), scope)
    elseif x.head === :block
        flags = each(x.args)
        return isempty(flags) ? nothing : last(flags)
    elseif x.head in (:quote, :inert, :brm_plate_index)
        return nothing
    end
    _sb_any_flags(each(x.args))
end
_sb_any_flags(flags) = all(isnothing, flags) ? nothing : Any
function _sb_cell_index_reads(@nospecialize(index), scope)
    index === :(:) && return :many
    (index === :end || _sb_cell_scalar_index(index, scope)) && return :one
    Meta.isexpr(index, :vect) || Meta.isexpr(index, :call) && first(index.args) in (:(:), :findall) ||
        index isa Symbol && index in scope.vectors ? :many : nothing
end
# Inside a generator its own names hide what the cell reads from outside, and one that
# runs over true/false values holds them.
function _sb_generator_scope(scope::_SBCellScope, x::Expr)
    items = Pair{Any,Any}[]
    names!(spec) = Meta.isexpr(spec, :(=), 2) ?
        push!(items, spec.args[1] => _sb_item_flags(_sb_flags(spec.args[2], scope))) :
        Meta.isexpr(spec, :filter) ? foreach(names!, spec.args[2:end]) : nothing
    foreach(names!, x.args[2:end])
    hidden = foldl((names, item) -> _brm_bound_symbols!(names, first(item)), items; init=Set{Symbol}())
    all(item -> isnothing(last(item)), items) &&
        isdisjoint(hidden, union(scope.outputs, scope.vectors, keys(scope.flags))) && return scope
    inner = _SBCellScope(scope.mod, setdiff(scope.integer_params, hidden), scope.data, scope.captures,
        scope.plate, setdiff(scope.outputs, hidden), setdiff(scope.vectors, hidden), scope.written,
        setdiff(scope.masks, hidden), filter(entry -> !(first(entry) in hidden), scope.flags))
    for (pattern, flags) in items
        isnothing(flags) || foreach(name -> _sb_name_flags!(inner, name, pattern isa Symbol ? flags : Any),
            _brm_bound_symbols!(Set{Symbol}(), pattern))
    end
    inner
end
# The cell gives `name` a value. It stores a true/false vector as numbers.
function _sb_name_flags!(scope::_SBCellScope, name::Symbol, @nospecialize(flags))
    _sb_is_mask(flags) ? push!(scope.masks, name) : delete!(scope.masks, name)
    isnothing(flags) ? delete!(scope.flags, name) : (scope.flags[name] = flags)
    scope
end
