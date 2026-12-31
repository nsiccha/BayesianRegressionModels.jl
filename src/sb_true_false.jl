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
# - a `NamedTuple` type: what each value that a component returned holds, with `Nothing`
#   for one that holds none;
# - `Any`: it is made from true/false values, and BRM cannot tell what it holds.
#
# Only a vector of them is an index. BRM refuses the others (`_sb_check_index`).
const _SBFlagRead = Union{Bool,Vector{Bool}}
# What a function without a method in Julia gives for true/false values. StanBlocks has
# its type, so `brm_one_position` accepts a single whole number as an index.
struct _SBStanResult end
_sb_holds_flags(@nospecialize(T)) = !isnothing(T) && T !== Any
_sb_is_mask(@nospecialize(T)) = _sb_holds_flags(T) && T <: _SBFlagRead && T !== Bool

_sb_record_flags(names, flags) = all(isnothing, flags) ? nothing :
    NamedTuple{Tuple(names),Tuple{(something(T, Nothing) for T in flags)...}}
function _sb_record_field_flags(@nospecialize(T), field)
    _sb_holds_flags(T) || return T
    T <: NamedTuple && hasfield(T, field) || return Any
    held = fieldtype(T, field)
    held === Nothing ? nothing : held
end

_sb_data_flags(@nospecialize(_x)) = nothing
_sb_data_flags(::Bool) = Bool
_sb_data_flags(x::AbstractArray{Bool}) = Array{Bool,ndims(x)}
_sb_data_flags(::AbstractVector{Bool}) = Vector{Bool}
_sb_data_flags(x::NamedTuple) = _sb_record_flags(keys(x), Any[_sb_data_flags(value) for value in x])
function _sb_data_flags(x::Union{Tuple,AbstractArray})
    x isa AbstractArray && typeintersect(eltype(x), Union{Bool,AbstractArray,Tuple,NamedTuple}) === Union{} &&
        return nothing
    isempty(x) && return x isa AbstractVector ? _sb_list_flags(_sb_empty_flags(eltype(x))) : nothing
    flags = unique(Any[_sb_data_flags(value) for value in x])
    length(flags) == 1 || return Any
    isnothing(only(flags)) || x isa Union{Tuple,AbstractVector} ? _sb_list_flags(only(flags)) : Any
end
# What the entries of an empty list would hold.
_sb_empty_flags(@nospecialize(_T)) = nothing
_sb_empty_flags(::Type{Union{}}) = nothing
_sb_empty_flags(::Type{Bool}) = Bool
_sb_empty_flags(::Type{<:AbstractArray{Bool,N}}) where {N} = Array{Bool,N}
_sb_empty_flags(::Type{<:AbstractVector{T}}) where {T} = _sb_list_flags(_sb_empty_flags(T))
_sb_empty_flags(::Type{<:NamedTuple{names,T}}) where {names,T<:Tuple} =
    _sb_record_flags(names, Any[_sb_empty_flags(field) for field in fieldtypes(T)])
# A list whose every entry holds `T`.
_sb_list_flags(@nospecialize(T)) = !_sb_holds_flags(T) ? T :
    T === Bool || T <: AbstractArray || T <: NamedTuple ? Vector{T} : Any

# One entry of a list, one value of an array.
_sb_item_flags(@nospecialize(T)) = !_sb_holds_flags(T) ? T : T === _SBFlagRead ? Bool :
    !(T <: AbstractArray) ? Any : eltype(T)
# One cell's part of a plate's input: a row of a matrix, and a record as it is.
_sb_part_flags(@nospecialize(T)) = !_sb_holds_flags(T) || T <: Union{Bool,NamedTuple} ? T :
    T <: Matrix ? Vector{Bool} : _sb_item_flags(T)
# What `value[indices...]` holds. Each index reads `:one` entry or `:many`, and is
# `nothing` where BRM cannot tell.
function _sb_read_flags(@nospecialize(T), reads)
    _sb_holds_flags(T) || return T
    (T !== _SBFlagRead && !(T <: AbstractArray) || isempty(reads)) && return Any
    if T !== _SBFlagRead && eltype(T) !== Bool
        length(reads) == 1 || return Any
        return only(reads) === :many ? T : eltype(T)
    end
    nothing in reads && return _SBFlagRead
    many = count(==(:many), reads)
    many == 0 ? Bool : Array{Bool,many}
end

# Calls whose value is true/false, whatever they read.
const _SB_FLAG_TESTS = (==, !=, <, <=, >, >=, ===, !==, isequal, isless, !, xor, in, iszero,
    isone, isfinite, isinf, isnan, isodd, iseven, isinteger, isapprox, signbit, any, all, isempty, Bool)
# Calls of whole arrays that give numbers for true/false values.
const _SB_FLAG_COUNTS = (findall, findfirst, findlast, sum, count, length, size, ndims, axes,
    eachindex, firstindex, lastindex, argmax, argmin, sortperm, cumsum, mean, var, std, dot,
    Base.Colon(), range, _brm_julia_product)
# What a call holds for the `flags` of its arguments. For a function that is not named
# above, Julia's inference tells, also for one that the model's author wrote.
function _sb_call_flags(@nospecialize(f), dotted::Bool, flags, names=())
    f in _SB_FLAG_TESTS && return dotted ? _SBFlagRead : Bool
    all(isnothing, flags) && !_sb_is_authors(f) && return nothing
    !dotted && f in _SB_FLAG_COUNTS && return nothing
    _SBStanResult in flags && return all(T -> isnothing(T) || T === _SBStanResult, flags) ? _SBStanResult : Any
    _sb_is_authors(f) && return _sb_authors_flags(f, dotted, flags, names)
    if f === ifelse && length(flags) == 3
        held = _sb_same_flags(flags[2:3])
        # `ifelse.(mask, true, false)` has the entries of `mask`.
        return dotted && held === Bool && flags[1] !== Bool ? _SBFlagRead : held
    end
    entrywise = _brm_entrywise_callable(f)
    if !dotted && isnothing(entrywise)
        f isa Function || return Any
        types = Any[isnothing(T) ? Any : T for T in flags]
        return isempty(methods(f, Tuple{types...})) ? _SBStanResult : _sb_type_flags(Base.promote_op(f, types...))
    end
    f = something(entrywise, Some(f))
    (isnothing(f) || any(T -> T === Any || !isnothing(T) && !(T <: Union{Bool,AbstractArray{Bool}}), flags)) && return Any
    # By entry it is what the function gives for `Bool`, beside a number of either kind.
    results = unique(_sb_type_flags(Base.promote_op(f, (isnothing(T) ? number : Bool for T in flags)...))
        for number in (Float64, Int))
    length(results) == 1 || return Any
    only(results) === Bool && !all(==(Bool), flags) ? _SBFlagRead : only(results)
end
# A function that the model's author wrote in Julia can make true/false values from
# numbers. Its inferred result tells, for numbers, vectors and matrices where its
# signature leaves the arguments open. One that only Stan has gives what Stan gives.
_sb_is_authors(@nospecialize(f)) = f isa Function && !_brm_is_julia_library(f) && !(f isa _BRMJuliaCall) &&
    !(nameof(Base.moduleroot(parentmodule(f))) in (:BayesianRegressionModels, :StanBlocks))
# `flags` has the arguments, and after them the keywords, `names`.
function _sb_authors_flags(@nospecialize(f), dotted, flags, names=())
    isempty(methods(f)) && return all(isnothing, flags) ? nothing : _SBStanResult
    dotted && any(T -> T === Any || !isnothing(T) && !(T <: Union{Bool,AbstractArray{Bool}}), flags) && return Any
    n = length(flags) - length(names)
    result(types) = isempty(names) ? Base.promote_op(f, types...) :
        Base.promote_op(Core.kwcall, NamedTuple{Tuple(names),Tuple{types[n+1:end]...}}, typeof(f), types[1:n]...)
    open = Any[isnothing(T) ? Any : dotted ? Bool : T for T in flags]
    # The methods that the call can reach.
    left = Set{Method}(methods(f, Tuple{open[1:n]...}))
    isempty(left) && return Any
    held = _sb_type_flags(result(open))
    if held === Any
        found = Set{Any}()
        for number in (Float64, Int)
            tried = dotted ? (number,) : (number, Vector{number}, Matrix{number})
            length(tried)^count(isnothing, flags) <= 256 || continue
            for types in Iterators.product((isnothing(T) ? tried : (dotted ? Bool : T,) for T in flags)...)
                T = result(types)
                # It throws, or gives nothing for no entries: this trial tells nothing.
                T <: Nothing && continue
                push!(found, _sb_type_flags(T))
                setdiff!(left, methods(f, Tuple{types[1:n]...}))
            end
        end
        # The others by their own signatures, such as one for a list of vectors, or for a
        # vector of `Float64` and an `Int`.
        for method in left
            signature = Base.unwrap_unionall(method.sig).parameters[2:end]
            length(signature) == n && !any(Base.isvarargtype, signature) || return Any
            own = Any[typeintersect(T, Base.rewrap_unionall(S, method.sig)) for (T, S) in zip(open, signature)]
            tried = map(own) do T
                fit = filter(S -> S <: T, Any[Float64, Int, Vector{Float64}, Vector{Int}])
                isempty(fit) ? Any[T] : fit
            end
            given = prod(length, tried; init=1) > 256 ? Any[] :
                Any[result(Any[types...; open[n+1:end]]) for types in Iterators.product(tried...)]
            all(T -> T <: Nothing, given) && (given = Any[result(Any[own; open[n+1:end]])])
            foreach(T -> T <: Nothing || push!(found, _sb_type_flags(T)), given)
        end
        held = length(found) == 1 ? only(found) :
            Vector{Bool} in found && all(T -> _sb_holds_flags(T) && T <: Union{Bool,AbstractArray{Bool}}, found) ?
            _SBFlagRead : Any
    end
    # Dotted, an array for each entry is a list of them.
    dotted && !isnothing(held) ? (held === Bool ? _SBFlagRead : Any) : held
end
function _sb_type_flags(@nospecialize(T))
    # `findfirst` gives a position or nothing.
    T = Base.typesplit(T, Nothing)
    T === Union{} && return Any
    T === Bool && return Bool
    T <: AbstractVector{Bool} && return Vector{Bool}
    T <: AbstractMatrix{Bool} && return Matrix{Bool}
    held = T <: AbstractArray ? eltype(T) : T
    held <: Union{Number,CartesianIndex} && typeintersect(held, Bool) === Union{} ? nothing : Any
end
# One of several values, as a ternary gives it.
_sb_same_flags(flags) = allequal(flags) ? first(flags) :
    all(T -> _sb_holds_flags(T) && T <: _SBFlagRead, flags) ? _SBFlagRead : Any

_sb_index_text(@nospecialize(x)) = _brm_cell_text(_sb_written_call(x))
_sb_index_text(@nospecialize(x::AbstractColumn)) = sprint(_show_bare, x)
function _sb_check_index(@nospecialize(T), text)
    isnothing(T) || _sb_is_mask(T) || T === _SBStanResult || throw(ArgumentError("SBBRMI: the index `$(text())` is made " *
        "from true/false values, and " * (T === Any ?
            "BRM cannot tell whether it selects entries or names their positions" :
            "Julia selects entries by a vector of them only") *
        ". Write the positions, such as `findall(mask)`, or the true/false vector itself"))
end

# ---- Model values
_sb_flags(@nospecialize(x)) = _sb_data_flags(x)
# While a model is built: what each of its definitions holds, found once however many
# statements read it, and the definitions its plates and `@scan` blocks read by name.
struct _SBFlagNames
    held::_BRMDeclarationTable{Any}
    # By the call of a component, what each field that is read of it holds.
    returned::_BRMDeclarationTable{Dict{Symbol,Any}}
    blocks::_BRMDeclarationTable{Any}
    declared::Dict{Symbol,Any}
    writers::Dict{Symbol,Any}
end
const _SB_FLAG_NAMES = :BayesianRegressionModels_sb_flags
_sb_flag_names() = get(task_local_storage(), _SB_FLAG_NAMES, nothing)
function _sb_enter_flag_names!(entries)
    outer = _sb_flag_names()
    (; declarations, writers) = _brm_plate_shape_probe(entries; model=true)
    _brm_enter_task_local!(_SB_FLAG_NAMES, _SBFlagNames(
        isnothing(outer) ? _BRMDeclarationTable{Any}() : outer.held,
        isnothing(outer) ? _BRMDeclarationTable{Dict{Symbol,Any}}() : outer.returned,
        isnothing(outer) ? _BRMDeclarationTable{Any}() : outer.blocks, declarations, writers))
end
_sb_leave_flag_names!(previous) = _brm_leave_task_local!(_SB_FLAG_NAMES, previous)
# The build has rewritten the model's statements.
function _sb_renew_flag_names!(entries)
    names = _sb_flag_names()
    (; declarations, writers) = _brm_plate_shape_probe(entries; model=true)
    merge!(names.declared, declarations)
    merge!(names.writers, writers)
    nothing
end
function _sb_flags(model::BRMI, name::Symbol)
    previous = _sb_enter_flag_names!(_brm_operation_entries(model))
    try
        return _sb_named_flags(name)
    finally
        _sb_leave_flag_names!(previous)
    end
end
# What the name holds that a cell reads from the model.
function _sb_named_flags(name::Symbol)
    names = _sb_flag_names()
    isnothing(names) && return nothing
    haskey(names.writers, name) && return _sb_block_flags(names.writers[name], name)
    _sb_flags(get(names.declared, name, nothing))
end
function _sb_flags(x::NamedColumn)
    parent(x) isa MissingColumn && return isnothing(_sb_flag_names()) ||
        !haskey(_sb_flag_names().writers, name(x)) ? nothing : _sb_named_flags(name(x))
    names = _sb_flag_names()
    isnothing(names) || return get!(() -> _sb_source_flags(parent(x), x), names.held, x)
    previous = _sb_enter_flag_names!(())
    try
        return _sb_flags(x)
    finally
        _sb_leave_flag_names!(previous)
    end
end
_sb_source_flags(@nospecialize(_x), _column) = nothing
_sb_source_flags(x::DataColumn, _column) = _sb_data_flags(parent(x))
_sb_source_flags(x::_BRMComponentInput, _column) = isnothing(x.flags) ? _sb_flags(x.value) : something(x.flags)
function _sb_source_flags(x::ExprColumn{typeof(assign)}, column)
    value = last(getargs(x))
    value isa ExprColumn{typeof(_brm_scan_block)} && return _sb_block_flags(column, name(column))
    value isa ExprColumn{typeof(_brm_scan_carried)} &&
        return _sb_block_flags(first(getargs(value)), name(column))
    _sb_flags(value)
end
function _sb_source_flags(x::ExprColumn{typeof(~)}, column)
    _brm_is_plate_declaration(x) && return _sb_block_flags(column, name(column))
    target, law = getargs(x, 2)
    law isa ExprColumn && getf(law) isa BRMComponent && return _sb_result_flags(law)
    # A response is data, also the input of a component that a cell calls. A parameter is a number.
    target isa NamedColumn && parent(target) isa Union{DataColumn,_BRMComponentInput} ? _sb_flags(target) : nothing
end
# What a component input holds, from the names of its caller, which is being built.
_sb_input_flags(@nospecialize(value)) = isnothing(_sb_flag_names()) ? nothing : Some(_sb_flags(value))

# The value a component returns. One made of numbers alone needs no look inside.
function _sb_result_flags(@nospecialize(x::ExprColumn))
    results = _brm_component_results(getf(x))
    length(results) == 1 ? _sb_result_flags(getf(x), x, only(results)) : Any
end
function _sb_result_flags(component::BRMComponent, @nospecialize(call), result::Symbol)
    any(!isnothing, map(_sb_flags, _brm_component_arguments(component, call))) ||
        _sb_makes_flags(component) || return nothing
    _sb_flags(_brm_component_instance(component, call), result)
end
# Whether statements can make true/false values from numbers.
function _sb_makes_flags(component::BRMComponent)
    (; body, value, defaults) = _brm_component_parts(component.source)
    any(x -> _sb_makes_flags(x, component.scope), (body..., value, values(defaults)...))
end
_sb_makes_flags(@nospecialize(x), _scope) = x isa Bool
function _sb_makes_flags(x::Expr, scope)
    x.head in (:&&, :||, :comparison) && return true
    if x.head === :call || _brm_is_broadcast_call(x)
        head = first(x.args)
        head isa Symbol && startswith(string(head), '.') && (head = Symbol(string(head)[2:end]))
        f = _sb_cell_binding(scope, head)
        (f in _SB_FLAG_TESTS || f isa BRMComponent && _sb_makes_flags(f) || _sb_is_authors(f)) && return true
    end
    any(arg -> _sb_makes_flags(arg, scope), x.args)
end

# `x.field`: a returned field of a component, or a field of a record.
function _sb_field_flags(@nospecialize(x))
    read = _brm_component_field_read(x)
    object, field = getargs(x)
    names = _sb_flag_names()
    result() = _sb_result_flags(read.component, read.call, read.result)
    isnothing(read) || return isnothing(names) ? result() :
        get!(result, get!(Dict{Symbol,Any}, names.returned, object), read.result)
    _sb_record_field_flags(_sb_flags(object), field isa QuoteNode ? field.value : field)
end
function _sb_flags(@nospecialize(x::ExprColumn))
    f, args = getf(x), getargs(x)
    f === getindex && return _sb_read_flags(_sb_flags(first(args)), map(_sb_index_reads, Base.tail(args)))
    f === getproperty && return _sb_field_flags(x)
    f isa BRMComponent && return _sb_result_flags(x)
    dotted = f isa _BRMBroadcastCall || _brm_is_dotted(x)
    f = f isa _BRMBroadcastCall ? f.f : _sb_cell_function(f)
    keywords = getkwargs(x)
    _sb_is_authors(f) && !isempty(keywords) || return _sb_call_flags(f, dotted, map(_sb_flags, args))
    _sb_call_flags(f, dotted, Any[map(_sb_flags, args)..., map(_sb_flags, values(keywords))...], keys(keywords))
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
        f = _sb_flags_function(dotted ? Symbol(string(head)[2:end]) : head, scope)
        f === brm_mask && return Vector{Bool}
        # An index that BRM has written already: the positions of the true entries.
        f === brm_axis_index && return nothing
        written = _brmd_written_read(f, x.args[2:end]...)
        isnothing(written) || return _sb_flags(written, scope)
        f === getindex && return _sb_flags(Expr(:ref, x.args[2:end]...), scope)
        f isa BRMComponent && return Any
        return _sb_cell_call_flags(f isa Base.Broadcast.BroadcastFunction ? f.f : f,
            dotted || f isa Base.Broadcast.BroadcastFunction, x.args[2:end], scope)
    elseif _brm_is_broadcast_call(x)
        return _sb_cell_call_flags(_sb_flags_function(first(x.args), scope), true, x.args[2].args, scope)
    elseif x.head === :. && length(x.args) == 2 && x.args[2] isa QuoteNode
        return _sb_record_field_flags(_sb_flags(x.args[1], scope), x.args[2].value)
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
# `f(x, c=1.0; d)` in a cell. As at model scope, only a function of the author's is asked
# with its keywords.
function _sb_cell_call_flags(@nospecialize(f), dotted, args, scope)
    is_keywords(arg) = Meta.isexpr(arg, (:parameters, :kw))
    given = filter(!is_keywords, args)
    flags(values) = Any[_sb_flags(value, scope) for value in values]
    _sb_is_authors(f) || return _sb_call_flags(f, dotted, flags(given))
    keywords = reduce(vcat, (Meta.isexpr(arg, :parameters) ? arg.args : Any[arg] for arg in filter(is_keywords, args)); init=Any[])
    # `f(xs...)`: BRM does not know the arguments.
    any(arg -> Meta.isexpr(arg, :...), given) && return Any
    all(arg -> arg isa Symbol || Meta.isexpr(arg, :kw, 2), keywords) || return Any
    named(arg) = arg isa Symbol ? arg => arg : arg.args[1] => arg.args[2]
    pairs = map(named, keywords)
    _sb_call_flags(f, dotted, flags(Any[given; last.(pairs)]), Tuple(first.(pairs)))
end
# An argument that the model gives a component is lowered before the cell reads it.
_sb_flags_function(@nospecialize(head), scope) =
    head isa Function ? head : _sb_cell_function(_sb_cell_binding(scope, head))
_sb_written_call(@nospecialize(x)) = x
function _sb_written_call(x::Expr)
    x = Expr(x.head, map(_sb_written_call, x.args)...)
    Meta.isexpr(x, :call) && first(x.args) isa Function || return x
    written = _brmd_written_read(x)
    isnothing(written) ? Expr(:call, nameof(first(x.args)), x.args[2:end]...) : written
end
function _sb_cell_index_reads(@nospecialize(index), scope)
    index = _sb_written_call(index)
    index in (:(:), :Colon) && return :many
    (index === :end || _sb_cell_scalar_index(index, scope)) && return :one
    Meta.isexpr(index, :vect) || Meta.isexpr(index, :call) && first(index.args) in (:(:), :Colon, :findall) ||
        index isa Symbol && index in scope.vectors ? :many : nothing
end
# The names that a loop or generator over `spec` gives, with what each holds.
function _sb_item_names(@nospecialize(spec), scope)
    Meta.isexpr(spec, :block) && return reduce(vcat, (_sb_item_names(s, scope) for s in spec.args); init=Pair{Symbol,Any}[])
    Meta.isexpr(spec, :filter) && return reduce(vcat, (_sb_item_names(s, scope) for s in spec.args[2:end]); init=Pair{Symbol,Any}[])
    Meta.isexpr(spec, :(=), 2) || return Pair{Symbol,Any}[]
    target, over = spec.args
    if Meta.isexpr(target, :tuple, 2) && Meta.isexpr(over, :call, 2) && all(name -> name isa Symbol, target.args) &&
            _sb_flags_function(first(over.args), scope) === enumerate
        return Pair{Symbol,Any}[target.args[1] => nothing,
            target.args[2] => _sb_item_flags(_sb_flags(over.args[2], scope))]
    end
    held = _sb_item_flags(_sb_flags(over, scope))
    Pair{Symbol,Any}[name => target isa Symbol || isnothing(held) ? held : Any
        for name in _brm_bound_symbols!(Set{Symbol}(), target)]
end
# ---- Plates and `@scan` blocks: what each array they fill holds, from their statements.
function _sb_block_flags(block::NamedColumn, output::Symbol)
    held = get!(() -> _sb_follow_block(parent(block)), _sb_flag_names().blocks, block)
    get(held, output, nothing)
end
_sb_follow_block(@nospecialize(_x)) = Dict{Symbol,Any}()
function _sb_follow_block(@nospecialize(x::ExprColumn{typeof(assign)}))
    value = last(getargs(x))
    value isa ExprColumn{typeof(_brm_scan_block)} || return Dict{Symbol,Any}()
    body = first(getargs(value))
    scope = _sb_name_ahead!(_sb_block_scope(body, ()), body)
    _sb_follow_flags!(scope, _brm_inline_expr(body).args[2])
    scope.flags
end
function _sb_follow_block(@nospecialize(x::ExprColumn{typeof(~)}))
    target, law = getargs(x, 2)
    _brm_is_plate_declaration(x) || return Dict{Symbol,Any}()
    body = first(getargs(law))
    scope = _sb_name_ahead!(_sb_block_scope(body, Base.tail(getargs(law))), body)
    held = _sb_follow_flags!(scope, _brm_inline_expr(body).args[2])
    outputs = _brm_inline_outputs(body)
    filled = Dict{Symbol,Any}(output => _sb_list_flags(get(scope.flags, output, nothing)) for output in outputs)
    filled[isempty(outputs) ? name(target) : last(outputs)] = _sb_list_flags(held)
    filled
end
# The names the statements read from the model, and one cell's part of each input.
function _sb_block_scope(body::_BRMInlineBody, inputs)
    flags, captures = Dict{Symbol,Any}(), Dict{Symbol,Any}()
    integers, vectors = Set{Symbol}(), Set{Symbol}()
    for key in _brm_operation_references!(Set{Symbol}(), body)
        held = _sb_named_flags(key)
        isnothing(held) || (flags[key] = held)
        column = get(_sb_flag_names().declared, key, nothing)
        column isa NamedColumn && parent(column) isa DataColumn || continue
        parent(parent(column)) isa AbstractVector && push!(vectors, key)
        _brm_data_scalar_name(column) === nothing || (captures[key] = column)
    end
    signature = first(_brm_inline_expr(body).args)
    for (param, input) in zip(signature isa Symbol ? (signature,) : signature.args, inputs)
        held = _sb_part_flags(_sb_flags(input))
        isnothing(held) ? delete!(flags, param) : (flags[param] = held)
        input isa NamedColumn && parent(input) isa DataColumn &&
            parent(parent(input)) isa AbstractVector{<:Integer} && push!(integers, param)
    end
    _SBCellScope(_brm_inline_scope(body), integers, Dict{Symbol,Any}(), captures, :flags, Set{Symbol}(),
        vectors, Set{Symbol}(), Set{Symbol}(), flags, Dict{Symbol,Bool}())
end
# Goes through the statements and gives what the last one holds.
_sb_follow_flags!(scope, @nospecialize(x)) = _sb_flags(x, scope)
function _sb_follow_flags!(scope, x::Expr)
    if x.head === :for
        foreach(((name, held),) -> _sb_name_flags!(scope, name, held), _sb_item_names(x.args[1], scope))
        # `for j in 2:n` gives one position at a time.
        Meta.isexpr(x.args[1], :(=), 2) && Meta.isexpr(x.args[1].args[2], :call) &&
            first(x.args[1].args[2].args) in (:(:), :eachindex) &&
            _brm_bound_symbols!(scope.integer_params, x.args[1].args[1])
        return _sb_follow_flags!(scope, x.args[2])
    elseif x.head in (:block, :local) || _is_brm_scan(x)
        held = nothing
        for statement in (_is_brm_scan(x) ? x.args[end:end] : x.args)
            statement isa LineNumberNode || (held = _sb_follow_flags!(scope, statement))
        end
        return held
    end
    drawn = isxcall(x, :~)
    drawn || Meta.isexpr(x, :(=), 2) || return _sb_flags(x, scope)
    target, value = drawn ? x.args[2:3] : x.args
    # A response keeps what its data hold.
    drawn && isnothing(_brm_component_cell_head(value, scope)) && return _sb_flags(target, scope)
    held = drawn ? _sb_drawn_flags(value, scope) : _sb_flags(value, scope)
    if target isa Symbol
        _sb_name_flags!(scope, target, held)
    elseif Meta.isexpr(target, :ref) && first(target.args) isa Symbol
        array = first(target.args)
        filled = length(target.args) == 2 ? _sb_list_flags(held) : isnothing(held) ? nothing : Any
        array in scope.written && filled !== get(scope.flags, array, nothing) && (filled = Any)
        push!(scope.written, array)
        _sb_name_flags!(scope, array, filled)
    end
    held
end
# A statement can read a name that one below it gives. What such names hold is known
# before the statements are followed in their order.
function _sb_name_ahead!(scope::_SBCellScope, cell)
    statements = _sb_statement_list(cell)
    ahead = _sb_names_ahead(statements)
    for _ in ahead
        trial = _SBCellScope(scope.mod, copy(scope.integer_params), scope.data, scope.captures, scope.plate,
            scope.outputs, scope.vectors, Set{Symbol}(), copy(scope.masks), copy(scope.flags), scope.single)
        foreach(statement -> _sb_follow_flags!(trial, statement), statements)
        new = [name for name in ahead if get(trial.flags, name, nothing) !== get(scope.flags, name, nothing)]
        isempty(new) && break
        foreach(name -> _sb_name_flags!(scope, name, get(trial.flags, name, nothing)), new)
    end
    scope
end
_sb_statement_list(cell::_BRMInlineBody) = _sb_statement_list(_brm_inline_expr(cell).args[2])
_sb_statement_list(@nospecialize(cell)) = Any[cell]
_sb_statement_list(cell::Expr) = cell.head === :block ?
    reduce(vcat, map(_sb_statement_list, filter(x -> !(x isa LineNumberNode), cell.args)); init=Any[]) : Any[cell]
function _sb_names_ahead(statements)
    given(x) = (isxcall(x, :~) ? x.args[2] : Meta.isexpr(x, :(=), 2) ? x.args[1] : nothing)
    names = map(given, statements)
    ahead = Set{Symbol}()
    for (i, statement) in enumerate(statements)
        later = Set{Symbol}(name for name in names[i+1:end] if name isa Symbol && !(name in names[1:i]))
        isempty(later) || union!(ahead, intersect!(later, _brm_cell_value_refs!(Set{Symbol}(), statement)))
    end
    ahead
end
# What a cell's `name ~ component(...)` gives, by the names of its returned fields.
function _sb_drawn_flags(@nospecialize(law), scope)
    component = _brm_component_cell_head(law, scope)
    isnothing(component) && return nothing
    call = _brm_component_cell_ir(component, law, scope.mod, scope.captures, scope.outputs, scope.flags)
    instance = _brm_component_instance(component, call)
    fields = _brm_component_fields(component)
    isnothing(fields) && return _sb_flags(instance, component.result)
    _sb_record_flags(keys(fields), Any[_sb_flags(instance, result) for result in fields])
end
# Inside a generator its own names hide what the cell reads from outside.
function _sb_generator_scope(scope::_SBCellScope, x::Expr)
    items = reduce(vcat, (_sb_item_names(spec, scope) for spec in x.args[2:end]); init=Pair{Symbol,Any}[])
    hidden = Set{Symbol}(first.(items))
    inner = _SBCellScope(scope.mod, setdiff(scope.integer_params, hidden), scope.data, scope.captures,
        scope.plate, setdiff(scope.outputs, hidden), setdiff(scope.vectors, hidden), scope.written,
        copy(scope.masks), copy(scope.flags), scope.single)
    foreach(((name, held),) -> _sb_name_flags!(inner, name, held), items)
    inner
end
# The cell gives `name` a value. It stores a true/false vector as numbers.
function _sb_name_flags!(scope::_SBCellScope, name::Symbol, @nospecialize(flags))
    _sb_is_mask(flags) ? push!(scope.masks, name) : delete!(scope.masks, name)
    isnothing(flags) ? delete!(scope.flags, name) : (scope.flags[name] = flags)
    scope
end
