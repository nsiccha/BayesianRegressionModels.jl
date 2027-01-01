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
# above, Julia's inference tells, also for one that the model's author wrote, by the
# `kinds` of its arguments (`_sb_kinds`).
function _sb_call_flags(@nospecialize(f), dotted::Bool, flags, names=(), kinds=nothing)
    f in _SB_FLAG_TESTS && return dotted ? _SBFlagRead : Bool
    all(isnothing, flags) && !_sb_is_authors(f) && return nothing
    !dotted && f in _SB_FLAG_COUNTS && return nothing
    _SBStanResult in flags && return all(T -> isnothing(T) || T === _SBStanResult, flags) ? _SBStanResult : Any
    _sb_is_authors(f) && return _sb_authors_flags(f, dotted, flags, names, kinds)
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
# numbers. Its inferred result tells, for the types that its arguments can have. One that
# only Stan has gives what Stan gives.
_sb_is_authors(@nospecialize(f)) = f isa Function && !_brm_is_julia_library(f) && !(f isa _BRMJuliaCall) &&
    !(nameof(Base.moduleroot(parentmodule(f))) in (:BayesianRegressionModels, :StanBlocks))
# The types of a model's value in Julia where BRM does not know its one type: a number, a
# vector, a matrix, or a list of vectors.
const _SB_KINDS = Any[Float64, Int, Vector{Float64}, Vector{Int}, Matrix{Float64}, Matrix{Int}, Vector{Vector{Float64}}]
const _SB_NUMBER_KINDS = Any[Float64, Int]
# For how many combinations of argument types BRM asks Julia about one call: as an index,
# and for the type of an argument.
const _SB_MOST_TRIALS = 256
const _SB_MOST_ARGUMENT_TRIALS = 16
# The number of combinations, or one more than `most` of them.
_sb_count_trials(kinds, most) = foldl((count, types) -> min(count * length(types), most + 1), kinds; init=1)
# A call that throws, or gives nothing for no entries, tells nothing.
_sb_tells_nothing(@nospecialize(T)) = T <: Union{Nothing,AbstractArray{Union{}}}
# `flags` and `kinds` have the arguments, and after them the keywords, `names`.
function _sb_authors_flags(@nospecialize(f), dotted, flags, names=(), kinds=nothing)
    isempty(methods(f)) && return all(isnothing, flags) ? nothing : _SBStanResult
    dotted && any(T -> T === Any || !isnothing(T) && !(T <: Union{Bool,AbstractArray{Bool}}), flags) && return Any
    n = length(flags) - length(names)
    result(types) = isempty(names) ? Base.promote_op(f, types...) :
        Base.promote_op(Core.kwcall, NamedTuple{Tuple(names),Tuple{types[n+1:end]...}}, typeof(f), types[1:n]...)
    tried = map(enumerate(flags)) do (i, T)
        known = isnothing(kinds) ? _SB_KINDS : kinds[i]
        known = length(known) == 1 || isnothing(T) ? copy(known) : Any[T]
        dotted ? unique(Any[_sb_entry_kind(K) for K in known]) : known
    end
    open = Any[length(types) == 1 ? only(types) : Any for types in tried]
    # The methods that the call can reach. Stan also takes whole numbers for real ones,
    # where Julia can have no method.
    reached = methods(f, Tuple{open[1:n]...})
    isempty(reached) && return isnothing(kinds) ? Any : _sb_authors_flags(f, dotted, flags, names)
    held = _sb_type_flags(result(open))
    if held === Any
        # Inference needs the types of the arguments that are still open. One method can give
        # true/false values for some of them and positions for others, so each argument takes
        # each of its types beside each of the others'.
        for method in reached, i in 1:n
            length(tried[i]) == 1 || _sb_add_declared_kind!(tried[i], method, i)
        end
        _sb_count_trials(tried, _SB_MOST_TRIALS) <= _SB_MOST_TRIALS || return Any
        found = Set{Any}()
        for types in Iterators.product(tried...)
            T = result(types)
            _sb_tells_nothing(T) || push!(found, _sb_type_flags(T))
        end
        held = length(found) == 1 ? only(found) :
            Vector{Bool} in found && all(T -> _sb_holds_flags(T) && T <: Union{Bool,AbstractArray{Bool}}, found) ?
            _SBFlagRead : Any
    end
    # Dotted, an array for each entry is a list of them.
    dotted && !isnothing(held) ? (held === Bool ? _SBFlagRead : Any) : held
end
# What a dotted call gives its function of an argument.
_sb_entry_kind(@nospecialize(T)) = T <: Union{AbstractArray,Ref,Tuple} ? eltype(T) : T
# The type that `method` declares for its argument `i`, such as a text, where none of
# `types` is one. An argument without true/false values is none of a true/false type.
function _sb_add_declared_kind!(types, method, i)
    signature = Base.unwrap_unionall(method.sig).parameters[2:end]
    T = Base.rewrap_unionall(Base.unwrapva(signature[min(i, end)]), method.sig)
    any(K -> K <: T, types) || T <: Union{Bool,AbstractArray{Bool}} || push!(types, T)
    types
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

# ---- Comparisons
# Stan compares single numbers only. StanBlocks runs a dotted call entry by entry where an
# operand is a list, whether of whole numbers or not, and once for two numbers.
const _SB_COMPARISONS = (==, !=, <, <=, >, >=)
_sb_dotted_comparison(f, a, b) = Expr(:., f, Expr(:tuple, a, b))

# ---- `&`, `|`, `xor` and `!`
# Stan has none of them for the numbers 0 and 1 that it holds for true/false values. A
# product, a maximum, `!=` and `== 0` give the same. Julia combines other whole numbers
# bit by bit, which Stan cannot do.
const _SB_FLAG_LOGIC = (&, |, xor, !)
const _SB_FLAG_ARITHMETIC = IdDict{Any,Any}((&) => *, (|) => max, xor => !=, (!) => ==)
function _sb_check_logic(@nospecialize(f), flags, text)
    all(T -> T === Bool || T === _SBFlagRead || T isa Type && T <: AbstractArray{Bool}, flags) ||
        throw(ArgumentError("SBBRMI: `$(text())` combines values that BRM does not know to be " *
            "true/false. Stan has no `$(nameof(f))` for numbers. Use true/false data or " *
            "comparisons, such as `x .> 0`" * (f === (&) ? ", or write `.*` for numbers 0 and 1" :
            f === (|) ? ", or write `max.` for numbers 0 and 1" : "")))
end
# The operands that the arithmetic takes, two at a time.
_sb_logic_operands(@nospecialize(f), operands) = f === (!) ? Any[only(operands), 0] : operands
# A model-level call as that arithmetic, or `nothing` for another function.
function _sb_flag_arithmetic(x::ExprColumn)
    dotted = getf(x) isa _BRMBroadcastCall || _brm_is_dotted(x)
    f = getf(x) isa _BRMBroadcastCall ? getf(x).f : _sb_cell_function(getf(x))
    f in _SB_FLAG_LOGIC || return nothing
    operands = getargs(x)
    _sb_check_logic(f, map(_sb_flags, operands), () -> _sb_index_text(x))
    g = _SB_FLAG_ARITHMETIC[f]
    foldl((a, b) -> dotted ? _brm_dotted_call(nameof(g), g, a, b) : ExprColumn(g, a, b),
        _sb_logic_operands(f, operands))
end
# The same for a call in a cell, `f(operands...)` or, `dotted`, `f.(operands...)`.
function _sb_flag_arithmetic(@nospecialize(x), @nospecialize(f), dotted::Bool, operands, scope)
    _sb_check_logic(f, Any[_sb_flags(a, scope) for a in operands], () -> _sb_index_text(x))
    g = _SB_FLAG_ARITHMETIC[f]
    foldl(_sb_logic_operands(f, operands)) do a, b
        !dotted ? Expr(:call, nameof(g), a, b) : g === max ? Expr(:., :max, Expr(:tuple, a, b)) :
            Expr(:call, Symbol('.', nameof(g)), a, b)
    end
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
    # The types that each definition can have (`_sb_kinds`).
    kinds::_BRMDeclarationTable{Any}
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
        isnothing(outer) ? _BRMDeclarationTable{Any}() : outer.blocks,
        isnothing(outer) ? _BRMDeclarationTable{Any}() : outer.kinds, declarations, writers))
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
    _sb_is_authors(f) || return _sb_call_flags(f, dotted, map(_sb_flags, args))
    given = Any[args..., values(getkwargs(x))...]
    _sb_call_flags(f, dotted, map(_sb_flags, given), keys(getkwargs(x)), map(_sb_kinds, given))
end
_sb_index_reads(@nospecialize(_x)) = nothing
_sb_index_reads(::Integer) = :one
_sb_index_reads(::Union{Colon,AbstractVector}) = :many
_sb_index_reads(x::NamedColumn) = parent(x) isa DataColumn ?
    (parent(parent(x)) isa AbstractArray ? :many : :one) : nothing
_sb_index_reads(@nospecialize(x::ExprColumn)) = getf(x) === Base.Colon() || getf(x) === findall ? :many : nothing

# The types that a value can have in Julia: its one type for data and for a number, text or
# function that the model writes out, and `_SB_KINDS` where BRM cannot tell. `Any` alone
# stands for a value of another sort, such as a tuple: only what Julia infers for every
# type counts then.
_sb_kinds(@nospecialize(x)) = Any[x isa Union{Number,AbstractString,AbstractChar,Symbol,Function,Type,
    AbstractArray{<:Union{Number,AbstractString,Symbol}}} ? typeof(x) : Any]
_sb_kinds(x::QuoteNode) = _sb_kinds(x.value)
# A response that new data leaves out has a type of BRM's own.
_sb_data_kinds(@nospecialize(x)) = Any[x isa AbstractVector && parentmodule(typeof(x)) === @__MODULE__() ?
    Vector{eltype(x)} : typeof(x)]
_sb_kinds(@nospecialize(_x::AbstractColumn)) = _SB_KINDS
function _sb_kinds(x::NamedColumn)
    names = _sb_flag_names()
    held() = _sb_source_kinds(parent(x), x)
    isnothing(names) ? held() : get!(held, names.kinds, x)
end
_sb_source_kinds(@nospecialize(_x), column) =
    _brm_quiet_operand_shape(column) === () ? _SB_NUMBER_KINDS : _SB_KINDS
_sb_source_kinds(x::DataColumn, _column) = _sb_data_kinds(parent(x))
# A component that a cell calls has the names of the cell.
_sb_source_kinds(x::_BRMComponentInput, column) = !isnothing(x.kinds) ? x.kinds :
    x.value isa AbstractColumn ? _sb_kinds(x.value) : _SB_KINDS
function _sb_source_kinds(x::ExprColumn{typeof(assign)}, column)
    kinds = _sb_kinds(last(getargs(x)))
    kinds === _SB_KINDS ? invoke(_sb_source_kinds, Tuple{Any,Any}, x, column) : kinds
end
function _sb_source_kinds(x::ExprColumn{typeof(~)}, column)
    target, law = getargs(x, 2)
    target isa NamedColumn && parent(target) isa DataColumn && return _sb_kinds(target)
    law isa ExprColumn && getf(law) isa BRMComponent && length(_brm_component_results(getf(law))) > 1 && return Any[Any]
    invoke(_sb_source_kinds, Tuple{Any,Any}, x, column)
end
function _sb_kinds(@nospecialize(x::ExprColumn))
    f, args = getf(x), getargs(x)
    isempty(getkwargs(x)) || return _SB_KINDS
    f === getproperty && return _sb_field_kinds(_sb_kinds(first(args)), last(args))
    dotted = f isa _BRMBroadcastCall || _brm_is_dotted(x)
    _sb_call_kinds(f isa _BRMBroadcastCall ? f.f : _sb_cell_function(f), dotted, () -> map(_sb_kinds, args))
end
_sb_field_kinds(kinds, field::QuoteNode) = _sb_field_kinds(kinds, field.value)
_sb_field_kinds(kinds, @nospecialize(field)) = length(kinds) == 1 && only(kinds) <: NamedTuple &&
    isconcretetype(only(kinds)) && hasfield(only(kinds), field) ? Any[fieldtype(only(kinds), field)] : _SB_KINDS
# Julia's inference tells the types of a call from those of its arguments.
function _sb_call_kinds(@nospecialize(f), dotted, arguments)
    f === Ref || f isa Function && (_brm_is_julia_library(f) || _sb_is_authors(f)) || return _SB_KINDS
    kinds = arguments()
    f === Ref && length(kinds) == 1 && return Any[Ref{K} for K in only(kinds)]
    _sb_count_trials(kinds, _SB_MOST_ARGUMENT_TRIALS) <= _SB_MOST_ARGUMENT_TRIALS || return _SB_KINDS
    results = unique(Any[dotted ? Base.promote_op(broadcast, typeof(f), types...) : Base.promote_op(f, types...)
        for types in Iterators.product(kinds...)])
    filter!(!_sb_tells_nothing, results)
    !isempty(results) && all(isconcretetype, results) ? results : _SB_KINDS
end
# One cell's part of a plate's input: a row of a matrix.
_sb_part_kinds(kinds) = kinds === _SB_KINDS ? kinds : unique(Any[_sb_part_kind(T) for T in kinds])
_sb_part_kind(@nospecialize(T)) = T <: AbstractMatrix ? Vector{eltype(T)} : T <: AbstractArray ? eltype(T) : T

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
    kinds(values) = Any[_sb_kinds(value, scope) for value in values]
    keywords = reduce(vcat, (Meta.isexpr(arg, :parameters) ? arg.args : Any[arg] for arg in filter(is_keywords, args)); init=Any[])
    # `f(xs...)`: BRM does not know the arguments.
    any(arg -> Meta.isexpr(arg, :...), given) && return Any
    all(arg -> arg isa Symbol || Meta.isexpr(arg, :kw, 2), keywords) || return Any
    named(arg) = arg isa Symbol ? arg => arg : arg.args[1] => arg.args[2]
    pairs = map(named, keywords)
    values = Any[given; last.(pairs)]
    _sb_call_flags(f, dotted, flags(values), Tuple(first.(pairs)), kinds(values))
end
# The types that a value of the cell can have. `scope.kinds` has those of the names that
# the cell gives or takes by cell, and the others are the model's.
_sb_kinds(@nospecialize(x), _scope) = _sb_kinds(x)
function _sb_kinds(x::Symbol, scope::_SBCellScope)
    x in (:(:), :Colon) && return Any[Colon]
    kinds = haskey(scope.kinds, x) ? scope.kinds[x] : _sb_name_kinds(x, scope.data)
    kinds === _SB_KINDS && get(scope.single, x, false) ? _SB_NUMBER_KINDS : kinds
end
function _sb_kinds(x::Expr, scope::_SBCellScope)
    each(values) = () -> Any[_sb_kinds(value === :end ? 1 : value, scope) for value in values]
    x.head === :brm_plate_index && return Any[Int]
    x.head === :tuple && return Any[Any]
    x.head === :ref && return _sb_call_kinds(getindex, false, each(x.args))
    x.head === :. && length(x.args) == 2 && x.args[2] isa QuoteNode &&
        return _sb_field_kinds(_sb_kinds(x.args[1], scope), x.args[2])
    _brm_is_broadcast_call(x) &&
        return _sb_call_kinds(_sb_flags_function(first(x.args), scope), true, each(x.args[2].args))
    x.head === :call && !any(arg -> Meta.isexpr(arg, (:parameters, :kw, :...)), x.args) || return _SB_KINDS
    head = first(x.args)
    dotted = head isa Symbol && startswith(string(head), '.') && !startswith(string(head), "..")
    f = _sb_flags_function(dotted ? Symbol(string(head)[2:end]) : head, scope)
    written = _brmd_written_read(f, x.args[2:end]...)
    isnothing(written) ? _sb_call_kinds(f, dotted, each(x.args[2:end])) : _sb_kinds(written, scope)
end
# What a component that a cell calls reads of it, where the component can ask.
_sb_argument_kinds(component, call, scope) = !_sb_makes_flags(component) ? Dict{Symbol,Any}() :
    Dict{Symbol,Any}(name => _sb_kinds(name, scope) for name in _brm_cell_value_refs!(Set{Symbol}(), call))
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
    flags, captures, kinds = Dict{Symbol,Any}(), Dict{Symbol,Any}(), Dict{Symbol,Any}()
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
        kinds[param] = _sb_part_kinds(_sb_kinds(input))
        input isa NamedColumn && parent(input) isa DataColumn &&
            parent(parent(input)) isa AbstractVector{<:Integer} && push!(integers, param)
    end
    _SBCellScope(_brm_inline_scope(body), integers, Dict{Symbol,Any}(), captures, :flags, Set{Symbol}(),
        vectors, Set{Symbol}(), Set{Symbol}(), flags, Dict{Symbol,Bool}(), kinds, Set{Symbol}())
end
# Goes through the statements and gives what the last one holds.
_sb_follow_flags!(scope, @nospecialize(x)) = _sb_flags(x, scope)
function _sb_follow_flags!(scope, x::Expr)
    if x.head === :for
        _sb_name_items!(scope, x.args[1], scope)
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
    if !(drawn || Meta.isexpr(x, :(=), 2))
        # The names that a branch gives are not followed.
        foreach(name -> scope.kinds[name] = _SB_KINDS, _sb_given_names(x))
        return _sb_flags(x, scope)
    end
    target, value = drawn ? x.args[2:3] : x.args
    # A response keeps what its data hold.
    drawn && isnothing(_brm_component_cell_head(value, scope)) && return _sb_flags(target, scope)
    held = drawn ? _sb_drawn_flags(value, scope) : _sb_flags(value, scope)
    if target isa Symbol
        _sb_name_flags!(scope, target, held, drawn ? _SB_KINDS : _sb_kinds(value, scope))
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
    foreach(name -> scope.kinds[name] = _SB_KINDS, ahead)
    for _ in ahead
        trial = _SBCellScope(scope.mod, copy(scope.integer_params), scope.data, scope.captures, scope.plate,
            scope.outputs, scope.vectors, Set{Symbol}(), copy(scope.masks), copy(scope.flags), scope.single,
            copy(scope.kinds), scope.returned)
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
    call = _brm_component_cell_ir(component, law, scope.mod, scope.captures, scope.outputs, scope.flags,
        _sb_argument_kinds(component, law, scope))
    instance = _brm_component_instance(component, call)
    fields = _brm_component_fields(component)
    isnothing(fields) && return _sb_flags(instance, component.result)
    _sb_record_flags(keys(fields), Any[_sb_flags(instance, result) for result in fields])
end
# Inside a generator its own names hide what the cell reads from outside.
function _sb_generator_scope(scope::_SBCellScope, x::Expr)
    hidden = Set{Symbol}(name for spec in x.args[2:end] for (name, _) in _sb_item_names(spec, scope))
    inner = _SBCellScope(scope.mod, setdiff(scope.integer_params, hidden), scope.data, scope.captures,
        scope.plate, setdiff(scope.outputs, hidden), setdiff(scope.vectors, hidden), scope.written,
        copy(scope.masks), copy(scope.flags), scope.single, copy(scope.kinds), scope.returned)
    foreach(spec -> _sb_name_items!(inner, spec, scope), x.args[2:end])
    inner
end
# The names that a loop or generator over `spec` gives, in `inner`.
function _sb_name_items!(inner, @nospecialize(spec), scope)
    items = _sb_item_names(spec, scope)
    over = Meta.isexpr(spec, :(=), 2) && spec.args[1] isa Symbol ? _sb_kinds(spec.args[2], scope) : _SB_KINDS
    kinds = over === _SB_KINDS ? over : unique(Any[eltype(T) for T in over])
    foreach(((name, held),) -> _sb_name_flags!(inner, name, held, kinds), items)
    inner
end
# The cell gives `name` a value. It stores a true/false vector as numbers. A name that gets
# values of several types can have any.
function _sb_name_flags!(scope::_SBCellScope, name::Symbol, @nospecialize(flags), kinds=_SB_KINDS)
    scope.kinds[name] = get(scope.kinds, name, kinds) == kinds ? kinds : _SB_KINDS
    _sb_is_mask(flags) ? push!(scope.masks, name) : delete!(scope.masks, name)
    isnothing(flags) ? delete!(scope.flags, name) : (scope.flags[name] = flags)
    scope
end
