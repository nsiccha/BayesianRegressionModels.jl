# ---- arithmetic on `@plate` cells at model scope -------------------------------
#
# At model scope a `@plate` output holds one value per cell (decision
# `09e0gc5`), and model code means what Julia makes of it (decision `0qvzfus`).
# So a dotted call on an output whose cells are vectors applies to the cells:
# `pred .* x` scales cell `i` by `x[i]`, and `pred .+ x` adds a number to a
# vector, which Julia does not define. The entries of all cells in sequence are
# `reduce(vcat, pred)`.
#
# RKBRMI holds an output under its name as the entries end to end, SBBRMI as a
# matrix with one column per cell or as a ragged value. An entrywise call on
# that storage is Julia's call on the cells for some operands (`2 .* pred`) and
# another number for others (`pred .* x`, `pred ./ x`), and `sum(q)` or `q[1]`
# of a value computed from it read entries where Julia reads cells.
#
# The pass of `julia_values.jl` therefore
#
# - asks Julia about an entrywise call once per kind of cell, and refuses what
#   Julia does not define (`_brm_julia_cell_call`);
# - while a backend is built, respells such a call as the broadcast over the
#   cells (`_brm_over_cells`) where a reader takes cells, or where the entries
#   end to end are not Julia's (`_brm_mark_cells`). A call that needs neither
#   stays the node it was, so its program and the fits stored of it stay valid.
#
# Lengths alone decide nothing: a cell with one entry is a vector. The
# deprecated `kernel(...) do` keeps its own reading.

# The head of a broadcast over cells, which prints as the call it stands for.
# `scalars`: the shape of the cells is not known, and the call on Stan's stored
# value is Julia's only for a number in each cell (`brm_plate_scalars`).
# `numbers`: the call reads whole cells and gives one number for each (`p .< q`),
# so its value is a vector and holds no cells.
# `per_cell`: the position of the operand that has one number for each cell of the
# other, which Stan repeats over the entries of the cell, or 0.
# `column`: RKPPL lowers this call as `broadcast(f, x, y)`, which reads whole
# values, and not in its dotted spelling: an operand is no output and has an array
# for each cell, as a data column may, or `f` is `ifelse` and its condition the
# name of a comparison of cells.
# `matrices`: the position of an operand whose cells are matrices, or 0. Stan
# stores those as entries with sizes, and the call acts on the entries.
struct _BRMCellHead
    name::Symbol
    scalars::Bool
    numbers::Bool
    per_cell::Int
    column::Bool
    matrices::Int
end
_brm_over_cells(@nospecialize(f), args...; scalars::Bool=false, numbers::Bool=false,
        per_cell::Int=0, column::Bool=false, matrices::Int=0) =
    ExprColumn(_BRMBroadcastCall(f,
        _BRMCellHead(nameof(f), scalars, numbers, per_cell, column, matrices)), args...)
_brm_is_cell_call(@nospecialize(_f)) = false
_brm_is_cell_call(f::_BRMBroadcastCall) = f.head isa _BRMCellHead
_brm_gives_cells(@nospecialize(f)) = _brm_is_cell_call(f) && !f.head.numbers

# The operator or math function a node applies per entry, or `nothing`.
_brm_entrywise_callable(@nospecialize(f)) =
    f === (*) || _brm_is_elementwise_builtin(f) ? f : nothing
_brm_entrywise_callable(::Union{typeof(_brm_dotted_product),typeof(_brm_julia_product)}) = *
# `Base.exp.(v)` is the same call under another name.
_brm_entrywise_callable(f::_BRMBroadcastCall) = _brm_entrywise_callable(f.f)

# The outputs of a model's `@plate for` cells, with the inputs a component is
# given by cell, and which assignments hold a value per cell because they are
# computed from one. `returned` is the probe that tells whether a component's
# call returned arrays in cells, which its declaration does not say. It is
# `nothing` where such values are not followed: RK holds them as a list of cells.
struct _BRMCellSources
    outputs::Set{Symbol}
    held::Dict{Symbol,Bool}
    returned::Union{Nothing,_BRMShapeProbe}
end
function _brm_cell_sources(entries, returned::Union{Nothing,_BRMShapeProbe}=nothing)
    outputs = Set{Symbol}()
    calls = false
    for (key, op) in entries
        calls |= !isnothing(returned) && op isa NamedColumn && _brm_is_component_call(parent(op))
        _brm_cell_inputs!(outputs, op isa NamedColumn && parent(op) isa ExprColumn ? parent(op) : op)
        op isa NamedColumn && _brm_is_plate_declaration(parent(op)) || continue
        body = first(getargs(last(getargs(parent(op)))))
        body.follows_julia || continue
        written = _brm_inline_outputs(body)
        isempty(written) || push!(outputs, key)
        union!(outputs, written)
    end
    isempty(outputs) && !calls ? nothing :
        _BRMCellSources(outputs, Dict{Symbol,Bool}(), returned)
end
_brm_is_component_call(@nospecialize(_x)) = false
function _brm_is_component_call(x::ExprColumn{typeof(~)})
    rhs = last(getargs(x))
    rhs isa ExprColumn && getf(rhs) isa BRMComponent
end
_brm_returns_cells(@nospecialize(x), sources::_BRMCellSources) = !isnothing(sources.returned) &&
    _brm_has_array_cells(_brm_quiet_cell_value(x, sources.returned))

# A component's body names an input where it reads it, and declares it nowhere.
_brm_cell_inputs!(outputs, @nospecialize(_x)) = outputs
_brm_cell_inputs!(outputs, x::NamedColumn) =
    (isnothing(_brm_input_cells(x)) || push!(outputs, name(x)); outputs)
function _brm_cell_inputs!(outputs, @nospecialize(x::Tuple))
    _brm_foreach_item((@nospecialize(value)) -> _brm_cell_inputs!(outputs, value), x)
    outputs
end
function _brm_cell_inputs!(outputs, @nospecialize(x::AbstractArray))
    x isa AbstractArray{<:Number} && return outputs
    for value in x
        _brm_cell_inputs!(outputs, value)
    end
    outputs
end
function _brm_cell_inputs!(outputs, @nospecialize(x::ExprColumn))
    _brm_foreach_child((@nospecialize(child)) -> _brm_cell_inputs!(outputs, child), x)
    outputs
end

# Whether `x` is written so that it holds one value per cell of an output: the
# output, a name for one, a selection of its cells, or an entrywise call on one.
_brm_holds_cells(@nospecialize(_x), _sources) = false
function _brm_holds_cells(x::NamedColumn, sources::_BRMCellSources)
    key = name(x)
    key in sources.outputs && return true
    backing = parent(x)
    haskey(sources.held, key) && return sources.held[key]
    _brm_is_component_call(backing) &&
        return sources.held[key] = _brm_returns_cells(x, sources)
    backing isa ExprColumn{typeof(assign)} || return false
    # A name that reads itself holds nothing yet.
    sources.held[key] = false
    sources.held[key] = _brm_holds_cells(last(getargs(backing)), sources)
end
function _brm_holds_cells(@nospecialize(x::ExprColumn), sources::_BRMCellSources)
    isempty(getkwargs(x)) || return false
    getf(x) === getproperty && return !isnothing(sources.returned) &&
        !isnothing(_brm_component_field_read(x)) && _brm_returns_cells(x, sources)
    args = _brm_operands(getargs(x))
    getf(x) === getindex && return length(args) == 2 && !_brm_is_one_index(args[2]) &&
        _brm_holds_cells(first(args), sources) && !_brm_reads_result_by_type(args, sources)
    !isnothing(sources.returned) && _brm_calls_each(x, (cumsum, vec)) &&
        return _brm_holds_cells(only(args), sources)
    isnothing(_brm_entrywise_callable(getf(x))) && return false
    any(arg -> _brm_holds_cells(arg, sources), args)
end

# `w[f(j)]` of the matrices `w` that a component returned, at an index that BRM does not know.
# Stan has one type for a matrix of `w` and another for a list of them, and reads what this
# gives by its type, so it is no list of cells for BRM.
_brm_reads_result_by_type(args, sources::_BRMCellSources) = !isnothing(sources.returned) &&
    _brm_index_is_unsure(args[2]) && _sb_gives_returned(first(args)) &&
    _brm_has_matrix_cells(_brm_quiet_cell_value(first(args), sources.returned))

# An index of one cell, `pred[2]`, `pred[end]`, or `pred[k]` with a number `k` from the data,
# which can be an entry or a field there, `pred[k[1]]`.
_brm_is_one_index(@nospecialize(x)) = x isa Integer
function _brm_is_one_index(x::NamedColumn)
    backing = parent(x)
    backing isa ExprColumn{typeof(assign)} ? _brm_is_one_index(last(getargs(backing))) :
        backing isa _BRMComponentInput ? backing.single || _brm_is_one_index(backing.value) :
        _brm_data_value(x) isa Integer
end
# What these give is one number, of whatever list, and of single numbers.
const _BRM_ONE_NUMBER = (length, count, argmax, argmin, findfirst, findlast, searchsortedfirst,
    searchsortedlast, sum, maximum, minimum)
const _BRM_ONE_OF_NUMBERS = (min, max, clamp, div, fld, cld, mod, rem, mod1, fld1)
function _brm_is_one_index(@nospecialize(x::ExprColumn))
    f, args = getf(x), _brm_operands(getargs(x))
    value = _brm_computed_data_value(x)
    isnothing(value) || return value isa Integer
    _brm_is_one_of(f, _BRM_ONE_NUMBER) && return isempty(getkwargs(x))
    f === size && return length(args) == 2
    f === constant && return _brm_is_one_index(first(args))
    # An entry of a list of positions.
    f === getindex && return _brm_lists_positions(first(args)) && all(_brm_is_one_index, args[2:end])
    (!isnothing(_brm_entrywise_callable(f)) || _brm_is_one_of(f, _BRM_ONE_OF_NUMBERS)) &&
        all(_brm_is_one_index, args)
end
# A list whose entries are single positions: data, or what these functions give.
const _BRM_POSITION_LISTS = (findall, eachindex, Base.Colon(), sortperm)
const _BRM_KEPT_LISTS = (reverse, sort, unique, collect, constant)
_brm_lists_positions(@nospecialize(x)) = x isa AbstractArray{<:Integer}
function _brm_lists_positions(x::NamedColumn)
    backing = parent(x)
    backing isa ExprColumn{typeof(assign)} ? _brm_lists_positions(last(getargs(backing))) :
        backing isa _BRMComponentInput ? _brm_lists_positions(backing.value) :
        _brm_data_value(x) isa AbstractArray{<:Integer}
end
function _brm_lists_positions(@nospecialize(x::ExprColumn))
    value = _brm_computed_data_value(x)
    isnothing(value) || return value isa AbstractArray{<:Integer}
    f, args = getf(x), _brm_operands(getargs(x))
    _brm_is_one_of(f, _BRM_POSITION_LISTS) ||
        (_brm_is_one_of(f, _BRM_KEPT_LISTS) || f === getindex && _brm_is_index_list(args[2])) &&
            _brm_lists_positions(first(args)) ||
        _brm_is_one_of(f, (filter,)) && _brm_lists_positions(last(args)) ||
        _brm_is_one_of(f, (Base.vect, vcat)) &&
            all(arg -> _brm_is_one_index(arg) || _brm_lists_positions(arg), args)
end
# An index that is certainly a list of positions. One that is neither, as what a function
# that only Stan has gives, or an index that a cell passes to a component, can be either.
_brm_is_index_list(@nospecialize(x)) = x isa Union{AbstractVector,Colon}
function _brm_is_index_list(x::NamedColumn)
    backing = parent(x)
    backing isa ExprColumn{typeof(assign)} ? _brm_is_index_list(last(getargs(backing))) :
        backing isa _BRMComponentInput ? _brm_is_index_list(backing.value) :
        _brm_data_value(x) isa AbstractArray
end
function _brm_is_index_list(@nospecialize(x::ExprColumn))
    value = _brm_computed_data_value(x)
    isnothing(value) || return value isa AbstractArray
    f, args = getf(x), _brm_operands(getargs(x))
    _brm_is_one_of(f, (Base.vect, vcat)) || _brm_lists_positions(x) ||
        f === getindex && any(_brm_is_index_list, args[2:end]) ||
        !isnothing(_brm_entrywise_callable(f)) && any(_brm_is_index_list, args)
end
_brm_index_is_unsure(@nospecialize(x)) = !_brm_is_one_index(x) && !_brm_is_index_list(x)
# Matrix cells read at an index that can be one number or a list. Stan stores one matrix
# like a list of vectors, and a read such as `sum(pred[k])` tells them apart by type. A
# name for the selection, or a value made from it, does not. Where BRM does not know what
# the cells hold either, the emitted read takes no single matrix (`brm_unsure_cells`).
_brm_may_be_one_matrix(@nospecialize(_x), _m) = false
function _brm_may_be_one_matrix(x::NamedColumn, m)
    backing = parent(x)
    backing isa ExprColumn{typeof(assign)} && _brm_may_be_one_matrix(last(getargs(backing)), m)
end
function _brm_may_be_one_matrix(x::ExprColumn{typeof(getindex)}, m)
    args = _brm_operands(getargs(x))
    length(args) == 2 && _brm_index_is_unsure(args[2]) &&
        _brm_holds_cells(first(args), m.sources) && !_brm_reads_result_by_type(args, m.sources) &&
        _brm_has_matrix_cells(_brm_cell_value(first(args), m))
end
function _brm_check_one_matrix(@nospecialize(x), @nospecialize(operands), m)
    m.stan || return nothing
    for operand in operands
        _brm_may_be_one_matrix(operand, m) && _brm_unsupported_cells("SBBRMI", x,
            "BRM cannot tell whether `$(_brm_cells_written(operand))` is one matrix or a list of " *
            "cells, because it does not know the index",
            "Write this value in the cell of a `@plate`, or select with an index that the data " *
            "give. `length`, `sum` and `mean` can read the selection where it is written")
    end
end
# `nothing` also where Julia cannot compute it: a function can be Stan's alone.
_brm_computed_data_value(@nospecialize(x)) = try
    _brm_index_value(x)
catch err
    err isa InterruptException && rethrow()
    nothing
end

# The value through the names of the model and the inputs of a component.
_brm_index_value(@nospecialize(x)) = _brm_data_value(x)
_brm_index_value(@nospecialize(x::ExprColumn)) = _brm_data_value(_brm_index_value, x)
function _brm_index_value(x::NamedColumn)
    backing = parent(x)
    backing isa ExprColumn{typeof(assign)} ? _brm_index_value(last(getargs(backing))) :
        backing isa _BRMComponentInput ? _brm_index_value(backing.value) : _brm_data_value(x)
end

# `f.(x)` of one of the functions `among`.
_brm_calls_each(@nospecialize(x::ExprColumn), among) = getf(x) isa _BRMBroadcastCall &&
    _brm_is_one_of(getf(x).f, among) && length(getargs(x)) == 1 && isempty(getkwargs(x))

# A value with an array in some cell. Any cell counts, since the first may be
# empty or the only one with entries.
_brm_has_array_cells(@nospecialize(_x)) = false
_brm_has_array_cells(::AbstractArray{<:Number}) = false
_brm_has_array_cells(x::AbstractArray) = any(cell -> cell isa AbstractArray, x)
_brm_has_matrix_cells(@nospecialize(x)) =
    _brm_has_array_cells(x) && any(cell -> cell isa AbstractMatrix, x)

# What Julia makes of the dotted `f.(values...)` over cells: `:entrywise` when
# its method on every cell is the entrywise one, `:whole` when it is a
# whole-array one for some cell (`M ^ 2`), and the exception, with the operands
# of the cell, for a call it does not define. Each kind of cell is asked about
# once. An error that concerns the placeholder values (a domain, a singular
# matrix) says nothing about the call (`_brm_julia_meaning`).
function _brm_cell_meaning(@nospecialize(f), values::Vector{Any})
    operands = Any[value isa _BRMShapeOnly ? _brm_julia_stand_in(value, nothing) : value
        for value in values]
    # The operands of every call, computed where they are asked for: 256 cells
    # against 256 numbers in a row are 65536 calls of one kind.
    calls = try
        Broadcast.instantiate(Broadcast.broadcasted(tuple, operands...))
    catch err
        err isa DimensionMismatch || rethrow()
        return err, nothing
    end
    numbered = Dict{Any,Int}()
    kinds = map(operand -> _brm_cell_kinds(operand, numbered), operands)
    whole = false
    for index in _brm_first_of_each_kind(
            Broadcast.instantiate(Broadcast.broadcasted(tuple, kinds...)), Val(length(kinds)))
        entry = calls[index]
        meaning = _brm_julia_meaning(f, Any[entry...], (;))
        meaning isa Exception && return meaning, entry
        whole |= meaning === :whole
    end
    (whole ? :whole : :entrywise), nothing
end
# The kind of each cell of an operand, as a number: Julia decides a call by the
# types and the sizes. Numbers of one type are one kind, which needs no list.
_brm_cell_kinds(@nospecialize(x), numbered) = _brm_kind_number(x, numbered)
_brm_cell_kinds(x::Union{AbstractArray,Tuple}, numbered) =
    map(cell -> _brm_kind_number(cell, numbered), x)
_brm_cell_kinds(x::AbstractArray{T}, numbered) where {T<:Number} = isconcretetype(T) ?
    Broadcast.broadcasted(Returns(get!(numbered, T, length(numbered) + 1)), x) :
    map(cell -> _brm_kind_number(cell, numbered), x)
_brm_kind_number(@nospecialize(cell), numbered) = get!(numbered,
    cell isa AbstractArray ? (typeof(cell), size(cell)) : typeof(cell), length(numbered) + 1)
function _brm_first_of_each_kind(kinds, ::Val{N}) where {N}
    seen = Set{NTuple{N,Int}}()
    first_indices = Any[]
    for index in eachindex(kinds)
        kind = kinds[index]
        kind in seen && continue
        push!(seen, kind)
        push!(first_indices, index)
    end
    first_indices
end

# An entrywise call on plate cells, checked as Julia reads it. `nothing` leaves
# it to the reading of any other call: no cell holds an array, or the call is
# written without a dot and Julia defines it.
function _brm_julia_cell_call(@nospecialize(x::ExprColumn), state::_BRMJuliaValues,
        @nospecialize(written::ExprColumn))
    isnothing(state.cells) && return nothing
    f = _brm_entrywise_callable(getf(x))
    (isnothing(f) || !_brm_holds_cells(x, state.cells)) && return nothing
    args = _brm_operands(getargs(x))
    values = Any[]
    for arg in args
        push!(values, _brm_julia_operand(arg, state))
    end
    if any(ismissing, values)
        state.pending = true
        return nothing
    end
    any(isnothing, values) && return nothing
    any(_brm_has_array_cells, values) || return nothing
    dotted = _brm_is_dotted(x) || getf(x) isa Union{typeof(_brm_dotted_product),_BRMBroadcastCall}
    problem, operands = dotted ? _brm_cell_meaning(f, values) :
        (_brm_julia_meaning(f, values, (;)), nothing)
    problem isa Exception || return dotted ? x : nothing
    text = _brm_cell_call_detail(args, values, f, written, dotted, problem, operands)
    issue = _BRMSyntaxIssue(:refused, state.key,
        _brm_julia_statement_text(state.key, state.statement),
        sprint(_show_bare, written), "", text)
    issue in state.issues || push!(state.issues, issue)
    x
end

# Why Julia does not define the call, and the spellings that say which axis is
# meant. Both are changes to the model, so no replacement is proposed.
function _brm_cell_call_detail(args, values, @nospecialize(f), written::ExprColumn,
        dotted::Bool, problem, operands)
    held = Any[arg for (arg, value) in zip(args, values) if _brm_has_array_cells(value)]
    names = unique!(String["`" * sprint(_show_bare, arg) * "`" for arg in held])
    says = join(names, " and ") * (length(names) == 1 ? " holds" : " hold") *
        " one array per `@plate` cell, and Julia does not define "
    asked = !dotted ? "`$(_brm_julia_name(f))` for $(_brm_cell_operands_text(values))" :
        isnothing(operands) ? "`$(sprint(_show_bare, written))` for " *
            _brm_cell_operands_text(values) :
        "`$(_brm_julia_name(f))` for one cell's operands, $(_brm_julia_operands_text(operands))"
    # The same call on the entries: every operand with cells laid end to end.
    entries = Any[_brm_has_array_cells(value) ? ExprColumn(reduce, vcat, arg) : arg
        for (arg, value) in zip(getargs(written), values)]
    spelled = sprint(_show_bare, _brm_spelled_column(f, Tuple(entries), (;), _BRM_DOTTED))
    says * asked * " ($(_brm_julia_error_text(problem)))" *
        ". For the entries of the cells in sequence, write `$spelled`; for arithmetic " *
        "within each cell, write it in the cell"
end
function _brm_cell_operands_text(values)
    text(value) = _brm_has_array_cells(value) ?
        "$(length(value)) $(length(value) == 1 ? "cell" : "cells")" : _brm_julia_value_text(value)
    join(map(text, values), " and ")
end

# ---- reading cells while a backend is built -------------------------------------

# The state of `_brm_mark_cells`. `named` holds the assignments respelled as
# their cells.
struct _BRMCellMarks
    sources::_BRMCellSources
    probe::_BRMShapeProbe
    entries::Vector{Any}
    # The probe of the model with a row in each empty column (`_BRMFirstRows`),
    # made when a value that is read holds no cell.
    first_rows::Base.RefValue{Union{Nothing,_BRMShapeProbe}}
    values::_BRMDeclarationTable{Any}
    # Stan reads every stored shape through a helper of its own, also for
    # `reduce(vcat, q)`; an RK value is its entries already.
    stan::Bool
    declarations::Dict{Symbol,NamedColumn}
    kinds::Dict{Symbol,Symbol}
    named::Set{Symbol}
    inline::Base.RefValue{Bool}
    rebuilt::_BRMRebuiltDeclarations
end

# A replay may leave a plate without cells, whose values then say nothing about
# what a cell holds. The program must still be the fit's, so the kind of the
# cells comes from the model's own columns, each empty one given a first row of
# its element type.
struct _BRMFirstRows <: _BRMRebindPass
    rebuilt::_BRMRebuiltDeclarations
end
_brm_first_entry(::Type) = nothing
_brm_first_entry(::Type{T}) where {T<:Integer} = one(T)
_brm_first_entry(::Type{T}) where {T<:AbstractFloat} = T(_BRM_PROBE_PLACEHOLDER)
_brm_first_entry(::Type{T}) where {T<:AbstractString} = ""
_brm_first_entry(::Type{V}) where {T,N,V<:AbstractArray{T,N}} =
    (entry = _brm_first_entry(T); isnothing(entry) ? nothing : fill(entry, ntuple(_ -> 1, N)))
function _brm_rebind_value(x::NamedColumn, pass::_BRMFirstRows)
    payload = parent(x)
    payload isa DataColumn || return _brm_rebuild_declaration(x, pass, pass.rebuilt)
    column = parent(payload)
    column isa AbstractVector && isempty(column) || return x
    entry = _brm_first_entry(eltype(column))
    isnothing(entry) ? x : NamedColumn(name(x), DataColumn([entry]))
end
function _brm_first_rows_probe(m)
    isnothing(m.first_rows[]) || return m.first_rows[]
    pass = _BRMFirstRows(_BRMRebuiltDeclarations())
    m.first_rows[] = _brm_model_shape_probe(
        Any[key => _brm_rebind_value(op, pass) for (key, op) in m.entries])
end

function _brm_quiet_cell_value(@nospecialize(x), probe::_BRMShapeProbe)
    value = try
        _brm_probe_value(x, probe)
    catch err
        err isa InterruptException && rethrow()
        nothing
    end
    ismissing(value) ? nothing : value
end
# The value of `x` at the placeholders, asked for only where a reader needs to
# know what the cells of `x` hold, and once for a name.
_brm_cell_value(x::NamedColumn, m::_BRMCellMarks) = get!(() -> _brm_find_cell_value(x, m), m.values, x)
_brm_cell_value(@nospecialize(x), m::_BRMCellMarks) = _brm_find_cell_value(x, m)
function _brm_find_cell_value(@nospecialize(x), m::_BRMCellMarks)
    value = _brm_quiet_cell_value(x, m.probe)
    if value isa AbstractArray && isempty(value)
        # A read holds its own columns, so it is probed with their first rows too.
        first_row = _brm_quiet_cell_value(_brm_rebind_value(x,
            _BRMFirstRows(_BRMRebuiltDeclarations())), _brm_first_rows_probe(m))
        isnothing(first_row) || (value = first_row)
    end
    value
end
# `:cells` when `x` holds an array in some cell, `:unknown` when the probe
# cannot tell, `:numbers` otherwise.
function _brm_cell_kind(@nospecialize(x), m::_BRMCellMarks)
    _brm_holds_cells(x, m.sources) || return :numbers
    value = _brm_cell_value(x, m)
    isnothing(value) ? :unknown : _brm_has_array_cells(value) ? :cells : :numbers
end
_brm_cell_kind(x::NamedColumn, m::_BRMCellMarks) = get!(m.kinds, name(x)) do
    _brm_holds_cells(x, m.sources) || return :numbers
    value = _brm_cell_value(x, m)
    isnothing(value) ? :unknown : _brm_has_array_cells(value) ? :cells : :numbers
end

# Whether the call on the entries end to end holds the entries of Julia's call
# on the cells. A name's entries are Julia's once it is respelled itself.
_brm_entries_agree(@nospecialize(x), m::_BRMCellMarks) = true
function _brm_entries_agree(@nospecialize(x::ExprColumn), m::_BRMCellMarks)
    f = _brm_entrywise_callable(getf(x))
    isnothing(f) && return false
    args = _brm_operands(getargs(x))
    values = Any[_brm_cell_value(arg, m) for arg in args]
    held = Bool[_brm_holds_cells(arg, m.sources) for arg in args]
    all(i -> held[i] ? _brm_entries_agree(args[i], m) : values[i] isa Number, eachindex(args)) ||
        return false
    if any(isnothing, values)
        # Scaling by a number acts on entries whatever the cells hold.
        return count(held) == 1 && (f === (*) || f === (-) && length(args) == 1 ||
            f === (/) && length(args) == 2 && held[1])
    end
    # Broadcasting repeats a single cell over several, and `pred .* level` a number
    # over the vector of its cell, which entries do not.
    _brm_cells_align(Any[values[i] for i in eachindex(args) if held[i]]) || return false
    first(_brm_cell_meaning(f, values)) === :entrywise
end
# Whether values with cells have as many cells, and cell by cell the same size. A
# number is no vector of one entry.
_brm_cells_align(values::Vector{Any}) = allequal(length(value) for value in values) &&
    all(i -> allequal(_brm_cell_size(value, i) for value in values), 1:length(first(values)))
_brm_cell_size(@nospecialize(_value), _i) = ()
_brm_cell_size(::AbstractArray{<:Number}, _i) = ()
_brm_cell_size(value::AbstractArray, i) =
    (cell = value[i]; cell isa AbstractArray ? size(cell) : ())

# Whether an entrywise call reads whole cells and gives a number for each:
# `p .< q` orders the arrays of two cells and `p .== q` compares them, where the
# same call on the entries end to end compares entry by entry.
_brm_reduces_cells(@nospecialize(_x), _m) = false
_brm_reduces_cells(@nospecialize(x::ExprColumn), m::_BRMCellMarks) =
    !isnothing(_brm_entrywise_callable(getf(x))) && _brm_holds_cells(x, m.sources) &&
    _brm_cell_kind(x, m) === :numbers &&
    any(arg -> _brm_has_array_cells(_brm_cell_value(arg, m)), _brm_operands(getargs(x)))

# `ifelse.(pick, a, b)` after `pick = p .< q`, a comparison of whole cells.
_brm_chooses_by_cells(@nospecialize(x::ExprColumn), m::_BRMCellMarks) =
    getf(x) isa _BRMBroadcastCall && getf(x).f === ifelse && length(getargs(x)) == 3 &&
    isempty(getkwargs(x)) && _brm_names_comparison(first(getargs(x)), m)
_brm_names_comparison(@nospecialize(_x), _m) = false
function _brm_names_comparison(x::NamedColumn, m::_BRMCellMarks)
    declared = get(m.declarations, name(x), nothing)
    !isnothing(declared) && _brm_reduces_cells(last(getargs(parent(declared))), m)
end

# The operands a call reads as cells, by position (keywords follow the
# arguments): the collection an index selects from, and every argument of a
# function of whole values. An entrywise call, a law and a formula term read
# entries.
function _brm_reads_cells(@nospecialize(x::ExprColumn), m::_BRMCellMarks)
    f = getf(x)
    isnothing(_brm_entrywise_callable(f)) ||
        return _brm_reduces_cells(x, m) ? collect(eachindex(getargs(x))) : Int[]
    (f === assign || f === (~) || f === kernel || f === constant || _brm_is_term_head(f) ||
        _brm_prior_expression(x)) && return Int[]
    args = _brm_operands(getargs(x))
    f === getindex && return [1]
    reads = collect(1:(length(args) + length(getkwargs(x))))
    # The entries in sequence are what RKBRMI stores.
    !m.stan && f === reduce && length(args) == 2 && isempty(getkwargs(x)) &&
        _brm_is_vcat(first(args)) && _brm_entries_agree(last(args), m) &&
        _brm_entries_in_order(last(args), m) && return Int[]
    reads
end
# RKBRMI stores the entries of each cell by column. Laid end to end these are
# `reduce(vcat, pred)` of numbers and vectors, but not of matrices.
function _brm_entries_in_order(@nospecialize(x), m::_BRMCellMarks)
    value = _brm_cell_value(x, m)
    value isa AbstractArray && all(cell -> !(cell isa AbstractArray) || ndims(cell) == 1, value)
end
# A law's argument is read by entry, and one that holds cells is refused. Where
# the shape of the cells is not known, only the cells say whether arithmetic on
# them is what Julia defines, so that is what it reads.
_brm_law_reads_cells(@nospecialize(_x), _m) = false
_brm_law_reads_cells(@nospecialize(x::ExprColumn), m::_BRMCellMarks) =
    !isnothing(_brm_entrywise_callable(getf(x))) && _brm_cell_kind(x, m) === :unknown &&
    !_brm_entries_agree(x, m)
_brm_is_vcat(@nospecialize(f)) = f === vcat
_brm_is_vcat(x::NamedColumn) = parent(x) isa MissingColumn && name(x) === :vcat

_brm_cell_children(@nospecialize(x::ExprColumn)) =
    Any[_brm_operands(getargs(x))..., _brm_operands(getkwargs(x))...]

# A reader takes the cells of `x`: every assignment `x` reads them from is
# respelled.
_brm_need_cells!(m::_BRMCellMarks, @nospecialize(_x)) = m
function _brm_need_cells!(m::_BRMCellMarks, x::NamedColumn)
    key = name(x)
    declared = get(m.declarations, key, nothing)
    (key in m.sources.outputs || key in m.named || isnothing(declared) ||
        _brm_cell_kind(x, m) === :numbers) && return m
    value = last(getargs(parent(declared)))
    # A selection of cells is a list of cells in Julia and in RK already.
    value isa ExprColumn && getf(value) === getindex && !m.stan && return m
    push!(m.named, key)
    _brm_need_cells!(m, value)
end
function _brm_need_cells!(m::_BRMCellMarks, @nospecialize(x::ExprColumn))
    _brm_holds_cells(x, m.sources) || return m
    foreach(arg -> _brm_need_cells!(m, arg), _brm_operands(getargs(x)))
    m
end

# The calls inside a formula that read a whole value. A component's arguments
# are model values.
_brm_is_whole_read(@nospecialize(f)) = f isa BRMComponent ||
    f === getindex || f === reduce || f in _brm_whole_reductions()

# Follow one statement's reads. `formula`: its operators are formula operators,
# and only a whole-value call inside it (`offset(sum(q))`) reads cells.
_brm_mark_reads!(m::_BRMCellMarks, @nospecialize(_x), _formula::Bool) = m
_brm_mark_reads!(m::_BRMCellMarks, @nospecialize(x::Union{Tuple,AbstractArray}), formula::Bool) =
    (x isa AbstractArray{<:Number} ||
        foreach(value -> _brm_mark_reads!(m, value, formula), x isa Tuple ? _brm_operands(x) : x); m)
# A cell or a closure reads a captured name by cell, `q[i]`.
function _brm_mark_reads!(m::_BRMCellMarks, x::_BRMInlineBody, ::Bool)
    _brm_mark_cell!(m, x)
    _brm_mark_names!(m, x)
end
# A cell that reads a whole output takes its cells: RKBRMI's source names them
# (`_brm_whole_cells`), and SBBRMI has its own reads for some functions.
function _brm_mark_cell!(m::_BRMCellMarks, body::_BRMInlineBody)
    read = _brm_read_second_names(body, m)
    m.stan && _brm_stan_check_body(read, m)
    m.inline[] |= _brm_whole_cells(read, m) !== body
    m
end
# `B[i]` of a matrix in `@plate for i in …`: Julia counts its entries by column,
# and a backend would give the cell a row.
function _brm_check_matrix_slices(entries, sources, probe::_BRMShapeProbe)
    for (_, op) in entries
        op isa NamedColumn && _brm_is_plate_declaration(parent(op)) || continue
        _brm_check_matrix_slices(last(getargs(parent(op))), sources, probe)
    end
end
function _brm_check_matrix_slices(@nospecialize(x::ExprColumn), sources, probe::_BRMShapeProbe)
    body, inputs = first(getargs(x)), Base.tail(getargs(x))
    body isa _BRMInlineBody && !isnothing(body.plate) && isnothing(body.plate.header) || return nothing
    own_axis = _brm_kernel_first_axis(body, inputs)
    for (j, input) in enumerate(inputs)
        input isa NamedColumn && !(own_axis && j == 1) || continue
        !isnothing(sources) && _brm_holds_cells(input, sources) && continue
        _brm_quiet_cell_value(input, probe) isa AbstractMatrix || continue
        key, i = name(input), body.plate.index
        throw(ArgumentError("@brm: `$key[$i]` in `@plate for $i in $(_brm_cell_text(body.plate.range))` " *
            "is one number of the matrix `$key`, which Julia counts by column, and BRM does not " *
            "read a cell's input that way. Name the axis: `$key[$i, 1]` for a number or " *
            "`$key[$i, :]` for a row"))
    end
end
function _brm_mark_names!(m::_BRMCellMarks, @nospecialize(x))
    for key in _brm_operation_references!(Set{Symbol}(), x)
        declared = get(m.declarations, key, nothing)
        isnothing(declared) || _brm_need_cells!(m, declared)
    end
    m
end
function _brm_mark_reads!(m::_BRMCellMarks, @nospecialize(x::ExprColumn), formula::Bool)
    f = getf(x)
    f === constant && return m
    if f === kernel
        foreach(arg -> arg isa _BRMInlineBody && _brm_mark_cell!(m, arg), getargs(x))
        return _brm_mark_names!(m, x)
    end
    children = _brm_cell_children(x)
    # A formula's own calls act on rows; only its reductions read a whole value.
    formula && !_brm_is_whole_read(f) &&
        return (foreach(child -> _brm_mark_reads!(m, child, true), children); m)
    if m.stan
        _brm_stan_check_dotted(x, children, m)
        _brm_stan_check_whole(x, m)
    end
    m.inline[] |= _brm_reduces_cells(x, m) || _brm_stan_computes_each(x, m)
    if f isa BRMComponent
        _brm_mark_names!(m, x)
        m.inline[] |= !isempty(_brm_component_cells(x, m).names)
        m.stan && _brm_stan_check_defaults(x, m)
    end
    for i in _brm_reads_cells(x, m)
        _brm_cell_kind(children[i], m) === :numbers && continue
        m.inline[] |= children[i] isa ExprColumn
        _brm_need_cells!(m, children[i])
    end
    if _brm_prior_expression(x)
        for child in children
            _brm_law_reads_cells(child, m) || continue
            m.inline[] = true
            _brm_need_cells!(m, child)
        end
    end
    foreach(child -> _brm_mark_reads!(m, child, formula), children)
    m
end

# The finished model `entries` with every value a reader takes by cell
# respelled as the broadcast over its cells. `entries` itself when none is.
# `returned`: the values a component returns, which its caller reads by cell.
function _brm_mark_cells(entries, sources::_BRMCellSources, probe::_BRMShapeProbe, stan::Bool,
        returned=())
    declarations = Dict{Symbol,NamedColumn}()
    for (key, op) in entries
        op isa NamedColumn && parent(op) isa ExprColumn{typeof(assign)} && (declarations[key] = op)
    end
    m = _BRMCellMarks(sources, probe, collect(Any, entries), Ref{Union{Nothing,_BRMShapeProbe}}(nothing),
        _BRMDeclarationTable{Any}(), stan, declarations, Dict{Symbol,Symbol}(), Set{Symbol}(),
        Ref(false), _BRMRebuiltDeclarations())
    for (key, op) in entries
        op isa NamedColumn && parent(op) isa ExprColumn || continue
        rhs = last(getargs(parent(op)))
        if parent(op) isa ExprColumn{typeof(assign)}
            _brm_check_one_matrix(rhs, (rhs,), m)
            _brm_mark_reads!(m, rhs, false)
            rhs isa ExprColumn && getf(rhs) !== getindex && _brm_cell_kind(op, m) !== :numbers &&
                !_brm_entries_agree(rhs, m) && _brm_need_cells!(m, op)
        elseif parent(op) isa ExprColumn{typeof(~)}
            _brm_mark_reads!(m, rhs, !_brm_julia_is_law(rhs))
        end
    end
    foreach(key -> haskey(declarations, key) && _brm_need_cells!(m, declarations[key]), returned)
    isempty(m.named) && !m.inline[] && return entries
    Any[key => _brm_rebind_value(op, m) for (key, op) in entries]
end

_brm_rebind_value(x::AbstractArray{<:Number}, ::_BRMCellMarks) = x
function _brm_rebind_value(x::NamedColumn, m::_BRMCellMarks)
    payload = parent(x)
    payload isa ExprColumn || return x
    payload isa ExprColumn{typeof(assign)} && name(x) in m.named ||
        return _brm_rebuild_declaration(x, m, m.rebuilt)
    get!(m.rebuilt, x) do
        lhs, rhs = getargs(payload, 2)
        value = _brm_as_cells(_brm_rebind_value(rhs, m), m; named=true)
        NamedColumn(name(x), ExprColumn(assign, lhs, value; getkwargs(payload)...))
    end
end
_brm_rebind_value(x::ExprColumn{typeof(constant)}, ::_BRMCellMarks) = x
function _brm_rebind_value(x::ExprColumn{typeof(assign)}, m::_BRMCellMarks)
    lhs, rhs = getargs(x, 2)
    ExprColumn(assign, lhs, _brm_rebind_value(rhs, m); getkwargs(x)...)
end
function _brm_rebind_value(x::ExprColumn{typeof(~)}, m::_BRMCellMarks)
    lhs, rhs = getargs(x, 2)
    ExprColumn(~, lhs, _brm_julia_is_law(rhs) ? _brm_rebind_value(rhs, m) :
        _brm_rebind_value(rhs, _BRMCellNames(m)); getkwargs(x)...)
end
_brm_rebind_value(body::_BRMInlineBody, m::_BRMCellMarks) =
    _brm_whole_cells(_brm_read_second_names(body, m), m)
# In a cell, `c = pred` is a second name for a whole output. Stan's functions of the stored
# value count the entries of its cells, and StanBlocks has no name for a view that counts the
# cells, so SBBRMI's cell reads `pred` itself and the second name goes. RKBRMI takes a name
# that is read by index, `c[j]`, and the programs of saved fits have it. It has no value for
# one that is read whole, `length(c)`.
function _brm_read_second_names(body::_BRMInlineBody, m::_BRMCellMarks)
    held = Set{Symbol}(key for (key, op) in
        _brm_captured_columns(_brm_operation_references!(Set{Symbol}(), body), m)
        if _brm_cell_kind(op, m) !== :numbers)
    isempty(held) && return body
    read(x) = isnothing(x) ? nothing : _brm_read_second_names(x, held, body.outputs, m.stan)
    expression, julia = read(body.expression), read(body.julia)
    expression === body.expression && julia === body.julia && return body
    _BRMInlineBody(expression, body.scope, body.source, body.outputs, body.plate,
        body.follows_julia, julia)
end
function _brm_read_second_names(cell::Expr, held, outputs, stan)
    statements = Meta.isexpr(cell, :->, 2) ? cell.args[2] : cell
    given = _brm_given_by_statements!(Symbol[], statements)
    named = Dict{Symbol,Any}()
    names = _brm_second_names!(Pair{Symbol,Symbol}[], statements)
    alone = filter(pair -> count(==(first(pair)), given) == 1, names)
    for (name, value) in names
        # A second name can have a second name.
        whole = get(named, value, value)
        whole in held && !(whole in given) && !(name in outputs) || continue
        once = count(==(name), given) == 1
        once || !stan || throw(ArgumentError("SBBRMI: a cell gives the name " *
            "`$name` more than once, and one of them is the whole output `$whole`. The Stan code " *
            "BRM writes would take the numbers of all its cells. Use a name of its own, or read " *
            "`$whole` itself"))
        # A generator stops in StanBlocks, and RKBRMI reads the name there.
        once && (stan || _brm_reads_whole(statements, name, alone)) &&
            !_brm_reads_where_hidden(cell, name, whole) || continue
        named[name] = whole
    end
    isempty(named) || (cell = _brm_substitute_free(_brm_drop_names(cell, named), named))
    # A choice can be between second names.
    stan ? _brm_read_chosen_cells(cell, held, outputs) : cell
end
# Each name that a statement or a loop of the cell gives, as often as it does. The names of
# a generator, a function and a tuple's fields are their own.
_brm_given_by_statements!(given, @nospecialize(_x)) = given
function _brm_given_by_statements!(given, x::Expr)
    x.head in (:generator, :->, :quote) && return given
    target = Meta.isexpr(x, :(=), 2) ? x.args[1] : isxcall(x, :~) ? x.args[2] : nothing
    isnothing(target) || append!(given, _brm_bound_symbols!(Set{Symbol}(),
        Meta.isexpr(target, :ref) ? target.args[1] : target))
    for arg in x.args
        field = x.head in (:tuple, :parameters) && Meta.isexpr(arg, :(=), 2)
        _brm_given_by_statements!(given, field ? last(arg.args) : arg)
    end
    given
end
# Whether the cell reads `name` other than by an index, `name[j]`, also under one of `names`.
function _brm_reads_whole(statements, name, names=())
    own = Set{Symbol}((name,))
    foreach(((other, value),) -> value in own && push!(own, other), names)
    marked = Dict{Symbol,Any}(other => :brm_second_name for other in own)
    _brm_holds_marker(_brm_substitute_free(_brm_drop_names(statements, marked), marked))
end
_brm_holds_marker(@nospecialize(x)) = x === :brm_second_name
_brm_holds_marker(x::Expr) = any(_brm_holds_marker,
    Meta.isexpr(x, :ref, 2) && x.args[1] === :brm_second_name ? x.args[2:end] : x.args)
# Whether `x` reads `name` where a generator or a function has its own `whole`.
_brm_reads_where_hidden(@nospecialize(x), name, _whole, hidden=false) = hidden && x === name
function _brm_reads_where_hidden(x::Expr, name, whole, hidden=false)
    gives(pattern) = whole in _brm_bound_symbols!(Set{Symbol}(), pattern)
    reads(part, inner) = _brm_reads_where_hidden(part, name, whole, inner)
    Meta.isexpr(x, :->, 2) && return reads(x.args[2], hidden || gives(x.args[1]))
    if Meta.isexpr(x, :generator)
        # A later range can read the names of the ones before it.
        specs = mapreduce(spec -> Meta.isexpr(spec, :filter) ?
            Any[spec.args[2:end]..., spec.args[1]] : Any[spec], vcat, x.args[2:end])
        for spec in specs
            if Meta.isexpr(spec, :(=), 2)
                reads(spec.args[2], hidden) && return true
                hidden |= gives(spec.args[1])
            elseif reads(spec, hidden)
                return true
            end
        end
        return reads(x.args[1], hidden)
    end
    any(part -> reads(part, hidden), x.args)
end
# `c = flag[i] ? pred : other` of a cell: `c[j]` is `flag[i] ? pred[j] : other[j]`. Of `c`
# itself Stan would take the numbers of all cells of the chosen output.
function _brm_read_chosen_cells(cell::Expr, held, outputs)
    statements = Meta.isexpr(cell, :->, 2) ? cell.args[2] : cell
    given = _brm_given_by_statements!(Symbol[], statements)
    once(name) = count(==(name), given) == 1
    parameters = Meta.isexpr(cell, :->, 2) ?
        _brm_bound_symbols!(Set{Symbol}(), cell.args[1]) : Set{Symbol}()
    # Whether `read` has one value from where the cell gives `name` to where it reads it.
    keeps(read, name) = !_brm_reads_where_hidden(statements, name, read) && (!(read in given) ||
        once(read) && !(read in held) && !(read in parameters) &&
        findfirst(==(read), given) < findfirst(==(name), given))
    chosen = Dict{Symbol,Any}()
    for (name, value) in _brm_choices!(Pair{Symbol,Expr}[], statements, held)
        conditions = _brm_cell_value_refs!(Set{Symbol}(), value)
        once(name) && !(name in outputs) && !_brm_reads_whole(statements, name) &&
            all(read -> keeps(read, name), conditions) && (chosen[name] = value)
    end
    cell = _brm_index_choices(isempty(chosen) ? cell :
        _brm_substitute_free(_brm_drop_names(cell, chosen), chosen), held)
    _brm_check_chosen_outputs(cell, held)
    cell
end
# What a branch gives, also where it is written as a block.
_brm_branch(@nospecialize(x)) = x
function _brm_branch(x::Expr)
    values = Meta.isexpr(x, :block) ? filter(arg -> !(arg isa LineNumberNode), x.args) : Any[]
    length(values) == 1 ? _brm_branch(only(values)) : x
end
_brm_branches(x::Expr) = map(_brm_branch, x.args[2:end])
_brm_chooses_output(@nospecialize(_x), _held) = false
_brm_chooses_output(x::Expr, held) = x.head in (:if, :elseif) &&
    any(arg -> arg isa Symbol && arg in held || _brm_chooses_output(arg, held), _brm_branches(x))
_brm_choices!(out, @nospecialize(_x), _held) = out
function _brm_choices!(out, x::Expr, held)
    x.head in (:generator, :->, :quote) && return out
    Meta.isexpr(x, :(=), 2) && x.args[1] isa Symbol && _brm_chooses_output(x.args[2], held) &&
        push!(out, x.args[1] => x.args[2])
    foreach(arg -> _brm_choices!(out, arg, held), x.args)
    out
end
_brm_index_choices(@nospecialize(x), _held) = x
function _brm_index_choices(x::Expr, held)
    x.head === :quote && return x
    args = map(arg -> _brm_index_choices(arg, held), x.args)
    Meta.isexpr(x, :ref, 2) && _brm_chooses_output(args[1], held) || return Expr(x.head, args...)
    # StanBlocks reads `elseif` as a statement.
    read(value) = Meta.isexpr(value, (:if, :elseif), 3) ?
        Expr(:if, _brm_branch(value.args[1]), map(read, _brm_branches(value))...) : Expr(:ref, value, args[2])
    read(args[1])
end
_brm_check_chosen_outputs(@nospecialize(_x), _held) = nothing
function _brm_check_chosen_outputs(x::Expr, held)
    x.head === :quote && return nothing
    branches = x.head in (:if, :elseif) ? _brm_branches(x) : Any[]
    chosen = findfirst(arg -> arg isa Symbol && arg in held, branches)
    isnothing(chosen) || throw(ArgumentError("SBBRMI: a cell chooses the whole output " *
        "`$(branches[chosen])` by a condition. BRM writes Stan code for one cell of such a choice, " *
        "`c[j]`, if the cell gives `c` and the names in the condition once. For another read Stan " *
        "would count the entries of cells that hold vectors or matrices. Choose where you read, as in " *
        "`flag[i] ? pred[j] : other[j]` or `flag[i] ? length(pred) : length(other)`"))
    foreach(arg -> _brm_check_chosen_outputs(arg, held), x.args)
end
# The statements `c = pred` of a cell, also inside a block of it. What a loop runs over,
# `c in pred`, is one cell.
_brm_second_names!(out, @nospecialize(_x)) = out
function _brm_second_names!(out, x::Expr)
    x.head in (:generator, :->, :quote) && return out
    Meta.isexpr(x, :block) && for statement in x.args
        Meta.isexpr(statement, :(=), 2) && all(arg -> arg isa Symbol, statement.args) &&
            push!(out, Pair{Symbol,Symbol}(statement.args...))
    end
    foreach(arg -> _brm_second_names!(out, arg), x.head === :for ? x.args[2:end] : x.args)
    out
end
_brm_drop_names(@nospecialize(x), _named) = x
function _brm_drop_names(x::Expr, named)
    kept = x.head === :block ? filter(statement -> !(Meta.isexpr(statement, :(=), 2) &&
        haskey(named, first(statement.args))), x.args) : x.args
    Expr(x.head, map(arg -> _brm_drop_names(arg, named), kept)...)
end
# RKBRMI's cell with each output that it reads whole, such as `length(pred)`,
# as the output's cells. A name alone is the entries end to end there. An indexed
# read `pred[j]` has its cell already, and `reduce(vcat, pred)` is the entries.
# SBBRMI has its own reads (`_sb_cell_value`). On both, a component that the cell
# calls with an output, or with several of its cells, receives them as at model
# scope (`_brm_component_cells`).
struct _BRMCellOutputReads
    marks::_BRMCellMarks
    # The outputs with an array in some cell, or whose cells are not known.
    held::Dict{Symbol,NamedColumn}
    # The matrices that are no outputs, with their placeholder values, where a
    # component's own plate can read one as `M[i]`. RKBRMI runs that read in Julia.
    matrices::Dict{Symbol,Any}
    # Every name the cell reads from outside it. A name of its own hides a column.
    captured::Set{Symbol}
    scope::Module
    read::Base.RefValue{Bool}
end
# The model values that a cell reads by name. Only the last array that a plate fills has
# a declaration of its own.
function _brm_captured_columns(captured, m::_BRMCellMarks)
    declared = Pair{Symbol,NamedColumn}[key => op for (key, op) in m.entries
        if key in captured && op isa NamedColumn]
    others = setdiff(intersect(captured, m.sources.outputs), first.(m.entries))
    append!(declared, [key => NamedColumn(key, MissingColumn()) for key in sort!(collect(others))])
end
function _brm_whole_cells(body::_BRMInlineBody, m::_BRMCellMarks)
    captured = _brm_operation_references!(Set{Symbol}(), body)
    held = Dict{Symbol,NamedColumn}(key => op for (key, op) in _brm_captured_columns(captured, m)
        if _brm_cell_kind(op, m) !== :numbers)
    matrices = Dict{Symbol,Any}()
    if m.stan
        for (key, op) in m.entries
            key in captured && op isa NamedColumn && !_brm_holds_cells(op, m.sources) || continue
            value = _brm_cell_value(op, m)
            value isa AbstractMatrix && (matrices[key] = value)
        end
    end
    isempty(held) && isempty(matrices) && return body
    reads = _BRMCellOutputReads(m, held, matrices, captured, body.scope, Ref(false))
    whole(x) = isnothing(x) ? nothing :
        Expr(:->, x.args[1], _brm_whole_cells(x.args[2], reads))
    expression, julia = whole(body.expression), whole(body.julia)
    reads.read[] || return body
    _BRMInlineBody(expression, body.scope, body.source, body.outputs, body.plate,
        body.follows_julia, julia)
end
# Inside a closure or a generator its own names hide the outputs.
function _brm_without_names(reads::_BRMCellOutputReads, pattern)
    hidden = _brm_bound_symbols!(Set{Symbol}(), pattern)
    any(in(hidden), reads.captured) || return reads
    outside(values) = filter(entry -> !(first(entry) in hidden), values)
    _BRMCellOutputReads(reads.marks, outside(reads.held), outside(reads.matrices),
        setdiff(reads.captured, hidden), reads.scope, reads.read)
end
_brm_whole_cells(@nospecialize(x), ::_BRMCellOutputReads) = x
function _brm_whole_cells(x::Symbol, reads::_BRMCellOutputReads)
    (reads.marks.stan || !haskey(reads.held, x)) && return x
    reads.read[] = true
    Expr(:brm_component_cells, x)
end
function _brm_whole_cells(x::Expr, reads::_BRMCellOutputReads)
    recur(value) = _brm_whole_cells(value, reads)
    x.head in (:quote, :brm_component_cells, :brm_cell_argument, :brm_matrix_argument) && return x
    if Meta.isexpr(x, :ref, 2) && x.args[1] isa Symbol
        return Expr(:ref, x.args[1], recur(x.args[2]))
    elseif Meta.isexpr(x, :.) && !_brm_is_broadcast_call(x)
        return Expr(:., recur(x.args[1]), x.args[2:end]...)
    elseif Meta.isexpr(x, :->, 2)
        return Expr(:->, x.args[1],
            _brm_whole_cells(x.args[2], _brm_without_names(reads, x.args[1])))
    elseif Meta.isexpr(x, :generator)
        return _brm_whole_generator(x, reads)
    elseif Meta.isexpr(x, :call)
        f = _sb_cell_function(_sb_cell_binding(reads.scope, first(x.args)))
        f isa BRMComponent && return _brm_cell_component_call(x, reads)
        f === reduce && length(x.args) == 3 && x.args[3] isa Symbol &&
            _sb_cell_binding(reads.scope, x.args[2]) === vcat &&
            (!haskey(reads.held, x.args[3]) || _brm_entries_in_order(reads.held[x.args[3]], reads.marks)) &&
            return x
        return Expr(:call, first(x.args), map(recur, x.args[2:end])...)
    elseif Meta.isexpr(x, :parameters)
        # `f(x; pred)` is `f(x; pred=pred)`.
        return Expr(:parameters, (_brm_whole_keyword(arg, recur) for arg in x.args)...)
    elseif x.head in (:kw, :(=)) || _brm_is_broadcast_call(x)
        return Expr(x.head, first(x.args), map(recur, x.args[2:end])...)
    elseif Meta.isexpr(x, :macrocall)
        return Expr(:macrocall, x.args[1:2]..., map(recur, x.args[3:end])...)
    end
    Expr(x.head, map(recur, x.args)...)
end
function _brm_whole_keyword(arg, recur)
    arg isa Symbol || return recur(arg)
    value = recur(arg)
    value === arg ? arg : Expr(:kw, arg, value)
end
function _brm_whole_generator(x::Expr, reads::_BRMCellOutputReads)
    inner = Ref(reads)
    function ranges(spec)
        if Meta.isexpr(spec, :(=), 2)
            range = _brm_whole_cells(spec.args[2], reads)
            inner[] = _brm_without_names(inner[], spec.args[1])
            return Expr(:(=), spec.args[1], range)
        elseif Meta.isexpr(spec, :filter)
            bindings = map(ranges, spec.args[2:end])
            return Expr(:filter, _brm_whole_cells(spec.args[1], inner[]), bindings...)
        end
        spec
    end
    specs = map(ranges, x.args[2:end])
    Expr(:generator, _brm_whole_cells(x.args[1], inner[]), specs...)
end

# A component's call in a cell. `Expr(:brm_cell_argument, argument, value)` is an
# argument that holds cells, with its value at the placeholders as `Some`, and
# `:brm_matrix_argument` one that is a matrix (`_brm_component_cell_ir`).
function _brm_cell_component_call(x::Expr, reads::_BRMCellOutputReads)
    function argument(value)
        read = _brm_whole_cells(value, reads)
        cells = _brm_cell_argument_value(value, reads)
        matrix = isnothing(cells) && value isa Symbol ? get(reads.matrices, value, nothing) : nothing
        isnothing(cells) && isnothing(matrix) && return read
        reads.read[] = true
        isnothing(cells) ? Expr(:brm_matrix_argument, read, Some(matrix)) :
            Expr(:brm_cell_argument, read, cells)
    end
    function written(arg)
        Meta.isexpr(arg, :kw, 2) && return Expr(:kw, arg.args[1], argument(arg.args[2]))
        Meta.isexpr(arg, :parameters) || return argument(arg)
        Expr(:parameters, (kw isa Symbol ? _brm_whole_keyword(kw, argument) : written(kw)
            for kw in arg.args)...)
    end
    Expr(:call, first(x.args), map(written, x.args[2:end])...)
end
_brm_cell_argument_value(@nospecialize(_x), ::_BRMCellOutputReads) = nothing
_brm_cell_argument_value(x::Symbol, reads::_BRMCellOutputReads) =
    haskey(reads.held, x) ? Some(_brm_cell_value(reads.held[x], reads.marks)) : nothing
function _brm_cell_argument_value(x::Expr, reads::_BRMCellOutputReads)
    if Meta.isexpr(x, :ref, 2)
        cells = _brm_cell_argument_value(x.args[1], reads)
        isnothing(cells) && return nothing
        index = _brm_cell_selection(x.args[2], reads)
        isnothing(index) && return nothing
        (isnothing(something(cells)) || isnothing(something(index))) && return Some(nothing)
        return Some(try
            something(cells)[something(index)]
        catch err
            err isa InterruptException && rethrow()
            nothing
        end)
    end
    # An entrywise call keeps the shape of the cells.
    f, operands = _brm_is_broadcast_call(x) ? (x.args[1], x.args[2].args) :
        Meta.isexpr(x, :call) ? (first(x.args), x.args[2:end]) : (nothing, ())
    f = f isa Symbol && startswith(string(f), '.') && f !== :.. ? Symbol(string(f)[2:end]) : f
    isnothing(f) || isnothing(_brm_entrywise_callable(
        _sb_cell_function(_sb_cell_binding(reads.scope, f)))) && return nothing
    for operand in operands
        cells = _brm_cell_argument_value(operand, reads)
        isnothing(cells) || return cells
    end
    nothing
end
# An index that selects several cells, as `Some` of its value where that is known.
# `nothing` for one cell.
_brm_cell_selection(@nospecialize(_index), ::_BRMCellOutputReads) = nothing
function _brm_cell_selection(index::Symbol, reads::_BRMCellOutputReads)
    index === :(:) && return Some(Colon())
    index in reads.captured || return nothing
    declared = get(reads.marks.declarations, index, nothing)
    if isnothing(declared)
        i = findfirst(entry -> first(entry) === index, reads.marks.entries)
        isnothing(i) && return nothing
        declared = last(reads.marks.entries[i])
    end
    value = _brm_cell_value(declared, reads.marks)
    value isa AbstractVector ? Some(value) : nothing
end
function _brm_cell_selection(index::Expr, reads::_BRMCellOutputReads)
    (index.head === :vect || _brm_is_broadcast_call(index)) && return Some(nothing)
    Meta.isexpr(index, :call) || return nothing
    f = _sb_cell_function(_sb_cell_binding(reads.scope, first(index.args)))
    ends = index.args[2:end]
    f === Base.Colon() || first(index.args) === :(:) || f in (findall, eachindex) || return nothing
    Some(length(ends) == 2 && all(value -> value isa Integer, ends) ? (ends[1]:ends[2]) : nothing)
end
# A formula keeps its calls. What its reads declare is model code, and so is a
# whole value it reads (`offset(sum(2 .* pred))`).
struct _BRMCellNames
    marks::_BRMCellMarks
end
_brm_rebind_value(x::AbstractArray{<:Number}, ::_BRMCellNames) = x
_brm_rebind_value(x::NamedColumn, names::_BRMCellNames) = _brm_rebind_value(x, names.marks)
_brm_rebind_value(x::_BRMInlineBody, names::_BRMCellNames) = _brm_rebind_value(x, names.marks)
_brm_rebind_value(x::ExprColumn{typeof(constant)}, ::_BRMCellNames) = x
_brm_rebind_value(@nospecialize(x::ExprColumn), names::_BRMCellNames) =
    _brm_is_whole_read(getf(x)) ? _brm_rebind_value(x, names.marks) :
        invoke(_brm_rebind_value, Tuple{ExprColumn,Any}, x, names)
function _brm_rebind_value(@nospecialize(x::ExprColumn), m::_BRMCellMarks)
    reads = _brm_reads_cells(x, m)
    law = _brm_prior_expression(x)
    children = _brm_cell_children(x)
    values = Any[]
    for (i, child) in enumerate(children)
        value = _brm_rebind_value(child, m)
        (i in reads && child isa ExprColumn && _brm_cell_kind(child, m) !== :numbers ||
            law && _brm_law_reads_cells(child, m)) && (value = _brm_as_cells(value, m))
        push!(values, value)
    end
    n = length(getargs(x))
    if _brm_reduces_cells(x, m)
        f = _brm_entrywise_callable(getf(x))
        m.stan && _brm_unsupported_cells("SBBRMI", x, "it reads the whole array of a cell, " *
            "which the Stan code BRM writes does not do on stored cells",
            "RKBRMI evaluates it")
        _brm_rk_check_cells(x, f, m)
        return _brm_over_cells(f, values...; numbers=true, column=_brm_has_array_column(x, m))
    end
    computes_each = _brm_stan_computes_each(x, m)
    computes_each && _brm_check_one_matrix(x, _brm_operands(getargs(x)), m)
    computes_each &&
        return _brm_over_cells(getf(x).f, values...; numbers=!(getf(x).f in (cumsum, vec)))
    !m.stan && _brm_chooses_by_cells(x, m) &&
        return _brm_over_cells(ifelse, values...; numbers=true, column=true)
    respelled = _brm_respelled(x, values[1:n]...;
        NamedTuple{fieldnames(typeof(getkwargs(x)))}((values[n+1:end]...,))...)
    getf(x) isa BRMComponent || return respelled
    cells = _brm_component_cells(x, m)
    isempty(cells.names) ? respelled : _brm_with_component_cells(respelled, cells)
end

# The names a component's arguments read whose cells hold arrays, or whose cells
# are not known, and the inputs that hold a value for each cell, also a number:
# `v .* w` in the body depends on both. A default reads them through the input it
# is written with.
function _brm_component_cells(@nospecialize(x::ExprColumn), m::_BRMCellMarks)
    cells = _BRMCallCells()
    for (input, argument) in zip(getf(x).inputs, _brm_component_arguments(getf(x), x))
        _brm_component_cells!(cells, argument, m)
        _brm_holds_cells(argument, m.sources) || continue
        _brm_check_one_matrix(x, (argument,), m)
        cells.inputs[input] = _brm_cell_value(argument, m)
    end
    cells
end
_brm_component_cells!(cells, @nospecialize(_x), _m) = cells
function _brm_component_cells!(cells, x::NamedColumn, m)
    _brm_cell_kind(x, m) === :numbers && return cells
    push!(cells.names, name(x))
    _brm_entries_in_order(x, m) || push!(cells.matrices, name(x))
    cells
end
_brm_component_cells!(cells, @nospecialize(x::Union{Tuple,AbstractArray}), m) =
    (x isa AbstractArray{<:Number} || foreach(value -> _brm_component_cells!(cells, value, m),
        x isa Tuple ? _brm_operands(x) : x); cells)
_brm_component_cells!(cells, @nospecialize(x::ExprColumn), m) =
    (foreach(child -> _brm_component_cells!(cells, child, m), _brm_cell_children(x)); cells)

# A default stands in the component, so the call cannot respell it for Stan.
function _brm_stan_check_defaults(@nospecialize(x::ExprColumn), m::_BRMCellMarks)
    component = getf(x)
    for (i, argument) in enumerate(_brm_component_arguments(component, x))
        i <= length(getargs(x)) || haskey(getkwargs(x), component.inputs[i]) ||
            _brm_stan_check_default(argument, component.inputs[i], m)
    end
end
_brm_stan_check_default(@nospecialize(_x), _input, _m) = nothing
function _brm_stan_check_default(@nospecialize(x::ExprColumn), input, m)
    f = _brm_entrywise_callable(getf(x))
    # What Stan reads only through a helper of its own needs the call respelled.
    respelled = !isnothing(f) && (_brm_reduces_cells(x, m) || _brm_cell_kind(x, m) !== :numbers &&
        (_brm_stan_check_cells(x, f, m) || _brm_stan_per_cell(x, f, m) != 0))
    if respelled || _brm_stan_computes_each(x, m)
        _brm_unsupported_cells("SBBRMI", x, "it is the default of the component input " *
            "`$input`, which the Stan code BRM writes takes as it is", "Pass `$input` in the call")
    end
    foreach(child -> _brm_stan_check_default(child, input, m), _brm_cell_children(x))
end

# `x` as the broadcast over its cells, with every entrywise call it nests. A
# name for another value is its cells under a second name.
_brm_as_cells(@nospecialize(x), ::_BRMCellMarks; named::Bool=false) = x
function _brm_as_cells(x::NamedColumn, m::_BRMCellMarks; named::Bool=false)
    named || return x
    _brm_check_one_matrix(x, (x,), m)
    _brm_over_cells(identity, x)
end
function _brm_as_cells(@nospecialize(x::ExprColumn), m::_BRMCellMarks; named::Bool=false)
    f = _brm_entrywise_callable(getf(x))
    (isnothing(f) || _brm_is_cell_call(getf(x))) && return x
    _brm_holds_cells(x, m.sources) || return x
    _brm_check_one_matrix(x, _brm_operands(getargs(x)), m)
    scalars = m.stan && _brm_stan_check_cells(x, f, m)
    m.stan || _brm_rk_check_cells(x, f, m)
    args = map(arg -> _brm_as_cells(arg, m), getargs(x))
    _brm_over_cells(f, args...; scalars, per_cell=m.stan ? _brm_stan_per_cell(x, f, m) : 0,
        column=_brm_has_array_column(x, m), matrices=m.stan ? _brm_matrix_operand(x, m) : 0)
end
_brm_matrix_operand(@nospecialize(x::ExprColumn), m::_BRMCellMarks) = something(findfirst(
    arg -> _brm_holds_cells(arg, m.sources) && _brm_has_matrix_cells(_brm_cell_value(arg, m)),
    _brm_operands(getargs(x))), 0)
_brm_has_array_column(@nospecialize(x::ExprColumn), m::_BRMCellMarks) =
    any(arg -> !_brm_holds_cells(arg, m.sources) && _brm_has_array_cells(_brm_cell_value(arg, m)),
        _brm_operands(getargs(x)))

# ---- calls on cells that a backend does not have -----------------------------------
#
# These calls are Julia's, and the other backend may run them. The message says
# so, apart from the refusal of what Julia does not define, and names the
# spelling inside the cell, which both backends have.

_brm_cells_written(@nospecialize(x)) = sprint(_show_bare, x)
_brm_unsupported_cells(backend, @nospecialize(x), reason, instead) = throw(ArgumentError(
    "$backend: `$(_brm_cells_written(x))` applies to each cell of a `@plate` output, as Julia " *
    "defines it, and $reason. $instead"))

# Stan stores the cells as matrix columns or as one ragged value. Numbers scale
# either, one for all cells or one for each cell (`_brm_stan_per_cell`),
# and two such values add, also when one is a data column with a vector for each
# cell. A cell repeated over others, or a whole-array method within a cell, has no
# expression over that storage. Returns whether the call holds only for a number
# in each cell, of a shape that is not known.
function _brm_stan_check_cells(@nospecialize(x::ExprColumn), @nospecialize(f), m::_BRMCellMarks)
    args = _brm_operands(getargs(x))
    values = Any[_brm_cell_value(arg, m) for arg in args]
    any(isnothing, values) && return !_brm_entries_agree(x, m)
    held = Bool[_brm_holds_cells(arg, m.sources) for arg in args]
    per_cell = _brm_stan_per_cell(x, f, m)
    adds(i) = (f === (+) || f === (-)) && _brm_has_array_cells(values[i]) &&
        all(j -> !held[j] || length(values[j]) == length(values[i]), eachindex(args))
    by_cell() = _brm_unsupported_cells("SBBRMI", x, "the Stan code BRM writes has no operation " *
        "between stored cells and a value that differs by cell", _BRM_IN_CELL)
    any(i -> !held[i] && !(values[i] isa Number) && !adds(i) && i != per_cell, eachindex(args)) &&
        by_cell()
    cells = Any[values[i] for i in eachindex(args) if held[i]]
    allequal(length(value) for value in cells) ||
        _brm_unsupported_cells("SBBRMI", x, "the Stan code BRM writes does not repeat " *
            "the cell of one output over the cells of another", _BRM_IN_CELL)
    meaning = _brm_defined_cell_meaning("SBBRMI", x, f, args, values)
    per_cell != 0 || _brm_cells_align(cells) || by_cell()
    meaning === :whole && _brm_unsupported_cells("SBBRMI", x,
        "Julia's `$(_brm_julia_name(f))` acts there on the whole array of a cell, which the " *
        "Stan code BRM writes does not do on stored cells", _BRM_IN_CELL)
    false
end
# The operand of a product or a quotient that has one number for each cell of the
# other, whose cells are arrays: `x` of `pred .* x`. 0 where there is none.
function _brm_stan_per_cell(@nospecialize(x::ExprColumn), @nospecialize(f), m::_BRMCellMarks)
    args = _brm_operands(getargs(x))
    f in (*, /) && length(args) == 2 || return 0
    values = Any[_brm_cell_value(arg, m) for arg in args]
    for (cells, numbers) in ((1, 2), (2, 1))
        values[cells] isa AbstractVector && _brm_has_array_cells(values[cells]) &&
            all(cell -> cell isa AbstractVecOrMat{<:Number}, values[cells]) &&
            values[numbers] isa AbstractVector{<:Number} &&
            length(values[numbers]) == length(values[cells]) || continue
        # Julia divides a vector by a number, and not the other way round.
        return f === (/) && cells == 2 ? 0 : numbers
    end
    0
end
# A component's argument is written in a formula, which the statement check leaves
# alone, so a call on cells that Julia does not define is refused here.
function _brm_defined_cell_meaning(backend, @nospecialize(x), @nospecialize(f), args, values)
    meaning, operands = _brm_cell_meaning(f, values)
    meaning isa Exception && throw(ArgumentError("$backend: `$(_brm_cells_written(x))`: " *
        _brm_cell_call_detail(args, values, f, x, true, meaning, operands)))
    meaning
end
const _BRM_IN_CELL = "Write it in a cell with an index, as in " *
    "`@plate for i in eachindex(x); scaled[i] = pred[i] .* x[i]; end`"

# `sum.(pred)`, `length.(pred)`, `vec.(pred)` and, over vector cells,
# `cumsum.(pred)`, which Stan code of BRM's own computes one cell at a time
# (`brm_plate_totals`), and the functions StanBlocks calls with the entries of each
# cell (`brm_plate_groups`).
const _BRM_STAN_GROUP_CALLS = (mean, std, var, prod, minimum, maximum)
_brm_stan_computes_each(@nospecialize(_x), _m) = false
_brm_stan_computes_each(@nospecialize(x::ExprColumn), m::_BRMCellMarks) =
    _brm_stan_calls_each(x, m) && !_brm_stan_differs(x, m)
function _brm_stan_calls_each(@nospecialize(x::ExprColumn), m::_BRMCellMarks)
    m.stan && !_brm_is_cell_call(getf(x)) && _brm_calls_each(x,
        (sum, length, cumsum, vec, _BRM_STAN_GROUP_CALLS...)) || return false
    value = _brm_cell_value(only(getargs(x)), m)
    _brm_cell_kind(only(getargs(x)), m) === :cells && value isa AbstractVector || return false
    all(cell -> cell isa AbstractVector{<:Number}, value) ||
        getf(x).f !== cumsum && all(cell -> cell isa AbstractMatrix{<:Number}, value)
end
# Whether a cell has too few entries for Stan's function to be Julia's. Of no
# entries, Julia has no maximum and Stan's is -Inf. Of one entry, Julia's `std` is
# NaN and Stan's is 0.
_brm_stan_differs(@nospecialize(x::ExprColumn), m::_BRMCellMarks) =
    any(cell -> length(cell) < _brm_stan_fewest_entries(getf(x).f),
        _brm_cell_value(only(getargs(x)), m))
_brm_stan_fewest_entries(@nospecialize(f)) =
    f === std || f === var ? 2 : f === mean || f === minimum || f === maximum ? 1 : 0
# BRM writes no other function of Julia's for each cell.
function _brm_stan_check_dotted(@nospecialize(x::ExprColumn), children, m::_BRMCellMarks)
    f = getf(x)
    f isa _BRMBroadcastCall && !_brm_is_cell_call(f) && _brm_is_julia_library(f.f) || return nothing
    _brm_check_one_matrix(x, children, m)
    any(child -> _brm_cell_kind(child, m) === :cells, children) || return nothing
    each = _brm_stan_calls_each(x, m)
    each && !_brm_stan_differs(x, m) && return nothing
    called = _brm_julia_name(f.f)
    fewest = _brm_stan_fewest_entries(f.f)
    each && _brm_unsupported_cells("SBBRMI", x, "a cell has fewer than $fewest " *
        "$(fewest == 1 ? "entry" : "entries"), where Stan's value of `$called` is not Julia's",
        "Leave such cells out, as in `$called.(pred[idx])`")
    _brm_unsupported_cells("SBBRMI", x, "BRM writes no Stan code that calls `$called` with " *
        "each cell", "Write it in a cell with an index, as in `@plate for i in eachindex(x); " *
        "total[i] = sum(pred[i]); end`")
end

# `maximum(pred)`: Julia's function takes the cells, and Stan's the numbers of all
# of them. The reads of `sb_plate_outputs.jl` act on the cells.
function _brm_stan_check_whole(@nospecialize(x::ExprColumn), m::_BRMCellMarks)
    f = getf(x)
    _brm_is_julia_library(f) && isnothing(_brm_entrywise_callable(f)) &&
        f !== getproperty && !_brm_stan_reads_cells(x) || return nothing
    _brm_check_one_matrix(x, _brm_operands(getargs(x)), m)
    any(arg -> _brm_cell_kind(arg, m) === :cells, _brm_operands(getargs(x))) || return nothing
    _brm_unsupported_cells("SBBRMI", x, "the Stan code BRM writes would apply " *
        "`$(_brm_julia_name(f))` to the numbers of all cells together",
        "Of one cell, write `$(_brm_julia_name(f))(pred[i])` in a cell with an index. Of all " *
        "numbers together, write `$(_brm_julia_name(f))(reduce(vcat, pred))`")
end
function _brm_stan_reads_cells(@nospecialize(x::ExprColumn))
    f, args = getf(x), _brm_operands(getargs(x))
    isempty(getkwargs(x)) || return false
    f === getindex || length(args) == 1 && (f === sum || f === length || f === mean) ||
        f === reduce && length(args) == 2 && _brm_is_vcat(first(args))
end

# The same in the source of another plate's cell, which reads `pred` by name.
function _brm_stan_check_body(body::_BRMInlineBody, m::_BRMCellMarks)
    captured = _brm_operation_references!(Set{Symbol}(), body)
    held = Set{Symbol}(key for (key, op) in _brm_captured_columns(captured, m)
        if _brm_cell_kind(op, m) === :cells)
    isempty(held) || _brm_stan_check_body(_brm_inline_expr(body).args[2], held, _brm_inline_scope(body))
    nothing
end
_brm_stan_check_body(@nospecialize(_x), _held, _scope) = nothing
function _brm_stan_check_body(x::Expr, held, scope)
    # Inside a generator or a closure its own names hide the outputs.
    hidden = Set{Symbol}()
    Meta.isexpr(x, :->, 2) && _brm_bound_symbols!(hidden, x.args[1])
    if Meta.isexpr(x, :generator)
        for spec in x.args[2:end], part in (Meta.isexpr(spec, :filter) ? spec.args[2:end] : (spec,))
            Meta.isexpr(part, :(=), 2) && _brm_bound_symbols!(hidden, part.args[1])
        end
    end
    inner = isdisjoint(hidden, held) ? held : setdiff(held, hidden)
    for (i, arg) in enumerate(x.args)
        # The first range is read outside.
        _brm_stan_check_body(arg, Meta.isexpr(x, :generator) && i == 2 ? held : inner, scope)
    end
    dotted = _brm_is_broadcast_call(x)
    dotted || Meta.isexpr(x, :call) || return nothing
    head = first(x.args)
    operands = dotted ? x.args[2].args : x.args[2:end]
    i = findfirst(operand -> operand isa Symbol && operand in held, operands)
    i === nothing && return nothing
    f = _sb_cell_function(_sb_cell_binding(scope, head))
    operator = dotted || head isa Symbol && Base.isoperator(head)
    operator || _brm_is_julia_library(f) || return nothing
    !operator && (f === eachindex || length(operands) == 1 && _sb_plate_reduction_of(f) !== nothing ||
        f === reduce && length(operands) == 2 && _sb_cell_binding(scope, first(operands)) === vcat) &&
        return nothing
    name = operands[i]
    throw(ArgumentError("SBBRMI: `$(_brm_cell_text(x))` in a cell takes the cells of `$name`, and " *
        "the Stan code BRM writes would take the numbers of all of them. For one cell, write " *
        "`$name[i]` with an index. For all numbers together, write `reduce(vcat, $name)`"))
end

# RKBRMI runs Julia's own methods, and differentiates those it can.
function _brm_rk_check_cells(@nospecialize(x::ExprColumn), @nospecialize(f), m::_BRMCellMarks)
    args = _brm_operands(getargs(x))
    values = Any[_brm_cell_value(arg, m) for arg in args]
    any(isnothing, values) && return nothing
    meaning = _brm_defined_cell_meaning("RKBRMI", x, f, args, values)
    (f === (*) || _rk_julia_call_differentiates(f, args)) && return nothing
    meaning === :whole && _brm_unsupported_cells("RKBRMI",
        x, "Julia's `$(_brm_julia_name(f))` acts there on the whole array of a cell, which " *
        "RKBRMI cannot differentiate", "For each entry, write the dotted call in the cell")
    nothing
end
