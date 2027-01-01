
# One Julia method handles both member shapes, so RK's `Vector{Any}` collection
# does not dispatch by the run-time member type in every parent cell.
@inline function brm_subject_value(x, i::Integer)::Float64
    x isa AbstractVector && return Float64(x[length(x) == 1 ? 1 : i])
    return Float64(x)
end

_sb_julia_stan_call(::typeof(_brm_concat_members), args) = Expr(:call, brm_concat_members, args...)

# A plate output: a cell's collected one, or one of its other indexed outputs
# the model reads (`_brm_kernel_output_reads`; its Stan name is set afterwards).
# So is a value computed from one by cell (`cell_values.jl`): StanBlocks keeps the
# stored shape when it scales or adds such values. A component's input is one when
# its call passes the cells.
_sb_plate_output(x, data) = _sb_kernel_producer(x) !== nothing || _sb_computes_cells(x) ||
    !isnothing(_brm_input_cells(x)) ||
    x isa NamedColumn && parent(x) isa MissingColumn &&
    name(x) in get(data, _SB_KERNEL_OUTPUT_READS_KEY, ()) || _sb_names_selection(x, data)
# `s` after `s = out[idx]`: a list of cells again, unless the index is known to be one.
_sb_names_selection(@nospecialize(x), data) =
    (selected = _sb_selected_of(x); !isnothing(selected) && _sb_plate_output(selected, data))
_sb_selected_of(@nospecialize(_x)) = nothing
function _sb_selected_of(x::NamedColumn)
    backing = parent(x)
    backing isa ExprColumn{typeof(assign)} || return nothing
    value = last(getargs(backing))
    value isa ExprColumn{typeof(getindex)} || return nothing
    args = getargs(value)
    length(args) == 2 && !_brm_is_one_index(args[2]) ? first(args) : nothing
end

_sb_computes_cells(@nospecialize(_x)) = false
_sb_computes_cells(@nospecialize(x::ExprColumn)) = _brm_gives_cells(getf(x))
function _sb_computes_cells(x::NamedColumn)
    backing = parent(x)
    backing isa ExprColumn{typeof(assign)} && _sb_computes_cells(last(getargs(backing)))
end

# The Stan call for a model-scope read of a plate output, or `nothing` when
# `x` is not one: `out[i]`, `reduce(vcat, out)`, and `sum`, `length` and `mean` of
# `out` or `out[idx]`, which act on the cells. `lower` writes an operand: a prior's
# arguments have their own (`_sb_prior_arg`).
_sb_plate_output_read(x::ExprColumn, data, lower=arg -> _sb_scalar_expr(arg, data)) =
    _sb_plate_output_read(getf(x), x, data, lower)
function _sb_plate_output_read(f, x, data, lower)
    reduction = _sb_plate_reduction_of(f)
    args = getargs(x)
    (reduction !== nothing && length(args) == 1 && isempty(getkwargs(x))) || return nothing
    _sb_is_returned(only(args)) &&
        return Expr(:call, _sb_returned_reduction_of(f), lower(only(args)))
    cells = _sb_plate_output_cells(only(args), data)
    cells === nothing ? nothing : Expr(:call, reduction, _sb_read_operands(cells, lower)...)
end
function _sb_plate_output_read(::typeof(getindex), x, data, lower)
    args = getargs(x)
    (length(args) == 2 && isempty(getkwargs(x)) &&
        _sb_plate_output(first(args), data)) || return nothing
    Expr(:call, _brm_index_is_unsure(args[2]) && !_sb_gives_returned(first(args)) ?
        brm_unsure_cells : brm_plate_cell,
        _sb_read_operands(args, lower)...)
end
_sb_plate_reduction_of(@nospecialize(_f)) = nothing
_sb_plate_reduction_of(::typeof(sum)) = brm_plate_sum
_sb_plate_reduction_of(::typeof(length)) = brm_plate_count
_sb_plate_reduction_of(::typeof(mean)) = brm_plate_mean
_sb_returned_reduction_of(::typeof(sum)) = brm_returned_sum
_sb_returned_reduction_of(::typeof(length)) = brm_returned_count
_sb_returned_reduction_of(::typeof(mean)) = brm_returned_mean
# `reduce(vcat, out)` lays the cells end to end, `reduce(vcat, out[idx])` the
# cells `idx` (snag `matrix-times-a-p-874d60b8`). `vcat` is passed by name, so
# the builder binds it as an unbound read. What a component returned is joined
# alike: Stan knows its stored shape, and a matrix that holds no cells joins its
# entries by column in Julia too.
function _sb_plate_output_read(::typeof(reduce), x, data, lower)
    args = getargs(x)
    (length(args) == 2 && isempty(getkwargs(x)) && _sb_is_vcat(first(args))) ||
        return nothing
    cells = _sb_is_returned(last(args)) ? (last(args),) :
        _sb_plate_output_cells(last(args), data)
    cells === nothing && return nothing
    Expr(:call, _sb_is_returned(last(args)) ? brm_returned_flat : brm_plate_flat,
        _sb_read_operands(cells, lower)...)
end
# A second output of a plate is a bare name to a prior, which does not know the
# model's plates. Its reads are written once the statements are complete. A cell
# has its own (`_sb_cell_value`).
_sb_late_output_reads(x, _outputs) = x
function _sb_late_output_reads(x::Expr, outputs)
    x.head in (:quote, :->) && return x
    args = Any[_sb_late_output_reads(arg, outputs) for arg in x.args]
    x.head === :call || return Expr(x.head, args...)
    held(arg) = arg isa Symbol && arg in outputs
    f, operands = first(args), args[2:end]
    if f === brm_linear_read && held(first(operands))
        return length(operands) == 1 ? Expr(:call, brm_plate_scalars, operands...) :
            Expr(:call, brm_plate_cell, operands...)
    end
    flat = f === reduce && length(operands) == 2 && first(operands) in (vcat, :vcat)
    if _brm_is_julia_library(f) && isnothing(_brm_entrywise_callable(f)) && !isempty(operands)
        reduction = flat ? brm_plate_flat :
            length(operands) == 1 ? something(_sb_plate_reduction_of(f), brm_plate_scalars) :
            brm_plate_scalars
        cells = held(last(operands)) ? Any[last(operands)] :
            Meta.isexpr(last(operands), :call, 3) && last(operands).args[1] === brm_plate_cell &&
            held(last(operands).args[2]) ? last(operands).args[2:3] : nothing
        if cells !== nothing
            read = Expr(:call, reduction, cells...)
            return reduction === brm_plate_scalars ?
                Expr(:call, f, operands[1:end-1]..., read) : read
        end
    end
    Expr(:call, args...)
end
# What a component's call returned, `w` or its field `w.q`, or cells of it, `w[idx]`,
# also under a name, `q = w[idx]`.
_sb_is_returned(@nospecialize(_x)) = false
_sb_is_returned(x::ExprColumn{typeof(getproperty)}) = !isnothing(_brm_component_field_read(x))
function _sb_is_returned(x::NamedColumn)
    backing = parent(x)
    _brm_is_component_call(backing) ||
        backing isa ExprColumn{typeof(assign)} && _sb_is_returned(last(getargs(backing)))
end
_sb_is_returned(x::ExprColumn{typeof(getindex)}) = _sb_is_returned(first(getargs(x)))
# The same of a component's input, for what its caller gives it, also under a name there.
_sb_gives_returned(@nospecialize(x)) = _sb_is_returned(x)
function _sb_gives_returned(x::NamedColumn)
    backing = parent(x)
    _sb_is_returned(x) || backing isa _BRMComponentInput && _sb_gives_returned(backing.value) ||
        backing isa ExprColumn{typeof(assign)} && _sb_gives_returned(last(getargs(backing)))
end
_sb_gives_returned(x::ExprColumn{typeof(getindex)}) = _sb_gives_returned(first(getargs(x)))
# `N = M` of a list of cells is a call on them (`_brm_as_cells`).
_sb_gives_returned(x::ExprColumn{<:_BRMBroadcastCall}) = _brm_is_cell_call(getf(x)) &&
    getf(x).f === identity && _sb_gives_returned(only(getargs(x)))
# An operand of a call on cells. What a component returned or was given, and
# selected cells, may be `EachCol`, a view of the stored matrix, which has no
# arithmetic of its own.
_sb_cells_expr(@nospecialize(x), lower) = _sb_may_be_view(x) ?
    Expr(:call, brm_plate_stored, lower(x)) : lower(x)
_sb_may_be_view(@nospecialize(x)) = _sb_is_returned(x) || !isnothing(_brm_input_cells(x)) ||
    x isa ExprColumn{typeof(getindex)} || x isa NamedColumn &&
        parent(x) isa ExprColumn{typeof(assign)} && _sb_may_be_view(last(getargs(parent(x))))
# The operands of a read: the value, and the index where it has one.
_sb_read_operands(operands, lower) = Any[i == 1 ? _sb_read_object(operand, lower) :
    _sb_index_operand(operand, lower) for (i, operand) in enumerate(operands)]
# An index that is one number in a way BRM does not see selects one cell. Stan knows by the
# type of the selection, and `brm_selected` gives the entries of a matrix (`s = out[idx]`).
_sb_read_object(@nospecialize(x), lower) = isnothing(_sb_selected_of(x)) ? lower(x) :
    Expr(:call, brm_selected, lower(x))
# The same for the reads that are written by name once the statements are complete.
const _SB_CELL_READS = (brm_plate_sum, brm_plate_count, brm_plate_mean, brm_plate_cell,
    brm_plate_scalars, brm_plate_flat, brm_plate_cells, brm_unsure_cells)
_sb_selection_reads(x, _names) = x
function _sb_selection_reads(x::Expr, names)
    x.head === :quote && return x
    args = Any[_sb_selection_reads(arg, names) for arg in x.args]
    x.head === :call && length(args) > 1 && args[2] isa Symbol && args[2] in names &&
        _brm_is_one_of(args[1], _SB_CELL_READS) && (args[2] = Expr(:call, brm_selected, args[2]))
    Expr(x.head, args...)
end
# An index, which says so where its numbers are true/false values (`sb_true_false.jl`).
function _sb_index_operand(@nospecialize(x), lower)
    flags = _sb_flags(x)
    _sb_check_index(flags, () -> _sb_index_text(x))
    _sb_index_value(_sb_index_expr(x, lower), flags)
end
# A list of integers written as an index, `out[[1, 3]]`. Stan's `[1, 3]` holds
# reals, which index nothing, so the list is joined from integer arrays.
_sb_index_expr(@nospecialize(x), lower) = lower(x)
_sb_index_expr(x::Vector{Bool}, lower) = _sb_index_expr(Int.(x), lower)
_sb_index_expr(x::Vector{<:Integer}, _lower) = _sb_position_list(x)
# The same with a position that the model computes, `x[[1, end]]`.
_sb_index_expr(x::AbstractVector, lower) = _sb_index_list(x, x, lower)
_sb_index_expr(x::ExprColumn{typeof(Base.vect)}, lower) = _sb_index_list(x, getargs(x), lower)
_sb_index_list(@nospecialize(x), entries, lower) = all(_brm_is_one_index, entries) ?
    _sb_position_list(map(lower, entries)) : lower(x)
_sb_position_list(positions) = isempty(positions) ? :(rep_array(0, 0)) :
    foldl((list, i) -> :(append_array($list, $i)), map(_sb_position_entry, positions))
_sb_position_entry(i::Integer) = :(rep_array($i, 1))
# `rep_array` of a length joins no array of `int` in C++, see the helper.
_sb_position_entry(@nospecialize(i)) = Expr(:call, brm_position_entry, i)
# `x[idx...]` where its first operand is not a plate output of this model.
function _sb_getindex_expr(@nospecialize(x::ExprColumn), lower)
    of, columns... = getargs(x)
    object = lower(of)
    indices = Any[_sb_index_operand(column, lower) for column in columns]
    # Several cells of what a component returned, `r[idx]`.
    length(columns) == 1 && _sb_is_returned(of) && !(only(columns) isa Union{Integer,Colon}) ||
        return _sb_index_read(x, object, indices)
    _sb_flag_read(Expr(:call, brm_returned_cells, object, only(indices)), _sb_flags(x))
end
# A call on cells (`_brm_over_cells`) is the operator on the stored value, or Stan
# code of BRM's own. `plain` writes the operator's call.
function _sb_cell_call(@nospecialize(x::ExprColumn), data, lower, plain)
    f, head, args = getf(x).f, getf(x).head, getargs(x)
    cells(arg) = _sb_cells_expr(arg, lower)
    f === identity && return cells(only(args))
    f in (sum, length, cumsum, vec) && return Expr(:call, f === sum ? brm_plate_totals :
        f === length ? brm_plate_lengths : f === cumsum ? brm_plate_running : brm_plate_vectors,
        cells(only(args)))
    f in _BRM_STAN_GROUP_CALLS && return Expr(:., f, Expr(:tuple,
        Expr(:call, brm_plate_groups, cells(only(args)), _brm_stan_fewest_entries(f))))
    head.per_cell == 0 || return Expr(:call, f === (*) ? brm_plate_times : brm_plate_over,
        cells(args[3 - head.per_cell]), cells(args[head.per_cell]))
    call = plain(_brm_dotted(f, args...))
    # A comparison is `f.(a, b)`, and another operator `a .+ b`.
    operands = Meta.isexpr(call, :., 2) ? call.args[2].args : view(call.args, 2:length(call.args))
    for (i, arg) in enumerate(args)
        _sb_may_be_view(arg) && (operands[i] = cells(arg))
        head.matrices == 0 || arg isa Number ||
            (operands[i] = Expr(:call, brm_cell_numbers, operands[i]))
    end
    head.matrices == 0 || return Expr(:call, brm_plate_shaped, call, cells(args[head.matrices]),
        (cells(arg) for (i, arg) in enumerate(args) if i != head.matrices && !(arg isa Number))...)
    head.scalars || return call
    # Every operand that holds cells must hold a number in each.
    for (i, arg) in enumerate(args)
        _sb_plate_output(arg, data) &&
            (operands[i] = Expr(:call, brm_plate_scalars, operands[i]))
    end
    call
end
_sb_is_vcat(f) = f === vcat
_sb_is_vcat(x::NamedColumn) =
    parent(x) isa Union{MissingColumn,_BRMComponentInput} && name(x) === :vcat
# `(out,)` for a plate output `out`, `(out, idx)` for `out[idx]`.
_sb_plate_output_cells(x, data) = _sb_plate_output(x, data) ? (x,) : nothing
_sb_plate_output_cells(x::ExprColumn, data) = _sb_plate_output_cells(getf(x), x, data)
_sb_plate_output_cells(_f, _x, _data) = nothing
_sb_plate_output_cells(f::_BRMBroadcastCall, x, _data) = _brm_gives_cells(f) ? (x,) : nothing
function _sb_plate_output_cells(::typeof(getindex), x, data)
    args = getargs(x)
    (length(args) == 2 && isempty(getkwargs(x)) &&
        _sb_plate_output(first(args), data)) || return nothing
    Tuple(args)
end
