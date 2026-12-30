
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
    name(x) in get(data, _SB_KERNEL_OUTPUT_READS_KEY, ())

_sb_computes_cells(@nospecialize(_x)) = false
_sb_computes_cells(@nospecialize(x::ExprColumn)) = _brm_is_cell_call(getf(x))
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
    cells = _sb_plate_output_cells(only(args), data)
    cells === nothing ? nothing : Expr(:call, reduction, _sb_lower_cells(cells, lower)...)
end
function _sb_plate_output_read(::typeof(getindex), x, data, lower)
    args = getargs(x)
    (length(args) == 2 && isempty(getkwargs(x)) &&
        _sb_plate_output(first(args), data)) || return nothing
    Expr(:call, brm_plate_cell, _sb_lower_cells(args, lower)...)
end
function _sb_lower_cells(cells, lower)
    object = lower(first(cells))
    (object, _sb_index_values(object, cells[2:end], lower, brm_plate_count)...)
end
_sb_plate_reduction_of(@nospecialize(_f)) = nothing
_sb_plate_reduction_of(::typeof(sum)) = brm_plate_sum
_sb_plate_reduction_of(::typeof(length)) = brm_plate_count
_sb_plate_reduction_of(::typeof(mean)) = brm_plate_mean
# `reduce(vcat, out)` lays the cells end to end, `reduce(vcat, out[idx])` the
# cells `idx` (snag `matrix-times-a-p-874d60b8`). `vcat` is passed by name, so
# the builder binds it as an unbound read.
function _sb_plate_output_read(::typeof(reduce), x, data, lower)
    args = getargs(x)
    (length(args) == 2 && isempty(getkwargs(x)) && _sb_is_vcat(first(args))) ||
        return nothing
    cells = _sb_plate_output_cells(last(args), data)
    cells === nothing && return nothing
    Expr(:call, brm_plate_flat, _sb_lower_cells(cells, lower)...)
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
_sb_is_vcat(f) = f === vcat
_sb_is_vcat(x::NamedColumn) =
    parent(x) isa Union{MissingColumn,_BRMComponentInput} && name(x) === :vcat
# `(out,)` for a plate output `out`, `(out, idx)` for `out[idx]`.
_sb_plate_output_cells(x, data) = _sb_plate_output(x, data) ? (x,) : nothing
_sb_plate_output_cells(x::ExprColumn, data) = _sb_plate_output_cells(getf(x), x, data)
_sb_plate_output_cells(_f, _x, _data) = nothing
_sb_plate_output_cells(f::_BRMBroadcastCall, x, _data) = _brm_is_cell_call(f) ? (x,) : nothing
function _sb_plate_output_cells(::typeof(getindex), x, data)
    args = getargs(x)
    (length(args) == 2 && isempty(getkwargs(x)) &&
        _sb_plate_output(first(args), data)) || return nothing
    Tuple(args)
end
