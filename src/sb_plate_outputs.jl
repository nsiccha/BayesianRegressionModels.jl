
# One Julia method handles both member shapes, so RK's `Vector{Any}` collection
# does not dispatch by the run-time member type in every parent cell.
@inline function brm_subject_value(x, i::Integer)::Float64
    x isa AbstractVector && return Float64(x[length(x) == 1 ? 1 : i])
    return Float64(x)
end

_sb_julia_stan_call(::typeof(_brm_concat_members), args) = Expr(:call, brm_concat_members, args...)
_sb_julia_stan_call(::typeof(_brm_observed_member_rows), args) =
    Expr(:call, brm_plate_row_pairs, args...)

# A plate output: a cell's collected one, or one of its other indexed outputs
# the model reads (`_brm_kernel_output_reads`; its Stan name is set afterwards).
_sb_plate_output(x, data) = _sb_kernel_producer(x) !== nothing ||
    x isa NamedColumn && parent(x) isa MissingColumn &&
    name(x) in get(data, _SB_KERNEL_OUTPUT_READS_KEY, ())

# The Stan call for a model-scope read of a plate output, or `nothing` when
# `x` is not one: `out[i]`, `sum(out)`, `sum(out[idx])` and `reduce(vcat, out)`.
_sb_plate_output_read(x::ExprColumn, data) = _sb_plate_output_read(getf(x), x, data)
_sb_plate_output_read(_f, _x, _data) = nothing
function _sb_plate_output_read(::typeof(getindex), x, data)
    args = getargs(x)
    (length(args) == 2 && isempty(getkwargs(x)) &&
        _sb_plate_output(first(args), data)) || return nothing
    Expr(:call, brm_plate_cell, (_sb_scalar_expr(arg, data) for arg in args)...)
end
function _sb_plate_output_read(::typeof(sum), x, data)
    args = getargs(x)
    (length(args) == 1 && isempty(getkwargs(x))) || return nothing
    cells = _sb_plate_output_cells(only(args), data)
    cells === nothing && return nothing
    Expr(:call, brm_plate_sum, (_sb_scalar_expr(arg, data) for arg in cells)...)
end
# `reduce(vcat, out)` lays the cells end to end, `reduce(vcat, out[idx])` the
# cells `idx` (snag `matrix-times-a-p-874d60b8`). `vcat` is passed by name, so
# the builder binds it as an unbound read.
function _sb_plate_output_read(::typeof(reduce), x, data)
    args = getargs(x)
    (length(args) == 2 && isempty(getkwargs(x)) && _sb_is_vcat(first(args))) ||
        return nothing
    cells = _sb_plate_output_cells(last(args), data)
    cells === nothing && return nothing
    Expr(:call, brm_plate_flat, (_sb_scalar_expr(arg, data) for arg in cells)...)
end
_sb_is_vcat(f) = f === vcat
_sb_is_vcat(x::NamedColumn) = parent(x) isa MissingColumn && name(x) === :vcat
# `(out,)` for a plate output `out`, `(out, idx)` for `out[idx]`.
_sb_plate_output_cells(x, data) = _sb_plate_output(x, data) ? (x,) : nothing
_sb_plate_output_cells(x::ExprColumn, data) = _sb_plate_output_cells(getf(x), x, data)
_sb_plate_output_cells(_f, _x, _data) = nothing
function _sb_plate_output_cells(::typeof(getindex), x, data)
    args = getargs(x)
    (length(args) == 2 && isempty(getkwargs(x)) &&
        _sb_plate_output(first(args), data)) || return nothing
    Tuple(args)
end
