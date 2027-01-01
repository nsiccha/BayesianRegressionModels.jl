# Reference indexing follows the distribution's mathematical value shape.
# A simplex/vector or covariance factor is a whole model value at each row.
_brm_parameter_reference_axis(prior::ExprColumn) =
    _brm_parameter_reference_axis(getf(prior), prior)
function _brm_parameter_reference_axis(_constructor, prior)
    shape = _brm_distribution_shape(prior)
    isnothing(shape) || first(shape) === Distributions.Univariate ? :scalar : :whole
end
_brm_parameter_reference_axis(::typeof(LKJCovarianceFactor), _prior) = :whole

# Resolve a direct matrix/vector pair when the builder binds its operands.
# Bare `*` with a matrix operand is Julia's `*` (`_brm_shaped_product`); `.*`
# broadcasts. Replay keeps the chosen operation even when the number of
# prediction rows changes.
_brm_matvec(X, b) = X * b
_brm_broadcast_matvec(X, b) = X .* b

# Bare `*` whose operand shapes are not known yet: one operand is a forward
# read or reads a `@plate` output (`missing` until the model is finished), and
# the other is a vector, another such operand, or of unknown shape, so the
# product may be a matrix product or entrywise. Finalization decides it as
# `_brm_value_matrix_product` decides any product, with every name bound
# (`_brm_resolve_forward_reads`, then `_brm_bind_plate_products`); no backend
# sees this node. It used to be the entrywise `*` at once, which broadcast a
# plate-derived matrix times a vector (snag `rkbrmi-plate-der-ba22f660`).
_brm_pending_product(x, b) = x * b

const _BRMRowScale = typeof(_brm_broadcast_matvec)

# `lhs .~ Family.(args...)`: one law per entry, Julia's broadcast of the
# constructor over its arguments and of `~` over the entries. It is the
# statement `lhs ~ Family(args...)` of 0.2.x for a scalar family, which every
# backend reads by entry; the law keeps that it was written dotted, and an
# argument written `Ref(arg)` is one value every entry shares
# (`_brm_dotted_law`, applied where the dotted constructor is lowered).
# Whether the entries fit is Julia's to say (`_brm_julia_values`).
function _brm_broadcast_observation(lhs, law::ExprColumn, dotted::Bool=true)
    target = sprint(_show_bare, lhs)
    # The law keeps its spelling: `Family.(args...)` is one law per entry, and
    # an undotted `Family(args...)` one law every entry is drawn from.
    dotted && (law = _brm_dotted_law(getf(law), getargs(law)...; getkwargs(law)...))
    shape = _brm_distribution_shape(law)
    isnothing(shape) && throw(ArgumentError(
        "@brm: `$target .~` needs a constructor with a known scalar distribution type"))
    first(shape) === Distributions.Univariate || throw(ArgumentError(
        "@brm: `$law` is a joint law. Write `$target ~ $law` for one event."))
    ExprColumn(~, lhs, law; broadcast_observation=true)
end

_brm_dotted_product(x, y) = x .* y
_brm_julia_product(x, y) = x * y
const _BRMMatrixProduct = Union{typeof(_brm_matvec),typeof(_brm_julia_product)}

_brm_assignment_product(f, dotted, x, b) = _brm_value_product(assign, f, dotted, x, b)

function _brm_value_product(owner, f, dotted, @nospecialize(x), @nospecialize(b))
    explicit = owner === _brm_broadcast_observation
    f === (*) || return dotted ? _brm_dotted(f, x, b) : ExprColumn(f, x, b)
    # The new dotted likelihood has no legacy meaning to preserve, even
    # when a square design would also allow a row broadcast.
    explicit && !dotted && return ExprColumn(_brm_julia_product, x, b)
    valued = explicit || owner === assign || _brm_prior_constructor(owner)
    if valued && x isa NamedColumn && parent(x) isa DataColumn &&
            parent(parent(x)) isa AbstractMatrix{<:Real}
        shape = _brm_operand_shape(b)
        matrix = parent(parent(x))
        if isnothing(shape) && !dotted
            # A call states no shape (a caller-defined function, a library
            # operator). Learn it, so that a product Julia has none for is
            # refused here rather than at the first evaluation.
            shape = _brm_probed_shape(x, b)
        end
        if ismissing(shape)
            # An operand's declaration can follow the assignment or come
            # from another model fragment. Keep the spelling until it is bound.
            return ExprColumn(dotted ? _brm_broadcast_matvec : _brm_matvec, x, b)
        end
        if dotted
            shape isa Tuple{Int} && return ExprColumn(_brm_broadcast_matvec, x, b)
        elseif shape isa Union{Tuple{Int},Tuple{Int,Int}}
            return _brm_shaped_product(x, b, size(matrix), shape)
        elseif isnothing(shape)
            # No shape could be learned: Julia's `*` decides when it runs.
            return ExprColumn(_brm_matvec, x, b)
        end
    elseif valued && !dotted
        product = _brm_value_matrix_product(x, b)
        isnothing(product) || return product
    end
    explicit && dotted && return ExprColumn(_brm_dotted_product, x, b)
    # `x .* b` and `x * b` between scalars and vectors are the same entrywise
    # node; it records which one the model wrote.
    dotted ? _brm_dotted(f, x, b) : ExprColumn(f, x, b)
end

# Bare `*` with a matrix operand, given both operands' shapes: Julia's `*`.
# A product Julia defines is that product, square and same-size shapes
# included; one Julia has none for is refused here rather than at the first
# evaluation, naming `.*` when the shapes broadcast.
function _brm_shaped_product(x, b, left::Tuple, right::Tuple)
    broadcasts = _brm_shapes_broadcast(left, right)
    isnothing(_brm_product_shape(left, right)) || return ExprColumn(_brm_matvec, x, b)
    need = length(left) == 2 ? "a right operand with $(last(left)) " *
        "$(last(left) == 1 ? "row" : "rows")" : "a one-row matrix on the right"
    otherwise = broadcasts ? "Write `$x .* $b` for the elementwise product." :
        "The shapes do not broadcast for an elementwise product either."
    throw(ArgumentError("@brm: `$x * $b` multiplies a $(_brm_shape_text(left)) " *
        "by a $(_brm_shape_text(right)), which Julia's `*` does not define: it " *
        "needs $need. $otherwise"))
end

function _brm_shapes_broadcast(shapes::Tuple...)
    try
        Base.Broadcast.broadcast_shape(shapes...)
        true
    catch err
        err isa DimensionMismatch || rethrow()
        false
    end
end

# The shape of Julia's `*` on operands of these shapes, `nothing` where it
# has no method or the inner dimensions differ.
_brm_product_shape(_left, _right) = nothing
_brm_product_shape(left::Tuple{Int,Int}, right::Tuple{Int}) =
    last(left) == only(right) ? (first(left),) : nothing
_brm_product_shape(left::Tuple{Int,Int}, right::Tuple{Int,Int}) =
    last(left) == first(right) ? (first(left), last(right)) : nothing
_brm_product_shape(left::Tuple{Int}, right::Tuple{Int,Int}) =
    first(right) == 1 ? (only(left), last(right)) : nothing

_brm_shape_text(shape::Tuple{Int}) = "vector of $(only(shape)) entries"
_brm_shape_text(shape::Tuple{Int,Int}) = "$(first(shape)) × $(last(shape)) matrix"
_brm_shape_text(shape::Tuple) = "value of size $(join(shape, " × "))"

# Bare `*` whose left operand is not a data matrix: `transpose(M) * transpose(X)`
# or `W * v` with a declared matrix `W`. A matrix on either side follows the
# rule of `_brm_shaped_product`. Shapes come from declarations, else
# from one quiet probe of the operands that state none, so that a product of
# scalars and vectors, which keeps its meaning whatever the lengths, costs no
# evaluation. `probe` is the finished model's when finalization decides a
# `_brm_pending_product` (`preparation_plate_shapes.jl`).
function _brm_value_matrix_product(x, b, probe=_BRMShapeProbe())
    left, right = _brm_quiet_operand_shape(x), _brm_quiet_operand_shape(b)
    # A shape is `missing` for an operand declared below: compare with `===`.
    (left === () || right === ()) && return nothing
    _brm_is_vector_shape(left) && _brm_is_vector_shape(right) && return nothing
    isnothing(left) && (left = _brm_quiet_probed_shape(x, probe))
    isnothing(right) && (right = _brm_quiet_probed_shape(b, probe))
    (left === () || right === ()) && return nothing
    if ismissing(left) || ismissing(right)
        # An operand read before its declaration, or one reading a `@plate`
        # output. Next to a known matrix the product is Julia's `*`
        # (`_brm_matvec`; beside a data matrix the finished model checks a
        # plate read's length, `_brm_rebind_value`). Next to anything else
        # but a scalar it may still be a matrix product, so the finished
        # model decides it (`_brm_pending_product`).
        known = ismissing(left) ? right : left
        return ExprColumn(known isa Tuple{Int,Int} ? _brm_matvec : _brm_pending_product, x, b)
    end
    left isa Tuple && right isa Tuple && (length(left) == 2 || length(right) == 2) ||
        return nothing
    _brm_shaped_product(x, b, left, right)
end
_brm_is_vector_shape(shape) = shape isa Tuple{Int}
# Every product reads its operands' shapes here, so a read that fails keeps
# the product's meaning instead of raising where no product changes.
function _brm_quiet_operand_shape(@nospecialize(x), shapes=_BRMDeclarationTable{Any}())
    try
        _brm_operand_shape(x, shapes)
    catch
        nothing
    end
end

# Shape evidence only: () is scalar, nothing is unknown, and missing means
# a forward read can still supply a shape when the model fragments are bound.
# `shapes` holds that of each declaration read so far.
_brm_operand_shape(x) = _brm_operand_shape(x, _BRMDeclarationTable{Any}())
_brm_operand_shape(_x, _shapes) = nothing
_brm_operand_shape(x::Real, _shapes) = ()
_brm_operand_shape(x::AbstractArray{<:Real}, _shapes) = size(x)
_brm_operand_shape(x::NamedColumn, shapes) =
    get!(() -> _brm_declared_shape(x, shapes), shapes, x)
function _brm_declared_shape(x::NamedColumn, shapes)
    backing = parent(x)
    backing isa MissingColumn && return missing
    backing isa DataColumn && return _brm_operand_shape(parent(backing), shapes)
    backing isa _BRMComponentInput && return _brm_operand_shape(backing.value, shapes)
    backing isa ExprColumn{typeof(assign)} &&
        return _brm_operand_shape(last(getargs(backing)), shapes)
    backing isa ExprColumn{typeof(~)} || return nothing
    lhs, prior = getargs(backing, 2)
    if lhs isa ExprColumn{typeof(mi)} && length(getargs(lhs)) == 1
        # A read of mi(x)'s result sees the completed vector in the original
        # row order, including both observed and imputed entries.
        source = only(getargs(lhs))
        raw = source isa NamedColumn ? _brm_data_value(source) : nothing
        return raw isa AbstractVector ? size(raw) : nothing
    end
    if _brm_operation_role(backing) === :predictor && !_brm_kernel_value_input(x)
        # A formula returns one value per row of its terms, not one per
        # distinct grouping level. Reuse the row-axis reader so gathers and
        # term settings on other axes keep the same meaning in both backends.
        lengths = _brm_kernel_lp_data_lengths(x)
        isempty(lengths) && return nothing
        n = last(first(lengths))
        return all(pair -> last(pair) == n, lengths) ? (n,) : nothing
    end
    lhs isa NamedColumn && parent(lhs) isa MissingColumn && prior isa ExprColumn ||
        return nothing
    n = _brm_parameter_length(name(x), getf(prior), prior)
    isnothing(n) || return (n,)
    if getf(prior) isa _BRMMatrixMarker
        # A declared matrix, `name[1:m, 1:n] .~ law`: its extents, when they
        # are known from literals and data.
        extents = map(_brm_data_value, getargs(prior)[1:2])
        return all(e -> e isa Real && isinteger(e), extents) ? Int.(extents) : nothing
    end
    law = _brm_distribution_shape(prior)
    !isnothing(law) && first(law) === Distributions.Univariate ? () : nothing
end
function _brm_operand_shape(@nospecialize(x::ExprColumn), shapes)
    f = getf(x)
    isempty(getkwargs(x)) || return nothing
    if f isa _BRMMatrixProduct || f === _brm_pending_product
        left, right = _brm_map_operands((@nospecialize(arg)) -> _brm_operand_shape(arg, shapes), getargs(x))
        (ismissing(left) || ismissing(right)) && return missing
        left isa Tuple && right isa Tuple || return nothing
        f === _brm_pending_product && length(left) < 2 && length(right) < 2 &&
            return Base.Broadcast.broadcast_shape(left, right)
        return _brm_product_shape(left, right)
    end
    scalar_f = f isa _BRMBroadcastCall ? f.f : f
    (_brm_is_elementwise_builtin(scalar_f) || f isa _BRMRowScale || f === _brm_dotted_product) ||
        return nothing
    operands = Any[]
    for arg in _brm_operands(getargs(x))
        push!(operands, _brm_operand_shape(arg, shapes))
    end
    any(isnothing, operands) && return nothing
    any(ismissing, operands) && return missing
    isempty(operands) ? () : Base.Broadcast.broadcast_shape(operands...)
end

# Probe a plate output beside a rectangular matrix to check the contracted
# dimension and distinguish a scalar factor. Bare `*` always uses Julia's
# product, including for a square matrix.
function _brm_shape_decides(matrix::AbstractMatrix)
    rows, cols = size(matrix)
    rows > 1 && cols > 1 && rows != cols
end

# The shape of an operand no declaration sizes: evaluate it once in Julia, with
# data as bound and each model value as a placeholder of its shape, and keep
# only the result's size. A Stan-only `@deffun` is typed instead of run.
# `missing` while a forward read is still unbound, which includes a `@plate`
# output until the model is finished (`preparation_plate_shapes.jl`).
function _brm_probed_shape(matrix::NamedColumn, operand, probe=_BRMShapeProbe())
    value = try
        _brm_probe_value(operand, probe)
    catch err
        return _brm_unprobed_shape(matrix, operand, err)
    end
    ismissing(value) && return missing
    value isa Number && return ()
    value isa AbstractArray{<:Number} && return size(value)
    _brm_is_cell_vector(value) &&
        _brm_reads_plate_output(operand, probe, _BRMVisitedDeclarations()) &&
        throw(_brm_cell_product_error(matrix, operand, value))
    _brm_unprobed_shape(matrix, operand, ArgumentError(
        "the operand did not yield a numeric scalar or array (got $(typeof(value)))"))
end
# The probe where its failure keeps the product's meaning anyway: `nothing`
# for no numeric shape, with no warning.
function _brm_quiet_probed_shape(operand, probe=_BRMShapeProbe())
    value = try
        _brm_probe_value(operand, probe)
    catch
        return nothing
    end
    ismissing(value) && return missing
    value isa Number && return ()
    value isa AbstractArray{<:Number} ? size(value) : nothing
end
# The shape of one entry of a list `[a, b]`: `()` for a number, an array's size,
# and `nothing` when neither is known. An intercept-only predictor has one value
# per row and no term to count them by: `(missing,)`.
function _brm_entry_shape(@nospecialize(x))
    shape = _brm_quiet_operand_shape(x)
    shape isa Tuple && return shape
    if x isa NamedColumn
        backing = parent(x)
        backing isa ExprColumn{typeof(assign)} && return _brm_entry_shape(last(getargs(backing)))
        backing isa ExprColumn{typeof(~)} && _brm_operation_role(backing) === :predictor &&
            return (missing,)
    elseif x isa ExprColumn
        f = getf(x)
        _brm_is_elementwise_builtin(f isa _BRMBroadcastCall ? f.f : f) &&
            any(arg -> _brm_entry_shape(arg) === (missing,), getargs(x)) && return (missing,)
    end
    shape = _brm_quiet_probed_shape(x)
    shape isa Tuple ? shape : nothing
end
# An operand the probe cannot evaluate keeps Julia's `*`, which then checks
# the shapes when the model runs.
_brm_unprobed_shape(_matrix::NamedColumn, _operand, _err) = nothing

# Model values in a shape probe: the value at 0.5 suits a scale, a probability
# and a log alike. Only the probe's size is used, never its value.
const _BRM_PROBE_PLACEHOLDER = 0.5

_brm_probe_value(_x, _cache) = nothing
_brm_probe_value(x::Union{Number,AbstractString,Symbol,Function}, _cache) = x
_brm_probe_value(x::QuoteNode, _cache) = x.value
_brm_probe_value(x::AbstractArray{<:Number}, _cache) = x
function _brm_probe_value(x::AbstractArray, cache)
    # A literal such as [seed] contains model columns until the builder binds
    # it. Resolve those entries just like call arguments; other literal values
    # (including opaque objects an ordinary Julia helper consumes) stay intact.
    any(value -> value isa Union{NamedColumn,ExprColumn,AbstractArray}, x) || return x
    resolved = map(x) do value
        value isa Union{NamedColumn,ExprColumn,AbstractArray} ?
            _brm_probe_value(value, cache) : value
    end
    any(isnothing, resolved) && return nothing
    any(ismissing, resolved) && return missing
    resolved
end
# Keep authored do-block source for the Stan-only signature query. It is not
# an ordinary Julia closure with its model captures bound to probe values.
_brm_probe_value(body::_BRMInlineBody, _cache) = body
function _brm_probe_value(x::NamedColumn, cache)
    backing = parent(x)
    backing isa MissingColumn && return _brm_probe_unbound(x, cache)
    backing isa DataColumn && return parent(backing)
    get!(cache, x) do
        if backing isa _BRMComponentInput
            isnothing(backing.cells) || return something(backing.cells)
            isnothing(backing.shape) || return something(backing.shape)
            # A cell input represented by its name alone has no known value
            # yet. Its name cannot stand in for the vector that a member indexes.
            backing.value isa Symbol && return nothing
            return _brm_probe_value(backing.value, cache)
        end
        backing isa ExprColumn{typeof(assign)} &&
            return _brm_probe_value(last(getargs(backing)), cache)
        _brm_is_plate_declaration(backing) &&
            return _brm_probe_plate_output(name(x), x, cache)
        if backing isa ExprColumn{typeof(~)}
            call = last(getargs(backing))
            call isa ExprColumn && getf(call) isa BRMComponent && return _brm_probe_component(x, call)
        end
        # A sampled value or a formula predictor.
        shape = _brm_operand_shape(x)
        ismissing(shape) && return missing
        shape isa Tuple || return nothing
        isempty(shape) ? _BRM_PROBE_PLACEHOLDER : fill(_BRM_PROBE_PLACEHOLDER, shape)
    end
end
# Whole-array calls and products have their own nodes. The remaining
# elementwise nodes already passed the Julia syntax check on their operands.
function _brm_probe_value(@nospecialize(x::ExprColumn), cache)
    f = getf(x)
    (f === assign || f === (~) || _brm_is_term_head(f)) && return nothing
    # A distribution inside a computed value is an ordinary call, e.g.
    # censored_pmf(Gamma(exp(a), 1); D=4). Sampled declarations were replaced
    # by shaped placeholders in the NamedColumn method above.
    probe(@nospecialize(arg)) = _brm_probe_value(arg, cache)
    args = _brm_map_operands(probe, getargs(x))
    kwargs = _brm_map_operands(probe, getkwargs(x))
    probed = Any[args..., kwargs...]
    any(isnothing, probed) && return nothing
    any(ismissing, probed) && return missing
    f isa _BRMMatrixProduct && return args[1] * args[2]
    # Decided as finalization will: Julia's `*` with a matrix operand.
    f === _brm_pending_product && return any(arg -> arg isa AbstractMatrix, _brm_operands(args)) ?
        args[1] * args[2] : args[1] .* args[2]
    (f isa _BRMRowScale || f === _brm_dotted_product) && return args[1] .* args[2]
    _brm_check_probe_call(f, args, kwargs)
    isempty(kwargs) && _brm_is_elementwise_builtin(f) && return broadcast(f, args...)
    _brm_probe_call(f, args, kwargs)
end

# A constant is Julia source over the data (`constant(median(y))`), and what
# reads it is read with its value: the one the model holds. Only a component's
# own constant is evaluated here, on the call's arguments. A read the data does
# not supply yet is `missing`; an expression that fails or gives no constant
# tells nothing.
function _brm_probe_value(x::ExprColumn{typeof(constant)}, _cache)
    outcome = first(getargs(x)).outcome
    if isnothing(outcome)
        _brm_constant_is_bound(x) || return missing
        outcome = _brm_constant_outcome(x)
    end
    outcome isa Some ? something(outcome) : nothing
end

# A library operator written as a StanBlocks `@deffun` is Stan-only: it has no
# Julia method, and StanBlocks types the call from its signature instead.
function _brm_probe_call(f, args, kwargs)
    signature = Tuple{map(typeof, args)...}
    callable = isempty(kwargs) ? hasmethod(f, signature) : hasmethod(f, signature, keys(kwargs))
    inline = any(arg -> arg isa _BRMInlineBody, args) ||
        any(arg -> arg isa _BRMInlineBody, values(kwargs))
    callable && !inline && return Base.invokelatest(f, args...; kwargs...)
    # Loading the weak Stan backend can add the shape method after the
    # caller started. Enter that world once for the signature query.
    shape = Base.invokelatest(_brm_stan_return_shape, f, args; kwargs...)
    shape isa Tuple || throw(MethodError(f, args))
    isempty(shape) ? _BRM_PROBE_PLACEHOLDER : fill(_BRM_PROBE_PLACEHOLDER, shape)
end

# A design can omit a scalar supplied by the fitted state. Once it is
# bound, decide the pending product as the builder does for a forward read.
function _brm_rebind_value(x::ExprColumn{typeof(_brm_pending_product)}, frame::_BRMRebindFrame)
    a, b = _brm_map_operands((@nospecialize(arg)) -> _brm_rebind_value(arg, frame), getargs(x))
    _brm_assignment_product(*, false, a, b)
end

function _brm_rebind_value(x::ExprColumn{F}, reads::_BRMForwardReads) where
        {F<:Union{typeof(_brm_matvec),_BRMRowScale,typeof(_brm_pending_product)}}
    a, b = _brm_map_operands((@nospecialize(arg)) -> _brm_rebind_value(arg, reads), getargs(x))
    _brm_assignment_product(*, getf(x) === _brm_broadcast_matvec, a, b)
end

_brm_distribution_shape(::typeof(truncated), args) =
    _brm_distribution_shape(first(args))
_brm_distribution_shape(::typeof(restricted), args) =
    _brm_distribution_shape(first(args))
_brm_distribution_shape(::typeof(censored), args) =
    _brm_distribution_shape(first(args))
_brm_distribution_shape(::typeof(weighted), args) =
    _brm_distribution_shape(first(args))
_brm_distribution_shape(::typeof(coarsened), args) =
    isempty(args) ? nothing : _brm_distribution_shape(first(args))
# `coarsened` wraps only an observation's law, so with its response omitted it
# is a sampled declaration (an omitted response), as its base law is; it never
# names a formula predictor term.
_brm_prior_expression(x::ExprColumn{typeof(coarsened)}) =
    !isempty(getargs(x)) && _brm_prior_expression(first(getargs(x)))

# `interval_censored` also names a predictor term over a data column. Only
# its distribution-call form is a sampled declaration when the LHS is absent.
_brm_prior_expression(x::ExprColumn{typeof(interval_censored)}) =
    !isempty(getargs(x)) && _brm_prior_expression(first(getargs(x)))
_brm_distribution_shape(::typeof(interval_censored), args) =
    !isempty(args) && _brm_prior_expression(first(args)) ?
        _brm_distribution_shape(first(args)) : nothing

_brm_prior_constructor(::typeof(truncated)) = true
_brm_prior_constructor(::typeof(restricted)) = true
_brm_prior_constructor(::typeof(censored)) = true
# A `weighted` observation whose response is omitted is a sampled declaration,
# exactly as its unweighted base would be; a backend draws it from the law its
# fitted predictive draw uses.
_brm_prior_constructor(::typeof(weighted)) = true

# A declared vector, `name[1:n] .~ law`, is a parameter whose value is the whole
# vector of `n` elements of `law`'s support.
_brm_prior_constructor(::typeof(_brm_vector_prior)) = true
# Semantic readers use the declaration-bound law of a declared vector or matrix,
# `name[1:n] .~ restricted.(D, lo, hi)` read as `D(...; lower=lo, upper=hi)`.
# Source printing and rebinding use getargs to preserve the authored wrapper.
_brm_semantic_args(x::ExprColumn) = getargs(x)
function _brm_semantic_args(prior::ExprColumn{<:Union{typeof(_brm_vector_prior),
        typeof(_brm_matrix_prior)}})
    args = getargs(prior)
    law = last(args)
    (args[1:end-1]..., law isa ExprColumn{typeof(restricted)} ? _brm_restricted_law(law) : law)
end

# Whether a value of `shape` broadcasts to `dims`, as Julia's broadcast against
# a declared array (or a response) of that size reads it: each axis it has is 1
# or the declaration's.
_brm_broadcasts_to(shape::Tuple, dims::Tuple) = try
    Base.Broadcast.broadcast_shape(shape, dims) == dims
catch err
    err isa DimensionMismatch || rethrow()
    false
end
_brm_broadcasts_to(value::AbstractArray, dims) = _brm_broadcasts_to(size(value), dims)
_brm_broadcasts_to(_value, _dims) = false
_brm_declared_array(name, dims) = string(name, "[", join(("1:$d" for d in dims), ", "), "]")
_brm_entries_text(shape::Tuple{Int}) = "$(only(shape)) entries"
_brm_entries_text(shape::Tuple) = "size $shape"
_brm_entries_text(value::AbstractArray) = _brm_entries_text(size(value))
_brm_entries_text(value) = "type $(typeof(value))"
# The refusal of an element-law argument that does not broadcast against the
# declared array, or `nothing`.
_brm_element_shape_problem(prefix, name, arg, value, dims) =
    _brm_broadcasts_to(value, dims) ? nothing :
    "$prefix: `$(_brm_declared_array(name, dims)) .~ ...`: the element law reads " *
    "`$arg`, which has $(_brm_entries_text(value)) and does not broadcast against " *
    "the declared $(join(dims, " × "))"

function _brm_distribution_shape(::typeof(_brm_vector_prior), args)
    shape = _brm_distribution_shape(last(args))
    isnothing(shape) || first(shape) === Distributions.Univariate || error(
        "@brm: a declared vector `name[1:n] .~ law` needs a scalar law; got " *
        "`$(last(args))`. A joint vector law is `name ~ MvNormal(...)`.")
    (Distributions.Multivariate,
     isnothing(shape) ? Distributions.Continuous : last(shape))
end

# A declared matrix, `name[1:m, 1:n] .~ law` or `eachrow(name[1:m, 1:n]) .~
# law`, is a parameter whose value is the whole `m × n` matrix.
_brm_prior_constructor(::_BRMMatrixMarker) = true
function _brm_distribution_shape(::typeof(_brm_matrix_prior), args)
    shape = _brm_distribution_shape(last(args))
    isnothing(shape) || first(shape) === Distributions.Univariate || error(
        "@brm: a declared matrix `name[1:m, 1:n] .~ law` needs a scalar law; got " *
        "`$(last(args))`. A law per row or column is `eachrow(name[1:m, 1:n]) .~ law`.")
    (Distributions.Matrixvariate,
     isnothing(shape) ? Distributions.Continuous : last(shape))
end
function _brm_distribution_shape(marker::Union{typeof(_brm_matrix_rows_prior),
        typeof(_brm_matrix_cols_prior)}, args)
    law = last(args)
    law isa ExprColumn && getf(law) isa Type && getf(law) <: Dirichlet || error(
        "@brm: `$(marker === _brm_matrix_rows_prior ? "eachrow" : "eachcol")(name[1:m, 1:n]) " *
        ".~ law` draws each slice from `Dirichlet(...)`, a simplex; got `$law`")
    (Distributions.Matrixvariate, Distributions.Continuous)
end

# The declared extents `(m, n)` of a matrix marker, from literals and data.
_brm_declared_matrix_size(target, op; prefix="BRM preparation") =
    Tuple(_brm_declared_vector_length(target, _brm_data_value(extent); prefix)
          for extent in getargs(op)[1:2])

# Evaluate a formula argument in Julia when it is data-only (literals, data columns, and
# calls over them); `nothing` when it involves a model quantity (a sampled declaration, a
# linear predictor, an assignment), which a backend then emits as an expression instead.
_brm_data_value(x::Real) = x
_brm_data_value(x::AbstractArray{<:Real}) = x
_brm_data_value(x::UniformScaling) = x
_brm_data_value(::Nothing) = nothing
_brm_data_value(_) = nothing
function _brm_data_value(x::NamedColumn)
    backing = parent(x)
    backing isa DataColumn ? parent(backing) : nothing
end
_brm_data_value(x::ExprColumn) = _brm_data_value(_brm_data_value, x)
function _brm_data_value(read, x::ExprColumn)
    args = map(read, getargs(x))
    any(isnothing, args) && return nothing
    kwargs = map(read, getkwargs(x))
    any(isnothing, values(kwargs)) && return nothing
    f = getf(x)
    # `x .* w` and `exp.(A)` are the plain nodes of `*` and `exp`.
    _brm_is_dotted(x) && isempty(kwargs) && _brm_is_elementwise_builtin(f) ?
        broadcast(f, args...) : f(args...; kwargs...)
end

# A field of a record of the data, `settings.n`, as `settings[1]`.
function _brm_data_value(read, x::ExprColumn{typeof(getproperty)})
    record, field = read(first(getargs(x))), last(getargs(x))
    record isa NamedTuple ? getproperty(record, field isa QuoteNode ? field.value : field) : nothing
end

# A column can supply new predictor rows and still belong to a prior
# fitted on the original rows. Live replay has the original inputs. A
# saved fit can supply the argument itself, e.g. mean(x) without x.
_brm_prior_data_value(x) = _brm_data_value(x)
_brm_prior_data_value(x::ExprColumn) = _brm_data_value(_brm_prior_data_value, x)
function _brm_prior_data_value(x::NamedColumn)
    value = _brm_data_value(x)
    value isa AbstractArray ? _brm_fit_input_source(name(x), value) : value
end
function _brm_prior_data_value(target, tag, arg)
    frozen = _brm_frozen_replay()
    frozen === nothing && return _brm_data_value(arg)
    key = (tag, target)
    frozen.fits !== nothing && haskey(frozen.fits, key) && return frozen.fits[key]
    _brm_prior_data_value(arg)
end

# A vector prior owns its axis. Its constructor's data are hyperparameters,
# not rows of a formula predictor (a covariance matrix has n² entries).
function _brm_parameter_length(column::NamedColumn)
    declaration = parent(column)
    declaration isa _BRMComponentInput && return (
        declaration.value isa NamedColumn ? _brm_parameter_length(declaration.value) : nothing)
    declaration isa ExprColumn{typeof(~)} || return nothing
    lhs, prior = getargs(declaration, 2)
    lhs isa NamedColumn && parent(lhs) isa MissingColumn && prior isa ExprColumn ||
        return nothing
    _brm_parameter_length(name(column), getf(prior), prior)
end
_brm_parameter_length(_target, _constructor, _prior) = nothing
_brm_parameter_length(target, ::typeof(_brm_vector_prior), prior) =
    _brm_declared_vector_length(target, _brm_data_value(first(getargs(prior))))
_brm_parameter_length(target, ::Type{<:MvNormal}, prior) =
    _brm_mvnormal_parts(target, prior; prefix="BRM preparation").n
function _brm_parameter_length(target, ::Type{<:Dirichlet}, prior)
    args = getargs(prior)
    length(args) == 2 && return _brm_declared_vector_length(target, _brm_data_value(first(args)))
    length(args) == 1 || return nothing
    alpha = only(args)
    alpha isa AbstractVector && return length(alpha)
    value = _brm_data_value(alpha)
    value isa AbstractVector ? length(value) : nothing
end
function _brm_declared_vector_length(target, value; prefix="BRM preparation")
    value isa Real && isinteger(value) && value >= 0 || error(
        "$prefix: `$target[1:n] .~ ...` needs a nonnegative integer length `n` " *
        "computed from literals and data; got `$value`.")
    Int(value)
end

# A component's argument written as an expression (`z ~ effects(n_groups - 1)`)
# reaches its body as an external value. Where such a value sizes a declaration
# and holds only literals and data, the declaration reads it as the data value
# it is, under the input's name, as it reads a plain argument (`effects(n)`).
# That serves every reader on both backends, and a replay's new value. An extent
# the readers can compute stays as written, and one holding a model value stays
# refused.
_brm_extent_value(x) = _brm_data_value(x)
_brm_extent_value(x::ExprColumn) = _brm_data_value(_brm_extent_value, x)
function _brm_extent_value(x::NamedColumn)
    backing = parent(x)
    backing isa _BRMComponentInput ? _brm_extent_value(backing.value) : _brm_data_value(x)
end
_brm_declared_extent_argument(x) = x
_brm_declared_extent_argument(x::AbstractColumn) =
    isnothing(_brm_data_value(x)) && !isnothing(_brm_extent_value(x)) ?
        _brm_bind_data_inputs(!isnothing, x) : x

# Bind the component inputs in `x` whose data value `binds` accepts.
_brm_bind_data_inputs(_binds, x) = x
function _brm_bind_data_inputs(binds, x::NamedColumn)
    parent(x) isa _BRMComponentInput || return x
    value = _brm_extent_value(x)
    binds(value) ? NamedColumn(name(x), DataColumn(value)) : x
end
function _brm_bind_data_inputs(binds, x::ExprColumn)
    bind(value) = _brm_bind_data_inputs(binds, value)
    _brm_respelled(x, map(bind, getargs(x))...; map(bind, getkwargs(x))...)
end
ExprColumn(marker::typeof(_brm_vector_prior), n, law) =
    _brm_spelled_column(marker, (_brm_declared_extent_argument(n), law), (;), 0x00)
ExprColumn(marker::_BRMMatrixMarker, m, n, law) = _brm_spelled_column(marker,
    (_brm_declared_extent_argument(m), _brm_declared_extent_argument(n), law), (;), 0x00)
ExprColumn(::Type{Dirichlet}, n, concentration) = _brm_spelled_column(Dirichlet,
    (_brm_declared_extent_argument(n), concentration), (;), 0x00)

# Julia broadcasting into a declared one-dimensional cell destination.
@_brm_source function _brm_cell_vector_arg(value, n::Integer)
    if typeof(value) <: Number
        result = fill(value, n)
    elseif typeof(value) <: AbstractVector && length(value) == n
        result = value
    elseif typeof(value) <: AbstractVector && length(value) == 1
        result = fill(value[1], n)
    else
        throw(DimensionMismatch("law argument does not broadcast to the declared cell vector"))
    end
    result
end

# `x ~ MvNormal(...)` on a non-data LHS declares a VECTOR PARAMETER (decision `187g4va`,
# 2026-09-16: the faithful Distributions.jl surface). The constructor shapes are
# Distributions.jl's, nothing invented on top of them; every backend reads them here:
#
#   MvNormal(mu, Σ::AbstractMatrix)   covariance
#   MvNormal(mu, Diagonal(v))         variances
#   MvNormal(mu, λ * I)               covariance λ·I
#   MvNormal(Σ)                       zero mean, covariance
#   MvNormal(mu, σ::Real)             standard deviation σ
#   MvNormal(mu, σ::AbstractVector)   standard deviations
#   MvNormal(n::Int, σ::Real)         zero mean, standard deviation σ
#
# (The three `σ` forms are deprecated constructors in Distributions.jl but keep their
# Distributions meaning here — a standard deviation — because `eps ~ MvNormal(zeros(T - 1), 1.0)`
# is the spelling a random walk wants.) The dimension `n` is fixed from a DATA-valued mean —
# a numeric vector, a data column, or a data-only formula expression such as
# `zeros(length(time) - 1)` evaluated in Julia at build time — from a data-valued vector /
# matrix scale, or from the integer form; a parameter-bearing mean with a scalar scale has no
# data-determinable size and is refused loudly. `mean` is `:zero`, a data vector, or `nothing`
# (parameter-bearing: `mean_arg` as written); `scale` is the data value, or `nothing` for a
# sampled scalar standard deviation (`scale_arg` as written).
function _brm_mvnormal_parts(target, op; prefix)
    args, kwargs = getargs(op), getkwargs(op)
    isempty(kwargs) || error(
        "$prefix: `$target ~ MvNormal(...)` takes no keywords, got ",
        "$(collect(keys(kwargs))). Bounds on a multivariate normal parameter are not supported.")
    length(args) in (1, 2) || error(
        "$prefix: `$target ~ MvNormal(...)` takes `MvNormal(mu, scale)`, `MvNormal(Σ)` or ",
        "`MvNormal(n, σ)`; got $(length(args)) positional arguments.")
    mu_arg, scale_arg = length(args) == 2 ? (args[1], args[2]) : (nothing, only(args))
    mu_val = _brm_prior_data_value(target, :mvnormal_mean, mu_arg)
    scale_val = _brm_prior_data_value(target, :mvnormal_scale, scale_arg)

    n = nothing
    if mu_arg === nothing || mu_val isa Integer
        mu_val isa Integer && (n = Int(mu_val))
        mu_val = :zero
    elseif mu_val isa AbstractVector{<:Real}
        n = length(mu_val)
    elseif mu_val !== nothing
        error("$prefix: `$target ~ MvNormal(...)` mean must be a vector, a data column, or the ",
              "integer dimension `MvNormal(n, σ)`; got $(typeof(mu_val)).")
    end
    scale_n = scale_val isa AbstractVector{<:Real} ? length(scale_val) :
              scale_val isa AbstractMatrix{<:Real} ? size(scale_val, 1) : nothing
    if isnothing(n)
        isnothing(scale_n) && error(
            "$prefix: the dimension of `$target ~ MvNormal(...)` must be determinable from data: ",
            "give a data-valued mean (a numeric vector, a data column, or a data-only expression ",
            "such as `zeros(length(t) - 1)`), a vector/matrix scale, or the integer form ",
            "`MvNormal(n, σ)`. A parameter-bearing mean with a scalar scale has no size.")
        n = scale_n
    elseif !isnothing(scale_n) && scale_n != n
        error("$prefix: `$target ~ MvNormal(...)` mean has length $n but the scale has size $scale_n.")
    end
    n >= 1 || error("$prefix: `$target ~ MvNormal(...)` dimension must be positive, got $n.")

    if scale_val isa Diagonal
        all(>(0), diag(scale_val)) || error(
            "$prefix: `$target ~ MvNormal(mu, Diagonal(v))` needs positive variances.")
    elseif scale_val isa AbstractMatrix{<:Real}
        size(scale_val, 1) == size(scale_val, 2) || error(
            "$prefix: `$target ~ MvNormal(mu, Σ)` needs a square covariance, got $(size(scale_val)).")
    elseif scale_val isa UniformScaling
        scale_val.λ > 0 || error("$prefix: `$target ~ MvNormal(mu, λ * I)` needs λ > 0.")
    elseif scale_val isa AbstractVector{<:Real}
        all(>(0), scale_val) || error(
            "$prefix: `$target ~ MvNormal(mu, σ)` needs positive standard deviations.")
    elseif scale_val isa Real
        scale_val > 0 || error("$prefix: `$target ~ MvNormal(mu, σ)` needs σ > 0, got $scale_val.")
    elseif scale_val !== nothing
        error("$prefix: `$target ~ MvNormal(...)` scale of type $(typeof(scale_val)) is not ",
              "supported; use a real or vector of standard deviations, `Diagonal(variances)`, ",
              "`λ * I`, or a covariance matrix.")
    end
    (; n, mean=mu_val, mean_arg=mu_arg, scale=scale_val, scale_arg)
end
