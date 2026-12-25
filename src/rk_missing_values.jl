# Missing covariates retain their subject rows. The design describes their
# geometry and fixed observed-only anchors; executable columns use completed
# model values. Missing entries remain missing in geometry, never fake data.
struct _RKMissingValueSpec
    source::Symbol
    observed::Symbol
    observed_rows::Symbol
    missing_rows::Symbol
    observed_component::Symbol
    # Each row's position in `vcat(observed_component, missing values)`.
    order::Symbol
    nmissing::Int
    distribution::_BRMPreparedExpr
    # Sample a standard normal draw per missing value and compute the value
    # from its law's location and scale, or its bound's support transform with
    # an exact pointwise density remainder (`completions=:noncentered`).
    noncentered::Bool
    # `nothing`, or the names of the free and grouped missing rows, the groups'
    # ends and residuals of `mi(x)::shares(total, rows)` (cell_total_coordinates.jl).
    totals::Union{Nothing,NamedTuple}
    # Bound placeholder for a bounded free entry's exact density remainder.
    free_weights::Union{Nothing,Symbol}
    # The entries of no group keep their law as written in a non-centered
    # completion: no likelihood term reads them (`_rk_written_completions`), so
    # they are a generated quantity, which the density remainder a non-centered
    # entry observes would make a parameter.
    free_written::Bool
end
_RKMissingValueSpec(source, observed, observed_rows, missing_rows, observed_component,
        order, nmissing, distribution, noncentered=false) =
    _RKMissingValueSpec(source, observed, observed_rows, missing_rows, observed_component,
        order, nmissing, distribution, noncentered, nothing, nothing, false)
# Whether the entries of no group are standard normal draws.
_rk_mi_free_noncentered(c::_RKMissingValueSpec) = c.noncentered && !c.free_written

function _rk_mi_predictor_plan(term::NamedColumn)
    operation = parent(term)
    operation isa ExprColumn && getf(operation) === (~) || return nothing
    _brm_missing_response_plan(first(getargs(operation)); prefix="RK backend")
end
_rk_mi_predictor_plan(_) = nothing

# Formula geometry needs the declared row axis, not a numerical evaluation at
# invented parameter values. Track pointwise assignment dependencies back to
# their actual data/observation axes; scalar sampled parents add no row axis.
_rk_model_value_axis(::Number, _context) = ()
_rk_model_value_axis(_value, _context=nothing) = nothing
# A row-less value may carry obligations discharged in the emitted graph.
# In particular, reducing an opaque array does not establish a data-row axis.
_rk_scalar_axis(axis) = axis == () ||
    axis isa NamedTuple && !haskey(axis, :source)
_rk_scalar_reductions(axis) = get(axis, :scalar_reductions, ())
_rk_scalar_reductions(::Tuple{}) = ()
function _rk_axis_reductions(axis, axes)
    proofs = Tuple(unique(Iterators.flatten(_rk_scalar_reductions(a) for a in axes)))
    isempty(proofs) ? axis : (; axis..., scalar_reductions=proofs)
end
# A walk through the definitions a value reads: the context it asks, and the
# axis of each declaration met so far.
struct _RKAxisWalk{C}
    context::C
    axes::_BRMDeclarationTable{Any}
end
_rk_model_value_axis(value::NamedColumn, context) =
    _rk_model_value_axis(value, _RKAxisWalk(context, _BRMDeclarationTable{Any}()))
_rk_model_value_axis(value::NamedColumn, walk::_RKAxisWalk) =
    get!(() -> _rk_model_value_axis(value, parent(value), walk), walk.axes, value)
function _rk_model_value_axis(value::NamedColumn, backing::DataColumn, _context)
    raw = parent(backing)
    raw isa _BRMAbsentResponse && return nothing
    raw isa Real && return ()
    raw isa AbstractVector{<:Union{Missing,Real}} || return nothing
    (source=name(value), nrows=length(raw))
end
function _rk_model_value_axis(value::NamedColumn, backing::ExprColumn{typeof(assign)}, walk)
    axis = _rk_model_value_axis(last(getargs(backing)), walk)
    # A range or concatenation can declare a new sequence, independent of
    # every input. Its assignment names that sequence for predictor geometry.
    axis !== nothing && !_rk_scalar_axis(axis) && axis.source === nothing ?
        (; axis..., source=name(value)) : axis
end
function _rk_model_value_axis(value::NamedColumn, backing::ExprColumn{typeof(~)}, walk)
    lhs, rhs = getargs(backing)
    completion = _brm_missing_response_plan(lhs; prefix="RK backend")
    completion === nothing || return (
        source=completion.source, nrows=length(completion.values))
    _brm_observation_name(lhs) === nothing || return _rk_model_value_axis(lhs, walk)
    _brm_prior_expression(rhs) && return (
        _brm_parameter_reference_axis(rhs) === :scalar ? () : nothing)
    rhs isa ExprColumn && getf(rhs) isa BRMComponent &&
        return _brm_component_output_axis(name(value), getf(rhs), rhs, walk)
    rhs isa ExprColumn{typeof(kernel)} &&
        return _rk_plate_offset_axis(value, rhs, walk)
    context = walk.context
    context === nothing && return nothing
    # Reuse the predictor's actual geometry, including declared consumers and
    # group rows. The number of group levels is a coefficient axis, not this
    # predictor's row axis; no parameter values are invented to resolve it.
    geometry = _rk_model_predictor_geometry(context.parent, context, name(value);
        available_predictors=Symbol[p.name for p in linear_predictors(context.parent)],
        tolerant_default=true)
    (; source=geometry.design.row_source, nrows=size(geometry.design.matrix, 1))
end
function _rk_model_value_axis(value::NamedColumn, ::MissingColumn, walk)
    # A name the model leaves unbound that is one of Base's exported real
    # constants (`π`, `ℯ`, `Inf`) is a scalar: the emitted source reads it by
    # that name, as `wave = cos.(2π .* month ./ 12)` does.
    _rk_base_real_constant(name(value)) && return ()
    context = walk.context
    context === nothing && return nothing
    producer = get(_brm_kernel_output_reads(context.parent), name(value), nothing)
    producer === nothing && return nothing
    declaration = _named_op(_brm_operation(context.parent, producer))
    _rk_plate_offset_axis(value, last(getargs(declaration)), walk)
end
_rk_model_value_axis(::NamedColumn, _backing, _context) = nothing
_rk_base_real_constant(name::Symbol) = isdefined(Base, name) &&
    Base.isexported(Base, name) && getfield(Base, name) isa Real

function _rk_plate_offset_axis(value, rhs, context)
    args = getargs(rhs)
    length(args) >= 2 || return nothing
    body, anchor = args[1:2]
    # Indexed outputs identify an authored `@plate`. Its first positional
    # witnesses the cell count (the loop's range anchor before response pruning).
    # The kernel planner validates that all retained inputs share that axis.
    # A legacy kernel's first input has no such meaning.
    isempty(_brm_inline_outputs(body)) && return nothing
    axis = if anchor isa NamedColumn && parent(anchor) isa DataColumn &&
            parent(parent(anchor)) isa AbstractVector
        (; source=name(anchor), nrows=length(parent(parent(anchor))))
    else
        _rk_model_value_axis(anchor, context)
    end
    (axis === nothing || _rk_scalar_axis(axis)) && return nothing
    # This is the cell axis, not the possibly flattened result axis. Offset
    # emission proves one real scalar per cell before using it as formula rows.
    (; axis..., scalar_cells=(name(value),))
end
# An undotted call is elementwise for the arithmetic, math and comparison heads.
# A dotted call `f.(x, y)` (`_BRMBroadcastCall`) applies `f` to each entry,
# whatever `f` is (`min.(day, n + 1)`, a caller's function), so it lies on its
# arguments' broadcast rows too; an `offset(...)` that writes one inline still
# checks its callables when it is emitted (`_rk_model_offset_expr`).
_rk_elementwise_call(callable) = haskey(_RK_DERIVED_BINOPS, callable) ||
    haskey(_RK_DERIVED_MATH, callable) || haskey(_RK_DERIVED_CMP, callable)
_rk_elementwise_call(::_BRMBroadcastCall) = true
# The builder has already selected a matrix-vector contraction (including
# its forward reads and fitted replay). Its result lies on the matrix rows,
# not the vector's coefficient/knots axis. Row scaling keeps a matrix shape
# and deliberately does not take this method.
function _rk_model_value_axis(value::ExprColumn{typeof(_brm_matvec)}, context)
    matrix, _ = getargs(value)
    matrix isa NamedColumn && parent(matrix) isa DataColumn || return nothing
    raw = parent(parent(matrix))
    raw isa AbstractMatrix{<:Real} || return nothing
    # A matrix operand makes a matrix, one value per row and column.
    _brm_quiet_probed_shape(value) isa Tuple{Int,Int} && return nothing
    (; source=name(matrix), nrows=size(raw, 1))
end
# Prefix scans preserve their vector's positions. Their values need not
# depend on just those positions (see the training calculation below).
function _rk_model_value_axis(value::ExprColumn{<:Union{typeof(cumsum),typeof(cumprod)}}, context)
    length(getargs(value)) == 1 && isempty(getkwargs(value)) || return nothing
    _sb_term_refs_mi(value) || return nothing
    axis = _rk_model_value_axis(only(getargs(value)), context)
    axis === nothing || _rk_scalar_axis(axis) ? nothing : axis
end

# Ordered concatenation creates its own rows. Count only known scalar cells
# and vectors, without probing a helper at invented parameter values.
function _rk_model_value_axis(value::ExprColumn{typeof(vcat)}, context)
    isempty(getkwargs(value)) || return nothing
    _sb_term_refs_mi(value) || return nothing
    n = 0
    for arg in getargs(value)
        axis = _rk_model_value_axis(arg, context)
        axis === nothing && return nothing
        (_rk_scalar_axis(axis) || isempty(get(axis, :scalar_cells, ()))) &&
            isempty(_rk_scalar_reductions(axis)) ||
            return nothing
        n += _rk_scalar_axis(axis) ? 1 : axis.nrows
    end
    (; source=nothing, nrows=n)
end

function _rk_model_value_axis(value::ExprColumn, context)
    getf(value) in _RK_ASSIGNMENT_REDUCTIONS && return _rk_reduction_axis(value, context)
    # A transform has one value per entry of its column.
    isnothing(_brm_transform_kind(getf(value))) || length(getargs(value)) != 1 ||
        return _rk_model_value_axis(only(getargs(value)), context)
    _rk_elementwise_call(getf(value)) && isempty(getkwargs(value)) ||
        return _rk_is_scalar_data_call(value) ? () : nothing
    axes = map(argument -> _rk_operand_axis(argument, context), getargs(value))
    any(isnothing, axes) && return nothing
    rows = filter(a -> !_rk_scalar_axis(a), axes)
    isempty(rows) && return _rk_axis_reductions((), axes)
    shape = Base.Broadcast.broadcast_shape(((row.nrows,) for row in rows)...)
    declaring = findfirst(row -> row.nrows == only(shape) && !haskey(row, :undeclared), rows)
    declaring === nothing && return nothing
    axis = rows[declaring]
    scalar_cells = Tuple(unique(Iterators.flatten(get(row, :scalar_cells, ()) for row in rows)))
    _rk_axis_reductions(isempty(scalar_cells) ? axis : (; axis..., scalar_cells), axes)
end
# The axis of an operand in row-by-row arithmetic. The length of a vector that a
# call on data alone returns (`cumsum(w)`, `M[:, 1]`) declares no rows, but the
# vector broadcasts against an operand that does: `lx .+ cumsum(w)` has `lx`'s rows.
function _rk_operand_axis(x, context)
    axis = _rk_model_value_axis(x, context)
    axis === nothing || return axis
    result = _rk_data_call_result(x)
    result isa Real ? () : result isa AbstractVector{<:Real} ?
        (; source=nothing, nrows=length(result), undeclared=true) : nothing
end
# A call on whole arrays that reads data alone (`dot(w, w)`, `M * w`), as the
# graph computes a data-only assignment (`_rk_lower_data_assignment`): its
# expression over the columns `names`, and the `call` it was written as. The value
# of an `ExprColumn` with this head is the expression's over its arguments' values.
struct _RKDataValue
    expression::Any
    names::Vector{Symbol}
    call::ExprColumn
end
_brm_data_call(call::_RKDataValue, args::Tuple, ::NamedTuple{()}) = _rk_eval_dotted(
    call.expression, Dict{Symbol,Any}(zip(call.names, args)), _RKDerivedSpec[], Dict{Symbol,Any}())
function _rk_data_value_call(x::ExprColumn)
    getf(x) isa _RKDataValue && return x
    _rk_reads_data_alone(x) || return nothing
    raw, written = Dict{Symbol,Any}(), _rk_base_constants(x)
    expression = _rk_lower_data_assignment(written, Dict{Symbol,Any}(),
        Dict{Symbol,Any}(), raw, Symbol[])
    names = sort!(collect(keys(raw)))
    ExprColumn(_RKDataValue(expression, names, written),
        (NamedColumn(key, DataColumn(raw[key])) for key in names)...)
end
_rk_reads_data_alone(_x) = true
_rk_reads_data_alone(x::ExprColumn) = isnothing(_brm_transform_kind(getf(x))) &&
    !_brm_is_term_head(getf(x)) && all(_rk_reads_data_alone, getargs(x)) &&
    all(_rk_reads_data_alone, values(getkwargs(x)))
function _rk_reads_data_alone(x::NamedColumn)
    backing = parent(x)
    backing isa ExprColumn{typeof(assign)} && return _rk_reads_data_alone(last(getargs(backing)))
    backing isa MissingColumn && return _rk_base_real_constant(name(x))
    backing isa DataColumn && !(parent(backing) isa _BRMAbsentResponse) &&
        _rk_mi_predictor_plan(x) === nothing
end
# `x` as written, with the names of Base's constants as their values.
_rk_base_constants(x) = x
_rk_base_constants(x::ExprColumn) = getf(x) isa _RKDataValue ? getf(x).call :
    _rk_map_arguments(_rk_base_constants, x)
function _rk_base_constants(x::NamedColumn)
    backing = parent(x)
    backing isa MissingColumn && return getfield(Base, name(x))
    backing isa ExprColumn{typeof(assign)} ? _rk_base_constants(last(getargs(backing))) : x
end
# What that call returns, or `nothing` for any other value.
_rk_data_call_result(_x) = nothing
_rk_data_call_result(x::NamedColumn) = parent(x) isa ExprColumn{typeof(assign)} ?
    _rk_data_call_result(last(getargs(parent(x)))) : nothing
function _rk_data_call_result(x::ExprColumn)
    call = _rk_data_value_call(x)
    call === nothing ? nothing :
        _brm_data_call(getf(call), map(a -> parent(parent(a)), getargs(call)), (;))
end
# One number adds no row axis.
_rk_is_scalar_data_call(x::ExprColumn) = _rk_data_call_result(x) isa Real
# A replay can know the entry type of an omitted response without knowing
# its length. This proves scalar reductions and scalar indexing, but gives
# no row count to a formula. A nested response can have vector entries.
_rk_absent_real_vector(_) = false
function _rk_absent_real_vector(column::NamedColumn)
    node = parent(column)
    if node isa ExprColumn{typeof(~)}
        lhs = first(getargs(node))
        lhs isa NamedColumn || return false
        node = parent(lhs)
    end
    node isa DataColumn && parent(node) isa _BRMAbsentResponse{<:Real}
end

# A whole-value reduction `sum(x)` (any `_RK_ASSIGNMENT_REDUCTIONS` callable:
# `mean`, `std`, `var`, `minimum`, `maximum`, `length`) is one scalar and adds
# no row axis, so `path .- sum(window .* path)` lies on `path`'s rows, as it
# does on SBBRMI. That holds when `x`'s axis is known: a scalar, data, a
# predictor, a gather or elementwise arithmetic over them. Plate cells not yet
# proven scalar (`scalar_cells`, `_rk_offset_scalar_cells!`) or a value of
# unknown provenance could hold vector-valued entries, whose reduction is a
# vector. Those require a scalar-result proof in the emitted graph before
# consuming the offset, rather than inventing values to probe their shape.
# `length(x)` is a scalar whatever `x` holds. A keyword (`dims=`) keeps
# an axis, and a dotted `sum.(x)` reduces each entry: neither is this rule.
function _rk_reduction_axis(value::ExprColumn, context)
    args = getargs(value)
    length(args) == 1 && isempty(getkwargs(value)) || return nothing
    (getf(value) === length || _rk_absent_real_vector(only(args))) && return ()
    axis = _rk_model_value_axis(only(args), context)
    if axis !== nothing && (_rk_scalar_axis(axis) || isempty(get(axis, :scalar_cells, ()))) &&
            isempty(_rk_scalar_reductions(axis))
        return ()
    end
    (; scalar_reductions=((scope=(), expression=_brm_prepare_expr(value)),))
end
# An explicit gather `x[idx]` lies on its index's rows, even when an opaque
# helper produced `x`. The authored index establishes the axis; neither the
# helper's inputs nor an evaluated output's length are a row declaration.
function _rk_model_value_axis(value::ExprColumn{typeof(getindex)}, context)
    args = getargs(value)
    length(args) == 2 && isempty(getkwargs(value)) || return nothing
    source, index = args
    if index isa ExprColumn && getf(index) in ((:), Base.vect)
        positions = _rk_data_call_result(index)
        positions isa AbstractVector{<:Integer} && !(eltype(positions) <: Bool) &&
            return (; source=nothing, nrows=length(positions))
    end
    axis = _rk_model_value_axis(index, context)
    if axis !== nothing && _rk_scalar_axis(axis)
        _rk_absent_real_vector(source) && return axis
        # Indexing an unknown array by a scalar does not prove its element is
        # scalar: it could select a whole vector-valued cell.
        source_axis = _rk_model_value_axis(source, context)
        source_axis === nothing && return nothing
        _rk_scalar_axis(source_axis) || isempty(get(source_axis, :scalar_cells, ())) || return nothing
        return _rk_axis_reductions(axis, (axis, source_axis))
    end
    axis
end

function _rk_named_model_population_column(term::NamedColumn, context)
    parent(term) isa DataColumn && return nothing
    axis = _rk_model_value_axis(term, context)
    (axis === nothing || _rk_scalar_axis(axis)) && return nothing
    # Only offset emission currently proves this conditional scalar-cell axis.
    isempty(get(axis, :scalar_cells, ())) || return nothing
    isempty(_rk_scalar_reductions(axis)) || return nothing
    label = name(term)
    # Missing geometry marks values unavailable until graph execution. It is
    # never bound as data: the term consumes the emitted assignment by name.
    (; label, effect_addresses=(label,), effect_block=label, source=axis.source,
        values=fill(missing, axis.nrows),
        preprocess=_BRMPopulationPreprocess(:model_value, nothing, term),
        runtime_expression=label)
end
_rk_named_model_population_column(_term, _context) = nothing

function _rk_model_population_column(term, context=nothing)
    inner = term
    kind = :model_value
    if term isa ExprColumn && getf(term) in (standardize, zscale, center)
        length(getargs(term)) == 1 && isempty(getkwargs(term)) || return nothing
        inner = only(getargs(term))
        kind = nameof(getf(term))
    end
    plan = _rk_mi_predictor_plan(inner)
    if plan === nothing
        kind === :model_value || return _rk_completed_transform_column(kind, inner, context)
        named = _rk_named_model_population_column(inner, context)
        return named === nothing ? _rk_completed_expression_column(inner, context) : named
    end
    label = kind === :model_value ? name(inner) : _brm_wrapper_col_name(kind, inner)
    raw = plan.values
    make_error = message -> ArgumentError("RK backend: missing covariate transform: $message")
    # A frozen replay fits the anchors to the training observations.
    observed = _rk_fit_observed_values(plan)
    fit = kind === :model_value ? nothing :
        _brm_fitted(Symbol(:observed_, kind), plan.source, plan.values) do values
            observations = Float64.(collect(skipmissing(values)))
            kind === :center ? (; mean=_brm_fit_mean_numeric(observations, :predictor,
                    :center, make_error), scale=1.0) :
                _brm_fit_zscale_numeric(observations, :predictor, make_error)
        end
    values = fit === nothing ? raw : (raw .- fit.mean) ./ fit.scale
    anchors = Expr(:call, :_brm_observed_values, plan.source, observed)
    expression = fit === nothing ? name(inner) :
        Expr(:call, :./,
            Expr(:call, :.-, name(inner),
                Expr(:_rk_data_preparation, :brm_covariate_mean, anchors)),
            kind === :center ? 1.0 :
                Expr(:_rk_data_preparation, :brm_covariate_sd, anchors))
    preprocess = _BRMPopulationPreprocess(kind,
        fit === nothing ? nothing : (fit.mean, fit.scale), inner)
    (; label, effect_addresses=(label,), effect_block=label,
        source=plan.source, values, preprocess, runtime_expression=expression)
end

# ---- formula terms computed from completed covariates --------------------------
#
# `standardize(x)` with `x = exp.(lx)` and `mi(lx) .~ ...`, `standardize(log(v))`,
# `log(v)`, and each of them as a random slope or an `&` operand. The graph
# computes the term's value from the completed values. A transform's anchors are
# fitted to the known outputs on the original training data, never to
# an imputed value: the rows and values SBBRMI fits
# (`_sb_mi_training_values`). The value's definition and the fit are written where
# a predictor's terms are planned (`_rk_model_column_value!`).

# The rows of `inner`, or `nothing` when it reads no completed covariate or
# has no known output rows.
function _rk_completed_row_axis(inner, context)
    _sb_term_refs_mi(inner) || return nothing
    axis = _rk_model_value_axis(inner, context)
    (axis === nothing || _rk_scalar_axis(axis) || axis.source === nothing) && return nothing
    isempty(get(axis, :scalar_cells, ())) && isempty(_rk_scalar_reductions(axis)) || return nothing
    axis
end

# A formula applies every call to each entry (`_brm_data_call`), where a model
# value reads a function without a dot as a call on whole arrays. The expression
# a term writes inline, with its calls spelled the way a model value spells them.
_rk_formula_value(x) = x
function _rk_formula_value(x::ExprColumn)
    f, args, kwargs = getf(x), map(_rk_formula_value, getargs(x)), map(_rk_formula_value, getkwargs(x))
    # A transform reads its whole column to fit its anchors.
    written = _rk_elementwise_call(f) || f === getindex || !isnothing(_brm_transform_kind(f)) ||
        _brm_is_whole_reduction(f, args, kwargs)
    ExprColumn(written ? f : _BRMBroadcastCall(f, nameof(f)), args...; kwargs...)
end

_rk_completed_expression_column(_term, _context) = nothing
function _rk_completed_expression_column(term::ExprColumn, context)
    f = getf(term)
    # Heads with a lowering of their own. A sampled coefficient times a column is
    # an assignment and no formula term (`_sb_predictor_term!`).
    f isa Function || return nothing
    (_brm_is_term_head(f) || !isnothing(_brm_transform_kind(f)) ||
        f in (&, |, ~, factor, offset)) && return nothing
    f === (*) && _sb_term_refs_param(term) && return nothing
    value = _rk_formula_value(term)
    axis = _rk_completed_row_axis(value, context)
    axis === nothing && return nothing
    label = _brm_expression_col_name(term)
    (; label, effect_addresses=(label,), effect_block=label, source=axis.source,
        values=fill(missing, axis.nrows),
        preprocess=_BRMPopulationPreprocess(:model_value, nothing, term),
        runtime_expression=Expr(:_rk_completed_term, nothing, value, nothing))
end

function _rk_completed_transform_column(kind::Symbol, inner, context)
    _sb_term_refs_mi(inner) || return nothing
    term = _brm_generated_term(kind, inner)
    value = _rk_formula_value(inner)
    axis = _rk_completed_row_axis(value, context)
    axis === nothing && _rk_no_observed_rows(term)
    label = _brm_wrapper_col_name(kind, inner)
    twin = _rk_observed_twin(label, term, inner, value, context)
    observed = twin.observed
    make_error = message -> ArgumentError("RK backend: missing covariate transform: $message")
    fit = _brm_fitted_value(_rk_observed_fit_key(kind, inner)...) do
        kind === :center ? (; mean=_brm_fit_mean_numeric(observed, :predictor,
                :center, make_error), scale=1.0) :
            _brm_fit_zscale_numeric(observed, :predictor, make_error)
    end
    values = (_sb_mi_training_values(twin.value) .- fit.mean) ./ fit.scale
    (; label, effect_addresses=(label,), effect_block=label, source=axis.source, values,
        preprocess=_BRMPopulationPreprocess(kind, (fit.mean, fit.scale), inner),
        runtime_expression=Expr(:_rk_completed_term, kind, value, twin))
end

_rk_no_observed_rows(term) = throw(ArgumentError(
    "RK backend: `$term` cannot fit its anchors to observed rows: a value it reads is " *
    "not computed row by row and has no supported training calculation. For a " *
    "vector returned by a helper, declare its rows with an explicit index, e.g. " *
    "`a = f(lx)` followed by `x = a[pos]`"))

# The key a transform's observed-only fit is recorded under: a completed
# covariate's column, or the term's label.
function _rk_observed_fit_key(kind::Symbol, inner)
    plan = _rk_mi_predictor_plan(inner)
    Symbol(:observed_, kind), plan === nothing ? _brm_wrapper_col_name(kind, inner) : plan.source
end

# What the anchors of `term`, a transform of `inner`, are fitted to: its value
# over the original training columns (`_brm_fit_input_source`), wherever the
# output is known. Pointwise expressions can first select the known rows.
# Whole-array calls must see the gaps in the original sequence.
function _rk_observed_twin(label::Symbol, term, inner, value, context)
    whole = Ref(false)
    expanded = _rk_data_value(value, term, whole)
    # Keep assignment boundaries for whole-array calls: a formula call
    # broadcasts, whereas an assignment calls the function on the vector.
    whole[] || (value = expanded)
    columns = _rk_raw_data_columns!(Dict{Symbol,Any}(), value)
    training = Dict{Symbol,Any}(key => _brm_fit_input_source(key, column) for (key, column) in columns)
    values = _sb_mi_training_values(value, (; training...))
    values isa AbstractVector && all(x -> x isa Union{Missing,Real}, values) ||
        throw(ArgumentError("RK backend: `$term` needs one real value per predictor row " *
            "or a missing training entry"))
    stem = Symbol(inner isa NamedColumn ? name(inner) : label, :_observed)
    observed = Float64.(collect(skipmissing(values)))
    data = Dict{Symbol,Any}()
    completed = Dict{Symbol,Vector{Bool}}()
    if whole[]
        # A gather outside a scan selects its outputs. Pushing that gather
        # through the call would change prefixes, repetitions and their order.
        raw = _rk_training_column(_rk_base_constants(expanded), data, completed, training)
        call = _rk_lower_data_assignment(raw, Dict{Symbol,Any}(), Dict{Symbol,Any}(),
            data, Symbol[])
        expression = Expr(:_rk_data_preparation, :brm_observed_outputs, call)
        return (; stem, value, observed, data, expression, completed, rows=nothing)
    end
    rows = Symbol(stem, :_rows)
    expression = _rk_observed_entries(value, _rk_data_leaf!(data, rows, findall(!ismissing, values)),
        data, completed, training, context)
    (; stem, value, observed, data, expression, completed, rows)
end

_rk_eval_data_preparation(::Val{:brm_training_covariate}, values, present) =
    ifelse.(present, values, missing)
_rk_eval_data_preparation(::Val{:brm_observed_outputs}, values) =
    Float64.(collect(skipmissing(values)))

# `x` as one expression over data and completed covariates, through the
# assignments it reads. An observed response is the data its likelihood
# conditions on.
_rk_data_value(x, _term, _whole) = x
function _rk_data_value(x::ExprColumn, term, whole)
    f = getf(x)
    # `x[i]` at one position (`w[2]`) is no gather onto rows (`_brm_data_call`).
    gather = f === getindex && length(getargs(x)) == 2 && !_rk_scalar_axis(
        something(_rk_model_value_axis(last(getargs(x)), nothing), (; nrows=0)))
    if !(_rk_elementwise_call(f) || gather || _brm_is_whole_reduction(f, getargs(x), getkwargs(x)))
        data = _rk_data_value_call(x)
        data === nothing || return data
        (f === _brm_matvec || !isnothing(_brm_transform_kind(f))) && _rk_no_observed_rows(term)
        whole[] = true
    end
    _rk_map_arguments(a -> _rk_data_value(a, term, whole), x)
end
function _rk_data_value(x::NamedColumn, term, whole)
    (parent(x) isa DataColumn || _rk_mi_predictor_plan(x) !== nothing) && return x
    rhs = _sb_mi_assignment_rhs(x)
    isnothing(rhs) || return _rk_data_value(rhs, term, whole)
    parent(x) isa MissingColumn && _rk_base_real_constant(name(x)) && return getfield(Base, name(x))
    op = parent(x)
    if op isa ExprColumn && getf(op) === (~)
        lhs = first(getargs(op))
        lhs isa NamedColumn && parent(lhs) isa DataColumn && return lhs
    end
    throw(ArgumentError("RK backend: `$term` cannot fit its anchors to observed data: " *
        "it reads `$(name(x))`, which the model samples or computes from a sampled value"))
end
_rk_map_arguments(f, x::ExprColumn) = ExprColumn(getf(x), map(f, getargs(x))...; map(f, getkwargs(x))...)
_rk_data_leaf!(data, key::Symbol, value) = (data[key] = value; NamedColumn(key, DataColumn(value)))

# `x` (`_rk_data_value`) over whole training columns.
_rk_training_column(x, _data, _completed, _training) = x
_rk_training_column(x::ExprColumn, data, completed, training) =
    _rk_map_arguments(a -> _rk_training_column(a, data, completed, training), x)
function _rk_training_column(x::NamedColumn, data, completed, training)
    plan = _rk_mi_predictor_plan(x)
    plan === nothing && return _rk_data_leaf!(data, name(x), training[name(x)])
    values, present = _rk_presence_columns(training[plan.source])
    completed[plan.source] = present
    _rk_data_leaf!(data, plan.source, values)
end

# The entries of `x` (`_rk_data_value`) at the row positions `index`.
function _rk_observed_entries(x, index, data, completed, training, context)
    axis = _rk_operand_axis(x, context)
    data_alone = !_sb_term_refs_mi(x)
    # A number, and data with one entry, broadcast over the rows.
    single = axis !== nothing && (_rk_scalar_axis(axis) || data_alone && axis.nrows == 1)
    if single || x isa NamedColumn || data_alone
        whole = _rk_training_column(x, data, completed, training)
        return single ? whole : ExprColumn(getindex, whole, index)
    end
    entries(a, at=index) = _rk_observed_entries(a, at, data, completed, training, context)
    getf(x) === getindex || return _rk_map_arguments(entries, x)
    source, position = getargs(x)
    entries(source, entries(position))
end

# The definition of a model column, by name: a completed covariate or model value,
# a transform of one, or a term computed from completed covariates. An `&` operand
# (`staged`) keeps a name of its own under the same label, as a data operand does
# (`_rk_derived_column`).
function _rk_model_column_value!(column, target::Symbol, data::AbstractDict,
        columns::Dict{Symbol,AbstractVector}, derived::Vector{_RKDerivedSpec},
        taken::Set{Symbol}; staged::Bool=false)
    expression = column.runtime_expression
    value = Meta.isexpr(expression, :_rk_completed_term) ?
        _rk_completed_term!(expression.args..., column, target, data, columns, derived, taken) :
        _rk_fit_observed_anchors!(expression, derived, columns, taken)
    value isa Symbol && return value
    label = column.label
    definition = staged ? _rk_staged_name!(derived, taken, columns, value,
        _rk_derived_hint(value), label) : label
    _rk_push_derived!(derived, definition, value, label, target)
end

function _rk_completed_term!(kind, value, twin, column, target::Symbol, data::AbstractDict,
        columns, derived, taken)
    label, inner = column.label, column.preprocess.raw_ref
    term = kind === nothing ? inner : _brm_generated_term(kind, inner)
    label in taken && !haskey(data, label) &&
        _brm_generated_name_taken("RK backend", label, term)
    completed = _rk_completed_value!(value, target, data, columns, derived, taken)
    definition = kind === nothing ? completed :
        _rk_transform_defexpr(getfield(@__MODULE__, kind), completed,
            _rk_observed_twin!(twin, target, columns, derived, taken))
    any(spec -> spec.label === label && spec.expression != definition, derived) &&
        _brm_generated_name_shared("RK backend", label, term)
    definition
end

# `x` with each transform of a completed covariate it reads (`standardize(x)[g]`,
# `offset(standardize(x))`) as the name of a definition of its own.
_rk_named_transforms!(x, _args...) = x
function _rk_named_transforms!(x::ExprColumn, target, data, columns, derived, taken, context)
    _sb_term_refs_mi(x) || return x
    isnothing(_brm_transform_kind(getf(x))) && return _rk_map_arguments(
        a -> _rk_named_transforms!(a, target, data, columns, derived, taken, context), x)
    column = _rk_model_population_column(x, context)
    NamedColumn(_rk_model_column_value!(column, target, data, columns, derived, taken;
        staged=true), x)
end

# `value` over the completed values, which it reads by name. While it is lowered,
# a placeholder of its shape stands in for each model value.
_rk_completed_value!(value::NamedColumn, _target, _data, _columns, _derived, _taken) = name(value)
function _rk_completed_value!(value, target, data, columns, derived, taken)
    value = _rk_named_transforms!(value, target, data, columns, derived, taken, nothing)
    shapes, models = Dict{Symbol,Any}(data), Set{Symbol}()
    shaped(x) = x
    shaped(x::ExprColumn) = _rk_map_arguments(shaped, x)
    function shaped(x::NamedColumn)
        parent(x) isa DataColumn && return x
        push!(models, name(x))
        axis = _rk_operand_axis(x, nothing)
        _rk_data_leaf!(shapes, name(x), axis !== nothing && _rk_scalar_axis(axis) ? 1.0 : [1.0])
    end
    lowered, _ = _rk_lower_data_expr(shaped(value), target, "term `$value`", shapes,
        columns, derived, taken)
    foreach(key -> delete!(columns, key), models)
    _rk_cross_derived_refs!(lowered, data, columns)
    lowered
end

# The fit-role twin of a transform's inner value (`_rk_observed_twin`): a named
# definition over fit-role inputs, so a frozen `reprocess` keeps the training
# anchors and a data-free replay finds its fit by name.
function _rk_observed_twin!(twin, target::Symbol, columns, derived, taken)
    label = _rk_fit_label(twin.stem)
    for spec in derived
        spec.label === label && return spec.name
    end
    # Share a concrete numeric input with pointwise transforms. Only a
    # whole-array call needs the presence mask to restore missing entries.
    restore = Dict{Symbol,Expr}()
    for source in sort!(collect(keys(twin.completed)))
        input = _rk_fit_input!(derived, columns, taken, source, twin.data[source])
        twin.rows === nothing || continue
        present = _rk_fit_input!(derived, columns, taken, Symbol(source, "#present"),
            twin.completed[source]; hint=Symbol(source, :_present))
        restore[input] = Expr(:_rk_data_preparation, :brm_training_covariate, input, present)
    end
    twin.rows === nothing || _rk_fit_input!(derived, columns, taken, twin.rows, twin.data[twin.rows])
    # The lowered value reads the data by name. Only its twin is a definition.
    staged = copy(derived)
    lowered = twin.rows === nothing ? twin.expression : first(_rk_lower_data_expr(
        twin.expression, target, "transform anchors", twin.data, copy(columns), staged, taken))
    planned = length(staged)
    expression = _rk_fit_twin_expression!(lowered, staged, columns, taken, twin.data)
    isempty(restore) || (expression = _rk_rename_symbols(expression, restore))
    append!(derived, staged[planned+1:end])
    fit = _rk_fit_name!(derived, columns, taken, twin.stem)
    push!(derived, _RKDerivedSpec(fit, expression, label))
    _rk_verify_derived_values!(fit, twin.observed, twin.stem, target,
        Dict{Symbol,Any}(), derived; origin="the observed training")
    fit
end

# The observed values a completed covariate's anchors are fitted to: the bound
# column's, or the training column's on a frozen replay (`_brm_fit_input_source`).
_rk_fit_observed_values(plan) =
    Float64.(collect(skipmissing(_brm_fit_input_source(plan.source, plan.values))))

# A completed covariate's anchors read a fit-role input holding those observed
# values (`_rk_fit_input!`), so a frozen `reprocess` keeps the training
# anchors. Replaces the planning marker `_brm_observed_values(source, values)`.
function _rk_fit_observed_anchors!(value::Expr, derived, columns, taken)
    if Meta.isexpr(value, :call, 3) && first(value.args) === :_brm_observed_values
        _, source, observed = value.args
        return _rk_fit_input!(derived, columns, taken, Symbol(source, :_observed), observed)
    end
    Expr(value.head, map(arg -> _rk_fit_observed_anchors!(arg, derived, columns, taken),
        value.args)...)
end
_rk_fit_observed_anchors!(value, _derived, _columns, _taken) = value

# The marker is planning metadata, resolved to the actual packed observation
# port before source is lowered. Its mean/std remain executable graph math.
function _rk_observed_anchor_source(value::Expr, observations)
    if Meta.isexpr(value, :call, 2) && first(value.args) === :_brm_observed_values
        return observations[value.args[2]]
    end
    args = map(arg -> _rk_observed_anchor_source(arg, observations), value.args)
    all(i -> args[i] === value.args[i], eachindex(args)) ? value : Expr(value.head, args...)
end
_rk_observed_anchor_source(value, _observations) = value

function _rk_model_population_columns(term; cellmeans=false, context=nothing)
    # An offset of a model value is a coefficient-free graph summand
    # (`_rk_model_offset_spec`): it adds no design column.
    term isa ExprColumn && getf(term) === offset && length(getargs(term)) == 1 &&
        _rk_offset_is_summand(only(getargs(term))) && return ()
    cellmeans |= _rk_cell_product(term)
    _rk_completed_interaction(term) && return _rk_model_interaction_columns(term,
        operand -> _rk_model_population_columns(operand; cellmeans, context))
    column = _rk_model_population_column(term, context)
    column === nothing ? _brm_design_columns(term; cellmeans) : (column,)
end

# A product of several categorical columns has one coefficient per cell here
# (`_rk_gate_cover_identified!`), where the shared design has contrasts.
_rk_cell_product(term) = term isa ExprColumn && getf(term) === (&) &&
    length(_brm_product_names(term).categorical) > 1

# An `&` term that reads a completed covariate: its geometry takes each operand's
# model columns.
_rk_completed_interaction(term) =
    term isa ExprColumn && getf(term) === (&) && _sb_term_refs_mi(term)
function _rk_model_interaction_columns(term, operand_columns)
    args = getargs(term)
    length(args) == 2 || return nothing
    left, right = map(operand_columns, args)
    (isnothing(left) || isnothing(right) ||
        any(c -> isnothing(c.source), (left..., right...))) && return nothing
    Tuple(_brm_interaction_population_column(l, r) for l in left for r in right)
end

function _rk_model_random_effect_columns(term; cellmeans=false, context)
    _rk_completed_interaction(term) && return _rk_model_interaction_columns(term,
        operand -> _rk_model_random_effect_columns(operand; context))
    column = _rk_model_population_column(term, context)
    column === nothing ? _brm_random_effect_columns(term; cellmeans) : (column,)
end

# The rows of a predictor's first `offset(...)` of a row-aligned model value.
# Such an offset adds no design column, yet it states the predictor's rows:
# the offset-only planner reads them (`_rk_plan_offset_only_predictor`), and a
# predictor with coefficients falls back to them when it has no data column,
# group or observed response of its own.
Base.@nospecializeinfer function _rk_model_offset_row_axis(@nospecialize(brmi::BRMI), context, target)
    op = linear_predictor_op(brmi, target)
    isnothing(op) && return nothing
    for term in _brm_additive_terms(last(getargs(op, 2)))
        term isa ExprColumn && getf(term) === offset && length(getargs(term)) == 1 || continue
        inner = only(getargs(term))
        _rk_offset_is_summand(inner) || continue
        axis = _rk_model_value_axis(inner, context)
        axis === nothing || _rk_scalar_axis(axis) || axis.source === nothing || return axis
    end
    nothing
end

Base.@nospecializeinfer function _rk_model_predictor_geometry(@nospecialize(brmi::BRMI), context, target; kwargs...)
    data = copy(context.data)
    # An `mi(...)` observation column never reaches the materialized data, yet
    # it alone sizes an intercept-only predictor its likelihood reads
    # (`log(sigma) ~ 1`). As for a modeled covariate below, that row axis is
    # metadata, not executable values.
    source = get(context.target_obs, target, nothing)
    rows = isnothing(source) ? nothing : _brm_skipped_observation_rows(context, source)
    isnothing(rows) || haskey(data, source) || (data[source] = Base.OneTo(rows))
    geometry_context = _BRMBackendContext(context.parent, data, context.prepass,
        context.target_obs, context.target_axes, context.term_priors,
        context.group_declarations)
    function population_columns(term; cellmeans=false)
        columns = _rk_model_population_columns(term; cellmeans, context=geometry_context)
        if columns !== nothing
            for column in columns
                column.source === nothing && continue
                # A wholly modeled covariate has no materialized source.
                # Its declared row axis is metadata, not executable values.
                haskey(data, column.source) ||
                    (data[column.source] = Base.OneTo(length(column.values)))
            end
        end
        columns
    end
    function fallback_row_source()
        axis = _rk_model_offset_row_axis(geometry_context.parent, geometry_context, target)
        isnothing(axis) && return nothing
        # As for a modeled covariate above, the rows are metadata.
        haskey(data, axis.source) || (data[axis.source] = Base.OneTo(axis.nrows))
        axis.source
    end
    _brm_prepare_predictor_geometry(brmi, geometry_context, target; kwargs...,
        fallback_row_source, population_columns,
        random_effect_columns=(term; cellmeans=false) ->
            _rk_model_random_effect_columns(term; cellmeans, context=geometry_context),
        prepare_term=_rk_prepare_term)
end

# RK evaluates every HSGP basis in its graph (`brm_hsgp_basis_graph`,
# `brm_hsgp_periodic_basis`); its planner reads a term's fits, floor and
# options, so it prepares the term without evaluating a basis.
_rk_prepare_term(term, target, context) = _brm_prepare_term(term, target, context)
_rk_prepare_term(term::ExprColumn{typeof(hsgp)}, target, context) =
    _brm_prepare_term(term, target, context; basis=_brm_hsgp_basis_geometry)
_rk_prepare_term(term::ExprColumn{typeof(gmrf)}, target, context) =
    _brm_prepare_term(term, target, context; geometry=false)

# A completed column is absent from the ordinary data table. A named
# transform such as `lv = log.(v)` can therefore arrive as a scalar even
# when it has one entry per row of `mi(v)`. Recover only a proven row axis
# for a direct law argument. Reductions and scalar indices stay shared.
function _rk_mi_argument(value, plan, context)
    value isa _BRMPreparedRef && value.axis === :scalar || return value
    _brm_has_operation(context.parent, value.name) || return value
    axis = _rk_model_value_axis(_brm_operation(context.parent, value.name), nothing)
    (axis === nothing || _rk_scalar_axis(axis)) && return value
    isempty(get(axis, :scalar_cells, ())) && isempty(_rk_scalar_reductions(axis)) || return value
    _brm_skipped_observation_rows(context, axis.source) === nothing && return value
    axis.nrows == 1 && return value
    axis.nrows == length(plan.values) || throw(DimensionMismatch(
        "RK backend: argument `$(value.name)` has $(axis.nrows) rows for " *
        "`mi($(plan.source))` with $(length(plan.values)) rows"))
    _BRMPreparedRef(value.name, :observation)
end

# A distribution parameter on the response row axis is gathered separately
# for observed and missing rows. Scalar parameters retain scalar broadcasting.
_rk_mi_gather(value, _rows) = value
function _rk_mi_gather(value::_BRMPreparedRef, rows)
    value.axis in (:observation, :observation_row) || return value
    indices = rows isa Symbol ? _BRMPreparedRef(rows, :whole) : rows
    _BRMPreparedExpr(getindex, (value, indices), (;))
end
function _rk_mi_gather(value::_BRMPreparedExpr, rows)
    # `v[i]` has the rows of its index `i`: gather `i`, never `v`, whose rows
    # can be another response's (`y`'s `mu` in `mi(c) .~ Normal.(mu[i], s)`).
    value.callable === getindex && length(value.args) == 2 &&
        return _BRMPreparedExpr(getindex,
            (first(value.args), _rk_mi_gather(last(value.args), rows)), value.kwargs)
    _BRMPreparedExpr(value.callable,
        map(argument -> _rk_mi_gather(argument, rows), value.args),
        map(argument -> _rk_mi_gather(argument, rows), value.kwargs))
end

# The two concretely typed columns an `mi()` column is bound as: its values,
# with `one(T)` where an entry is missing, and its presence mask. RK types
# every bound value, and a `Vector{Union{Missing,T}}` is not concretely typed
# (snag mi-raw-columns-r-2b85d8f9). This is the binding RKPPL owns for a
# missing observation (rkppl-use §1, "Missing observations"); the graph reads
# an entry only where its mask is `true`, so the filled value is never read.
function _rk_presence_columns(raw::AbstractVector)
    T = nonmissingtype(eltype(raw))
    # An all-`missing` column carries no numeric type.
    T === Union{} && (T = Float64)
    T[ismissing(x) ? one(T) : x for x in raw], Bool[!ismissing(x) for x in raw]
end

# Every `mi()` response states its completion, whether or not another statement
# reads the completed column: ReactiveKernelsPPL's activity analysis decides
# what the fit samples of it. Missing entries under a normalized law that no
# likelihood term reads are a generated quantity; grouped entries and entries
# under an unnormalized law have a density and no generator, and stay
# parameters.
function _rk_prepare_missing_value!(columns, taken, observation, completions, derived, context)
    plan = observation.missing_response
    plan === nothing && return observation
    law = _rk_lower_completion_law(observation.distribution)
    distribution = _BRMPreparedExpr(law.callable,
        map(arg -> _rk_mi_argument(arg, plan, context), law.args), law.kwargs)
    F = distribution.callable
    F isa Type && F <: Distribution{<:Any,Discrete} && error(
        "RK backend: response `$(observation.name)` `mi()` needs a continuous " *
        "law (SBBRMI admits the same shapes); `$F` is discrete")
    _rk_validate_lower_completion(plan, distribution, columns)
    _brm_lower_family(distribution.callable) || _brm_validate_positive_residuals(plan)
    observation.modifier === nothing || _brm_lower_family(distribution.callable) || error(
        "RK backend: missing response `$(observation.name)` with response modifiers requires a supported completion law")
    observed = _rk_ast_fresh_name(string(plan.source, "_obs"), taken)
    jobs = _rk_ast_fresh_name(string("Jobs_", plan.source), taken)
    raw = _rk_ast_fresh_name(string(plan.source, "_raw"), taken)
    present = _rk_ast_fresh_name(string(plan.source, "_present"), taken)
    columns[raw], columns[present] = _rk_presence_columns(plan.values)
    columns[observed], columns[jobs] = plan.observed_values, plan.observed_indices
    push!(derived, _RKDerivedSpec(observed,
        Expr(:_rk_data_preparation, :brm_covariate_observed, raw, present), observed))
    push!(derived, _RKDerivedSpec(jobs,
        Expr(:_rk_data_preparation, :brm_covariate_observed_rows, present), jobs))
    delete!(columns, plan.source)
    delete!(columns, observation.name)
    grouped = _brm_mi_grouped(plan.totals)
    jmis = _rk_ast_fresh_name(string("Jmis_", plan.source), taken)
    component = _rk_ast_fresh_name(string(plan.source, "_observed_component"), taken)
    order = _rk_ast_fresh_name(string(plan.source, "_order"), taken)
    # Row partitions describe the declared covariate geometry. The
    # observed contribution and each row's position are graph values.
    columns[jmis] = plan.missing_indices
    totals = grouped ? _rk_prepare_missing_totals!(columns, taken, derived,
        observation, plan, (raw, present)) : nothing
    push!(derived, _RKDerivedSpec(jmis, grouped ?
        Expr(:_rk_data_preparation, :brm_covariate_total_rows, raw, present,
            totals.inputs...) :
        Expr(:_rk_data_preparation, :brm_covariate_missing_rows, present), jmis))
    # As for the shares weights, a submodel may observe only an argument
    # bound to data. The missing/free row indices are data preparations,
    # so they cannot double as the observation's placeholder. Every law
    # but a location-scale one observes its free entries' density
    # remainder when non-centered (`_rk_mi_free_part`).
    nfree = totals === nothing ? length(plan.missing_indices) :
        length(columns[totals.free_rows])
    free_weights = if !_rk_location_scale_law(distribution) && nfree > 0
        name = _rk_ast_fresh_name(string(plan.source, "_free_weights"), taken)
        columns[name] = zeros(nfree)
        name
    else
        nothing
    end
    push!(completions, _RKMissingValueSpec(plan.source, observed,
        jobs, jmis, component, order, length(plan.missing_indices),
        distribution, false, totals, free_weights, false))
    _BRMPreparedObservation(observed, observation.lhs,
        _rk_mi_gather(distribution, jobs), plan.observed_values,
        nothing, observation.weight, nothing)
end

# The data of a completion's group totals: the three columns bound under
# fresh names, and the free and grouped rows, ends and residuals as data
# preparations from them and the completed column's values and presence
# (`brm_covariate_total_*`), so a replay recomputes them from its own data.
function _rk_prepare_missing_totals!(columns, taken, derived, observation, plan, presence)
    spec = _brm_mi_totals_spec(observation.lhs; prefix="RK backend")
    inputs = map((:group, :cells, :total)) do key
        name = _rk_ast_fresh_name(string(plan.source, "_shares_", key), taken)
        columns[name] = getproperty(spec, key).values
        name
    end
    layout = _brm_totals_layout(map(name -> columns[name], presence)...,
        spec.group.values, spec.cells.values, spec.total.values)
    names = map((free_rows=(:free, :brm_covariate_total_free_rows),
            grouped_rows=(:grouped, :brm_covariate_total_grouped_rows),
            ends=(:ends, :brm_covariate_total_ends),
            residuals=(:residuals, :brm_covariate_total_residuals),
            coordinates=(:coordinates, :brm_covariate_total_coordinates))) do (field, recipe)
        name = _rk_ast_fresh_name(string(plan.source, "_shares_", field), taken)
        columns[name] = getproperty(layout, field)
        push!(derived, _RKDerivedSpec(name,
            Expr(:_rk_data_preparation, recipe, presence..., inputs...), name))
        name
    end
    # The placeholder a non-centered completion's groups observe is bound data:
    # a submodel observes only an argument bound to a data column.
    weights = _rk_ast_fresh_name(string(plan.source, "_shares_weights"), taken)
    columns[weights] = layout.weights
    merge(names, (; weights, inputs))
end

# Emits the completion block and returns one entry per part holding sampled
# coordinates (the missing entries; with group totals the free entries, then
# the grouped entries' shares), or `nothing` when nothing is missing. Each
# entry is `(; sampled, standardized)`: the block local holding the part's
# coordinates (`y_mis`, `z_mis` when non-centered, `y_free` / `y_shares` with
# group totals), and, for a part standardized by its law's location and scale,
# the locals of the location, the scale and the value
# (`_rk_emit_standardized!`), else `nothing`.
#
# With a law registry (`laws`), a non-centred location-scale completion is
# stated as its law, the centred `y_mis[axes(rows, 1)] .~ Normal.(…)` (or
# `LogNormal.(…)`) that `completions = :centered` emits, and its standardized
# spelling (`_rk_emit_standardized!`) is recorded as the definition's standard
# overlay, which the backend merges in (`_rk_law_overlay`).
function _rk_emit_missing_value!(definitions, statements, bindings, taken, completion;
        collection_cell=false, laws=nothing)
    geometry = _rk_ast_statistical_call!(definitions, taken,
        :brm_covariate_geometry, completion.observed, completion.observed_rows,
        completion.missing_rows; kernel=true)
    push!(statements, Expr(:(=), Expr(:tuple, completion.observed_component,
        completion.order), geometry))
    # A complete column emits the same program, its missing block over an
    # empty row axis, so its missing count is data: a fit and a design
    # without missing entries (a forecast) share one program, and a module
    # emitted for one binds the other (user principle `0ikeidi`).
    completion.totals === nothing ||
        return _rk_emit_missing_totals!(definitions, statements, bindings, taken, completion;
            laws)
    # One block, as StanBlocks' `_sb_mi_response`: the missing entries with
    # their law, completed onto the covariate's original row axis. The
    # declared dimensions belong to the missing-row axis; unlike an
    # observation broadcast, the statement samples that independent array.
    part = _rk_mi_free_part(bindings, taken, completion, completion.missing_rows)
    block = _rk_block_body(part.reads)
    observed = _rk_block_argument!(block, :observed, completion.observed_component)
    rows = _rk_block_argument!(block, :rows, completion.missing_rows)
    order = _rk_block_argument!(block, :order, completion.order)
    overlay = laws !== nothing && part.noncentered && !part.bounded ? Any[] : nothing
    # A sized draw in a plate cell uses a 1:n range. Its length is the
    # member's own missing count, including zero.
    extent = collection_cell ? :(1:length($rows)) : :(axes($rows, 1))
    entry, missing = _rk_emit_mi_free!(definitions, taken, block, part, extent;
        draws=:z_mis, value=:y_mis, overlay)
    # Completion is a whole covariate value on its original row axis. Keep
    # its gather in an explicit graph when downstream likelihoods have
    # different observation axes, rather than inferring a scalar recipe; an
    # observed row gathers its observed value and reads no drawn entry.
    completed = _rk_block_local!(block, :completed)
    push!(block.statements, Expr(:(=), completed, _rk_ast_statistical_call!(definitions,
        taken, :brm_completed_covariate, observed, missing, order; kernel=true)))
    doc = @_rk_definition_doc """
        A partly missing covariate (`mi(x)`), completed.

        Draws the missing entries `$missing` (one per missing row `$rows`) from the
        covariate's law and returns the covariate on its original rows: the observed
        value `$observed` at an observed row, the drawn entry at a missing row (`$order`)."""
    call = _rk_ast_block_call!(definitions, taken, "brm_missing_covariate", block,
        completed; doc)
    overlay === nothing || _rk_record_law!(laws, first(call.args), overlay)
    push!(statements, Expr(:call, :~, completion.source, call))
    (entry,)
end

# A location-scale law in standardized coordinates:
# `draws[axes(rows, 1)] .~ Normal(0, 1)` and
# `value = location .+ scale .* draws` (`exp.(…)` for LogNormal), the same law.
# The location and scale are also bound to block locals of their own, which
# the coordinate transport reads by name to move the draws to the values a
# centred lowering samples (`brm_coordinate_transport`). The value reads the
# law's expressions, not those locals, so no density reads them: the graph
# RK differentiates is the one without them.
function _rk_emit_standardized!(block, part, extent, draws, value)
    location = _rk_block_local!(block, Symbol(value, "_location"))
    push!(block.statements, Expr(:(=), location, part.location))
    scale = _rk_block_local!(block, Symbol(value, "_scale"))
    push!(block.statements, Expr(:(=), scale, part.scale))
    sampled = _rk_block_local!(block, draws)
    push!(block.statements, Expr(:call, :.~,
        Expr(:ref, sampled, extent), _rk_ast_dotted(:Normal, 0, 1)))
    completed = _rk_block_local!(block, value)
    affine = Expr(:call, :.+, part.location, Expr(:call, :.*, part.scale, sampled))
    push!(block.statements, Expr(:(=), completed,
        part.callable === LogNormal ? _rk_ast_dotted(:exp, affine) : affine))
    (; sampled, standardized=(; location, scale, value=completed), law=part.callable)
end

# The completion of `mi(x)::shares(total, rows)`, as StanBlocks'
# `_sb_mi_shares_response`: the free missing entries under the law as written,
# and the grouped ones as one joint latent whose coordinates are their shares
# (`_BRMGroupedShares`), free first in `missing_rows` order. Returns the block
# locals that hold sampled coordinates. When no likelihood term reads the
# completion, the free entries are a generated quantity (ReactiveKernelsPPL's
# activity analysis; on SBBRMI they integrate out and are a generated draw);
# the grouped ones are sampled, since their density says what the residuals say
# about the law.
#
# Non-centered (`RKBRMI(brmi; completions = :noncentered)`), free entries are
# standard normal draws as for any completion (`_rk_mi_free_part`), and the
# grouped entries' coordinates are standard normal
# draws whose groups each observe the rest of the joint latent's density
# (`_BRMGroupShareWeight`). The coordinates and the density are the
# centred ones; only the prior/likelihood split differs.
function _rk_emit_missing_totals!(definitions, statements, bindings, taken, completion;
        laws=nothing)
    t = completion.totals
    free_part = _rk_mi_free_part(bindings, taken, completion)
    grouped_part = _rk_mi_grouped_part(bindings, taken, completion)
    stated = _rk_mi_totals_states_law(laws, completion, free_part, "brm_missing_totals")
    law_part = stated ? _rk_mi_grouped_part(bindings, taken, _rk_mi_centred(completion)) : nothing
    block = stated ? _rk_block_body(free_part.reads, grouped_part.reads, law_part.reads) :
        _rk_block_body(free_part.reads, grouped_part.reads)
    observed = _rk_block_argument!(block, :observed, completion.observed_component)
    free_rows = _rk_block_argument!(block, :free_rows, t.free_rows)
    grouped_rows = _rk_block_argument!(block, :grouped_rows, t.grouped_rows)
    order = _rk_block_argument!(block, :order, completion.order)
    grouped_data = _rk_mi_grouped_arguments!(block, completion)
    overlay = stated ? Any[] : nothing
    free_entry, free = _rk_emit_mi_free!(definitions, taken, block, free_part,
        :(axes($free_rows, 1)); overlay)
    shares_sampled, shares = _rk_emit_mi_grouped_law!(definitions, taken, block, grouped_part,
        grouped_rows, grouped_data, law_part, overlay)
    missing = _rk_block_local!(block, :y_mis)
    push!(block.statements, Expr(:(=), missing, Expr(:call, :vcat, free, shares)))
    completed = _rk_block_local!(block, :completed)
    push!(block.statements, Expr(:(=), completed, _rk_ast_statistical_call!(definitions,
        taken, :brm_completed_covariate, observed, missing, order; kernel=true)))
    doc = @_rk_definition_doc """
        A partly missing covariate with known group totals (`mi(x)::shares(total, rows)`), completed.

        Draws the free missing entries (rows `$free_rows`) from the covariate's law and the
        grouped ones (rows `$grouped_rows`) as shares of each group's remaining total, and
        returns the covariate on its original rows: the observed value `$observed` at an
        observed row, a drawn entry at a missing row (`$order`)."""
    call = _rk_ast_block_call!(definitions, taken,
        stated ? "brm_missing_totals" : "brm_missing_covariate", block, completed; doc)
    stated && _rk_record_law!(laws, first(call.args), overlay)
    push!(statements, Expr(:call, :~, completion.source, call))
    (free_entry, (; sampled=shares_sampled, standardized=nothing))
end

# Law era 6: a non-centred completion with group totals states its law, the
# centred block `completions = :centered` emits: the free entries under the
# covariate's law and the grouped ones as one joint latent
# (`_BRMGroupedShares`). Its non-centred spelling is the overlay: standardized
# free entries, the grouped entries' standard normal coordinates, their share
# values and each group's term, observed through the placeholder the call
# passes (`weights`), which the overlay observes in the caller's name. A
# bounded free part keeps the whole block non-centred.
_rk_mi_totals_states_law(laws, completion, free_part, base) =
    completion.noncentered && _rk_states_law(laws, base) &&
        !(free_part.noncentered && free_part.bounded)

_rk_mi_centred(c::_RKMissingValueSpec) = _RKMissingValueSpec(c.source, c.observed,
    c.observed_rows, c.missing_rows, c.observed_component, c.order, c.nmissing,
    c.distribution, false, c.totals, c.free_weights, c.free_written)

# The grouped entries' statements; with a law (`law_part`, the centred part),
# their non-centred statements go to `overlay` and the block declares the shares
# under the law they re-spell.
function _rk_emit_mi_grouped_law!(definitions, taken, block, part, grouped_rows, data,
        law_part, overlay)
    first_statement = length(block.statements) + 1
    sampled, shares = _rk_emit_mi_grouped!(definitions, taken, block, part, grouped_rows, data)
    law_part === nothing && return sampled, shares
    append!(overlay, splice!(block.statements, first_statement:length(block.statements)))
    push!(block.statements, Expr(:call, :~,
        Expr(:ref, shares, Expr(:call, :axes, grouped_rows, 1)), law_part.law))
    sampled, shares
end

# The free entries' law, gathered onto their rows: their law as written, or,
# non-centered, its location and scale (`Normal`/`LogNormal(location, scale)`),
# or its arguments with the support transform and density remainder of any
# other law (`_BRMLowerEntryWeight` for a lower-bounded one,
# `_BRMSupportEntryValue`/`_BRMSupportEntryWeight` otherwise).
function _rk_mi_free_part(bindings, taken, completion, rows=completion.totals.free_rows)
    distribution = _rk_mi_gather(completion.distribution, rows)
    noncentered = _rk_mi_free_noncentered(completion)
    if noncentered && _rk_location_scale_law(distribution)
        location, scale = map(arg -> _rk_value_expr!(bindings, arg, taken), distribution.args)
        return (; noncentered=true, bounded=false, callable=distribution.callable, location, scale,
            reads=Expr(:tuple, location, scale))
    elseif noncentered
        F = distribution.callable
        lower = _brm_lower_family(F)
        arguments = map(arg -> _rk_value_expr!(bindings, arg, taken), distribution.args)
        return (; noncentered=true, bounded=true, arguments,
            placeholder=completion.free_weights,
            # A lower-bounded law's value is `lower + exp(z)` from its first argument.
            # The weight's second parameter is the law's arity, so a graph
            # adapter (`ext/rk_distribution_graphs.jl`) can state its signature.
            value=lower ? nothing : _rk_value_callee!(bindings, _BRMSupportEntryValue{F}(), taken),
            weight=_rk_value_callee!(bindings,
                lower ? _BRMLowerEntryWeight{F,length(arguments)}() : _BRMSupportEntryWeight{F}(), taken),
            logweight=_rk_value_callee!(bindings, _BRMLogWeight, taken),
            reads=Expr(:tuple, arguments...))
    end
    law = _rk_ast_value_distribution(distribution, bindings, taken)
    (; noncentered=false, law, reads=law)
end

# Map the draws, values and law arguments together. RK broadcasts scalars and
# singleton axes, and a partition can read just the entries for its own row.
function _rk_entry_weights_template(n, weight)
    args = [Symbol(:argument_, j) for j in 1:n]
    entries = [Symbol(:entry_, j) for j in 1:n]
    name = Symbol(:brm_entry_weights_, n)
    :($name(z, x, $(args...)) = begin
        weights = ReactiveKernels.plate(z, x, $(args...)) do draw, value, $(entries...)
            $weight(draw, value, $(entries...))
        end
        return weights
    end)
end

# `overlay`, a vector, states a standardized part as its law and collects its
# standardized statements there instead (`_rk_emit_missing_value!`).
function _rk_emit_mi_free!(definitions, taken, block, part, extent; draws=:z_free, value=:y_free,
        overlay=nothing)
    if part.noncentered
        if part.bounded
            sampled = _rk_block_local!(block, draws)
            push!(block.statements, Expr(:call, :.~,
                Expr(:ref, sampled, extent),
                _rk_ast_dotted(:Normal, 0, 1)))
            free = _rk_block_local!(block, value)
            push!(block.statements, Expr(:(=), free, part.value === nothing ?
                Expr(:call, :.+, first(part.arguments), _rk_ast_dotted(:exp, sampled)) :
                _rk_ast_dotted(part.value, sampled, part.arguments...)))
            if part.placeholder !== nothing
                observed = _rk_block_argument!(block, :free_weights, part.placeholder)
                weights = _rk_block_local!(block, Symbol(value, :_weights))
                # A lower-bounded law's weight has a graph adapter
                # (`ext/rk_distribution_graphs.jl`), which a dotted call would
                # leave opaque, so it runs in an explicit plate. Other laws
                # keep their dotted weight call.
                n = length(part.arguments)
                push!(block.statements, Expr(:(=), weights, part.value === nothing ?
                    _rk_ast_statistical_call!(definitions, taken, Symbol(:brm_entry_weights_, n),
                        sampled, free, part.arguments...; kernel=true,
                        template=_rk_entry_weights_template(n, part.weight)) :
                    _rk_ast_dotted(part.weight, sampled, free, part.arguments...)))
                push!(block.statements, Expr(:call, :.~, observed,
                    _rk_ast_dotted(part.logweight, weights)))
            end
            return (; sampled, standardized=nothing, carrier=free), free
        end
        entry = _rk_emit_standardized!(block, part, extent, draws, value)
        if overlay !== nothing
            # The four standardized statements become the overlay; the block
            # declares the value under the law they re-spell.
            append!(overlay, splice!(block.statements, length(block.statements)-3:length(block.statements)))
            law = _rk_ast_dotted(nameof(part.callable), part.location, part.scale)
            push!(block.statements, Expr(:call, :.~,
                Expr(:ref, entry.standardized.value, extent), law))
        end
        return entry, entry.standardized.value
    end
    free = _rk_block_local!(block, value)
    push!(block.statements, Expr(:call, :.~,
        Expr(:ref, free, extent), part.law))
    (; sampled=free, standardized=nothing), free
end

# The grouped entries' law: `_BRMGroupedShares`, or, non-centered, the callable
# of their groups' weights and the shares' values. `arguments` are the law's
# arguments gathered onto the grouped entries.
function _rk_mi_grouped_part(bindings, taken, completion)
    t = completion.totals
    F = completion.distribution.callable
    grouped = _rk_mi_gather(completion.distribution, t.grouped_rows)
    if completion.noncentered
        arguments = map(arg -> _rk_value_expr!(bindings, arg, taken), grouped.args)
        return (; noncentered=true, bounded=_brm_lower_family(F), ends=t.ends, residuals=t.residuals, arguments,
            weights=_rk_value_callee!(bindings, _BRMGroupShareWeight{F,length(arguments)}(), taken),
            weight=_rk_value_callee!(bindings, _BRMLogWeight, taken),
            reads=Expr(:tuple, t.ends, t.residuals, arguments...))
    end
    family = _rk_value_callee!(bindings,
        _brm_lower_family(F) ? _BRMLowerGroupedShares{F} : _BRMGroupedShares{F}, taken)
    law = Expr(:call, family, t.ends, t.residuals,
        map(arg -> _rk_value_expr!(bindings, arg, taken), grouped.args)...)
    (; noncentered=false, law, reads=law)
end

# A non-centered completion's grouped entries read the axis of their
# coordinates and observe one placeholder per group.
function _rk_mi_grouped_arguments!(block, completion)
    completion.noncentered || return nothing
    t = completion.totals
    (; coordinates=_rk_block_argument!(block, :coordinates, t.coordinates),
       weights=_rk_block_argument!(block, :weights, t.weights))
end

# A kernel computing each group's term (`_BRMGroupShareWeight`) from its
# coordinates, its entries and the law's `n` arguments at them, one group per
# plate iteration, each read through a shared index array (`group_coords[k]`,
# `group_entries[k]`), so a cell reading a group's term reads that group's.
function _rk_grouped_share_weights_template(n, weight)
    args = [Symbol(:argument_, j) for j in 1:n]
    name = Symbol(:brm_grouped_share_weights_, n)
    at = [:($a[group_entries[k]]) for a in args]
    :($name(z, x, $(args...), group_ids, group_entries, group_coords,
            residuals) = begin
        weights = ReactiveKernels.plate(group_ids) do k
            $weight(z[group_coords[k]],
                x[group_entries[k]], residuals[k], $(at...))
        end
        return weights
    end)
end

# One part of a non-centered completion's grouped-entry layout
# (`_brm_grouped_shares_layout`), read by name: RK's emitters select a field of
# mixed types by its name, not by a number the definition takes. A `function`
# is an ordinary function to RKPPL; the short form would be a submodel.
function _rk_grouped_shares_layout_call!(definitions, taken, part, ends, residuals)
    name = Symbol(:brm_grouped_shares_, part)
    template = :(function $name(ends, residuals)
        return BayesianRegressionModels._brm_grouped_shares_layout(ends, residuals).$part
    end)
    doc = @_rk_definition_doc(string("Part `", part, "` of the index layout of grouped missing ",
        "entries whose groups end at `ends` (data only, prepared once)."))
    _rk_ast_statistical_call!(definitions, taken, name, ends, residuals; template, doc)
end

function _rk_emit_mi_grouped!(definitions, taken, block, part, grouped_rows, data)
    if part.noncentered
        sampled = _rk_block_local!(block, :z_shares)
        push!(block.statements, Expr(:call, :.~,
            Expr(:ref, sampled, Expr(:call, :axes, data.coordinates, 1)),
            _rk_ast_dotted(:Normal, 0, 1)))
        # Values per entry and terms per group (`_brm_grouped_shares_layout`),
        # the law's arguments broadcast onto the entries by a named dotted value
        # each, so every read is a gather at the cell's rows.
        layout = map((:entry_coords, :entry_slot, :entry_total, :entry_ones,
                :group_entries, :group_coords, :entry_ids, :group_ids, :entry_group)) do name
            value = _rk_block_local!(block, name)
            push!(block.statements, Expr(:(=), value, _rk_grouped_shares_layout_call!(
                definitions, taken, name, part.ends, part.residuals)))
            value
        end
        entry_coords, entry_slot, entry_total, entry_ones, group_entries, group_coords,
            entry_ids, group_ids, entry_group = layout
        shares = _rk_block_local!(block, :y_shares)
        arguments = map(enumerate(part.arguments)) do (k, argument)
            value = _rk_block_local!(block, Symbol(:share_argument_, k))
            push!(block.statements, Expr(:(=), value, Expr(:call, :.*, argument, entry_ones)))
            value
        end
        value_call = part.bounded ?
            _rk_ast_statistical_call!(definitions, taken, :brm_lower_grouped_local,
                sampled, entry_ids, entry_group, entry_slot, group_ids, group_coords,
                group_entries, part.residuals, first(arguments); kernel=true) :
            _rk_ast_statistical_call!(definitions, taken, :brm_grouped_shares_local,
                sampled, entry_ids, entry_coords, entry_slot, entry_total; kernel=true)
        push!(block.statements, Expr(:(=), shares, value_call))
        n = length(arguments)
        weights = _rk_block_local!(block, :group_weights)
        push!(block.statements, Expr(:(=), weights, _rk_ast_statistical_call!(definitions,
            taken, Symbol(:brm_grouped_share_weights_, n), sampled, shares,
            arguments..., group_ids, group_entries, group_coords, part.residuals; kernel=true,
            template=_rk_grouped_share_weights_template(n, part.weights))))
        push!(block.statements, Expr(:call, :.~, data.weights,
            Expr(:., part.weight, Expr(:tuple, weights))))
        return sampled, shares
    end
    shares = _rk_block_local!(block, :y_shares)
    push!(block.statements, Expr(:call, :~,
        Expr(:ref, shares, Expr(:call, :axes, grouped_rows, 1)), part.law))
    shares, shares
end

function _rk_source_loop_indices!(names, statement)
    statement isa Expr || return names
    if statement.head === :for
        iterator = first(statement.args)
        Meta.isexpr(iterator, :(=)) && _rk_source_lhs!(names, first(iterator.args))
    end
    foreach(argument -> _rk_source_loop_indices!(names, argument), statement.args)
    names
end

# A block call `lhs ~ block(...)` also reads the caller names its submodel
# body mentions freely (for example a prior's hyperparameter or a missing
# covariate's law): every body symbol that is not an argument, a local
# output or a loop index.
function _rk_block_free_reads(definitions)
    reads = Dict{Symbol,Set{Symbol}}()
    for definition in definitions
        definition = _brm_undoc(definition)
        Meta.isexpr(definition, :(=), 2) || continue
        call, body = definition.args
        Meta.isexpr(call, :call) && Meta.isexpr(body, :block) || continue
        names = setdiff!(_rk_source_symbols!(Set{Symbol}(), body), call.args[2:end])
        for statement in body.args
            setdiff!(names, _rk_source_outputs!(Set{Symbol}(), statement))
            setdiff!(names, _rk_source_loop_indices!(Set{Symbol}(), statement))
        end
        reads[first(call.args)] = names
    end
    reads
end

# An observation reads its response rather than defining it: a top-level `~`,
# or a per-subject `@plate` holding only observations (`_rk_observation_statement`).
function _rk_observation_source_statement(statement)
    statement = _brm_undoc(statement)
    Meta.isexpr(statement, :call) && return first(statement.args) in (:~, :.~)
    body = _rk_plate_body(statement)
    body !== nothing && !isempty(body) && all(_rk_observation_source_statement, body)
end

# The statements of an emitted `@plate for … end`, or `nothing`.
function _rk_plate_body(statement)
    statement = _brm_undoc(statement)
    Meta.isexpr(statement, :macrocall) && first(statement.args) === Symbol("@plate") &&
        Meta.isexpr(last(statement.args), :for) || return nothing
    [s for s in last(last(statement.args).args).args if !(s isa LineNumberNode)]
end

# Completion, formula columns, sampled priors and readers may depend on one
# another. Order ordinary emitted statements by their declared outputs before
# PPL authoring, preserving independent source order and bound data ownership.
#
# `strict=false` orders a program whose statements already mean something in
# their written order (the structural emitter's, `_rk_define_before_use`).
# `references` collects the names a statement reads.
function _rk_order_value_statements(statements, data_names, definitions=(); observed=(),
        references=_rk_source_symbols!, strict::Bool=true, leading=Int[])
    block_reads = _rk_block_free_reads(definitions)
    outputs = map(statements) do statement
        names = _rk_source_outputs!(Set{Symbol}(), statement)
        _rk_observation_source_statement(statement) && setdiff!(names, observed)
        setdiff!(names, data_names)
        setdiff!(names, _rk_source_loop_indices!(Set{Symbol}(), statement))
    end
    producers = Dict{Symbol,Vector{Int}}()
    for (index, names) in enumerate(outputs), name in names
        strict && haskey(producers, name) &&
            error("RK backend: multiple emitted definitions of `$name`")
        push!(get!(Vector{Int}, producers, name), index)
    end
    dependencies = map(eachindex(statements)) do index
        read = references(Set{Symbol}(), statements[index])
        # A block is named by its call's head, which `references` may leave out.
        for name in _rk_source_symbols!(Set{Symbol}(), statements[index])
            haskey(block_reads, name) && union!(read, block_reads[name])
        end
        # A statement of a name follows that name's earlier statements only.
        Set{Int}(producer for name in read for producer in get(producers, name, ())
            if producer != index && (producer < index || !(name in outputs[index])))
    end
    strict || return _rk_define_before_use(statements, dependencies, leading)
    pending, finished, ordered = collect(eachindex(statements)), Set{Int}(), Expr[]
    while !isempty(pending)
        next = findfirst(index -> issubset(dependencies[index], finished), pending)
        next === nothing && error("RK backend: cyclic completed-value source dependencies")
        index = popat!(pending, next)
        push!(finished, index)
        push!(ordered, statements[index])
    end
    ordered
end

# `statements` in definition order, each keeping its place where it can: a
# definition a statement reads from below moves up to just above that
# statement, after the definitions it reads itself. `leading` are the places,
# ascending, of the emitter's sampled scalars, whose coordinates come first in
# the layout in the scalars' own order: the scalars written above a scalar that
# moves up come with it when their own reads are defined by then, so the
# scalars keep their order. Any other definition moves alone, and the
# statements below its reader keep theirs. A program already in order is
# returned as it is. Statements that read one another have no order: the
# written one stays, for the lowering to judge.
function _rk_define_before_use(statements, dependencies, leading)
    placed, entered = falses(length(statements)), falses(length(statements))
    ordered = Expr[]
    foreach(index -> _rk_place_statement!(ordered, placed, entered, index,
        statements, dependencies, leading), eachindex(statements))
    ordered
end
function _rk_place_statement!(ordered, placed, entered, index, statements, dependencies, leading)
    (placed[index] || entered[index]) && return ordered
    entered[index] = true
    place!(other) = _rk_place_statement!(ordered, placed, entered, other,
        statements, dependencies, leading)
    for needed in sort!(collect(dependencies[index]))
        placed[needed] && continue
        _rk_reads_entered(needed, placed, entered, dependencies) && continue
        if insorted(needed, leading)
            for earlier in leading
                earlier < needed || break
                all(read -> placed[read], dependencies[earlier]) && place!(earlier)
            end
        end
        place!(needed)
    end
    placed[index], entered[index] = true, false
    push!(ordered, statements[index])
end
# Whether statement `index` reads, through statements not yet placed, one that
# is being placed.
function _rk_reads_entered(index, placed, entered, dependencies, seen=Set{Int}())
    (placed[index] || index in seen) && return false
    entered[index] && return true
    push!(seen, index)
    any(read -> _rk_reads_entered(read, placed, entered, dependencies, seen),
        dependencies[index])
end
