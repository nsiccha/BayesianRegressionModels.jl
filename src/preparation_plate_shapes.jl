# ---- `@plate` outputs in a matrix product ------------------------------------
#
# At model scope a `@plate` output holds one value per cell (decision
# `09e0gc5`): `out` is the vector of the cells, `out[c]` one cell,
# `reduce(vcat, out)` the cells laid end to end. A data matrix times a value
# that reads an output contracts as Julia does exactly when the value has as
# many entries as the matrix has columns; the bare-`*` rule
# (`_brm_value_product`) needs that length at construction.
#
# The length lives in the cell body, which reads model values by name, and a
# name can be declared below the plate. So while the builder runs, such an
# operand is a forward read (`missing`): the product is kept as a matrix
# product, as for any operand whose declaration follows. Once every statement
# is bound, `_brm_bind_plate_products` evaluates the cells once in Julia, with
# data as bound and each model value as a placeholder of its shape (the probe
# of `_brm_probed_shape`), and decides each such product as `_brm_value_product`
# decides a probed one. A vector-valued output used directly as the vector of a
# product has no Julia contraction, so `@brm` refuses it and names the reads
# that do contract.

# The probe's state. `declarations` is `nothing` while the builder runs: a cell
# can read a name declared below its plate, so an output stays unread until the
# finished model binds every name.
struct _BRMShapeProbe
    values::_BRMDeclarationTable{Any}
    declarations::Union{Nothing,Dict{Symbol,Any}}
    # Each non-last output of a plate, mapped to its plate's declaration.
    writers::Dict{Symbol,Any}
    # The cell values of each plate evaluated so far, by output name.
    plates::_BRMDeclarationTable{Any}
    # Where a callable passed by name at model scope resolves (`vcat` in
    # `reduce(vcat, out)`): the module the plates were written in.
    scope::Module
    # The names being probed, so that a name reading itself fails the probe.
    active::Set{Symbol}
end
_BRMShapeProbe() = _BRMShapeProbe(_BRMDeclarationTable{Any}(), nothing, Dict{Symbol,Any}(),
    _BRMDeclarationTable{Any}(), Main, Set{Symbol}())
Base.get!(f::Base.Callable, probe::_BRMShapeProbe, x::NamedColumn) = get!(f, probe.values, x)

_brm_is_plate_declaration(_x) = false
function _brm_is_plate_declaration(x::ExprColumn{typeof(~)})
    law = last(getargs(x))
    law isa ExprColumn && getf(law) === kernel && !isempty(getargs(law)) &&
        first(getargs(law)) isa _BRMInlineBody
end

# The probe of a finished model. `nothing` when it declares no plate, unless
# `model`: then a probe of its declarations alone, whose names passed as
# functions (`reduce(vcat, parts)`) resolve in `Main`.
function _brm_plate_shape_probe(entries; model::Bool=false)
    declarations = Dict{Symbol,Any}()
    writers = Dict{Symbol,Any}()
    scope = nothing
    for (key, op) in entries
        op isa NamedColumn || continue
        backing = parent(op)
        backing isa MissingColumn && continue
        declarations[key] = op
        _brm_is_plate_declaration(backing) || continue
        body = first(getargs(last(getargs(backing))))
        scope = something(scope, _brm_inline_scope(body))
        for output in _brm_inline_outputs(body)
            output === key || (writers[output] = op)
        end
    end
    isnothing(scope) && !model && return nothing
    _BRMShapeProbe(_BRMDeclarationTable{Any}(), declarations, writers,
        _BRMDeclarationTable{Any}(), something(scope, Main), Set{Symbol}())
end

# A name no statement of the model declares. While the builder runs it may
# still be declared below. In the finished model it is a non-last plate output,
# or a callable passed by name (`vcat`).
_brm_probe_unbound(_x, _cache) = missing
function _brm_probe_unbound(x::NamedColumn, probe::_BRMShapeProbe)
    isnothing(probe.declarations) && return missing
    key = name(x)
    writer = get(probe.writers, key, nothing)
    isnothing(writer) || return _brm_probe_plate_output(key, writer, probe)
    declared = get(probe.declarations, key, nothing)
    isnothing(declared) || return _brm_probe_declaration(key, declared, probe)
    binding = isdefined(probe.scope, key) ? getglobal(probe.scope, key) :
        _brm_export_binding(key)
    binding isa Base.Callable ? binding : missing
end

_brm_probe_plate_output(_output, _plate, _cache) = missing
function _brm_probe_plate_output(output::Symbol, plate::NamedColumn, probe::_BRMShapeProbe)
    isnothing(probe.declarations) && return missing
    cells = get!(probe.plates, plate) do
        # Another plate's cells are evaluated for their values alone: a reader
        # of the cell that reads them (`julia_cells.jl`) reads its own.
        task_local_storage(_BRM_CELL_READER, nothing) do
            Base.invokelatest(_brm_plate_cell_values, parent(plate), probe)
        end
    end
    ismissing(cells) ? missing : cells[output]
end

# Each output's value in every cell, evaluating the cell body once per cell
# (in the first `limit` cells only, for a reader of the cell's statements).
# A response the data do not hold leaves the cell's other statements as they
# are: only what is computed from it is `missing`.
function _brm_plate_cell_values(backing, probe::_BRMShapeProbe; limit::Int=typemax(Int))
    target, law = getargs(backing, 2)
    body, inputs = first(getargs(law)), Base.tail(getargs(law))
    lambda = _brm_inline_expr(body)
    formals = lambda.args[1]
    params = formals isa Symbol ? Symbol[formals] : Symbol[p for p in formals.args]
    block = lambda.args[2]
    outputs = _brm_inline_outputs(body)
    isempty(outputs) && (outputs = (name(target),))
    slices = _brm_probe_plate_inputs(inputs, probe, _brm_kernel_first_axis(body, inputs))
    counts = unique(_brm_data_rows(slice) for slice in slices if !ismissing(slice))
    isempty(counts) && return missing
    length(counts) == 1 || throw(ArgumentError(
        "the plate's inputs have different numbers of cells ($(join(counts, ", ")))"))
    # The model values the cell reads by name, as placeholders of their shape.
    shared = _BRMScope(Dict{Symbol,Any}(), nothing, _brm_inline_scope(body))
    # A deprecated `kernel(...) do` cell may call Stan's `inv_logit` without a
    # definition in its module; RKBRMI binds the Julia equivalent
    # (`_rk_kernel_bind_calls`), and so does the probe.
    body.follows_julia || isdefined(shared.mod, :inv_logit) ||
        (shared.vars[:inv_logit] = _rk_kernel_inv_logit)
    locals = _brm_probe_cell_locals(block)
    reads = _brm_cell_value_refs!(Set{Symbol}(), block)
    for key in setdiff(reads, params)
        key in locals && continue
        value = _brm_cell_input(_brm_cell_reader()) do
            held = _brm_probe_held(_brm_probe_model_name(key, probe))
            isnothing(held) && throw(ArgumentError(
                "the cell reads `$key`, whose value the probe cannot shape"))
            held
        end
        value === _BRM_NOT_A_MODEL_NAME && continue
        shared.vars[key] = ismissing(value) ? _BRMAbsentValue() : value
    end
    index = _brm_plate_has_index(block) ? gensym(:brm_plate_index) : nothing
    cell_block = index === nothing ? block : _brm_plate_bind_index(block, index)
    # A reader of the cell's statements (`julia_cells.jl`) follows them into
    # the copy with the index bound.
    cell_block === block || _brm_cell_rebound!(_brm_cell_reader(), block, cell_block)
    cells = Dict{Symbol,Vector{Any}}(output => Any[] for output in outputs)
    for c in 1:min(only(counts), limit)
        scope = _brm_child_scope(shared)
        index === nothing || (scope.vars[index] = c)
        for (param, slice) in zip(params, slices)
            # A range used only for its extent needs no element. A direct
            # M[i] is linear, while M[i, :] reads the shared matrix above.
            param in reads || continue
            scope.vars[param] = ismissing(slice) ? _BRMAbsentValue() : slice[c]
        end
        result = _brm_probe_cell_body!(scope, cell_block)
        for output in outputs
            push!(cells[output], output === last(outputs) ? result :
                _brm_is_absent(scope, output) ? _BRMAbsentValue() : _brm_lookup(scope, output))
        end
    end
    Dict{Symbol,Any}(output => _brm_probe_narrow(values) for (output, values) in cells)
end
_brm_probe_narrow(values::Vector{Any}) = isempty(values) ? values :
    any(value -> value isa _BRMAbsentValue, values) ? missing : [v for v in values]

struct _BRMNotAModelName end
const _BRM_NOT_A_MODEL_NAME = _BRMNotAModelName()
function _brm_probe_model_name(key::Symbol, probe::_BRMShapeProbe)
    writer = get(probe.writers, key, nothing)
    isnothing(writer) || return _brm_probe_plate_output(key, writer, probe)
    declared = get(probe.declarations, key, nothing)
    isnothing(declared) && return _BRM_NOT_A_MODEL_NAME
    _brm_probe_declaration(key, declared, probe)
end
function _brm_probe_declaration(key::Symbol, declared, probe::_BRMShapeProbe)
    key in probe.active && throw(ArgumentError("`$key` reads its own value"))
    push!(probe.active, key)
    try
        _brm_probe_value(declared, probe)
    finally
        delete!(probe.active, key)
    end
end

# The names a cell binds itself: its assignments, latents, recurrences and
# loop variables.
_brm_probe_cell_locals(block) = _brm_probe_cell_locals!(Set{Symbol}(), block)
_brm_probe_cell_locals!(locals, _stmt) = locals
function _brm_probe_cell_locals!(locals, stmt::Expr)
    target = Meta.isexpr(stmt, :(=), 2) ? stmt.args[1] :
        _brm_sampling_statement(stmt) ? stmt.args[2] : nothing
    Meta.isexpr(target, :ref) && (target = target.args[1])
    target isa Symbol && push!(locals, target)
    if Meta.isexpr(stmt, :for)
        spec = stmt.args[1]
        Meta.isexpr(spec, :(=), 2) && spec.args[1] isa Symbol && push!(locals, spec.args[1])
        _brm_probe_cell_locals!(locals, stmt.args[2])
    elseif Meta.isexpr(stmt, :block) || _is_brm_scan(stmt)
        foreach(arg -> _brm_probe_cell_locals!(locals, arg), stmt.args)
    end
    locals
end

# Each kernel input as its vector of cell slices: a row of a vector the plate
# ranges over, or the entries `ragged(x, group, cells)` gathers for the cell.
function _brm_probe_plate_inputs(inputs, probe::_BRMShapeProbe, first_axis)
    raggeds = [input for input in inputs if input isa ExprColumn && getf(input) === ragged]
    cells = isempty(raggeds) ? nothing :
        _brm_kernel_plate_cells(raggeds; prefix="@brm shape probe")
    reader = _brm_cell_reader()
    Any[_brm_cell_input(reader) do
            first_axis && i == 1 ? _brm_probe_plate_source(input, probe) :
                _brm_probe_plate_input(input, cells, probe)
        end for (i, input) in enumerate(inputs)]
end
_brm_probe_plate_source(input, probe) = _brm_probe_held(_brm_probe_value(input, probe))
# A response the data do not hold is a column without values in a backend or a
# replay, and may have the name of a function (`count`) while the model is built.
_brm_probe_held(value) = value
_brm_probe_held(::Union{Base.Callable,_BRMAbsentResponse}) = missing
function _brm_probe_plate_input(input, _cells, probe)
    value = _brm_probe_plate_source(input, probe)
    ismissing(value) && return missing
    value isa AbstractVector || throw(ArgumentError(
        "the plate input `$input` is not a vector of cells (got $(typeof(value)))"))
    value
end
function _brm_probe_plate_input(input::ExprColumn{typeof(ragged)}, cells, probe)
    prefix = "@brm shape probe"
    x, group = _brm_kernel_ragged_args(input; prefix)
    options = _brm_kernel_ragged_options(input; prefix)
    rows = _brm_kernel_ragged_rows(x, group, cells.values; prefix, order=options.order,
        output_reads=keys(probe.writers)).rows
    value = isnothing(options.into) ? _brm_probe_plate_source(x, probe) :
        _brm_kernel_ragged_index_values(x, group, options.into; prefix)
    ismissing(value) && return missing
    options.matrix_rows ? [value[r, :] for r in rows] : [value[r] for r in rows]
end

# ---- one cell, evaluated as Julia ----------------------------------------------
#
# The builder's interpreter evaluates each expression (`builder_interpreter.jl`).
# The cell's own statement forms are evaluated here: an observation is skipped,
# a latent is a placeholder of its law's shape, and a `@scan` recurrence or a
# `for` loop fills the arrays its indexed assignments write.

# The statements of a cell. What one computes from a value that is not known
# (`_BRMAbsentValue`) is not known either, and the others are read as ever.
function _brm_probe_cell_body!(scope::_BRMScope, block)
    reader = _brm_cell_reader()
    value = nothing
    for stmt in (Meta.isexpr(block, :block) ? block.args : Any[block])
        stmt isa LineNumberNode && continue
        isnothing(reader) || _brm_cell_enter!(reader, stmt)
        value = try
            _brm_probe_cell!(scope, stmt)
        catch err
            err isa _BRMDeferredCall || _brm_cell_unknown!(reader, err) || rethrow()
            for name in _brm_probe_cell_locals(stmt)
                scope.vars[name] = _BRMAbsentValue()
            end
            _BRMAbsentValue()
        end
    end
    value
end
_brm_probe_cell!(scope::_BRMScope, stmt) = _brm_interpret(stmt, scope)
_brm_probe_cell!(::_BRMScope, ::LineNumberNode) = nothing
function _brm_probe_cell!(scope::_BRMScope, stmt::Expr)
    if Meta.isexpr(stmt, :block)
        value = nothing
        reader = _brm_cell_reader()
        for arg in stmt.args
            arg isa LineNumberNode && continue
            isnothing(reader) || _brm_cell_enter!(reader, arg)
            value = _brm_probe_cell!(scope, arg)
        end
        return value
    elseif _is_brm_scan(stmt) || Meta.isexpr(stmt, :for)
        return _brm_probe_recurrence!(scope, stmt)
    elseif _brm_sampling_statement(stmt)
        return _brm_probe_draw!(scope, stmt)
    elseif Meta.isexpr(stmt, :(=), 2) && Meta.isexpr(stmt.args[1], :ref)
        return _brm_probe_store!(scope, stmt.args[1], _brm_interpret(stmt.args[2], scope))
    end
    _brm_interpret(stmt, scope)
end

# A recurrence's arrays exist from its first indexed assignment on, and hold
# concrete values once it has run.
function _brm_probe_recurrence!(scope::_BRMScope, stmt::Expr)
    created = Symbol[]
    for inner in _brm_plate_flat_statements(Any[stmt])
        target = Meta.isexpr(inner, :(=), 2) ? inner.args[1] :
            _brm_sampling_statement(inner) ? inner.args[2] : nothing
        Meta.isexpr(target, :ref) && target.args[1] isa Symbol || continue
        array = target.args[1]
        _brm_isdefined(scope, array) || array in created || push!(created, array)
    end
    foreach(array -> (scope.vars[array] = Any[]), created)
    _is_brm_scan(stmt) ? _brm_probe_cell!(scope, stmt.args[end]) : _brm_probe_loop!(scope, stmt)
    for array in created
        scope.vars[array] = _brm_probe_narrow(scope.vars[array])
    end
    nothing
end
function _brm_probe_loop!(scope::_BRMScope, stmt::Expr)
    Meta.isexpr(stmt, :for) || return _brm_probe_cell!(scope, stmt)
    spec, body = stmt.args
    Meta.isexpr(spec, :(=), 2) && spec.args[1] isa Symbol || throw(ArgumentError(
        "the probe steps a `for` loop over one variable; got `$spec`"))
    for value in _brm_interpret(spec.args[2], scope)
        step = _brm_child_scope(scope)
        step.vars[spec.args[1]] = value
        _brm_probe_cell!(step, body)
    end
    nothing
end
function _brm_probe_store!(scope::_BRMScope, target::Expr, value)
    array = _brm_lookup(scope, target.args[1])
    # Only an array the recurrence creates is written; an input is never mutated.
    array isa Vector{Any} || throw(ArgumentError(
        "the probe fills only the arrays a recurrence creates; got `$target`"))
    length(target.args) == 2 || throw(ArgumentError(
        "the probe fills arrays by one index; got `$target`"))
    index = _brm_interpret(target.args[2], scope)
    index isa Integer && index >= 1 || throw(ArgumentError(
        "the probe fills arrays by a positive integer index; got `$target`"))
    index > length(array) && resize!(array, index)
    array[index] = value
end

# An observation conditions on a value the cell already has; a latent is new.
function _brm_probe_draw!(scope::_BRMScope, stmt::Expr)
    reader = _brm_cell_reader()
    isnothing(reader) || return _brm_cell_draw!(reader, scope, stmt)
    lhs, law = stmt.args[2], stmt.args[3]
    created(array) = array isa Symbol && _brm_isdefined(scope, array) &&
        !_brm_is_absent(scope, array) && _brm_lookup(scope, array) isa Vector{Any}
    if lhs isa Symbol && !_brm_isdefined(scope, lhs)
        _brm_assign!(scope, lhs, _brm_probe_draw(_brm_interpret(law, scope)))
    elseif Meta.isexpr(lhs, :ref) && created(lhs.args[1])
        _brm_probe_store!(scope, lhs, _brm_probe_draw(_brm_interpret(law, scope)))
    end
    nothing
end
_brm_probe_draw(::Distributions.UnivariateDistribution) = _BRM_PROBE_PLACEHOLDER
_brm_probe_draw(law::Distributions.MultivariateDistribution) =
    fill(_BRM_PROBE_PLACEHOLDER, length(law))
_brm_probe_draw(law::Distributions.MatrixDistribution) =
    fill(_BRM_PROBE_PLACEHOLDER, size(law))
_brm_probe_draw(law) = throw(ArgumentError(
    "the probe draws a placeholder from a Distributions law; got $(typeof(law))"))

# ---- deciding the products of a finished model ---------------------------------

# Whether a value reads a plate output, through assignments and calls.
_brm_reads_plate_output(_x, _probe, _seen) = false
function _brm_reads_plate_output(x::NamedColumn, probe, seen)
    backing = parent(x)
    backing isa MissingColumn && return haskey(probe.writers, name(x))
    backing isa DataColumn && return false
    _brm_first_visit!(seen, x) || return false
    _brm_is_plate_declaration(backing) && return true
    backing isa ExprColumn{typeof(assign)} &&
        return _brm_reads_plate_output(last(getargs(backing)), probe, seen)
    false
end
function _brm_reads_plate_output(@nospecialize(x::ExprColumn), probe, seen)
    for arg in Any[getargs(x)..., getkwargs(x)...]
        _brm_reads_plate_output(arg, probe, seen) && return true
    end
    false
end
function _brm_reads_plate_output(@nospecialize(x::Tuple), probe, seen)
    for arg in _brm_operands(x)
        _brm_reads_plate_output(arg, probe, seen) && return true
    end
    false
end
_brm_reads_plate_output(x::AbstractArray, probe, seen) =
    any(arg -> _brm_reads_plate_output(arg, probe, seen), x)
_brm_reads_plate_output(::AbstractArray{<:Number}, _probe, _seen) = false

# A probe result that is a vector of plate cells, each an array.
_brm_is_cell_vector(value) = value isa AbstractVector && !isempty(value) &&
    all(cell -> cell isa AbstractArray{<:Number}, value)

function _brm_cell_product_error(matrix::NamedColumn, operand, cells)
    rows, cols = size(parent(parent(matrix)))
    lengths = unique(length.(cells))
    each = length(lengths) == 1 ? "each a vector of $(only(lengths)) entries" :
        "vectors of $(join(lengths, ", ")) entries"
    total = sum(length, cells)
    routes = String[]
    total == cols && push!(routes, "`$(name(matrix)) * reduce(vcat, $operand)` lays " *
        "the cells end to end")
    cols in lengths && push!(routes, "`$(name(matrix)) * $operand[c]` reads cell `c`")
    isempty(routes) && push!(routes, "`reduce(vcat, $operand)` lays the cells end to " *
        "end ($total entries) and `$operand[c]` reads one cell")
    ArgumentError("@brm: `$(name(matrix)) * $operand`: `$operand` holds one value per " *
        "`@plate` cell at model scope, here $(length(cells)) " *
        "$(length(cells) == 1 ? "cell" : "cells"), $each. A " *
        "$rows × $cols data matrix contracts with a vector of $cols entries: " *
        join(routes, "; ") * ".")
end

# The rebind map that decides every matrix product a plate output feeds.
struct _BRMPlateProducts
    probe::_BRMShapeProbe
    rebuilt::_BRMRebuiltDeclarations
    changed::Base.RefValue{Bool}
end
_brm_rebind_value(x::AbstractArray{<:Number}, ::_BRMPlateProducts) = x
function _brm_rebind_value(x::NamedColumn, s::_BRMPlateProducts)
    payload = parent(x)
    payload isa Union{DataColumn,MissingColumn} && return x
    _brm_rebuild_declaration(x, s, s.rebuilt)
end
_brm_rebind_value(x::ExprColumn{typeof(constant)}, ::_BRMPlateProducts) = x
function _brm_rebind_value(x::ExprColumn{typeof(_brm_matvec)}, s::_BRMPlateProducts)
    a, b = _brm_map_operands((@nospecialize(arg)) -> _brm_rebind_value(arg, s), getargs(x))
    matrix = a isa NamedColumn && parent(a) isa DataColumn ? parent(parent(a)) : nothing
    if matrix isa AbstractMatrix{<:Real} && _brm_shape_decides(matrix) &&
            _brm_reads_plate_output(b, s.probe, _BRMVisitedDeclarations())
        probed = _brm_probed_shape(a, b, s.probe)
        # A read of another shape decides as any operand does (Julia's `*`);
        # a scalar read scales the matrix.
        probed isa Union{Tuple{Int},Tuple{Int,Int}} && probed != (size(matrix, 2),) &&
            return _brm_shaped_product(a, b, size(matrix), probed)
        if probed === ()
            s.changed[] = true
            return ExprColumn(*, a, b)
        end
    end
    ExprColumn(_brm_matvec, a, b)
end
# A product the builder could not decide (`_brm_pending_product`), such as a
# matrix built from plate cells times a vector: decided now that the cells
# have shapes, exactly as the builder decides a product whose shapes it
# knows. An operand still unbound (a fragment awaiting `merge`) keeps it
# pending; a shape the probe cannot learn keeps the entrywise `*` the builder
# gave such a product before.
function _brm_rebind_value(x::ExprColumn{typeof(_brm_pending_product)}, s::_BRMPlateProducts)
    a, b = _brm_map_operands((@nospecialize(arg)) -> _brm_rebind_value(arg, s), getargs(x))
    s.changed[] = true
    product = _brm_value_matrix_product(a, b, s.probe)
    isnothing(product) ? ExprColumn(*, a, b) : product
end

const _BRM_KEPT_PRODUCTS = (_brm_matvec, _brm_pending_product)
# Whether a value holds a product the builder kept unresolved, one whose
# function `products` holds. Each declaration is visited once: statements
# share the declarations they read.
_brm_holds_matvec(@nospecialize(_x), _seen, _products=_BRM_KEPT_PRODUCTS) = false
function _brm_holds_matvec(@nospecialize(x::NamedColumn), seen, products=_BRM_KEPT_PRODUCTS)
    payload = parent(x)
    payload isa Union{DataColumn,MissingColumn} && return false
    _brm_first_visit!(seen, x) && _brm_holds_matvec(payload, seen, products)
end
Base.@nospecializeinfer _brm_holds_matvec(@nospecialize(x::ExprColumn), seen,
        products=_BRM_KEPT_PRODUCTS) = _brm_is_one_of(getf(x), products) ||
    _brm_any_child((@nospecialize(child)) -> _brm_holds_matvec(child, seen, products), x)
Base.@nospecializeinfer function _brm_holds_matvec(
        @nospecialize(x::Union{Tuple,AbstractArray}), seen, products=_BRM_KEPT_PRODUCTS)
    for child in (x isa Tuple ? _brm_operands(x) : x)
        _brm_holds_matvec(child, seen, products) && return true
    end
    false
end
_brm_holds_matvec(::AbstractArray{<:Number}, _seen, _products=_BRM_KEPT_PRODUCTS) = false

Base.@nospecializeinfer function _brm_bind_plate_products(@nospecialize(brmi::BRMI))
    entries = _brm_operation_entries(brmi)
    seen = _BRMVisitedDeclarations()
    any(entry -> _brm_holds_matvec(last(entry), seen), entries) || return brmi
    probe = _brm_plate_shape_probe(entries)
    if isnothing(probe)
        # No plate: only a pending product is left to decide, whose operand
        # read a name before its declaration or a function passed by name.
        pending = _BRMVisitedDeclarations()
        any(entry -> _brm_holds_matvec(last(entry), pending, (_brm_pending_product,)),
            entries) || return brmi
        probe = _brm_plate_shape_probe(entries; model=true)
    end
    pass = _BRMPlateProducts(probe, _BRMRebuiltDeclarations(), Ref(false))
    resolved = Any[_brm_rebind_value(op, pass) for (_, op) in entries]
    pass.changed[] || return brmi
    BRMI(NamedTuple{Tuple(first.(entries))}(Tuple(resolved)), brmi.documentation)
end
