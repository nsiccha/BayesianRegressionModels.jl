# ---- `@plate` cells follow Julia ---------------------------------------------------
#
# A `@plate for` cell is Julia code: both backends run its statements once per
# cell, on that cell's slices. So a cell follows the rule of `julia_values.jl`:
# an undotted call means what Julia makes of it for the cell's values, a dotted
# one applies to each entry, and a law per entry is `x[i] .~ Family.(args...)`.
#
# The cell reads its values by name and by slice, so their types are known only
# once the model's data and declarations are bound. Then this pass asks Julia:
# it evaluates the first cell of each plate with the shape probe
# (`preparation_plate_shapes.jl`), data as bound and each model value as a
# placeholder of its shape, and records
#
# - each call Julia has no method for where its broadcast exists (`a + v`,
#   `exp(v)`, `v ^ 2` with a vector `v`), with the dotted call, and
# - each `x[i] ~ Family(args...)` that is not one draw of one law: `Family` has
#   no method for array arguments, or `x[i]` holds several entries and one draw
#   of the law is a number. Its statement is `x[i] .~ Family.(args...)`, and
# - each operator or math function Julia applies to a whole array (`exp(M)`,
#   `M ^ 2`). RKBRMI runs the cell as written. Stan applies the same name to
#   each entry, so the body SBBRMI emits has the call marked
#   (`_BRMInlineBody.julia`), as a model-scope value has.
#
# A cell the probe cannot evaluate (a name it cannot shape, a function that
# fails on placeholders) gets no verdict from this pass. RKBRMI then runs the
# statements as Julia does and Julia's own error appears at the first
# evaluation.
#
# The lowered cell (`_brm_plate_kernel`) drops each slice index and the dots of
# a `.~` statement, so the plate keeps its authored statements
# (`plate.statements`) and this pass reads the two side by side: which spelling
# the model wrote, and the text a message quotes.

mutable struct _BRMCellReader
    key::Symbol
    issues::Vector{_BRMSyntaxIssue}
    # Each lowered node, mapped to the authored node it was rewritten from.
    aligned::IdDict{Any,Any}
    # Each top-level lowered statement's position, and by position: the name
    # the statement declares, its text as written and its source line.
    positions::IdDict{Any,Int}
    keys::Vector{Symbol}
    texts::Vector{String}
    lines::Vector{Tuple{String,Int}}
    # Whether the authored spelling of the statement at each position is known.
    known::Vector{Bool}
    index::Int
    # The calls Julia has no method for (each with the reason), and the calls
    # that build a law.
    refused::IdDict{Any,String}
    laws::IdDict{Any,Nothing}
    # The law call of a statement written `.~`, which the lowered cell holds
    # undotted, and whether an undotted law is being evaluated: its statement
    # reports the law calls Julia has no method for.
    broadcast::Any
    law::Bool
    # Each node of the copy with the index bound, mapped to the lowered node it
    # copies, and the lowered calls Julia applies to a whole array, each with
    # its function.
    origins::IdDict{Any,Any}
    whole::IdDict{Any,Any}
    # Each factor of a lowered `.*`, with whether it is an array. A description
    # writes a product of two arrays apart from one with a number
    # (`_brmd_cell_factors`).
    factors::IdDict{Any,Bool}
    # One representative element for each empty array produced during the cell
    # probe, so enclosing calls can verify scalar dispatch on empty slices.
    samples::IdDict{Any,Any}
    # A deprecated `kernel(...) do` cell: only its arithmetic Julia does not
    # define is reported (user decision `1cqcuta`).
    arithmetic::Bool
end

_brm_cell_reader() = get(task_local_storage(), _BRM_CELL_READER, nothing)

_brm_cell_parts(x::Expr) = Any[arg for arg in x.args if !(arg isa LineNumberNode)]
# A statement's text as written: a latent through a bijection keeps its typed
# left-hand side (`_brm_cell_resugar`).
_brm_cell_text(x) = sprint(Base.show_unquoted,
    x isa Expr ? _brm_display_source(_brm_cell_resugar(x), true) : x)

# Read `lowered` beside the authored node it was rewritten from: a slice `x[i]`
# is a cell value `x`, and `x[i] .~ F.(args...)` is `x ~ F(args...)`, whose
# arguments a declared `x[1:n]` wraps to its length. `false` when the two do
# not have the same shape, as after a rewrite this pass does not know.
_brm_cell_align!(_aligned, authored, lowered) =
    authored == lowered || (lowered isa Symbol && Meta.isexpr(authored, :ref))
function _brm_cell_align!(aligned, authored, lowered::Expr)
    # The plate's own index, which the lowered cell holds as a node of its own
    # (`_brm_plate_bind_index`).
    lowered.head === :brm_plate_index && return authored isa Symbol
    authored isa Expr || return false
    if isxcall(authored, :.~) && isxcall(lowered, :~) && length(authored.args) == 3 &&
            length(lowered.args) == 3
        law, flat = authored.args[3], lowered.args[3]
        _brm_is_broadcast_call(law) && Meta.isexpr(flat, :call) || return false
        written = law.args[2].args
        length(written) == length(flat.args) - 1 || return false
        aligned[lowered] = authored
        _brm_cell_align!(aligned, authored.args[2], lowered.args[2]) || return false
        return all(zip(written, @view(flat.args[2:end]))) do (argument, bound)
            wrapped = Meta.isexpr(bound, :call, 3) && (bound.args[1] === :fill ||
                bound.args[1] == GlobalRef(@__MODULE__, :_brm_cell_vector_arg))
            _brm_cell_align!(aligned, argument, wrapped ? bound.args[2] : bound)
        end
    end
    theirs, ours = _brm_cell_parts(authored), _brm_cell_parts(lowered)
    authored.head === lowered.head && length(theirs) == length(ours) || return false
    aligned[lowered] = authored
    all(splat((a, l) -> _brm_cell_align!(aligned, a, l)), zip(theirs, ours))
end

_brm_cell_statement_key(_statement, fallback::Symbol) = fallback
function _brm_cell_statement_key(statement::Expr, fallback::Symbol)
    target = Meta.isexpr(statement, :(=), 2) ? statement.args[1] :
        _brm_sampling_statement(statement) ? statement.args[2] : nothing
    while Meta.isexpr(target, :ref)
        target = first(target.args)
    end
    target isa Symbol ? target : fallback
end

function _BRMCellReader(key::Symbol, body::_BRMInlineBody)
    reader = _BRMCellReader(key, _BRMSyntaxIssue[], IdDict{Any,Any}(), IdDict{Any,Int}(),
        Symbol[], String[], Tuple{String,Int}[], Bool[], 0, IdDict{Any,String}(),
        IdDict{Any,Nothing}(), nothing, false, IdDict{Any,Any}(), IdDict{Any,Any}(),
        IdDict{Any,Bool}(), IdDict{Any,Any}(), !body.follows_julia)
    block = body.expression.args[2]
    lowered = Meta.isexpr(block, :block) ? block.args : Any[block]
    authored = isnothing(body.plate) ? () : get(body.plate, :statements, ())
    line = ("", 0)
    for (position, statement) in enumerate(lowered)
        if statement isa LineNumberNode
            line = (string(something(statement.file, "")), Int(statement.line))
            continue
        end
        written = position <= length(authored) ? authored[position] : nothing
        # A last `name[i] = value` is lowered to its value, the cell's result.
        source = Meta.isexpr(written, :(=), 2) && !Meta.isexpr(statement, :(=)) ?
            written.args[2] : written
        pairs = IdDict{Any,Any}()
        known = written isa Expr && _brm_cell_align!(pairs, source, statement)
        known || (empty!(pairs); _brm_cell_align!(pairs, statement, statement))
        merge!(reader.aligned, pairs)
        push!(reader.keys, _brm_cell_statement_key(known ? written : statement, key))
        push!(reader.texts, _brm_cell_text(known ? written : statement))
        push!(reader.lines, line)
        push!(reader.known, known)
        statement isa Expr && (reader.positions[statement] = length(reader.keys))
    end
    reader
end

# The probe evaluates a copy of the cell with the plate's index bound
# (`_brm_plate_bind_index`), node for node the lowered cell otherwise: each
# copied node takes over what the reader knows of its original.
_brm_cell_rebound!(::Nothing, _original, _rebound) = nothing
function _brm_cell_rebound!(reader::_BRMCellReader, original, rebound)
    original isa Expr && rebound isa Expr || return nothing
    reader.origins[rebound] = original
    haskey(reader.aligned, original) && (reader.aligned[rebound] = reader.aligned[original])
    haskey(reader.positions, original) &&
        (reader.positions[rebound] = reader.positions[original])
    length(original.args) == length(rebound.args) || return nothing
    for (o, r) in zip(original.args, rebound.args)
        _brm_cell_rebound!(reader, o, r)
    end
    nothing
end

# The statement the probe evaluates next.
function _brm_cell_enter!(reader::_BRMCellReader, statement)
    position = get(reader.positions, statement, 0)
    position == 0 || (reader.index = position)
    nothing
end

# `authored` with every refused call of `lowered` dotted, and every law call
# too when `laws` says the statement draws each entry from its law.
function _brm_cell_respelled(reader::_BRMCellReader, authored, lowered, laws::Bool)
    lowered isa Expr && authored isa Expr &&
        get(reader.aligned, lowered, nothing) === authored || return authored
    theirs, ours = _brm_cell_parts(authored), _brm_cell_parts(lowered)
    length(theirs) == length(ours) || return authored
    respelled = Expr(authored.head,
        (_brm_cell_respelled(reader, a, l, laws) for (a, l) in zip(theirs, ours))...)
    haskey(reader.refused, lowered) || (laws && haskey(reader.laws, lowered)) ?
        _brm_cell_dotted(respelled) : respelled
end
function _brm_cell_dotted(call::Expr)
    Meta.isexpr(call, :call) || return call
    callee = first(call.args)
    if callee isa Symbol && Base.isoperator(callee) && !startswith(string(callee), ".")
        # `a + v + 1` is one call of `+` in Julia; dotted, it is written as the
        # chain `a .+ v .+ 1`, which broadcasts the same sum.
        dotted = Symbol(:., callee)
        operands = call.args[2:end]
        length(operands) <= 2 && return Expr(:call, dotted, operands...)
        return foldl((left, right) -> Expr(:call, dotted, left, right), operands)
    end
    Expr(:., callee, Expr(:tuple, call.args[2:end]...))
end

function _brm_cell_issue!(reader::_BRMCellReader, kind::Symbol, written, replacement,
        detail::String)
    position = reader.index
    text = _brm_cell_text(written)
    issue = _BRMSyntaxIssue(kind, position == 0 ? reader.key : reader.keys[position],
        kind === :law || position == 0 ? text : reader.texts[position], text,
        _brm_cell_text(replacement), detail,
        (position == 0 ? ("", 0) : reader.lines[position])...)
    issue in reader.issues || push!(reader.issues, issue)
    nothing
end

_brm_cell_callee_name(@nospecialize(f)) = try
    string(nameof(f))
catch
    string(f)
end
_brm_cell_laws(@nospecialize(value)) =
    value isa AbstractArray{<:Distributions.Distribution} && eltype(value) !== Union{}

# One representative element of `arg` as `broadcast` passes it to `f`, or
# `nothing` when an empty array has no known element value or numeric type.
function _brm_cell_type_sample(@nospecialize(T))
    T === Union{} && return nothing
    T === Bool && return Some(true)
    T <: Integer && isconcretetype(T) && return Some(one(T))
    T <: Number && isconcretetype(T) && return Some(convert(T, _BRM_PROBE_PLACEHOLDER))
    !(Any <: T) && Float64 <: T && return Some(_BRM_PROBE_PLACEHOLDER)
    !(Any <: T) && Int <: T && return Some(1)
    nothing
end

function _brm_cell_sample(reader::_BRMCellReader, @nospecialize(arg))
    arg isa Ref && return Some(arg[])
    if arg isa Tuple
        return isempty(arg) ? nothing : Some(first(arg))
    end
    if arg isa AbstractArray
        isempty(arg) || return Some(first(arg))
        haskey(reader.samples, arg) && return Some(reader.samples[arg])
        return _brm_cell_type_sample(eltype(arg))
    end
    Some(arg)
end

function _brm_cell_sample_args(reader::_BRMCellReader, args)
    samples = Any[]
    for arg in args
        sample = _brm_cell_sample(reader, arg)
        isnothing(sample) && return nothing
        push!(samples, something(sample))
    end
    samples
end

# Record a sample element for an empty array built by a dotted call inside a
# cell (`Normal.(Float64[], sigma)`), so an enclosing call can test dispatch.
function _brm_cell_record_sample!(reader::_BRMCellReader, result::AbstractArray,
        @nospecialize(f), args, kwargs)
    isempty(result) && eltype(result) !== Union{} || return nothing
    samples = _brm_cell_sample_args(reader, args)
    isnothing(samples) && return nothing
    try
        reader.samples[result] = f(samples...; kwargs...)
    catch err
        err isa InterruptException && rethrow()
    end
    nothing
end

# Julia's broadcast of a call it has no method for, or `nothing`.
# Broadcasting over an empty array returns an empty array without calling `f`
# once (e.g. `Union{}[]` for methodless `@deffun` helpers like `addprop`, or
# `Any[]` when keywords are splatted), so empty results verify `f` on one
# representative element of each operand before counting as valid broadcast.
function _brm_cell_broadcast(reader::_BRMCellReader, err, @nospecialize(f), args, kwargs)
    err isa MethodError && any(arg -> arg isa AbstractArray, args) || return nothing
    value = try
        isempty(kwargs) ? broadcast(f, args...) :
            broadcast((entries...) -> f(entries...; kwargs...), args...)
    catch
        return nothing
    end
    if value isa AbstractArray && isempty(value)
        eltype(value) === Union{} && return nothing
        samples = _brm_cell_sample_args(reader, args)
        isnothing(samples) && return nothing
        try
            sample = f(samples...; kwargs...)
            if eltype(value) === Any
                value = similar(value, typeof(sample))
            end
            reader.samples[value] = sample
        catch sample_err
            sample_err isa InterruptException && rethrow()
            sample_err isa Union{MethodError,TypeError,DimensionMismatch} && return nothing
        end
    end
    Some(value)
end

# Record a call Julia applies to whole arrays where the backends read the
# function's name per entry. Stan's `*` of two arrays is Julia's product.
function _brm_cell_whole!(reader::_BRMCellReader, x::Expr, @nospecialize(f), args, kwargs)
    f !== (*) && isempty(kwargs) && _brm_is_elementwise_builtin(f) &&
        any(arg -> arg isa AbstractArray, args) && !_brm_julia_entrywise(f, args) ||
        return nothing
    reader.whole[get(reader.origins, x, x)] = f
    nothing
end

# Record a list `[a, b]` that holds an array: Julia's list holds the arrays
# whole. RKBRMI runs it as written. A list in Stan code holds one number in
# each place, so SBBRMI refuses it when it is built (`_sb_cell_value`), as it
# does a model-scope one (`_sb_list`).
function _brm_cell_list!(reader::_BRMCellReader, x::Expr, values)
    any(value -> value isa AbstractArray, values) || return nothing
    reader.whole[get(reader.origins, x, x)] = Base.vect
    nothing
end

# A value to continue with where a whole-array call fails on the placeholder
# values alone (the inverse power or the quotient of a singular matrix), or
# `nothing`: whether Julia defines the call does not depend on them.
_brm_cell_whole_value(_err, @nospecialize(_f), _args) = nothing
_brm_cell_whole_value(::Union{LinearAlgebra.SingularException,DomainError,
    LinearAlgebra.LAPACKException}, @nospecialize(f), args) = _brm_cell_whole_value(f, args)
_brm_cell_whole_value(@nospecialize(_f), _args) = nothing
_brm_cell_whole_value(::typeof(/), args) = length(args) == 2 &&
    all(arg -> arg isa AbstractMatrix, args) ?
    fill(_BRM_PROBE_PLACEHOLDER, size(args[1], 1), size(args[2], 1)) : nothing
_brm_cell_whole_value(f::Function, args) = _brm_is_elementwise_builtin(f) &&
    !isempty(args) && first(args) isa AbstractMatrix ?
    fill(_BRM_PROBE_PLACEHOLDER, size(first(args))) : nothing

# The lowered `x` with its whole-array calls marked, and `x` itself without any.
# A list of arrays `[a, b]` is marked as the call Julia lowers it to,
# `Base.vect(a, b)`.
_brm_cell_marked(_reader::_BRMCellReader, x) = x
function _brm_cell_marked(reader::_BRMCellReader, x::Expr)
    args = Any[_brm_cell_marked(reader, arg) for arg in x.args]
    if haskey(reader.whole, x)
        x.head === :vect && return Expr(:call, _BRMJuliaCall(reader.whole[x]), args...)
        args[1] = _BRMJuliaCall(reader.whole[x])
    end
    all(splat(===), zip(args, x.args)) ? x : Expr(x.head, args...)
end

# The marked `x` as the cell wrote it, for a message.
_brm_cell_unmarked(x) = x
_brm_cell_unmarked(call::_BRMJuliaCall) = nameof(call.f)
function _brm_cell_unmarked(x::Expr)
    _brm_cell_is_list(x) && return Expr(:vect, map(_brm_cell_unmarked, x.args[2:end])...)
    Expr(x.head, map(_brm_cell_unmarked, x.args)...)
end
_brm_cell_is_list(x) = Meta.isexpr(x, :call) && first(x.args) === _BRMJuliaCall(Base.vect)

# One call of the cell, as Julia evaluates it. A call Julia has no method for
# is recorded and the evaluation continues with its broadcast, so that one
# reading names every such call of the cell.
function _brm_cell_call(reader::_BRMCellReader, x::Expr, @nospecialize(f), args, kwargs)
    if f isa Base.BroadcastFunction{typeof(*)} && isempty(kwargs)
        for (factor, value) in zip(get(reader.origins, x, x).args[2:end], args)
            reader.factors[factor] = value isa AbstractArray
        end
    end
    value = try
        f(args...; kwargs...)
    catch err
        dotted = _brm_cell_broadcast(reader, err, f, args, kwargs)
        if isnothing(dotted)
            value = _brm_cell_whole_value(err, f, args)
            isnothing(value) && rethrow()
            _brm_cell_whole!(reader, x, f, args, kwargs)
            return value
        end
        value = something(dotted)
        x === reader.broadcast && return value
        reader.arithmetic && !_brm_cell_arithmetic(f) && return value
        law = _brm_cell_laws(value)
        detail = (law ? "Julia has no `$(_brm_cell_callee_name(f))` of " :
            "Julia does not define `$(_brm_cell_callee_name(f))` for ") *
            _brm_julia_operands_text(args)
        reader.refused[x] = detail
        if !(law && reader.law)
            authored = get(reader.aligned, x, x)
            _brm_cell_issue!(reader, :refused, authored,
                _brm_cell_respelled(reader, authored, x, false), detail)
        end
        return value
    end
    value isa Distributions.Distribution && (reader.laws[x] = nothing)
    _brm_cell_whole!(reader, x, f, args, kwargs)
    value
end

# The arithmetic a deprecated `kernel(...) do` cell reports when Julia does not
# define it for the operands, such as a number plus a vector.
_brm_cell_arithmetic(@nospecialize(f)) =
    f === (+) || f === (-) || f === (*) || f === (/) || f === (\) || f === (^)

_brm_cell_draw_value(law) = _brm_probe_draw(law)
_brm_cell_draw_value(laws::AbstractArray{<:Distributions.UnivariateDistribution}) =
    fill(_BRM_PROBE_PLACEHOLDER, size(laws))

# For a vector of ratings each call takes one location and all the cutpoints.
# A trial broadcast of the original operands would split the cutpoints too,
# so it cannot produce the correction, even when both vectors have equal size.
function _brm_cell_ordinal_broadcast(mod, law)
    Meta.isexpr(law, :call) || return nothing
    head = first(law.args)
    f = _sb_cell_binding(mod, head)
    f === Ordinal || f === coarsened || return nothing
    raw = law.args[2:end]
    args = filter(!_sb_cell_keyword_argument, raw)
    kwargs = foldl(_sb_cell_keywords!, filter(_sb_cell_keyword_argument, raw);
        init=Pair{Symbol,Any}[])
    if f === coarsened
        length(args) == 1 && length(kwargs) == 1 && first(only(kwargs)) === :upper ||
            return nothing
        base = _brm_cell_ordinal_broadcast(mod, only(args))
        isnothing(base) && return nothing
        return _brm_cell_dotted(Expr(:call, head, base, last(only(kwargs))))
    end
    length(args) in (4, 5) || return nothing
    if !isempty(kwargs)
        length(args) == 4 && length(kwargs) == 1 && first(only(kwargs)) === :discrimination ||
            return nothing
        push!(args, last(only(kwargs)))
    end
    _brm_cell_ref(mod, args[4]) || (args[4] = Expr(:call, :Ref, args[4]))
    _brm_cell_dotted(Expr(:call, head, args...))
end

# `lhs ~ law` in a cell, as Julia reads it: one law, and `lhs` one draw from it.
# A latent through a bijection (`T::shares(total) ~ …`) draws from its law
# without the bijection's internal keywords (`_brm_cell_bijection`): `shares`
# gives it an entry per entry of the law's arguments, so its law is the dotted
# one, and a simplex latent is one draw of its `Dirichlet`.
function _brm_cell_draw!(reader::_BRMCellReader, scope::_BRMScope, stmt::Expr)
    lhs, law = stmt.args[2], stmt.args[3]
    spec = _brm_cell_bijection(law)
    law = isnothing(spec) ? law : spec.law
    created(array) = array isa Symbol && _brm_isdefined(scope, array) &&
        !_brm_is_absent(scope, array) && _brm_lookup(scope, array) isa Vector{Any}
    latent = lhs isa Symbol && !_brm_isdefined(scope, lhs)
    stored = Meta.isexpr(lhs, :ref) && created(lhs.args[1])
    # A component binds its return value in the cell. Calling the component
    # object like a distribution would give a MethodError, yet broadcasting
    # that same call over an empty input succeeds without calling it once.
    # Read the body in its own scope and resume checking the caller's uses.
    component = latent ? _brm_component_cell_head(law, scope.mod) : nothing
    if !isnothing(component)
        get(task_local_storage(), _BRM_BINDING_SYNTAX, true) && throw(_BRMDeferredCall())
        args, kwargs = _brm_arguments(@view(law.args[2:end]), scope)
        result = task_local_storage(_BRM_CELL_READER, nothing) do
            _brm_probe_component(ExprColumn(component, args...; kwargs...))
        end
        (isnothing(result) || ismissing(result)) && throw(_BRMDeferredCall())
        _brm_assign!(scope, lhs, result)
        return nothing
    end
    authored = get(reader.aligned, stmt, nothing)
    undotted = isxcall(authored, :~) && authored !== stmt
    # The authored law without the bijection's keywords, read beside `law`.
    written_law = isnothing(authored) ? nothing : authored.args[3]
    written_spec = isnothing(spec) ? nothing : _brm_cell_bijection(written_law)
    if !isnothing(written_spec)
        written_law = written_spec.law
        reader.aligned[law] = written_law
    end
    target = !undotted || latent || stored ? nothing : try
        _brm_interpret(lhs, scope)
    catch err
        err isa InterruptException && rethrow()
        nothing
    end
    if target isa AbstractArray
        ordinal = _brm_cell_ordinal_broadcast(scope.mod, written_law)
        if !isnothing(ordinal)
            return _brm_cell_issue!(reader, :law, authored,
                Expr(:call, :.~, authored.args[2], ordinal),
                "one ordinal draw is one category and every rating needs the whole threshold vector")
        end
    end
    reader.broadcast = undotted ? nothing : law
    reader.law = undotted
    value = try
        _brm_interpret(law, scope)
    catch err
        # A law the probe cannot build says nothing about an observation's
        # statement; a latent's value is what the statements below read.
        (latent || stored || err isa InterruptException) && rethrow()
        return nothing
    finally
        reader.broadcast = nothing
        reader.law = false
    end
    if undotted
        each = value isa Distributions.UnivariateDistribution && target isa AbstractArray
        if _brm_cell_laws(value) || each
            detail = each ? "`$(_brm_cell_text(authored.args[2]))` has $(length(target)) " *
                "$(length(target) == 1 ? "entry" : "entries"), and one draw of " *
                "`$(nameof(typeof(value)))` is a number" :
                something(_brm_cell_law_detail(reader, law), "the law has array arguments")
            respelled = _brm_cell_respelled(reader, written_law, law, each)
            written_lhs = isnothing(written_spec) ? authored.args[2] :
                Expr(:(::), authored.args[2],
                    Expr(:call, written_spec.bijection, written_spec.total))
            _brm_cell_issue!(reader, :law, authored,
                Expr(:call, :.~, written_lhs, respelled), detail)
        end
    end
    if latent
        _brm_assign!(scope, lhs, _brm_cell_draw_value(value))
    elseif stored
        _brm_probe_store!(scope, lhs, _brm_cell_draw_value(value))
    elseif lhs isa Symbol && _brm_is_absent(scope, lhs)
        # The statements below read what is drawn for an absent response. A
        # single law written with dots does not say how many entries it has.
        (undotted && value isa Distributions.UnivariateDistribution ||
            _brm_cell_laws(value) && length(value) > 1) &&
            _brm_assign!(scope, lhs, _brm_cell_draw_value(value))
    end
    nothing
end
# Why the innermost law call of `law` that Julia has no method for was refused.
_brm_cell_law_detail(_reader, _law) = nothing
function _brm_cell_law_detail(reader::_BRMCellReader, law::Expr)
    for arg in law.args
        detail = _brm_cell_law_detail(reader, arg)
        isnothing(detail) || return detail
    end
    startswith(get(reader.refused, law, ""), "Julia has no") ? reader.refused[law] : nothing
end

function _brm_cell_marked_plate(reader::_BRMCellReader, op::NamedColumn)
    backing = parent(op)
    target, law = getargs(backing, 2)
    body = first(getargs(law))
    marked = _BRMInlineBody(body.expression, body.scope, body.source, body.outputs,
        body.plate, body.follows_julia, _brm_cell_marked(reader, body.expression))
    NamedColumn(name(op), ExprColumn(~, target,
        ExprColumn(kernel, marked, Base.tail(getargs(law))...; getkwargs(law)...);
        getkwargs(backing)...))
end

# Read every `@plate for` cell of the finished model `entries`. While a backend
# is being built, a cell with whole-array calls gets its marked body in
# `resolved`, the model's resolved entries.
function _brm_julia_cells!(state::_BRMJuliaValues, entries, resolved)
    for (index, (key, op)) in enumerate(entries)
        op isa NamedColumn || continue
        backing = parent(op)
        _brm_is_plate_declaration(backing) || continue
        body = first(getargs(last(getargs(backing, 2))))
        reader = _BRMCellReader(key, body)
        try
            task_local_storage(_BRM_CELL_READER, reader) do
                Base.invokelatest(_brm_plate_cell_values, backing, state.probe; limit=1)
            end
        catch err
            err isa InterruptException && rethrow()
        end
        # The deprecated `kernel(...) do` takes a plate's dotted laws
        # (`_brm_closure_cell`) and keeps the per-entry reading of undotted
        # ones: its body is emitted as written, and only the arithmetic Julia
        # does not define for its operands is refused (user decision `1cqcuta`).
        body.follows_julia && state.final && !isempty(reader.whole) &&
            (resolved[index] = _brm_cell_marked_plate(reader, resolved[index]))
        # A pruned cell was read as authored when the model was built. Its
        # lowered statements no longer say which laws were written with dots.
        isnothing(body.plate) && body.follows_julia && continue
        for issue in reader.issues
            body.follows_julia || issue.kind === :refused || continue
            issue in state.issues || push!(state.issues, issue)
        end
    end
    nothing
end
