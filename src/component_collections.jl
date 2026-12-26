# A model-level component loop allocates over its records, independently of
# any observation plate. Emit one native plate for each selected declaration
# body. Record keys, counts and numeric fields stay in the bound design.
struct _BRMCollectionLoop
    item::Symbol
    source::Symbol
    target::Symbol
    key::Union{Nothing,Symbol}
    component::BRMComponent
    arguments::Vector{Any}
    record::Int
end

struct _BRMCollectionBuilder
    statements::Vector{Any}
    scope::Module
    occupied::Set{Symbol}
end
Base.deepcopy_internal(b::_BRMCollectionBuilder, seen::IdDict) =
    _BRMCollectionBuilder(Base.deepcopy_internal(b.statements, seen), b.scope, copy(b.occupied))

function _brm_collection_source(source::Expr)
    body = source.head === :(=) && Meta.isexpr(first(source.args), :call) ?
        last(source.args) : source
    Meta.isexpr(body, :for) && return Expr(:block, body)
    Meta.isexpr(body, :block) &&
        any(st -> Meta.isexpr(st, :for), body.args) ? body : nothing
end

function _brm_collection_loop(statement, scope)
    header, body = statement.args
    Meta.isexpr(header, :(=), 2) && all(x -> x isa Symbol, header.args) ||
        throw(ArgumentError("@brm: use `for item in records` for a component collection"))
    item, source = header.args
    statements = _brm_source_statements!(Any[], body)
    length(statements) == 1 && isxcall(only(statements), :~) || throw(ArgumentError(
        "@brm: a component loop binds one member with `blocks[item.id] ~ component(item)`"))
    _, lhs, rhs = only(statements).args
    Meta.isexpr(lhs, :ref, 2) && first(lhs.args) isa Symbol || throw(ArgumentError(
        "@brm: a collection member is bound as `blocks[item.id]` or `blocks[item]`"))
    target, index = lhs.args
    key = if index === item
        nothing  # use collection positions
    elseif Meta.isexpr(index, :., 2) && first(index.args) === item && last(index.args) isa QuoteNode
        last(index.args).value
    else
        throw(ArgumentError("@brm: a collection key must be a field of `$item`"))
    end
    component = Meta.isexpr(rhs, :call) ? _sb_cell_binding(scope, first(rhs.args)) : nothing
    component isa BRMComponent || throw(ArgumentError("@brm: a component loop calls an @brm function"))
    arguments = rhs.args[2:end]
    record = findall(isequal(item), arguments)
    length(record) == 1 && length(arguments) == length(component.inputs) &&
        isempty(component.keywords) || throw(ArgumentError(
        "@brm: pass the loop record once and supply the component's positional inputs"))
    _BRMCollectionLoop(item, source, target, key, component, arguments, only(record))
end

function _brm_collection_builder(source, scope)
    _brm_refuse_observe(source; calls=true)
    statements = Any[Meta.isexpr(st, :for) ? _brm_collection_loop(st, scope) : st
        for st in _brm_source_statements!(Any[], source)]
    loops = filter(st -> st isa _BRMCollectionLoop, statements)
    names = [loop.target for loop in loops]
    allunique(names) || throw(ArgumentError("@brm: duplicate component collection binding"))
    # Give the ordinary data-free inventory one representative call. It then
    # sees reads of parent declarations, including forward references.
    inventory = map(statements) do st
        st isa _BRMCollectionLoop || return st
        arguments = Any[arg === st.item ? st.source : arg for arg in st.arguments]
        Expr(:call, :~, st.target, Expr(:call, st.component, arguments...))
    end
    columns = setdiff(collect(Symbol, brm_columns(brm(Expr(:block, inventory...); mod=scope))), names)
    occupied = _brm_cell_value_refs!(Set{Symbol}(columns), source)
    BRMBuilder(_BRMCollectionBuilder(statements, scope, occupied), source,
        Tuple(sort!(unique!(columns))), scope)
end

_brm_record_field(record, key) = getproperty(record, key)
_brm_record_field(record::AbstractDict, key::Symbol) =
    haskey(record, key) ? record[key] : record[String(key)]

_brm_concat_members(left, right) = vcat(left, right)

# Joined declaration variants keep one result per member, in member order. A
# scalar member's cells are numbers and a vector member's cells are vectors;
# `vcat` of the two widens to `Vector{Any}`, which RK refuses under strict type
# stability. When the shapes differ, give each scalar member a length-one
# vector, as SBBRMI's ragged join does (`brm_member_vectors`), so the gathered
# field has one concrete element type. `brm_subject_value` reads either shape.
# The scalar members' rows are `vcat.(x)` rather than a comprehension: RK's JAX
# export translates a helper's lowered code only when it has no loop
# (reactivekernels-use §4j), and a comprehension lowers to one (snag
# `jax-source-membe-a8a378ae`).
const _BRMScalarMembers = AbstractVector{<:Real}
const _BRMVectorMembers = AbstractVector{<:AbstractVector{<:Real}}
_brm_concat_members(left::_BRMScalarMembers, right::_BRMVectorMembers) =
    _brm_concat_member_vectors(left, right)
_brm_concat_members(left::_BRMVectorMembers, right::_BRMScalarMembers) =
    _brm_concat_member_vectors(left, right)
_brm_concat_members(left::_BRMVectorMembers, right::_BRMVectorMembers) =
    _brm_concat_member_vectors(left, right)
function _brm_concat_member_vectors(left, right)
    T = promote_type(_brm_member_eltype(left), _brm_member_eltype(right))
    vcat(_brm_member_vectors(T, left), _brm_member_vectors(T, right))
end
_brm_member_eltype(x::_BRMScalarMembers) = eltype(x)
_brm_member_eltype(x::_BRMVectorMembers) = eltype(eltype(x))
_brm_member_vectors(::Type{T}, x::_BRMScalarMembers) where {T} = convert(Vector{Vector{T}}, vcat.(x))
_brm_member_vectors(::Type{T}, x::_BRMVectorMembers) where {T} = convert(Vector{Vector{T}}, x)

# A numeric cell axis is also the provenance for rebuilding columns from a new
# table of records. It is an ordinary integer vector to the two emitters, and
# both bind its `positions` (`_brm_data_vec`, `_rk_bound_column`).
struct _BRMCollectionAxis <: AbstractVector{Int}
    builder::_BRMCollectionBuilder
    collection::Symbol
    keys::Vector{Union{Int,Symbol}}
    positions::Vector{Int}
    path::Tuple{Vararg{Symbol}}
    # Public return carriers and the record field -> (component port, data column)
    # projection chosen by this variant. Names can be freshened by the compiler.
    returns::Tuple{Vararg{Symbol}}
    ports::NamedTuple
    # Generated grouping columns of this variant's parentblock margins,
    # mapped back to the authored field (or ordinary component argument).
    parent_groups::Dict{Symbol,Symbol}
    documentation::Tuple{Vararg{BRMDocumentation}}
    # The member predictors in a parent block whose R2D2 budget also allocates
    # population coefficients, `(; target, id, include)`.
    budgets::Vector{NamedTuple}
    # The code that tells this variant's generated names from its siblings', and
    # those names. Print calls them by the variant's members (`_brm_shown_names`).
    variant::Symbol
    names::Vector{Symbol}
end
Base.size(axis::_BRMCollectionAxis) = size(axis.positions)
Base.getindex(axis::_BRMCollectionAxis, i::Int) = axis.positions[i]
Base.IndexStyle(::Type{_BRMCollectionAxis}) = IndexLinear()
_brm_data_vec(::Symbol, axis::_BRMCollectionAxis) = axis.positions

function _brm_record_keys(loop, records)
    keys = Union{Int,Symbol}[]
    for (i, record) in enumerate(records)
        key = isnothing(loop.key) ? i : _brm_record_field(record, loop.key)
        key isa Union{Symbol,AbstractString,Integer} || throw(ArgumentError(
            "@brm: collection `$(loop.target)` needs a symbol, string or integer key, got $(repr(key))"))
        push!(keys, key isa AbstractString ? Symbol(key) : key)
    end
    allunique(keys) || throw(ArgumentError("@brm: duplicate keys in collection `$(loop.target)`"))
    keys
end

# A field read becomes a data port of this variant. Neither the label nor the
# field value becomes a literal in the emitted program.
function _brm_project_record(expr, record, fields, occupied)
    if Meta.isexpr(expr, :., 2) && expr.args[1] === record && expr.args[2] isa QuoteNode
        key = expr.args[2].value
        return get!(fields, key) do
            _rk_ast_fresh_name(string(record, "_", key), occupied)
        end
    elseif expr === record
        throw(ArgumentError("@brm: use a field of component record `$record` in a numeric declaration"))
    elseif expr isa Expr
        return Expr(expr.head, (_brm_project_record(arg, record, fields, occupied) for arg in expr.args)...)
    end
    expr
end

function _brm_variant_component(loop, selected, value, ports)
    original = loop.component
    formal = original.inputs[loop.record]
    fields = OrderedDict{Symbol,Symbol}()
    occupied = _brm_cell_value_refs!(Set{Symbol}(original.inputs), Expr(:block, selected..., value))
    body = _brm_project_record(Expr(:block, selected..., Expr(:return, value)), formal, fields, occupied)
    inputs = [s for s in original.inputs if s !== formal]
    append!(inputs, ports)
    append!(inputs, values(fields))
    source = Expr(:function, Expr(:call, original.name, inputs...), body)
    _brm_component(source, original.scope; header=_brm_component_header(original)), fields
end

function _brm_collection_variant!(out, frame, builder, occupied, loop, records, keys,
        positions, selected, value, variant, df, group_sources, public_names)
    name = loop.target
    before = copy(occupied)
    fresh(parts...) = _rk_ast_fresh_name(string(parts...), occupied)
    axis_name = fresh(name, "_axis_", variant)
    fields_prefix = string(name, "_", variant, "_")
    declarations = selected
    index = fresh("brm_entry")
    parent_groups = Dict{Symbol,Symbol}()
    declarations, ports, shared, budgets = _brm_parent_margins!(out, frame, occupied, loop,
        records, positions, keys, variant, declarations, index, df, parent_groups,
        builder.statements, builder.scope)
    group_sources === nothing || merge!(group_sources, parent_groups)
    component, fields = _brm_variant_component(loop, declarations, value, ports)
    args = Any[arg for (i, arg) in enumerate(loop.arguments) if i != loop.record]
    append!(args, shared)
    projection = Pair{Symbol,NamedTuple}[]
    for (key, formal) in fields
        column = fresh(fields_prefix, formal)
        frame[column] = [_brm_record_field(records[i], key) for i in positions]
        push!(projection, key => (; formal, column))
        push!(args, Expr(:ref, column, index))
    end
    member = fresh(name, "_member_", variant)
    returned = _brm_component_fields(component)
    results = isnothing(returned) ? [fresh(name, "_result_", variant)] :
        [fresh(name, "_result_", variant, "_", field) for field in Base.keys(returned)]
    member_results = isnothing(returned) ? only(results) :
        NamedTuple{Base.keys(returned)}(Tuple(results))
    # Keep the selected branch's original record-field spelling in doc paths.
    documentation = _brm_source_documentation(Expr(:block, selected...))
    frame[axis_name] = _BRMCollectionAxis(builder, name, keys[positions], positions, (last(results), member),
        Tuple(public_names), (; projection...), parent_groups, documentation, budgets,
        variant, sort!(collect(setdiff(occupied, before))))
    call = Expr(:call, component, args...)
    reads = isnothing(returned) ? [member] :
        [Expr(:., member, QuoteNode(field)) for field in Base.keys(returned)]
    body = Expr(:block, Expr(:call, :~, member, call),
        (Expr(:(=), Expr(:ref, result, index), read) for (result, read) in zip(results, reads))...)
    header = Expr(:(=), index, Expr(:call, :eachindex, axis_name))
    push!(out, Expr(:macrocall, Symbol("@plate"), nothing, Expr(:for, header, body)))
    member_results
end

function _brm_lower_collection!(out, frame, fields, builder, occupied, loop, df, group_sources)
    records = getproperty(df, loop.source)
    records isa Union{AbstractVector,Tuple} ||
        throw(ArgumentError("@brm: `$(loop.source)` must be a vector or tuple of records"))
    keys = _brm_record_keys(loop, records)
    (; body, value) = _brm_component_parts(loop.component.source)
    input = loop.component.inputs[loop.record]
    inputs = Dict{Symbol,Any}()
    for (formal, arg) in zip(loop.component.inputs, loop.arguments)
        arg === loop.item && continue
        if arg isa Symbol
            hasproperty(df, arg) && (inputs[formal] = getproperty(df, arg))
        elseif !(arg isa Expr)
            inputs[formal] = arg isa QuoteNode ? arg.value : arg
        end
    end
    groups = Dict{Tuple,Vector{Int}}()
    selected_bodies = Dict{Tuple,Vector{Any}}()
    has_fragments = any(_brm_has_record_rhs, body)
    for (i, record) in enumerate(records)
        decisions = Bool[]
        inputs[input] = record
        selected = _brm_select_declarations!(Any[], Expr(:block, body...), inputs, decisions)
        fragments = String[]
        if has_fragments
            map!(st -> _brm_select_record_rhs(st, input, record, fragments), selected, selected)
        end
        group = (Tuple(decisions), Tuple(fragments))
        push!(get!(Vector{Int}, groups, group), i)
        get!(selected_bodies, group, selected)
    end
    returned = _brm_component_fields(loop.component)
    public_names = isnothing(returned) ? [loop.target] : map(collect(Base.keys(returned))) do field
        name = _rk_ast_fresh_name(string(loop.target, "_", field), occupied)
        fields[(loop.target, field)] = name
        name
    end
    if isempty(groups)
        frame[loop.target] = _BRMCollectionAxis(builder, loop.target, keys, Int[], (),
            Tuple(public_names), (;), Dict{Symbol,Symbol}(), (), NamedTuple[], :all, Symbol[])
        for name in public_names
            frame[name] = frame[loop.target]
        end
        return
    end
    results, order = Any[], Int[]
    for group in sort!(collect(Base.keys(groups)))
        decisions, fragments = group
        variant = isempty(decisions) ? :all : Symbol(join(Int.(decisions)))
        if !isempty(fragments)
            variant = Symbol(variant, "_", bytes2hex(sha256(join(fragments, "\0")))[1:16])
        end
        # Native coordinates follow the stable keys, while the returned vector
        # below follows the supplied records. Reordering a labelled design
        # therefore never exchanges two fitted parameters.
        positions = groups[group]
        sort!(positions; by=i -> (keys[i] isa Symbol, keys[i]))
        push!(results, _brm_collection_variant!(out, frame, builder, occupied, loop, records, keys,
            positions, selected_bodies[group], value, variant, df, group_sources, public_names))
        append!(order, positions)
    end
    permutation = _rk_ast_fresh_name(string(loop.target, "_row_order"), occupied)
    frame[permutation] = invperm(order)
    for (i, name) in enumerate(public_names)
        parts = isnothing(returned) ? results : [r[i] for r in results]
        joined = foldl((a, b) -> Expr(:call, GlobalRef(@__MODULE__, :_brm_concat_members), a, b), parts)
        push!(out, Expr(:(=), name, Expr(:ref, joined, permutation)))
    end
end

function _brm_read_collection_fields(ex, fields)
    ex isa Expr || return ex
    if Meta.isexpr(ex, :., 2) && first(ex.args) isa Symbol && last(ex.args) isa QuoteNode
        field = (first(ex.args), last(ex.args).value)
        haskey(fields, field) && return fields[field]
    end
    Expr(ex.head, map(x -> _brm_read_collection_fields(x, fields), ex.args)...)
end

function _brm_collection_design(builder, df; group_sources=nothing)
    statements, columns = Any[], Dict{Symbol,Any}()
    occupied = copy(builder.occupied)
    fields = Dict{Tuple{Symbol,Symbol},Symbol}()
    for st in builder.statements
        if st isa _BRMCollectionLoop
            _brm_lower_collection!(statements, columns, fields, builder, occupied, st, df, group_sources)
        else
            push!(statements, st)
        end
    end
    isempty(fields) || (statements = map(st -> _brm_read_collection_fields(st, fields), statements))
    Expr(:block, statements...), columns
end

function (builder::_BRMCollectionBuilder)(df)
    # The records are read here, before the lowered model's builder runs.
    df = _brm_owned_data(df)
    source, columns = _brm_collection_design(builder, df)
    brm(source; mod=builder.scope)(_BRMReplayData(df, columns))
end

# Collection discovery walks declarations through the shared operation reader.
Base.@nospecializeinfer function _brm_collection_axes(@nospecialize(brmi::BRMI))
    axes = _BRMCollectionAxis[]
    for column in _brm_operation_values(brmi)
        column isa NamedColumn && parent(column) isa DataColumn || continue
        raw = parent(parent(column))
        raw isa _BRMCollectionAxis && push!(axes, raw)
    end
    axes
end

# ---- What print calls a variant ---------------------------------------------
#
# A generated name tells its variant by a code, guard bits and sometimes a
# digest (`endpoints_result_1_base`), so the emitted program depends on no
# record key. A reader cannot tell a member from it. Printed models and
# descriptions put the variant's member keys in place of the code
# (`endpoints_result_pd2_base`); the program, its draws and the declaration a
# fitted state stores keep the generated names.

# A key as part of a name. A key that starts with a digit gets a word before
# it, so that no shown name reads like another variant's code.
function _brm_key_label(key)
    text = replace(string(key), r"[^\p{L}\p{N}_]+" => "_")
    isempty(text) || isdigit(first(text)) ? "member" * text : text
end
# The members of one variant: all their keys, or the first and a count where
# the keys would make a long name.
function _brm_members_label(keys)
    labels = map(_brm_key_label, keys)
    all_keys = join(labels, "_")
    length(labels) == 1 || length(all_keys) <= 24 ? all_keys :
        string(first(labels), "_and_", length(labels) - 1, "_more")
end

function _brm_variant_name(axis, name, label)
    for part in ("_axis_", "_member_", "_result_", "_")
        stem = string(axis.collection, part)
        coded = string(stem, axis.variant)
        startswith(string(name), coded) && return string(stem, label, chopprefix(string(name), coded))
    end
    nothing
end

# Generated name => shown name, for every name whose variant has a code. The
# one variant of a component without conditions is already called `all`. A
# shown name is no other name of the model.
Base.@nospecializeinfer function _brm_shown_names(@nospecialize(brmi::BRMI))
    recorded = getfield(brmi, :names)
    isnothing(recorded) || return recorded
    shown = Dict{Symbol,Symbol}()
    axes = _brm_collection_axes(brmi)
    all(axis -> axis.variant === :all, axes) && return shown
    taken = Set{Symbol}(_brm_operation_names(brmi))
    for axis in axes
        union!(taken, axis.builder.occupied, axis.names)
    end
    labels = Set{Tuple{Symbol,String}}()
    for axis in axes
        axis.variant === :all && continue
        members = _brm_members_label(axis.keys)
        label, n = members, 1
        while (axis.collection, label) in labels
            label = string(members, "_", n += 1)
        end
        push!(labels, (axis.collection, label))
        for name in axis.names
            text = _brm_variant_name(axis, name, label)
            isnothing(text) || (shown[name] = _rk_ast_fresh_name(text, taken))
        end
    end
    shown
end

_brm_shown_name(::Nothing, name) = name
function _brm_shown_name(names::Dict{Symbol,Symbol}, name::Symbol)
    haskey(names, name) && return names[name]
    # A margin's SD is addressed per member as `<margin>_dummy_<i>`.
    margin = match(r"^(.+)(_dummy_\d+)$", string(name))
    isnothing(margin) && return name
    stem = Symbol(margin[1])
    haskey(names, stem) ? Symbol(names[stem], margin[2]) : name
end
_brm_shown_name(io::IO, name) = _brm_shown_name(get(io, :brm_names, nothing), name)

# Source with every generated name as print shows it. A component in call
# position becomes its definition, whose inputs can be generated names too.
_brm_shown_source(x, ::Nothing) = x
_brm_shown_source(x, ::Dict{Symbol,Symbol}) = x
_brm_shown_source(x::Symbol, names::Dict{Symbol,Symbol}) = _brm_shown_name(names, x)
_brm_shown_source(x::BRMComponent, names::Dict{Symbol,Symbol}) = _brm_shown_source(brm_source(x), names)
_brm_shown_source(x::Expr, names::Dict{Symbol,Symbol}) =
    x.head === :quote ? x : Expr(x.head, (_brm_shown_source(arg, names) for arg in x.args)...)

"""
    brm_collections(model)

The groups of members in a model's record collections, in the model's order.
A loop `for entry in entries; endpoints[entry.id] ~ block(entry, …); end` is one
collection. Members whose settings select the same statements of the component
share one group, and the model declares each group once.

Each group is `(; collection, members, names)`: the collection's name, its
members' keys, and one `generated => shown` pair for each name BRM made for the
group. The generated names are those of the program, its data and its draws.
Printed models and descriptions show the other ones, which contain the members'
keys.

```julia
group = only(g for g in brm_collections(model) if :pd2 in g.members)
Dict(group.names)[:endpoints_result_1_base]   # :endpoints_result_pd2_base
```

`model` is a bound model or a backend built from one.
"""
Base.@nospecializeinfer function brm_collections(@nospecialize(model::BRMI))
    shown = _brm_shown_names(model)
    Tuple((; axis.collection, members=Tuple(axis.keys),
            names=[name => _brm_shown_name(shown, name) for name in axis.names])
        for axis in _brm_collection_axes(model) if !isempty(axis.path))
end

# The backend plate has one native component call per declaration variant,
# with its first dimension indexing the records. Present the authored paths.
Base.@nospecializeinfer function _brm_collection_paths(@nospecialize(brmi::BRMI))
    Dict(axis.path => axis for axis in _brm_collection_axes(brmi) if !isempty(axis.path))
end

function _brm_collection_member(model, submodel, caller)
    if submodel isa Tuple{Symbol,Union{Int,Symbol}}
        collection, key = submodel
        for axis in _brm_collection_axes(model)
            axis.collection === collection || continue
            index = findfirst(isequal(key), axis.keys)
            isnothing(index) || return axis, index
        end
    end
    throw(ArgumentError("$caller: unknown record member `$submodel`; use (collection, key)"))
end

Base.@nospecializeinfer function _brm_collection_public_records(@nospecialize(brmi::BRMI), records)
    axes = _brm_collection_paths(brmi)
    isempty(axes) && return map(_brm_public_component_record, records)
    result = NamedTuple[]
    for record in records
        native = _brm_public_component_record(record)
        axis = length(record.path) < 2 ? nothing : get(axes, record.path[1:2], nothing)
        if isnothing(axis)
            push!(result, native)
            continue
        end
        loop = only(st for st in axis.builder.statements
            if st isa _BRMCollectionLoop && st.target === axis.collection)
        for key in axis.keys
            path = (axis.collection, key, record.path[3:end]...)
            definition = length(record.path) == 2 ? loop.component : native.definition
            push!(result, (; native..., path, definition, source=brm_source(definition)))
        end
    end
    Tuple(result)
end

Base.@nospecializeinfer function _brm_collection_replay_data(@nospecialize(brmi), @nospecialize(df);
        @nospecialize(group_sources=nothing))
    axes = _brm_collection_axes(brmi)
    isempty(axes) && return df
    _, columns = _brm_collection_design(first(axes).builder, df; group_sources)
    layout(axes) = Dict((axis.collection, axis.path) => axis.keys for axis in axes)
    training = layout(axes)
    rebound = layout(value for value in values(columns) if value isa _BRMCollectionAxis)
    training == rebound || throw(ArgumentError(
        "component collection membership or declarations changed; build a new model for these settings"))
    _BRMReplayData(df, columns)
end
