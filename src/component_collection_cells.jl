# Formulas and nested plates need each record's actual design, including
# the subject counts and observed rows. The native submodel body is shared.
function _brm_collection_member_context(f, axis, i)
    try
        f()
    catch err
        err isa ErrorException || rethrow()
        error("BRM component: record member `($(repr(axis.collection)), ",
              "$(repr(axis.keys[i])))`: ", err.msg)
    end
end

function _brm_collection_cell_calls(component, symbolic, columns, count)
    if !any(_is_brm_plate, _brm_component_parts(component.source).body) &&
            isempty(linear_predictors(_brm_component_instance(component, symbolic)))
        return nothing
    end
    arguments = _brm_component_arguments(component, symbolic)
    cells = _brm_call_cells(symbolic)
    map(1:count) do i
        values = map(arguments) do arg
            if arg isa NamedColumn && haskey(columns, name(arg))
                return NamedColumn(name(arg), DataColumn(columns[name(arg)][i]))
            end
            arg
        end
        member = ExprColumn(component, values...)
        isempty(cells.names) && isempty(cells.inputs) && isempty(cells.shapes) ? member : _brm_with_component_cells(member, cells)
    end
end

struct _BRMCollectionCellReplay
    fits::Vector{SBBRMI}
    inputs::Dict{Symbol,Symbol}
    prepared::Dict{Symbol,Symbol}
end
Base.deepcopy_internal(r::_BRMCollectionCellReplay, ::IdDict) = r


# The member ports a resample re-emission sizes by their replay levels: those
# of the record fields `resample_groups` named (`fields`; `nothing` outside a
# resample).
function _sb_member_cv_ports(axis, fields)
    isnothing(fields) && return Set{Symbol}()
    Set{Symbol}(port.formal for (field, port) in pairs(axis.ports) if field in fields)
end

# A member groups its own effects by a port when its fit records that port's
# level coding (`hsgp(...; by = entry.g)`, or `(1 | q | entry.g)` without
# `parentblock`, whose margin the parent owns instead).
_sb_member_groups_by(fit, port::Symbol) =
    any(e -> e.kind === :group_index && e.raw_ref === port, values(fit.preproc))

# The `resample_groups` selectors that name a record field some member groups
# its own effects by, and per `:collection_cells` record the member ports they
# select. A selector names the authored field, as for a `parentblock` margin
# (`:time_subject` for `by = entry.time_subject`).
function _sb_member_group_selection(preproc, source, groups)
    selection = Dict{Symbol,Set{Symbol}}()
    fields = Set{Symbol}()
    isempty(groups) && return (; selection, fields)
    for axis in _brm_collection_axes(source)
        isempty(axis.path) && continue
        for (key, e) in preproc
            e.kind === :collection_cells && e.raw_ref === first(axis.path) || continue
            for (field, port) in pairs(axis.ports)
                field in groups || continue
                any(fit -> _sb_member_groups_by(fit, port.formal), e.const_.fits) || continue
                push!(get!(Set{Symbol}, selection, key), port.formal)
                push!(fields, field)
            end
        end
    end
    (; selection, fields)
end

# The authored member address of a `:collection_cells` record's i-th fit, for
# messages: `(collection, key)` and the record field behind each port.
function _sb_member_address(source, raw_ref, i)
    for axis in _brm_collection_axes(source)
        !isempty(axis.path) && first(axis.path) === raw_ref || continue
        fields = Dict(port.formal => field for (field, port) in pairs(axis.ports))
        return (; member=(axis.collection, axis.keys[i]), fields)
    end
    nothing
end

# A replay failure names its member. An unseen grouping level also names the
# call that draws it, rather than only the member's generated input port.
function _sb_member_replay_error(err, source, raw_ref, i)
    err isa ErrorException || rethrow(err)
    address = _sb_member_address(source, raw_ref, i)
    isnothing(address) && rethrow(err)
    m = occursin("has unseen level", err.msg) ?
        match(r"grouping column `([^`]+)`", err.msg) : nothing
    port = isnothing(m) ? nothing : Symbol(m.captures[1])
    field = isnothing(port) ? nothing : get(address.fields, port, nothing)
    collection, key = address.member
    route = isnothing(field) ? "" :
        " The member groups by its record field `$field`: " *
        "`reprocess(fit, rows; resample_groups=[:$field])` draws its levels " *
        "(also levels it was not fitted on) from the fitted law for a new " *
        "population, and `population_model` of that replay with " *
        "`groups=:$field` sets them to zero; otherwise replay only the levels " *
        "the member was fitted on."
    error("sbimpl: reprocess: record member `($(repr(collection)), $(repr(key)))` ",
          "of collection `$collection`: ", err.msg, route)
end

function _sb_replay_collection_cells!(data, preproc, handled, key, entry, df, freeze;
        source=nothing)
    record = entry.const_
    fits = SBBRMI[try
            reprocess(fit,
                _brm_owned_columns(Dict{Symbol,Any}(formal => _brm_df_column(df, outer)[i]
                    for (formal, outer) in record.inputs));
                freeze_constants=freeze)
        catch err
            isnothing(source) && rethrow()
            _sb_member_replay_error(err, source, entry.raw_ref, i)
        end for (i, fit) in enumerate(record.fits)]
    for (inner, outer) in record.prepared
        data[outer] = [fit.data[inner] for fit in fits]
        push!(handled, outer)
    end
    preproc[key] = PreprocEntry(:collection_cells,
        _BRMCollectionCellReplay(fits, record.inputs, record.prepared), entry.raw_ref, true)
end
