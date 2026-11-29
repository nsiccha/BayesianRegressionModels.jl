# Formulas and nested plates need each record's actual design, including
# the subject counts and observed rows. The native submodel body is shared.
function _brm_collection_cell_calls(component, symbolic, columns, count)
    if !any(_is_brm_plate, _brm_component_parts(component.source).body) &&
            isempty(linear_predictors(_brm_component_instance(component, symbolic)))
        return nothing
    end
    arguments = _brm_component_arguments(component, symbolic)
    map(1:count) do i
        values = map(arguments) do arg
            if arg isa NamedColumn && haskey(columns, name(arg))
                return NamedColumn(name(arg), DataColumn(columns[name(arg)][i]))
            end
            arg
        end
        ExprColumn(component, values...)
    end
end

struct _BRMCollectionCellReplay
    fits::Vector{SBBRMI}
    inputs::Dict{Symbol,Symbol}
    prepared::Dict{Symbol,Symbol}
end
Base.deepcopy_internal(r::_BRMCollectionCellReplay, ::IdDict) = r


function _sb_replay_collection_cells!(data, preproc, handled, key, entry, df, freeze)
    record = entry.const_
    fits = SBBRMI[reprocess(fit,
        (; (formal => _brm_df_column(df, outer)[i] for (formal, outer) in record.inputs)...);
        freeze_constants=freeze) for (i, fit) in enumerate(record.fits)]
    for (inner, outer) in record.prepared
        data[outer] = [fit.data[inner] for fit in fits]
        push!(handled, outer)
    end
    preproc[key] = PreprocEntry(:collection_cells,
        _BRMCollectionCellReplay(fits, record.inputs, record.prepared), entry.raw_ref, true)
end
