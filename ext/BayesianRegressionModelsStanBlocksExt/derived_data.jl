# Julia has already computed these values when StanBlocks sees the program.
# Record *data* dependencies, not all reads of the corresponding term in
# Stan. In particular a raw column can also size the intercept, and so count
# as a successful Stan read even though changing it leaves a stale predictor.
_sb_data_sources(x::Symbol) = (x,)
_sb_data_sources(x::_SBFactorSource) = (_sb_factor_source_column(x),)
_sb_data_sources(x::_BRMIndexedSource) = _brm_operation_references!(Set{Symbol}(), (x.value, x.index))
_sb_data_sources(x::AbstractColumn) = _brm_operation_references!(Set{Symbol}(), x)
_sb_data_sources(x::Tuple) = x

# A call may lift a component's prepared columns to a different scope. Use
# its actual keyword/plate bindings, never infer an input from a key prefix.
function _sb_lift_derived!(edges, derived, outputs, inputs)
    for (inner, sources) in pairs(derived)
        haskey(outputs, inner) || continue
        for source in sources
            arg = get(inputs, source, get(outputs, source, source))
            arg isa Union{Symbol,AbstractColumn} || continue
            union!(get!(Set{Symbol}, edges, outputs[inner]), _sb_data_sources(arg))
        end
    end
end

function _sb_preproc_dependencies!(edges, key, e)
    kind, ref, c = e.kind, e.raw_ref, e.const_
    bind(output, sources) = union!(get!(Set{Symbol}, edges, output), sources)
    if kind in (:center, :standardize, :zscale, :protect, :interaction, :matrix_predictor,
                :factor, :mo, :ranef_factor_dummy, :population_factor_dummy,
                :observation_weight, :gp, :rw, :joint_response)
        bind(key, _sb_data_sources(ref))
    elseif kind === :constant
        bind(key, ref.inputs)
    elseif kind === :group_index
        # A joined block fits one vocabulary across all of its grouping
        # columns. The position vector maps redrawn levels into that fit.
        redraw = get(c, :redraw, nothing)
        bind(key, isnothing(redraw) ? get(c, :columns, (ref,)) : redraw.columns)
        isnothing(redraw) || bind(redraw.keys.pos, redraw.columns)
        haskey(c, :by) && bind(c.stratum_idx_key, (ref, c.by))
    elseif kind === :total_group_design
        for record in c.columns
            bind(key, (c.group,))
            for column in (record.column, record.slope)
                isnothing(column.source) || bind(key, (column.source,))
                p = column.preprocess
                isnothing(p) || bind(key, _sb_data_sources(p.raw_ref))
            end
        end
    elseif kind === :multi_membership
        bind(key, ref.groups)
        # Without explicit weights each row is shared by its present members.
        bind(c.weight_key, something(ref.weights, ref.groups))
    elseif kind === :hsgp_level_value
        # A slope uses one value per fitted level. Changing either the
        # observed values or their row-to-level mapping requires a new table.
        bind(key, (ref, c.idx_key))
    elseif kind in (:spline, :tensor_spline, :hsgp)
        axes = _sb_data_sources(ref)
        settings = first.(get(c, :setting_fields, ()))
        mask = get(c, :rows_source, nothing)
        for (field, output) in pairs(_sb_preproc_outputs(key, e))
            bind(output, settings)
            # Fixed-domain frequencies and periodic harmonics do not depend
            # on the prediction rows. A fitted interval uses the masked axes.
            if kind === :hsgp && field !== :primary &&
                    (get(c, :cov, nothing) === :periodic || !isnothing(get(c, :domain_fits, nothing)))
                continue
            end
            bind(output, axes)
            isnothing(mask) || bind(output, (mask,))
        end
        if kind === :hsgp
            bind(key, get(c, :projection_sources, ()))
            index = get(c, :level_index, nothing)
            isnothing(index) || bind(key, (index.idx_key,))
        end
    elseif kind === :space_periodic_hsgp
        bind(key, ref[1:end-1])
        bind(c.keys.PHI_period, (last(ref),))
        for output in (key, c.keys.PHI_period, c.keys.omega2_space, c.keys.harmonics, c.keys.rho_lower)
            bind(output, first.(c.setting_fields))
        end
    elseif kind === :cdar
        bind(key, (first(ref),))
        bind(c.keys.group_idx, (last(ref),))
        haskey(c.keys, :L) && !isnothing(c.cor_key) && bind(c.keys.L, (c.cor_key,))
    elseif kind === :car
        bind(key, (first(ref),))
        for (field, output) in pairs(c.keys)
            field in (:row_idx, :n_struct, :n_nodes, :n_island) || bind(output, ref)
        end
    elseif kind === :gmrf
        state = c.prepared.state
        # The time and channel choose a field position. Mesh interpolation
        # weights depend only on the two spatial axes and the mesh.
        mesh = haskey(state, :vertices_source) ? (state.vertices_source, state.cells_source) : ()
        for (field, output) in pairs(c.keys)
            if field in (:index, :index1, :index2, :index3)
                bind(output, (ref..., mesh...))
            elseif field in (:weight1, :weight2, :weight3)
                bind(output, (ref[1], ref[2], mesh...))
            elseif field === :times && length(ref) >= 3
                bind(output, (ref[3],))
            elseif field in (:mass, :gval)
                bind(output, mesh)
            elseif field in (:east, :north, :minimum_distance)
                bind(output, ref[1:2])
            end
        end
    elseif kind === :kernel_ragged
        bind(key, c.is_lp ? Base.tail(ref) : ref)
        for field in (:order, :into)
            haskey(c, field) && bind(key, (c[field],))
        end
    elseif kind === :missing_response
        for output in (key, c.observed_key, c.missing_key)
            bind(output, (ref,))
        end
        totals = get(c, :totals, nothing)
        if !isnothing(totals)
            keys = _sb_mi_totals_keys(ref)
            for output in keys
                bind(output, (ref, totals.group, totals.cells))
            end
            bind(keys.residuals, (totals.total,))
        end
    elseif kind in (:missing_center, :missing_standardize, :missing_zscale)
        for output in (key, c.scale_key)
            bind(output, _sb_data_sources(ref))
        end
    elseif kind === :joint_missing_response
        for output in (key, c.obs_key, c.jobs_key, c.jmis_key)
            bind(output, ref)
        end
    elseif kind === :interval_censored_predictor
        for output in (key, c.lower_key, c.upper_key, c.exact_index_key, c.interval_index_key)
            bind(output, ref)
        end
    elseif kind === :coarsened_upper
        bind(key, (ref, c.lower))
    elseif kind === :brm_component
        inputs = Dict(zip(c.inputs, _brm_component_arguments(c.component, c.rhs)))
        _sb_lift_derived!(edges, c.fitted.model.derived, c.columns, inputs)
    elseif kind === :component_cell
        _sb_lift_derived!(edges, c.fitted.model.derived, c.columns, c.captures)
    elseif kind === :collection_cells
        _sb_lift_derived!(edges, first(c.fits).model.derived, c.prepared, c.inputs)
    elseif kind === :cell_formulas
        cell = first(c.cells)
        _sb_lift_derived!(edges, _sb_derived_data(cell.data, cell.preproc), c.owned, Dict{Symbol,Symbol}(c.inputs))
    end
    # Fitted model geometry, counts, pass-through observations and replay
    # bookkeeping (including opaque hook call records) have no column edges.
    nothing
end

function _sb_derived_data(data, preproc, assignments=())
    edges = Dict{Symbol,Set{Symbol}}()
    for a in assignments
        # A scalar assignment used inline (e.g. mean(x)) never gets a data
        # key of its own. Include the backing columns it reads as well.
        raw = _rk_raw_data_columns!(Dict{Symbol,Any}(), a.node)
        edges[a.name] = union(a.inputs, keys(raw))
    end
    for (key, entry) in preproc
        _sb_preproc_dependencies!(edges, key, entry)
    end
    # An interaction can read an already prepared column. Protect both direct
    # changes to that operand and changes to its raw inputs, even if a middle
    # column was pruned before constructing the model.
    derived = Dict{Symbol,Tuple}()
    for (output, inputs) in edges
        haskey(data, output) || continue
        sources = Set{Symbol}()
        pending = collect(inputs)
        while !isempty(pending)
            source = pop!(pending)
            (source === output || source in sources) && continue
            push!(sources, source)
            haskey(edges, source) && append!(pending, edges[source])
        end
        isempty(sources) || (derived[output] = Tuple(sort!(collect(sources))))
    end
    (; derived...)
end
