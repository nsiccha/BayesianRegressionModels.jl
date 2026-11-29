
# The Julia method a shared helper's Stan builtin call resolves to.
modified_bessel_second_kind(order::Integer, x::Real) = besselk(order, x)


_sb_is_direct_term(::typeof(gmrf)) = true
function _sb_emit_direct_expr!(stmts, data, target::Symbol, ::typeof(gmrf), term,
        summands; term_overrides=Dict{Symbol,Any}(), kwargs...)
    push!(summands, _sb_predictor_term!(stmts, data, gmrf, term; target, term_overrides))
end
_sb_term_slot_config(::Val{:spatial_length}, entry) =
    _sb_gp_scale_prior(entry.spec, _sb_term_prior_spelling(entry))
_sb_term_slot_config(::Val{:temporal_length}, entry) =
    _sb_gp_scale_prior(entry.spec, _sb_term_prior_spelling(entry))


function _brm_gmrf_factor_data(mesh)
    p, G = mesh.factor_pattern, mesh.factor_stiffness
    (; permutation=p.permutation, mass=mesh.factor_mass,
       gptr=G.colptr, grow=rowvals(G), gval=nonzeros(G),
       lptr=p.colptr, lrow=p.rowval, previous_ptr=p.previous_ptr,
       previous_col=p.previous_col, previous_pos=p.previous_pos)
end

# A footprint's pattern tables with absolute positions and lags, for the
# Stan helpers above: they evaluate each conditional without the native tables.
function _brm_gmrf_footprint_data(f::_BRMGMRFFootprint)
    npatterns = length(f.pattern_ptr) - 1
    item_position = Vector{Int}(undef, length(f.item_position))
    item_lag = Vector{Float64}(undef, length(f.item_lag))
    origin = Vector{Int}(undef, npatterns)
    state_pattern = Vector{Int}(undef, length(f.position))
    for p in 1:npatterns
        origin[p] = f.geometry_position[f.geometry_ptr[p]]
        for q in f.item_ptr[p]:(f.item_ptr[p + 1] - 1)
            item_position[q] = f.geometry_position[f.geometry_ptr[p] + f.item_position[q] - 1]
            item_lag[q] = f.lag[f.lag_ptr[p] + f.item_lag[q] - 1]
        end
        for slot in f.pattern_ptr[p]:(f.pattern_ptr[p + 1] - 1)
            state_pattern[f.pattern_states[slot]] = p
        end
    end
    (; east=f.east, north=f.north, origin, item_ptr=f.item_ptr, item_position, item_lag,
       pattern_ptr=f.pattern_ptr, pattern_states=Vector{Int}(f.pattern_states),
       neighbor_ptr=f.neighbor_ptr, neighbor=Vector{Int}(f.neighbor), state_pattern, M=f.max_items)
end

_sb_gmrf_data(prepared) = get(prepared.state, :multiresolution, nothing) !== nothing ?
    _sb_gmrf_multiresolution_data(prepared) : prepared.state.neighbors === nothing ?
    _sb_gmrf_mesh_data(prepared) : _sb_gmrf_footprint_data(prepared)

function _sb_gmrf_footprint_data(prepared)
    s = prepared.state
    (; n_field=s.footprint.ncoordinates, _brm_gmrf_footprint_data(s.footprint)..., index=s.index)
end

function _sb_gmrf_mesh_data(prepared)
    s = prepared.state
    (; n_field=s.layout.ncoordinates,
       times=s.times, _brm_gmrf_factor_data(s.mesh)...,
       index1=s.indices[:, 1], index2=s.indices[:, 2], index3=s.indices[:, 3],
       weight1=s.weights[:, 1], weight2=s.weights[:, 2], weight3=s.weights[:, 3])
end

# A fresh replay's read-support count: the new data's value of the field that
# held it, else the fitted count (a literal, or a field the data omits).
function _sb_gmrf_fresh_count(df, state, option::Symbol)
    source = get(state, Symbol(option, :_source), nothing)
    (source === nothing || !_brm_df_has_column(df, source)) && return getproperty(state, option)
    _brm_gmrf_count(option, _brm_df_column(df, source))
end

function _sb_replay_gmrf!(new_data, new_preproc, handled, key, e, df, freeze)
    training = e.const_.prepared
    rows = Dict{Symbol,Any}(s => _brm_df_column(df, s) for s in training.source)
    if !freeze && get(training.state, :multiresolution, nothing) !== nothing
        state = training.state
        times = _brm_gmrf_times(_brm_gmrf_row_time(training.source, rows))
        channels = _brm_gmrf_has_channel(training.source) ? _brm_fit_levels(rows[training.source[4]]) : [1]
        if state.correlation !== nothing
            all(c -> c in state.channels, channels) || throw(ArgumentError(
                "gmrf replay with channel correlation cannot introduce new channel labels"))
            channels = state.channels
        end
        multiresolution = _sb_gmrf_fresh_count(df, state, :multiresolution)
        support = _brm_multiresolution_support(rows[training.source[1]], rows[training.source[2]],
            _brm_gmrf_row_time(training.source, rows), length(channels); rank=multiresolution)
        training = _BRMPreparedTerm(gmrf, training.source,
            merge(state, (; times, channels, support, multiresolution)), training.dependencies)
    elseif !freeze && training.state.neighbors !== nothing
        # A fresh fit's footprint is its own rows' read pairs.
        state = training.state
        times = _brm_gmrf_times(_brm_gmrf_row_time(training.source, rows))
        channels = _brm_gmrf_has_channel(training.source) ? _brm_fit_levels(rows[training.source[4]]) : [1]
        if state.correlation !== nothing
            all(c -> c in state.channels, channels) || throw(ArgumentError(
                "gmrf replay with channel correlation cannot introduce new channel labels"))
            channels = state.channels
        end
        neighbors = _sb_gmrf_fresh_count(df, state, :neighbors)
        footprint = _brm_vecchia_footprint(rows[training.source[1]], rows[training.source[2]],
            _brm_gmrf_row_time(training.source, rows), length(channels); neighbors)
        training = _BRMPreparedTerm(gmrf, training.source,
            merge(state, (; times, channels, footprint, neighbors)), training.dependencies)
    elseif !freeze
        state = training.state
        vertices = _brm_df_column(df, state.vertices_source)
        cells = _brm_df_column(df, state.cells_source)
        mesh = _brm_gmrf_mesh(vertices, cells)
        times = _brm_gmrf_times(_brm_gmrf_row_time(training.source, rows))
        channels = _brm_gmrf_has_channel(training.source) ?
            _brm_fit_levels(rows[training.source[4]]) : [1]
        # A declared correlation retains its channel labels, including when
        # some channels have no replay rows. Changing that joint law needs a
        # new formula, as for the other correlated structured terms.
        if state.correlation !== nothing
            all(c -> c in state.channels, channels) || throw(ArgumentError(
                "gmrf replay with channel correlation cannot introduce new channel labels"))
            channels = state.channels
        end
        layout = _BRMGMRFStateLayout(size(vertices, 1), channels, times)
        training = _BRMPreparedTerm(gmrf, training.source,
            merge(state, (; vertices, cells, mesh, times=layout.times, channels=layout.channels, layout,
                          nvertices=size(vertices, 1))), training.dependencies)
    end
    # A frozen replay keeps the fitted support, which a data-valued count sized.
    freeze && _sb_check_replay_settings(df, :gmrf, Tuple(
        source => getproperty(training.state, option)
        for option in (:neighbors, :multiresolution)
        for source in (get(training.state, Symbol(option, :_source), nothing),)
        if source !== nothing))
    prepared = _brm_replay_gmrf(training, (; data=rows))
    for (name, value) in pairs(_sb_gmrf_data(prepared))
        owned = e.const_.keys[name]
        new_data[owned] = value
        push!(handled, owned)
    end
    s = prepared.state
    if s.correlation === nothing
        new_data[e.const_.L_key] = Matrix{Float64}(I, length(s.channels), length(s.channels))
        push!(handled, e.const_.L_key)
    end
    s.neighbors === nothing && get(s, :multiresolution, nothing) === nothing &&
        push!(handled, s.vertices_source, s.cells_source)
    new_preproc[key] = PreprocEntry(:gmrf, merge(e.const_, (; prepared)), e.raw_ref, true)
end

function _sb_predictor_term!(stmts, data, ::typeof(gmrf), term;
        target::Symbol, term_overrides=Dict{Symbol,Any}(),
        term_scope::Symbol=:population, kwargs...)
    arguments = _brm_gmrf_arguments(term)
    footprint = arguments.neighbors !== nothing
    multiresolution = arguments.multiresolution !== nothing
    raw = (arguments.axes..., (arguments.time === nothing ? () : (arguments.time,))...,
        (arguments.channel === nothing ? () : (arguments.channel,))...,
        (footprint || multiresolution ? () : (arguments.mesh.vertices, arguments.mesh.cells))...)
    inner = Dict{Symbol,Any}(_sb_inner_data(:gmrf, value) for value in raw)
    prepared = _brm_prepare_term(term, target, (; data=inner))
    # Preparation here receives raw support data, while the resolved prior
    # configurations arrive separately. Preserve those same configurations in
    # fitted metadata, so replay and descriptions agree with the emitted law.
    prior_keys = (:sigma_prior, :spatial_prior, :temporal_prior)
    priors = map(prior_keys, (:sigma, :spatial_length, :temporal_length)) do key, slot
        # A spatial field keeps its constant temporal length (no address reaches it).
        slot === :temporal_length && arguments.time === nothing &&
            return getproperty(prepared.state, key)
        cfg = _sb_term_cfg(term_overrides, term, slot)
        _sb_refuse_derived(cfg, "a `gmrf` parameter")
        isnothing(cfg) ? getproperty(prepared.state, key) :
            _sb_known_cfg(cfg) ? _BRMKnownTermValue(cfg.known) : cfg.prior
    end
    prepared = _BRMPreparedTerm(gmrf, prepared.source,
        merge(prepared.state, NamedTuple{prior_keys}(priors)), prepared.dependencies)
    state = prepared.state
    stem = Symbol("gmrf_", target, "_", join(prepared.source, "_"))
    _sb_record_term_binding!(data, stem, target, term; scope=term_scope,
        family=:gmrf, term_label=stem, term_parameters=_brm_gmrf_parameter_bindings(term))
    field_data = _sb_gmrf_data(prepared)
    keys_ = NamedTuple{keys(field_data)}(map(key -> Symbol(stem, :_, key), keys(field_data)))
    for (name, value) in pairs(field_data)
        key = keys_[name]
        haskey(data, key) && error("sbimpl: gmrf reserves data key `$key`")
        data[key] = value
    end
    L_key = if state.correlation === nothing
        key = Symbol(stem, :_L)
        data[key] = Matrix{Float64}(I, length(state.channels), length(state.channels))
        key
    else
        if state.correlation.kind === :data
            # The named matrix can also be present as a raw model input.
            # It is a fitted constant, just like its Cholesky factor.
            cor_name, cor_value = _sb_inner_data(:gmrf, arguments.cor)
            data[cor_name] = cor_value
            _sb_record_static!(data, cor_name)
        end
        _sb_level_correlation_factor!(data, state.correlation)
    end
    _sb_record_preproc!(data, footprint || multiresolution ? keys_.index : keys_.index1, PreprocEntry(:gmrf,
        (; prepared, keys=keys_, L_key), prepared.source, true))
    submodel = _sb_gmrf_submodel_expr(term_overrides, term, footprint; multiresolution)
    push!(stmts, Expr(:call, :~, stem, _sb_term_model_call(submodel, term_overrides, term;
        data, stem, L=L_key, keys_...)))
    stem
end
