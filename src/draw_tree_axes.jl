# ==============================================================================
# draw_tree_axes.jl — the coordinate axes of a formula term's array carriers,
# for `brm_output_tree` (ext/BayesianRegressionModelsTreeArraysExt.jl).
#
# A formula term (`mo`, `hsgp`, `s`, `t2`, `rw`, `dar`, `cdar`, `car`) owns
# vector and matrix parameters whose elements mean something: an increment into
# an ordinal level, a basis function, a step of a fitted time grid, an area.
# The labels come from what the emitter recorded for the term (its
# preprocessing record, the data it bound, the grouped-block plan), never from
# a parsed coordinate name, and they follow the same per-coordinate meaning
# `brm_coordinate_transport` pairs the carriers by.
# ==============================================================================

"""
    _brm_term_output_axes(d::BRMDescriptor, output::BRMOutput)

The labelled axes of a formula term's array-valued carrier `output`, or
`nothing` when `output` is not one. The result is `(; axes, layout)`: `axes`
are `name => labels` pairs in the order the tree presents them, and `layout`
gives their positions in the carrier's element order, fastest first (the
column-major order `_brm_element_coordinates` returns elements in). A term
carrier whose elements carry no recorded label keeps its named axis with
1-based positions.
"""
function _brm_term_output_axes(d::BRMDescriptor, output::BRMOutput)
    isnothing(output.dims) && return nothing
    grouped = _brm_grouped_hsgp_output_axes(d, output)
    isnothing(grouped) || return grouped
    owner = _brm_output_term_owner(d, output)
    isnothing(owner) && return nothing
    axes = owner.carrier === :value ? _brm_term_value_axes(d, output) :
        _brm_term_carrier_axes(getf(owner.entry.value), owner.entry.value,
                               Val(owner.carrier), d, output)
    isnothing(axes) && return nothing
    (; axes, layout=ntuple(identity, length(axes)))
end

# The formula term whose statement declares `output`, and the name of the
# carrier within that statement: `output` is `<statement>_<carrier>` exactly
# when the term's emitter declared that carrier (the forward rule
# `brm_term_coordinates` resolves parameter roles by).
function _brm_output_term_owner(d::BRMDescriptor, output::BRMOutput)
    isnothing(output.declaration) && return nothing
    for logical in output.predictors
        for entry in _brm_term_coordinate_entries(d.plan.parent, logical)
            owners = _brm_term_owners(d, logical, entry)
            length(owners) == 1 || continue
            declaration = only(owners).declaration
            declaration.target === output.declaration.target || continue
            stem = _brm_stan_name(declaration)
            # The statement's own output: the term's per-row value (`:value`,
            # or `mo`'s design column), which the linear predictor adds.
            output.name === stem && return (; entry, carrier=:value)
            for carrier in _brm_term_carriers(getf(entry.value), entry.value)
                Symbol(stem, :_, carrier) === output.name &&
                    return (; entry, carrier)
            end
            return nothing
        end
    end
    nothing
end

# The array carriers each term's emitter declares, by their local name in the
# term's statement (StanBlocks inlines `<statement>_<local>`).
_brm_term_carriers(_f, _t) = ()
_brm_term_carriers(::Union{typeof(mo),typeof(mo1)}, _t) = (:simplex_incr,)
_brm_term_carriers(::typeof(hsgp), _t) = (:beta_raw, :beta_partial, :sqrt_spd, :rho,
    :rho_space, :space_scale, :period_scale,
    :beta_scaled, :beta_level, :rho_vec, :sigma_vec, :r_rho, :eta_rho, :r_sigma, :eta_sigma)
_brm_term_carriers(::typeof(s), _t) = (:b_fixed, :b_pen_raw, :b_pen, :sd_pen)
_brm_term_carriers(::typeof(t2), _t) =
    (:b_fixed, :b_rr_raw, :b_rn_raw, :b_nr_raw, :b_rr, :b_rn, :b_nr, :sd_pen)
_brm_term_carriers(::typeof(dar), _t) = (:z,)
_brm_term_carriers(::typeof(rw), _t) = (:z, :z_new, :phi, :basis)
_brm_term_carriers(::typeof(cdar), _t) = (:eta, :eta_new, :eta_lev)
_brm_term_carriers(::typeof(car), _t) = (:phi, :theta, :effects)

_brm_term_carrier_axes(_f, _t, _carrier, _d, _output) = nothing

# A term's per-row value adds to its linear predictor element by element, so it
# has the predictor's observation positions.
function _brm_term_value_axes(d, output)
    rows = [o for o in d.outputs if o.role === :linear_predictor &&
            o.logical in output.predictors && !isnothing(o.dims)]
    length(output.dims) == 1 && !isempty(rows) &&
        all(o -> o.dims == output.dims && isnothing(o.segments), rows) || return nothing
    (:observation => Base.OneTo(only(output.dims)),)
end

# `mo(c)` / `mo1(c)`: increment `j` moves the effect from fitted level `j` into
# level `j + 1`, so each is labelled by the level it moves into. Both emitters
# record the fitted levels with the concentration (`_sb_mo_alpha!`).
function _brm_term_carrier_axes(::Union{typeof(mo),typeof(mo1)}, _t, ::Val{:simplex_incr},
                                d, output)
    entry = get(d.plan.preproc, Symbol(output.declaration.target, :_alpha), nothing)
    entry isa PreprocEntry && entry.kind === :mo_alpha || return nothing
    (:step => entry.const_.levels[2:end],)
end

# `hsgp(x...)`: weights and spectral densities are one per basis function
# (for several axes, the flat position `brm_coordinate_transport` pairs by; a
# periodic basis holds a cosine and a sine per harmonic), and length scales
# one per input axis, named by the axis column (a spatial × periodic term,
# `periodic = t`, samples two: the spatial one its spatial axes share, then the
# periodic one, on `:kernel`; its per-axis copy `rho_space` covers the spatial
# columns, and its spatial and periodic spectral weights are per basis column).
# A grouped term's
# (`by = g`) scaled weights are levels × basis (with `cor = multigroup(...)`,
# so are the level weights interpolated from its inducing grid), its spectral
# densities too when a hyper-predictor gives each level its own, and a
# hyper-predictor's per-level values are one per level of `g`.
const _BRM_HSGP_LEVEL_CARRIERS = (:rho_vec, :sigma_vec, :r_rho, :eta_rho, :r_sigma, :eta_sigma)
function _brm_term_carrier_axes(::typeof(hsgp), t, ::Val{carrier}, d, output) where {carrier}
    if carrier in (:rho, :rho_space)
        inputs = Symbol[name(_sb_named_inner(:hsgp, a)) for a in getargs(t)]
        if haskey(getkwargs(t), :periodic)
            carrier === :rho &&
                return prod(output.dims) == 2 ? (:kernel => [:space, :period],) : nothing
            inputs = inputs[1:end-1]
        end
        return length(inputs) == prod(output.dims) ? (:input => inputs,) : nothing
    end
    block = haskey(getkwargs(t), :by) ?
        _brm_grouped_hsgp_block(d, output.declaration.target) : nothing
    if !isnothing(block) && length(output.dims) == 2
        carrier in (:beta_scaled, :beta_level, :sqrt_spd) &&
            output.dims == (length(block.levels), block.n_basis) || return nothing
        return (:level => block.levels, :basis => Base.OneTo(block.n_basis))
    end
    carrier in (:beta_raw, :beta_partial, :sqrt_spd, :space_scale, :period_scale) &&
        return (:basis => Base.OneTo(prod(output.dims)),)
    carrier in _BRM_HSGP_LEVEL_CARRIERS && !isnothing(block) &&
        return (:level => block.levels,)
    nothing
end

# `s(x)` and `t2(x, z)`: fixed (null-space) and penalized coefficients by
# their position within the block; the penalty scales by position, or for
# `t2` by the block each scales, the names `sd(lp, t2(x, z), block)` takes.
_brm_term_carrier_axes(::Union{typeof(s),typeof(t2)}, _t, ::Val, _d, output) =
    (:basis => Base.OneTo(prod(output.dims)),)
_brm_term_carrier_axes(::typeof(s), _t, ::Val{:sd_pen}, _d, output) =
    (:penalty => Base.OneTo(prod(output.dims)),)
_brm_term_carrier_axes(::typeof(t2), _t, ::Val{:sd_pen}, _d, output) =
    (:penalty => collect(_SB_T2_BLOCKS),)

# `dar(time)`: the path starts at zero on the first row, and innovation `t`
# moves it to row `t + 1`, so each is labelled by the time it moves into.
function _brm_term_carrier_axes(::typeof(dar), _t, ::Val{:z}, d, output)
    time = get(d.plan.data, get(output.declaration.keywords, :time, nothing), nothing)
    time isa AbstractVector || return nothing
    (:step => time[2:end],)
end

# `rw(time)` over the sorted distinct times its preprocessing record holds:
# a zero-start walk's innovation `t` moves it into step `t + 1`, a sum-to-zero
# walk's standardized values are one per step at order 1, and at order 2 its
# `basis` (mean, slope, second-difference coordinates) has positions only.
function _brm_walk_record(d, output, key::Symbol, kind::Symbol)
    entry = get(d.plan.preproc, get(output.declaration.keywords, key, nothing), nothing)
    entry isa PreprocEntry && entry.kind === kind ? entry.const_ : nothing
end
# The fitted steps, and the steps a replay appends when its record holds them
# (an unfrozen replay's). A frozen forecast's record keeps only the fitted
# grid, so the values of its appended steps are not known here.
function _brm_walk_steps(d, record)
    n = get(d.plan.data, record.keys.n_steps, nothing)
    n isa Integer || return nothing
    (; fitted=record.steps[1:n], appended=record.steps[(n + 1):end])
end
function _brm_walk_axes(f, d, output, key, kind)
    record = _brm_walk_record(d, output, key, kind)
    isnothing(record) && return nothing
    steps = _brm_walk_steps(d, record)
    isnothing(steps) ? nothing : f(record, steps)
end
_brm_term_carrier_axes(::typeof(rw), _t, ::Val{:z}, d, output) =
    _brm_walk_axes(d, output, :time_idx, :rw) do _, steps
        (:step => steps.fitted[2:end],)
    end
_brm_term_carrier_axes(::typeof(rw), _t, ::Val{:phi}, d, output) =
    _brm_walk_axes(d, output, :time_idx, :rw) do _, steps
        (:step => steps.fitted,)
    end
_brm_term_carrier_axes(::typeof(rw), _t, ::Val{:basis}, _d, output) =
    (:basis => Base.OneTo(prod(output.dims)),)
# The innovations of a replay's appended steps (none in a fit).
_brm_term_carrier_axes(::typeof(rw), _t, ::Val{:z_new}, d, output) =
    _brm_walk_axes(d, output, :time_idx, :rw) do _, steps
        length(steps.appended) == prod(output.dims) ?
            (:step => steps.appended,) : nothing
    end

# `cdar(step; by = g)`: innovations column-major over fitted levels × steps
# (`_sb_cdar`'s `eta`, entry `(w - 1) * P + g`), the layout
# `brm_coordinate_transport` pairs them by. A replay's appended steps
# (`eta_new`) extend every fitted level. The levels a resample replay redraws
# (`eta_lev`) are not recorded by the plan, so that carrier is labelled only
# when it is empty, as in a fit.
_brm_term_carrier_axes(::typeof(cdar), _t, ::Val{:eta}, d, output) =
    _brm_walk_axes(d, output, :step_idx, :cdar) do record, steps
        (:level => record.groups, :step => steps.fitted)
    end
_brm_term_carrier_axes(::typeof(cdar), _t, ::Val{:eta_new}, d, output) =
    _brm_walk_axes(d, output, :step_idx, :cdar) do record, steps
        length(record.groups) * length(steps.appended) == prod(output.dims) ?
            (:level => record.groups, :step => steps.appended) : nothing
    end
_brm_term_carrier_axes(::typeof(cdar), _t, ::Val{:eta_lev}, d, output) =
    _brm_walk_axes(d, output, :step_idx, :cdar) do _, steps
        prod(output.dims) == 0 ?
            (:level => Base.OneTo(0), :step => vcat(steps.fitted, steps.appended)) :
            nothing
    end

# `car(area)` over its fitted graph (`nodes`, the sorted area labels): the
# per-area field and BYM2's unstructured noise in node order, the ICAR field
# `phi` over the areas with neighbours in its component order (`struct_idx[k]`
# is area `k`'s position), and a scaled ICAR field's island effects in island
# order (`island_idx[k]`).
function _brm_car_graph(d, output)
    record = _brm_walk_record(d, output, :row_idx, :car)
    isnothing(record) ? nothing : (; record.type, record.scaled, record.graph)
end
function _brm_car_positions(nodes, index, n)
    labels = Vector{eltype(nodes)}(undef, n)
    filled = falses(n)
    for (k, p) in enumerate(index)
        p > 0 || continue
        labels[p] = nodes[k]
        filled[p] = true
    end
    all(filled) ? labels : nothing
end
function _brm_term_carrier_axes(::typeof(car), _t, ::Val{:effects}, d, output)
    car_ = _brm_car_graph(d, output)
    isnothing(car_) ? nothing : (:level => collect(car_.graph.nodes),)
end
function _brm_term_carrier_axes(::typeof(car), _t, ::Val{:phi}, d, output)
    car_ = _brm_car_graph(d, output)
    isnothing(car_) && return nothing
    labels = _brm_car_positions(car_.graph.nodes, car_.graph.struct_idx,
                                car_.graph.n_struct)
    isnothing(labels) ? nothing : (:level => labels,)
end
function _brm_term_carrier_axes(::typeof(car), _t, ::Val{:theta}, d, output)
    car_ = _brm_car_graph(d, output)
    isnothing(car_) && return nothing
    car_.type === :bym2 && return (:level => collect(car_.graph.nodes),)
    labels = _brm_car_positions(car_.graph.nodes, car_.graph.island_idx,
                                car_.graph.n_island)
    isnothing(labels) ? nothing : (:level => labels,)
end

# A grouped `hsgp(...; by = g)`: its standardized weights `zflat_<suffix>`
# (entry `(r - 1) * n_basis + j`, basis fastest), their rows × basis block
# `b_<suffix>`, and a hyper-predictor's per-level effects, labelled by the
# levels the grouping was coded through (`_grouped_hsgp_blocks`, the plan the
# emitter, prediction and coordinate transport read). With
# `cor = multigroup(...)` the rows are the points of an inducing grid every
# level shares, not levels; they are numbered, as coordinate transport
# addresses them (`point = r`).
function _brm_grouped_hsgp_block(d::BRMDescriptor, term::Symbol)
    blocks = [b for b in _grouped_hsgp_blocks(d.plan, d.stan) if b.term === term]
    length(blocks) == 1 ? only(blocks) : nothing
end
function _brm_grouped_hsgp_output_axes(d::BRMDescriptor, output::BRMOutput)
    for b in _grouped_hsgp_blocks(d.plan, d.stan)
        if output.name in (b.block, b.weights)
            n_rows, rest = divrem(prod(output.dims), b.n_basis)
            rest == 0 || return nothing
            rows = b.per_level ? (:level => b.levels) : (:point => Base.OneTo(n_rows))
            axes = (rows, :basis => Base.OneTo(b.n_basis))
            layout = output.name === b.weights ? (2, 1) : (1, 2)
            return (; axes, layout)
        end
        for h in b.hypers
            output.name === h.z && return (; axes=(:level => b.levels,), layout=(1,))
        end
    end
    nothing
end
