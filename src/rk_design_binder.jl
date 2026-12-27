# src/rk_design_binder.jl — the graph inputs of new designs for a fitted
# RKBRMI, built once per fit.
#
# `rk_bound_data(reprocess(rk, design))` plans, emits and lowers the whole
# program again for every design, although none of that depends on the
# design's values: everything a design changes is its raw columns, which the
# fitted program reads directly (its preprocessing, level indices and ragged
# row partitions are graph values over them, with fitted constants read from
# fit-role inputs). A binder replays the first design of each kind in full —
# the ordinary `reprocess`, which validates it — and records where each graph
# input comes from: a column of the design, or a value no design changes.
# Every later design of that kind is checked as `reprocess` checks its values,
# and its raw columns are bound into the program lowered once for that kind,
# with the values fitted from fixed inputs alone frozen as that replay bound
# them.
#
# An input the planner derives from the design in Julia (a value BRM has not
# moved into the graph, or data a custom hook writes) cannot be recomputed
# without planning; designs of such a model take the planned replay, which
# `show(binder)` names.

"""
    rk_design_binder(rk::RKBRMI; resample_groups=(), condition_groups=(;)) -> RKDesignBinder

The graph inputs of new designs (prediction scenarios) for the fitted model
`rk`, built once, at a draw of the fit. `binder(design)` returns the inputs
`rk_bound_data(reprocess(rk, design; resample_groups))` holds, as a
`NamedTuple`, without planning, emitting or lowering the program again: the
first design of each kind (the same columns, column types, empty columns and
missing values) is replayed in full, and every later one is checked and bound
into that replay's lowered program. Calls of one kind keep the first replay's
input names and order; additional values frozen for caching stay internal.

- `resample_groups=[:g]` (new levels of `g`): the inputs keep the fit's level
  set of `g` (`g_fit_levels`), which sizes `g`'s standardized draws as in the
  fit, while the rows read the design's own levels by position (`g_level`). So
  `u` is a draw of the fit for any number of new levels, and the new levels'
  effects come in HAVE (`have=(:unconstrained, :b_g, ...)`, one row per new
  level in level order). [`rk_new_population_effects`](@ref) draws these
  inputs for a batch of fitted draws. The same level set sizes a grouped
  `hsgp(x; by = g)` term. Its new levels' standardized basis weights (`<term>.z`, levels ×
  basis functions) and per-level hyper effects (`<term>.sigma_z`,
  `<term>.rho_z`) come in HAVE as well, and the graph scales them at the
  draw's fitted length scale and amplitude. `binder.level_inputs` names every
  value the new levels take (`(; columns, kind)` by name, `kind` one of
  `:group_effects`, `:hsgp_weights`, `:hsgp_sd_effects`,
  `:hsgp_length_scale_effects`). This is where `binder(design)` differs from
  `rk_bound_data(reprocess(...))`: that replay is a model of its own rows, whose
  new levels' standardized draws are its own coordinates. A `gr(g, by = s)`
  block still requires the fitted group and stratum counts. For an `mm(...)`
  block, select all member columns in `resample_groups`. When changing
  labels on a live fit or reopening a saved fit, use rows that preserve the
  fitted coordinate layout. The binder can then draw effects for any number
  of new levels.
- `condition_groups=(g=:reading,)`: the new levels of `g` (resampled, whether
  or not `resample_groups` names it) are drawn by
  [`rk_new_population_effects`](@ref) from their conditional given the
  design's `reading` values, at each fitted draw, as SBBRMI's
  `reprocess(sb, design; condition_groups)` draws them. The reading is a
  Normal response whose mean contains `g`'s intercept, or a Poisson or
  NegativeBinomial2 count with a log link whose log mean contains it with
  unit loading, directly or through one unit `offset`. `g` must be one
  independent Gaussian intercept. The reading may also read one grouping of
  `resample_groups` that nests `g` (all rows of a level of `g` are in one of
  its levels), as an intercept with unit loading: its new levels are then
  drawn jointly with `g`'s, from their joint conditional. Refused, naming the
  reading: other families, a slope on the intercept, an SD or shape that reads
  a redrawn grouping, a location that reads two redrawn groupings, or one that
  does not nest `g` (when drawing).
- Select record-member groups by their authored field name, for example
  `resample_groups=[:subject, :reading_group]` for `entry.subject` joined to
  a parent block and the member's own `entry.reading_group`. A selector
  includes every matching member field and parent margin. Member inputs carry
  `member` metadata and contain one array per fitted member, allowing different
  level counts. Supply zeros at these same inputs for RE=0; unselected groups
  retain their fitted effects and continue to reject unknown labels.
- Selecting only some grouping columns of a joined block retains its other
  margins. The population helper draws the selected margins conditionally on
  those retained values at fitted labels, and jointly at wholly new labels.
- An `mm(...)` block's raw member columns (its labels, and its supplied
  weights) are not among `binder(design)`'s inputs when the fit's graph reads
  them only through values the inputs hold: each member's level positions and
  weights and the rows' totals. A design with absent members (`missing`
  labels) then binds to the fit's graph, which declares those columns without
  `missing`, under the same input names as one without.
- For an HSGP axis with `rows=`, the binder validates the raw column, then
  supplies its numeric axis. It omits the raw input when the fit's graph
  reads it only through values already supplied. The design may then hold
  `missing` in rows outside the mask even when the fit's axis was complete.
- `binder.fitted` holds the inputs no design changes (the training columns
  behind fitted anchors, a `car(...)` term's fitted graph, `constant(...)`
  values, a resampled grouping's fitted level set). Bind them once with
  `ReactiveKernels.prepare(spec; have, want, bound=binder.fitted)` and pass the
  rest per design; values that read only them are then computed once.
- A numeric scalar a design omits (a prior argument the fitted state carries)
  takes the fit's value, as on `reprocess`, and stays on the cached path. It is
  among `binder(design)`'s inputs, not `binder.fitted`: a design of another kind
  may hold it.
- What the program fits from those inputs alone and binding evaluates (spline
  and HSGP fits, fitted means and SDs, level sets) is taken from the first
  design of each kind and bound frozen into every later one (RKPPL's
  `bind_data(…; frozen)`): a later design computes only what its own columns
  determine, such as a basis at its rows.
- A design is refused exactly where `reprocess` refuses its values: unseen
  factor, `mo` or group levels, HSGP axis values past the fitted basis
  interval or fixed domain, non-finite HSGP axis values, a `rows=` column
  that is not 0/1 or not as long as the axis, a `missing` axis value in a row
  the mask carries, a `car` area outside the fitted graph, ragged labels that
  name no cell, per-cell inputs whose cell counts disagree, an `mm(...)`
  weight that is negative, non-finite, `missing` on a present member or
  nonzero on an absent one, a normalized `mm(...)` row without a positive
  total, and a numeric scalar a prior reads or the program holds as a literal,
  at another value.
- Checks of data-only model assignments read their values from the bound
  program, so derived axes, grouping keys and masks use the same cached path.
- A model whose inputs include a value BRM derives from the design in Julia
  replays every design in full; `show(binder)` names those inputs.
"""
function rk_design_binder end

# The binder runs once per design. Neither it nor its methods specialize on
# the fit, whose type spells the model's columns, so a process compiles them
# once for every model (snag `brm-methods-spec-39436695`).
struct RKDesignBinder
    rk::RKBRMI
    resample_groups::Tuple{Vararg{Symbol}}
    # Each conditioned grouping's reading in the program (`_rk_condition_sites`).
    conditions::Tuple
    # The fit's data columns: what a design's kind is read from.
    columns::Vector{Symbol}
    # Raw columns no cut of the fit's graph reads, left out of `binder(design)`.
    unread::Vector{Symbol}
    fitted::NamedTuple
    # The values a cut supplies for the resampled groupings' new levels, by
    # name (`_rk_level_inputs`).
    level_inputs::NamedTuple
    # The fit's level sets of the resampled groupings, which keep a draw of the
    # fit in the fit's coordinates (`_rk_fit_coordinate_levels`).
    levels::Any
    population::_RKOnce
    classes::Dict{Any,Any}
    lock::ReentrantLock
end

# Where a graph input of a design comes from.
struct _RKFixedInput
    value::Any
end
struct _RKDesignInput
    column::Symbol
end

# Raw-column checks run before binding. Checks that read data-only definitions
# run on their bound graph values, including definitions preparation folds
# instead of materializing as bound columns.
struct _RKDesignChecks
    raw::Vector{Any}
    bound::Vector{Any}
    columns::Vector{Pair{Symbol,Symbol}}
end
_RKDesignChecks() = _RKDesignChecks(Any[], Any[], Pair{Symbol,Symbol}[])

# One kind of design: how its inputs are read, the program lowered for it, the
# value checks, and the definitions it binds frozen (RKPPL's `FrozenValues`, or
# `nothing`). `derived` names the inputs that force a planned replay. `scalars`
# holds scalar inputs and checked prior arrays that must retain their values
# on a cache hit.
struct _RKDesignClass
    sources::Vector{Pair{Symbol,Any}}
    # The first replay's public inputs, before caching adds frozen definitions.
    inputs::Tuple{Vararg{Symbol}}
    lowering::Any
    checks::_RKDesignChecks
    derived::Vector{Symbol}
    frozen::Any
    scalars::Vector{Pair{Symbol,Any}}
end
_RKDesignClass(derived::Vector{Symbol}, inputs) = _RKDesignClass(Pair{Symbol,Any}[], inputs, nothing,
    _RKDesignChecks(), derived, nothing, Pair{Symbol,Any}[])
_rk_design_planned(class::_RKDesignClass) = !isempty(class.derived)

Base.@nospecializeinfer function rk_design_binder(@nospecialize(rk::RKBRMI);
        @nospecialize(resample_groups=()), @nospecialize(condition_groups=(;)),
        kwargs...)
    _rk_check_keywords(kwargs)
    prefix = "RK design binder"
    conditions = _rk_condition_pairs(condition_groups; prefix)
    groups = _rk_resample_group_set(brm_source(rk), resample_groups; prefix,
        state=_rk_replayed_state(rk))
    training = _rk_fit_column_names(rk)
    for (group, _) in conditions
        group in training || error("$prefix: `condition_groups` names `$group`, which " *
            "is not a data column of the fitted model")
        push!(groups, group)
    end
    unknown = setdiff(groups, training)
    isempty(unknown) || error(
        "$prefix: `resample_groups` names $(sort!(collect(unknown))), which " *
        "is not a data column of the fitted model")
    groups = Tuple(sort!(collect(groups)))
    levels = _rk_fit_coordinate_levels(rk, groups)
    redrawn = Dict{Symbol,Any}(_rk_record_root(name) => input.columns
        for (name, input) in _brm_named_entries(levels.inputs))
    sites = _rk_condition_sites(rk, conditions, redrawn)
    RKDesignBinder(rk, groups, sites, sort!(collect(training)),
        _rk_unread_design_columns(rk), merge(_rk_design_fitted(rk, groups), levels.values), levels.inputs, levels,
        _RKOnce(), Dict{Any,Any}(), ReentrantLock())
end

"""
    rk_new_population_effects(binder, design, U; seed, draw_positions=axes(U, 2))

Draw new levels from the fitted population for the groups selected by
`rk_design_binder(rk; resample_groups)`. Columns of `U` are unconstrained
draws **of the fit**. The result is a named tuple in `binder.level_inputs`
order, ready for the corresponding batched inputs of a ReactiveKernels reader.
Ordinary effects have shape levels × terms × draws. Grouped HSGP basis weights
have shape levels × basis functions × draws, and scalar per-level effects
have shape levels × draws. Level order is the design binder's.
For record-member effects and grouped HSGPs, the outer array is members ×
draws in fitted member order; each element is the member's levels × terms or
basis-functions array (a vector for scalar per-level effects). Inner arrays
can have different sizes, including zero rows. Zero draws retain all other
axes. Reordering design records preserves these effect inputs; output rows
follow the design's record order.

Use the same integer seed and draw positions to pair subjects across designs
with the same ordered levels. For chunks or permutations, pass the original
positive draw positions explicitly. Each stochastic declaration has its own
stream. Student-t blocks share one fresh mixing weight across each level's
terms, using that draw's degrees of freedom. The returned arrays can be kept
and supplied to multiple readers.

RKPPL's keyed `prepare_generated` query draws Gaussian innovations with
ReactiveKernels' counter-based random numbers. Each record member has its
own key, so changing another member's level count leaves its draws intact.
Student-t blocks and draws conditional on readings keep their Julia RNG
streams. For exact reproduction across upgrades, save the arrays or keep
the original environment together with the seed and draw positions.

When a joined block retains some margins, fitted labels keep those margins
exactly and draw the selected ones from their conditional Gaussian law at the
posterior scales and correlation. A Student-t block also retains that fitted
row's mixing weight. Wholly new labels draw every margin jointly, including a
fresh mixing weight for Student-t blocks. RKPPL's `prepare_generated` draws
the new effects. For a partially retained block it receives the fitted
effects in physical units, matched to the requested labels, so retaining
either column of a correlated pair keeps that column's value.

With `condition_groups`, a conditioned grouping's new levels, and those of a
redrawn grouping its reading reads, are drawn from their conditional given the
design's readings at each fitted draw. Normal readings use the closed form.
Counts use exact rejection from the log-concave conditional density. A jointly
drawn grouping's levels come from their marginal, which integrates each
conditioned level by Gauss–Hermite quadrature. Each conditioned grouping has
its own stream. This draw reads the readings, so it binds the design
(`binder(design)`, which checks it) and prepares its reader once per kind of
design.

The binder prepares the fitted readers once and reuses the generated
queries while the numbers of levels stay the same. It matches retained
labels on each call, including after a change of labels at the same size.
Without `condition_groups`, only the resampled groupings' level sets
affect the draw. A flat design can supply just those columns. For a record
collection, supply the records with their keys and fields so BRM can match
each member to the fit. Changing amounts, times, covariates or the number
of observations leaves the effects unchanged at the same ordered levels.
Use `binder(design)` to check the full design.
"""
function rk_new_population_effects end

"""
    rk_new_population_keys(binder, seed::Integer)

Return the signed 64-bit keys for [`rk_new_population_query`](@ref), in site
order. Use the same keys for all posterior positions and designs to pair
subjects. Each site has its own key even when two blocks share a grouping.

To reproduce a key, join the decimal seed, the grouping column names in
order and the full site name with a single NUL byte between adjacent fields.
Hash the UTF-8 bytes with SHA-256. Read the first eight bytes most significant
first and reinterpret the bits as `Int64`. For example, `19`, `g`, `b_q_g.z`
give `0x8b2e64f90b1374e8`. The draw position is a separate input.
"""
function rk_new_population_keys end

"""
    rk_new_population_query(binder, design)

Prepare one draw of the new Gaussian effects selected by
[`rk_design_binder`](@ref). The design supplies initial level counts.
Each draw uses the fit's original unconstrained coordinates even when the
requested counts change. See [`rk_new_population_effects`](@ref) for the
corresponding batch operation.

For `q = rk_new_population_query(binder, design)`, use
`draw = ReactiveKernels.prepare(entry_kernel(q))` and call
`draw(u, entry_data(q), rk_new_population_keys(binder, seed), position)`.
Pass the absolute positive draw position as `reinterpret(Int64, UInt64(d))`.
The result is a named tuple in `binder.level_inputs` order, without the
batch operation's trailing draw axis. Export with `cpp_entry(q; name=:new_groups)`.

`q.sites` maps each site name to its grouping `columns`, the field of
`entry_data(q).counts` that supplies its level `count`, and the output
`block`. Replace the counts when switching designs. Blocks on the same
grouping share a count. Keep `widths` (the number of columns per matrix)
and any other fitted inputs unchanged.

Use the batch operation for Student-t draws, retained margins,
`condition_groups` and groups with a separate level table per record member.
"""
function rk_new_population_query end

# The data columns of the fit `rk` replays: its own, or on a data-free backend
# those of the fit its state was exported from.
Base.@nospecializeinfer _rk_fit_column_names(@nospecialize(rk::RKBRMI)) = rk.fitted === nothing ?
    Set{Symbol}(keys(_rk_training_columns(parent(rk)))) :
    Set{Symbol}(keys(_rk_fitted_state(rk).columns))
Base.@nospecializeinfer _rk_fit_constant_names(@nospecialize(rk::RKBRMI)) = rk.fitted === nothing ?
    Set{Symbol}(c.name for c in last(_brm_resolve_constants(parent(rk)))) :
    Set{Symbol}(keys(_rk_fitted_state(rk).constants))

Base.@nospecializeinfer function (binder::RKDesignBinder)(@nospecialize(design))
    plan, inputs = _rk_design_binding(binder, design)
    _rk_check_fit_coordinates(binder.levels, plan; prefix="RK design binder")
    kept = isempty(binder.unread) ? inputs : Tuple(n for n in inputs if !(n in binder.unread))
    merge(NamedTuple{kept}(_rk_plan_columns(plan)), binder.levels.values)
end

# An absent mm member or a masked HSGP row can give a raw input an element
# type the fit's graph does not declare. RK checks every bound input, even
# when the cut reads only the level positions, weights or numeric axis.
# Omit the raw column for every design if each reader is itself bound.
Base.@nospecializeinfer function _rk_unread_design_columns(@nospecialize(rk::RKBRMI))
    candidates = Set{Symbol}()
    (; derived, ranef_buckets) = _rk_regression(rk.plan)
    for spec in derived
        expr = spec.expression
        Meta.isexpr(expr, :_rk_data_preparation, 2) &&
            expr.args[1] === :brm_hsgp_masked_axis || continue
        source = expr.args[2]
        # A model assignment supplies its own raw value inside the graph.
        any(d -> d.name === source, derived) || push!(candidates, source)
    end
    for bucket in ranef_buckets
        grouping = bucket.grouping
        grouping.form === :mm || continue
        for column in grouping.columns
            column isa Symbol && push!(candidates, column)
        end
        grouping.weights === nothing && continue
        for column in grouping.weights
            column isa Symbol && push!(candidates, column)
        end
    end
    isempty(candidates) && return Symbol[]
    inputs = Set{Symbol}(keys(rk_bound_data(rk)))
    statements = [_brm_undoc(s) for s in _rk_retained_program(rk).main.args
        if !(s isa LineNumberNode)]
    unread = Symbol[]
    for column in sort!(collect(candidates))
        column in inputs || continue
        held = all(statements) do s
            column in _rk_source_symbols!(Set{Symbol}(), s) || return true
            Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol && s.args[1] in inputs
        end
        held && push!(unread, column)
    end
    unread
end

# A draw of the fit on a design that resamples groupings. The design's binding
# sizes each resampled block's standardized draws (`b_g.z`) by the design's
# levels, and RKPPL unpacks `:unconstrained` with the binding's layout (a query
# reads its binding's layout, never its build's). So a cut at a draw of the fit
# needs the block sized by the fit's levels. That size is the block's level
# set, a data-only definition `g_fit_levels = brm_fit_levels(g_fit)`, or
# `b_mm_groups = vcat(g1, g2)` for multi-membership. Its value is the first
# argument of the block's component, and every other read of it is a data-only
# definition that the inputs already hold, such as the rows' positions
# `g_level`. With the fit's value in its place, the block keeps the fit's
# coordinates and the rows keep the design's level positions. The caller
# supplies the new levels' effects (`b_g`) in HAVE, as with any number of new
# levels. A grouped `hsgp(...; by = g)` term's block is sized the same way, and
# the caller supplies its new levels' standardized weights (`<term>.z`) and any
# per-level hyper effects (`<term>.sigma_z`, `<term>.rho_z`) in HAVE: `inputs`
# names every value the new levels take, with its grouping columns and kind.
# A `gr(g, by = s)` block reads its sizes from the raw grouping columns
# themselves. A saved fit also lacks the pooled mm table when the opening
# layout differs. Refuse any such uncovered block whose design coordinates
# differ from the fitted ones.
struct _RKFitCoordinateLevels
    values::NamedTuple
    sized::Set{Symbol}
    # The level set (a name among `values`) that sizes each block in `sized`.
    level_sets::Dict{Symbol,Symbol}
    uncovered::Vector{String}
    fit_names::Vector{Symbol}
    inputs::NamedTuple
end

Base.@nospecializeinfer function _rk_fit_coordinate_levels(@nospecialize(rk::RKBRMI), groups)
    none = _RKFitCoordinateLevels((;), Set{Symbol}(), Dict{Symbol,Symbol}(), String[],
        Symbol[], (;))
    isempty(groups) && return none
    statements = [_brm_undoc(s) for s in _rk_retained_program(rk).main.args
        if !(s isa LineNumberNode)]
    definitions = Dict{Symbol,Any}(s.args[1] => s.args[2] for s in statements
        if Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol)
    twins = _rk_plan_fit_inputs(rk.plan)
    bound = rk_bound_data(rk)
    inputs = Set{Symbol}(keys(bound))
    values = Pair{Symbol,Any}[]
    uncovered = String[]
    # RKPPL's fitted inventory omits generated declarations, including
    # completions that share a level table with a fitted block.
    records = _rk_coordinate_records(rk; adaptive=true)
    fit_names = rk.fitted === nothing ? Vector{Symbol}(_rk_layout_coordinate_names(rk)) :
        copy(_rk_fitted_state(rk).coordinates)
    aligned = nothing
    blocks = Pair{Symbol,Symbol}[]
    entries = Pair{Symbol,Any}[]
    for (record, block, what, columns, name) in
            _rk_resampled_level_sets(rk.plan, groups, statements, records)
        value = nothing
        if haskey(definitions, name) && _rk_sizes_only(statements, name, inputs)
            value = _rk_fitted_level_set(rk, name, definitions[name], twins)
            # A saved fit omits pooled mm labels, and a live replay can
            # replace them. They only size this block. Reuse the bound
            # table if RKPPL packs the same coordinates as the fit.
            if value === nothing && _rk_adaptive_multi(record) && haskey(bound, name)
                aligned === nothing && (aligned = _rk_bound_coordinate_names(rk) == fit_names)
                aligned && (value = (bound[name],))
            end
        end
        if value === nothing
            push!(uncovered, what)
            continue
        end
        any(p -> first(p) === name, values) || push!(values, name => only(value))
        push!(blocks, block => name)
        descriptor = record.kind === :hsgp ? record : nothing
        level_inputs = _rk_level_inputs(descriptor, block, columns)
        kept = _rk_joined_kept_margins(rk.plan, record, groups)
        append!(entries, isempty(kept) ? level_inputs :
            [key => (; input..., kept) for (key, input) in level_inputs])
    end
    sized = Set{Symbol}(first.(blocks))
    # A repeated component owns one level table per member. Its emitted
    # preparation already lifts those tables into parent graph inputs.
    frozen = rk.fitted === nothing ? bound : merge(bound, _rk_fitted_state(rk).fitted.values)
    fitted = nothing
    for r in records
        r.kind === :cell_component || continue
        for member in r.member_levels
            any(in(groups), member.columns) || continue
            # A fitted plate may also have generated blocks. Match the
            # parent path of each parameter, including zero-length arrays.
            if isnothing(fitted)
                fitted = Set(Base.front(p.path) for p in _rk_layout_parameters(rk)
                    if length(p.path) > 1)
            end
            (r.declaration, member.block) in fitted || continue
            name = member.level_set
            haskey(frozen, name) || error("RK design binder: no fitted member level table `$name`")
            record = findfirst(m -> m.kind === :hsgp && m.declaration === member.block, r.members)
            descriptor = record === nothing ? nothing : r.members[record]
            # A member smooth takes its level table directly as an input.
            # When the file was opened with new groups, that input already
            # has the design's size. Recover the fit's tables in the same
            # member order as _brm_component_replay_scope.
            table = if descriptor !== nothing && rk.fitted !== nothing &&
                    any(in(rk.fitted.resample), member.columns)
                fits = _rk_fitted_state(rk).fits
                map(eachindex(r.member_plans)) do i
                    column = Symbol(_brm_member_fit_prefix(r.name, i), descriptor.group)
                    key = (:levels, column)
                    haskey(fits, key) || _brm_fit_not_exported(key...)
                    collect(fits[key])
                end
            else
                frozen[name]
            end
            any(p -> first(p) === name, values) || push!(values, name => table)
            block = Symbol(r.declaration, ".", member.block)
            push!(blocks, block => name)
            push!(sized, r.declaration)
            append!(entries, [key => (; input..., member=r.declaration)
                for (key, input) in _rk_level_inputs(descriptor, block, member.columns)])
        end
    end
    levels = NamedTuple{Tuple(first.(values))}(Tuple(last.(values)))
    inputs = NamedTuple{Tuple(first.(entries))}(Tuple(last.(entries)))
    levels = merge(levels, _rk_member_layout_inputs(rk, levels, inputs))
    _RKFitCoordinateLevels(levels, sized, Dict{Symbol,Symbol}(blocks), uncovered, fit_names,
        inputs)
end

# A shared R2D2M2 budget changes the scale calculation, but a group-only
# draw still keeps the unselected margins. Its coordinate record is part
# of the adaptive inventory. Full design binding still checks the budget.
Base.@nospecializeinfer function _rk_joined_kept_margins(@nospecialize(plan),
        @nospecialize(record), groups)
    record.kind in (:ranef, :r2d2_ranef) && haskey(record, :joint_columns) || return ()
    bucket = only(b for b in _rk_regression(plan).ranef_buckets
        if b.id === record.id && b.group === record.group)
    Tuple(i for (i, margin) in enumerate(bucket.margins)
        if !(_rk_target_group(bucket.grouping, margin.predictor) in groups))
end

# The values a cut supplies for a sized block's new levels, one row per level
# in level order: a random-effect block's effects (`b_g`, levels × margins, on
# the effects' scale), or a grouped HSGP's standardized basis weights
# (`<term>.z`, levels × basis functions, `Normal(0, 1)` under the fitted law)
# and the standardized effects of each per-level hyper-predictor
# (`<term>.sigma_z` for `log(sd(hsgp(…)))`, `<term>.rho_z` for
# `log(length_scale(hsgp(…)))`, one per level, `Normal(0, 1)`): the graph
# scales them by the draw's fitted hyperparameters.
_rk_level_inputs(::Nothing, block, columns) = [block => (; columns, kind=:group_effects)]
function _rk_level_inputs(record, block, columns)
    inputs = Pair{Symbol,Any}[Symbol(block, ".", record.locals.weights) =>
        (; columns, kind=:hsgp_weights)]
    for hyper in (:length_scale, :sd)
        effects = getproperty(record.locals.hypers, hyper)
        effects === nothing || push!(inputs, Symbol(block, ".", effects.z) =>
            (; columns, kind=Symbol(:hsgp_, hyper, :_effects)))
    end
    inputs
end

# Keep the relationship between a member's blocks, fitted level summaries
# and grouping inputs while its local names are still available. The plate
# lifts the same summaries over members and qualifies the block's graph port.
function _rk_member_level_records(plan, emitted, renames, columns, coordinates)
    statements = [_brm_undoc(s) for s in emitted.main.args if !(s isa LineNumberNode)]
    groups = Set{Symbol}(values(_rk_plan_fit_inputs(plan)))
    records = NamedTuple[]
    for (_, block, _, selected, level) in
            _rk_resampled_level_sets(plan, groups, statements, coordinates)
        level === nothing && continue
        push!(records, (; block, columns=map(c -> get(columns, c, c), selected),
            level_set=get(renames, level, get(columns, level, level))))
    end
    records
end

# A block's first argument is its own level table. Two mm(...) blocks can
# compute identical tables under different names. Match by declaration so
# each fitted block keeps the binding its own coordinates read.
function _rk_resampled_level_sets(plan, groups, statements, records)
    effects = Dict(_rk_record_root(r.z) => r for r in records
        if r.kind in (:ranef, :mm_ranef, :r2d2_ranef, :stratified_ranef))
    smooths = Dict(r.declaration => r for r in records if r.kind === :hsgp && r.grouped)
    grouped = Set(term.options.id for predictor in _rk_regression(plan).predictors
        for term in predictor.terms if term.kind === :hsgp &&
            haskey(term.options, :group_fit_source) &&
            !(get(term.options, :level_cor, nothing) isa _BRMMultigroupCoordinates))
    sets = Tuple[]
    for s in statements
        Meta.isexpr(s, :call, 3) && s.args[1] === :~ && s.args[2] isa Symbol || continue
        block, rhs = s.args[2], s.args[3]
        Meta.isexpr(rhs, :call) && length(rhs.args) >= 2 || continue
        name = rhs.args[2] isa Symbol ? rhs.args[2] : nothing
        if haskey(effects, block)
            r = effects[block]
            if r.kind === :stratified_ranef
                form, columns, name = :gr, (r.group, r.by), nothing
            elseif _rk_adaptive_multi(r)
                form, columns = :mm, r.group
            else
                form, columns = :plain, Tuple(get(r, :joint_columns, (r.group,)))
            end
            any(in(groups), columns) || continue
            what = string("the `", form, "(...)` block over ",
                join(("`$c`" for c in columns), ", "))
        elseif haskey(smooths, block) && block in grouped
            r = smooths[block]
            r.group in groups || continue
            columns = (r.group,)
            what = "the grouped `hsgp(...; by = $(r.group))` term `$block`"
        else
            continue
        end
        push!(sets, (r, block, what, columns, name))
    end
    sets
end

# Whether the level set `name` only sizes blocks: it is the first argument of
# each component that reads it, and every other statement reading it is a
# data-only definition the inputs hold (the rows' level positions), which a cut
# takes as given rather than computing again from the level set.
function _rk_sizes_only(statements, name, inputs)
    reads(x) = name in _rk_source_symbols!(Set{Symbol}(), x)
    for s in statements
        if Meta.isexpr(s, :call, 3) && s.args[1] === :~
            rhs = s.args[3]
            reads(rhs) || continue
            Meta.isexpr(rhs, :call) && length(rhs.args) >= 2 && rhs.args[2] === name &&
                !reads(rhs.args[3:end]) || return false
        elseif Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol
            s.args[1] === name || !reads(s.args[2]) || s.args[1] in inputs || return false
        elseif reads(s)
            return false
        end
    end
    true
end

# The fit's value of the level set `name`, as `(value,)`, or `nothing`. A
# data-free fit holds it among its frozen values. A data-bound backend's own
# binding holds it when every input its definition reads is the training
# column; a backend that resampled them itself does not hold the fit's.
Base.@nospecializeinfer function _rk_fitted_level_set(@nospecialize(rk::RKBRMI), name,
        @nospecialize(rhs), twins)
    if rk.fitted !== nothing
        frozen = _rk_fitted_state(rk).fitted.values
        return haskey(frozen, name) ? (frozen[name],) : nothing
    end
    bound = rk_bound_data(rk)
    haskey(bound, name) || return nothing
    training = _rk_frozen_training(parent(rk))
    for input in _rk_source_symbols!(Set{Symbol}(), rhs)
        haskey(bound, input) || continue
        column = get(twins, input, input)
        haskey(training, column) && isequal(bound[input], training[column]) || return nothing
    end
    (bound[name],)
end

# A design's binding against the fit's coordinates: every coordinate the level
# sets do not size must be the fit's, so a block they do not cover (a
# `gr(g, by = s)` block) must have the fit's level counts on this design.
function _rk_check_fit_coordinates(levels::_RKFitCoordinateLevels, plan; prefix)
    isempty(levels.uncovered) && return nothing
    outside(names) = [n for n in names if !(_rk_record_root(n) in levels.sized)]
    design = outside(_rk_plan_coordinate_names(plan))
    fitted = outside(levels.fit_names)
    design == fitted && return nothing
    counts(names) = foldl((d, n) -> (d[n] = get(d, n, 0) + 1; d), _rk_record_root.(names);
        init=Dict{Symbol,Int}())
    a, b = counts(design), counts(fitted)
    roots = sort!([r for r in union(keys(a), keys(b)) if get(a, r, 0) != get(b, r, 0)]; by=string)
    isempty(roots) && (roots = sort!(collect(keys(a)); by=string))
    error("$prefix: this design gives $(join(("`$r`" for r in roots), ", ")) other " *
        "coordinates than the fit ($(length(design)) on the design, $(length(fitted)) " *
        "fitted). $(uppercasefirst(join(levels.uncovered, "; "))) sizes its draws by the design's own " *
        "columns, which no fitted level set replaces, so a draw of the fit does not apply " *
        "to this design. Predict it on a design with the fit's levels of those columns, or " *
        "evaluate `reprocess(rk, design; resample_groups)`, whose coordinates are the " *
        "design's own.")
end

# The coordinate names a bound plan packs (ReactiveKernels package extension).
function _rk_plan_coordinate_names end

# A design's RKPPL plan: bound into the lowered program of its kind, or the
# planned replay's own binding for the first design of a kind and for a kind
# whose inputs BRM derives in Julia.
Base.@nospecializeinfer function _rk_design_plan(binder::RKDesignBinder, @nospecialize(design))
    first(_rk_design_binding(binder, design))
end

# The internal plan may hold extra frozen definitions; public inputs retain
# the first replay's schema. Consumers of the plan still use every frozen value.
Base.@nospecializeinfer function _rk_design_binding(binder::RKDesignBinder, @nospecialize(design))
    key = _rk_design_key(binder, design)
    class = _rk_design_class_of(binder, key)
    class === nothing && return _rk_design_first!(binder, key, design)
    _rk_design_planned(class) && return _rk_design_replay_binding(binder, design)
    # Loops, not closures over `design`, whose type spells the model's columns.
    for (name, value) in class.scalars
        isequal(_brm_df_column(design, name), value) ||
            return _rk_design_replay_binding(binder, design)
    end
    for check in class.checks.raw
        check(design)
    end
    columns = Dict{Symbol,Any}()
    for (name, source) in class.sources
        columns[name] = _rk_design_input(source, design)
    end
    plan = try
        _rk_bind_design_plan(class.lowering, columns, class.frozen)
    catch err
        # Binding may read a derived level index before its validation value
        # is available. Replay a failed binding to report the planner's public
        # refusal (or bind a value shape that requires a different plan).
        # Successful designs still use only the cached lowering.
        err isa InterruptException && rethrow()
        isempty(class.checks.bound) && rethrow()
        return _rk_design_replay_binding(binder, design)
    end
    if !isempty(class.checks.bound)
        data = _BRMReplayData(design, _rk_design_check_values(plan, class.checks.columns))
        for check in class.checks.bound
            check(data)
        end
    end
    plan, class.inputs
end

Base.@nospecializeinfer function _rk_design_replay_binding(binder::RKDesignBinder, @nospecialize(design))
    plan = rk_bound_plan(_rk_design_replay(binder, design))
    plan, keys(_rk_plan_columns(plan))
end

# The binder cuts the fit's graph, so its replay builds no graph of its own.
Base.@nospecializeinfer _rk_design_replay(binder::RKDesignBinder, @nospecialize(design)) =
    _rk_reprocess(binder.rk, design; freeze_constants=true,
        resample_groups=binder.resample_groups, resample_covariates=(), keep_observed=false,
        own_kernel=false)

_rk_design_input(source::_RKFixedInput, _design) = source.value
_rk_design_input(source::_RKDesignInput, design) = _brm_df_column(design, source.column)

# A design's kind: for each fitted data column, absent, or its type, whether it
# is empty, whether it holds missing values and whether it holds one array per
# index — every property of a value that lowering reads (rkppl-use §1) or that
# routes planning.
Base.@nospecializeinfer function _rk_design_key(binder::RKDesignBinder, @nospecialize(design))
    key = Vector{Any}(undef, length(binder.columns))
    for (i, name) in enumerate(binder.columns)
        key[i] = _brm_df_has_column(design, name) ?
            _rk_design_value_kind(name, _brm_df_column(design, name)) : (name, :absent)
    end
    Tuple(key)
end
_rk_design_value_kind(name, value) = (name, typeof(value))
_rk_design_value_kind(name, value::AbstractArray) = (name, typeof(value), isempty(value),
    Missing <: eltype(value) && any(ismissing, value), _rk_design_holds_arrays(value))
_rk_design_holds_arrays(value::AbstractArray) = !(eltype(value) <: Number) &&
    (isempty(value) ? eltype(value) <: AbstractArray : all(x -> x isa AbstractArray, value))

Base.@nospecializeinfer function _rk_design_first!(binder::RKDesignBinder, @nospecialize(key),
        @nospecialize(design))
    replay = _rk_design_replay(binder, design)
    plan = rk_bound_plan(replay)
    class = _rk_design_class(binder, replay, design)
    lock(binder.lock)
    try
        get!(binder.classes, key, class)
    finally
        unlock(binder.lock)
    end
    plan, class.inputs
end

# The kind `key`'s class, or `nothing` before its first design.
Base.@nospecializeinfer function _rk_design_class_of(binder::RKDesignBinder, @nospecialize(key))
    lock(binder.lock)
    try
        get(binder.classes, key, nothing)
    finally
        unlock(binder.lock)
    end
end

# The fit-role inputs of a plan, by the column each one twins.
function _rk_plan_fit_inputs(plan::_RKStructuralPlan)
    inputs = _rk_fit_inputs(plan.derived)
    # Each table has one row per fitted group. A design that redraws
    # the levels also needs its own table, including on data-free replay.
    for predictor in _brm_statements(plan.predictors), term in predictor.terms
        term.kind === :hsgp && haskey(term.options, :hyper_inputs) || continue
        for input in values(term.options.hyper_inputs)
            inputs[input] = term.options.group_column
        end
    end
    inputs
end
function _rk_plan_fit_inputs(plan::_RKValuePlan)
    inputs = _rk_plan_fit_inputs(plan.regression)
    for assignment in _brm_statements(plan.assignments)
        if assignment isa _RKPreparedSubmodelAssignment
            merge!(inputs, assignment.fit_inputs)
        elseif assignment isa _RKPreparedKernelAssignment
            for statement in assignment.body
                _rk_is_cell_component(statement) || continue
                merge!(inputs, statement.args[2].args[3].fits)
            end
        end
    end
    inputs
end
_rk_plan_fit_inputs(_plan) = Dict{Symbol,Symbol}()
# The labels of the inputs that a plan's component calls bind for themselves.
_rk_plan_component_labels(_plan) = _RKComponentLabels()
function _rk_plan_component_labels(plan::_RKValuePlan)
    labels = _RKComponentLabels()
    for assignment in _brm_statements(plan.assignments)
        if assignment isa _RKPreparedSubmodelAssignment
            merge!(labels, assignment.labels)
        elseif assignment isa _RKPreparedKernelAssignment
            for statement in assignment.body
                _rk_is_cell_component(statement) &&
                    merge!(labels, _rk_prepared_cell_component(statement).labels)
            end
        end
    end
    labels
end

# Every categorical column the program compares with levels, and those levels
# (`_RKStructuralPlan.compared_levels`), a component call's by the column the caller
# passes. `nothing` stands for a column the design does not hold: one the call or
# the component computes, or a record member's.
_rk_plan_compared_levels(plan) = Pair{Union{Nothing,Symbol},AbstractVector}[
    source => levels for (source, levels) in _rk_regression(plan).compared_levels]
function _rk_plan_compared_levels(plan::_RKValuePlan)
    compared = _rk_plan_compared_levels(plan.regression)
    for assignment in _brm_statements(plan.assignments)
        if assignment isa _RKPreparedSubmodelAssignment
            call = assignment.component
            call === nothing && continue
            for (source, levels) in _rk_plan_compared_levels(call.plan)
                push!(compared, get(call.inputs, source, nothing) => levels)
            end
        elseif assignment isa _RKPreparedKernelAssignment
            for statement in assignment.body
                _rk_is_cell_component(statement) || continue
                _rk_prepared_cell_component(statement).compares &&
                    push!(compared, nothing => Any[])
            end
        end
    end
    compared
end

function _rk_fit_inputs(derived)
    inputs = Dict{Symbol,Symbol}()
    for spec in derived
        Meta.isexpr(spec.expression, :_rk_fit_input) || continue
        twinned = _rk_fit_twinned(spec.label)
        twinned === nothing || (inputs[spec.name] = twinned)
    end
    inputs
end

_rk_plan_kernels(plan::_RKValuePlan) =
    Tuple(a for a in _brm_statements(plan.assignments) if a isa _RKPreparedKernelAssignment)
_rk_plan_kernels(_plan) = ()

# An areal field's graph inputs, by its area column: the graph is a fit of the
# training areas and edges, refitted only when the areas are resampled
# (`_brm_car_fitted_graph`).
function _rk_plan_graph_inputs(plan)
    inputs = Dict{Symbol,Symbol}()
    for predictor in _rk_regression(plan).predictors, term in predictor.terms
        term.kind === :car || continue
        foreach(name -> inputs[name] = term.options.source, term.options.inputs)
    end
    inputs
end

# The inputs no design changes: fit-role inputs and fitted graphs of the
# columns that are not resampled, and fitted `constant(...)` values. A
# data-free backend binds no fit-role input: its frozen fitted values take
# their place. The exception is a scalar a constant reads, which a state saved
# by an earlier BRM holds as a scalar alone.
Base.@nospecializeinfer function _rk_design_fitted(@nospecialize(rk::RKBRMI), groups)
    columns = _rk_source_data_columns(rk, _rk_retained_program(rk))
    # Each fitted input, by the column whose resampling refits it.
    fits = merge(_rk_plan_fit_inputs(rk.plan), _rk_plan_graph_inputs(rk.plan))
    constants = union!(_rk_fit_constant_names(rk),
        (name for scalars in values(_rk_constant_scalar_inputs(rk.plan)) for name in keys(scalars)))
    frozen = rk.fitted !== nothing
    generated = _rk_generated_inputs(rk.plan)
    names = sort!([name for name in keys(columns) if name in constants ||
        haskey(generated, name) ||
        (!frozen && haskey(fits, name) && !(fits[name] in groups))])
    fitted = NamedTuple{Tuple(names)}(Tuple(columns[name] for name in names))
    frozen || return fitted
    state = _rk_fitted_state(rk)
    kept = _rk_kept_joint_groups(brm_source(rk), state, groups)
    joint = (; (input => kept[column] for (input, column) in state.fit_twins
        if haskey(kept, column))...)
    merge(fitted, joint, _rk_frozen_subset(state, _rk_resampled_fit_inputs(state, groups)).values)
end

Base.@nospecializeinfer function _rk_design_class(binder::RKDesignBinder,
        @nospecialize(replay::RKBRMI), @nospecialize(design))
    rk = binder.rk
    inputs = keys(rk_bound_data(replay))
    # A provider that emits new callables per design binds its own program;
    # a plan whose value checks the binder cannot read replays in full.
    replay.program === rk.program || return _RKDesignClass([:callables], inputs)
    _rk_design_checked(replay.plan) || return _RKDesignClass([:plan], inputs)
    columns = _rk_source_data_columns(replay, _rk_retained_program(rk))
    twins = _rk_plan_fit_inputs(replay.plan)
    fitted = binder.fitted
    sources = Pair{Symbol,Any}[]
    derived = Symbol[]
    extents = Set(first(binding) for binding in _rk_extent_bindings(replay.plan))
    scalars = _rk_fitted_scalars(rk)
    for (name, value) in columns
        # A computed integer extent can equal an unrelated scalar data value.
        # Replan its authored expression; value equality is not its source.
        if name in extents
            push!(derived, name)
            continue
        end
        # A fitted input reads the training values on every replay.
        if haskey(fitted, name) && isequal(value, fitted[name])
            push!(sources, name => _RKFixedInput(fitted[name]))
            continue
        end
        # A scalar the design omits takes the fit's value on every replay
        # (`_rk_omitted_scalars`), and the kind records that it is absent. It
        # has no column to find, whatever other column holds an equal number.
        if haskey(scalars, name) && !_brm_df_has_column(design, name)
            push!(sources, name => _RKFixedInput(value))
            continue
        end
        column = _rk_design_column_of(binder, design, name, get(twins, name, nothing), value)
        column === nothing ? push!(derived, name) :
            push!(sources, name => _RKDesignInput(column))
    end
    checks = _rk_design_checks(binder, replay.plan, design, derived)
    isempty(derived) || return _RKDesignClass(sort!(derived), inputs)
    # Recheck prior inputs on cache hits. A computed array can be the
    # very same object as one of its arguments for just the first design.
    # Only follow named arguments all the way to a raw design column.
    emitted = _rk_retained_program(rk)
    priors = _rk_prior_reads(emitted, _rk_data_response_names(replay.plan),
        _rk_placeholder_names(replay.plan))
    kept = _rk_design_kept_scalars(rk, priors, design, columns)
    for entry in _rk_checked_prior_inputs(replay.plan, emitted, priors)
        column = entry.column
        if column === nothing || !(column in binder.columns)
            return _RKDesignClass([Symbol(entry.path, entry.source)], inputs)
        end
        # The design key already records columns omitted on this replay.
        _brm_df_has_column(design, column) || continue
        _brm_df_column(design, column) === entry.value || return _RKDesignClass([column], inputs)
        any(p -> first(p) === column, kept) || push!(kept, column => deepcopy(entry.value))
    end
    # What the program fits from the fixed inputs alone is the same for every
    # design: bound frozen, it is computed once, here, not on every binding.
    fixed = Set{Symbol}(name for (name, source) in sources if source isa _RKFixedInput)
    _RKDesignClass(sources, inputs, _rk_design_lowering(replay), checks, Symbol[],
        _rk_design_frozen(replay, fixed), kept)
end

# The numeric scalars this design holds that a later design of its kind must not
# change on the cached path: those a prior reads, and those the program binds no
# input for (a literal, or an input of `constant(...)`). A later design holding
# another value replays in full, and `reprocess` refuses it or plans it.
Base.@nospecializeinfer function _rk_design_kept_scalars(@nospecialize(rk::RKBRMI), priors,
        @nospecialize(design), @nospecialize(columns))
    kept = Pair{Symbol,Any}[]
    for name in keys(_rk_fitted_scalars(rk))
        _brm_df_has_column(design, name) && (name in priors || !haskey(columns, name)) &&
            push!(kept, name => deepcopy(_brm_df_column(design, name)))
    end
    kept
end

_rk_design_checked(::Union{_RKStructuralPlan,_RKValuePlan}) = true
_rk_design_checked(_plan) = false

# The design column an input is (by identity: the planner binds raw columns
# unchanged), or `nothing` when the planner derived it.
Base.@nospecializeinfer function _rk_design_column_of(binder, @nospecialize(design), name, twin,
        @nospecialize(value))
    for column in (something(twin, name), name, binder.columns...)
        _brm_df_has_column(design, column) || continue
        _brm_df_column(design, column) === value && return column
    end
    nothing
end

# The checks `reprocess` applies to a design's values, as closures over the
# planned terms. A term whose check cannot be read off the plan marks the kind
# as planned (`derived`).
Base.@nospecializeinfer function _rk_design_checks(binder::RKDesignBinder, plan,
        @nospecialize(design), derived)
    checks = _RKDesignChecks()
    definitions = Dict(spec.label => spec.name for spec in _rk_regression(plan).derived
        if _rk_fit_twinned(spec.label) === nothing &&
            Meta.isexpr(spec.expression, :_rk_data_assignment))
    # A response omitted at fit time is outside the design key. A cached
    # check must not capture it just because the first design supplied it.
    has(column) = column !== nothing && !_rk_omitted_column(get(plan.columns, column, nothing)) &&
        (haskey(definitions, column) || _brm_df_has_column(design, column))
    function add(check, columns)
        computed = [column => definitions[column] for column in columns
            if haskey(definitions, column)]
        if isempty(computed)
            push!(checks.raw, check)
        else
            push!(checks.bound, check)
            union!(checks.columns, computed)
        end
    end
    # A joined table also contains the selected column's new labels. Checking
    # against that table alone would admit a new label on a retained margin.
    # Replay validates it against the fitted table; cached bindings do too.
    for (block, input) in _brm_named_entries(binder.level_inputs)
        haskey(input, :kept) || continue
        fitted = binder.levels.values[binder.levels.level_sets[block]]
        for column in input.columns
            column in binder.resample_groups && continue
            has(column) || continue
            add(design -> _brm_apply_fitted_levels(fitted,
                _brm_df_column(design, column); prefix="RK reprocess"), (column,))
        end
    end
    for predictor in _rk_regression(plan).predictors, term in predictor.terms
        options = term.options
        if term.kind === :hsgp && !get(options, :latent, false)
            if !all(has, _rk_design_hsgp_columns(term))
                push!(derived, Symbol(predictor.name, "#hsgp"))
                continue
            end
            add(_rk_design_hsgp_check(term), _rk_design_hsgp_columns(term))
            if haskey(options, :hyper_tables)
                group = options.group_column
                columns = _brm_hyper_columns(options.hyper_plans)
                if group in binder.resample_groups || !all(has, (group, columns...))
                    push!(derived, Symbol(predictor.name, "#hsgp_levels"))
                else
                    add(_rk_design_hyper_check(options, columns), (group, columns...))
                end
            end
            if get(options, :level_cor, nothing) isa _BRMMultigroupCoordinates
                required = (options.group_column, options.level_cor.axes...)
                if all(has, required)
                    add(_rk_design_multigroup_check(term, binder.resample_groups), required)
                else
                    push!(derived, Symbol(predictor.name, "#multigroup"))
                end
            end
        elseif term.kind === :factor && haskey(options, :index_levels)
            source = only(term.columns)
            has(source) || continue
            levels = options.index_levels
            add(design -> _brm_apply_fitted_levels(levels,
                _brm_df_column(design, source); prefix="RK reprocess"), (source,))
        elseif term.kind === :monotonic && haskey(options, :levels)
            source = options.source
            has(source) || continue
            levels = options.levels
            add(design -> _brm_apply_fitted_levels(levels,
                _brm_df_column(design, source); prefix="RK reprocess"), (source,))
        elseif term.kind === :car
            # Each row's area must be a node of the fitted graph.
            source = options.source
            has(source) || continue
            nodes = options.nodes
            add(design -> _brm_car_row_idx(nodes,
                _brm_car_labels(_brm_df_column(design, source), "area")), (source,))
        end
    end
    for (source, levels) in _rk_plan_compared_levels(plan)
        if !has(source)
            push!(derived, Symbol(something(source, :component), "#compared_levels"))
            continue
        end
        add(design -> _brm_apply_fitted_levels(levels,
            _brm_df_column(design, source); prefix="RK reprocess"), (source,))
    end
    for kernel in _rk_plan_kernels(plan)
        _rk_design_cell_check!(add, kernel, has)
    end
    # Responses bind as the design holds them: an ordered outcome lies in the
    # fitted levels, and weights are checked as the planner checks them.
    weighted = Dict{Symbol,Symbol}(_rk_value_weight_sources(plan))
    for response in _rk_regression(plan).responses
        key = response.response
        response.weights === nothing || (weighted[key] = _rk_weight_source(response.weights))
        if response.family === :ordered_logit && has(key)
            K = response.n_levels
            add(design -> _rk_check_ordered_outcomes(key,
                _brm_df_column(design, key), K), (key,))
        end
    end
    for (key, K) in _rk_ordered_observation_levels(plan)
        has(key) || continue
        add(design -> _brm_ordered_outcome_levels(key,
            _brm_df_column(design, key), (; n_levels=K)), (key,))
    end
    isempty(weighted) || _rk_design_weight_checks!(add, binder, weighted, has)
    checks
end

# The level count of each `OrderedLogistic` observation with an authored
# location: one more than its implicit cutpoint vector's length.
_rk_ordered_observation_levels(_plan) = Dict{Symbol,Int}()
function _rk_ordered_observation_levels(plan::_RKValuePlan)
    sizes = Dict{Symbol,Any}(v.name => v.size for v in plan.regression.vector_parameters)
    levels = Dict{Symbol,Int}()
    for observation in _brm_statements(plan.observations)
        observation isa _BRMPreparedObservation || continue
        law = observation.distribution
        law isa _BRMPreparedExpr && law.callable === OrderedLogistic || continue
        cutpoints = Symbol(observation.name, :_cutpoints)
        any(a -> a isa _BRMPreparedRef && a.name === cutpoints, law.args) || continue
        levels[observation.name] = sizes[cutpoints] + 1
    end
    levels
end

# A reader-route response keeps its formula weight column under the column's
# own name (`_rk_value_observation_weight`); in-cell weights are cell values.
_rk_value_weight_sources(_plan) = Pair{Symbol,Symbol}[]
_rk_value_weight_sources(plan::_RKValuePlan) = Pair{Symbol,Symbol}[
    observation.name => observation.weight.name for observation in _brm_statements(plan.observations)
    if observation isa _BRMPreparedObservation && observation.weight isa _BRMPreparedRef]

# `weighted` maps each weighted response to its weight column. The weight kind
# is the likelihood's syntax (`fweights(n)`), read off the fitted model.
function _rk_design_weight_checks!(add, binder::RKDesignBinder, weighted, has)
    prefix = "RK backend"
    # The plan already identifies the weighted responses. Read each weight
    # constructor from its statement even when the data omit the response.
    for (target, raw) in _brm_operation_entries(parent(binder.rk))
        source = get(weighted, target, nothing)
        source !== nothing && has(source) || continue
        op = _named_op(raw)
        op isa ExprColumn{typeof(~)} || continue
        rhs = last(getargs(op, 2))
        rhs isa ExprColumn && getf(rhs) === BayesianRegressionModels.weighted || continue
        kind = _brm_observation_weight_kind(getf(last(getargs(rhs))))
        response = has(target) ? target : nothing
        add(design -> _brm_check_observation_weight_values(kind,
            _brm_df_column(design, source),
            response === nothing ? nothing : length(_brm_df_column(design, response)),
            target, source; prefix), response === nothing ? (source,) : (source, response))
    end
    nothing
end

# A cached design must enforce the same fitted values as its first replay.
function _rk_design_hyper_check(options, columns)
    levels, group = options.group_levels, options.group_column
    function check(design)
        idx = _brm_apply_levels(levels, _brm_df_column(design, group))
        for column in columns
            fitted = (; levels, values=options.hyper_tables[column])
            _brm_hyper_level_values(column, _brm_df_column(design, column), group,
                levels, idx; fitted)
        end
        nothing
    end
end

# The design columns a raw-axis HSGP term reads: its axes and `rows=` column.
function _rk_design_hsgp_columns(term)
    source = get(term.options, :mask_source, nothing)
    source === nothing ? Tuple(term.columns) : (term.columns..., source)
end

# What `reprocess` checks of a raw-axis HSGP term's values: 0/1 `rows=` values
# as long as the axes (`_brm_hsgp_row_mask`), `missing` only in rows the mask
# does not carry (`_brm_axis_values`), finite axes and, unless the basis
# clamps, the carried values inside the fitted interval. A design's kind fixes
# which columns are empty or hold `missing`, so those refusals come from its
# first, planned replay.
function _rk_design_hsgp_check(term)
    options = term.options
    axes, source = Tuple(term.columns), get(options, :mask_source, nothing)
    # A term whose data-chosen kernel is periodic has no interval to leave.
    selection = get(options, :selection, nothing)
    periodic = get(options, :cov, :exp_quad) === :periodic ||
        (selection !== nothing && selection.selected === :periodic)
    # The last axis of a space × period term is periodic: only its spatial axes
    # have a box, which they may not leave.
    boxed = get(options, :cov, :exp_quad) === :space_periodic
    interval = !periodic && !boxed && get(options, :extrapolate, :error) === :error
    fixed_domain = get(options, :fixed_fits, nothing) !== nothing
    function check(design)
        raw = Tuple(_brm_df_column(design, axis) for axis in axes)
        mask = source === nothing ? nothing : _brm_hsgp_row_mask(
            _brm_df_column(design, source), length(first(raw)), source)
        values = mask === nothing ? raw : Tuple(_brm_axis_values(column, mask,
            "BRM backend lowering: data column `$axis`") for (axis, column) in zip(axes, raw))
        foreach(axis -> _brm_check_finite_axis(axis, :hsgp), values)
        interval && _brm_hsgp_replay_axes(values, options.fits, nothing, :error, mask;
            prefix="RK reprocess", names=axes, fixed_domain)
        boxed && _brm_check_hsgp_domain(options.fits, values[1:end-1]; prefix="RK reprocess")
        nothing
    end
end

# A kernel's per-cell inputs and its cell label column must agree on the cell
# count, its cell labels must be unique and each ragged join's labels and axis
# lengths must hold, as `_rk_prepare_kernel_value` requires: a plate iterating
# a shorter input would silently drop cells. Each join is checked as the graph
# checks it when it computes the partition, without building the partition,
# which binding never reads: the graph computes it once the design is bound.
function _rk_design_cell_check!(add, kernel, has)
    per_cell = unique!(Symbol[input.column for input in kernel.inputs
        if input.kind in (:element, :first_axis) && has(input.column)])
    cells = has(kernel.cell_column) ? [kernel.cell_column] : Symbol[]
    joins = unique!([input.partition for input in kernel.inputs if input.kind === :gather &&
        get(input, :partition, nothing) !== nothing &&
        all(has, (input.partition.group, input.partition.cell, input.partition.axes...)) &&
        (input.partition.order === nothing || has(input.partition.order))])
    name = kernel.name
    function check(design)
        for cell in cells
            _brm_kernel_subject_values(_brm_df_column(design, cell), cell; prefix="RK backend")
        end
        lengths = Int[_brm_data_rows(_brm_df_column(design, column)) for column in (cells..., per_cell...)]
        all(==(first(lengths)), lengths) || error(
            "RK backend: kernel `$name` positional inputs disagree on subject count")
        column(c) = _brm_df_column(design, c)
        for entry in joins
            _brm_check_ragged_rows(entry.x, entry.group, column(entry.group),
                entry.cell, column(entry.cell), entry.axes,
                Tuple(column(axis) for axis in entry.axes); entry.order,
                times=entry.order === nothing ? nothing : column(entry.order),
                observed=get(entry, :observed, false))
        end
        nothing
    end
    columns = unique!([cells; per_cell])
    for entry in joins
        union!(columns, (entry.group, entry.cell, entry.axes...))
        entry.order === nothing || union!(columns, (entry.order,))
    end
    isempty(columns) || add(check, columns)
    nothing
end

# Lowering, freezing and binding live in the ReactiveKernels extension.
function _rk_design_lowering end
function _rk_design_frozen end
function _rk_bind_design_plan end
function _rk_design_check_values end
function _rk_plan_columns end
function _rk_member_layout_inputs end

function Base.show(io::IO, binder::RKDesignBinder)
    classes = lock(() -> collect(values(binder.classes)), binder.lock)
    planned = filter(_rk_design_planned, classes)
    print(io, "RKDesignBinder(", length(classes), " design kind",
        length(classes) == 1 ? "" : "s", ", ", length(binder.fitted), " fitted input",
        length(binder.fitted) == 1 ? "" : "s")
    isempty(binder.resample_groups) ||
        print(io, ", resample_groups=", collect(binder.resample_groups))
    isempty(binder.conditions) || print(io, ", condition_groups=",
        NamedTuple{Tuple(c.group for c in binder.conditions)}(
            Tuple(c.response for c in binder.conditions)))
    print(io, ")")
    isempty(planned) && return
    derived = sort!(unique!(reduce(vcat, (c.derived for c in planned))))
    print(io, "\n  replayed in full for each design: the planner derives ",
        join(("`$d`" for d in derived), ", "), " from the design")
end
