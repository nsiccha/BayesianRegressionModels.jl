# Sequential variational Bayes: the last Gaussian approximation is the next
# window's prior. No previous observations enter the new target.

"""
    BRMSVIState
    brm_svi_checkpoint(fit)

Data-only streaming state: the global Gaussian, unit Gaussians keyed by subject
label, semantic coordinate identities and frozen `BRMFittedState` preprocessing.
It holds neither observations nor a compiled model or AD workspace. Serialize
this state to resume with `brm_svi_fit(state, builder(new_data); ...)` in another
process. Recreate custom model functions in that process before loading it.
Format 1 dense-unit states remain supported. Format 2 also stores local
diagonal-plus-low-rank factors directly, without dense matrices or optimizer
moments. Coordinate reordering preserves their covariance exactly.
This carries a fitted approximation into a new, disjoint window; it holds no
optimizer state. An interrupted optimization of the same model and data
continues from [`brm_svi_optimizer_checkpoint`](@ref) instead.

The checkpoint retains `unit_partition`. Connected continuation accepts complete
unchanged units and wholly new units; a retained subject whose component or
member order changes is refused before optimization. New checkpoints use format 3.

A later BRM continues a state written by BRM 0.2.441 or later, and one written
earlier for a model with smooth terms: where it now spells the same model's
program differently, it recognises the older spelling and converts the state. The
state of another model is refused. A state written with Julia's `serialize` holds
its types as they were, so read the file with the same Julia version and with a BRM
whose `BRMSVIState` and `BRMFittedState` have the same fields.
"""
struct BRMSVIState
    format::Int
    preprocessing::BRMFittedState
    source_id::String
    globals::Vector{Symbol}
    q::NamedTuple
    units::Dict{Any,NamedTuple}
    group::Symbol
    nested::Tuple{Vararg{Symbol}}
    shared::Tuple{Vararg{Symbol}}
    fixed::Dict{Symbol,Float64}
    unit_partition::Symbol
    layout::NamedTuple
    updates::Int
end

# Construct a legacy dense/structured subject carry in the current process.
# A serialized object still needs the Julia version and field layouts it was
# written with.
BRMSVIState(format, preprocessing, source_id, globals, q, units, group, nested,
    shared, fixed, updates) = BRMSVIState(format, preprocessing, source_id,
        globals, q, units, group, nested, shared, fixed, :subjects, updates)

BRMSVIState(format, preprocessing, source_id, globals, q, units, group, nested,
    shared, fixed, unit_partition, updates) = BRMSVIState(format, preprocessing,
        source_id, globals, q, units, group, nested, shared, fixed, unit_partition,
        NamedTuple(), updates)

include("nlme_svi_unit_streaming.jl")

_brm_svi_global_factor(q) = deepcopy((; q.family, q.μ, q.ρ, q.Β))

# The sites a fit's sparse globals ended with.
_brm_svi_fit_sites(d) = hasproperty(d, :optimizer) && hasproperty(d.optimizer, :run) &&
    hasproperty(d.optimizer.run, :sites) ? d.optimizer.run.sites : nothing

function _brm_svi_source_id(rk)
    emitted = _rk_retained_program(rk)
    io = IOBuffer()
    serialize(io, (_brm_declaration_text(brm_source(rk)), _rk_identity_statements(rk),
        _brm_stable_bindings(emitted.bindings)))
    bytes2hex(sha256(take!(io)))
end

# A streaming carry of an older spelling (`_rk_older_spellings`) as one of the
# window's: when the window's backend `rk` replays the carry's preprocessing and
# an older spelling of that replay has the carry's source
# (src/rk_smooth_replay.jl), the carry takes the replay's converted
# preprocessing and its source, and every coordinate name and key it holds
# follows (`view`: the window's SVI view). Any other carry is returned as it is,
# for the ordinary checks to judge.
function _brm_svi_older_carry(rk, view, previous::BRMSVIState)
    renames = _brm_svi_older_carry_renames(rk, view, previous)
    renames === nothing && return previous
    (; name, key) = renames
    layout = hasproperty(previous.layout, :global_keys) ?
        merge(previous.layout, (; global_keys=_brm_svi_renamed(previous.layout.global_keys, key))) :
        previous.layout
    BRMSVIState(previous.format, rk.fitted.state, _brm_svi_source_id(rk),
        Symbol[name(n) for n in previous.globals], _brm_svi_renamed_record(previous.q, key),
        Dict{Any,NamedTuple}(label => _brm_svi_renamed_record(record, key)
            for (label, record) in previous.units),
        previous.group, previous.nested, previous.shared,
        Dict{Symbol,Float64}(name(n) => value for (n, value) in previous.fixed),
        previous.unit_partition, layout, previous.updates)
end

# What reads a carry of an older spelling as the window's: `name` renames a
# coordinate and `key` a coordinate key, older => current. `nothing` unless the
# window's backend `rk` replays the carry's preprocessing and an older spelling
# of that replay has the carry's source.
function _brm_svi_older_carry_renames(rk, view, previous)
    rk.fitted === nothing && return nothing
    _brm_svi_source_id(rk) == previous.source_id && return nothing
    older = _rk_older_identity(_brm_svi_source_id, rk; state=previous.preprocessing,
        accept=isequal(previous.source_id))
    older === nothing && return nothing
    _, twin, names, spelling = older
    older_view = spelling(() -> _brm_nlme_view(twin; subject_group=view.group,
        nested_groups=view.nested_groups, shared_groups=view.shared_groups,
        unit_partition=view.unit_partition))
    keys = _brm_svi_older_keys((; view=older_view, backend=twin, spelling),
        (; view, backend=rk))
    (; name=n -> get(names, n, n), key=k -> get(keys, k, k))
end

# The keys the SVI view `older` (of the older spelling `older.spelling`) gives
# its coordinates, paired by position with `m`'s, older => current: the plain
# coordinate keys, the random-effect margins and the units' scientific keys. The
# older ones are read in that spelling, which reading them plans again.
function _brm_svi_older_keys(older, m)
    keys = Dict{Any,Any}()
    pair!(a, b) = (isequal(a, b) || (keys[a] = b); nothing)
    foreach((a, b) -> pair!((; coordinate=a), (; coordinate=b)),
        older.view.coordinates, m.view.coordinates)
    old_coordinates, old_scientific = older.spelling(() ->
        (_brm_svi_coordinate_keys(older), _brm_svi_scientific_keys(older)))
    foreach(pair!, old_coordinates, _brm_svi_coordinate_keys(m))
    current = _brm_svi_scientific_keys(m)
    for (j, key) in old_scientific
        haskey(current, j) && pair!(key, current[j])
    end
    keys
end

_brm_svi_renamed(keys::AbstractVector, key) = (out = similar(keys);
    foreach(i -> out[i] = key(keys[i]), eachindex(keys)); out)
# A saved record's keys (`keys`, and a unit's `semantic`) under `key`.
_brm_svi_renamed_record(record, key) = merge(record,
    hasproperty(record, :keys) ? (; keys=_brm_svi_renamed(record.keys, key)) : (;),
    hasproperty(record, :semantic) ? (; semantic=_brm_svi_renamed(record.semantic, key)) : (;))

function _brm_svi_unit_keys(m, i)
    keys = m.view.subject_margins[i]
    length(Set(keys)) == length(keys) || throw(ArgumentError(
        "brm_svi_fit: unit $(repr(m.view.levels[i])) has ambiguous latent coordinate " *
        "identities; streaming requires identifiable persistent unit coordinates"))
    keys
end

function _brm_svi_scientific_keys(m)
    result = Dict{Int,NamedTuple}()
    for i in eachindex(m.view.levels)
        for (j, key) in zip(m.view.subject_coordinates[i], _brm_svi_unit_keys(m, i))
            result[j] = key
        end
    end
    result
end
_brm_svi_global_keys(m, globals) = let scientific = _brm_svi_scientific_keys(m)
    [get(scientific, j, (; coordinate=m.view.coordinates[j])) for j in globals]
end

function _brm_svi_owned_unit_keys(m, blocks, i; scientific=_brm_svi_scientific_keys(m))
    result = NamedTuple[get(scientific, j, (; coordinate=m.view.coordinates[j]))
        for j in blocks[i]]
    allunique(result) || throw(ArgumentError(
        "brm_svi_fit: inference unit $i has ambiguous coordinate identities"))
    result
end

# What tells whether a unit's missing entries are those of a checkpoint: the digest
# of the bound data, or `nothing` for a model whose units own no such entry.
function _brm_svi_completion_data(m)
    any(margins -> any(_brm_svi_completion_key, margins), m.view.subject_margins) || return nothing
    _brm_value_digest(_brm_rk_binding_parts(m.backend).data)
end

# What the missing `mi(x)` entries that a window cannot start fresh belong to: those
# that are no unit draws, and the unit draws among the shared coordinates `globals`.
# Per column the kind of its entries, and the digest of the bound data, or of the
# column alone where it is not on the units' rows.
function _brm_svi_entry_data(m, globals)
    result = Dict{Symbol,NamedTuple}()
    data = nothing
    whole() = data === nothing ?
        (data = _brm_value_digest(_brm_rk_binding_parts(m.backend).data)) : data
    for entries in _brm_svi_shared_entries(m)
        result[entries.target] = entries.places === nothing ?
            (; kind=:column, digest=_brm_svi_entry_column(m, entries.target)) :
            (; kind=:centered, digest=whole())
    end
    shared = Set(globals)
    for (block, margins) in zip(m.view.subject_coordinates, m.view.subject_margins),
            (j, key) in zip(block, margins)
        _brm_svi_completion_key(key) && j in shared || continue
        result[key.predictor] = (; kind=:promoted, digest=whole())
    end
    result
end
_brm_svi_entry_layout(m, globals) = let entries = _brm_svi_entry_data(m, globals)
    isempty(entries) ? (;) : (; entries)
end

# A retained unit's factor and the global factor replace the priors of all their
# coordinates, a centered entry's law included, so such an entry cannot start fresh
# as a unit draw does: its estimates carry over on the same data, or not at all.
function _brm_svi_check_entries(m, globals, previous)
    held = get(previous.layout, :entries, Dict{Symbol,NamedTuple}())
    for (name, entry) in sort!(collect(_brm_svi_entry_data(m, globals)); by=first)
        old = get(held, name, nothing)
        isequal(old, entry) && continue
        column = entry.kind === :column
        found = old === nothing ? "the checkpoint does not record which data they belong " *
            "to (an earlier BRM version wrote it)" : column ?
            "this window has another column `$name`" : "this window has other data"
        advice = if column
            "Pass the same `$name` in every window, with the same rows in the same order, " *
            "or fit this window without the checkpoint."
        elseif entry.kind === :centered
            "Continuing centered entries on other data is not supported. Fit the first " *
            "window again with `RKBRMI(brmi; completions = (:$name,))`, and the later ones " *
            "the same way: the entries are then unit draws, which start fresh in every " *
            "window. This checkpoint does not fit that form."
        else
            "They are shared coordinates of this fit (`global_coordinates`, or the " *
            "separator of connected units), which cannot start fresh. Fit this window " *
            "without the checkpoint."
        end
        throw(ArgumentError("brm_svi_fit: the estimates of the missing entries of " *
            "`mi($name)` belong to the checkpoint's " * (column ? "column" : "data") *
            ", and $found. $advice"))
    end
    nothing
end

# Each of a unit's `keys`' position in its record `old`, 0 for one that starts
# fresh, or `nothing` when their layouts differ. On other data than the record's,
# every missing entry is another observation's, whatever row it is in.
function _brm_svi_carried_positions(keys, old, data)
    same = data !== nothing && isequal(get(old, :completion_data, nothing), data)
    fresh(key) = !same && _brm_svi_completion_key(key)
    index = Dict{Any,Int}(key => j for (j, key) in enumerate(old.keys) if !fresh(key))
    perm = Int[fresh(key) ? 0 : get(index, key, -1) for key in keys]
    any(==(-1), perm) || count(>(0), perm) != length(index) ? nothing : perm
end

# The record `old` over the positions `perm` of `_brm_svi_carried_positions`: the
# marginal of the coordinates it keeps, beside the standard normal prior of the
# entries that start fresh.
function _brm_svi_carried_record(old, perm)
    all(>(0), perm) && length(perm) == length(old.M) && return old, perm
    d, kept = length(perm), findall(>(0), perm)
    from = perm[kept]
    M = zeros(d)
    M[kept] .= old.M[from]
    factor = if get(old, :family, :dense) === :diagonal_lowrank
        ρ, Β = zeros(d), zeros(d, size(old.Β, 2))
        ρ[kept] .= old.ρ[from]
        Β[kept, :] .= old.Β[from, :]
        (; family=:diagonal_lowrank, ρ, Β)
    else
        Λ = Matrix{Float64}(I, d, d)
        covariance = inv(cholesky(Symmetric(Matrix{Float64}(old.Λ))))
        Λ[kept, kept] .= inv(cholesky(Symmetric(covariance[from, from])))
        (; Λ)
    end
    record = (; M, factor...)
    if hasproperty(old, :centering)
        centering = fill(NaN, d)
        centering[kept] .= old.centering[from]
        record = (; record..., centering)
    end
    c = get(old, :coupling, nothing)
    if c !== nothing
        position = zeros(Int, length(old.M))
        position[from] .= kept
        rows = findall(row -> position[row] > 0, c.rows)
        record = (; record..., coupling=(; rows=position[c.rows[rows]], c.columns,
            W=c.W[rows, :], c.center))
    end
    record, collect(1:d)
end

# `keys` is what the streaming carry matches; `semantic` names every
# random-effect draw by its level label, as `brm_svi_combine` matches slices.
function _brm_svi_save_units!(units, m, q, blocks=m.view.subject_coordinates;
        levels=m.view.levels, centering_maps=nothing)
    scientific = _brm_svi_scientific_keys(m)
    semantic = _brm_svi_coordinate_keys(m)
    completion_data = _brm_svi_completion_data(m)
    for (i, label) in enumerate(levels)
        saved = merge(_brm_svi_saved_unit(
            _brm_svi_owned_unit_keys(m, blocks, i; scientific), q.M[i], q.Λ[i], q.U[i]),
            (; semantic=semantic[blocks[i]]))
        any(_brm_svi_completion_key, saved.semantic) &&
            (saved = merge(saved, (; completion_data)))
        # A centered fit's unit factor is over its learned coordinates: its
        # controls, one logit per coordinate, define that frame.
        units[label] = hasproperty(q, :centering) ? merge(saved,
            (; centering=_brm_svi_coordinate_controls(q, i, length(q.M[i])),
               centering_maps=deepcopy(centering_maps[i]))) : saved
        # A coupled unit's prior in the next window is conditional on the globals
        # (src/nlme_svi_coupling.jl).
        coupled = _brm_svi_saved_coupling(q, i)
        coupled === nothing || (units[label] = merge(units[label], (; coupling=coupled)))
    end
    units
end

# The centering policy a streaming state saves. It names `fields` only when the
# field map is on, so a state of a fit without it keeps the layout it always had.
function _brm_svi_centering_layout(q)
    hasproperty(q, :centering) || return NamedTuple()
    saved = _brm_svi_saved_centering(q.centering)
    policy = (; q.centering.start, q.centering.step, saved.constant_laws)
    (; centering=saved.fields ? merge(policy, (; fields=true)) : policy)
end

function brm_svi_checkpoint(fit)
    hasproperty(fit, :diagnostics) && hasproperty(fit.diagnostics, :q) ||
        throw(ArgumentError("brm_svi_checkpoint: expected a brm_svi_fit result"))
    d = fit.diagnostics
    d.streaming === nothing || return deepcopy(d.streaming)
    m = d.model
    _brm_svi_source_id(m.backend) == d.source_id || throw(ArgumentError(
        "brm_svi_checkpoint: model source changed since the fit"))
    state = brm_fitted_state(m.backend)
    blocks = hasproperty(d, :units) ? d.units : m.view.subject_coordinates
    estimated = Set(vcat(d.globals, reduce(vcat, blocks; init=Int[])))
    fixed = Dict(m.view.coordinates[i] => m.unit[i] for i in eachindex(m.unit)
        if !(i in estimated))
    levels = hasproperty(d, :unit_levels) ? d.unit_levels : m.view.levels
    maps = if hasproperty(d.q, :centering)
        if hasproperty(d, :centering_maps)
            d.centering_maps
        else
            # A fit made before affine maps were recorded can be checkpointed
            # again while its bound model is still available.
            t = (; m, units=blocks, globals=d.globals, ownership=(; owner=d.owner))
            _brm_svi_centering_maps(_brm_svi_centered_target(t, d.q), d.q)
        end
    else
        nothing
    end
    units = _brm_svi_save_units!(Dict{Any,NamedTuple}(), m, d.q, blocks;
        levels, centering_maps=maps)
    options = d.separator === nothing ? (; separator=:none) : _brm_svi_policy_options(d.separator)
    if hasproperty(d, :optimizer) && get(d.optimizer.identity, :field_states, :global) === :units
        options = merge(options, (; field_states=:units))
    end
    layout = (; options, global_keys=_brm_svi_global_keys(m, d.globals),
        _brm_svi_centering_layout(d.q)..., _brm_svi_entry_layout(m, d.globals)...)
    if get(d, :field_projection, nothing) !== nothing
        layout = merge(layout, (; field_projection=d.field_projection))
    end
    factors = _brm_svi_factors(m)
    BRMSVIState(3, deepcopy(state), _brm_svi_source_id(m.backend),
        copy(m.view.coordinates[d.globals]),
        _brm_svi_global_record(m, d.q, d.globals, factors; sites=_brm_svi_fit_sites(d)),
        units, m.view.group,
        Tuple(keys(m.view.nested_groups)), m.view.shared_groups, fixed,
        m.view.unit_partition, layout, 0)
end
brm_svi_checkpoint(state::BRMSVIState) = deepcopy(state)

# Restore semantic ownership before rediscovering the new window's local
# coordinates. An absent ordinary block remains in the carried checkpoint;
# it must not become a new global merely because this window has no reader.
function _brm_svi_previous_ownership!(estimated, seeds, promoted, m, previous::BRMSVIState; levels=m.view.levels)
    position = Dict(name => i for (i, name) in enumerate(m.view.coordinates))
    labels = Dict(label => i for (i, label) in enumerate(levels))
    for name in previous.globals
        haskey(position, name) && push!(promoted, position[name])
    end
    absent = Int[]
    for (label, unit) in previous.units, key in unit.keys
        hasproperty(key, :coordinate) || continue
        j = get(position, key.coordinate, 0)
        j == 0 && continue
        i = get(labels, label, 0)
        if i == 0
            estimated[j] = false
            push!(absent, j)
        else
            push!(seeds[i], j)
        end
    end
    sort!(unique!(promoted))
    absent
end

function _brm_svi_carried_state(previous::BRMSVIState, t, q,
        centering_maps=_brm_svi_centering_maps(t, q), projection=_brm_svi_field_projection(t,q);
        sites=nothing)
    m = t.m
    options = _brm_svi_separator_options(t)
    t.field_states === :units && (options = merge(options, (; field_states=:units)))
    layout = (; options, global_keys=_brm_svi_global_keys(m,t.globals),
        _brm_svi_centering_layout(q)..., _brm_svi_entry_layout(m, t.globals)...)
    projection === nothing || (layout = merge(layout, (; field_projection=projection)))
    BRMSVIState(3, deepcopy(previous.preprocessing), previous.source_id,
        copy(previous.globals), _brm_svi_global_record(m, q, t.globals, t.ownership.factors;
            previous=previous.q, sites),
        _brm_svi_save_units!(deepcopy(previous.units), m, q, t.units;
            levels=_brm_svi_unit_levels(t), centering_maps), previous.group,
        previous.nested, previous.shared, copy(previous.fixed),
        previous.unit_partition, layout, previous.updates + 1)
end

# Model-scope arrays can retain coordinates of absent units. The target
# integrates those carried factors out, but packed output still represents
# their marginal uncertainty rather than filling those slots with constants.
function _brm_svi_fill_absent_draws!(rng, draws, t, previous::BRMSVIState)
    isempty(t.ownership.absent) && return draws
    positions = Dict(t.m.view.coordinates[j] => j for j in t.ownership.absent)
    for unit in values(previous.units)
        source, destination = Int[], Int[]
        for (k, key) in enumerate(unit.keys)
            hasproperty(key, :coordinate) || continue
            j = get(positions, key.coordinate, 0)
            j == 0 && continue
            push!(source, k)
            push!(destination, j)
        end
        isempty(source) && continue
        centering = _brm_svi_centering(t)
        sweep = get(t, :field_sweep, nothing)
        for draw in axes(draws, 2)
            g = draws[t.globals, draw]
            z = _brm_svi_saved_unit_draw(rng, unit, g)
            centering === nothing || _brm_svi_absent_draw!(z, centering,
                _brm_svi_centering_frame(centering, t, g), unit, source, destination;
                field_positions=sweep === nothing ? nothing : sweep.absent.by_position)
            draws[destination, draw] .= z[source]
        end
    end
    draws
end

# Only grouping level fits may change. A transform of the grouping column
# itself (e.g. standardize(subject)) must remain frozen too.
function _brm_svi_level_values(rk, groups)
    emitted = _rk_retained_program(rk)
    twins = Dict(_rk_plan_fit_inputs(rk.plan))
    inputs = Set(input for (input, column) in twins if column in groups)
    names = Set{Symbol}()
    for stmt in emitted.main.args
        Meta.isexpr(stmt, :(=), 2) && stmt.args[1] isa Symbol || continue
        rhs = stmt.args[2]
        Meta.isexpr(rhs, :call) && rhs.args[1] in (:brm_fit_levels, :brm_joint_fit_levels) || continue
        all(x -> x in inputs, rhs.args[2:end]) && push!(names, stmt.args[1])
    end
    names
end

_brm_svi_check_preprocessing(rk, previous) = _brm_svi_check_preprocessing(rk,
    previous.preprocessing, (previous.group, previous.nested...))

# `rk`'s preprocessing equals `old` except the level tables of `groups`.
function _brm_svi_check_preprocessing(rk, old::BRMFittedState, groups;
        caller="brm_svi_fit", hint="replay with the previous frozen preprocessing")
    isequal(_rk_fitted_constants(rk), old.constants) || throw(ArgumentError(
        "$caller: preprocessing changed: constant(...) values differ; $hint"))
    names, _ = _rk_fitted_value_names(rk; prefix="brm_svi_fit",
        spelled=emitted -> _rk_constants_as_stored(old.program, emitted, rk.plan))
    values = _rk_frozen_values(rk, names).values
    allowed = _brm_svi_level_values(rk, groups)
    for name in union(keys(old.fitted.values), keys(values))
        name in allowed && continue
        haskey(old.fitted.values, name) && haskey(values, name) &&
            isequal(old.fitted.values[name], values[name]) || throw(ArgumentError(
                "$caller: preprocessing changed: fitted value `$name` differs; $hint"))
    end
    # A data-free replay uses its original planner fits. Exporting its current
    # graph values is useful above, but recording fits from its current rows
    # would refit Julia-side transforms that the bound plan has kept frozen.
    fits = rk.fitted === nothing ? _rk_recorded_fits(rk) : rk.fitted.state.fits
    for key in union(keys(old.fits), keys(fits))
        first(key) === :levels && last(key) in groups && continue
        # The rows with missing entries belong to a binding's data. A window or a
        # slice has its own, and a state of an earlier BRM does not record them.
        first(key) === :missing_rows && continue
        # Which declared levels of a random slope's column the rows hold: the
        # programs, compared apart from this, name each level with a coefficient.
        first(key) === :observed_levels && continue
        # Exporting BRM version metadata; not a fitted preprocessing transform.
        first(key) === :brm_version && continue
        haskey(old.fits, key) && haskey(fits, key) &&
            isequal(old.fits[key], fits[key]) || throw(ArgumentError(
                "$caller: preprocessing changed: fitted transform $(repr(key)) differs; $hint"))
    end
    nothing
end

_brm_svi_check_partition(view, previous; caller="brm_svi_fit") =
    view.unit_partition === previous.unit_partition || throw(ArgumentError(
        "$caller: unit_partition changed since the checkpoint"))

function _brm_svi_check_units(view, previous)
    _brm_svi_check_partition(view, previous)
    view.unit_partition === :connected || return nothing
    retained = Dict(subject => label for label in keys(previous.units) for subject in label)
    for label in view.levels, subject in label
        haskey(retained, subject) || continue
        isequal(retained[subject], label) || throw(ArgumentError(
            "brm_svi_fit: connected membership changed for subject $(repr(subject)); " *
            "streaming requires complete unchanged connected units or wholly new units"))
    end
    nothing
end

function _brm_svi_check_model(t, previous)
    m = t.m
    previous.format in (1, 2, 3) || throw(ArgumentError("brm_svi_fit: unsupported streaming state format"))
    m.view.group === previous.group && Tuple(keys(m.view.nested_groups)) == previous.nested &&
        m.view.shared_groups == previous.shared || throw(ArgumentError(
            "brm_svi_fit: subject/nested/shared grouping partition changed"))
    _brm_svi_check_units((; unit_partition=m.view.unit_partition,
        levels=_brm_svi_unit_levels(t)), previous)
    _brm_svi_check_preprocessing(m.backend, previous)
    _brm_svi_source_id(m.backend) == previous.source_id || throw(ArgumentError(
        "brm_svi_fit: model source changed (declaration, emitted program or callable bindings)"))
    globals = t.globals
    _brm_svi_check_entries(m, globals, previous)
    m.view.coordinates[globals] == previous.globals || throw(ArgumentError(
        "brm_svi_fit: global coordinate layout changed"))
    if hasproperty(previous.layout, :global_keys)
        isequal(_brm_svi_global_keys(m, globals), previous.layout.global_keys) ||
            throw(ArgumentError("brm_svi_fit: promoted global subject identities changed"))
    end
    estimated = Set(vcat(globals, reduce(vcat, t.units; init=Int[]), t.ownership.absent))
    fixed = Dict(m.view.coordinates[i] => m.unit[i] for i in eachindex(m.unit)
        if !(i in estimated))
    isequal(fixed, previous.fixed) || throw(ArgumentError(
        "brm_svi_fit: fixed shared coordinates changed"))
    nothing
end

function _brm_svi_family(previous::BRMSVIState, family)
    family === nothing && return previous.q.family
    typeof(family) === typeof(previous.q.family) &&
        _brm_svi_rank(family) == _brm_svi_rank(previous.q.family) || throw(ArgumentError(
            "brm_svi_fit: streaming keeps the previous global Gaussian family and rank"))
    family
end

struct _BRMSVIStreamingPrior{G,H,Q,P,J}
    global_factor::G
    geometry::H
    units::Q
    carried::BitVector
    authored::P
    # A centered checkpoint's per-coordinate control logits of each carried
    # unit (`nothing` for a new unit or an uncentered checkpoint).
    controls::Vector{Union{Nothing,Vector{Float64}}}
    # A coupled checkpoint's regression of each carried unit's coupled rows on its
    # coupled globals (`nothing` for a new unit or an uncoupled checkpoint).
    coupling::Vector{Union{Nothing,NamedTuple}}
    # The joint factor of the globals it holds (`_brm_svi_joint_prior`), or `nothing`.
    joint::J
end

function _brm_svi_initialize(t, previous::BRMSVIState, family;
        start, inits, global_scale, unit_scale, unit_dense_limit=64, unit_rank=8)
    _brm_svi_check_model(t, previous)
    q0 = previous.q
    q = _brm_svi_params(t, q0.μ, family; global_scale=1.0, unit_scale=1.0,
        unit_dense_limit, unit_rank)
    q.ρ .= q0.ρ
    q.Β .= q0.Β
    median = first(_brm_nlme_prior_median_point(t.m))
    for (i, block) in enumerate(t.units)
        q.M[i] .= median[block]
    end
    carried = falses(length(t.units))
    controls = Vector{Union{Nothing,Vector{Float64}}}(nothing, length(t.units))
    couplings = Vector{Union{Nothing,NamedTuple}}(nothing, length(t.units))
    scientific = _brm_svi_scientific_keys(t.m)
    completion_data = _brm_svi_completion_data(t.m)
    undated = Any[]
    for (i, label) in enumerate(_brm_svi_unit_levels(t))
        keys = _brm_svi_owned_unit_keys(t.m, t.units, i; scientific)
        haskey(previous.units, label) || continue
        carried[i] = true
        old = previous.units[label]
        perm = _brm_svi_carried_positions(keys, old, completion_data)
        perm === nothing &&
            throw(ArgumentError("brm_svi_fit: unit $(repr(label)) changed its latent " *
                "coordinate layout; streaming carries persistent unit statics"))
        any(_brm_svi_completion_key, old.keys) && !hasproperty(old, :completion_data) &&
            push!(undated, label)
        old, perm = _brm_svi_carried_record(old, perm)
        _brm_svi_restore_unit!(q, i, old, perm)
        hasproperty(old, :centering) && (controls[i] = old.centering[perm])
        couplings[i] = _brm_svi_restored_coupling(old, perm)
    end
    isempty(undated) || @warn("brm_svi_fit: the checkpoint is of an earlier BRM version, " *
        "which did not record the data its missing `mi(x)` entries belong to; those of " *
        "$(length(undated)) returning units start from their prior")
    prior = _BRMSVIStreamingPrior(_brm_svi_global_factor(q),
        _brm_svi_global_geometry(q), deepcopy((; q.M, q.Λ, q.U)), carried, t.prior, controls,
        couplings, _brm_svi_joint_prior(get(q0, :joint, nothing), q0))
    # Frozen preprocessing has matched the field geometry and channel labels,
    # and every carried block above has matched its coordinates. Their joint
    # Gaussian replaces the authored field prior, including its global states.
    # Keep the geometry for mapping learned field coordinates into observations.
    merge(_brm_svi_carried_touched(t, couplings), (; prior, field_geometry=t.fields, fields=nothing)), q
end

# Reuse the carried geometry throughout the window. Keep LAPACK's paired
# solves on the prepared Cholesky for the same rounding as the original fit.
_svi_gram_solve(K::Cholesky, rhs) = K \ rhs
_brm_svi_carried_precision(h, x) = _svi_factor_precision(h.s, h.V, h.K, x)
_brm_svi_carried_precision(h::_BRMSVIQRGeometry, x) = _brm_svi_global_precision(h, x)

function _brm_svi_global_term(prior::_BRMSVIStreamingPrior, t, g)
    δ = g - prior.global_factor.μ
    h = prior.geometry
    precision_δ, logdet_cov = _brm_svi_carried_precision(h, δ), _brm_svi_global_logdet(h)
    if prior.joint !== nothing
        (; positions, precision, logdet_change) = prior.joint
        precision_δ[positions] .= precision * δ[positions]
        logdet_cov += logdet_change
    end
    _svi_streaming_global(δ, precision_δ, logdet_cov)
end

_brm_svi_carried_unit(δ, Λ, U) = _svi_streaming_dense(δ, Λ, U)
_brm_svi_carried_unit(δ, Λ::_BRMSVIUnitPrecision, U) =
    _svi_streaming_unit(δ, Λ * δ, _brm_svi_unit_logdet_root(U))

function _brm_svi_carried_term!(gg, units, i, g, z, carried)
    δ = _brm_svi_carried_shift!(z - units.M[i], carried, g)
    value, gradient = _brm_svi_carried_unit(δ, units.Λ[i], units.U[i])
    _brm_svi_carried_gradient!(gg, carried, gradient)
    value, gradient
end

function _brm_svi_unit_prior!(gg, gz, prior::_BRMSVIStreamingPrior, t, i, g, z)
    prior.carried[i] || return _brm_svi_unit_prior!(gg, gz, prior.authored, t, i, g, z)
    value, gradient = _brm_svi_carried_term!(gg, prior.units, i, g, z, prior.coupling[i])
    gz .+= gradient
    value
end

function _brm_svi_device_prior(t, prior::_BRMSVIStreamingPrior)
    prior.joint === nothing || throw(ArgumentError("brm_svi_fit: the previous window's " *
        "sparse globals have a joint factor (sparse_globals = :collapsed), which " *
        "requires device=:cpu"))
    # A resumed optimizer may have moved away from its frozen prior.
    _brm_svi_require_device_geometry((; prior.global_factor..., prior.units.Λ), 0)
    h = prior.geometry
    geometry = (; h.s, h.V, lower=Matrix(h.K.L), logdet_cov=_brm_svi_global_logdet(h))
    (; prior.global_factor, geometry, prior.units, prior.carried, prior.controls, prior.coupling)
end

"""
    brm_svi_fit([save,] previous, x_new; kwargs...)

Continue on a disjoint new observation window. `previous` is an SVI result or
a data-only [`BRMSVIState`](@ref). To continue an interrupted optimization of
the same model and data instead, use [`brm_svi_resume`](@ref); `save`,
`stop_after` and `checkpoint_every` interrupt this window's fit as they do
[`brm_svi_fit`](@ref)'s. `x_new` is the same model on the new window:
a `BRMI` is lowered with the state's frozen preprocessing; an `RKBRMI` or
prepared `BRMNLMEModel` must already have that preprocessing. A previous fit
also accepts raw new data, rebinding its model declaration. A state resumed in
another process takes `builder(new_data)` instead.

The target is `q_previous(globals, units) * p(new_data | globals, units)`.
Both the optimizer start and the prior use the previous factors. The history
is carried through a Gaussian family, never re-evaluated. This sequential
approximation can depend on window order and is not a cumulative-data refit.
Under linear coupling (the default) a carried unit's prior is its factor
conditional on the globals it was coupled to, so the global/unit dependence it
learned is carried. Unit-owned GMRF states also keep their one-pass field map,
which preserves dependence through direct parents on the fitted support. In the
learned coordinates the unit Gaussians are independent conditional on globals.
Do not supply overlapping windows: their likelihood would be counted again.

Units are matched by label and semantic coordinate identity. New labels get
their authored unit priors under the carried global factor;
absent labels retain their factors in the checkpoint and recover them on
return. An existing unit's latent coordinate set must stay fixed (persistent
statics, not growing time-state blocks), except for its missing `mi(x)` entries:
they belong to observations, so a returning unit keeps its random effects and
starts the new window's entries from their prior, whichever rows they are in.
Only a window of the checkpoint's own data keeps the estimates of its entries.
This holds for entries that are unit draws. One whose law reads no unit effect stays
centered when `x_new` is a `BRMI`, and a window on other data is then refused: fit
every window with `RKBRMI(brmi; completions = (:x,))`. The entries of a table that
the model reads through an index (`x[device]`) carry over while the table is
the same. List the same devices in the same order in every window: two with equal
values can be swapped without BRM seeing it.
Global coordinates and preprocessing
must stay fixed. For nested units, pass the new window's `nested_groups` map.
For a `field_states=:units` checkpoint, supply observations on the same fitted
positions, times and channels. A retained field coordinate keeps its owner.
Only new-window units are minibatched; diagnostics count their gradient calls.
Checkpoint size grows with distinct units, not the number of observations.
"""
brm_svi_fit(previous, x_new; kwargs...) = _brm_svi_window_fit(nothing, previous, x_new; kwargs...)
brm_svi_fit(save::Function, previous, x_new; kwargs...) =
    _brm_svi_window_fit(save, previous, x_new; kwargs...)

function _brm_svi_window_fit(save, previous, x_new; device=:cpu, laplace=nothing, kwargs...)
    state = brm_svi_checkpoint(previous)
    collapsed = state isa BRMSVILaplaceState
    collapsed || laplace===nothing || throw(ArgumentError(
        "brm_svi_fit: GaussianBlockLaplace continuation requires a BRMSVILaplaceState; " *
        "an ordinary SVI checkpoint has no common-factor carry"))
    x = if x_new isa Union{BRMI,RKBRMI,BRMNLMEModel}
        x_new
    elseif previous isa Union{BRMSVIState,BRMSVILaplaceState}
        throw(ArgumentError("brm_svi_fit: pass builder(new_data) with a saved SVI checkpoint"))
    else
        _brm_rebind_brmi(brm_source(previous.diagnostics.model.backend), x_new)
    end
    x, options = _brm_svi_window_input(state, x, (; kwargs...); caller="brm_svi_fit")
    state = _brm_svi_window_carry(state, x, options)
    if collapsed
        _brm_svi_laplace_device(device)
        return _brm_svi_laplace_dispatch(save, x, state,
            laplace===nothing ? state.method : laplace; options...)
    end
    _brm_svi_fit(save, x, state; device, options...)
end

# The carried state as the window's model `x` (`_brm_svi_window_input`) reads it:
# a carry of an older spelling under the window's names and source
# (`_brm_svi_older_carry`). The window's view is the prepared model's, or the
# one its grouping options give.
_brm_svi_window_carry(state::BRMSVIState, x, options) = _brm_svi_window_carried(state, x, options)
function _brm_svi_window_carried(state, x, options)
    rk = x isa BRMNLMEModel ? x.backend : x isa RKBRMI ? x : return state
    _rk_older_program(rk, state.preprocessing.program) || return state
    view = x isa BRMNLMEModel ? x.view : _brm_nlme_view(rk;
        subject_group=get(options, :subject_group, nothing),
        nested_groups=get(options, :nested_groups, NamedTuple()),
        shared_groups=get(options, :shared_groups, ()),
        unit_partition=something(get(options, :unit_partition, nothing), :subjects))
    _brm_svi_older_carry(rk, view, state)
end
_brm_svi_window_carry(state, x, options) = state

# The new window's model under the carried state: a BRMI is lowered with the
# state's frozen preprocessing, and the carried subject and shared groupings
# are the defaults of a model not yet prepared.
function _brm_svi_window_input(state, x, options; caller)
    if x isa BRMI
        _brm_declaration_text(x) == _brm_stable_declaration(state.preprocessing.declaration) || throw(ArgumentError(
            "$caller: model source changed"))
        x = RKBRMI(x, state.preprocessing; resample_groups=(state.group, state.nested...))
    end
    # Before the carried options apply: they are meaningless on another partition.
    partition = x isa BRMNLMEModel ? x.view.unit_partition :
        something(get(options, :unit_partition, nothing), state.unit_partition)
    _brm_svi_check_partition((; unit_partition=partition), state; caller)
    defaults = hasproperty(state, :layout) && hasproperty(state.layout, :options) ?
        merge((; cell_units=:first_unit), state.layout.options) : NamedTuple()
    x, x isa BRMNLMEModel ? merge(defaults, options) :
        merge(defaults, (; subject_group=state.group, shared_groups=state.shared,
            unit_partition=state.unit_partition), options)
end
