# Population recipes use Base, explicit GlobalRefs and the fit's leaf bindings.
module _RKPopulationScope end

function _rk_population_block(binder, site)
    matches = [block for block in keys(binder.levels.level_sets)
        if site === block || startswith(string(site), string(block, "."))]
    isempty(matches) && return BRM._rk_record_root(site)
    matches[argmax(length.(string.(matches)))]
end

function _rk_population_sites(binder)
    inputs = binder.level_inputs
    groups = Tuple(name for (name, input) in pairs(inputs) if input.kind === :group_effects)
    locals = Dict{Symbol,Tuple}()
    memberships = Dict{Symbol,Tuple}()
    if !isempty(groups)
        records = Any[]
        for r in BRM._rk_coordinate_records(binder.rk; adaptive=true)
            if r.kind === :cell_component
                # A collection shares site names across members. Its transport
                # omits R2D2 blocks, which the centering records retain.
                members = isempty(r.member_adaptive) ? r.members :
                    first(r.member_adaptive).coordinates
                append!(records, (BRM._brm_rk_scoped_record((r.declaration,), m) for m in members))
            else
                push!(records, r)
            end
        end
        for r in records
            r.kind in (:ranef, :mm_ranef, :r2d2_ranef) || continue
            block = _rk_population_block(binder, r.z)
            block in groups || continue
            if r.kind === :mm_ranef && !haskey(inputs[block], :member)
                memberships[binder.levels.level_sets[block]] = inputs[block].columns
            end
            locals[block] = haskey(r, :mixing) ? (r.z, r.mixing) : (r.z,)
        end
    end
    for block in groups
        haskey(locals, block) || throw(ArgumentError(
            "rk_new_population_effects: group `$block` has no fitted effects"))
    end
    declarations = Tuple(site => input.columns for (name, input) in pairs(inputs)
        for site in get(locals, name, (name,)))
    sites, columns = map(first, declarations), map(last, declarations)
    (; groups, sites, columns, locals, memberships)
end

# SHA supplies a stable namespace across processes. Keep the absolute position
# in a separate word so a chunk or a different scheduling order is immaterial.
function _rk_population_key(seed, columns, site)
    digest = BRM.sha256(join((seed, columns..., site), '\0'))
    foldl((key, byte) -> (key << 8) | byte, @view(digest[1:8]); init=UInt64(0))
end

# The keyed query reads signed words. Preserve every bit of a SHA key or
# positive UInt64 position, including those above typemax(Int64).
_rk_draw_word(x) = reinterpret(Int64, UInt64(x))
_rk_population_keys(key, extent::Tuple) = _rk_draw_word(key)
_rk_population_keys(key, extents::AbstractVector) =
    [_rk_draw_word(_rk_population_key(key, (i,), :member)) for i in eachindex(extents)]

_rk_population_streams(population, seed) = NamedTuple{population.sites}(
    map((cols, site) -> _rk_population_key(seed, cols, site), population.columns, population.sites))

# The export has no readings, retained labels or mixing-weight stream.
# Diagnose these before preparing any query or looking up design columns.
function _rk_export_population(binder)
    if !isempty(binder.conditions)
        c = first(binder.conditions)
        throw(ArgumentError(
            "block `$(c.block)` uses condition_groups and needs readings of `$(c.response)`"))
    end
    isempty(binder.levels.uncovered) || throw(ArgumentError(
        "no new-level reader inputs for $(join(binder.levels.uncovered, ", "))"))
    isempty(binder.level_inputs) && throw(ArgumentError("select a grouping with resample_groups"))
    for (name, input) in pairs(binder.level_inputs)
        haskey(input, :kept) && throw(ArgumentError(
            "block `$name` has retained margins and needs fitted labels"))
        haskey(input, :member) && throw(ArgumentError(
            "block `$name` needs a level table and key per record member"))
    end
    population = BRM._rk_once!(_rk_population, binder, binder.population)
    for name in population.groups
        first(population.locals[name]) in population.student && throw(ArgumentError(
            "Student-t block `$name` requires a mixing-weight draw"))
    end
    population
end

function BRM.rk_new_population_keys(binder::BRM.RKDesignBinder, seed::Integer)
    population = _rk_export_population(binder)
    streams = _rk_population_streams(population, seed)
    NamedTuple{population.sites}(map(_rk_population_keys, values(streams), population.levels.extents))
end

# RK's single-output reader may return its array directly.
_rk_population_outputs(names, x) = NamedTuple{names}(x isa Tuple ? x : (x,))

# The fit's coordinates hold the original subjects. A new population
# supplies the level-local draws as inputs to the fitted graph instead.
# Partly retained blocks are drawn on their physical scale, where a kept
# column has a meaning independent of the order of the Cholesky factor.
function _rk_population(binder)
    info = _rk_population_sites(binder)
    (; groups, sites, locals) = info
    held = Tuple(name for name in groups if haskey(binder.level_inputs[name], :kept))
    scaled = Tuple(name for name in groups if !(name in held))
    innovations = Tuple(site for group in scaled for site in locals[group])
    bound = merge(BRM.rk_bound_data(binder.rk), binder.levels.values)
    cut = isempty(scaled) ? nothing : ReactiveKernels.extract(binder.rk.model.spec;
        have=(:unconstrained, innovations..., keys(bound)...), want=scaled)
    reader = cut === nothing ? nothing : ReactiveKernels.vectorize(
        ReactiveKernels.prepare(cut; bound); batched=(:unconstrained, innovations...))
    # A reading in the design gives a conditioned grouping its own posterior
    # law. Only sites without such a reading need a generated prior draw.
    conditions = isempty(binder.conditions) ? nothing : _rk_condition_graph(binder)
    fresh = Tuple(site for site in sites
        if !(_rk_population_block(binder, site) in held) &&
            (conditions === nothing || !(site in conditions.sites)))
    # Keep both the standardized and mixing draws of a Student-t block on
    # its existing streams until the generated query supports the mixture.
    student = Set(site for block in groups if length(locals[block]) == 2
        for site in locals[block])
    levels = _rk_population_levels(binder, info)
    has_members = any(e -> e isa AbstractVector, levels.extents)
    needs_noise = has_members || !isdisjoint(fresh, student)
    needs_effects = any(block -> first(locals[block]) in student, held)
    source = needs_noise || needs_effects ? _rk_population_source(binder, sites) : nothing
    (; info..., held, scaled, innovations, cut, reader, conditions, fresh, student, source,
        fit=BRM._RKOnce(),
        levels, has_members, needs_noise, needs_effects,
        cache=Ref{Any}(nothing), lock=ReentrantLock())
end

# Draw from the fitted hyperparameters on the requested level tables.
# Other data inputs, including prior arguments in a record, stay fitted.
# No caller-owned label column needs to survive in a cached query.
function _rk_population_source(binder, sites)
    rk = binder.rk
    plan = BRM.rk_bound_plan(rk)
    program = _rk_program(rk)
    inputs = program.inputs
    saved = _rk_frozen(rk)
    columns = BRM._rk_source_data_columns(rk.plan, inputs; frozen=saved)
    for response in BRM._rk_conditioned_names(rk.plan)
        delete!(columns, response)
    end
    # Keep fitted preprocessing such as group indices, which address the
    # original labels. The generator needs only the new tables themselves.
    keep = Set(a.name for list in (plan.assignments, plan.derived) for a in list
        if a.name in inputs.computed && haskey(plan.columns, a.name))
    if saved !== nothing
        # A saved fit binds summaries such as a mean and scale. The plan
        # still names the intermediate columns computed from the omitted
        # training rows, but those columns have no values to freeze.
        omitted = Set{Symbol}(keys(saved.inputs))
        from_training = BRM._rk_fitted_definitions(program.emitted, rk.plan, omitted)
        setdiff!(keep, keys(from_training))
        union!(keep, keys(saved.values))
    end
    setdiff!(keep, BRM._rk_observed_names(rk.plan))
    fitted = isempty(keep) ? FrozenValues() : frozen_values(plan, keep)
    tables = Dict(binder.levels.level_sets[_rk_population_block(binder, site)] => i
        for (i, site) in enumerate(sites))
    (; columns, saved, fitted, tables)
end

# Flat innovations have no fitted parents. State the same Normal law as the
# fitted component with the dimensions the binder already computed. In
# particular a curve's width needs neither its basis nor its training rows.
function _rk_population_standard(site, shape)
    dims = length(shape) == 1 ? (; rows=only(shape)) :
        (; rows=first(shape), width=only(Base.tail(shape)))
    axes = map(n -> :(1:$n), keys(dims))
    declaration = BRM._rk_ast_standard_normal(site, axes...)
    model = ReactiveKernelsPPL.RKPPLModel(Expr(:block, declaration); mod=_RKSourceScope)
    bound = bind_data(lower_rkppl(model, dims; conditioned=()), dims)
    prepare_generated(bound, (site,); keyed=true)
end

# Record members need the model's own plate, and Student-t and retained
# blocks need their fitted parents. Bind that program only for those cases.
function _rk_population_laws(binder, population, sets)
    rk = binder.rk
    (; saved, fitted, tables) = population.source
    columns = copy(population.source.columns)
    # A member component takes its table directly. Other components read
    # a definition, which RKPPL can bind to the table already computed.
    definitions = Pair{Symbol,Any}[]
    for (table, i) in tables
        if haskey(columns, table)
            columns[table] = sets[i]
        else
            push!(definitions, table => sets[i])
        end
    end
    frozen = FrozenValues(merge(fitted.values, (; definitions...)), fitted.inputs)
    # Only the saved input schema belongs in the activity analysis.
    # Supply the extra cached values when binding the unobserved model.
    function lower(model)
        plan = lower_rkppl(model, columns; conditioned=(), frozen=saved)
        bind_data(plan, columns; frozen)
    end
    effects = population.needs_effects ? lower(BRM.rkppl_model(rk)) : nothing
    noise = population.needs_noise ? lower(BRM._rk_target_model(rk)) : nothing
    noise, effects
end

function _rk_population_binding(binder, population, shapes, sets)
    noise, effects = population.source === nothing ? (nothing, nothing) :
        _rk_population_laws(binder, population, sets)
    sized = NamedTuple{population.sites}(shapes)
    extents = NamedTuple{population.sites}(population.levels.extents)
    normals = map(filter(s -> !(s in population.student), population.fresh)) do site
        query = population.has_members ? prepare_generated(noise, (site,); keyed=true) :
            _rk_population_standard(site, sized[site])
        (; site, path=BRM._rk_draw_path(site), extent=extents[site], query)
    end
    student = map(filter(in(population.student), population.fresh)) do site
        (; site, path=BRM._rk_draw_path(site), query=prepare_generated(noise, (site,)))
    end
    partial = map(population.held) do block
        i = findfirst(==(first(population.locals[block])), population.sites)
        if first(population.locals[block]) in population.student
            (; block, i, site=nothing, query=prepare_generated(effects, (block,)))
        else
            site, query = _rk_population_row_query(binder, block, first(shapes[i]))
            (; block, i, site, query)
        end
    end
    layout = population.has_members && !isempty(normals) ? assign_layout(noise) : nothing
    (; normals, student, partial, layout)
end

# The keyed query takes packed coordinates. In the unobserved model even
# the scales and the correlation factor would be generated. Instead append
# the block's own row law to the fitted target, with a new row count. The
# fitted parameters keep their coordinates, including shared scale budgets.
function _rk_population_row_query(binder, block, n)
    rk = binder.rk
    program = _rk_program(rk)
    emitted = program.emitted
    call = only(rhs for (lhs, rhs) in BRM._rk_law_calls!(Tuple{Any,Expr}[], emitted.main)
        if lhs === block)
    definition = only(d for d in emitted.defs if BRM._rk_source_definition(d).name === first(call.args))
    parts = BRM._rk_definition_parts(definition)
    row = only(s for s in map(BRM._brm_undoc, parts.statements.args) if Meta.isexpr(s, :call, 3) &&
        first(s.args) === :.~ && Meta.isexpr(s.args[2], :call, 2) &&
        first(s.args[2].args) === :eachrow)
    # Resolve the component's arguments and sampled locals just as the
    # standard overlay does. Only the new declaration's name and rows differ.
    law = only(BRM._rk_law_call_overlay(block, call, parts, BRM._RKLawOverlay(Any[row])))
    taken = Set{Symbol}(keys(rk.model.spec.ports))
    site = BRM._rk_ast_fresh_name("brm_new_effects", taken)
    count = BRM._rk_ast_fresh_name("brm_new_count", taken)
    _, target, distribution = law.args
    _, _, margins = last(target.args).args
    extra = quote
        eachrow($site[1:$count, $margins]) .~ $distribution
    end
    frozen = _rk_frozen(rk)
    columns = BRM._rk_source_data_columns(rk.plan, program.inputs; frozen)
    columns[count] = n
    model = Base.merge(BRM._rk_target_model(rk), extra)
    plan = lower_rkppl(model, columns; conditioned=BRM._rk_conditioned_names(rk.plan), frozen,
        keep=rk.keep)
    bound = bind_data(plan, columns)
    BRM._rk_plan_coordinate_names(bound) == binder.levels.fit_names || throw(ArgumentError(
        "rk_new_population_effects: the retained row law for `$block` needs the fitted coordinates"))
    site, prepare_generated(bound, (site,); keyed=true, retained=(site,))
end

# The declaration of a new level depends on the number of levels and the
# fit's hyperparameters. Label matching is redone on each call, even when
# the row count is unchanged. Keep at most one prepared binding per binder.
function _rk_population_queries(binder, population, shapes, sets)
    isempty(population.fresh) && isempty(population.held) && return nothing
    lock(population.lock) do
        previous = population.cache[]
        if previous !== nothing && previous.shapes == shapes
            return previous.queries
        end
        queries = _rk_population_binding(binder, population, shapes, sets)
        population.cache[] = (; shapes, queries)
        queries
    end
end

function _rk_population_positions(fitted, requested)
    lookup = Dict(label => i for (i, label) in enumerate(BRM.CA.levels(fitted)))
    [get(lookup, label, missing) for label in BRM.CA.levels(requested)]
end

# The fitted level sets size the packed draw, even when a saved backend
# was opened directly on a smaller design. Ask the fitted graph for its
# parameters other than the locals to regenerate, and for each retained
# block on the effect scale.
function _rk_population_fit(binder, bound, info, held)
    rk = binder.rk
    # Student-t partial rows keep the original variance multiplier.
    keep = Tuple(last(info.locals[name]) for name in held if length(info.locals[name]) == 2)
    parameters = BRM._rk_layout_parameters(rk)
    paths = Tuple(Tuple(p.path) for p in parameters if begin
        site = Symbol(join(p.path, "."))
        !(site in info.sites) || site in keep
    end)
    names = map(path -> Symbol(join(path, ".")), paths)
    want = (names..., held...)
    read = isempty(want) ? nothing : ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, keys(bound)...), want, bound)
    (; read, want, paths, names)
end

function _rk_population_point(fit, u)
    fit.read === nothing && return (point=(;), values=(;))
    values = _rk_population_outputs(fit.want, fit.read(collect(u)))
    point = (;)
    for (name, path) in zip(fit.names, fit.paths)
        point = BRM._rk_with_path(point, path, values[name])
    end
    (; point, values)
end

function _rk_population_draws(binder, population, queries, U, positions, seed, sets)
    queries === nothing && return (;), (;)
    (; normals, student, partial, layout) = queries
    streams = _rk_population_streams(population, seed)
    words = _rk_draw_word.(positions)
    retained = map(partial) do draw
        block = draw.block
        input = binder.level_inputs[block]
        set = binder.levels.level_sets[block]
        rows = _rk_population_positions(binder.levels.values[set], sets[draw.i])
        key = _rk_population_key(seed, input.columns, Symbol(block, ".b"))
        row_keys = draw.site === nothing ? nothing :
            NamedTuple{(draw.site,)}(([_rk_draw_word(_rk_population_key(key, (i,), :row))
                for i in eachindex(rows)],))
        (; draw..., key, row_keys, rows, columns=collect(input.kept))
    end

    # Standard normals have no fitted parents. Only an unrelated likelihood
    # factor can leave coordinates in the unobserved binding.
    coords = Matrix{Float64}(undef, layout === nothing ? 0 : layout.total, length(positions))
    if isempty(student) && isempty(partial) && isempty(coords)
        other, blocks = (), ()
    else
        fit = BRM._rk_once!(population.fit) do
            bound = merge(BRM.rk_bound_data(binder.rk), binder.levels.values)
            _rk_population_fit(binder, bound, population, population.held)
        end
        other, blocks = _rk_population_conditional(fit, student, retained, layout, coords,
            U, positions, streams)
    end
    samples = map(normals) do draw
        keys = NamedTuple{(draw.site,)}((_rk_population_keys(streams[draw.site], draw.extent),))
        result = draw.query(coords, keys, words)
        haskey(result, draw.site) ? result[draw.site] : BRM._rk_at_path(result, draw.path)
    end
    noise = merge(NamedTuple{map(d -> d.site, normals)}(samples),
        NamedTuple{map(d -> d.site, student)}(other))
    noise, NamedTuple{population.held}(blocks)
end

function _rk_population_conditional(fit, student, retained, layout, coords, U, positions, streams)
    # A fitted draw can contain much larger arrays than the new effects.
    # Read it once, use it for all sites and keep only the new arrays.
    results = map(eachcol(U), positions, eachcol(coords)) do u, position, v
        (; point, values) = _rk_population_point(fit, u)
        isempty(v) || copyto!(v, unconstrain(layout, point))
        member_rng(site, i) = _rk_condition_rng(
            _rk_population_key(streams[site], (i,), :member), position)
        noise = map(student) do draw
            result = draw.query(point, _rk_condition_rng(streams[draw.site], position); member_rng)
            BRM._rk_at_path(result, draw.path)
        end
        effects = map(retained) do draw
            (; block, query, rows, columns, key) = draw
            p = get(point, block, (;))
            b = ReactiveKernelsPPL.RetainedRows(values[block], rows, columns; weights=get(p, :w, nothing))
            if draw.site !== nothing
                kept = NamedTuple{(draw.site,)}((b,))
                return query(collect(u), draw.row_keys, _rk_draw_word(position);
                    retained=kept)[draw.site]
            end
            supplied = BRM._rk_with_path(point, (block, :b), b)
            query(supplied, _rk_condition_rng(key, position))[block].b
        end
        (; noise, effects)
    end
    innovations = ntuple(i -> stack(r -> r.noise[i], results), length(student))
    blocks = ntuple(i -> stack(r -> r.effects[i], results), length(retained))
    innovations, blocks
end

# `condition_groups`: a conditioned grouping's new levels are drawn from their
# conditional given the design's readings (`rk_design_binder`). One graph node
# per reading reads, from the fitted program on the design, the reading's
# location with the conditioned effects (and those of a redrawn grouping drawn
# jointly with them) held at zero, its SD or shape, the rows' level positions
# and the fitted scales, and returns the levels' standardized draws in place of
# their prior draws. A draw is a pure function of its inputs: its generator is
# keyed by the seed, the grouping and the draw's absolute position.
function _rk_condition_graph(binder)
    spec = binder.rk.model.spec
    taken = Set{Symbol}(keys(spec.ports))
    fresh(stem) = BRM._rk_ast_fresh_name(stem, taken)
    position = fresh("brm_condition_position")
    keys_port = fresh("brm_condition_keys")
    body = Expr(:block)
    parents = Set{Symbol}()
    outputs = Pair{Symbol,Symbol}[]
    blocks = Pair{Symbol,Symbol}[]
    for (c, site) in enumerate(binder.conditions)
        aux = something(site.aux, 0.0)
        union!(parents, intersect(BRM._rk_source_symbols!(Set{Symbol}(), aux), keys(spec.ports)))
        union!(parents, (site.response, site.location, site.index, site.scale, site.block))
        push!(blocks, site.block => site.z)
        arguments = Any[:($keys_port[$c]), position, site.code, site.response, site.location,
            aux, site.index, site.scale, site.block]
        inner = fresh("brm_conditioned_" * string(site.z))
        if site.outer === nothing
            push!(body.args, Expr(:(=), inner,
                Expr(:call, GlobalRef(@__MODULE__, :_rk_condition_draw), arguments...)))
        else
            o = site.outer
            union!(parents, (o.index, o.scale, o.block))
            push!(blocks, o.block => o.z)
            joint = fresh("brm_conditioned_" * string(site.block, "_", o.block))
            outer = fresh("brm_conditioned_" * string(o.z))
            push!(body.args, Expr(:(=), joint,
                Expr(:call, GlobalRef(@__MODULE__, :_rk_condition_joint_draw), arguments...,
                    o.index, o.scale, o.block, QuoteNode((site.group, o.group)))))
            push!(body.args, Expr(:(=), inner, :($joint[1])), Expr(:(=), outer, :($joint[2])))
            push!(outputs, o.z => outer)
        end
        push!(outputs, site.z => inner)
    end
    arguments = Any[position, keys_port]
    for name in sort!(collect(parents); by=string)
        push!(arguments, Expr(:(::), name, ReactiveKernels.valtype(spec.ports[name])))
    end
    definition = Expr(:(=), Expr(:call, :brm_condition_levels, arguments...), body)
    kernel = KernelSpec(definition; mod=_RKPopulationScope,
        bindings=(; BRM._rk_retained_program(binder.rk).bindings...))
    (; spec=ReactiveKernels.compose(spec, kernel), position, keys_port,
        blocks=Tuple(first.(blocks)), block_sites=Tuple(last.(blocks)),
        sites=Tuple(first.(outputs)), outputs=Tuple(last.(outputs)),
        readers=Dict{Any,Any}(), lock=ReentrantLock())
end

_rk_condition_rng(key, position) = BRM.Random.Xoshiro(UInt128(key) << 64 | UInt128(position))
_rk_condition_scalar(x) = x isa AbstractArray ? only(x) : x

# Per row: a Normal reading's SD, a count's log shape (a Poisson has none).
function _rk_condition_aux(code, aux, n)
    code == 1 && return zeros(n)
    values = aux isa AbstractArray ? vec(aux) : fill(aux, n)
    length(values) == n || throw(DimensionMismatch(
        "condition_groups: $(length(values)) reading SDs or shapes for $n readings"))
    code == 3 ? log.(values) : values
end

# A conditioned block's standardized draws (levels × 1, as its prior's).
function _rk_condition_draw(key, position, code, y, location, aux, index, scale, block)
    rng = _rk_condition_rng(key, position)
    x = BRM._brm_conditional_levels(rng, code, y, location,
        _rk_condition_aux(code, aux, length(location)), index, _rk_condition_scalar(scale),
        size(block, 1))
    reshape(x, :, 1)
end

# Which level of the redrawn grouping holds each conditioned level: the one
# its rows read, which must be the same for all of them.
function _rk_condition_nesting(index, outer_index, groups, names)
    outer = zeros(Int, groups)
    for (i, j) in pairs(index)
        k = outer_index[i]
        outer[j] == 0 || outer[j] == k || throw(ArgumentError(
            "condition_groups: level $j of `$(names[1])` has readings in levels $(outer[j]) " *
            "and $k of the redrawn `$(names[2])`, which must nest it"))
        outer[j] = k
    end
    # A level without readings is drawn from its prior, whatever it lies in.
    replace!(outer, 0 => 1)
end

function _rk_condition_joint_draw(key, position, code, y, location, aux, index, scale, block,
        outer_index, outer_scale, outer_block, names)
    rng = _rk_condition_rng(key, position)
    groups = size(block, 1)
    ξ, x = BRM._brm_joint_conditional_levels(rng, code, y, location,
        _rk_condition_aux(code, aux, length(location)), index, _rk_condition_scalar(scale),
        groups, _rk_condition_nesting(index, outer_index, groups, names),
        _rk_condition_scalar(outer_scale), size(outer_block, 1))
    (reshape(x, :, 1), reshape(ξ, :, 1))
end

# The conditioned levels' standardized draws at the fitted draws `U`. The
# readings are the design's, so this binds it (`binder(design)`); the reader
# is prepared once per kind of design, with the inputs no design changes bound.
function _rk_condition_noise(binder, population, design, U, positions, seed, sized)
    graph = population.conditions
    for site in binder.conditions
        BRM._brm_df_has_column(design, site.response) || throw(ArgumentError(
            "rk_new_population_effects: `condition_groups` reads `$(site.response)`, " *
            "which the design does not supply"))
    end
    inputs = binder(design)
    names = Tuple(k for k in keys(inputs) if !haskey(binder.fitted, k))
    read = lock(graph.lock) do
        get!(graph.readers, names) do
            ReactiveKernels.vectorize(ReactiveKernels.prepare(graph.spec;
                have=(:unconstrained, graph.position, graph.keys_port, graph.blocks..., names...,
                    keys(binder.fitted)...),
                want=graph.outputs, bound=binder.fitted);
                batched=(:unconstrained, graph.position))
        end
    end
    # The location is read at a zero effect of the levels drawn here: a
    # block's effects have its standardized draws' shape (levels × 1).
    zero_effects = map(z -> zeros(sized[z]...), graph.block_sites)
    streams = map(site -> _rk_population_key(seed, (site.group,), Symbol(:condition_, site.z)),
        binder.conditions)
    _rk_population_outputs(graph.sites, read(U, UInt64.(positions), streams,
        zero_effects..., (inputs[k] for k in names)...))
end

# The fresh draws' shapes on a design (snag `rk-new-populatio-249be1bc`: binding
# every design the binder had not drawn for recently cost a downstream dose
# sweep 10-150 ms per call). A site's draws have one row per level of the level
# set that sizes its block, `1:length(levels(g))` in the block's component
# (`_rk_fit_coordinate_levels`), and the fit's extent along every other axis
# (terms, basis functions). The level sets are data-only definitions of the
# program over the design's grouping columns (`g_fit_levels =
# brm_fit_levels(g_fit)`, a multi-membership block's `vcat(g1, g2)`), which
# RKPPL retains in the built model's graph. Read the tables from the grouping
# columns alone, pooling flat mm(...) labels before any fitted type checks.
# Amounts, times and other covariates do not affect these sizes. Calling
# `binder(design)` checks the full design.
function _rk_member_population_levels(columns...)
    map(columns...) do member_columns...
        labels = BRM._brm_label_union(
            [Symbol(:column_, i) => c for (i, c) in enumerate(member_columns)];
            id=:member, prefix="rk_new_population_effects")
        # Categorical levels share their source pool. Adding a category to
        # an earlier design must not resize the cached member query.
        labels isa BRM.CA.CategoricalArray ? copy(labels) : labels
    end
end

function _rk_population_level_graph(binder, sets)
    spec = binder.rk.model.spec
    member_sets = Dict{Symbol,Tuple}()
    for (name, input) in pairs(binder.level_inputs)
        haskey(input, :member) || continue
        member_sets[binder.levels.level_sets[_rk_population_block(binder, name)]] = input.columns
    end
    isempty(member_sets) && return spec, sets
    # Grouped member smooths carry their fitted level tables as inputs. Emit
    # the same label-union recipe over their raw per-member grouping columns
    # for the population shape cut; no full design bind or basis evaluation.
    taken = Set{Symbol}(keys(spec.ports))
    aliases = Dict{Symbol,Symbol}()
    columns = Symbol[]
    body = Expr(:block)
    for (name, sources) in sort!(collect(member_sets); by=first)
        out = BRM._rk_ast_fresh_name(string("brm_new_", name), taken)
        aliases[name] = out
        union!(columns, sources)
        push!(body.args, Expr(:(=), out,
            Expr(:call, GlobalRef(@__MODULE__, :_rk_member_population_levels), sources...)))
    end
    arguments = [Expr(:(::), column, ReactiveKernels.valtype(spec.ports[column]))
        for column in columns]
    definition = Expr(:(=), Expr(:call, :brm_member_levels, arguments...), body)
    kernel = KernelSpec(definition; mod=_RKPopulationScope)
    ReactiveKernels.compose(spec, kernel), map(name -> get(aliases, name, name), sets)
end

function _rk_population_levels(binder, info)
    (; sites, memberships) = info
    rk = binder.rk
    ports = rk.model.spec.ports
    levels = binder.levels
    sets = Tuple(levels.level_sets[_rk_population_block(binder, site)] for site in sites)
    spec, sets = _rk_population_level_graph(binder, sets)
    # A flat mm(...) level table is vcat of the raw label columns. Read
    # these columns directly. A slot can be all missing on either side of
    # replay, so the fitted input type need not accept the new labels.
    names = Tuple(unique(sets))
    want = Tuple(name for name in names if !haskey(memberships, name))
    # A fixed input keeps the fit's value; any other is a column of the design,
    # or the column a fit-role copy twins. The binder already records which
    # grouping columns size these blocks; RK selects their definitions.
    twins = BRM._rk_plan_fit_inputs(rk.plan)
    groups = Set(column for (site, input) in pairs(binder.level_inputs)
        if !haskey(memberships, levels.level_sets[_rk_population_block(binder, site)])
        for column in input.columns if !haskey(input, :kept) || column in binder.resample_groups)
    # Saved fits omit frozen fit-role columns from their source data. This
    # cut needs those inputs again to compute the new design's level sets.
    inputs = union(keys(BRM._rk_source_data_columns(rk, BRM._rk_retained_program(rk))), keys(twins))
    # The binder also holds the fit's level sets for interpreting fitted
    # coordinates. This cut must compute the requested sets from the design.
    fixed = Tuple(name for name in keys(binder.fitted) if haskey(ports, name) && !(name in names))
    bound = NamedTuple{fixed}(map(name -> binder.fitted[name], fixed))
    have = Tuple(sort!([name for name in inputs
        if haskey(ports, name) && get(twins, name, name) in groups && !haskey(bound, name)]; by=string))
    columns = map(name -> get(twins, name, name), have)
    read = isempty(want) ? nothing :
        ReactiveKernels.prepare(spec; have=(have..., fixed...), want, bound)
    # A site's extents beyond its rows are those of the backend's own layout,
    # which no level set changes. (Its rows are its own binding's levels: a
    # data-free backend of a design that resampled them has that design's.)
    layout = Dict(Symbol(join(p.path, ".")) => p
        for p in parameter_metadata(assign_layout(BRM.rk_bound_plan(rk))))
    extents = map(sites) do site
        haskey(layout, site) || throw(ArgumentError(
            "rk_new_population_effects: `$site` is absent from the fitted layout"))
        p = layout[site]
        p.element_shapes === nothing ? Base.tail(p.shape) : Base.tail.(p.element_shapes)
    end
    pooled = Tuple(name for name in names if haskey(memberships, name))
    order = (want..., pooled...)
    positions = map(set -> findfirst(==(set), order), sets)
    (; read, columns, members=map(name -> memberships[name], pooled), extents, positions)
end

# A block's rows: the levels of its level set, as its component's
# `1:length(levels(g))` counts them (RKPPL reads `DataAPI.levels`).
_rk_population_rows(set) = length(BRM.CA.levels(set))
_rk_population_shape(set, extent::Tuple) = (_rk_population_rows(set), extent...)
_rk_population_shape(sets, extents::AbstractVector) = map(_rk_population_shape, sets, extents)

_rk_empty_population(shape::Tuple) = Array{Float64}(undef, shape..., 0)
function _rk_empty_population(shapes::AbstractVector)
    # RK batches member arrays on the outer member × position axes. Inner
    # ranks are fixed by the declaration; their sizes may differ or be zero.
    cell_type = isempty(shapes) ? Array{Float64} : Array{Float64,length(first(shapes))}
    Matrix{cell_type}(undef, length(shapes), 0)
end

Base.@nospecializeinfer function _rk_population_columns(binder, @nospecialize(design), columns)
    # A loop, not a closure over `design`, whose type spells the model's columns.
    values = Vector{Any}(undef, length(columns))
    for (i, column) in enumerate(columns)
        BRM._brm_df_has_column(design, column) || throw(ArgumentError(
            "rk_new_population_effects: the design has no column `$column`, whose levels " *
            "the new levels of $(join(binder.resample_groups, ", ")) take"))
        values[i] = BRM._brm_df_column(design, column)
    end
    values
end

Base.@nospecializeinfer function _rk_population_shapes(binder, population, @nospecialize(design))
    (; read, columns, members, extents, positions) = population.levels
    values = _rk_population_columns(binder, design, columns)
    sets = read === nothing ? () : read(values...)
    sets = sets isa Tuple ? sets : (sets,)
    for labels in members
        sets = (sets..., vcat(_rk_population_columns(binder, design, labels)...))
    end
    map((p, extent) -> _rk_population_shape(sets[p], extent), positions, extents),
        map(p -> sets[p], positions)
end

function BRM.rk_new_population_effects(binder::BRM.RKDesignBinder, design,
        U::AbstractMatrix; seed::Integer, draw_positions=axes(U, 2))
    levels = binder.levels
    population = nothing
    if !isempty(levels.uncovered)
        plan = BRM._rk_design_plan(binder, design)
        BRM._rk_check_fit_coordinates(levels, plan; prefix="rk_new_population_effects")
        throw(ArgumentError(
            "rk_new_population_effects: no new-level reader inputs for $(join(levels.uncovered, ", "))"))
    elseif !isempty(binder.level_inputs)
        population = BRM._rk_once!(_rk_population, binder, binder.population)
        # Project record fields once, in fitted member order, for both the
        # level calculation and the generated query.
        data = BRM._brm_collection_replay_data(BRM.brm_source(binder.rk), design)
        shapes, sets = _rk_population_shapes(binder, population, data)
    end
    positions = collect(draw_positions)
    positions isa AbstractVector || throw(ArgumentError("draw positions must form a vector"))
    length(positions) == size(U, 2) || throw(DimensionMismatch(
        "pass one draw position for each of the $(size(U, 2)) draw columns"))
    all(d -> d isa Integer && 0 < d <= typemax(UInt64), positions) ||
        throw(ArgumentError("draw positions must be positive integers representable as UInt64"))
    population === nothing && return (;)
    size(U, 1) == length(levels.fit_names) || throw(DimensionMismatch(
        "expected $(length(levels.fit_names)) fitted coordinates, got $(size(U, 1))"))

    names = keys(binder.level_inputs)
    if isempty(positions)
        sized = NamedTuple{population.sites}(shapes)
        return NamedTuple{names}(map(names) do name
            site = name in population.groups ? first(population.locals[name]) : name
            _rk_empty_population(sized[site])
        end)
    end
    queries = _rk_population_queries(binder, population, shapes, sets)
    noise, retained = _rk_population_draws(binder, population, queries, U, positions, seed, sets)
    population.conditions === nothing || (noise = merge(noise, _rk_condition_noise(binder,
        population, design, U, positions, seed, NamedTuple{population.sites}(shapes))))
    effects = population.reader === nothing ? (;) : _rk_population_outputs(population.scaled,
        population.reader(U, (noise[s] for s in population.innovations)...))
    outputs = merge(noise, effects, retained)
    NamedTuple{names}(map(name -> outputs[name], names))
end
