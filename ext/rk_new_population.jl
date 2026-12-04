# Sample the level-local declarations of the emitted model, then provide them
# as HAVE to its own group-effect calculation. Thus known and inferred scales,
# correlations and the Student-t row scaling follow exactly the fitted graph.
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
    member_args = Dict{Symbol,Tuple}()
    if !isempty(groups)
        records = Any[]
        for r in BRM._rk_coordinate_records(binder.rk; adaptive=true)
            if r.kind === :cell_component
                append!(records, (BRM._brm_rk_scoped_record((r.declaration,), m) for m in r.members))
            else
                push!(records, r)
            end
        end
        for r in records
            r.kind in (:ranef, :mm_ranef, :r2d2_ranef) || continue
            block = _rk_population_block(binder, r.z)
            block in groups || continue
            locals[block] = haskey(r, :mixing) ? (r.z, r.mixing) : (r.z,)
            haskey(r, :mixing_shape) &&
                (member_args[r.mixing] = (r.mixing_shape, r.mixing_shape))
        end
    end
    declarations = Tuple(site => input.columns for (name, input) in pairs(inputs)
        for site in get(locals, name, (name,)))
    sites, columns = map(first, declarations), map(last, declarations)
    (; groups, sites, columns, locals, member_args)
end

# A fresh local generator makes the kernel a pure function of its inputs.
# SHA supplies a stable namespace across processes. Keep the absolute position
# in a separate word so a chunk or a different scheduling order is immaterial.
function _rk_population_key(seed, columns, site)
    digest = BRM.sha256(join((seed, columns..., site), '\0'))
    foldl((key, byte) -> (key << 8) | byte, @view(digest[1:8]); init=UInt64(0))
end

function _rk_level_sample(key, position, shape, law, a, b)
    rng = BRM.Random.Xoshiro(UInt128(key) << 64 | UInt128(position))
    rand(rng, law(a, b), shape)
end

function _rk_level_sample(key, position, shapes::AbstractVector, law, a, b)
    # Each member gets its own stream, so changing another member's level
    # count cannot advance this member's generator.
    map(eachindex(shapes)) do i
        member_key = _rk_population_key(key, (i,), :member)
        _rk_level_sample(member_key, position, shapes[i], law,
            a isa AbstractVector ? a[i] : a, b isa AbstractVector ? b[i] : b)
    end
end

# The RHSs of the lowered array priors already carry the fitted scalar/data
# names (and the emitted expressions for their arguments, e.g. nu / 2).
# Author one RK fragment with distinct outputs so the fit's old z or w can
# never be selected as the recipe for a fresh draw.
function _rk_population_graph(binder)
    rk = binder.rk
    (; groups, sites, columns, locals, member_args) = _rk_population_sites(binder)
    plan = BRM.rk_bound_plan(rk)
    # RKPPL records the authored per-cell site beside its packed declaration.
    # Read that mapping rather than infer a private name from a spelling.
    cell_sites = Dict(internal => site for (internal, (site, _)) in plan.cell_latents)
    priors = Dict(get(cell_sites, p.name, p.name) => p for declarations in
        (plan.array_parameters, plan.plate_parameters, plan.vector_parameters)
        for p in declarations if get(cell_sites, p.name, p.name) in sites)
    spec = rk.model.spec
    taken = Set{Symbol}(keys(spec.ports))
    fresh(stem) = BRM._rk_ast_fresh_name(stem, taken)
    position = fresh("brm_draw_position")
    keys_port = fresh("brm_stream_keys")
    shapes_port = fresh("brm_level_shapes")
    sets_port = fresh("brm_new_level_sets")
    fresh_sites = Tuple(fresh("brm_new_" * string(site)) for site in sites)
    parents = Set{Symbol}()
    body = Expr(:block)
    conditionals = map(_rk_population_conditionals(binder)) do info
        positions = fresh("brm_retained_positions")
        index = findfirst(==(first(locals[info.block])), sites)
        push!(parents, info.level_set)
        push!(body.args, Expr(:(=), positions,
            Expr(:call, GlobalRef(@__MODULE__, :_rk_population_positions),
                info.level_set, :($sets_port[$index]))))
        (; info..., positions)
    end
    for (i, (site, out)) in enumerate(zip(sites, fresh_sites))
        prior = priors[site]
        law = if prior.family === :normal
            GlobalRef(BRM, :Normal)
        elseif prior.family === :inverse_gamma
            GlobalRef(BRM, :InverseGamma)
        else
            throw(ArgumentError("unsupported new-level law $(prior.family) for `$site`"))
        end
        args = get(member_args, site, Tuple(values(prior.args)))
        for arg in args
            union!(parents, intersect(BRM._rk_source_symbols!(Set{Symbol}(), arg), keys(spec.ports)))
        end
        call = Expr(:call, GlobalRef(@__MODULE__, :_rk_level_sample),
            :($keys_port[$i]), position, :($shapes_port[$i]), law, args...)
        conditional = findfirst(c -> c.mixing === site, conditionals)
        if conditional !== nothing
            push!(parents, site)
            call = Expr(:call, GlobalRef(@__MODULE__, :_rk_population_keep_mixing),
                call, site, conditionals[conditional].positions)
        end
        push!(body.args, Expr(:(=), out, call))
    end
    arguments = Any[position, keys_port, shapes_port, sets_port]
    for name in sort!(collect(parents); by=string)
        push!(arguments, Expr(:(::), name, ReactiveKernels.valtype(spec.ports[name])))
    end
    definition = Expr(:(=), Expr(:call, :brm_new_levels, arguments...), body)
    mod = _rk_new_module()
    for (name, value) in BRM._rk_retained_program(rk).bindings
        Core.eval(mod, Expr(:const, Expr(:(=), name, QuoteNode(value))))
    end
    noise = Core.eval(mod, Expr(:macrocall, GlobalRef(ReactiveKernels, Symbol("@kernel")),
        LineNumberNode(0), definition))
    (; spec=ReactiveKernels.compose(spec, noise), groups, sites, columns, locals,
        position, keys_port, shapes_port, sets_port, fresh_sites, conditionals)
end

# RK's single-output reader may return its array directly.
_rk_population_outputs(names, x) = NamedTuple{names}(x isa Tuple ? x : (x,))

# What every draw of a binder shares, built once (snag `rk-new-populatio-8838a472`:
# binding the design and preparing both cuts again on each call cost a
# downstream simulator 0.1-0.34 s per call, whatever its number of draws, on
# its larger programs). A new population depends on a design
# only through its levels of the resampled groupings, which size the fresh
# draws. Every other value the two cuts read is one no design changes: the
# fitted level sets, and the data a level's law reads (a prior's scalar, a
# known scale), which a design may only repeat (`rk_design_binder`). So both
# cuts bind the fit's own inputs, and the sampling cut takes the seed's streams
# and the fresh draws' shapes as inputs. A third cut computes those level sets
# from a design (`_rk_population_levels`).
function _rk_population(binder)
    graph = _rk_population_graph(binder)
    bound = merge(BRM.rk_bound_data(binder.rk), binder.levels.values)
    sampling = ReactiveKernels.prepare(graph.spec;
        have=(:unconstrained, graph.position, graph.keys_port, graph.shapes_port,
            graph.sets_port, keys(bound)...),
        want=graph.fresh_sites, bound)
    draw = ReactiveKernels.vectorize(sampling; batched=(:unconstrained, graph.position))
    innovations = Tuple(s for group in graph.groups for s in graph.locals[group])
    read = isempty(graph.groups) ? nothing : ReactiveKernels.vectorize(
        ReactiveKernels.prepare(binder.rk.model.spec;
            have=(:unconstrained, innovations..., keys(bound)...), want=graph.groups, bound);
        batched=(:unconstrained, innovations...))
    (; graph..., innovations, draw, read, levels=_rk_population_levels(binder, graph.sites),
        correction=_rk_population_correction(graph, bound),
        conditions=isempty(binder.conditions) ? nothing : _rk_condition_graph(binder))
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
    mod = _rk_new_module()
    for (name, value) in BRM._rk_retained_program(binder.rk).bindings
        Core.eval(mod, Expr(:const, Expr(:(=), name, QuoteNode(value))))
    end
    kernel = Core.eval(mod, Expr(:macrocall, GlobalRef(ReactiveKernels, Symbol("@kernel")),
        LineNumberNode(0), definition))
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
    _rk_population_outputs(graph.sites, Base.invokelatest(read, U, UInt64.(positions), streams,
        zero_effects..., (inputs[k] for k in names)...))
end

# A partially selected joined block retains the other margins at fitted
# labels. Both its Student-t mixing and conditional correction are graph
# nodes, so the fitted values and the data-only label lookup stay in RK.
function _rk_population_conditionals(binder)
    records = BRM._rk_coordinate_records(binder.rk)
    result = NamedTuple[]
    for (block, input) in pairs(binder.level_inputs)
        haskey(input, :kept) || continue
        record = only(r for r in records if r.kind === :ranef && BRM._rk_record_root(r.z) === block)
        mixing = get(record, :mixing, nothing)
        push!(result, (; block, kept=collect(input.kept), record, mixing,
            level_set=binder.levels.level_sets[block]))
    end
    result
end

function _rk_population_positions(fitted, requested)
    lookup = Dict(label => i for (i, label) in enumerate(BRM.CA.levels(fitted)))
    [get(lookup, label, 0) for label in BRM.CA.levels(requested)]
end

function _rk_population_keep_mixing(fresh, fitted, positions)
    result = copy(fresh)
    for (row, old) in enumerate(positions)
        old == 0 || (result[row] = fitted[old])
    end
    result
end

function _rk_population_condition(fresh, fitted, tau, correlation, kept, positions)
    result = copy(fresh)
    redraw = setdiff(axes(fresh, 2), kept)
    covariance = tau .* correlation .* transpose(tau)
    regression = covariance[redraw, kept] / covariance[kept, kept]
    for (row, old) in enumerate(positions)
        old == 0 && continue
        # The residual of an unconditional draw has the conditional
        # covariance. Shift it to the mean given the retained margins.
        result[row, redraw] .+= regression * (fitted[old, kept] - fresh[row, kept])
        result[row, kept] .= fitted[old, kept]
    end
    result
end

function _rk_population_correction(graph, bound)
    isempty(graph.conditionals) && return nothing
    spec = graph.spec
    taken = Set{Symbol}(keys(spec.ports))
    fresh(stem) = BRM._rk_ast_fresh_name(stem, taken)
    names = Tuple(c.block for c in graph.conditionals)
    inputs = map(name -> fresh("brm_fresh_" * string(name)), names)
    outputs = map(name -> fresh("brm_conditioned_" * string(name)), names)
    parents = Set{Symbol}()
    body = Expr(:block)
    for (info, input, output) in zip(graph.conditionals, inputs, outputs)
        record = info.record
        union!(parents, (info.block, info.positions, record.scale))
        correlation = if record.L === nothing
            QuoteNode(record.known_cor)
        else
            push!(parents, record.L)
            :($(record.L) * transpose($(record.L)))
        end
        push!(body.args, Expr(:(=), output,
            Expr(:call, GlobalRef(@__MODULE__, :_rk_population_condition),
                input, info.block, record.scale, correlation,
                QuoteNode(info.kept), info.positions)))
    end
    arguments = Any[Expr(:(::), input, ReactiveKernels.valtype(spec.ports[name]))
        for (input, name) in zip(inputs, names)]
    append!(arguments, [Expr(:(::), name, ReactiveKernels.valtype(spec.ports[name]))
        for name in sort!(collect(parents); by=string)])
    definition = Expr(:(=), Expr(:call, :brm_conditional_levels, arguments...), body)
    kernel = Core.eval(_rk_new_module(), Expr(:macrocall,
        GlobalRef(ReactiveKernels, Symbol("@kernel")), LineNumberNode(0), definition))
    read = ReactiveKernels.vectorize(ReactiveKernels.prepare(
        ReactiveKernels.compose(spec, kernel);
        have=(:unconstrained, inputs..., graph.sets_port, keys(bound)...), want=outputs, bound);
        batched=(:unconstrained, inputs...))
    (; names, read)
end

# The fresh draws' shapes on a design (snag `rk-new-populatio-249be1bc`: binding
# every design the binder had not drawn for recently cost a downstream dose
# sweep 10-150 ms per call). A site's draws have one row per level of the level
# set that sizes its block, `1:length(levels(g))` in the block's component
# (`_rk_fit_coordinate_levels`), and the fit's extent along every other axis
# (terms, basis functions). The level sets are data-only definitions of the
# program over the design's grouping columns (`g_fit_levels =
# brm_fit_levels(g_fit)`, a multi-membership block's `vcat(g1, g2)`), which
# RKPPL retains in the built model's graph. A cut of that graph computes them
# from those columns alone: no other value of a design reaches the draw, and
# a design's amounts, times or covariates cost nothing. That cut
# does not check the design; `binder(design)` does.
function _rk_member_population_levels(columns...)
    map(columns...) do member_columns...
        BRM._brm_label_union([Symbol(:column_, i) => c for (i, c) in enumerate(member_columns)];
            id=:member, prefix="rk_new_population_effects")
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
    mod = _rk_new_module()
    kernel = Core.eval(mod, Expr(:macrocall, GlobalRef(ReactiveKernels, Symbol("@kernel")),
        LineNumberNode(0), definition))
    ReactiveKernels.compose(spec, kernel), map(name -> get(aliases, name, name), sets)
end

function _rk_population_levels(binder, sites)
    rk = binder.rk
    ports = rk.model.spec.ports
    levels = binder.levels
    sets = Tuple(levels.level_sets[_rk_population_block(binder, site)] for site in sites)
    spec, sets = _rk_population_level_graph(binder, sets)
    names = Tuple(unique(sets))
    # A fixed input keeps the fit's value; any other is a column of the design,
    # or the column a fit-role copy twins. The binder already records which
    # grouping columns size these blocks; RK selects their definitions.
    twins = BRM._rk_plan_fit_inputs(rk.plan)
    groups = Set(column for input in values(binder.level_inputs) for column in input.columns)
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
    read = ReactiveKernels.prepare(spec; have=(have..., fixed...), want=names, bound)
    # A site's extents beyond its rows are those of the backend's own layout,
    # which no level set changes. (Its rows are its own binding's levels: a
    # data-free backend of a design that resampled them has that design's.)
    layout = Dict(Symbol(join(p.path, ".")) => p
        for p in parameter_metadata(assign_layout(BRM.rk_bound_plan(rk))))
    extents = map(sites) do site
        p = layout[site]
        p.element_shapes === nothing ? Base.tail(p.shape) : Base.tail.(p.element_shapes)
    end
    positions = map(set -> findfirst(==(set), names), sets)
    (; read, columns, extents, positions, names)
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

Base.@nospecializeinfer function _rk_population_shapes(binder, population, @nospecialize(design))
    (; read, columns, extents, positions) = population.levels
    # A loop, not a closure over `design`, whose type spells the model's columns.
    design = BRM._brm_collection_replay_data(BRM.brm_source(binder.rk), design)
    values = Vector{Any}(undef, length(columns))
    for (i, column) in enumerate(columns)
        BRM._brm_df_has_column(design, column) || throw(ArgumentError(
            "rk_new_population_effects: the design has no column `$column`, whose levels " *
            "the new levels of $(join(binder.resample_groups, ", ")) take"))
        values[i] = BRM._brm_df_column(design, column)
    end
    sets = Base.invokelatest(read, values...)
    sets = sets isa Tuple ? sets : (sets,)
    map((p, extent) -> _rk_population_shape(sets[p], extent), positions, extents),
        map(p -> sets[p], positions)
end

function BRM.rk_new_population_effects(binder::BRM.RKDesignBinder, design,
        U::AbstractMatrix; seed::Integer, draw_positions=axes(U, 2))
    levels = binder.levels
    population = nothing
    if isempty(binder.level_inputs) || !isempty(levels.uncovered)
        plan = BRM._rk_design_plan(binder, design)
        BRM._rk_check_fit_coordinates(levels, plan; prefix="rk_new_population_effects")
        isempty(levels.uncovered) || throw(ArgumentError(
            "rk_new_population_effects: no new-level reader inputs for $(join(levels.uncovered, ", "))"))
    else
        population = BRM._rk_once!(_rk_population, binder, binder.population)
        shapes, sets = _rk_population_shapes(binder, population, design)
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
    streams = map((cols, site) -> _rk_population_key(seed, cols, site),
        population.columns, population.sites)
    noise = _rk_population_outputs(population.sites,
        Base.invokelatest(population.draw, U, UInt64.(positions), streams, shapes, sets))
    population.conditions === nothing || (noise = merge(noise, _rk_condition_noise(binder,
        population, design, U, positions, seed, NamedTuple{population.sites}(shapes))))
    effects = population.read === nothing ? (;) : _rk_population_outputs(population.groups,
        Base.invokelatest(population.read, U, (noise[s] for s in population.innovations)...))
    if population.correction !== nothing
        correction = population.correction
        corrected = _rk_population_outputs(correction.names,
            Base.invokelatest(correction.read, U,
                (effects[name] for name in correction.names)..., sets))
        effects = merge(effects, corrected)
    end
    NamedTuple{names}(map(n -> haskey(effects, n) ? effects[n] : noise[n], names))
end
