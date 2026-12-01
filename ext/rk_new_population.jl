# Sample the level-local declarations of the emitted model, then provide them
# as HAVE to its own group-effect calculation. Thus known and inferred scales,
# correlations and the Student-t row scaling follow exactly the fitted graph.
function _rk_population_sites(binder)
    inputs = binder.level_inputs
    groups = Tuple(name for (name, input) in pairs(inputs) if input.kind === :group_effects)
    locals = Dict{Symbol,Tuple}()
    if !isempty(groups)
        for r in BRM._rk_coordinate_records(binder.rk; adaptive=true)
            r.kind in (:ranef, :mm_ranef, :r2d2_ranef) || continue
            block = BRM._rk_record_root(r.z)
            block in groups || continue
            locals[block] = haskey(r, :mixing) ? (r.z, r.mixing) : (r.z,)
        end
    end
    declarations = Tuple(site => input.columns for (name, input) in pairs(inputs)
        for site in get(locals, name, (name,)))
    sites, columns = map(first, declarations), map(last, declarations)
    (; groups, sites, columns, locals)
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

# The RHSs of the lowered array priors already carry the fitted scalar/data
# names (and the emitted expressions for their arguments, e.g. nu / 2).
# Author one RK fragment with distinct outputs so the fit's old z or w can
# never be selected as the recipe for a fresh draw.
function _rk_population_graph(binder)
    rk = binder.rk
    (; groups, sites, columns, locals) = _rk_population_sites(binder)
    plan = BRM.rk_bound_plan(rk)
    priors = Dict(p.name => p for declarations in
        (plan.array_parameters, plan.plate_parameters, plan.vector_parameters)
        for p in declarations if p.name in sites)
    spec = rk.model.spec
    taken = Set{Symbol}(keys(spec.ports))
    fresh(stem) = BRM._rk_ast_fresh_name(stem, taken)
    position = fresh("brm_draw_position")
    keys_port = fresh("brm_stream_keys")
    shapes_port = fresh("brm_level_shapes")
    fresh_sites = Tuple(fresh("brm_new_" * string(site)) for site in sites)
    parents = Set{Symbol}()
    body = Expr(:block)
    for (i, (site, out)) in enumerate(zip(sites, fresh_sites))
        prior = priors[site]
        law = if prior.family === :normal
            GlobalRef(BRM, :Normal)
        elseif prior.family === :inverse_gamma
            GlobalRef(BRM, :InverseGamma)
        else
            throw(ArgumentError("unsupported new-level law $(prior.family) for `$site`"))
        end
        args = values(prior.args)
        for arg in args
            union!(parents, intersect(BRM._rk_source_symbols!(Set{Symbol}(), arg), keys(spec.ports)))
        end
        call = Expr(:call, GlobalRef(@__MODULE__, :_rk_level_sample),
            :($keys_port[$i]), position, :($shapes_port[$i]), law, args...)
        push!(body.args, Expr(:(=), out, call))
    end
    arguments = Any[position, keys_port, shapes_port]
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
        position, keys_port, shapes_port, fresh_sites)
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
        have=(:unconstrained, graph.position, graph.keys_port, graph.shapes_port, keys(bound)...),
        want=graph.fresh_sites, bound)
    draw = ReactiveKernels.vectorize(sampling; batched=(:unconstrained, graph.position))
    innovations = Tuple(s for group in graph.groups for s in graph.locals[group])
    read = isempty(graph.groups) ? nothing : ReactiveKernels.vectorize(
        ReactiveKernels.prepare(binder.rk.model.spec;
            have=(:unconstrained, innovations..., keys(bound)...), want=graph.groups, bound);
        batched=(:unconstrained, innovations...))
    (; graph..., innovations, draw, read, levels=_rk_population_levels(binder, graph.sites))
end

# The fresh draws' shapes on a design (snag `rk-new-populatio-249be1bc`: binding
# every design the binder had not drawn for recently cost a downstream dose
# sweep 10-150 ms per call). A site's draws have one row per level of the level
# set that sizes its block, `1:length(levels(g))` in the block's component
# (`_rk_fit_coordinate_levels`), and the fit's extent along every other axis
# (terms, basis functions). The level sets are data-only definitions of the
# program over the design's grouping columns (`g_fit_levels =
# brm_fit_levels(g_fit)`, a multi-membership block's `vcat(g1, g2)`), which
# RKPPL evaluates when it binds a design. A kernel of exactly those definitions
# computes them from those columns alone: no other value of a design reaches the
# draw, and a design's amounts, times or covariates cost nothing. That kernel
# does not check the design; `binder(design)` does.
function _rk_population_levels(binder, sites)
    rk = binder.rk
    ports = rk.model.spec.ports
    levels = binder.levels
    sets = Tuple(levels.level_sets[BRM._rk_record_root(site)] for site in sites)
    names = Tuple(unique(sets))
    statements = Pair{Symbol,Any}[]
    for s in BRM._rk_retained_program(rk).main.args
        s = BRM._brm_undoc(s)
        Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol && push!(statements, s.args[1] => s.args[2])
    end
    definitions = Dict{Symbol,Any}(statements)
    # The definitions the level sets read, and the inputs they read.
    inputs, needed, pending = Set{Symbol}(), Set{Symbol}(), collect(Symbol, names)
    while !isempty(pending)
        name = pop!(pending)
        (name in needed || name in inputs) && continue
        if haskey(definitions, name)
            push!(needed, name)
            append!(pending, BRM._rk_source_symbols!(Set{Symbol}(), definitions[name]))
        elseif haskey(ports, name)
            push!(inputs, name)
        end
    end
    # A fixed input keeps the fit's value; any other is a column of the design,
    # the column a fit-role copy twins (`_rk_design_column_of`).
    fixed = Tuple(sort!([name for name in inputs if haskey(binder.fitted, name)]; by=string))
    bound = NamedTuple{fixed}(map(name -> binder.fitted[name], fixed))
    have = Tuple(sort!([name for name in inputs if !haskey(bound, name)]; by=string))
    twins = BRM._rk_plan_fit_inputs(rk.plan)
    columns = map(name -> get(twins, name, name), have)
    # The definitions in program order, each name they call or read resolved in
    # the program's module as RKPPL resolves it there; authored in a module of
    # its own, so the program's stays as it was.
    program = _rk_program(rk).mod
    locals = union(needed, inputs)
    body = Expr(:block, (Expr(:(=), name, _rk_population_resolve(rhs, program, locals))
        for (name, rhs) in statements if name in needed)...)
    definition = Expr(:(=), Expr(:call, :brm_population_level_sets, have..., fixed...), body)
    kernel = Core.eval(_rk_new_module(), Expr(:macrocall,
        GlobalRef(ReactiveKernels, Symbol("@kernel")), LineNumberNode(0), definition))
    read = ReactiveKernels.prepare(kernel; have=(have..., fixed...), want=names, bound)
    # A site's extents beyond its rows are those of the backend's own layout,
    # which no level set changes. (Its rows are its own binding's levels: a
    # data-free backend of a design that resampled them has that design's.)
    layout = Dict(Symbol(join(p.path, ".")) => p.shape
        for p in parameter_metadata(assign_layout(BRM.rk_bound_plan(rk))))
    extents = map(site -> Base.tail(layout[site]), sites)
    positions = map(set -> findfirst(==(set), names), sets)
    (; read, columns, extents, positions)
end

# A name a definition reads, other than one of `locals`, as its binding in the
# program's module. A keyword's name stays a name.
function _rk_population_resolve(x, mod, locals)
    x isa Symbol && return x in locals || !isdefined(mod, x) ? x : GlobalRef(mod, x)
    x isa Expr || return x
    x.head === :kw && return Expr(:kw, x.args[1], _rk_population_resolve(x.args[2], mod, locals))
    Expr(x.head, (_rk_population_resolve(a, mod, locals) for a in x.args)...)
end

# A block's rows: the levels of its level set, as its component's
# `1:length(levels(g))` counts them (RKPPL reads `DataAPI.levels`).
_rk_population_rows(set) = length(BRM.CA.levels(set))

Base.@nospecializeinfer function _rk_population_shapes(binder, population, @nospecialize(design))
    (; read, columns, extents, positions) = population.levels
    # A loop, not a closure over `design`, whose type spells the model's columns.
    values = Vector{Any}(undef, length(columns))
    for (i, column) in enumerate(columns)
        BRM._brm_df_has_column(design, column) || throw(ArgumentError(
            "rk_new_population_effects: the design has no column `$column`, whose levels " *
            "the new levels of $(join(binder.resample_groups, ", ")) take"))
        values[i] = BRM._brm_df_column(design, column)
    end
    sets = Base.invokelatest(read, values...)
    sets = sets isa Tuple ? sets : (sets,)
    map((p, extent) -> (_rk_population_rows(sets[p]), extent...), positions, extents)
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
        shapes = _rk_population_shapes(binder, population, design)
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
            Array{Float64}(undef, sized[site]..., 0)
        end)
    end
    streams = map((cols, site) -> _rk_population_key(seed, cols, site),
        population.columns, population.sites)
    noise = _rk_population_outputs(population.sites,
        Base.invokelatest(population.draw, U, UInt64.(positions), streams, shapes))
    effects = population.read === nothing ? (;) : _rk_population_outputs(population.groups,
        Base.invokelatest(population.read, U, (noise[s] for s in population.innovations)...))
    NamedTuple{names}(map(n -> haskey(effects, n) ? effects[n] : noise[n], names))
end
