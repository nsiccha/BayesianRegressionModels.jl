function BRM._rk_ranked_replay(backend, ranks)
    program = _rk_program(backend)
    bound = _rk_bind_program(program, backend.plan; frozen=_rk_frozen(backend),
        response_cell_ranks=ranks, keep=backend.keep)
    model = build_kernel(bound; cache=program.builds)
    coordinate_names(model.layout) == BRM._rk_bound_coordinate_names(backend) ||
        throw(DimensionMismatch("rk_generated_replay: the declared response cell ranks change the parameter coordinates"))
    BRM.RKBRMI(parent(backend), backend.plan, model; program=backend.program,
        bound=BRM._RKOnce(bound), source=BRM.brm_source(backend), fitted=backend.fitted,
        draw_binding=backend.prepared.draw_binding, generated_design=backend.generated_design,
        replay_rows=backend.replay_rows, keep=backend.keep)
end

# The binding of `backend` whose graph holds the generated parameters `names` as
# coordinates with their priors. The plan and the program stay the backend's.
_rk_kept_binding(backend, names) = _rk_bind_program(_rk_program(backend), backend.plan;
    frozen=_rk_frozen(backend), graph_plan=backend.model_plan, keep=Tuple(names))
function _rk_kept_backend(backend, names)
    isempty(names) && return backend
    bound = _rk_kept_binding(backend, names)
    model = build_kernel(bound; cache=_rk_program(backend).builds)
    fitted = backend.fitted
    isnothing(fitted) || (fitted = BRM._RKFittedReplay(BRM._rk_restated(fitted.state;
        coordinates=collect(Symbol, coordinate_names(model.layout)), keep=names),
        fitted.frozen, fitted.resample))
    BRM.RKBRMI(parent(backend), backend.plan, model; program=backend.program,
        bound=BRM._RKOnce(bound), source=BRM.brm_source(backend), fitted,
        replay_rows=backend.replay_rows, keep=Tuple(names))
end

# RKPPL leaves a parameter that no observation reads, and every value computed
# from it, out of a model's graph. The batch holds a draw of each, so the backend
# of a replay holds them as coordinates and a reader can ask for those values.
# A left-out response stays out with what reads it: only its values would give
# its size, and the batch reads them (`rk_draw_values`).
function BRM._rk_kept_replay(readout, draws, points)
    isnothing(_rk_replay_generator(readout)) && return readout.backend, points
    kept = BRM._rk_once!(() -> _rk_kept_target(readout, draws, points), readout.kept)
    isnothing(kept) && return readout.backend, points
    from, to = _rk_bound_layout(readout.backend), _rk_bound_layout(kept.backend)
    packed = Matrix{Float64}(undef, to.total, size(points, 2))
    for k in axes(points, 2)
        given = _rk_batch_draw(from, draws, points, k)
        isnothing(kept.transfer) || (given = BRM._rk_transferred(kept.transfer, given))
        packed[:, k] = unconstrain(to, given)
    end
    # A fitted coordinate keeps its value to the last digit.
    for (row, source) in kept.same
        packed[row, :] = points[source, :]
    end
    kept.backend, packed
end

# Every value column `k` of a batch holds, by authored name. What the point holds
# comes last: on another design it has the values drawn there, and its names are
# those of `layout`, where the independent draws (`held`) have the fit's.
function _rk_batch_draw(layout, draws, points, k)
    given = draws.generated[k]
    isnothing(draws.readouts) || (given = _rk_draw_merge(draws.readouts.held[k], given))
    _rk_draw_merge(given, constrain(layout, points[:, k]))
end

# The backend that holds the batch's generated parameters, how a draw moves to
# it, and the rows of `points` it takes as they are. `nothing` if none is held.
function _rk_kept_target(readout, draws, points)
    (; backend, design) = readout
    given = isempty(draws.generated) ? nothing :
        _rk_batch_draw(_rk_bound_layout(backend), draws, points, 1)
    isempty(_rk_held_sites(readout, backend, given)) && return nothing
    fit = BRM._rk_joined_backend(isnothing(design) ? backend : design.backend)
    whole = isnothing(design) ? fit :
        fit === design.backend ? backend : BRM.reprocess(fit, design.data)
    names = _rk_held_sites(readout, whole, given)
    isnothing(design) || (names = _rk_same_size_sites(fit, whole, names))
    kept = _rk_kept_backend(whole, names)
    kept === backend && return nothing
    transfer = whole === backend ? nothing : BRM._rk_replay_transfer(backend, whole)
    restated = isnothing(transfer) ? Symbol[] :
        Symbol[keys(transfer.groups)..., (first(first(p)) for p in transfer.population)...]
    at = Dict(name => i for (i, name) in pairs(BRM._rk_bound_coordinate_names(backend)))
    same = [i => at[name] for (i, name) in pairs(BRM._rk_bound_coordinate_names(kept))
        if haskey(at, name) && !(BRM._rk_record_root(name) in restated)]
    (; backend=kept, transfer, same)
end

# The generated parameters of `backend` that the batch holds, less those that
# `drop` names and every one drawn from them, which would bring them back.
function _rk_kept_sites(drop, backend, names)
    dropped = filter(drop, names)
    isempty(dropped) && return names
    setdiff(names, dropped,
        ReactiveKernelsPPL.generated_dependents(BRM.rk_bound_plan(backend), dropped))
end
# A whole number has no coordinate: RKPPL takes it beside the point, and a replay
# returns points alone.
function _rk_held_sites(readout, backend, given)
    (; carried, responses) = _rk_replay_generator(readout)
    reuse = isnothing(responses) ? () : responses.reuse
    names = filter(ReactiveKernelsPPL.generated_sampled_sites(BRM.rk_bound_plan(backend))) do name
        BRM._rk_record_root(name) in carried || BRM._rk_draw_path(name) in reuse
    end
    isnothing(given) && return names
    _rk_kept_sites(backend, names) do name
        _rk_whole_number(BRM._rk_at_path(given, BRM._rk_draw_path(name)))
    end
end
_rk_whole_number(_) = false
_rk_whole_number(::Union{Integer,AbstractArray{<:Integer}}) = true
_rk_whole_number(cells::AbstractArray{<:AbstractArray}) = any(_rk_whole_number, cells)

# On another design a parameter with one value per row can have other rows than
# the batch's draw of it. Such a draw says nothing about them.
function _rk_same_size_sites(fit, design, names)
    isempty(names) && return names
    before, now = BRM._rk_completion_rows(fit.plan), BRM._rk_completion_rows(design.plan)
    sizes(backend) = Dict(Symbol(join(p.path, ".")) => (p.shape, p.element_shapes)
        for p in parameter_metadata(assign_layout(_rk_kept_binding(backend, names))))
    from, to = sizes(fit), sizes(design)
    _rk_kept_sites(design, names) do name
        root = BRM._rk_record_root(name)
        get(before, root, nothing) != get(now, root, nothing) ||
            get(from, name, nothing) != get(to, name, nothing)
    end
end

# A generated draw is the fit's draw with the model's generated quantities
# added: RKPPL draws every unobserved site that reaches no likelihood, at the
# fitted parameters, in dependency order (`prepare_generated`). The replay
# target is the same model conditioned on its omitted responses, so its layout
# holds the fitted parameters and the generated ones those responses read. Each
# of its parameters is taken by its authored path, and the declarations the two
# programs state by role by their records (`BRM._rk_replay_transfer`).
# The fit's activity analysis identifies which outputs read an omitted draw.
# A replay gives the draw a new shape while keeping independent sampled sites,
# including individual parameters of the same component.
function _rk_response_plan(bound, fit, target, generated)
    fit === target && return nothing
    # RKPPL names a draw by its site. The series `z` an `AR1Normal` call observes is
    # its submodel's `y`, the only site there, so a left-out `z` is drawn as `z.y`.
    omitted = [n for n in generated
        if BRM._rk_omitted_response(fit.plan, BRM._rk_record_root(n))]
    isempty(omitted) && return nothing
    dependents = ReactiveKernelsPPL.generated_dependents(bound, omitted)
    isempty(dependents) && return nothing
    sampled = ReactiveKernelsPPL.generated_sampled_sites(bound)
    independent = setdiff(sampled, omitted, dependents)
    active = filter(n -> !isempty(ReactiveKernelsPPL.generated_dependents(bound, n)), omitted)
    redraw = union(active, intersect(sampled, dependents))
    # The batch draws a left-out response that something it holds reads: a sampled
    # value or a name of the model. Where a component also computes a value from
    # that response, the draw keeps it, so the value is read from the same draw.
    # Keeping one changes the order of the draws, so the others are left out. A
    # response that only such computed values read is drawn when one is asked for.
    holds(n) = (n in sampled || length(BRM._rk_draw_path(n)) == 1) &&
        !BRM._rk_omitted_response(fit.plan, BRM._rk_record_root(n))
    computes(n) = length(BRM._rk_draw_path(n)) > 1 && !(n in sampled)
    late, kept = Symbol[], Symbol[]
    for name in active
        readers = ReactiveKernelsPPL.generated_dependents(bound, name)
        any(holds, readers) ? any(computes, readers) && push!(kept, name) : push!(late, name)
    end
    roots = Tuple(unique(BRM._rk_record_root.(dependents)))
    repack = !isdisjoint(redraw, BRM._rk_bound_roles(target).fitted)
    (; names=roots, reuse=BRM._rk_draw_path.(independent), redraw=Tuple(redraw), late=Tuple(late),
        kept, repack)
end

function _rk_replay_generator(readout)
    (; fit, target) = readout
    BRM._rk_once!(readout.generator) do
        bound = BRM.rk_bound_plan(fit)
        generated = ReactiveKernelsPPL.authored_roles(bound).generated
        isempty(generated) && return nothing
        responses = _rk_response_plan(bound, fit, target, generated)
        selected = Tuple(union(_rk_generated_parameters(bound, fit, generated),
            isnothing(responses) ? () : responses.kept))
        carried = target === fit ? generated : BRM._rk_bound_roles(target).generated
        roots = unique(BRM._rk_record_root.(carried))
        isnothing(responses) || setdiff!(roots, responses.names)
        (; draw=ReactiveKernelsPPL.prepare_generated(bound, selected), selected,
            carried=Tuple(roots), responses,
            transfer=target === fit ? nothing : BRM._rk_replay_transfer(fit, target))
    end
end

function BRM._rk_generate_replay_points(readout, U, rng)
    (; fit, target) = readout
    query = _rk_replay_generator(readout)
    isnothing(query) && return U, Any[], nothing
    fit_layout = _rk_bound_layout(fit)
    target_layout = target.model.layout
    points = target === fit ? U : Matrix{Float64}(undef, target_layout.total, size(U, 2))
    generated = Vector{Any}(undef, size(U, 2))
    plan = query.responses
    readouts = isnothing(plan) ? nothing :
        (; plan.names, plan.repack, points=U, seeds=Vector{UInt64}(undef, size(U, 2)),
            held=Vector{Any}(undef, size(U, 2)))
    for (k, u) in enumerate(eachcol(U))
        point = collect(u)
        seed = rand(rng, UInt64)
        drawn = query.draw(point, Random.Xoshiro(seed))
        if !isnothing(readouts)
            readouts.seeds[k] = seed
            held = (;)
            for path in plan.reuse
                held = BRM._rk_with_path(held, path, BRM._rk_at_path(drawn, path))
            end
            readouts.held[k] = held
        end
        if target !== fit
            drawn = BRM._rk_transferred(query.transfer,
                _rk_draw_merge(constrain(fit_layout, point), drawn))
            points[:, k] = unconstrain(target_layout, drawn)
        end
        generated[k] = NamedTuple(name => drawn[name] for name in query.carried if haskey(drawn, name))
    end
    points, generated, readouts
end

# Sample once per column in stable order, regardless of the requested fields.
# On a new design only the requested definitions should be evaluated. Another
# definition could require a measured response absent on that design.
function BRM._rk_response_readouts(rk, batch, names)
    readout = BRM._rk_generated_readout(rk)
    query = _rk_replay_generator(readout)
    bound = BRM.rk_bound_plan(rk)
    original = isnothing(rk.generated_design)
    (; redraw, late) = query.responses
    # On the fit, the recorded stream gives the batch's own draw again. Only a
    # response that this draw does not read is drawn here.
    sample = if original && isdisjoint(ReactiveKernelsPPL.generated_dependents(bound, late), names)
        nothing
    else
        BRM._rk_once!(rk.prepared.generated) do
            ReactiveKernelsPPL.prepare_generated(bound, original ? late : redraw)
        end
    end
    values = isempty(names) ? nothing : _rk_generated_reader(bound, names,
        original ? (; query.selected, query=(draw, _) -> draw) : nothing)
    layout = _rk_bound_layout(readout.fit)
    target = readout.backend.model.layout
    points = batch.repack && !original ?
        Matrix{Float64}(undef, target.total, length(batch.seeds)) : nothing
    outputs = isnothing(values) ? () : Vector{Any}(undef, length(batch.seeds))
    for k in eachindex(batch.seeds)
        point = batch.points[:, k]
        given = _rk_draw_merge(constrain(layout, point),
            original ? query.draw(point, Random.Xoshiro(batch.seeds[k])) : batch.held[k])
        # Do not reuse the independent parameter's stream for the first
        # response residual on a new design.
        draw = isnothing(sample) ? given :
            _rk_draw_merge(given, sample(given, Random.Xoshiro(~batch.seeds[k])))
        # Conditioning a second response can put a draw downstream of the
        # first into the layout. Use the same draw for both representations.
        if !isnothing(points)
            points[:, k] = unconstrain(target, BRM._rk_transferred(query.transfer, draw))
        end
        isnothing(values) || (outputs[k] = values(draw, Random.Xoshiro(k)))
    end
    points, outputs
end

BRM._rk_bound_roles(backend::BRM.RKBRMI) =
    ReactiveKernelsPPL.authored_roles(BRM.rk_bound_plan(backend))

# Omitted responses are predicted separately. RKPPL draws one here only
# when the selected outputs read it, so unrelated parameters can still
# be generated when the response law lacks a generator. The name of a call
# selects what it samples, or the value it returns if it samples nothing. A
# call for which neither is generated only computes: its values are read later.
function _rk_generated_parameters(bound, backend, generated)
    sampled = Set(BRM._rk_record_root.(ReactiveKernelsPPL.generated_sampled_sites(bound)))
    Tuple(name for name in unique(BRM._rk_record_root.(generated))
        if (name in sampled || name in generated) &&
            !BRM._rk_omitted_response(backend.plan, name))
end

# A function that reads the generated values `names` off a draw holding every
# sampled value they read. One query cannot hold both a call's value and a value
# the call computes (RKPPL 0.2.196). Names of equal length never hold one another,
# so each length has a query. Sampled sites and model names share the first one,
# which is `held` when that selects them.
function _rk_generated_reader(bound, names, held=nothing)
    sampled = Set(ReactiveKernelsPPL.generated_sampled_sites(bound))
    paths = map(BRM._rk_draw_path, names)
    levels = map((name, path) -> name in sampled ? 1 : length(path), names, paths)
    queries = Dict(map(unique(levels)) do level
        asked = Tuple(name for (name, l) in zip(names, levels) if l == level)
        reuse = level == 1 && !isnothing(held) &&
            issubset(BRM._rk_record_root.(asked), held.selected)
        level => reuse ? held.query : ReactiveKernelsPPL.prepare_generated(bound, asked)
    end)
    function (draw, rng)
        drawn = Dict(level => query(draw, rng) for (level, query) in queries)
        NamedTuple{names}(map((level, path) -> BRM._rk_at_path(drawn[level], path), levels, paths))
    end
end

function BRM._rk_generated_values(backend, points, generated, names, generated_names)
    # The query of what the batch holds is prepared once.
    bound = BRM.rk_bound_plan(backend)
    held = BRM._rk_once!(backend.prepared.generated) do
        selected = _rk_generated_parameters(bound, backend, generated_names)
        (; selected, query=ReactiveKernelsPPL.prepare_generated(bound, selected))
    end
    read = _rk_generated_reader(bound, names, held)
    layout = _rk_bound_layout(backend)
    values = map(axes(points, 2)) do k
        draw = constrain(layout, points[:, k])
        isempty(generated) || (draw = _rk_draw_merge(draw, generated[k]))
        # Every generated site is in the batch, so nothing is drawn here.
        read(draw, Random.Xoshiro(k))
    end
    NamedTuple{names}(Tuple([value[name] for value in values] for name in names))
end

_rk_draw_merge(_, generated) = generated
function _rk_draw_merge(fitted::NamedTuple, generated::NamedTuple)
    merged = fitted
    for (name, value) in pairs(generated)
        field = haskey(fitted, name) ? _rk_draw_merge(fitted[name], value) : value
        merged = merge(merged, NamedTuple{(name,)}((field,)))
    end
    merged
end
