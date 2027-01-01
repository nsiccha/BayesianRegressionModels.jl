function BRM._rk_ranked_replay(backend, ranks)
    program = _rk_program(backend)
    bound = _rk_bind_program(program, backend.plan; frozen=_rk_frozen(backend),
        response_cell_ranks=ranks)
    model = build_kernel(bound; cache=program.builds)
    coordinate_names(model.layout) == BRM._rk_bound_coordinate_names(backend) ||
        throw(DimensionMismatch("rk_generated_replay: the declared response cell ranks change the parameter coordinates"))
    BRM.RKBRMI(parent(backend), backend.plan, model; program=backend.program,
        bound=BRM._RKOnce(bound), source=BRM.brm_source(backend), fitted=backend.fitted,
        draw_binding=backend.prepared.draw_binding, generated_design=backend.generated_design,
        replay_rows=backend.replay_rows)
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
    roots = Tuple(unique(BRM._rk_record_root.(dependents)))
    repack = !isdisjoint(redraw, BRM._rk_bound_roles(target).fitted)
    (; names=roots, reuse=BRM._rk_draw_path.(independent), redraw=Tuple(redraw), repack)
end

function _rk_replay_generator(readout)
    (; fit, target) = readout
    BRM._rk_once!(readout.generator) do
        bound = BRM.rk_bound_plan(fit)
        generated = ReactiveKernelsPPL.authored_roles(bound).generated
        isempty(generated) && return nothing
        selected = _rk_generated_parameters(fit, generated)
        responses = _rk_response_plan(bound, fit, target, generated)
        carried = target === fit ? generated : BRM._rk_bound_roles(target).generated
        roots = unique(BRM._rk_record_root.(carried))
        isnothing(responses) || setdiff!(roots, responses.names)
        (; draw=ReactiveKernelsPPL.prepare_generated(bound, selected),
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
    if isnothing(rk.generated_design)
        return nothing, [query.draw(batch.points[:, k], Random.Xoshiro(batch.seeds[k]))
            for k in eachindex(batch.seeds)]
    end
    bound = BRM.rk_bound_plan(rk)
    sample = BRM._rk_once!(rk.prepared.generated) do
        ReactiveKernelsPPL.prepare_generated(bound, query.responses.redraw)
    end
    values = isempty(names) ? nothing : ReactiveKernelsPPL.prepare_generated(bound, names)
    layout = _rk_bound_layout(readout.fit)
    target = readout.backend.model.layout
    points = batch.repack ? Matrix{Float64}(undef, target.total, length(batch.seeds)) : nothing
    outputs = isnothing(values) ? () : Vector{Any}(undef, length(batch.seeds))
    for k in eachindex(batch.seeds)
        given = _rk_draw_merge(constrain(layout, batch.points[:, k]), batch.held[k])
        # Do not reuse the independent parameter's stream for the first
        # response residual on a new design.
        fresh = sample(given, Random.Xoshiro(~batch.seeds[k]))
        draw = _rk_draw_merge(given, fresh)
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
# be generated when the response law lacks a generator.
function _rk_generated_parameters(backend, generated)
    Tuple(name for name in unique(BRM._rk_record_root.(generated))
        if !BRM._rk_omitted_response(backend.plan, name))
end

function BRM._rk_generated_values(backend, points, generated, names, generated_names)
    # A generated value asked for by name is selected with what the batch
    # holds; the query of the batch's own sites is prepared once.
    bound = BRM.rk_bound_plan(backend)
    held = BRM._rk_once!(backend.prepared.generated) do
        selected = _rk_generated_parameters(backend, generated_names)
        (; selected, query=ReactiveKernelsPPL.prepare_generated(bound, selected))
    end
    # A call's name selects what it samples and returns. Anything else it
    # computes is selected by its own name.
    sampled = ReactiveKernelsPPL.generated_sampled_sites(bound)
    asked = union(BRM._rk_record_root.(names), setdiff(names, sampled))
    query = issubset(asked, held.selected) ? held.query :
        ReactiveKernelsPPL.prepare_generated(bound, Tuple(union(held.selected, asked)))
    layout = _rk_bound_layout(backend)
    values = map(axes(points, 2)) do k
        draw = constrain(layout, points[:, k])
        isempty(generated) || (draw = _rk_draw_merge(draw, generated[k]))
        # Every generated site is in the batch, so nothing is drawn here.
        query(draw, Random.Xoshiro(k))
    end
    NamedTuple{names}(Tuple([BRM._rk_generated_value(value, name) for value in values]
        for name in names))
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
