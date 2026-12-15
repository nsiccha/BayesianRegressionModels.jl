function BRM._rk_ranked_replay(backend, ranks)
    program = _rk_program(backend)
    bound = _rk_bind_program(program, backend.plan; frozen=_rk_frozen(backend),
        response_cell_ranks=ranks)
    model = build_kernel(bound; cache=program.builds)
    coordinate_names(model.layout) == BRM._rk_bound_coordinate_names(backend) ||
        throw(DimensionMismatch("rk_generated_replay: the declared response cell ranks change the parameter coordinates"))
    BRM.RKBRMI(parent(backend), backend.plan, model; program=backend.program,
        bound=BRM._RKOnce(bound), source=BRM.brm_source(backend), fitted=backend.fitted,
        draw_binding=backend.prepared.draw_binding, generated_design=backend.generated_design)
end

# A generated draw is the fit's draw with the model's generated quantities
# added: RKPPL draws every unobserved site that reaches no likelihood, at the
# fitted parameters, in dependency order (`prepare_generated`). The replay
# target is the same model conditioned on its omitted responses, so its layout
# holds the fitted parameters and the generated ones those responses read. Each
# of its parameters is taken by its authored path, and the declarations the two
# programs state by role by their records (`BRM._rk_replay_transfer`).
# The generated quantities of each fitted draw, from RKPPL's query on the fit's
# own program, packed as a draw of the replay target. The quantities the target
# generates too are returned per draw, by authored name.
function BRM._rk_generate_replay_points(readout, U, rng)
    (; fit, target) = readout
    query = BRM._rk_once!(readout.generator) do
        bound = BRM.rk_bound_plan(fit)
        generated = ReactiveKernelsPPL.authored_roles(bound).generated
        isempty(generated) && return nothing
        carried = target === fit ? generated :
            ReactiveKernelsPPL.authored_roles(BRM.rk_bound_plan(target)).generated
        (; draw=ReactiveKernelsPPL.prepare_generated(bound, _rk_generated_parameters(fit, generated)),
            carried=Tuple(unique(BRM._rk_record_root.(carried))),
            transfer=target === fit ? nothing : BRM._rk_replay_transfer(fit, target))
    end
    isnothing(query) && return U, Any[]
    fit_layout = _rk_bound_layout(fit)
    target_layout = target.model.layout
    points = target === fit ? U : Matrix{Float64}(undef, target_layout.total, size(U, 2))
    generated = Vector{Any}(undef, size(U, 2))
    for (k, u) in enumerate(eachcol(U))
        point = collect(u)
        # prepare_generated copies its RNG. Give each column its own stream.
        drawn = query.draw(point, Random.Xoshiro(rand(rng, UInt64)))
        if target !== fit
            drawn = BRM._rk_transferred(query.transfer,
                _rk_draw_merge(constrain(fit_layout, point), drawn))
            points[:, k] = unconstrain(target_layout, drawn)
        end
        generated[k] = NamedTuple(name => drawn[name] for name in query.carried if haskey(drawn, name))
    end
    points, generated
end

BRM._rk_bound_roles(backend::BRM.RKBRMI) =
    ReactiveKernelsPPL.authored_roles(BRM.rk_bound_plan(backend))
BRM._rk_generated_names(backend, names) =
    Tuple(intersect(names, BRM._rk_bound_roles(backend).generated))

# The generated sites a fit's batch holds: every generated quantity of the
# program but its omitted responses. A response is redrawn from its law on the
# replay target (`prepare_predictive`), never as a generated quantity, so the
# batch needs no draw of it and a law RKPPL's generated query cannot draw does
# not stop the generated parameters.
function _rk_generated_parameters(backend, generated)
    omitted = keys(BRM._rk_omitted_response_columns(parent(backend)))
    Tuple(name for name in unique(BRM._rk_record_root.(generated)) if !(name in omitted))
end

function BRM._rk_generated_values(backend, points, generated, names)
    # A generated value asked for by name is selected with what the batch
    # holds; the query of the batch's own sites is prepared once.
    bound = BRM.rk_bound_plan(backend)
    held = BRM._rk_once!(backend.prepared.generated) do
        selected = _rk_generated_parameters(backend,
            ReactiveKernelsPPL.authored_roles(bound).generated)
        (; selected, query=ReactiveKernelsPPL.prepare_generated(bound, selected))
    end
    roots = unique(BRM._rk_record_root.(names))
    query = issubset(roots, held.selected) ? held.query :
        ReactiveKernelsPPL.prepare_generated(bound, Tuple(union(held.selected, roots)))
    layout = _rk_bound_layout(backend)
    values = map(axes(points, 2)) do k
        draw = constrain(layout, points[:, k])
        isempty(generated) || (draw = _rk_draw_merge(draw, generated[k]))
        # Every generated site is in the batch, so nothing is drawn here.
        query(draw, Random.Xoshiro(k))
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
