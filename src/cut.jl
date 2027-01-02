# src/cut.jl — cut posteriors on the RK backend (todo `0fdr8mz`; shape decided
# on `1bgtn3d`). A cut fits an upstream part of a model first, then one
# downstream conditional per upstream draw. Every conditional is a binding of
# one compiled RK program, prepared once per draw, so nothing is compiled per
# draw. Two front ends build the conditionals:
#
# - the coordinate cut pins the joint model's upstream declarations at each
#   draw (RKPPL `merge` pins); RK's partial evaluation then folds what depends
#   only on them;
# - the explicit cut binds a downstream model to stage-2 data the modeler
#   computes from each draw, for a joint model whose efficient plan fuses what
#   the cut separates.
#
# Sampling is the caller's (`brm_cut_fit(sampler, family)`); BRM supplies the
# targets, starts and features a family sampler reads.

"""
    BRMCutFamily

The downstream conditionals of a cut posterior, one per upstream draw, on one
compiled RK program (from [`brm_cut_family`](@ref)).

- `targets[k]`: a LogDensityProblems target (density and gradient) in the
  downstream coordinates `names`, conditional on upstream draw `k`.
- `upstream[:, k]`: that draw, in the upstream fit's unconstrained
  coordinates `upstream_names`.
- `starts[k]`, `features[k]`: a start point for target `k`, and the draw's
  coordinates as a vector a family sampler can compare conditionals by.
- `joint_names`: the joint model's coordinates, when the family can place its
  draws there (`nothing` otherwise).
"""
struct BRMCutFamily{T}
    targets::Vector{T}
    names::Vector{Symbol}
    upstream::Matrix{Float64}
    upstream_names::Vector{Symbol}
    starts::Vector{Vector{Float64}}
    features::Vector{Vector{Float64}}
    joint_names::Union{Nothing,Vector{Symbol}}
    # Each joint coordinate's source: `(:upstream, i)` or `(:downstream, i)`.
    joint_sources::Union{Nothing,Vector{Tuple{Symbol,Int}}}
end
Base.length(f::BRMCutFamily) = length(f.targets)
Base.show(io::IO, f::BRMCutFamily) = print(io, "BRMCutFamily(", length(f),
    " conditionals over ", length(f.names), " downstream coordinates",
    f.joint_names === nothing ? "" : ", joint $(length(f.joint_names))", ")")

"""
    brm_cut_family(joint::RKBRMI, upstream::RKBRMI, U; ad_backend, start=nothing)
    brm_cut_family(inputs, downstream::RKBRMI, data, upstream::RKBRMI, U;
                   ad_backend, joint=nothing, start=nothing)

One downstream conditional per upstream draw `U[:, k]`: the columns of `U` are
draws in `upstream`'s unconstrained coordinates (`rk_restore_draws` order),
for example the posterior positions of a fit of `upstream`.

**Coordinate cut** (the default). `upstream` is `joint`'s model on the data
without the downstream responses, so the declarations it samples are the
upstream part (an omitted response is not conditioned on, and what no
remaining likelihood reaches leaves the sampler). Each conditional is `joint`
with those declarations pinned at draw `k`: the downstream coordinates of
`joint`, with density equal to `joint`'s up to a per-draw constant. RK folds
what depends only on the pinned values into constants of that draw's kernel.
A declaration only partly upstream (a shared `(… | p | g)` block whose margins
split across the stages) is refused.

**Explicit cut.** For a joint model whose efficient computation fuses what the
cut separates, `downstream` is a model of stage 2 alone that reads the
declared stage-1 outputs as data, built once on its data. Draw `k`'s
conditional is `downstream` on `merge(data, inputs(U[:, k]))`: `inputs` takes
the upstream draw (a vector in `upstream`'s unconstrained coordinates) and
returns the stage-2 columns, and may spend any compute preparing them.
Preprocessing stays frozen at `downstream`'s own data, as `reprocess` freezes
it. `inputs` may be a tuple of upstream value names instead, such as
`(:conc,)`: each draw then binds those graph values of `upstream` under the
same names. Pass the joint model as `joint=` to place the draws in its
coordinates: every joint coordinate must be an upstream or a downstream
coordinate of the same name.

`ad_backend` is the gradient backend of the targets, as in
[`rk_logdensity_problem`](@ref). `start` is every target's start point in the
downstream coordinates (default zeros).
"""
function brm_cut_family end

function brm_cut_family(joint::RKBRMI, upstream::RKBRMI, U::AbstractMatrix;
        ad_backend, start=nothing)
    prefix = "brm_cut_family"
    # The pinned lowering fits preprocessing from the joint plan's fit-role
    # inputs, which on a data-free backend hold the design's own values.
    joint.fitted === nothing || error(
        "$prefix: the joint model is a data-free backend (`RKBRMI(brmi, state)`), " *
        "whose frozen preprocessing the coordinate cut cannot pin yet; build the " *
        "joint model on its training data, or build the explicit cut, " *
        "brm_cut_family(inputs, downstream, data, upstream, U).")
    up_names = _rk_layout_coordinate_names(upstream)
    U = _brm_cut_draws(U, up_names; prefix)
    joint_names = _rk_layout_coordinate_names(joint)
    up_entries = _brm_cut_entries(upstream, up_names)
    joint_entries = _brm_cut_entries(joint, joint_names)
    for (name, positions) in up_entries
        haskey(joint_entries, name) && joint_names[joint_entries[name]] == up_names[positions] &&
            continue
        error("$prefix: the upstream declaration `$name` is not a declaration of the " *
            "joint model with the same coordinates. A declaration only partly " *
            "upstream (a shared |ID| block whose margins split across the stages) " *
            "cannot be pinned yet; for a model whose stages fuse, build the " *
            "explicit cut, brm_cut_family(inputs, downstream, data, upstream, U).")
    end
    _brm_cut_check_block_margins(upstream, joint; prefix)
    pinned = Set{Int}(i for name in keys(up_entries) for i in joint_entries[name])
    free = [i for i in eachindex(joint_names) if !(i in pinned)]
    restored = rk_restore_draws(upstream, U)
    pins = [(; _brm_cut_pins(restored, k)...) for k in axes(U, 2)]
    lowered = _rk_cut_lowering(joint, first(pins))
    plans = [_rk_cut_bind(lowered, p) for p in pins]
    built = _rk_build_plan(first(plans))
    names = _rk_built_coordinate_names(built)
    names == joint_names[free] || error(
        "$prefix: internal: the pinned program's coordinates $(names) are not the " *
        "joint model's free coordinates $(joint_names[free])")
    # Prepared at the joint model's preparation point (`_rk_preparation_point`).
    u0 = _rk_preparation_point(joint)[free]
    targets = [_rk_cut_target(built, plan; ad_backend, u0) for plan in plans]
    joint_sources = _brm_cut_joint_sources(joint_names, up_names, names; prefix)
    BRMCutFamily(targets, names, U, up_names, _brm_cut_starts(start, names, U),
        _brm_cut_features(U), joint_names, joint_sources)
end

function brm_cut_family(inputs, downstream::RKBRMI, data, upstream::RKBRMI,
        U::AbstractMatrix; ad_backend, joint=nothing, start=nothing)
    prefix = "brm_cut_family"
    up_names = _rk_layout_coordinate_names(upstream)
    U = _brm_cut_draws(U, up_names; prefix)
    names = _rk_layout_coordinate_names(downstream)
    binder = rk_design_binder(downstream)
    u0 = _rk_preparation_point(downstream)
    targets = map(axes(U, 2)) do k
        stage2 = inputs(U[:, k])
        stage2 isa NamedTuple || throw(ArgumentError(
            "$prefix: `inputs` must return the stage-2 columns as a NamedTuple; " *
            "got $(typeof(stage2)) for upstream draw $k"))
        plan = _rk_design_plan(binder, merge(data, stage2))
        _rk_cut_target(downstream.model, plan; ad_backend, u0)
    end
    joint_names, joint_sources = joint === nothing ? (nothing, nothing) :
        (collect(Symbol, _rk_layout_coordinate_names(joint)),
         _brm_cut_joint_sources(_rk_layout_coordinate_names(joint), up_names, names; prefix))
    BRMCutFamily(targets, collect(Symbol, names), U, up_names,
        _brm_cut_starts(start, names, U), _brm_cut_features(U), joint_names, joint_sources)
end

function brm_cut_family(interface::Tuple{Vararg{Symbol}}, downstream::RKBRMI, data,
        upstream::RKBRMI, U::AbstractMatrix; kwargs...)
    isempty(interface) && throw(ArgumentError(
        "brm_cut_family: the interface names no upstream value"))
    brm_cut_family(_rk_value_reader(upstream, interface), downstream, data, upstream, U;
        kwargs...)
end

"""
    brm_cut_fit(sampler, family::BRMCutFamily) -> NamedTuple

Sample every conditional of `family` with `sampler(targets, starts, features)`,
which returns one coordinates × draws matrix per target (a family sampler, or
independent fits), and place the draws:

- `downstream[k]`: target `k`'s draws in `family.names`;
- `joint`: when the family knows the joint model, its coordinates × draws
  matrix; every column takes its upstream coordinates from the draw its
  conditional was built on, `family.upstream[:, source[j]]`;
- `joint_names`, `source`.
"""
function brm_cut_fit(sampler, family::BRMCutFamily)
    prefix = "brm_cut_fit"
    downstream = sampler(family.targets, family.starts, family.features)
    length(downstream) == length(family) || error(
        "$prefix: the sampler returned $(length(downstream)) results for " *
        "$(length(family)) conditionals")
    downstream = map(enumerate(downstream)) do (k, D)
        D isa AbstractMatrix && size(D, 1) == length(family.names) || throw(DimensionMismatch(
            "$prefix: the sampler's result $k is not a $(length(family.names)) × draws " *
            "matrix (the conditionals' coordinates); got $(summary(D))"))
        Matrix{Float64}(D)
    end
    source = reduce(vcat, [fill(k, size(D, 2)) for (k, D) in enumerate(downstream)]; init=Int[])
    family.joint_sources === nothing && return (; downstream, joint=nothing,
        joint_names=nothing, source)
    columns = [D[:, j] for D in downstream for j in axes(D, 2)]
    joint = _brm_cut_assemble(family.joint_sources, family.upstream, source, columns)
    (; downstream, joint, joint_names=family.joint_names, source)
end

"""
    brm_cut_point(U) -> Matrix

The poor cut's upstream point: the coordinate-wise median of the upstream
draws (the columns of `U`) in their unconstrained coordinates, as a one-column
matrix to build a one-conditional family on.
"""
brm_cut_point(U::AbstractMatrix) =
    reshape([Statistics.median(view(U, i, :)) for i in axes(U, 1)], :, 1)

"""
    brm_cut_propagate(fit, family::BRMCutFamily, U; rng=Random.default_rng()) -> NamedTuple

The poor cut's draws. `family` has one conditional, at the upstream point
(`brm_cut_point(U)`), and `fit = brm_cut_fit(sampler, family)` its downstream
draws. Each upstream draw `U[:, k]` is paired with downstream draw `σ(k)`, a
draw without replacement while the fit has enough draws, and placed in the
joint coordinates: `joint` (joint coordinates × size(U, 2)), `joint_names`,
and `pairing` (σ).
"""
function brm_cut_propagate(fit, family::BRMCutFamily, U::AbstractMatrix;
        rng::Random.AbstractRNG=Random.default_rng())
    prefix = "brm_cut_propagate"
    length(family) == 1 || throw(ArgumentError(
        "$prefix: the poor cut's family has one conditional, at the upstream point; " *
        "this one has $(length(family))"))
    family.joint_sources === nothing && throw(ArgumentError(
        "$prefix: the family does not know the joint model; build it with `joint=`"))
    U = _brm_cut_draws(U, family.upstream_names; prefix)
    D = only(fit.downstream)
    n = size(D, 2)
    n > 0 || throw(ArgumentError("$prefix: the fit has no downstream draws"))
    pairing = n >= size(U, 2) ? Random.randperm(rng, n)[1:size(U, 2)] :
        rand(rng, 1:n, size(U, 2))
    joint = _brm_cut_assemble(family.joint_sources, U, collect(axes(U, 2)),
        [D[:, j] for j in pairing])
    (; joint, joint_names=family.joint_names, pairing)
end

"""
    rk_draw_values(rk::RKBRMI, U, names; submodel=nothing) -> NamedTuple
    rk_draw_values(rk::RKBRMI, draws, names; submodel=nothing) -> NamedTuple

The graph values `names` of `rk` (formula values, `=` assignments, `@plate`
cell outputs) at each draw, the columns of `U` in `rk`'s unconstrained
coordinates: one vector of per-draw values per name, from one prepared value
kernel.

Use [`rk_generated_draws`](@ref) for assignments that read an omitted
response. Separate reads from one batch on the same design use the same
simulated response.

For a prior-only model, pass a batch from [`rk_prior_draws`](@ref) to read
the same parameter realizations on the fit or its frozen design replays.

A draw's value of a `@plate` output has one entry per cell in the cell's own
shape, as the model reads it: after `out[i] = v`, `value[i]` is cell `i`'s
number, vector or matrix. `reduce(vcat, value)` concatenates vector cells.

Pass `submodel=` to read values of one component call: the fields it returns
and the values it declares or computes without returning them. It takes the
address [`brm_output`](@ref) takes, such as `(:sensors, key)` for the keyed
member of a record collection, and each draw then contains just that member's
value. For an unobserved member, a matrix of fitted draws can supply any value
that reads only record data and fitted coordinates, even if another one reads a
member-specific parameter that requires generation. For stochastic values,
pass a batch from [`rk_generated_draws`](@ref) to reuse each member's sampled
parameters across separate reads and compatible frozen design replays. A batch
also supplies what a component computes from such a parameter, returned or not.
"""
function rk_draw_values(rk::RKBRMI, U::AbstractMatrix, names; submodel=nothing)
    names = Tuple(Symbol.(names))
    U = _brm_cut_draws(U, _rk_layout_coordinate_names(rk); prefix="rk_draw_values")
    (; member, graph, drawn) = _rk_draw_sources(rk, names, submodel)
    # A value that reads a parameter no likelihood reaches is a generated
    # quantity of the model (RKPPL's roles): no graph value of the fitted
    # kernel, and a fitted point does not determine it.
    if !isempty(drawn)
        needed = join((name for name in names if haskey(drawn, name)), ", ")
        isnothing(submodel) || throw(ArgumentError("rk_draw_values: reading $names from member " *
            "`$submodel` requires generated draws for $needed. Use rk_generated_draws(rk, U; seed)."))
        throw(ArgumentError("rk_draw_values: " * needed *
            (length(drawn) == 1 ? " is a generated quantity" : " are generated quantities") *
            " of this model, which no likelihood reads, so the fitted draws do not " *
            "determine " * (length(drawn) == 1 ? "it" : "them") *
            ". Use rk_generated_draws(rk, U; seed)."))
    end
    _rk_read_draw_columns(rk, U, names, graph, member)
end

# Resolve the whole request against one set of RKPPL roles. Use the collected
# cells of a plate output so each draw retains the shape of every cell.
function _rk_draw_sources(rk::RKBRMI, names, submodel, recorded=())
    cells = _rk_read_cell_names(rk)
    roles = _rk_bound_roles(rk)
    call = isnothing(submodel) ? nothing : _rk_component_call(rk, submodel, :rk_draw_values)
    member = isnothing(call) ? nothing : call.member
    addresses = map(names) do name
        isnothing(call) || return _rk_component_value(call, name, roles, cells, :rk_draw_values)
        source = get(cells, name, name)
        (; output=name, source, port=source)
    end
    generated = Set(roles.generated)
    graph = Dict{Symbol,Symbol}()
    drawn = Dict{Symbol,Symbol}()
    saved = Dict{Symbol,Symbol}()
    for (name, (; output, source, port)) in zip(names, addresses)
        # A conditioned target only has the shape of an omitted response.
        # Its derived outputs come from the original generation query.
        if source in recorded || output in recorded
            saved[name] = source in recorded ? source : output
        elseif source in generated || output in generated
            drawn[name] = source in generated ? source : output
        else
            graph[name] = port
        end
    end
    (; member, graph, drawn, saved, roles)
end

function _rk_read_draw_columns(rk, U, names, graph, member)
    sources = map(name -> graph[name], names)
    read = _rk_value_reader(rk, Tuple(unique(sources)))
    values = [read(U[:, k]) for k in axes(U, 2)]
    at(value) = isnothing(member) ? value : value[member]
    NamedTuple{names}(Tuple([at(v[source]) for v in values] for source in sources))
end

function rk_draw_values(rk::RKBRMI, draws::_RKGeneratedBatch, names; submodel=nothing)
    readout = _rk_checked_readout(rk, draws)
    backend = readout.backend
    names = Tuple(Symbol.(names))
    recorded = isnothing(draws.readouts) ? () : draws.readouts.names
    # A component call is recorded as a whole: with everything it generates on
    # the fit, and without what it computes from fitted parameters alone.
    within = isempty(recorded) ? () : filter(_rk_bound_roles(readout.fit).generated) do name
        _rk_record_root(name) in recorded
    end
    (; member, graph, drawn, saved, roles) = _rk_draw_sources(backend, names, submodel,
        union(recorded, within))
    points, readouts = _rk_replay_columns(rk, draws, readout, Tuple(unique(values(saved)));
        copy_points=false)
    isempty(drawn) && isempty(saved) &&
        return _rk_read_draw_columns(backend, points, names, graph, member)
    kept = Tuple(name for name in names if haskey(graph, name))
    read = isempty(kept) ? (;) : _rk_read_draw_columns(backend, points, kept, graph, member)
    generated = isempty(drawn) ? (;) : _rk_generated_values(backend, points, draws.generated,
        Tuple(unique(values(drawn))), setdiff(roles.generated, recorded))
    # The generated query can return the very arrays it read from the batch,
    # including inside a completion record. Copy only the requested output.
    at(values) = deepcopy(isnothing(member) ? values : [value[member] for value in values])
    function column(name)
        if haskey(saved, name)
            return at([value[saved[name]] for value in readouts])
        end
        haskey(drawn, name) ? at(generated[drawn[name]]) : read[name]
    end
    NamedTuple{names}(map(column, names))
end

"""
    rk_generated_replay(rk::RKBRMI, draws; response_cell_ranks=(;))

Return `(; backend, points)` for a batch from [`rk_generated_draws`](@ref).
The returned matrix can be edited without changing the batch.
Each column of `points` is a packed unconstrained draw for `backend`. The graph
holds every parameter of the model: the fitted ones, those of omitted responses,
and those that no observation reads, such as the parameters of a record's
component whose readings are absent. Values computed from them are graph values
too. So `points` can have more rows than the fit has coordinates. Two kinds of
value stay out, with what is computed from them. Read both with
[`rk_draw_values`](@ref) from the batch:

- an omitted response itself, because only its values give its size;
- a parameter that is a whole number, which has no unconstrained coordinate.

A shared `|ID|` block is one block over all its margins, also where the fit
states the margins it reads apart from the others.

Use this pair with RK graph readers, [`rk_design_binder`](@ref), or a
posterior-predictive query on [`rk_bound_plan`](@ref). The graph is for reading:
ReactiveKernelsPPL refuses to prepare a sampler on one that holds a parameter no
observation reads. Sample the fit instead. A compatible frozen replay of the fit
can reuse the same batch. If a parameter has one value per row and the design has
other rows, the batch has no draw for them and the graph leaves that parameter
out. BRM supplies the cell rank for gathered responses and for a
response the fit observed with one array per plate index. When an opaque cell
calculation hides the rank of a response the fit did not observe, pass
`response_cell_ranks=(y=1,)` for a vector per plate index or `(y=2,)` for a
matrix. The predictive law supplies
each cell's dimensions on the current design. Prepare this backend once for
the design and pass its columns to the query.
"""
function rk_generated_replay(rk::RKBRMI, draws::_RKGeneratedBatch;
        response_cell_ranks::Union{NamedTuple,AbstractDict}=(;))
    readout = _rk_checked_readout(rk, draws)
    points, _ = _rk_replay_columns(rk, draws, readout, (); copy_points=true)
    backend, points = _rk_kept_replay(readout, draws, points)
    isempty(response_cell_ranks) ||
        (backend = _rk_ranked_replay(backend, response_cell_ranks))
    (; backend, points)
end

function _rk_checked_readout(rk, draws)
    rk.prepared.draw_binding === draws.binding || throw(ArgumentError(
        "rk_draw_values: use the generated batch on its fit or a compatible frozen design replay"))
    readout = _rk_generated_readout(rk)
    issetequal(readout.coordinates, draws.coordinates) || throw(DimensionMismatch(
        "rk_draw_values: the replay changes the generated parameter coordinates"))
    readout
end

# Only public replay hands the matrix to the caller. Internal value readers
# borrow its columns without copying the entire batch.
function _rk_replay_columns(rk, draws, readout, names; copy_points)
    batch = draws.readouts
    outputs = ()
    if !isempty(names) || (!isnothing(batch) && batch.repack && !isnothing(rk.generated_design))
        packed, outputs = _rk_response_readouts(rk, batch, names)
        isnothing(packed) || return packed, outputs
    end
    points = if readout.coordinates == draws.coordinates
        copy_points ? copy(draws.points) : draws.points
    else
        positions = Dict(name => i for (i, name) in pairs(draws.coordinates))
        draws.points[[positions[name] for name in readout.coordinates], :]
    end
    points, outputs
end
function _rk_ranked_replay end
# The backend that also holds the batch's generated parameters, and the batch's
# columns in its coordinates (ReactiveKernels package extension).
function _rk_kept_replay end

# Resolve authored fields through the actual property reads emitted by the
# collection. An earlier declaration may already own a candidate graph name.
function _rk_collection_return_outputs(plan, axis)
    sources = Dict{Symbol,Symbol}()
    for kernel in _rk_plan_kernels(plan)
        kernel.name === first(axis.path) || continue
        member = last(axis.path)
        position = findfirst(st -> _rk_is_cell_component(st) && first(st.args) === member, kernel.body)
        isnothing(position) && continue
        call = kernel.body[position].args[2].args[2]
        fields = _brm_component_fields(_brm_component_cell_head(call, kernel.scope))
        isnothing(fields) && continue
        assignments = Dict(st.args[1] => st.args[2] for st in kernel.body if Meta.isexpr(st, :(=), 2))
        assignments[kernel.name] = kernel.collected
        for (name, local_name) in pairs(fields), output in (kernel.name, kernel.outputs...)
            get(assignments, output, nothing) == Expr(:., member, QuoteNode(local_name)) || continue
            sources[name] = output
        end
    end
    sources
end

# Each `@plate` output of `rk` with a graph value, to the graph value holding
# its cells. The cells' name is chosen at emission and can differ from
# `<output>_cells`, so it is read from the program a query runs.
_rk_plate_output_cell_names(rk::RKBRMI) =
    _rk_plate_output_cell_names(rk.plan, _rk_retained_program(rk).main.args)
_rk_plate_output_cell_names(_plan, statements) = Dict{Symbol,Symbol}()
function _rk_plate_output_cell_names(plan::_RKValuePlan, statements)
    outputs = _rk_kernel_output_names(plan)
    cells = Dict{Symbol,Symbol}()
    for kernel in _rk_plan_kernels(plan)
        _rk_plate_output_cells!(cells, statements, kernel, outputs[kernel.name])
    end
    cells
end
# With each assignment that holds one array per keyed member, such as
# `values = channels.value`: the program has its arrays end to end under its name
# and as they are under another (`_rk_emit_computed_cells!`). An assignment that
# reads the cells of a `@plate` output keeps its entries end to end.
_rk_read_cell_names(rk::RKBRMI) = _rk_read_cell_names(rk.plan, _rk_retained_program(rk).main.args)
_rk_read_cell_names(plan, statements) = _rk_plate_output_cell_names(plan, statements)
function _rk_read_cell_names(plan::_RKValuePlan, statements)
    cells = _rk_plate_output_cell_names(plan, statements)
    joined = Set{Symbol}(keys(cells))
    for assignment in _brm_statements(plan.assignments)
        _rk_computes_cells(assignment) || continue
        name = assignment.name
        if any(in(joined), assignment.dependencies)
            push!(joined, name)
            continue
        end
        i = findfirst(x -> Meta.isexpr(x, :(=), 2) && first(x.args) === name, statements)
        isnothing(i) && continue
        value = last(statements[i].args)
        # A second name is written as the first one.
        cells[name] = value isa Symbol ? get(cells, value, value) : last(value.args)
    end
    cells
end

function _brm_cut_draws(U, names; prefix)
    size(U, 1) == length(names) || throw(DimensionMismatch(
        "$prefix: the draws have $(size(U, 1)) rows; the model has " *
        "$(length(names)) coordinates (draws are columns)"))
    size(U, 2) > 0 || throw(ArgumentError("$prefix: no upstream draws"))
    Matrix{Float64}(U)
end

# A model's declarations by layout name (scoped `b_p_subject.tau`), with the
# positions of their coordinates.
function _brm_cut_entries(rk::RKBRMI, names)
    entries = Dict{Symbol,Vector{Int}}()
    for entry in rk.model.layout.entries
        root = string(entry.name)
        entries[entry.name] = [i for (i, n) in enumerate(names)
            if n === entry.name || startswith(string(n), root * ".")]
    end
    entries
end

# The coordinate check above catches shared blocks that the upstream plan
# split. A Student-t block, for instance, stays whole. In that case consult
# the predictors RKPPL found inactive when planning the two stages. Neither
# the draw nor the design values can decide whether a margin is upstream.
function _brm_cut_check_block_margins(upstream::RKBRMI, joint::RKBRMI; prefix)
    buckets = _rk_regression(upstream.plan).ranef_buckets
    isempty(buckets) && return
    inactive = _rk_regression(upstream.plan).inactive
    isempty(inactive) && return
    joint_inactive = _rk_regression(joint.plan).inactive
    for bucket in buckets
        any(m -> m.predictor ∉ inactive, bucket.margins) || continue
        downstream = unique(m.predictor for m in bucket.margins
            if m.predictor in inactive && m.predictor ∉ joint_inactive)
        isempty(downstream) && continue
        error("$prefix: the group block `$(bucket.label)` includes downstream " *
            "predictors $(join(downstream, ", ")). Pinning it would fix downstream " *
            "random effects at prior draws. A block whose margins split across " *
            "the stages is not supported yet.")
    end
end

# Draw `k` of one restored declaration: numeric arrays hold draws in their last
# axis, otherwise one array per draw.
_brm_cut_draw(v::AbstractVector{<:Number}, k) = v[k]
_brm_cut_draw(v::AbstractMatrix{<:Number}, k) = v[:, k]
_brm_cut_draw(v::AbstractVector{<:AbstractArray}, k) = v[k]

# Pins of draw `k`, by the scoped names RKPPL pins read (`b_p_subject.tau`).
function _brm_cut_pins(restored::NamedTuple, k; prefix="")
    pins = Pair{Symbol,Any}[]
    for (name, value) in pairs(restored)
        scoped = Symbol(prefix, name)
        value isa NamedTuple ? append!(pins, _brm_cut_pins(value, k; prefix=string(scoped, "."))) :
            push!(pins, scoped => _brm_cut_draw(value, k))
    end
    pins
end

function _brm_cut_joint_sources(joint_names, up_names, names; prefix)
    upstream = Dict(n => i for (i, n) in enumerate(up_names))
    downstream = Dict(n => i for (i, n) in enumerate(names))
    both = sort!(collect(intersect(keys(upstream), keys(downstream))))
    isempty(both) || error("$prefix: coordinates $both are in both the upstream and " *
        "the downstream model")
    map(joint_names) do n
        haskey(downstream, n) && return (:downstream, downstream[n])
        haskey(upstream, n) && return (:upstream, upstream[n])
        error("$prefix: the joint coordinate `$n` is in neither the upstream nor the " *
            "downstream model")
    end
end

function _brm_cut_assemble(sources, U, upstream_columns, downstream_columns)
    joint = Matrix{Float64}(undef, length(sources), length(downstream_columns))
    for (j, (k, d)) in enumerate(zip(upstream_columns, downstream_columns)),
            (i, (from, at)) in enumerate(sources)
        joint[i, j] = from === :upstream ? U[at, k] : d[at]
    end
    joint
end

_brm_cut_starts(::Nothing, names, U) = [zeros(length(names)) for _ in axes(U, 2)]
function _brm_cut_starts(start, names, U)
    length(start) == length(names) || throw(DimensionMismatch(
        "brm_cut_family: `start` has $(length(start)) entries; the conditionals have " *
        "$(length(names)) coordinates"))
    [collect(Float64, start) for _ in axes(U, 2)]
end
_brm_cut_features(U) = [U[:, k] for k in axes(U, 2)]

# Implemented by `BayesianRegressionModelsReactiveKernelsExt`.
function _rk_cut_lowering end
function _rk_cut_bind end
function _rk_build_plan end
function _rk_built_coordinate_names end
function _rk_cut_target end
function _rk_value_reader end
function _rk_likelihood_reader end
