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
    _brm_cut_check_block_margins(upstream, up_names, U; prefix)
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

For a prior-only model, pass a batch from [`rk_prior_draws`](@ref) to read
the same parameter realizations on the fit or its frozen design replays.

A draw's value of a `@plate` output has one entry per cell in the cell's own
shape, as the model reads it: after `out[i] = v`, `value[i]` is cell `i`'s
number, vector or matrix. `reduce(vcat, value)` concatenates vector cells.

Pass `submodel=(:sensors, key)` to read named fields returned by one keyed
component. Each draw then contains just that member's value. For an
unobserved member, a matrix of fitted draws can supply any field that reads
only record data and fitted coordinates, even if another field reads a
member-specific parameter that requires generation. For stochastic fields,
pass a batch from [`rk_generated_draws`](@ref) to reuse each member's sampled
parameters across separate reads and compatible frozen design replays.
"""
function rk_draw_values(rk::RKBRMI, U::AbstractMatrix, names; submodel=nothing)
    names = Tuple(Symbol.(names))
    U = _brm_cut_draws(U, _rk_layout_coordinate_names(rk); prefix="rk_draw_values")
    cells = _rk_plate_output_cell_names(rk)
    if isnothing(submodel)
        sources = map(name -> get(cells, name, name), names)
        return _rk_read_draw_columns(rk, U, names, sources, nothing)
    end
    axis, member = _brm_collection_member(brm_source(rk), submodel, :rk_draw_values)
    fields = _rk_collection_return_outputs(rk.plan, axis)
    missing = setdiff(names, keys(fields))
    isempty(missing) || throw(ArgumentError("rk_draw_values: member `$submodel` has no " *
        "returned graph value $(join(missing, ", ")); available fields: $(Tuple(keys(fields)))"))
    outputs = map(name -> fields[name], names)
    if all(in(keys(cells)), outputs)
        return _rk_read_draw_columns(rk, U, names, map(output -> cells[output], outputs), member)
    end
    readout = _rk_keyed_readout(rk)
    sources = map(output -> readout.cells[output], outputs)
    _rk_read_draw_columns(readout.backend, U, names, sources, member; readout, submodel)
end

function _rk_read_draw_columns(rk, U, names, sources, member; readout=nothing, submodel=nothing)
    ports = Tuple(unique(sources))
    values = if isnothing(readout)
        read = _rk_value_reader(rk, ports)
        [read(U[:, k]) for k in axes(U, 2)]
    else
        query = _rk_member_value_reader(readout, ports, member)
        map(eachcol(U)) do u
            # A field may index by the draw. Check its structural support at
            # that point before evaluating it. Filler slots must be unread.
            point = zeros(length(readout.coordinates))
            point[readout.fitted] = u
            needed = query.footprint(point)
            absent = needed === :whole ? readout.absent : intersect(readout.absent, needed)
            isempty(absent) || throw(ArgumentError("rk_draw_values: reading $names from member " *
                "`$submodel` requires generated draws for $(join(readout.coordinates[absent], ", ")). " *
                "Use rk_generated_draws(rk, U; seed)."))
            query.read(point)
        end
    end
    at(value) = isnothing(member) || !isnothing(readout) ? value : value[member]
    NamedTuple{names}(Tuple([at(v[source]) for v in values] for source in sources))
end

# A collection return can share its cell with a prior absent from the fitted
# density. Root the member returns in a separate graph. RK's query footprint
# identifies the packed coordinates the requested fields actually read.
function _rk_keyed_readout(rk::RKBRMI)
    _rk_once!(rk.prepared.readout) do
        roots = [first(axis.path) for axis in _brm_collection_axes(brm_source(rk))
            if !isempty(axis.path)]
        emitted = _rk_emit_ast(rk.plan; value_roots=roots)
        frozen = isnothing(rk.fitted) ? nothing : rk.fitted.frozen
        backend = _rk_backend_from_plan(parent(rk), rk.plan, brm_source(rk); emitted, frozen)
        coordinates = _rk_layout_coordinate_names(backend)
        positions = Dict(name => i for (i, name) in pairs(coordinates))
        fitted = [positions[name] for name in _rk_layout_coordinate_names(rk)]
        cells = _rk_plate_output_cell_names(backend)
        selected = Dict(source => gensym(source) for source in values(cells))
        (; backend, cells, selected, index=gensym(:member), generator=_RKOnce(), coordinates, fitted,
            absent=setdiff(eachindex(coordinates), fitted))
    end
end
function _rk_member_value_reader end

function rk_draw_values(rk::RKBRMI, draws::_RKPriorDraws, names; submodel=nothing)
    target = _rk_prior_values(rk)
    target.id == draws.binding_id || throw(ArgumentError(
        "rk_draw_values: generate the prior batch from this fit and use its frozen design replays"))
    rk_draw_values(target.backend, draws.points, names; submodel)
end

function rk_draw_values(rk::RKBRMI, draws::_RKGeneratedBatch, names; submodel=nothing)
    (; backend, points) = rk_generated_replay(rk, draws)
    rk_draw_values(backend, points, names; submodel)
end

"""
    rk_generated_replay(rk::RKBRMI, draws; response_cell_ranks=(;))

Return `(; backend, points)` for a batch from [`rk_generated_draws`](@ref).
Each column of `points` is a packed unconstrained draw for `backend`, including
the parameters of omitted responses. Use this pair with RK graph readers,
[`rk_design_binder`](@ref), or a posterior-predictive query on
[`rk_bound_plan`](@ref). A compatible frozen replay of the fit can reuse the
same batch. BRM supplies the cell rank for gathered responses and for a
response the fit observed with one array per plate index. When an opaque cell
calculation hides the rank of a response the fit did not observe, pass
`response_cell_ranks=(y=1,)` for a vector per plate index or `(y=2,)` for a
matrix. The predictive law supplies
each cell's dimensions on the current design. Prepare this backend once for
the design and pass its columns to the query.
"""
function rk_generated_replay(rk::RKBRMI, draws::_RKGeneratedBatch;
        response_cell_ranks::Union{NamedTuple,AbstractDict}=(;))
    rk.prepared.draw_binding === draws.binding || throw(ArgumentError(
        "rk_draw_values: use the generated batch on its fit or a compatible frozen design replay"))
    readout = _rk_generated_readout(rk)
    issetequal(readout.coordinates, draws.coordinates) || throw(DimensionMismatch(
        "rk_draw_values: the replay changes the generated parameter coordinates"))
    points = if readout.coordinates == draws.coordinates
        draws.points
    else
        positions = Dict(name => i for (i, name) in pairs(draws.coordinates))
        draws.points[[positions[name] for name in readout.coordinates], :]
    end
    backend = isempty(response_cell_ranks) ? readout.backend :
        _rk_ranked_replay(readout.backend, response_cell_ranks)
    (; backend, points)
end
function _rk_generated_points end
function _rk_ranked_replay end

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
_rk_plate_output_cell_names(plan::_RKHeldOutPlan, statements) =
    _rk_plate_output_cell_names(plan.parent, statements)
function _rk_plate_output_cell_names(plan::_RKValuePlan, statements)
    outputs = _rk_kernel_output_names(plan)
    cells = Dict{Symbol,Symbol}()
    for kernel in _rk_plan_kernels(plan)
        _rk_plate_output_cells!(cells, statements, kernel, outputs[kernel.name])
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

# A group block whose margins split across the stages: when stage 1 keeps a
# margin that no upstream likelihood reads, that margin is sampled from its
# prior there, and pinning the block would fix a downstream random effect at a
# prior draw. A margin is read when moving its standardized effects
# (`<block>.z.<level>.<margin>`) moves the upstream likelihood; an unread one
# leaves it bit-identical.
function _brm_cut_check_block_margins(upstream::RKBRMI, names, U; prefix)
    columns = Dict{Tuple{String,String},Vector{Int}}()
    for (i, n) in enumerate(names)
        parts = split(string(n), '.')
        k = findlast(==("z"), parts)
        (k === nothing || k == 1 || length(parts) != k + 2) && continue
        push!(get!(columns, (join(parts[1:k-1], '.'), parts[end]), Int[]), i)
    end
    isempty(columns) && return nothing
    likelihood = _rk_likelihood_reader(upstream)
    bases = (U[:, 1], size(U, 2) > 1 ? U[:, end] : U[:, 1] .+ 0.1)
    reference = map(likelihood, bases)
    unread = Dict{String,Vector{String}}()
    for ((block, margin), positions) in sort!(collect(columns))
        moved = any(eachindex(bases)) do b
            u = copy(bases[b]); u[positions] .+= 0.5
            likelihood(u) != reference[b]
        end
        moved || push!(get!(unread, block, String[]), margin)
    end
    isempty(unread) && return nothing
    error("$prefix: " * join(("the group block `$block` has margin(s) $(join(m, ", ")) " *
        "that no upstream likelihood reads" for (block, m) in sort!(collect(unread))), "; ") *
        ". Stage 1 samples them from their prior, so pinning the block would fix " *
        "downstream random effects at prior draws. A block whose margins split across " *
        "the stages is not supported yet.")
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
