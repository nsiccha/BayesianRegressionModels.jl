# What a device runner reads from and writes to a run's state, as plain data
# (`brm_svi_device_runner`). The runner names no BRM type and no field of the
# factors, so their layout stays BRM's own.

"""
    BayesianRegressionModels.brm_svi_unit_factor(q, i)

The variational factor of unit `i` as plain data. A structured unit, whose
covariance is `Diagonal(exp.(2 .* log_scale)) + loading * loading'`, gives
`(; structured=true, log_scale, loading)`. Every other unit gives
`(; structured=false, precision, root)`, where `root` is the lower Cholesky
factor of `precision`. A unit without coordinates gives two 0 × 0 matrices.

`q` is a run's factor `run.q`, the carried units `problem.prior.units` of a
streaming fit, or any named tuple with the unit fields of either, including
views of some units, where `i` counts within the view. The arrays are the
state's own, not copies. Treat them as read-only.

The running average of a polishing run holds a dense unit's covariance where
this function reads a precision. Read the average from
[`BayesianRegressionModels.brm_svi_state`](@ref).
"""
brm_svi_unit_factor(q, i) = _brm_svi_unit_factor(q.Λ[i], q.U[i])
_brm_svi_unit_factor(Λ::_BRMSVIUnitPrecision, U) =
    (; structured=true, log_scale=Λ.factor.ρ, loading=Λ.factor.Β)
_brm_svi_unit_factor(Λ::AbstractMatrix, U) = (; structured=false, precision=Λ, root=U)

# ── The parts of a state ─────────────────────────────────────────────────────
#
# `brm_svi_state` and `brm_svi_set_state!` walk one description of the run, so
# what one returns the other writes. Its leaves are arrays of the run and the
# places below. `_brm_svi_part` copies a leaf out, `_brm_svi_check_part`
# compares a value with it, and `_brm_svi_set_part!` writes the value in place.

# One array per unit. The state holds them in one array, the unit axis last.
struct _BRMSVIStackedPart{A}
    arrays::Vector{A}
end
# One vector per unit, of any length. The state holds them end to end.
struct _BRMSVIJoinedPart
    vectors::Vector{Vector{Float64}}
end
# One number, or one number per unit, in a field of a mutable object.
struct _BRMSVINumberPart{T}
    owner::T
    name::Symbol
end
struct _BRMSVINumbersPart{T}
    owners::Vector{T}
    name::Symbol
end
# An Adam moment of the globals: one entry per parameter, and from the first
# scale-relative step on one more per rank column.
struct _BRMSVIMomentPart
    values::Vector{Float64}
    parameters::Int
    rank::Int
    whiten::Bool
end

_brm_svi_part(::Nothing) = nothing
_brm_svi_part(x::Bool) = x
_brm_svi_part(x::AbstractArray) = Array(x)
_brm_svi_part(p::NamedTuple) = map(_brm_svi_part, p)
_brm_svi_part(p::_BRMSVIStackedPart) = stack(p.arrays)
_brm_svi_part(p::_BRMSVIJoinedPart) = reduce(vcat, p.vectors; init=Float64[])
_brm_svi_part(p::_BRMSVINumberPart) = getproperty(p.owner, p.name)
_brm_svi_part(p::_BRMSVINumbersPart) = [getproperty(o, p.name) for o in p.owners]
function _brm_svi_part(p::_BRMSVIMomentPart)
    n = length(p.values)
    _brm_svi_check_moment(p, n, "the run's global Adam moment")
    p.whiten && n == p.parameters ? vcat(p.values, zeros(p.rank)) : copy(p.values)
end

_brm_svi_check_moment(p::_BRMSVIMomentPart, n, name) =
    n == p.parameters || n == p.parameters + p.rank || throw(DimensionMismatch(
        "SVI state: $name has $n entries. The global factor needs $(p.parameters), " *
        "or $(p.parameters + p.rank) with its rank directions"))

_brm_svi_part_size(x::AbstractArray) = size(x)
_brm_svi_part_size(p::_BRMSVIStackedPart) = (size(first(p.arrays))..., length(p.arrays))
_brm_svi_part_size(p::_BRMSVIJoinedPart) = (sum(length, p.vectors; init=0),)
_brm_svi_part_size(p::_BRMSVINumbersPart) = (length(p.owners),)

function _brm_svi_check_part(p, x, name)
    x isa AbstractArray && size(x) == _brm_svi_part_size(p) || throw(DimensionMismatch(
        "brm_svi_set_state!: $name must be an array of size $(_brm_svi_part_size(p)), got " *
        (x isa AbstractArray ? "size $(size(x))" : "$(typeof(x))")))
    nothing
end
_brm_svi_check_part(::Nothing, x, name) = x === nothing || throw(ArgumentError(
    "brm_svi_set_state!: the run has no $name, so it must be `nothing`"))
_brm_svi_check_part(p::Bool, x, name) = x === p || throw(ArgumentError(
    "brm_svi_set_state!: $name is $p in the run, got $(repr(x))"))
_brm_svi_check_part(::_BRMSVINumberPart, x, name) = x isa Real || throw(ArgumentError(
    "brm_svi_set_state!: $name must be a number, got $(typeof(x))"))
function _brm_svi_check_part(p::_BRMSVIMomentPart, x, name)
    x isa AbstractVector || throw(ArgumentError(
        "brm_svi_set_state!: $name must be a vector, got $(typeof(x))"))
    _brm_svi_check_moment(p, length(x), name)
end
function _brm_svi_check_part(p::NamedTuple, x, name)
    x isa NamedTuple || throw(ArgumentError("brm_svi_set_state!: $name must be a named tuple " *
        "with the fields $(join(keys(p), ", ")), got $(typeof(x))"))
    issetequal(keys(p), keys(x)) || throw(ArgumentError("brm_svi_set_state!: $name must have " *
        "the fields $(join(keys(p), ", ")), got $(join(keys(x), ", "))"))
    foreach(k -> _brm_svi_check_part(p[k], x[k], "$name.$k"), keys(p))
end

_brm_svi_set_part!(::Union{Nothing,Bool}, x) = nothing
_brm_svi_set_part!(p::AbstractArray, x) = copyto!(p, x)
_brm_svi_set_part!(p::NamedTuple, x) = foreach(k -> _brm_svi_set_part!(p[k], x[k]), keys(p))
_brm_svi_set_part!(p::_BRMSVIStackedPart, x) =
    foreach(copyto!, p.arrays, eachslice(x; dims=ndims(x)))
function _brm_svi_set_part!(p::_BRMSVIJoinedPart, x)
    start = firstindex(x)
    for v in p.vectors
        copyto!(v, firstindex(v), x, start, length(v))
        start += length(v)
    end
end
_brm_svi_set_part!(p::_BRMSVINumberPart, x) = setproperty!(p.owner, p.name, x)
_brm_svi_set_part!(p::_BRMSVINumbersPart, x) =
    foreach((o, v) -> setproperty!(o, p.name, v), p.owners, x)
_brm_svi_set_part!(p::_BRMSVIMomentPart, x) = copyto!(resize!(p.values, length(x)), x)

# What the units of one group must share to have their arrays stacked.
function _brm_svi_unit_shape(q, i)
    f = brm_svi_unit_factor(q, i)
    centering = _brm_svi_centering_dimension(q, i)
    coupling = _brm_svi_coupling(q)
    (; coordinates=length(q.M[i]), structured_rank=f.structured ? size(f.loading, 2) : nothing,
       centering=centering == 0 ? nothing : centering,
       coupling=coupling === nothing || isempty(coupling.V[i]) ? nothing : size(coupling.V[i]))
end

function _brm_svi_check_groups(q, groups)
    seen = falses(length(q.M))
    for ids in groups
        isempty(ids) && throw(ArgumentError("SVI state: a group of units is empty"))
        for i in ids
            checkbounds(Bool, seen, i) || throw(ArgumentError(
                "SVI state: there is no unit $i, the run has $(length(seen)) units"))
            seen[i] && throw(ArgumentError("SVI state: unit $i appears twice in the groups"))
            seen[i] = true
            a, b = _brm_svi_unit_shape(q, first(ids)), _brm_svi_unit_shape(q, i)
            a == b || throw(ArgumentError("SVI state: units $(first(ids)) and $i are in one " *
                "group but differ in shape: $a and $b"))
        end
    end
    nothing
end

# One group's parts. A structured unit's precision and root share one factor.
function _brm_svi_unit_parts(run, ids)
    q, average, shape = run.q, run.average, _brm_svi_unit_shape(run.q, first(ids))
    stacked(f) = _BRMSVIStackedPart([f(i) for i in ids])
    numbers(opts, name) = _BRMSVINumbersPart(opts, name)
    structured = shape.structured_rank !== nothing
    scales(q) = (; structured, log_scale=stacked(i -> brm_svi_unit_factor(q, i).log_scale),
        loading=stacked(i -> brm_svi_unit_factor(q, i).loading))
    factor = structured ? scales(q) :
        (; structured, precision=stacked(i -> q.Λ[i]), root=stacked(i -> q.U[i]))
    adam = if structured
        opts = [q.unit_opt[i] for i in ids]
        (; moment=stacked(i -> q.unit_opt[i].m), variance=stacked(i -> q.unit_opt[i].v),
           count=numbers(opts, :t), clipped=numbers(opts, :clipped))
    end
    centering = if shape.centering !== nothing
        h = q.centering
        opts = [h.opt[i] for i in ids]
        (; logits=stacked(i -> h.x[i]),
           adam=(; moment=stacked(i -> h.opt[i].m), variance=stacked(i -> h.opt[i].v),
                count=numbers(opts, :t), rate=numbers(opts, :lr)))
    end
    coupling = if shape.coupling !== nothing
        h = q.coupling
        scaled = _brm_svi_coupling_scaled(h)
        (; loading=stacked(i -> h.V[i]), noise=scaled ? stacked(i -> h.noise[i]) : nothing,
           updates=scaled ? view(h.updates, ids) : nothing)
    end
    averaged = if average !== nothing
        (; mean=stacked(i -> average.M[i]),
           # `_brm_svi_average_start`: a dense unit's `Λ` holds a covariance here.
           factor=structured ? scales(average) :
               (; structured, covariance=stacked(i -> average.Λ[i])),
           coupling=coupling === nothing ? nothing : stacked(i -> average.coupling.V[i]))
    end
    (; mean=stacked(i -> q.M[i]), factor, adam, centering, coupling,
       entropy=view(run.unit_entropy, ids), average=averaged,
       averaged_through=view(run.averaged_through, ids))
end

_brm_svi_site_parts(::Nothing) = nothing
_brm_svi_site_parts(s::_BRMSVISites) = (; precision=_BRMSVIJoinedPart(s.precision),
    pull=_BRMSVIJoinedPart(s.pull), s.seen, s.precision_sum, s.pull_sum)
_brm_svi_site_parts(::_BRMSVICollapsedSites) = throw(ArgumentError(
    "SVI state: collapsed sparse globals require device=:cpu"))

function _brm_svi_state_parts(run, groups; whiten=false)
    q, opt, average = run.q, run.adam, run.average
    _brm_svi_check_groups(q, groups)
    moment(x) = _BRMSVIMomentPart(x, 2length(q.μ) + length(q.Β), size(q.Β, 2), whiten)
    globals = (; mean=q.μ, log_scale=q.ρ, loading=q.Β,
        adam=(; moment=moment(opt.m), variance=moment(opt.v),
            count=_BRMSVINumberPart(opt, :t), clipped=_BRMSVINumberPart(opt, :clipped)),
        entropy_sum=_BRMSVINumberPart(run, :entropy_sum),
        average=average === nothing ? nothing :
            (; mean=average.μ, log_scale=average.ρ, loading=average.Β))
    (; globals, units=[_brm_svi_unit_parts(run, ids) for ids in groups],
       sites=_brm_svi_site_parts(run.sites))
end

_brm_svi_all_units(run) = (eachindex(run.q.M),)

"""
    BayesianRegressionModels.brm_svi_state(run; groups, whiten=false)

The numerical state a device runner advances, as plain data in new memory.
[`BayesianRegressionModels.brm_svi_set_state!`](@ref) writes it back.

`groups` is a list of lists of unit indices. The units of one group must have
equal shapes: coordinates, structured rank, centering controls and coupling
matrix. The default is one group with all units. Units in no group are left
out. The result is `(; globals, units, sites)`. A part the run does not have
is `nothing`.

- `globals` holds `mean`, `log_scale`, `loading`, `entropy_sum` (the running
  sum of the units' entropies), `adam` with `moment`, `variance`, `count` and
  `clipped`, and `average` with `mean`, `log_scale` and `loading`.
- `units[k]` holds the units of `groups[k]`, in that order along the last axis
  of every array:
  - `mean`, and `factor` with the fields of
    [`BayesianRegressionModels.brm_svi_unit_factor`](@ref);
  - `adam`, a structured unit's own `moment`, `variance`, `count` and
    `clipped`, `nothing` for a dense unit;
  - `centering` with the controls' `logits` and their `adam` (`moment`,
    `variance`, `count`, `rate`), `nothing` for units without controls;
  - `coupling` with `loading`, `noise` (each coupled row's mean square update)
    and `updates`, `nothing` for units without coupled rows. `noise` and
    `updates` are `nothing` on a checkpoint older than them;
  - `entropy` and `averaged_through`, one number per unit;
  - `average` with `mean`, `factor` and the `coupling` loadings. The factor of
    a dense unit is `(; structured=false, covariance)`.
- `sites` holds `precision` and `pull` with the units' entries end to end, in
  the order of `problem.sites.entries`, one `seen` flag per unit, and the
  totals `precision_sum` and `pull_sum` per slot. They do not depend on
  `groups`.

The averages are there while polishing. The global moments have one entry per
parameter of `[mean; log_scale; vec(loading)]`. With `whiten=true` they also
have one entry per rank column, which are zeros if the run has none yet. Pass
the iteration control `whiten`.
"""
function brm_svi_state(run; groups=_brm_svi_all_units(run), whiten=false)
    parts = _brm_svi_state_parts(run, groups; whiten)
    (; globals=_brm_svi_part(parts.globals), units=map(_brm_svi_part, parts.units),
       sites=_brm_svi_part(parts.sites))
end

"""
    BayesianRegressionModels.brm_svi_set_state!(run, state; groups)

Write a `state` of the form [`BayesianRegressionModels.brm_svi_state`](@ref)
returns into `run`, with the same `groups`. Units in no group keep their
values. The values are copied into the arrays the run already has. The global
Adam moments take the length of the given ones. Every part is compared with
the run before the first is written, and a missing part, an additional one or
one of another size throws. Returns `run`.
"""
function brm_svi_set_state!(run, state; groups=_brm_svi_all_units(run))
    parts = _brm_svi_state_parts(run, groups)
    issetequal(keys(state), keys(parts)) || throw(ArgumentError(
        "brm_svi_set_state!: a state has the fields globals, units and sites, got $(keys(state))"))
    length(state.units) == length(parts.units) || throw(DimensionMismatch(
        "brm_svi_set_state!: the state has $(length(state.units)) groups of units, " *
        "`groups` has $(length(parts.units))"))
    _brm_svi_check_part(parts.globals, state.globals, "globals")
    length(state.globals.adam.moment) == length(state.globals.adam.variance) ||
        throw(DimensionMismatch("brm_svi_set_state!: globals.adam.moment and " *
            "globals.adam.variance differ in length"))
    foreach((k, p, x) -> _brm_svi_check_part(p, x, "units[$k]"),
        eachindex(parts.units), parts.units, state.units)
    _brm_svi_check_part(parts.sites, state.sites, "sites")
    _brm_svi_set_part!(parts.globals, state.globals)
    foreach(_brm_svi_set_part!, parts.units, state.units)
    _brm_svi_set_part!(parts.sites, state.sites)
    run
end

"""
    BayesianRegressionModels.brm_svi_record_iterate!(history, record)

Count one update of an iterate history, `run.sampling.stationarity.globals` or
`run.sampling.stationarity.units[i]`, and store `record` unless the history's
thinning leaves this update out. A record holds the mean, then the marginal
log standard deviations, and for a unit its centering controls and its
coupling loadings in column-major order. Its length must be the history's,
otherwise this throws a `DimensionMismatch` and counts nothing. Returns
`history`.
"""
function brm_svi_record_iterate!(history, record)
    n = size(history.values, 1)
    length(record) == n || throw(DimensionMismatch(
        "brm_svi_record_iterate!: the history's records have $n entries, got $(length(record))"))
    slot = _brm_svi_iterate_slot!(history)
    slot === nothing || copyto!(slot, record)
    history
end

# The parts of the runner's problem that come from the run and its controls. The
# iteration's own controls (`_brm_svi_iteration_controls`) read the same helpers.
function _brm_svi_device_problem(t, run::_BRMSVIRun, c)
    h = _brm_svi_coupling(run.q)
    merge(_brm_svi_device_problem(t, run.sites), (;
        unit_curvature=_brm_svi_unit_curvature_mode(c), unit_reoptimize=_brm_svi_unit_reoptimize(c),
        coupling=h === nothing ? nothing : (; h.step, h.rows, h.columns),
        adam=(; beta1=run.adam.β1, beta2=run.adam.β2)))
end

# The centering plan's fields and the two log scales of the HSGP scale rule.
_brm_svi_device_centering(::Nothing) = nothing
_brm_svi_device_centering(plan::P) where {P} =
    (; NamedTuple{fieldnames(P)}(ntuple(k -> getfield(plan, k), fieldcount(P)))...,
       log_scale_floor=_ADAPTIVE_HSGP_LOG_SCALE_FLOOR, log_scale_exact=_ADAPTIVE_HSGP_LOG_SCALE_EXACT)
