# src/rk_adaptive_centering.jl — adaptive partial centring of RKBRMI random
# effects under WarmupHMC (snag rkbrmi-has-no-ce-3158a399).
#
# RKBRMI emits every random effect non-centred: a block's standardized draws
# `<draws>.z.<g>.<k>`, its scales `<draws>.tau.<k>` (or `<draws>.tau_<k>`) and
# its correlation factor `<draws>.L.<m>`. Those unconstrained values are the
# ones the SBBRMI emission samples (the coordinate transport pairs them by
# `:identity`, `:exp` and `:cholesky`, a permutation): a scale coordinate is
# its log, and a factor coordinate Stan's `cholesky_factor_corr` free value.
# So the ordinary random-effect map of `adaptive_centering_problem` applies to
# an RK log density unchanged once its blocks name RK positions. This file
# builds those blocks and their hierarchical locations from RK's own coordinate
# records and layout, with no SBBRMI emission or Stan compile; the WarmupHMC
# extension wraps `rk_logdensity_problem(rk; ad_backend)` with them.

# Read the same block recipes inside a record component. Its local names
# index the parent vector, and its fitted values are columns of the parent's
# graph. Only the block labels carry a scope: the coordinate names themselves
# remain exactly the ones returned by RK.
struct _RKAdaptiveMember
    component::Symbol
    index::Int
    plan::_RKValuePlan
    parent::Any
    # What a replay reads `parent`'s rows with (`_rk_member_replay`), or `nothing`.
    replay::Union{Nothing,_BRMFrozenReplay}
    records::Vector{Any}
    pos::Dict{String,Int}
    fitted_names::Dict{Symbol,Symbol}
    fitted::Dict{Symbol,Any}
    backend::RKBRMI
end

_rk_adaptive_label(@nospecialize(rk::RKBRMI), name) = name
_rk_adaptive_label(m::_RKAdaptiveMember, name) = Symbol(m.component, ".", m.index, ".", name)
_rk_adaptive_draws(@nospecialize(rk::RKBRMI), z) = z
_rk_adaptive_draws(m::_RKAdaptiveMember, z) = Symbol(m.component, ".", z, ".", m.index)
Base.@nospecializeinfer _rk_adaptive_inventory(@nospecialize(rk::RKBRMI)) =
    _rk_coordinate_records(rk; adaptive=true)
_rk_adaptive_inventory(m::_RKAdaptiveMember) = m.records

# A replay can omit training levels. Read the tables that actually size the
# member draws in the bound program, just as a top-level replay does.
function _rk_adaptive_member_records(records, tables, i)
    isempty(tables) && return records
    map(records) do r
        if r.kind in (:ranef, :r2d2_ranef)
            levels = get(tables, _rk_adaptive_binding(r), nothing)
            levels === nothing || return (; r..., fitted_levels=levels[i])
        elseif r.kind === :hsgp && r.grouped
            levels = get(tables, r.declaration, nothing)
            levels === nothing || return (; r..., levels=levels[i])
        end
        r
    end
end

# RK packs each plate index before the element indices of the local
# declaration. Split the whole layout once, including a ragged plate's
# scalar hyperparameters (where the index is the only one).
Base.@nospecializeinfer function _rk_adaptive_members(@nospecialize(rk), pos=nothing)
    members = _RKAdaptiveMember[]
    ranges = Dict{Symbol,UnitRange{Int}}()
    fitted = Dict{Symbol,Any}()
    bound = nothing
    for r in _rk_adaptive_inventory(rk)
        r.kind === :cell_component && !isempty(r.member_adaptive) || continue
        bound === nothing && (bound = rk_bound_data(rk))
        tables = Dict(t.block => bound[t.level_set] for t in r.member_levels
                      if haskey(bound, t.level_set))
        first_member = length(members) + 1
        for (i, own) in pairs(r.member_adaptive)
            records = _rk_adaptive_member_records(own.coordinates, tables, i)
            push!(members, _RKAdaptiveMember(r.declaration, i, r.member_plans[i],
                own.source, own.replay, records, Dict{String,Int}(), r.member_fits, fitted, rk))
        end
        ranges[r.declaration] = first_member:length(members)
    end
    (isempty(members) || pos === nothing) && return members
    for (name, j) in pos
        path = split(name, '.'; limit=2)
        length(path) == 2 || continue
        indices = get(ranges, Symbol(first(path)), nothing)
        indices === nothing && continue
        scoped = _brm_transport_scoped(Symbol(last(path)))
        scoped === nothing && continue
        declaration, index = scoped
        isempty(index) && continue
        first(index) in eachindex(indices) || error(
            "BRM adaptive centering: coordinate `$name` has no matching record member.")
        member = members[indices[first(index)]]
        key = length(index) == 1 ? String(declaration) :
            string(declaration, ".", join(Base.tail(index), "."))
        member.pos[key] = j
    end
    members
end

# All readers of an adaptive map use the same coordinate order. On a sparse
# Laplace target the names, support transforms and bounds are the retained
# entries of the model's layout, and positions index the outer vector.
struct _RKAdaptiveLayout
    names::Vector{String}
    pos::Dict{String,Int}
    transforms::Vector{Symbol}
    bounds::Vector{Union{Nothing,Tuple{Float64,Float64}}}
    members::Vector{_RKAdaptiveMember}
end

_rk_adaptive_layout(@nospecialize(rk::RKBRMI), layout::_RKAdaptiveLayout) = layout
Base.@nospecializeinfer function _rk_adaptive_layout(@nospecialize(rk::RKBRMI),
        unc_names, population=nothing)
    names = [String(n) for n in unc_names]
    transforms = _rk_layout_coordinate_transforms(rk; centering=true)
    bounds = _rk_adaptive_scale_bounds(rk, transforms)
    if !isnothing(population)
        transforms = transforms[population]
        bounds = bounds[population]
    end
    length(names) == length(transforms) || error(
        "BRM adaptive centering on RKBRMI: `unc_names` has $(length(names)) ",
        "entries for a layout of $(length(transforms)) coordinates.")
    pos = Dict(n => i for (i, n) in enumerate(names))
    _RKAdaptiveLayout(names, pos, transforms, bounds, _rk_adaptive_members(rk, pos))
end

# A record's draws root: `b_g` of `b_g.z`.
function _rk_adaptive_binding(record)
    z = String(record.z)
    Symbol(endswith(z, ".z") ? z[1:end-2] : z)
end

# The RK random-effect records adaptive centring reads, in emission order:
# ordinary and stratified blocks, and the adaptive-only records of
# multi-membership (`:mm_ranef`) and R2D2-scaled (`:r2d2_ranef`) blocks.
Base.@nospecializeinfer _rk_adaptive_records(@nospecialize(rk)) =
    [r for r in _rk_adaptive_inventory(rk)
     if r.kind in (:ranef, :stratified_ranef, :mm_ranef, :r2d2_ranef)]

# A record's grouping levels, the rows of its draws `z`: a multi-membership
# block's are the joint levels of its member columns (`levels(vcat(...))`).
_rk_adaptive_multi(record) =
    record.kind === :mm_ranef || get(record, :form, :plain) === :mm
Base.@nospecializeinfer function _rk_adaptive_levels(@nospecialize(rk), record)
    haskey(record, :fitted_levels) && return collect(record.fitted_levels)
    _rk_adaptive_multi(record) ?
        _rk_grouping_levels(vcat(_rk_fit_role_columns(getfield(rk, :plan), record.group)...)) :
        _rk_ranef_record_levels(rk, record)
end

# A block's levels and the layout positions of its standardized draws
# `<z>.<g>.<k>` (`K x G`), or `nothing` for a block with no sampler coordinate
# (no observed likelihood reaches it). The layout must hold exactly `G` rows.
Base.@nospecializeinfer function _rk_adaptive_effects(@nospecialize(rk), record, pos)
    K = length(record.margins)
    levels = _rk_adaptive_levels(rk, record)
    G = length(levels)
    z = String(record.z)
    z_names = [string(z, ".", g, ".", k) for k in 1:K, g in 1:G]
    all(n -> !haskey(pos, n), z_names) && return nothing
    # A fitted member can also contain generated blocks. Only blocks
    # in the sampler layout need a centering map.
    haskey(record, :level_correlation) && _rk_adaptive_refuse(record,
        "correlates the levels of its grouping (`gr(g; cor=...)`); per-level " *
        "centring of such a block is not implemented on either backend.")
    haskey(pos, string(z, ".", G + 1, ".1")) && error(
        "BRM adaptive centering on RKBRMI: block `$(_rk_adaptive_binding(record))` ",
        "has more rows of draws in the RK layout than its $G grouping levels.")
    levels, reshape(_rk_adaptive_positions(pos, vec(z_names), record,
        "standardized-draw"), K, G)
end

_rk_adaptive_refuse(record, why) = error(
    "BRM adaptive centering on RKBRMI: random-effect block over ",
    "`$(record.group)`", isnothing(record.id) ? "" : " (`|$(record.id)|`)",
    " with margins $(record.margins) ", why, " Sample it with ",
    "`SBBRMI(brmi)` and `adaptive_centering_problem(sb, …)`, or without ",
    "adaptive centering; refusing rather than leaving it silently fixed.")

# The layout position of each name, or an error naming the missing ones.
function _rk_adaptive_positions(pos, names, record, role)
    out = [get(pos, n, 0) for n in names]
    missing = names[out .== 0]
    isempty(missing) || error(
        "BRM adaptive centering on RKBRMI: block `$(_rk_adaptive_binding(record))` ",
        "expects $role coordinates the RK layout does not have: ",
        join(missing, ", "), ". `unc_names` must be the RKBRMI's layout ",
        "coordinate names (`rk_logdensity_problem`'s position order).")
    out
end

"""
    adaptive_centering_blocks(rk::RKBRMI, unc_names=<the RK layout names>)

The random-effect blocks of an [`RKBRMI`](@ref) for adaptive partial centring,
with indices that are positions of `rk_logdensity_problem(rk; ad_backend)`'s
unconstrained vector. Every block is compiled non-centred (`target_c = 0`):
`effects[k, g]` is the standardized draw of term `k`, level `g`, and
`cholesky_free` its correlation factor's free coordinates. `ranef.binding` is
the block's RK draws declaration (`b_g` of `b_g.z.1.1`), `ranef.levels` its
grouping's levels in RK's row order of `z`.

For a record component such as `curves[e.id] ~ trend(e)`, each member's
random effects have their own blocks. The binding includes the plate declaration
and the one-based member position within that plate. Positions in `effects`
and the scale coordinates still index the full model vector.

A Gaussian block whose scales are each sampled as `exp` of a coordinate (a zero
lower bound, unbounded above) is an [`AdaptiveCenteringBlock`](@ref):
`log_scales` are those coordinates. Every other covered block is an
[`R2D2AdaptiveCenteringBlock`](@ref), as on SBBRMI: term `k`'s log scale is a
function of the unconstrained vector that reads, never transforms, its inputs:

- a bounded scale (`Uniform(a, b)`, `truncated(...; lower, upper)`) is the log
  of its RK constrained value, `lo + exp(u)` or `lo + (hi - lo) * logistic(u)`;
- a known scale (`sd(lp, g[, coefficient]) = value`) is the constant
  `log(value)`, and a known correlation (`cor(:, g) = R`) the constant factor
  `cholesky_known`, with no Cholesky coordinates;
- a Student-t block (`ranef(:, g) ~ TDist(nu)`) scales level `g`'s factor by
  `sqrt(w[g])`, its mixing weight, read through `mixing[g]` (the coordinate
  `<draws>.w.<g>`, `log w[g]`).

A stratified `gr(g, by=b)` block is one block per stratum of `b`, in RK's
stratum order: each holds the stratum's groups and reads the stratum's own
scales and factor, as [`adaptive_centering_blocks`](@ref) does for an SBBRMI.
Covered groupings: one grouping column or a shared `|ID|` bucket's joint
columns, scalar or correlated, `||` blocks included.

A fitted block whose levels are correlated (`gr(g; cor=...)`) raises, as on SBBRMI.
HSGP basis weights, `car`, `cdar` and `gmrf` fields, cell latents and
completions are not random-effect blocks and are not returned here; the
wrapper adapts HSGP basis weights, grouped HSGP level cells under
`hsgp_levels = true`, and `car` and `cdar` cells under `fields = true`, as cells
of their own ([`adaptive_centering_cells`](@ref)).
"""
Base.@nospecializeinfer function adaptive_centering_blocks(@nospecialize(rk::RKBRMI),
        unc_names=_rk_layout_coordinate_names(rk))
    layout = _rk_adaptive_layout(rk, unc_names)
    out = AbstractAdaptiveCenteringBlock[]
    _rk_adaptive_blocks!(out, rk, layout, layout.pos)
    for member in layout.members
        _rk_adaptive_blocks!(out, member, layout, member.pos)
    end
    _rk_check_adaptive_blocks(out)
end

Base.@nospecializeinfer function _rk_adaptive_blocks!(out, @nospecialize(rk), layout, pos)
    (; names, transforms, bounds) = layout
    # Read the retained program once if any joint budget uses a computed
    # reference. A direct scale only needs the layout.
    source = Ref{Union{Nothing,_RKScaleSource}}(nothing)
    for record in _rk_adaptive_records(rk)
        if record.kind === :stratified_ranef
            append!(out, _rk_adaptive_stratified_blocks(rk, record, pos, bounds))
            continue
        end
        found = _rk_adaptive_effects(rk, record, pos)
        isnothing(found) && continue
        levels, effects = found
        K, G = size(effects)
        if record.kind === :r2d2_ranef
            push!(out, _rk_adaptive_r2d2_block(rk, record, levels, effects, pos,
                transforms, bounds, names, source))
            continue
        end
        # A known-value block names its sampled scales only (`nothing` at a
        # known margin) and records the known values (`known_scales`, and a
        # known correlation's matrix `known_cor`, which samples no factor).
        known = get(record, :known_scales, ntuple(_ -> nothing, K))
        scale_names = isnothing(record.scales) ?
            [string(record.scale, ".", k) for k in 1:K] :
            [isnothing(s) ? nothing : String(s) for s in record.scales]
        findall(!isnothing, known) == findall(isnothing, scale_names) ||
            error("BRM adaptive centering on RKBRMI: block ",
                "`$(_rk_adaptive_binding(record))` records known scales ",
                "$(known) that do not complement its sampled scales ",
                "$(record.scales).")
        scales = Union{Nothing,Int}[isnothing(n) ? nothing :
            only(_rk_adaptive_positions(pos, [n], record, "scale")) for n in scale_names]
        cholesky_free = isnothing(record.L) ? Int[] :
            _rk_adaptive_positions(pos,
                [string(record.L, ".", m) for m in 1:(K * (K - 1)) ÷ 2],
                record, "Cholesky")
        known_cor = get(record, :known_cor, nothing)
        ranef = RanefBlock(_rk_adaptive_label(rk, _rk_adaptive_binding(record)),
            K == 1 ? :rk_ranef_scalar : :rk_ranef_correlated, record.group,
            record.id, nothing, levels, K, G, _rk_adaptive_draws(rk, record.z), true, false)
        # A Student-t block also draws one mixing weight per level,
        # `w ~ InverseGamma(nu / 2, nu / 2)`, sampled as `log w`.
        mixing = haskey(record, :mixing) ?
            _rk_adaptive_exp_positions(pos, transforms,
                [string(record.mixing, ".", g) for g in 1:G], record, "mixing-weight") :
            Int[]
        push!(out, _rk_adaptive_block(ranef, effects, cholesky_free, scales, known,
            known_cor, mixing, bounds, record, names))
    end
    out
end

function _rk_check_adaptive_blocks(out)
    claimed = Int[]
    for block in out
        append!(claimed, vec(block.effects), block.cholesky_free)
        block isa AdaptiveCenteringBlock && append!(claimed, block.log_scales)
    end
    allunique(claimed) || error(
        "BRM adaptive centering on RKBRMI: random-effect blocks claim overlapping ",
        "layout coordinates; refusing an ambiguous transform.")
    # The map's triangular Jacobian assumes no block's scale (or weight) reads a
    # coordinate the map rewrites.
    effects = Set{Int}(Iterators.flatten(vec(b.effects) for b in out))
    for block in out
        block isa R2D2AdaptiveCenteringBlock || continue
        isdisjoint(_adaptive_read_coordinates(block), effects) || error(
            "BRM adaptive centering on RKBRMI: block `$(block.ranef.binding)` ",
            "derives its scale from a random-effect coordinate this transform ",
            "rewrites; refusing an inexact transform.")
    end
    out
end

# A whole-predictor budget leaves `tau_bsv * sqrt(1 - R2)` for the
# residual group margin. Under `sd(...) ~ r2d2(...)`, margin `k`'s scale
# is `reference * sqrt(phi[entry] * R2 / (1 - R2))` (`brm_r2d2m2_scale`, unit
# variance), so its log is linear in log-atoms of RK coordinates:
# `log(reference)` (including a derived scale shared with a population
# coefficient), `(log R2 - log(1 - R2)) / 2` (`R2` sampled on `(0, 1)`) and
# `log(phi[entry]) / 2` (RK's simplex, Stan's transform since ReactiveKernelsPPL
# 0.1.377). A margin a partial ICC
# statement leaves unaddressed samples its own scale (`free`).
function _rk_adaptive_r2d2_block(rk, record, levels, effects, pos, transforms,
                                 bounds, names, source)
    K, G = size(effects)
    binding = _rk_adaptive_label(rk, _rk_adaptive_binding(record))
    coordinate(name, role) = only(_rk_adaptive_positions(pos, [String(name)], record, role))
    function scale_atom!(linear, bounded, i)
        b = bounds[i]
        isnothing(b) && _rk_adaptive_refuse(record, "derives its scale from " *
            "`$(names[i])`, which RK samples under the transform " *
            "`$(repr(transforms[i]))`, not as a positive scale.")
        b == (0.0, Inf) ? push!(linear, (1.0, i)) : push!(bounded, (1.0, i, b...))
    end
    scales = map(record.r2d2) do spec
        linear = Tuple{Float64,Int}[]
        unit = Tuple{Float64,Float64,Int}[]
        simplex = _AdaptiveSimplexLog[]
        bounded = Tuple{Float64,Int,Float64,Float64}[]
        constant = 0.0
        if haskey(spec, :free)
            scale_atom!(linear, bounded, coordinate(spec.free, "scale"))
        else
            reference = spec.reference
            if reference isa Real
                reference > 0 || _rk_adaptive_refuse(record,
                    "has the reference scale $(reference), which is not positive.")
                constant += log(Float64(reference))
            elseif reference isa Symbol && haskey(pos, String(reference))
                scale_atom!(linear, bounded, pos[String(reference)])
            elseif reference isa Symbol &&
                    get(rk.plan.columns, reference, nothing) isa Real
                constant += log(Float64(rk.plan.columns[reference]))
            elseif rk isa RKBRMI && reference isa Symbol
                if isnothing(source[])
                    source[] = _rk_scale_context(rk, pos, transforms, bounds).source
                end
                program = try
                    _adaptive_log_scale_program(reference, source[], binding)
                catch err
                    err isa _AdaptiveScaleRefusal || rethrow()
                    _rk_adaptive_refuse(record, "has reference scale `$reference` " *
                        "that reads `$(err.expr)`: $(err.why).")
                end
                constant = program.constant
                linear, unit = program.linear, program.unit
                simplex, bounded = program.simplex, program.bounded
            else
                _rk_adaptive_refuse(record, "has the reference scale " *
                    "`$(reference)`, which is not a positive constant, a data " *
                    "scalar or a sampled positive scale.")
            end
            r2 = coordinate(spec.r2, "R2")
            bounds[r2] == (0.0, 1.0) || _rk_adaptive_refuse(record, "samples its " *
                "`R2` under the RK transform `$(repr(transforms[r2]))`, not on (0, 1).")
            push!(unit, record.residual ? (0.0, 0.5, r2) : (0.5, -0.5, r2))
            if !record.residual && spec.n > 1
                phi = [coordinate(Symbol(spec.phi, ".", i), "share") for i in 1:spec.n - 1]
                all(i -> transforms[i] === :simplex, phi) || _rk_adaptive_refuse(record,
                    "samples its shares `$(spec.phi)` under a transform other than " *
                    "RK's simplex.")
                push!(simplex, _AdaptiveSimplexLog(0.5, phi, spec.entry))
            end
        end
        _AdaptiveLogScale(constant, linear, unit, simplex, bounded)
    end
    cholesky_free = isnothing(record.L) ? Int[] :
        _rk_adaptive_positions(pos,
            [string(record.L, ".", m) for m in 1:(K * (K - 1)) ÷ 2], record, "Cholesky")
    ranef = RanefBlock(binding, K == 1 ? :ranef_intercept_r2d2 : :ranef_correlated_r2d2,
        record.group, record.id, nothing, levels, K, G, _rk_adaptive_draws(rk, record.z), true, false)
    R2D2AdaptiveCenteringBlock(ranef, 0.0, effects, cholesky_free, collect(scales))
end

# A stratified `gr(g, by=b)` block as one block per stratum of `b`, in RK's
# stratum order (`levels(b)`), as `_adaptive_stratified_blocks` does on SBBRMI.
# Stratum `s` samples its own scales (`tau.<s>.<k>`, or `tau_<k>.<s>` when the
# margins' laws differ) and factor (`L.<m>.<s>`), and only its groups' draws
# `z.<g>.<k>` read them, so it is exactly an ordinary block over those groups.
# A group must lie in one stratum on every row (`_brm_level_strata`).
function _rk_adaptive_stratified_blocks(rk, record, pos, bounds)
    found = _rk_adaptive_effects(rk, record, pos)
    isnothing(found) && return AbstractAdaptiveCenteringBlock[]
    levels, effects = found
    K = size(effects, 1)
    columns = rk.plan.columns
    strata = _rk_grouping_levels(columns[record.by])
    # Each level's stratum (0 for a level without rows, which stays unmapped).
    stratum = _brm_level_strata(columns[record.group], columns[record.by], levels,
        strata, record; caller="BRM adaptive centering on RKBRMI", fail=error,
        unseen=0)
    out = AbstractAdaptiveCenteringBlock[]
    for s in eachindex(strata)
        members = findall(==(s), stratum)
        isempty(members) && continue
        scale_names = isnothing(record.scales) ?
            [string(record.scale, ".", s, ".", k) for k in 1:K] :
            [string(record.scales[k], ".", s) for k in 1:K]
        scales = Union{Nothing,Int}[
            _rk_adaptive_positions(pos, scale_names, record, "scale")...]
        cholesky_free = isnothing(record.L) ? Int[] :
            _rk_adaptive_positions(pos,
                [string(record.L, ".", m, ".", s) for m in 1:(K * (K - 1)) ÷ 2],
                record, "Cholesky")
        ranef = RanefBlock(_rk_adaptive_label(rk, _rk_adaptive_binding(record)),
            K == 1 ? :rk_ranef_scalar : :rk_ranef_correlated, record.group,
            record.id, record.by, levels[members], K, length(members),
            _rk_adaptive_draws(rk, record.z), true, false)
        push!(out, _rk_adaptive_block(ranef, effects[:, members], cholesky_free,
            scales, ntuple(_ -> nothing, K), nothing, Int[], bounds, record,
            Dict(i => n for (n, i) in zip(scale_names, scales))))
    end
    out
end

# Each layout coordinate's constrained bounds `(lower, upper)` as the adaptive
# scale readers take them (`_adaptive_log_constrain`: `exp` is `(0, Inf)`,
# `lo + exp(u)` is `(lo, Inf)`, `lo + (hi - lo) * logistic(u)` is `(lo, hi)`),
# or `nothing` for a transform that is not a positive scale's (an identity, an
# upper bound alone, a simplex or a factor).
Base.@nospecializeinfer function _rk_adaptive_scale_bounds(@nospecialize(rk::RKBRMI), transforms)
    lo, hi = _rk_layout_coordinate_bounds(rk)
    map(eachindex(transforms)) do i
        t = transforms[i]
        t === :exp ? (0.0, Inf) :
        t === :logistic ? (0.0, 1.0) :
        t === :floored ? (isfinite(lo[i]) ? (lo[i], Inf) : nothing) :
        t === :interval ? (isfinite(lo[i]) && isfinite(hi[i]) ? (lo[i], hi[i]) : nothing) :
        t === :bounded && isfinite(lo[i]) ? (lo[i], isfinite(hi[i]) ? hi[i] : Inf) :
        nothing
    end
end

# The positions of coordinates sampled as the log of a positive value.
function _rk_adaptive_exp_positions(pos, transforms, names, record, role)
    out = _rk_adaptive_positions(pos, names, record, role)
    for (i, n) in zip(out, names)
        transforms[i] === :exp || _rk_adaptive_refuse(record, "samples its " *
            "$role `$n` under the RK transform `$(repr(transforms[i]))`, not as " *
            "the log of a positive value.")
    end
    out
end

# One block of the RKBRMI wrapper. A Gaussian block whose sampled scales are
# each `exp` of its coordinate is an ordinary `AdaptiveCenteringBlock`. Every
# other block is a derived-scale `R2D2AdaptiveCenteringBlock`, as on SBBRMI: a
# known SD is the constant `log(value)`, a sampled SD the log of its
# coordinate's constrained value (`exp`, or a bounded transform's), a known
# correlation the constant factor `cholesky(known_cor).L`, and a Student-t
# block's level `g` reads its weight `w[g]` through `mixing[g]`.
function _rk_adaptive_block(ranef, effects, cholesky_free, scales, known, known_cor,
                            mixing, bounds, record, names)
    K = ranef.n_terms
    bound = map(scales) do i
        isnothing(i) && return nothing
        b = bounds[i]
        isnothing(b) && _rk_adaptive_refuse(record, "samples scale " *
            "`$(names[i])` under an RK transform that is not a positive scale's.")
        b
    end
    plain = all(isnothing, known) && isnothing(known_cor) && isempty(mixing) &&
        all(b -> b == (0.0, Inf), bound)
    plain && return AdaptiveCenteringBlock(ranef, 0.0, effects, cholesky_free,
                                           Int[something(i) for i in scales])
    log_scales = map(1:K) do k
        linear = Tuple{Float64,Int}[]
        bounded = Tuple{Float64,Int,Float64,Float64}[]
        constant = 0.0
        if isnothing(scales[k])
            constant = log(Float64(known[k]))
        elseif bound[k] == (0.0, Inf)
            push!(linear, (1.0, scales[k]))
        else
            push!(bounded, (1.0, scales[k], bound[k]...))
        end
        _AdaptiveLogScale(constant, linear, Tuple{Float64,Float64,Int}[],
                          _AdaptiveSimplexLog[], bounded)
    end
    R2D2AdaptiveCenteringBlock(ranef, 0.0, effects, cholesky_free, log_scales;
        cholesky_known=isnothing(known_cor) ? zeros(0, 0) :
            Matrix{Float64}(cholesky(Symmetric(Matrix{Float64}(known_cor))).L),
        mixing)
end

# Margin labels `(; predictor, coefficient)` by block binding, in RK margin
# order: the labels `adaptive_centering_controls` and the locations read.
Base.@nospecializeinfer _rk_adaptive_margins(@nospecialize(rk::RKBRMI),
        members=_rk_adaptive_members(rk)) = _rk_adaptive_scope_margins(rk, members)
Base.@nospecializeinfer function _rk_adaptive_scope_margins(@nospecialize(rk), members=())
    out = Dict{Symbol,Tuple}()
    function add!(@nospecialize(scope))
        for r in _rk_adaptive_records(scope)
            out[_rk_adaptive_label(scope, _rk_adaptive_binding(r))] =
                Tuple((; predictor=p, coefficient=c) for (p, c) in r.margins)
        end
    end
    add!(rk)
    foreach(add!, members)
    out
end

# Each block's grouping column, its level on every row, by binding: what the
# nesting rule compares (`_adaptive_nested_bindings`). The strata of a stratified
# block share one column, as they share one group index on SBBRMI. A joint `|ID|`
# block has none.
Base.@nospecializeinfer function _rk_adaptive_group_index(@nospecialize(rk), blocks, columns)
    joint = Set{Symbol}()
    for r in _rk_adaptive_records(rk)
        haskey(r, :joint_columns) && push!(joint, _rk_adaptive_label(rk, _rk_adaptive_binding(r)))
    end
    index = Dict{Symbol,AbstractVector}()
    for block in blocks
        (; group, binding) = block.ranef
        group isa Symbol && haskey(columns, group) || continue
        binding in joint || haskey(index, binding) ||
            (index[binding] = map(_brm_transport_level, columns[group]))
    end
    index
end

# Each block's row codes, `1:n_groups` into its levels, when every row names one
# of its levels: the rows `_adaptive_containers` reads. One stratum of a
# stratified block has none. `omitted` also reads rows that name no last level,
# as a replay's can.
function _rk_adaptive_group_rows(index, blocks; omitted=false)
    rows = Dict{Symbol,AbstractVector}()
    for block in blocks
        column = get(index, block.ranef.binding, nothing)
        isnothing(column) && continue
        lookup = Dict{Any,Int}(l => i for (i, l) in enumerate(block.ranef.levels))
        codes = Int[get(lookup, v, 0) for v in column]
        !isempty(codes) && (omitted ? minimum(codes) >= 1 :
                            extrema(codes) == (1, block.ranef.n_groups)) &&
            (rows[block.ranef.binding] = codes)
    end
    rows
end

# The sampled, unbounded population coefficient coordinate of each
# `(predictor, coefficient)`: RK's `:population` records whose coordinate the
# layout keeps under the identity transform (a bounded coefficient's coordinate
# is not its value).
Base.@nospecializeinfer function _rk_adaptive_population(@nospecialize(rk), pos, transforms;
        records=_rk_coordinate_records(rk))
    out = Dict{Tuple{Symbol,Symbol},Int}()
    for r in records
        r.kind === :population || continue
        index = get(r, :index, ())
        name = isempty(index) ? String(r.declaration) :
            string(r.declaration, ".", join(index, "."))
        i = get(pos, name, 0)
        i == 0 || transforms[i] !== :identity ||
            (out[(r.predictor, r.coefficient)] = i)
    end
    out
end

# Hierarchical locations of an RKBRMI's blocks: the rule of the SBBRMI method
# (`_adaptive_ranef_locations(model, blocks, unc_names)`), read from RK records.
# A cell of term `k` is centred on its predictor's sampled, unbounded population
# coefficient for that term, plus the projection of the predictor's other
# summands on its level's design (categorical levels, numeric population
# columns, `rw` walk levels), plus the effect, for the same term, of every
# coarser scalar grouping of the same predictor holding its level; a grouping
# nested in a coarser one that cannot be read as a container stays centred on 0.
#
# The projection of the predictor's other summands on each level's design
# (`src/adaptive_centering_projection.jl`, snag adaptive-centrin-647119ba) reads
# the same shared geometry as on SBBRMI, on the rows `rk.plan` holds; RK supplies the
# coordinates: population coefficients from `:population` records, categorical
# levels from `:population_block` records, walk cells from `:rw` records
# (`_rk_adaptive_walk_terms`). As on SBBRMI, a multi-membership block (its group
# a tuple of member columns) stays centred on 0: its rows average several levels.
Base.@nospecializeinfer function _adaptive_ranef_locations(@nospecialize(rk::RKBRMI),
        blocks, unc_names; walks=_AdaptiveWalkTerm[], means=nothing,
        held=_AdaptiveHeldCoefficients())
    out = IdDict{Any,_AdaptiveRanefLocations}()
    isempty(blocks) && return out
    (; pos, transforms, members) = _rk_adaptive_layout(rk, unc_names)
    isempty(members) && return _rk_adaptive_locations!(out, rk, blocks, pos, transforms,
                                                       walks; means, held)
    # A grouping in a different record is never a container, even when
    # the predictor, level names and row codes happen to be identical.
    by_binding = Dict{Symbol,Vector{AbstractAdaptiveCenteringBlock}}()
    for b in blocks
        push!(get!(Vector{AbstractAdaptiveCenteringBlock}, by_binding, b.ranef.binding), b)
    end
    for member in members
        own = AbstractAdaptiveCenteringBlock[]
        for r in _rk_adaptive_records(member)
            binding = _rk_adaptive_label(member, _rk_adaptive_binding(r))
            append!(own, pop!(by_binding, binding, ()))
        end
        isempty(own) || _rk_adaptive_locations!(out, member, own, member.pos,
            transforms, _AdaptiveWalkTerm[]; means, held)
    end
    outer = filter(b -> haskey(by_binding, b.ranef.binding), blocks)
    _rk_adaptive_locations!(out, rk, outer, pos, transforms, walks; means, held)
end

Base.@nospecializeinfer function _rk_adaptive_locations!(out, @nospecialize(rk),
        blocks, pos, transforms, walks; means=nothing, held=_AdaptiveHeldCoefficients())
    isempty(blocks) && return out
    # Random-effect locations also use unpaired R2D2 coefficients. The car
    # and cdar callers keep the ordinary inventory.
    records = _rk_adaptive_inventory(rk)
    population = _rk_adaptive_population(rk, pos, transforms; records)
    margins = _rk_adaptive_scope_margins(rk)
    columns = getfield(rk, :plan).columns
    index = _rk_adaptive_group_index(rk, blocks, columns)
    replayed = _rk_is_replay(rk)
    rows = _rk_adaptive_group_rows(index, blocks; omitted=replayed)
    nested = _adaptive_nested_bindings(index, margins)
    coefficient(predictor, label) = get(population, (predictor, label), 0)
    # A closure over rk carries the entire model type through _rk_on_own_rows.
    # Keep only the columns and records, and read the formula inside the replay.
    categorical(predictor) =
        _rk_adaptive_categorical_columns(columns, records, predictor, pos, transforms)
    locate!(out, @nospecialize(brmi), rows, walks, means) = _adaptive_scope_locations!(
        out, blocks, margins, rows, nested,
        _AdaptiveProjector(_rk_adaptive_column_name, brmi, walks, coefficient, categorical),
        means, held, coefficient)
    own = isnothing(means) ? nothing : empty(means)
    _rk_on_own_rows((@nospecialize(brmi)) -> locate!(out, brmi, rows, walks, own), rk)
    isnothing(means) || append!(means, own)
    replayed || return out
    # Up to 0.3.179 a replay's cells read the fitted rows, those of a record member
    # the new ones without the fit's scales, and nothing on a block whose last
    # level had no rows. Saved controls of such a replay belong to other
    # coordinates wherever the locations differ.
    function previous(@nospecialize(backend))
        before = IdDict{Any,_AdaptiveRanefLocations}()
        split = isnothing(means) ? nothing : empty(means)
        locate!(before, getfield(backend, :parent), _rk_adaptive_group_rows(index, blocks),
            _rk_fitted_walk_rows(backend, walks), split)
        before, split
    end
    before, split = _rk_keeps_fitted_rows(rk) ? previous(rk) : _rk_if_located(previous, rk)
    _adaptive_location_rule!(out, blocks, own, before, split, _ADAPTIVE_REPLAY_ROWS)
end

# Whether `parent` holds the fitted rows. That of a saved state's replay, and that of
# a record member, holds the new ones. Its cells read them with levels and scales of
# their own, and raised where the rows gave none, as a constant column does to
# `standardize`. No controls were saved then.
_rk_keeps_fitted_rows(@nospecialize(rk::RKBRMI)) = rk.fitted === nothing
_rk_keeps_fitted_rows(::_RKAdaptiveMember) = false
Base.@nospecializeinfer _rk_if_located(previous, @nospecialize(args...)) = try
    previous(args...)
catch err
    err isa InterruptException && rethrow()
    nothing, nothing
end

_adaptive_same_split(a::_AdaptiveBlockMeans, b::_AdaptiveBlockMeans) =
    a.block === b.block && a.levels == b.levels && length(a.shifts) == length(b.shifts) &&
    all(x.term == y.term && x.coefficient == y.coefficient && x.weights == y.weights
        for (x, y) in zip(a.shifts, b.shifts))

# Whether `rk.plan` holds the rows of a replay. A replay's `parent` is bound to
# the fitted rows, a record member's to the replay's.
_rk_is_replay(@nospecialize(rk::RKBRMI)) = rk.replay_rows !== nothing
_rk_is_replay(member::_RKAdaptiveMember) = _rk_is_replay(member.backend)
_rk_on_own_rows(f, member::_RKAdaptiveMember) = member.replay === nothing ?
    f(member.parent) : _brm_with_frozen_replay(() -> f(member.parent), member.replay)

# `walks` with the steps of the fitted rows in place of the replay's.
Base.@nospecializeinfer function _rk_fitted_walk_rows(@nospecialize(rk), walks)
    isempty(walks) && return walks
    brmi = _adaptive_formula(getfield(rk, :parent))
    context = _brm_backend_context(brmi)
    sources = Dict(r.declaration => r.time for r in _rk_coordinate_records(rk) if r.kind === :rw)
    fitted = _AdaptiveWalkTerm[]
    for w in walks
        st = _rk_adaptive_walk_state(brmi, context, w.predictor, sources[w.term])
        push!(fitted, _AdaptiveWalkTerm(w.predictor, w.term, w.order, w.sum_to_zero,
            w.sigma, w.path, collect(Int, st.time_idx), w.block))
    end
    fitted
end

# The prepared state of `predictor`'s `rw` term over `time`, on `brmi`'s rows.
Base.@nospecializeinfer function _rk_adaptive_walk_state(@nospecialize(brmi), context, predictor, time)
    for entry in _brm_term_coordinate_entries(brmi, predictor)
        getf(entry.value) === rw || continue
        candidate = _brm_prepare_term(entry.value, predictor, context)
        candidate.source === time && return candidate.state
    end
    error("BRM adaptive centering on RKBRMI: internal: no `rw` term of ",
          "`$predictor` reads `$time`.")
end

# `_adaptive_column_name` for RK's margins, which name a level by its value.
_rk_adaptive_column_name(column) = _brm_population_column_is_categorical(column) ?
    Symbol(column.effect_block, :_dummy_, string(_brm_population_level_value(column))) :
    column.label

# Every categorical population term of `predictor` as the projected locations
# read it (`_adaptive_categorical_columns` on SBBRMI): each row's level code
# into the `:population_block` record's `level_values`, and each level's
# coefficient position (0 for a level without one, a treatment-coded reference,
# or one the layout does not sample unbounded).
function _rk_adaptive_categorical_columns(columns, records, predictor, pos, transforms)
    out = _AdaptiveCategoricalColumns[]
    for r in records
        r.kind === :population_block && r.predictor === predictor || continue
        column = get(columns, get(r, :column, nothing), nothing)
        column isa AbstractVector || continue
        lookup = Dict{Any,Int}()
        coordinates = Int[]
        for (i, level) in enumerate(r.level_values)
            j = get(pos, string(r.declaration, ".", i), 0)
            push!(coordinates, j != 0 && transforms[j] === :identity ? j : 0)
            lookup[_brm_transport_level(level)] = i
        end
        codes = Int[get(lookup, _brm_transport_level(v), 0) for v in column]
        push!(out, _AdaptiveCategoricalColumns(codes, coordinates))
    end
    out
end

"""
    _rk_adaptive_walk_terms(rk::RKBRMI, unc_names) -> Vector{_AdaptiveWalkTerm}

The `rw(...)` walks of an RKBRMI that adaptive centring reads, as
[`_adaptive_walk_terms`](@ref) reads an SBBRMI's: a zero-start walk of order 1
or 2 (its standardized innovations `<declaration>.z.<t>` become `:rw_walk`
cells) and a sum-to-zero walk of order 1 (its standardized path
`<declaration>.phi.<t>`, read in locations only). The walk's SD must be sampled
as the log of a positive value (`:exp`, or `:floored` at 0). A sum-to-zero walk of order 2 samples
its level, slope and roughness in a basis, not a path, and is not read.
"""
Base.@nospecializeinfer function _rk_adaptive_walk_terms(@nospecialize(rk::RKBRMI),
        unc_names=_rk_layout_coordinate_names(rk))
    layout = _rk_adaptive_layout(rk, unc_names)
    records = _rk_coordinate_records(rk)
    _rk_on_own_rows((@nospecialize(brmi)) -> _rk_adaptive_walk_terms(layout, records, brmi), rk)
end
Base.@nospecializeinfer function _rk_adaptive_walk_terms(layout, records, @nospecialize(brmi))
    (; pos, transforms, bounds) = layout
    out = _AdaptiveWalkTerm[]
    context = nothing
    for r in records
        r.kind === :rw || continue
        r.sum_to_zero && r.order == 2 && continue
        # `log sigma`: sampled as `exp`, or `floored` at 0 (`0 + exp(x)`).
        sigma = get(pos, string(r.declaration, ".", r.locals.sigma), 0)
        sigma != 0 && transforms[sigma] in (:exp, :floored) &&
            bounds[sigma] == (0.0, Inf) || continue
        local_path = r.sum_to_zero ? r.locals.phi : r.locals.z
        n_path = r.sum_to_zero ? length(r.steps) : length(r.steps) - 1
        path = [get(pos, string(r.declaration, ".", local_path, ".", t), 0)
                for t in 1:n_path]
        all(iszero, path) && continue
        any(iszero, path) && error(
            "BRM adaptive centering on RKBRMI: walk `$(r.declaration)` lacks path ",
            "coordinates in the RK layout.")
        if isnothing(context)
            brmi = _adaptive_formula(brmi)
            context = _brm_backend_context(brmi)
        end
        st = _rk_adaptive_walk_state(brmi, context, r.predictor, r.time)
        st.n_steps == length(r.steps) || error(
            "BRM adaptive centering on RKBRMI: walk `$(r.declaration)` has ",
            "$(length(r.steps)) steps, its prepared term $(st.n_steps).")
        block = r.sum_to_zero || n_path == 0 ? nothing :
            _adaptive_walk_block(r.declaration, r.time, st.steps, path, sigma)
        push!(out, _AdaptiveWalkTerm(r.predictor, r.declaration, r.order, r.sum_to_zero,
            sigma, path, collect(Int, st.time_idx), block))
    end
    out
end

# ---- Areal `car` fields and `cdar` walks -----------------------------------
#
# RK emits both as SBBRMI does, so their cells are SBBRMI's block types over RK
# positions and the extension's car and cdar maps apply unchanged. A BYM2 field
# is `sigma .* (sqrt(rho) .* sqrt.(inv_scale) .* phi_full .+ sqrt.(1 .- rho .* is_struct)
# .* theta)` (`_rk_ast_car_block!`), the SBBRMI emission with `inv_scale = 1 / s_c`,
# an ICAR field `sigma .* phi_full`, and a scaled ICAR field
# `sigma .* (sqrt.(inv_scale) .* phi_full .+ vcat(theta, 0.0)[island_pos])`; a `cdar` walk reads its standard-normal
# innovations `eta[p, w]`, stored column-major.

# The plan term of a `car` or `cdar` component declaration. A model with
# ordinary value statements plans an `_RKValuePlan`, whose regression formulas
# sit in its `regression` plan: `_rk_regression` reads either kind.
function _rk_adaptive_term(rk::RKBRMI, kind, declaration)
    for predictor in _rk_regression(rk.plan).predictors, term in predictor.terms
        term.kind === kind && term.options.value === declaration && return term
    end
    error("BRM adaptive centering on RKBRMI: internal: no `$kind` term declares ",
          "`$declaration`.")
end

# One scalar coordinate of a component and its constrained bounds, which must
# be a positive scale's (`lower >= 0`) or, for `unit`, inside `[0, 1]`.
function _rk_adaptive_hyper(pos, bounds, names, declaration, ref, what; unit=false)
    name = string(declaration, ".", ref)
    i = get(pos, name, 0)
    i == 0 && error("BRM adaptive centering on RKBRMI: `$declaration` has no ",
                    "$what coordinate `$name` in the RK layout.")
    b = bounds[i]
    ok = !isnothing(b) && (!unit || (0 <= b[1] && b[2] <= 1))
    ok || error(
        "BRM adaptive centering on RKBRMI: `$declaration`'s $what `$name` is not ",
        "sampled on ", unit ? "a subinterval of [0, 1]" : "a positive scale",
        " by the RK layout.")
    i, b...
end

function _rk_adaptive_car_blocks(rk::RKBRMI, unc_names=_rk_layout_coordinate_names(rk))
    (; names, pos, transforms, bounds) = _rk_adaptive_layout(rk, unc_names)
    population = _rk_adaptive_population(rk, pos, transforms)
    out = _CARAdaptiveCenteringBlock[]
    for r in _rk_coordinate_records(rk)
        r.kind === :car || continue
        r.separation === nothing || error(
            "BRM adaptive centering on RKBRMI: car field `$(r.declaration)` is ",
            "separated into independent parts (`car_units`); its cells are not ",
            "built on RKBRMI yet. Sample it without adaptive centering, or ",
            "without `car_units`.")
        o = _rk_adaptive_term(rk, :car, r.declaration).options
        # an SD or share the model sets with `=` has no coordinate
        any(_brm_is_assigned_term_value, (o.sigma_param, o.rho_param)) && continue
        bym2 = r.type === :bym2
        scaled = _brm_car_scaled_icar(r)
        S = o.n_struct
        struct_pos = rk.plan.columns[o.struct_pos]
        struct_idx = Int[p <= S ? p : 0 for p in struct_pos]
        phi_names = [string(r.declaration, ".", r.locals.phi, ".", j) for j in 1:S]
        # A field no observed likelihood reaches has no sampler coordinate.
        all(n -> !haskey(pos, n), phi_names) && continue
        structured = [get(pos, n, 0) for n in phi_names]
        any(iszero, structured) && error(
            "BRM adaptive centering on RKBRMI: car field `$(r.declaration)` lacks ",
            "structured coordinates in the RK layout.")
        area_of = zeros(Int, S)
        for (k, j) in enumerate(struct_idx)
            j > 0 && (area_of[j] = k)
        end
        island_area = scaled ? findall(iszero, struct_idx) : Int[]
        unstructured = bym2 ?
            [pos[string(r.declaration, ".", r.locals.theta, ".", k)] for k in eachindex(struct_pos)] :
            scaled ? [pos[string(r.declaration, ".", r.locals.theta, ".", i)]
                for i in eachindex(island_area)] :
            Int[]
        log_inv_scale = bym2 || scaled ?
            log.(Float64.(rk.plan.columns[o.inv_scale][area_of])) : zeros(S)
        sigma = _rk_adaptive_hyper(pos, bounds, names, r.declaration, r.locals.sigma,
                                   "marginal SD")
        rho = bym2 ? _rk_adaptive_hyper(pos, bounds, names, r.declaration, r.locals.rho,
                                        "mixing share"; unit=true) : (0, 0.0, 1.0)
        push!(out, _CARAdaptiveCenteringBlock(r.predictor, r.declaration, bym2, scaled,
            structured, unstructured, struct_idx, area_of, island_area, log_inv_scale,
            sigma..., rho...,
            bym2 || scaled ? get(population, (r.predictor, :Intercept), 0) : 0,
            collect(Any, o.nodes)))
    end
    out
end

function _rk_adaptive_cdar_blocks(rk::RKBRMI, unc_names=_rk_layout_coordinate_names(rk))
    (; names, pos, bounds) = _rk_adaptive_layout(rk, unc_names)
    out = _CDARAdaptiveCenteringBlock[]
    for r in _rk_coordinate_records(rk)
        r.kind === :cdar || continue
        P, W = length(r.levels), length(r.steps)
        eta_names = [string(r.declaration, ".", r.locals.eta, ".", p, ".", w)
                     for p in 1:P, w in 1:W]
        all(n -> !haskey(pos, n), eta_names) && continue
        effects = [get(pos, n, 0) for n in vec(eta_names)]
        any(iszero, effects) && error(
            "BRM adaptive centering on RKBRMI: cdar walk `$(r.declaration)` lacks ",
            "innovation coordinates in the RK layout.")
        options = _rk_adaptive_term(rk, :cdar, r.declaration).options
        any(_brm_is_derived_term_value, (options.sigma_param, options.rho_param)) && continue
        sigma = _adaptive_cdar_hyper(options.sigma_param) do
            _rk_adaptive_hyper(pos, bounds, names, r.declaration, r.locals.sigma,
                               "marginal SD")
        end
        rho = _adaptive_cdar_hyper(options.rho_param) do
            _rk_adaptive_hyper(pos, bounds, names, r.declaration, r.locals.rho,
                               "persistence"; unit=true)
        end
        L = r.cor_factor
        cdiag = L === nothing ? ones(P) : [sum(abs2, view(L, p, :)) for p in 1:P]
        push!(out, _CDARAdaptiveCenteringBlock(r.predictor, r.declaration, P, W, effects,
            sigma..., rho..., cdiag, isnothing(L) ? nothing : Matrix{Float64}(L)))
    end
    out
end

# ── HSGP basis weights ───────────────────────────────────────────────────────
#
# RKBRMI emits every HSGP non-centred: basis weight `b` is its standardized draw
# (`<decl>.beta_raw.<b>`; level `g`'s of a grouped term `<decl>.<weights>.<g>.<b>`)
# times its spectral scale, the program's value `<decl>.<spectral>[b]`. That
# scale is SBBRMI's (`_adaptive_hsgp_log_scale`) of RK's constrained marginal SD
# and length scales at the frequencies RK's basis graph computes,
# `omega2[b, j] = (mode_j(b) * pi / (2 * width_j))^2` in its tensor order
# (`_rk_hsgp_tensor_mode`), with each axis's half-width read from the term's
# fitted interval (the record's `fit`, a fitted value of the program) or from
# its fixed domain's settings; a periodic term's spectrum reads its harmonics
# `[1:K; 1:K]` (`_rk_ast_hsgp_periodic_basis_graph!`). So
# `_HSGPAdaptiveCenteringBlock`s over RK positions adapt RK's weights exactly
# as SBBRMI's adapt Stan's, one block per term (per level of a grouped term).
# A known hyperparameter (`length_scale(lp, hsgp(x)) = 0.8`) has no coordinate
# and is carried as coordinate 0 at both bounds, as on SBBRMI.
#
# A grouped term whose levels are correlated (`cor=`) or whose scales a
# hyper-predictor sets per level has no basis cells: under `hsgp_levels = true`
# it is mapped across its levels instead (`_rk_adaptive_hsgp_level_blocks`,
# below), and otherwise keeps its emitted frame. A term whose hyperparameter is a
# model value (`sd(lp, hsgp(x)) = exp(a)`), whose scale no fixed bound
# describes, keeps its emitted frame: its weights pass through unchanged.

# The plan term of an `hsgp` declaration, on a structural or a value plan
# (`_rk_adaptive_term`).
function _rk_adaptive_hsgp_term(rk, declaration)
    for predictor in _rk_regression(rk.plan).predictors, term in predictor.terms
        term.kind === :hsgp && term.options.id === declaration && return term
    end
    error("BRM adaptive centering on RKBRMI: internal: no `hsgp` term declares ",
          "`$declaration`.")
end

# Axis `j`'s mode in tensor basis column `b`, the value `_rk_hsgp_tensor_mode`
# emits: the column-major position of `b` in the `modes[1] x ... x modes[D]` grid.
_rk_adaptive_hsgp_mode(modes, j, b) = div(b - 1, prod(modes[1:j-1]; init=1)) % modes[j] + 1

# One HSGP hyperparameter as `(coordinate, lower, upper)`: its RK coordinate and
# bounds when sampled, `(0, v, v)` when known as `v` (axis `j`'s entry of a known
# vector of length scales), `nothing` when it is a model value (the term then
# keeps its emitted frame).
function _rk_adaptive_hsgp_hyper(pos, bounds, names, r, carrier, prior, j, what)
    name = string(r.declaration, ".", carrier)
    haskey(pos, name) && return _rk_adaptive_hyper(pos, bounds, names, r.declaration,
                                                   carrier, what)
    if _brm_is_known_term_value(prior)
        v = prior.value isa AbstractVector ? prior.value[j] : prior.value
        v isa Real && v > 0 || error(
            "BRM adaptive centering on RKBRMI: HSGP `$(r.declaration)`'s known $what ",
            "is $(repr(v)), not a positive number.")
        return (0, Float64(v), Float64(v))
    end
    _brm_is_derived_term_value(prior) && return nothing
    error("BRM adaptive centering on RKBRMI: HSGP `$(r.declaration)` has no $what ",
          "coordinate `$name` in the RK layout and no known value.")
end

_rk_adaptive_fit(rk::RKBRMI, name) = _rk_frozen_values(rk, [name]).values[name]
function _rk_adaptive_fit(m::_RKAdaptiveMember, name)
    column = m.fitted_names[name]
    fitted = get!(m.fitted, column) do
        _rk_adaptive_fit(m.backend, column)
    end
    fitted[m.index]
end

# A squared-exponential term's half-width per axis: from its fitted interval (the
# record's `fit`, a fitted value of the program) or its fixed domain's settings.
function _rk_adaptive_hsgp_widths(rk, r, o)
    D = length(r.axes)
    if r.fit isa Pair
        # The term's fitted basis and the place of its half-widths in it.
        basis, slot = r.fit
        return Float64.(_rk_adaptive_fit(rk, basis)[slot])
    elseif r.fit !== nothing
        # The fit vector of the spelling through 0.2.440.
        fit = Float64.(_rk_adaptive_fit(rk, r.fit))
        index = _rk_hsgp_fit_index(o, D)
        return [fit[index.width(j)] for j in 1:D]
    end
    o.fixed_fits === nothing && error(
        "BRM adaptive centering on RKBRMI: HSGP `$(r.declaration)` has ",
        "neither a fitted interval nor a fixed domain.")
    settings = Float64.(rk.plan.columns[o.settings])
    [settings[D + 2j] for j in 1:D]
end

# The basis frequencies `omega2[b, j]` RK's basis graph computes from the modes
# and half-widths, in its tensor order.
_rk_adaptive_hsgp_omega2(modes, widths) =
    [(_rk_adaptive_hsgp_mode(modes, j, b) * pi / (2 * widths[j]))^2
     for b in 1:prod(modes), j in eachindex(widths)]

# When preparing a program chart, keep the weights that have no native scale
# recipe separately. They do not consume controls or change the native order.
Base.@nospecializeinfer function _rk_adaptive_hsgp_blocks(@nospecialize(rk::RKBRMI),
        unc_names=_rk_layout_coordinate_names(rk); chart_only=nothing)
    layout = _rk_adaptive_layout(rk, unc_names)
    out = _HSGPAdaptiveCenteringBlock[]
    _rk_adaptive_hsgp_blocks!(out, rk, layout, layout.pos, chart_only)
    for member in layout.members
        _rk_adaptive_hsgp_blocks!(out, member, layout, member.pos, chart_only)
    end
    out
end

# The kernel a term runs: its literal one, or the listed kernel the code it was
# bound with selects (`cov = cov_by(…)`, decision 0a7g2lw).
function _rk_adaptive_hsgp_covariance(rk, o)
    selection = get(o, :selection, nothing)
    selection === nothing && return get(o, :cov, :exp_quad)
    code = only(rk.plan.columns[o.kernel_input])
    selection.kernels[Int(code)]
end

Base.@nospecializeinfer function _rk_adaptive_hsgp_blocks!(out, @nospecialize(rk),
        layout, pos, chart_only)
    (; names, bounds) = layout
    for r in _rk_adaptive_inventory(rk)
        r.kind === :hsgp && !_rk_hsgp_level_mapped(rk, r) || continue
        term = _rk_adaptive_hsgp_term(rk, r.declaration)
        o = term.options
        covariance = _rk_adaptive_hsgp_covariance(rk, o)
        periodic = covariance === :periodic
        space_periodic = covariance === :space_periodic
        modes = Int.(rk.plan.columns[o.modes])
        B = periodic ? 2 * only(modes) :
            space_periodic ? prod(modes) * 2 * only(Int.(rk.plan.columns[o.period_modes])) :
            prod(modes)
        G = r.grouped ? length(r.levels) : 1
        weight_names = r.grouped ?
            [string(r.declaration, ".", r.locals.weights, ".", g, ".", b) for b in 1:B, g in 1:G] :
            [string(r.declaration, ".beta_raw.", b) for b in 1:B, _ in 1:1]
        # A term no observed likelihood reaches has no sampler coordinate.
        all(n -> !haskey(pos, n), weight_names) && continue
        weights = reshape(_rk_adaptive_positions(pos, vec(weight_names),
            (; z=r.declaration), "HSGP basis-weight"), B, G)
        extra = r.grouped ?
            (string(r.declaration, ".", r.locals.weights, ".", G + 1, ".1"),
             string(r.declaration, ".", r.locals.weights, ".1.", B + 1)) :
            (string(r.declaration, ".beta_raw.", B + 1),)
        any(n -> haskey(pos, n), extra) && error(
            "BRM adaptive centering on RKBRMI: HSGP `$(r.declaration)` has more basis ",
            "weights in the RK layout than its $B basis functions",
            r.grouped ? " and $G levels." : ".")
        sd_carrier = r.grouped ? r.locals.scales.sd : :sigma
        rho_carriers = r.grouped ? r.locals.scales.length_scale :
            _rk_hsgp_length_carriers(term)
        axes_n = _rk_hsgp_length_axes(term)
        # A known length scale leaves no carrier; its value is the term's prior.
        rho_carriers = rho_carriers === nothing ?
            (axes_n == 1 ? (:rho_iso,) : Tuple(Symbol(:rho_, j) for j in 1:axes_n)) :
            rho_carriers isa Symbol ? (rho_carriers,) : Tuple(rho_carriers)
        length(rho_carriers) == axes_n || error(
            "BRM adaptive centering on RKBRMI: internal: HSGP `$(r.declaration)` has ",
            "$(length(rho_carriers)) length-scale carriers for $axes_n length scales.")
        sigma = _rk_adaptive_hsgp_hyper(pos, bounds, names, r,
            something(sd_carrier, :sigma), o.sigma_prior, 1, "marginal SD")
        rhos = [_rk_adaptive_hsgp_hyper(pos, bounds, names, r, rho_carriers[j],
                    o.rho_prior, j, "length scale") for j in 1:axes_n]
        if sigma === nothing || any(isnothing, rhos)
            if chart_only !== nothing
                reads = Set{Symbol}()
                for prior in (o.sigma_prior, o.rho_prior)
                    _brm_is_derived_term_value(prior) && _brm_operation_references!(reads, prior)
                end
                push!(chart_only, (; binding=_rk_adaptive_label(rk, r.predictor),
                    term=_rk_adaptive_label(rk, r.declaration), weights, reads))
            end
            continue
        end
        omega2, harmonics = if space_periodic
            period_modes = Int.(rk.plan.columns[o.period_modes])
            widths = [last(fit) for fit in o.fixed_fits]
            spatial_omega = _rk_adaptive_hsgp_omega2(modes, widths)
            h = _brm_hsgp_periodic_harmonics(only(period_modes))
            repeat(spatial_omega, length(h), 1), repeat(Float64.(h); inner=prod(modes))
        elseif periodic
            Matrix{Float64}(undef, 0, 0), Vector{Float64}(_brm_hsgp_periodic_harmonics(only(modes)))
        else
            _rk_adaptive_hsgp_omega2(modes, _rk_adaptive_hsgp_widths(rk, r, o)), Float64[]
        end
        kernel = _adaptive_hsgp_kernel(covariance, size(omega2, 2))
        for g in 1:G
            push!(out, _HSGPAdaptiveCenteringBlock(_rk_adaptive_label(rk, r.predictor),
                _rk_adaptive_label(rk, r.declaration), zeros(B),
                weights[:, g], [first(h) for h in rhos], [h[2] for h in rhos],
                [h[3] for h in rhos], sigma..., omega2, harmonics, kernel...))
        end
    end
    out
end

# ── HSGP level cells ─────────────────────────────────────────────────────────
#
# A grouped squared-exponential term whose levels are correlated (`cor = Omega`,
# a sampled `LKJCholesky`, or a known matrix) or whose SD or length scale a
# hyper-predictor sets per level (`log(sd(hsgp(x))) ~ 1 + (1 | g)`) is emitted
# by RK as SBBRMI emits it: standardized weights `<decl>.<weights>.<g>.<b>`,
# level weights `L_level * z` (`_rk_ast_hsgp_level_weights!`), each scaled by
# its level's spectral scale, the level's log hyperparameter being
# `intercept + sd * z_hyper[g]` with a predicted length scale floored at the
# basis's validity floor (`_rk_ast_hsgp_hyper!`). So basis column `b` is one
# correlated block over the levels with factor `diag(s_b) * L`, mapped by the
# SBBRMI wrapper's `_HSGPLevelAdaptiveCenteringBlock`, whose readers take RK
# positions: a factor coordinate is Stan's `cholesky_factor_corr` free value on
# both backends. The floor is the shared `_brm_hsgp_rho_lower` of the fitted
# half-widths, the value RK's floor graph computes. A `cor = multigroup(...)`
# coherence raises, as on SBBRMI: its level correlation changes with each basis
# frequency, so one factor per basis does not describe it.

# One hyperparameter of a level-mapped term: shared (one coordinate, or one per
# axis, `0` for a known value) or predicted per level. `nothing` when it is a
# model value, which keeps the term in its emitted frame.
function _rk_adaptive_hsgp_level_scale(pos, bounds, transforms, names, r, o, hyper, G)
    decl = r.declaration
    predicted = any(p -> p.hyper === hyper, o.hyper_plans)
    what = hyper === :sd ? "marginal SD" : "length scale"
    carrier = getfield(r.locals.scales, hyper)
    if !predicted
        prior = hyper === :sd ? o.sigma_prior : o.rho_prior
        carriers = carrier === nothing ?
            (hyper === :sd ? (:sigma,) : r.iso ? (:rho,) :
             Tuple(Symbol(:rho_, j) for j in eachindex(r.axes))) :
            carrier isa Symbol ? (carrier,) : Tuple(carrier)
        hs = [_rk_adaptive_hsgp_hyper(pos, bounds, names, r, c, prior, j, what)
              for (j, c) in enumerate(carriers)]
        any(isnothing, hs) && return nothing
        return _HSGPLevelScale((; coordinates=[first(h) for h in hs],
            lower=[h[2] for h in hs], upper=[h[3] for h in hs]))
    end
    # A predicted hyperparameter: the intercept is sampled as the log value's
    # own (unconstrained) coordinate, the level effects as `sd .* z`.
    intercept = 0
    if carrier !== nothing
        name = string(decl, ".", carrier)
        intercept = only(_rk_adaptive_positions(pos, [name], (; z=decl),
            "$what intercept"))
        transforms[intercept] === :identity || error(
            "BRM adaptive centering on RKBRMI: HSGP `$decl`'s $what intercept `$name` ",
            "is sampled under the RK transform `$(repr(transforms[intercept]))`; it is ",
            "read as the log value's unconstrained intercept.")
    end
    effects = getfield(r.locals.hypers, hyper)
    sd, sd_lower, sd_upper, z = 0, 0.0, Inf, Int[]
    if effects !== nothing
        sd, sd_lower, sd_upper = _rk_adaptive_hyper(pos, bounds, names, decl,
            effects.scale, "$what level-effect SD")
        z = _rk_adaptive_positions(pos, [string(decl, ".", effects.z, ".", g) for g in 1:G],
            (; z=decl), "$what level-effect")
    end
    columns = _sb_hyper_plan_for(o.hyper_plans, hyper).slopes
    slopes = _adaptive_level_slopes(columns, G) do column
        ref = r.locals.slopes[_brm_hyper_slope_role(hyper, column)]
        i = only(_rk_adaptive_positions(pos, [string(decl, ".", ref)], (; z=decl),
            "$what slope $column"))
        lo, hi = transforms[i] === :identity ? (-Inf, Inf) : bounds[i]
        i, lo, hi, o.hyper_tables[column]
    end
    _HSGPLevelScale(true, Int[], Float64[], Float64[], intercept, sd, sd_lower,
                    sd_upper, z, length(columns), slopes)
end

# A grouped HSGP term whose levels are correlated (`cor =`) or scaled per level
# (a hyper-predictor): the wrapper maps it across its levels under
# `hsgp_levels = true` (`_rk_adaptive_hsgp_level_blocks`) and never builds basis
# cells for it (`_rk_adaptive_hsgp_blocks`).
_rk_hsgp_level_mapped(rk, r) = r.kind === :hsgp && r.grouped &&
    (r.level_correlation ||
     !isempty(_rk_adaptive_hsgp_term(rk, r.declaration).options.hyper_plans))
_rk_has_hsgp_level_terms(rk::RKBRMI) =
    any(scope -> any(r -> _rk_hsgp_level_mapped(scope, r), _rk_adaptive_inventory(scope)),
        Iterators.flatten(((rk,), _rk_adaptive_members(rk))))

"""
    _rk_adaptive_hsgp_level_blocks(rk::RKBRMI, unc_names=<the RK layout names>)

One `_HSGPLevelAdaptiveCenteringBlock` per grouped squared-exponential HSGP of
an RKBRMI whose levels are correlated (`cor =`) or scaled per level (a
hyper-predictor), over RK layout positions; the companion of
`_rk_adaptive_hsgp_blocks`, which builds every other HSGP's cells. A term whose
hyperparameter is a model value keeps its emitted frame; `cor =
multigroup(...)` and a level-mapped periodic term raise.
"""
function _rk_adaptive_hsgp_level_blocks(rk::RKBRMI,
                                        unc_names=_rk_layout_coordinate_names(rk))
    layout = _rk_adaptive_layout(rk, unc_names)
    out = _HSGPLevelAdaptiveCenteringBlock[]
    _rk_adaptive_hsgp_level_blocks!(out, rk, layout, layout.pos)
    for member in layout.members
        _rk_adaptive_hsgp_level_blocks!(out, member, layout, member.pos)
    end
    claimed = reduce(vcat, (vec(b.effects) for b in out); init=Int[])
    allunique(claimed) || error(
        "BRM adaptive centering on RKBRMI: HSGP level blocks claim overlapping ",
        "coordinates; refusing an ambiguous transform.")
    out
end

function _rk_adaptive_hsgp_level_blocks!(out, rk, layout, pos)
    (; names, transforms, bounds) = layout
    for r in _rk_adaptive_inventory(rk)
        _rk_hsgp_level_mapped(rk, r) || continue
        o = _rk_adaptive_hsgp_term(rk, r.declaration).options
        decl = r.declaration
        what = "BRM adaptive centering on RKBRMI: grouped HSGP `$decl` on `$(r.predictor)`"
        lc = get(o, :level_cor, nothing)
        lc === nothing || lc isa _BRMLevelCorrelation || error(
            "$what correlates the levels of `$(r.group)` through `cor = multigroup(...)`, ",
            "whose level correlation changes with each basis frequency (or whose ",
            "weights sit on a shared grid of inducing rows), so a per-basis level map ",
            "with one correlation factor does not describe it. Adaptive centering of ",
            "such a term is not implemented; pass `hsgp_levels = false` (the default) ",
            "to keep its weights in their emitted frame.")
        covariance = _rk_adaptive_hsgp_covariance(rk, o)
        covariance === :exp_quad || _brm_hsgp_matern(covariance) || error(
            "$what is periodic with correlated or predicted levels; its level cells ",
            "are not built. Pass `hsgp_levels = false` (the default) to keep its ",
            "weights in their emitted frame.")
        modes = Int.(rk.plan.columns[o.modes])
        B, G = prod(modes), length(r.levels)
        weight_names = [string(decl, ".", r.locals.weights, ".", g, ".", b)
                        for g in 1:G, b in 1:B]
        # A term no observed likelihood reaches has no sampler coordinate.
        all(n -> !haskey(pos, n), weight_names) && continue
        effects = reshape(_rk_adaptive_positions(pos, vec(weight_names), (; z=decl),
            "HSGP level-weight"), G, B)
        any(n -> haskey(pos, n), (string(decl, ".", r.locals.weights, ".", G + 1, ".1"),
                                  string(decl, ".", r.locals.weights, ".1.", B + 1))) &&
            error("$what has more level weights in the RK layout than its $G levels × ",
                  "$B basis functions.")
        sigma = _rk_adaptive_hsgp_level_scale(pos, bounds, transforms, names, r, o, :sd, G)
        rho = _rk_adaptive_hsgp_level_scale(pos, bounds, transforms, names, r, o,
                                            :length_scale, G)
        (sigma === nothing || rho === nothing) && continue
        sigma.predicted || length(sigma.coordinates) == 1 || error(
            "$what must have one marginal SD.")
        widths = _rk_adaptive_hsgp_widths(rk, r, o)
        # A predicted length scale is iso: one floor, the strictest axis's,
        # scaled by a Matérn kernel's factor as the program's floor is.
        rho_floor = rho.predicted ? _brm_hsgp_floor_factor(covariance) *
            maximum(_brm_hsgp_rho_lower((0.0, widths[j]), modes[j]) for j in eachindex(widths)) :
            0.0
        correlation, cholesky_free, cholesky_cpc = :none, Int[], Float64[]
        if lc !== nothing
            lc.K == G || error("$what correlates $(lc.K) levels, but `$(r.group)` has $G.")
            if lc.kind === :parameter
                correlation = :parameter
                cholesky_free = _rk_adaptive_positions(pos,
                    [string(lc.name, ".", m) for m in 1:(G * (G - 1)) ÷ 2], (; z=decl),
                    "level-correlation Cholesky")
            else
                L = lc.factor
                L isa AbstractMatrix{<:Real} && size(L) == (G, G) && istril(L) || error(
                    "$what carries no $G × $G lower Cholesky factor for its known ",
                    "level correlation.")
                correlation = :data
                cholesky_cpc = _adaptive_cholesky_cpc(Matrix{Float64}(L))
            end
        end
        push!(out, _HSGPLevelAdaptiveCenteringBlock(_rk_adaptive_label(rk, r.predictor),
            _rk_adaptive_label(rk, decl), r.group,
            collect(Any, r.levels), effects, correlation, cholesky_free, cholesky_cpc,
            sigma, rho, rho_floor, _rk_adaptive_hsgp_omega2(modes, widths),
            _adaptive_hsgp_kernel(covariance, length(widths))...))
    end
    out
end
