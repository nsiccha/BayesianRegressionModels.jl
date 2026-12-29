# src/adaptive_centering_cells.jl — the public description of adaptive
# centring's random-effect cells (snag public-rkbrmi-ad-4eeb6b28, decision
# `BayesianRegressionModels:snag.public-rkbrmi-ad-4eeb6b28/decisions/2026-11-15T08-00-53-597-0e4u3mv`):
# what each cell is centred on and the order the WarmupHMC wrapper maps cells
# in, as plain data, so a caller outside BRM can rebuild that wrapper's exact
# triangular map (ReactiveKernelMethods emits it for JAX). The wrapper itself
# (ext/BayesianRegressionModelsWarmupHMCExt.jl) builds its pairs from the same
# blocks, locations and order, which `test/adaptive_centering_cells.jl` checks.

# Containing blocks first (snag brm-zone-8-adapt-1b407672): a cell centred on a
# containing cell's effect reads that cell's model value, which WarmupHMC hands
# an accessor only for EARLIER pairs, so the containing pairs must come earlier
# (and the learned-order inverse rebuilds them first). A block sits after every
# block it is centred on: it has strictly more containing blocks than any of
# them (containment is transitive). The sort is stable, so a model without
# containing cells keeps its pair order.
function _adaptive_containers_first!(blocks, locations)
    # A walk block a level reads (snag adaptive-centrin-647119ba) counts as a
    # containing block: it has none itself, so it sorts first.
    count_containers(block) = begin
        l = get(locations, block, nothing)
        l isa _AdaptiveRanefLocations && !isnothing(l.containers) ?
            length(unique(Iterators.flatten((
                (objectid(first(c)) for cs in l.containers for c in cs),
                (objectid(first(c)) for cs in l.sums for c in cs),
                (objectid(first(w)) for ws in l.walks for w in ws))))) : 0
    end
    sort!(blocks; by=count_containers, alg=Base.Sort.MergeSort)
end

# The random-effect blocks of `model` in the wrapper's pair order, and their
# locations: ordinary blocks first, then derived-scale blocks
# (`R2D2AdaptiveCenteringBlock`), each family containers-first. Every wrapper
# that maps random-effect cells (the per-pair one, the joint one, the learned
# order) uses this order.
function _adaptive_pair_blocks(blocks, walk_blocks, locations)
    ordinary = vcat(walk_blocks,
        AdaptiveCenteringBlock[b for b in blocks if b isa AdaptiveCenteringBlock])
    derived = R2D2AdaptiveCenteringBlock[
        b for b in blocks if b isa R2D2AdaptiveCenteringBlock]
    _adaptive_containers_first!(ordinary, locations)
    _adaptive_containers_first!(derived, locations)
    ordinary, derived
end

Base.@nospecializeinfer function _adaptive_cell_blocks(@nospecialize(model), names, walks;
        means=nothing, held=blocks -> nothing)
    blocks = adaptive_centering_blocks(model, names)
    locations = isnothing(means) ? _adaptive_ranef_locations(model, blocks, names; walks) :
        _adaptive_ranef_locations(model, blocks, names; walks, means, held=held(blocks))
    ordinary, derived = _adaptive_pair_blocks(blocks, _adaptive_walk_blocks(walks), locations)
    ordinary, derived, locations
end

_adaptive_cdar_predictors(blocks, coordinates) = coordinates === :level ?
    Set{Symbol}(b.logical for b in blocks) : Set{Symbol}()

_adaptive_midpoint_family(family) =
    !(_ranef_scale_kind(family) === :r2d2 || family in (:rw_walk, :pop))

# Margin labels `(; predictor, coefficient)` by block binding.
Base.@nospecializeinfer _adaptive_cell_margins(@nospecialize(rk::RKBRMI), layout) =
    _rk_adaptive_margins(rk, layout.members)
_adaptive_cell_margins(model, _) = _adaptive_block_margins(
    model isa BRMDescriptor ? model : brm_descriptor(model))

# A level label as plain data: a categorical value unwrapped, a joint `|ID|`
# block's tuple label element by element.
_adaptive_cell_level(x) = x isa Tuple ? map(_adaptive_cell_level, x) :
    _brm_transport_level(x)

const _AdaptiveCellLinear = NamedTuple{(:weight, :coordinate),Tuple{Float64,Int}}
# One further coordinate of a random-effect cell's location, and one walk cell
# it reads (`location.terms`, `location.walks`).
const _AdaptiveCellTerm = NamedTuple{(:coordinate, :weight, :log_scale),
                                     Tuple{Int,Float64,Int}}
const _AdaptiveCellWalk = NamedTuple{(:cell, :weight),Tuple{Int,Float64}}
const _AdaptiveCellUnit = NamedTuple{(:log_weight, :log1m_weight, :coordinate),
                                     Tuple{Float64,Float64,Int}}
const _AdaptiveCellSimplex = NamedTuple{(:weight, :coordinates, :entry, :transform),
                                        Tuple{Float64,Vector{Int},Int,Symbol}}
const _AdaptiveCellBounded = NamedTuple{(:weight, :coordinate, :lower, :upper),
                                        Tuple{Float64,Int,Float64,Float64}}

# Term `k`'s log scale as atoms, the inspectable `_AdaptiveLogScale` form.
_adaptive_cell_log_scale(s::_AdaptiveLogScale) = (;
    constant = s.constant,
    linear = _AdaptiveCellLinear[(; weight=w, coordinate=i) for (w, i) in s.linear],
    unit = _AdaptiveCellUnit[(; log_weight=a, log1m_weight=b, coordinate=i)
                             for (a, b, i) in s.unit],
    simplex = _AdaptiveCellSimplex[(; weight=a.weight, coordinates=copy(a.coordinates),
                                     entry=a.entry, transform=:stan)
                                   for a in s.simplex],
    bounded = _AdaptiveCellBounded[(; weight=w, coordinate=i, lower, upper)
                                   for (w, i, lower, upper) in s.bounded])

# An ordinary block's term scale is its coordinate itself: the one atom `1 * x[i]`
# (the joint wrapper reads it so, `_adaptive_derived_block`).
_adaptive_cell_log_scales(b::AdaptiveCenteringBlock) =
    [_adaptive_cell_log_scale(_AdaptiveLogScale(0.0, [(1.0, i)],
        Tuple{Float64,Float64,Int}[], _AdaptiveSimplexLog[])) for i in b.log_scales]
_adaptive_cell_log_scales(b::R2D2AdaptiveCenteringBlock) =
    [_adaptive_cell_log_scale(s) for s in b.scales]

_adaptive_cell_cpc(::AdaptiveCenteringBlock) = Float64[]
_adaptive_cell_cpc(b::R2D2AdaptiveCenteringBlock) = copy(b.cholesky_cpc)
_adaptive_cell_mixing(::AdaptiveCenteringBlock) = Int[]
_adaptive_cell_mixing(b::R2D2AdaptiveCenteringBlock) = copy(b.mixing)

# A model's `car` fields and `cdar` walks, as the wrapper builds them: an
# SBBRMI's always, an RKBRMI's under `fields = true` (its default passes them
# through).
Base.@nospecializeinfer _adaptive_cell_car_blocks(@nospecialize(rk::RKBRMI), names, fields) =
    fields ? _rk_adaptive_car_blocks(rk, names) : _CARAdaptiveCenteringBlock[]
_adaptive_cell_car_blocks(model, names, _) = _adaptive_car_centering_blocks(model, names)
Base.@nospecializeinfer _adaptive_cell_cdar_blocks(@nospecialize(rk::RKBRMI), names, fields) =
    fields ? _rk_adaptive_cdar_blocks(rk, names) : _CDARAdaptiveCenteringBlock[]
_adaptive_cell_cdar_blocks(model, names, _) = _adaptive_cdar_centering_blocks(model, names)

# A model's HSGP basis-weight blocks, as the wrapper builds them: an SBBRMI's
# always, an RKBRMI's unless `hsgp = false`.
Base.@nospecializeinfer _adaptive_cell_hsgp_blocks(@nospecialize(rk::RKBRMI), names, hsgp;
        chart_only=nothing) =
    hsgp ? _rk_adaptive_hsgp_blocks(rk, names; chart_only) : _HSGPAdaptiveCenteringBlock[]
_adaptive_cell_hsgp_blocks(model, names, _hsgp; chart_only=nothing) =
    _adaptive_hsgp_centering_blocks(model, names)
Base.@nospecializeinfer _adaptive_cell_hsgp_level_blocks(@nospecialize(rk::RKBRMI), names, enabled) =
    enabled ? _rk_adaptive_hsgp_level_blocks(rk, names) : _HSGPLevelAdaptiveCenteringBlock[]
_adaptive_cell_hsgp_level_blocks(model, names, _) =
    _adaptive_hsgp_level_centering_blocks(model, names)

# RKBRMI has no exact-total or S2Z wrapper cells. Keep these reads on the
# SBBRMI/GenerativePlan path, without needing the WarmupHMC extension.
_adaptive_cell_totals(@nospecialize(rk::RKBRMI), names) = nothing
_adaptive_cell_totals(model, names) = _total_centering_columns(model, names)
_adaptive_cell_s2z(@nospecialize(rk::RKBRMI), names) = nothing
_adaptive_cell_s2z(model, names) = _s2z_centering_cells(model, names)

# An HSGP basis block's spectrum by name. A spatial × periodic term
# (`periodic=:month`) multiplies a squared-exponential spectrum over its spatial
# axes by the period's, and owns one length scale for each: a name of its own,
# so that a reader of `:periodic` rows refuses it.
_adaptive_cell_spectrum(b) =
    isempty(b.harmonics) ? (isfinite(b.nu) ? :matern : :exp_quad) :
    isempty(b.omega2) ? :periodic : :space_periodic

# A Matérn HSGP cell's kernel (decision 0l5dowx): its smoothness `nu` and the
# log constant `matern_log_constant` of its spectral density. Other cells
# carry neither.
_adaptive_cell_kernel(b) = isfinite(b.nu) ?
    (; nu=b.nu, matern_log_constant=b.matern_log_constant) : (;)

# A hyperparameter coordinate and its declared bounds (`_adaptive_constrain`).
_adaptive_cell_hyper(coordinate, lower, upper) = (; coordinate, lower, upper)

# Level `g`'s hyperparameters of a grouped HSGP. A predictor with covariate
# slopes is a kind of its own, so that a reader of `:log_predictor` rows, which
# would leave the slopes out, refuses it.
function _adaptive_cell_level_hypers(s::_HSGPLevelScale, g)
    if s.predicted
        level = (; intercept=s.intercept,
            sd=_adaptive_cell_hyper(s.sd, s.sd_lower, s.sd_upper),
            z=s.sd == 0 ? 0 : s.z[g])
        s.n_slopes == 0 && return [(; kind=:log_predictor, level...)]
        slopes = [(; r.coordinate, r.lower, r.upper, r.value)
                  for r in view(s.slopes, (g - 1) * s.n_slopes .+ (1:s.n_slopes))]
        return [(; kind=:log_linear_predictor, level..., slopes)]
    end
    [(; kind=:bounded, coordinate=i, lower=lo, upper=hi)
     for (i, lo, hi) in zip(s.coordinates, s.lower, s.upper)]
end

# A model's population-coefficient cells (`population = true`), as the wrapper
# maps them: an RKBRMI's from its program, an SBBRMI's from its emitted body.
Base.@nospecializeinfer _adaptive_cell_population(@nospecialize(rk::RKBRMI), layout) =
    _rk_adaptive_population_cells(rk, layout)
_adaptive_cell_population(model, names) = _adaptive_population_cells(model, names)

# A model's type names all its operations. Share the planner across models,
# dispatching on the backend at the family readers and on the blocks below.
Base.@nospecializeinfer function _adaptive_centering_cells(@nospecialize(model),
        names::Vector{String}; fields=false, hsgp=true, hsgp_levels=false,
        cdar_coordinates=:level, chart_only=nothing, population=true,
        describe_frame=false, centeredness=nothing, block_means=false)
    population isa Bool || throw(ArgumentError("population must be true or false"))
    block_means isa Bool || throw(ArgumentError("block_means must be true or false"))
    cdar_coordinates in (:level, :innovations) || throw(ArgumentError(
        "cdar_coordinates must be :level or :innovations; got $(repr(cdar_coordinates))"))
    # Split the RK layout into member coordinates once for all families.
    layout = model isa RKBRMI ? _rk_adaptive_layout(model, names) : names
    cdar_blocks = _adaptive_cell_cdar_blocks(model, layout, fields)
    # The level frame is a fixed map composed with WarmupHMC Markov chains, not
    # a set of cells. Describing its walks as innovation cells would state a
    # map the wrapper does not build (decision `08pzxwi`).
    level_frame = cdar_coordinates === :level && !isempty(cdar_blocks)
    level_frame && !describe_frame && throw(ArgumentError(
        "adaptive_centering_cells has no plain-data description of the cdar level " *
        "frame, which adaptive_centering_problem builds by default for the cdar " *
        "walk(s) " * join(unique(string(b.logical, ".", b.term) for b in cdar_blocks),
        ", ") * ". Use adaptive_centering_frame for the level map. " *
        "Pass `cdar_coordinates = :innovations` to both " *
        "adaptive_centering_cells and adaptive_centering_problem to describe and " *
        "build the per-innovation frame."))
    walks = _adaptive_cell_walks(model, layout)
    level_blocks = _adaptive_cell_hsgp_level_blocks(model, layout, hsgp_levels)
    # A level chain reads its predictor's population coefficients unchanged.
    car_blocks = _adaptive_cell_car_blocks(model, layout, fields)
    pop = population ? _adaptive_population_wrapper_blocks(
        _adaptive_cell_population(model, layout), car_blocks, level_blocks,
        _adaptive_cdar_predictors(cdar_blocks, cdar_coordinates)) :
        R2D2AdaptiveCenteringBlock[]
    means = block_means ? _AdaptiveBlockMeans[] : nothing
    ordinary, derived, locations = _adaptive_cell_blocks(model, layout, walks; means,
        held=blocks -> _adaptive_held_coefficients(blocks, pop, level_blocks,
            _adaptive_cdar_predictors(cdar_blocks, cdar_coordinates)))
    fixed = nothing
    if level_frame
        fixed = _adaptive_cdar_fixed_frame(model, layout, cdar_blocks,
            vcat(AbstractAdaptiveCenteringBlock[], ordinary, derived); walks)
        ordinary, derived, locations =
            _adaptive_cdar_pair_blocks(ordinary, derived, locations, fixed)
    end
    ordered = vcat(AbstractAdaptiveCenteringBlock[], ordinary, derived)
    margins = _adaptive_cell_margins(model, layout)
    blocks = NamedTuple[]
    cells = NamedTuple[]
    for b in pop
        bi = length(blocks) + 1
        r = b.ranef
        coefficient = only(r.levels)
        log_scale = _adaptive_cell_log_scale(only(b.scales))
        push!(blocks, (; block=bi, family=:pop, binding=r.binding,
            margin=(; predictor=r.binding, coefficient), target=b.target_c,
            log_scale, location=(; constant=only(b.offset))))
        push!(cells, (; cell=bi, family=:pop, block=bi, binding=r.binding,
            group=nothing, margin=(; predictor=r.binding, coefficient), level=nothing,
            level_index=1, term=coefficient, effect=b.effects[1, 1],
            name=names[b.effects[1, 1]], target=b.target_c, scale=log_scale,
            location=(; constant=only(b.offset))))
    end
    lookup = IdDict{Any,Matrix{Int}}()
    p = length(cells)
    for b in ordered
        lookup[b] = collect(reshape((p + 1):(p + b.ranef.n_terms * b.ranef.n_groups),
                                    b.ranef.n_terms, b.ranef.n_groups))
        p += b.ranef.n_terms * b.ranef.n_groups
    end
    effects = BitSet(Iterators.flatten(vec(b.effects) for b in ordered))
    npop = length(blocks)
    for (bj, b) in enumerate(ordered)
        bi = npop + bj
        r = b.ranef
        K, G = r.n_terms, r.n_groups
        labels = get(margins, r.binding, ())
        margin = [length(labels) == K ? labels[k] : nothing for k in 1:K]
        # A walk's innovation cells (`:rw_walk` blocks) are `:rw` cells.
        family = r.family === :rw_walk ? :rw : :ranef
        push!(blocks, (; block=bi, family, binding=r.binding, group=r.group,
            id=r.id, by=r.by,
            levels=[_adaptive_cell_level(l) for l in r.levels], n_terms=K, n_levels=G,
            margins=margin, target=b.target_c, log_scales=_adaptive_cell_log_scales(b),
            correlation=(; free=copy(b.cholesky_free), cpc=_adaptive_cell_cpc(b)),
            mixing=_adaptive_cell_mixing(b)))
        locs = get(locations, b, nothing)
        for g in 1:G, k in 1:K
            q = lookup[b][k, g]
            coefficient = isnothing(locs) ? 0 : locs.coefficient[k]
            # Each further coordinate the location reads, with its weight and
            # the coordinate of a log scale it is multiplied by (0 for none).
            terms = _AdaptiveCellTerm[]
            if !isnothing(locs) && !isnothing(locs.factors)
                for (coordinate, weight, log_scale) in zip(locs.factors[k, g],
                        locs.factor_weights[k, g], locs.factor_scales[k, g])
                    push!(terms, (; coordinate, weight, log_scale))
                end
            end
            walks = _AdaptiveCellWalk[]
            if !isnothing(locs) && !isnothing(locs.walks)
                for (walk, step, weight) in locs.walks[k, g]
                    wl = get(lookup, walk, nothing)
                    isnothing(wl) && error(
                        "BRM adaptive centering cells: block `$(r.binding)` is centred " *
                        "on the walk `$(walk.ranef.binding)`, whose cells the wrapper " *
                        "does not map; refusing an inexact description.")
                    a = wl[1, step]
                    a < q || error(
                        "BRM adaptive centering cells: block `$(r.binding)` is centred " *
                        "on the walk `$(walk.ranef.binding)`, whose cells are mapped " *
                        "after it; walk cells must come first.")
                    push!(walks, (; cell=a, weight))
                end
            end
            containers = Int[]
            if !isnothing(locs) && !isnothing(locs.containers)
                for (container, term, level) in locs.containers[k, g]
                    cl = get(lookup, container, nothing)
                    isnothing(cl) && error(
                        "BRM adaptive centering cells: block `$(r.binding)` is centred " *
                        "on the effects of block `$(container.ranef.binding)`, which " *
                        "the wrapper does not map; refusing an inexact description.")
                    a = cl[term, level]
                    a < q || error(
                        "BRM adaptive centering cells: block `$(r.binding)` is centred " *
                        "on the effects of block `$(container.ranef.binding)`, which " *
                        "is mapped after it; containing blocks must come first.")
                    push!(containers, a)
                end
            end
            sums = _AdaptiveCellWalk[]
            if !isnothing(locs) && !isnothing(locs.sums)
                for (container, level, weight) in locs.sums[k, g]
                    a = lookup[container][1, level]
                    a < q || error(
                        "BRM adaptive centering cells: block `$(r.binding)` is centred " *
                        "on the effects of block `$(container.ranef.binding)`, which " *
                        "is mapped after it; containing blocks must come first.")
                    push!(sums, (; cell=a, weight))
                end
            end
            location = (; coefficient, terms, containers, walks)
            for j in Iterators.flatten((coefficient,
                    (t.coordinate for t in terms), (t.log_scale for t in terms)))
                j == 0 || !(j in effects) || error(
                    "BRM adaptive centering cells: a random-effect cell is centred " *
                    "on coordinate $j, which another cell rewrites; refusing an " *
                    "inexact description.")
            end
            push!(cells, (; cell=q, family, block=bi, binding=r.binding,
                group=r.group, level=_adaptive_cell_level(r.levels[g]), level_index=g,
                term=k, margin=margin[k], effect=b.effects[k, g],
                name=names[b.effects[k, g]],
                conditioning=[lookup[b][l, g] for l in 1:k-1],
                location=isnothing(means) ? location : (; location..., sums)))
        end
    end
    # HSGP basis-weight cells next (`_joint_centering_state`): term by term, a
    # grouped term level by level, each block basis by basis
    # (`BRMHSGPAdaptiveCenteringState`). A cell's compiled frame is its own:
    # an SBBRMI term may fix a different exponent per basis.
    term_levels = Dict{Tuple{Symbol,Symbol},Int}()
    for b in _adaptive_cell_hsgp_blocks(model, layout, hsgp; chart_only)
        bi = length(blocks) + 1
        key = (b.logical, b.term)
        level_index = term_levels[key] = get(term_levels, key, 0) + 1
        spectrum = _adaptive_cell_spectrum(b)
        sigma = _adaptive_cell_hyper(b.sd, b.sd_lower, b.sd_upper)
        length_scales = [_adaptive_cell_hyper(i, lo, hi) for (i, lo, hi) in
                         zip(b.length_scales, b.length_scale_lower, b.length_scale_upper)]
        push!(blocks, (; block=bi, family=:hsgp, kind=:basis, binding=b.logical, term=b.term,
            level_index, n_basis=length(b.effects), spectrum, target=copy(b.target_c)))
        for k in eachindex(b.effects)
            push!(cells, (; cell=length(cells) + 1, family=:hsgp, block=bi,
                binding=b.logical, margin=(; predictor=b.logical, coefficient=b.term),
                level=nothing, level_index, term=k, effect=b.effects[k],
                name=names[b.effects[k]], target=b.target_c[k],
                scale=(; spectrum, sigma, length_scales,
                         omega2=isempty(b.omega2) ? Float64[] : b.omega2[k, :],
                         harmonic=isempty(b.harmonics) ? 0.0 : b.harmonics[k],
                         _adaptive_cell_kernel(b)...),
                location=(;)))
        end
    end
    # Grouped HSGP level cells: term, basis, then level. Unlike the independent
    # basis blocks above, the earlier levels of this basis condition each cell.
    for b in level_blocks
        bi = length(blocks) + 1
        G, B = size(b.effects)
        levels = [_adaptive_cell_level(l) for l in b.levels]
        push!(blocks, (; block=bi, family=:hsgp, kind=:levels, binding=b.logical,
            term=b.term, group=b.group, levels, n_levels=G, n_basis=B,
            target=0.0, correlation=(; kind=b.correlation,
                free=copy(b.cholesky_free), cpc=copy(b.cholesky_cpc))))
        for k in 1:B
            offset = length(cells)
            for g in 1:G
                push!(cells, (; cell=length(cells) + 1, family=:hsgp, block=bi,
                    binding=b.logical, group=b.group,
                    margin=(; predictor=b.logical, coefficient=b.term),
                    level=levels[g], level_index=g, term=k, effect=b.effects[g, k],
                    name=names[b.effects[g, k]], target=0.0,
                    conditioning=collect(offset .+ (1:g-1)),
                    scale=(; spectrum=isfinite(b.nu) ? :matern : :exp_quad,
                        sigma=only(_adaptive_cell_level_hypers(b.sigma, g)),
                        length_scales=_adaptive_cell_level_hypers(b.rho, g),
                        rho_floor=b.rho_floor, omega2=b.omega2[k, :],
                        _adaptive_cell_kernel(b)...),
                    location=(;)))
            end
        end
    end
    # Exact totals use a column-wide least-squares location; the scalar
    # control rows alone cannot describe their coupled map. Store each design
    # column as a vector, with the global cell ids in its row order.
    totals = _adaptive_cell_totals(model, names)
    if !isnothing(totals)
        for j in eachindex(totals.scales)
            bi = length(blocks) + 1
            inds = totals.starts[j]:totals.starts[j + 1]-1
            J, P = length(inds), totals.widths[j]
            ids = collect(length(cells) .+ (1:J))
            design = [totals.design[totals.offsets[j] .+ ((p - 1) * J + 1:p * J)]
                      for p in 1:P]
            push!(blocks, (; block=bi, family=:scalar, kind=:total, target=1.0,
                cells=ids, design, log_scale=totals.scales[j]))
            for (g, i) in enumerate(inds)
                effect = totals.indices[i]
                push!(cells, (; cell=ids[g], family=:scalar, block=bi, binding=nothing,
                    group=nothing, margin=nothing, level=nothing, level_index=g,
                    term=nothing, effect, name=names[effect], target=1.0,
                    scale=(; log_coordinate=totals.scales[j]),
                    location=(; kind=:least_squares)))
            end
        end
    end
    s2z = _adaptive_cell_s2z(model, names)
    if !isnothing(s2z) && !isempty(s2z.indices)
        bi = length(blocks) + 1
        ids = collect(length(cells) .+ eachindex(s2z.indices))
        push!(blocks, (; block=bi, family=:scalar, kind=:s2z, cells=ids,
            target=copy(s2z.targets)))
        for i in eachindex(s2z.indices)
            effect = s2z.indices[i]
            push!(cells, (; cell=ids[i], family=:scalar, block=bi, binding=nothing,
                group=nothing, margin=nothing, level=nothing, level_index=i,
                term=nothing, effect, name=names[effect], target=s2z.targets[i],
                scale=(; log_coordinate=s2z.scales[i]), location=(; constant=0.0)))
        end
    end
    # The joint wrapper's later families, in its pair order: `car` cells, then
    # `cdar` cells (`_joint_centering_state`). Both are compiled non-centred.
    for b in car_blocks
        bi = length(blocks) + 1
        push!(blocks, (; block=bi, family=:car, binding=b.logical, term=b.term,
            type=b.bym2 ? :bym2 : :icar, scaled=b.bym2 || b.scaled,
            areas=[_adaptive_cell_level(a) for a in b.areas], target=0.0))
        for k in 1:_adaptive_car_n_cells(b)
            c = _adaptive_car_cell(b, k)
            area = _adaptive_car_area(b, k)
            push!(cells, (; cell=length(cells) + 1, family=:car, block=bi,
                binding=b.logical, margin=(; predictor=b.logical, coefficient=b.term),
                level=_adaptive_cell_level(b.areas[area]),
                level_index=area, term=_adaptive_car_term(b, k), effect=c.index,
                name=names[c.index],
                scale=(; sigma=_adaptive_cell_hyper(c.sigma, c.sigma_lower, c.sigma_upper),
                         rho=_adaptive_cell_hyper(c.rho, c.rho_lower, c.rho_upper),
                         share=c.share, log_scale_shift=c.log_scale_shift),
                location=(; intercept=c.intercept, phi=c.phi,
                            log_inv_scale=c.log_inv_scale)))
        end
    end
    for b in (level_frame ? () : cdar_blocks)
        bi = length(blocks) + 1
        push!(blocks, (; block=bi, family=:cdar, binding=b.logical, term=b.term,
            n_groups=b.n_groups, n_steps=b.n_steps, target=0.0))
        for pair in eachindex(b.effects)
            group = mod(pair - 1, b.n_groups) + 1
            step = div(pair - 1, b.n_groups) + 1
            push!(cells, (; cell=length(cells) + 1, family=:cdar, block=bi,
                binding=b.logical, margin=(; predictor=b.logical, coefficient=b.term),
                level=nothing, level_index=group, term=pair,
                effect=b.effects[pair], name=names[b.effects[pair]],
                scale=(; sigma=_adaptive_cell_hyper(b.sigma, b.sigma_lower, b.sigma_upper),
                         rho=_adaptive_cell_hyper(b.rho, b.rho_lower, b.rho_upper),
                         cdiag=b.cdiag[group], step),
                location=(;)))
        end
    end
    mapped = BitSet(c.effect for c in cells)
    for b in level_blocks
        isdisjoint(_adaptive_read_coordinates(b), mapped) || error(
            "BRM adaptive centering cells: grouped HSGP `$(b.term)` reads its " *
            "correlation or scales from a coordinate another cell rewrites.")
    end
    scalar = [c for c in cells if c.family === :scalar]
    if !isempty(scalar)
        isempty(cdar_blocks) || throw(ArgumentError(
            "adaptive total coefficients and S2Z contrasts cannot yet be mixed with cdar blocks"))
        isdisjoint((c.scale.log_coordinate for c in scalar), mapped) || error(
            "BRM adaptive centering cells: a total/S2Z scale coordinate is rewritten by another cell.")
    end
    tables = (; blocks=identity.(blocks), cells=identity.(cells))
    describe_frame || return tables
    frame = _adaptive_frame_rows(tables, fixed, names, centeredness, ordered, npop)
    isnothing(means) || isempty(means) ? frame : _adaptive_frame_means(frame, means)
end

# The frame of split cells: their levels are the mean and the contrasts, and the
# means' map follows the frame's own fixed map. `fixed` changes its shape, so a
# reader that knows only the walks' map fails instead of leaving the means out.
function _adaptive_frame_means(frame, means)
    kinds = _adaptive_split_kinds(means)
    cells = map(frame.cells) do row
        merge(row, (; level=_adaptive_split_level(kinds, row.effect, get(row, :level, nothing))))
    end
    (; frame.blocks, cells,
       fixed=(; kind=:block_means, means=_adaptive_means_definition(means), inner=frame.fixed),
       frame.chains, stages=isnothing(frame.fixed) ? (frame.stages..., :fixed) : frame.stages)
end

function _adaptive_frame_rows(tables, frame, names, centeredness, ordered, npop)
    blocks = tables.blocks
    n = length(tables.cells)
    count = isnothing(frame) ? 0 : _adaptive_cdar_state_count(frame)
    starts, states = _adaptive_cdar_controls(centeredness, n, count)
    cells = map(tables.cells) do row
        c = if !isnothing(starts)
            starts[row.cell]
        elseif centeredness === :midpoint && row.family === :ranef &&
                _adaptive_midpoint_family(ordered[row.block - npop].ranef.family)
            0.5
        else
            get(row, :target, blocks[row.block].target)
        end
        (; row..., c)
    end
    isnothing(frame) && return (; blocks, cells, fixed=nothing, chains=NamedTuple[],
                                  stages=(:pairs,))
    indices = Int[row.effect for row in cells]
    ordered_pairs = _adaptive_cdar_pairs_first(frame, indices)
    specs = _adaptive_cdar_chains(frame, ordered_pairs ? Int[] : indices; centeredness=states)
    chains = [(; family=:cdar, path=s.path, group=s.group, step, effect,
                name=names[effect], phi=s.phi[step], c=s.c[step])
              for s in specs for (step, effect) in enumerate(s.states)]
    stages = isempty(cells) ? (:chains, :fixed) :
        ordered_pairs ? (:pairs, :chains, :fixed) : (:chains, :pairs, :fixed)
    (; blocks, cells, fixed=_adaptive_cdar_frame_definition(frame), chains, stages)
end

"""
    adaptive_centering_cells(rk::RKBRMI, unc_names=<the RK layout names>; hsgp=true, hsgp_levels=false, fields=false, cdar_coordinates=:level, population=true) -> (; blocks, cells)
    adaptive_centering_cells(model, unc_names; cdar_coordinates=:level, population=true) -> (; blocks, cells)

The cells [`adaptive_centering_problem`](@ref) adapts for `model` (an
[`RKBRMI`](@ref), `SBBRMI` or `GenerativePlan`): its population coefficients
whose prior scale is a parameter (unless `population = false`, as for the
wrapper), the innovation cells of its
zero-start `rw(...)` walks, its random-effect cells, its
HSGP basis-weight cells (an RKBRMI's unless `hsgp = false`), grouped HSGP
level cells (an RKBRMI's under `hsgp_levels = true`), exact totals and S2Z
cells (SBBRMI only), and its areal `car` field cells and `cdar` walk cells
(an RKBRMI's under `fields = true`),
each set as its wrapper adapts it under `block_means = false` (this table has no
row for the fixed map that separates grouping means;
[`adaptive_centering_frame`](@ref) describes it), described as plain data:
numbers, symbols, strings, `nothing`, vectors and named tuples. Indices are
positions of the unconstrained vector `unc_names` names: for an `RKBRMI`, by
default, `rk_logdensity_problem(rk)`'s layout; for an `SBBRMI`, BridgeStan's
`param_unc_names`. Together the rows define the wrapper's map exactly (below),
so a caller outside BRM can rebuild it without BRM internals. Reading them
needs no WarmupHMC and builds no wrapper.

`cells[p]`, in the wrapper's cell order (the order of `centeredness`,
[`adaptive_centering_controls`](@ref) and checkpoints: population cells,
predictor by predictor; then `rw` walk cells, walk by
walk and step by step; then random-effect cells of
ordinary blocks, then of derived-scale blocks, each containing blocks first,
then level, then term; then HSGP basis cells; then HSGP level cells; then
exact totals; then S2Z cells; then `car` cells; then `cdar` cells). A
random-effect cell (`family = :ranef`) has:

- `cell` (`== p`), `family` (`:ranef`), `block` (its row in `blocks`),
  `binding`, `group`, `level` (the level's label) and `level_index`, `term` (its
  margin's declared position), `margin` (`(; predictor, coefficient)`, or
  `nothing` when the block has no margin labels);
- `effect`, the coordinate of the cell's compiled value, and `name`, its name;
- `conditioning`: the cells of the same level's earlier terms, in term order;
- `location`: `coefficient`, the coordinate of the population coefficient the
  cell is centred on (`0` for none); `terms`, the further coordinates it
  reads, each `(; coordinate, weight, log_scale)` (`log_scale` the coordinate
  of a log scale the entry is multiplied by, `0` for none): the `factor(f)`
  levels and numeric population columns of its predictor, each by its
  least-squares fit on the level's own random-effect design (weight 1 for a
  factor level holding the whole level), and a sum-to-zero `rw` walk's
  standardized path values, scaled by the walk's SD; `containers`, the cells of
  the coarser groupings holding its level, coarsest first, every one earlier
  than `p`; `walks`, the `rw` walk cells it reads, each `(; cell, weight)`,
  every one earlier than `p`. (`terms` replaces the earlier `factors`, whose
  entries all had weight 1: a reader of the old field fails on the missing
  field instead of rebuilding a different map.)

Columns computed from data in the model body enter the same projections as
supplied columns. For example, with `x = log.(dose)` and `mu ~ 1 + x + (1 | g)`,
the weight of the slope of `x` in each intercept cell is the group mean of
`log.(dose)`. On both backends a frozen replay computes these projections on
the new rows with the fitted levels, scales and constants. Groups with no
new rows keep their coordinates.

A population cell (`family = :pop`, one per population coefficient whose prior
scale is a parameter: an R2D2 coefficient, a `Normal(m, s)` coefficient with a
sampled `s`, a Horseshoe coefficient) has `cell`, `family`, `block`, `binding`
(the predictor), `margin` (`(; predictor, coefficient)`), `term` (the
coefficient's label), `group` and `level` (`nothing`), `level_index` (1),
`effect` and `name` (the coefficient's coordinate: a Horseshoe coefficient's
standardized `raw` draw), `target` (1 for a coefficient compiled centred, 0 for
a Horseshoe `raw`), `scale` (its prior scale's log as atoms `(; constant,
linear, unit, simplex, bounded)`, as a block's `log_scales[k]`) and `location =
(; constant)`, its prior location.

An `rw` walk cell (`family = :rw`, one per innovation of a zero-start
`rw(...)` walk) has the fields of a random-effect cell: `binding` (the term,
`rw_<predictor>_<time>`), `group` (the time column), `level` (the step the
innovation leads to) and `level_index`, `term = 1`, `margin = nothing`,
`effect` and `name` (the standardized innovation), an empty `conditioning`
and an empty `location` (`coefficient = 0`, no `terms`, `containers` or `walks`).

An HSGP cell (`family = :hsgp`, one per basis weight: term by term, a grouped
`by = g` term level by level, then basis by basis) has `cell`, `family`,
`block`, `binding` (the predictor), `margin` (`(; predictor, coefficient)`, the
coefficient being the term), `level` (`nothing`) and `level_index` (the level's
position in the grouping's level order, 1 for an ungrouped term), `term` (the
basis function), `effect`, `name`, `target` (the weight's compiled frame: 0 on
an RKBRMI; an SBBRMI term may compile each basis at its own `centeredness`),
`scale = (; spectrum, sigma, length_scales, omega2, harmonic)` and
`location = (;)`. `spectrum` is `:exp_quad`, `:matern`, `:periodic` or
`:space_periodic` (a term over spatial axes and a period, `periodic = :month`);
`sigma` and each of `length_scales` are `(; coordinate, lower, upper)`,
`coordinate == 0` marking a known value (`lower == upper`); `omega2` holds the
basis function's squared frequency per axis (`:exp_quad`, `:matern`, and the
spatial axes of `:space_periodic`), and `harmonic` its harmonic (`:periodic`,
`:space_periodic`). A `:space_periodic` cell has two `length_scales`: the
spatial axes' first, then the period's. A `:matern` scale also holds the kernel's smoothness `nu` and its
spectral density's log constant `matern_log_constant` (`c` below).

A `car` cell (`family = :car`, one per area; an `:icar` field's cells in its
emitted `phi` order, then a scaled `:icar` field's islands in sorted area order,
a `:bym2` field's in sorted area order) has `cell`,
`family`, `block`, `binding` (the predictor), `margin` (`(; predictor,
coefficient)`, the coefficient being the term), `level` (the area's label) and
`level_index`, `term` (1 for an `:icar` area's `phi`, 2 for a `:bym2` area's
or a scaled `:icar` island's `theta`), `effect`, `name`,
`scale = (; sigma, rho, share, log_scale_shift)` (`sigma` and `rho` each
`(; coordinate, lower, upper)`; `rho.coordinate == 0` for `:icar`; the cell's scale
is `sigma`, times `sqrt(1 - rho)` when `share`, times `exp(log_scale_shift)`,
which is `1 / sqrt(s_c)` for a scaled `:icar` `phi` cell) and
`location = (; intercept, phi, log_inv_scale)`. A field whose marginal SD or
mixing share is a known or computed value has no cells.

A `cdar` cell (`family = :cdar`, one per group × step innovation, group
fastest) has `cell`, `family`, `block`, `binding`, `margin`, `level` (`nothing`),
`level_index` (the group), `term` (the innovation's position), `effect`,
`name`, `scale = (; sigma, rho, cdiag, step)` and `location = (;)`. A known
marginal SD has `sigma.coordinate == 0` and `sigma.lower == sigma.upper`, and a
known persistence `rho.coordinate == 0` and `rho.lower == rho.upper`. A walk
whose SD or persistence is computed from model values has no cells.

A population cell's block: `block`, `family` (`:pop`), `binding`, `margin`,
`target`, `log_scale` and `location`, as its one cell has them.
`blocks[b]` of a random-effect block, or of an `rw` walk's cells (`family =
:rw`, one term, its levels the steps after the first, its one log scale the
walk's SD coordinate, `target = 0`): `block`, `family` (`:ranef`), `binding`,
`group`, `id`, `by`, `levels`, `n_terms`,
`n_levels`, `margins` (per term), `target` (the compiled frame's control: 0 for
a block emitted non-centred, every RKBRMI block; 1 for an SBBRMI block in
`centered_groups`), `log_scales[k]` (term `k`'s log scale as atoms `(; constant,
linear, unit, simplex, bounded)`; an ordinary block's is the single linear atom
`1.0 * x[i]` of its scale coordinate), `correlation` (`(; free, cpc)`: the
coordinates of Stan's `cholesky_factor_corr` free values, or the constant
canonical partial correlations of a known correlation; both empty for one term)
and `mixing` (per level, the coordinate of a Student-t level's `log w`, or empty).
An HSGP block (one per term, per level of a grouped term): `block`, `family`
(`:hsgp`), `kind = :basis`, `binding` (the predictor), `term`, `level_index`, `n_basis`,
`spectrum` and `target` (per basis function).
A `car` block: `block`, `family` (`:car`), `binding` (the predictor), `term`,
`type` (`:icar` or `:bym2`), `scaled` (`true` for `:bym2` and a scaled `:icar`),
`areas`, `target` (0). A `cdar` block: `block`,
`family` (`:cdar`), `binding`, `term`, `n_groups`, `n_steps`, `target` (0).

A grouped HSGP level block has `family = :hsgp`, `kind = :levels`, `binding`,
`term`, `group`, `levels`, `n_levels`, `n_basis`, `target = 0` and
`correlation = (; kind, free, cpc)`: `kind` is `:none`, `:parameter`, or
`:data`. Its cells follow basis, then level order. Each has `cell`, `family`,
`block`, `binding`, `group`, `margin`, `level`, `level_index`, `term` (the basis),
`effect`, `name`, `target = 0`, `conditioning` (the earlier levels' cell ids
within this basis), `location = (;)`, and
`scale = (; spectrum, sigma, length_scales, rho_floor, omega2)`, `spectrum` being
`:exp_quad` or `:matern` (with `nu` and `matern_log_constant`).
Each hyperparameter is `(; kind=:bounded, coordinate, lower, upper)`
as above, `(; kind=:log_predictor, intercept, sd, z)`, whose log value is
`x[intercept] + constrain(sd) * x[z]`, or, where its predictor has covariates,
`(; kind=:log_linear_predictor, intercept, sd, z, slopes)`, whose log value adds
`value * β` for each of `slopes`, `(; coordinate, lower, upper, value)`: `value`
is the level's covariate, and `β` is `x[coordinate]` when `lower` is `-Inf` and
the coordinate constrained to its bounds otherwise. An intercept coordinate of 0
omits the intercept; `sd.coordinate == 0` omits the level effect. `sd` has the
ordinary `(; coordinate, lower, upper)` form. A predicted length scale is
floored at `rho_floor` after exponentiation.

Exact totals and S2Z cells have `family = :scalar`, `cell`, `block`, `effect`,
`name`, their own `target`, `scale = (; log_coordinate)` (the raw log-scale
coordinate), and `binding`, `group`, `margin`, `level`, `term` all `nothing`.
Each exact-total column has one block `(; block, family=:scalar, kind=:total,
target=1, cells, design, log_scale)`: `cells` are its cell ids in group order,
`design` is a vector of its linearly independent design columns (each a vector
in that same order), and `log_scale` is its log-scale coordinate. Its cells'
`level_index` is the row of that design and `location = (; kind=:least_squares)`.
S2Z cells form one block `(; block, family=:scalar, kind=:s2z, cells, target)`
with `target` a vector, and `location = (; constant=0)` per cell. They follow
block, coefficient, then contrast or group order; `level_index` is their
position in this S2Z block. Contrast coordinates require compiled endpoint
frames (0 or 1 per coefficient); the existing deprecated group coordinates
accept any compiled frame.

# The map

Read `x` as the sampler's unconstrained vector and map cells in order into
`y`, starting from `y = x`; a coordinate no cell names passes through
unchanged. A population cell (control `c`, target `t`) has `log s` from its
`scale` atoms as `log τ_i` below, and `m = location.constant`: its compiled
value is `y[effect] = t * m + (x[effect] - c * m) * s^(t - c)`, and the
log-Jacobian adds `(t - c) * log s`. Population cells come first, so a
random-effect cell's location below reads each coordinate at `y`: a population
cell's compiled value, and `x` for every coordinate no earlier cell maps. For
random-effect cell `p` (block `b`, term `k`, level `g`, control `c`, target
`t`):

- `log τ_i = constant + Σ weight * x[coordinate]` (linear atoms)
  `+ Σ (log_weight * log σ(x[i]) + log1m_weight * log(1 - σ(x[i])))` (unit;
  `σ` the logistic) `+ Σ weight * log(simplex_constrain(x[coordinates])[entry])`
  (simplex; `transform` names the simplex transform, always `:stan`: Stan's
  isometric log-ratio and softmax, which an SBBRMI and, since
  ReactiveKernelsPPL 0.1.377, an RKBRMI both sample)
  `+ Σ weight * log(lower + (upper - lower) * σ(x[i]))`
  (bounded; `log(exp(x[i]) + lower)` when `upper` is infinite);
- `L` is Stan's `cholesky_factor_corr` of the canonical partial correlations
  `tanh(x[free[j]])` (or `cpc[j]`), row `i` holding `j = (i-1)(i-2)/2 + 1, …`;
  `C = r_g * diag(τ) * L` with `r_g = exp(x[mixing[g]] / 2)` (1 without
  mixing), and `s = C[k, k]`;
- the earlier terms' innovations `ζ_l = (y_l - t * loc_l) / s_l^t` over
  `conditioning` (`y_l` their compiled values; `ζ_l = y_l` when `t = 0`), and
  `m = Σ_l C[k, l] * ζ_l`;
- `loc = m + y[coefficient] + Σ_f weight_f * σ_f * y[coordinate_f] + Σ_a e_a
  + Σ_r weight_r * e_r`: over `terms`, `σ_f = exp(x[log_scale_f])` (1 where
  `log_scale_f == 0`); over `containers`, a containing cell `a`'s effect
  `e_a = s_a * y_a` in a block with `target = 0` and `y_a` otherwise; over
  `walks`, the walk cell `r`'s effect `e_r = s_r * y_r`;
- the compiled value `y = t * loc + (x[effect] - c * loc) * s^(t - c)`, and the
  log-Jacobian adds `(t - c) * log s`.

An HSGP cell is centred on 0 at its spectral scale `s`: with target `t`, the
compiled value `y = x[effect] * s^(t - c)`, and the log-Jacobian adds
`(t - c) * log s`. Write `σ` and `ρ_j` for the constrained `sigma` and
`length_scales[j]` (below; a known value is its `lower`), and
`ℓ = log σ + Σ_a (log(ρ_a * sqrt(2π)) / 2 - ρ_a^2 * omega2[a] / 4)` over the axes
`a` of `omega2` for `:exp_quad` (`ρ_a = ρ_1` for every axis when
`length_scales` holds one),
`ℓ = log σ + (c + Σ_a log ρ_a - (ν + d/2) * log(2ν + Σ_a ρ_a^2 * omega2[a])) / 2`
over the `d` axes for `:matern` (`ν = nu`, `c = matern_log_constant`),
`ℓ = log σ + (log 2 + log(besselix(harmonic, 1 / ρ_1^2))) / 2` for `:periodic`
(`besselix(ν, z) = I_ν(z) * exp(-z)`, the scaled modified Bessel function), or
`ℓ = log σ + Σ_a (log(ρ_1 * sqrt(2π)) / 2 - ρ_1^2 * omega2[a] / 4)
+ (log 2 + log(besselix(harmonic, 1 / ρ_2^2))) / 2` for `:space_periodic`.
Then `log s = ℓ` while `ℓ > -110`, and `-150 + log(1 + exp(ℓ + 150))` below,
a smooth floor that keeps `s^(t - c)` a normal Float64 at every control.

For grouped HSGP level cells, use that spectral formula with the level's
hyperparameters. Rebuild the level correlation's Cholesky factor `L` as for
random effects (`L = I` for `kind = :none`). At level `g` let
`C[g, :] = exp(ℓ_floored) * L[g, :]`, `s = C[g, g]` and
`loc = Σ_l C[g, l] * y[conditioning[l].effect]` over earlier levels of this
basis. Then `y[effect] = (x[effect] - c * loc) * s^(-c)` and the log-Jacobian
adds `-c * log s`. All level targets are 0.

Map an exact-total column together. Form `W` from the block's design columns,
`a_j = exp((1 - c_j) * x[log_scale])` and `A = Diagonal(a)`. With `x_col`
the column's effect coordinates, solve
`loc = W * ((W' * A * W) \\ (W' * A * x_col))`, then
`y_col = loc + A * (x_col - loc)`. Its log-Jacobian is
`sum(log, a) + logdet(W'W) - logdet(W'AW)`. An empty design gives `loc = 0`
and both log determinants 0. These cells are coupled within the column;
their location is not a constant prior mean. For S2Z cells, independently,
`y[effect] = x[effect] * exp((target - c) * x[scale.log_coordinate])`, with
log-Jacobian `(target - c) * x[scale.log_coordinate]`.

A `car` or `cdar` cell is a scalar cell with target 0: with its location `loc`
and scale `s`, `y = (x[effect] - c * loc) * s^(-c)` and the log-Jacobian adds
`-c * log s`. Write `σ = sigma.lower` for a known marginal SD, otherwise
`σ = constrain(x[sigma.coordinate])`. Write `ρ = rho.lower` for a known
persistence, otherwise `ρ = constrain(x[rho.coordinate])`, where `constrain(v) = lower + exp(v)` for an
infinite `upper` and `lower + (upper - lower) * σ(v)` otherwise:

- `car`: `log s = log σ + share * log(1 - ρ) / 2`, and `loc` is
  `x[intercept]` (0 when `intercept == 0`) plus, when `phi != 0`,
  `σ * sqrt(ρ * exp(log_inv_scale)) * x[phi]`;
- `cdar`: `loc = 0` and `log s = log σ + log(cdiag) / 2 + log(v) / 2` with the
  walk's spread `v = (1 - ρ^(2 step)) / (1 - ρ^2)`, or `v = step` where
  `1 - ρ^2 <= 1e-12`.

The HSGP, scalar and field scale coordinates are not rewritten by any cell.

On RKBRMI, a record component such as `curves[e.id] ~ trend(e)` contributes
its own random-effect and HSGP rows per member. The block's `binding` and
an HSGP block's `term` start with the plate declaration and one-based member
position within the plate. A grouped smooth counts levels from 1 within each
member. Each row's `name` is the original RK coordinate name and `effect`
indexes the full vector, even when basis sizes or level counts differ.

Where `s` leaves Float64's normal range BRM sums `log s` as `log τ_k`, the logs
of the stick factors of row `k` and `log r_g`, which is finite wherever the
coordinates are. `ranef_order = :learned` permutes, at restarting windows, the
order of a correlated block's terms within a level; these rows describe the
declared order, the default.

Under an RKBRMI's default `hsgp_levels = false`, grouped level terms keep their
emitted frame and have no cells. Exact totals or S2Z cells beside `cdar` walks
raise, as their wrapper does. Blocks the wrapper does not build raise as in
[`adaptive_centering_blocks`](@ref).

For active `cdar` walks use [`adaptive_centering_frame`](@ref) to describe
the default level map. This two-table function raises for that map. To use
per-innovation cells, pass `cdar_coordinates = :innovations` to both this
function and the wrapper. Without active walks either value gives the same rows.
"""
function adaptive_centering_cells end

function adaptive_centering_cells(rk::RKBRMI, unc_names=_rk_layout_coordinate_names(rk);
                                  hsgp=true, hsgp_levels=false, fields=false,
                                  cdar_coordinates=:level, population=true)
    names = String.(unc_names)
    _adaptive_centering_cells(rk, names; fields, hsgp, hsgp_levels, cdar_coordinates,
                              population)
end

function adaptive_centering_cells(model, unc_names; cdar_coordinates=:level,
                                  population=true)
    names = String.(unc_names)
    _adaptive_centering_cells(model, names; cdar_coordinates, population)
end

"""
    adaptive_centering_frame(rk::RKBRMI, unc_names=<the RK layout names>;
        fields=false, hsgp=true, hsgp_levels=false, population=true,
        cdar_coordinates=:level, centeredness=nothing, block_means=true)
    adaptive_centering_frame(model, unc_names;
        population=true, cdar_coordinates=:level, centeredness=nothing,
        block_means=true)

Describe the starting map of [`adaptive_centering_problem`](@ref) in
declared random-effect order. The result is a named tuple
`(; blocks, cells, fixed, chains, stages)` of plain data including matrices.
It requires no WarmupHMC or fitted draws. Use the same options on the wrapper.
The options they share have the same defaults, so without options both give the
same map.

- `blocks` and `cells` follow [`adaptive_centering_cells`](@ref). Each cell
  also gives its starting `c`. With no active level walk, including under
  `cdar_coordinates=:innovations`, `chains` is empty, and `fixed` is `nothing`
  unless a grouping gets a separate mean (see "Grouping means" below).
- `chains` lists one row per state in path, group, step order. Each gives
  `family=:cdar`, `path`, `group`, `step`, coordinate `effect`, its `name` and
  starting `phi` and `c`. A vector of `centeredness` supplies the cells first,
  then these rows. A real sets all controls. States start at `c=1` by default
  and under `:midpoint`, which changes only eligible random-effect pairs.
  Initially `phi=1-c`. Warm-up can later change both independently.
- `stages` lists the forward operations in order. Apply `:pairs` in cell
  order, `:chains` in state order and `:fixed` as below. Pairs precede chains
  if a chain reads a pair's output, such as a projected `rw` innovation.
  Invert the stages in reverse order.

## Level coordinates

Use `fields=true` to activate walks on RKBRMI. Each `fixed.paths[i]` gives
the predictor and term, group and step counts, group-fast `effects`,
hyperparameters `sigma` and `rho`, and the spatial Cholesky `factor` (or
`nothing`). A hyperparameter with coordinate 0 equals its lower bound.
Constrain persistence to its bounds and set
`h = (log1p(rho) + log1p(-rho))/2`. For sampled persistence with upper
bound one evaluate the second log as `log(1-lower) - softplus(x[coordinate])`
to avoid rounding to negative infinity. In all adaptive reads subtract `h` from the
sampled scale **coordinate** before applying its bounds. The resulting
marginal SD gives the first state's log scale `ell = log(sigma)`.
Later states use `ell = log(sigma) + h`.

For group `g`, row `g` of `fixed.locations[i].weights` multiplies the listed
`coordinates`, each times the exponential of its corresponding log scale
coordinate in `scales` (0 means multiplier one). Add row `g` of
`common_weights` times the means indexed by `common_blocks` and `common_terms`
below. Both weight matrices already include the inverse spatial factor.
This sum is the baseline `b`. The path's population coefficients stay in
model coordinates.

With `m = rho * previous_deviation` (zero initially), the chain writes
`d = exp((1-c)*ell)*x[effect] + phi*m - (1-phi)*b` and adds `(1-c)*ell`
to the log absolute determinant. Keep deviations separate from the baseline
to preserve small innovations. The fixed map writes `(d-m)*exp(-ell)`,
adds `-ell`, and subtracts `h` once from each sampled scale coordinate.

Each `fixed.commons` block stores all terms of a random effect with an
intercept on a path predictor. Its `effects` matrix has one row per term.
Column one holds untouched heads. Columns two onward are standardized
`(:contrast, i)` pairs with target zero. Form `C` from the exponentiated
term log `scales` times the correlation Cholesky (`cholesky_known` or
`cholesky_free` as in the cell map). The vector of common means is
`C * heads / sqrt(groups)`.

For each group take `w = exp(x[mixing]/2)` elementwise, or ones for empty
`mixing`. Let `r` be the root mean square of `w`, `u = w / norm(w)` and
`v = e₁ + u`. In the fixed map divide each head by `r` and reflect each
row by `v*v'/(1+u[1]) - I`. Add `-terms * log(r)`. For target one also
multiply each reflected column by `w[g] * C` and add that matrix's log
determinant. The sum of the stage contributions adjusts the model log density.

## Grouping means

With `block_means=true` (the default), a model whose groupings get a separate mean has
`fixed = (; kind=:block_means, means, inner)`. `inner` is the walks' map above, or
`nothing`; apply it first, then `means`. For each entry of `means`, `effects[l, i]`
is the coordinate of term `l` at `levels[i]`, head first, `n` levels in all:

1. Reflect every row `u` of every entry: `z[1] = sum(u) / sqrt(n)` and
   `z[i] = u[i] - (sum(u) / sqrt(n) - u[1]) / (sqrt(n) - 1)` for `i > 1` (nothing to
   do when `n == 1`).
2. For every row `(; term, coefficient, weights)` of `shifts`, subtract
   `sum(weights[i] * b[term, i])` from `x[coefficient]`: `b = z` when `target` is 1,
   otherwise `b = C * z`, `C` being the diagonal matrix of the exponentiated
   `log_scales` times the correlation Cholesky factor (`cholesky_free`, or the known
   partial correlations `cpc`, as in the cell map).

Both steps have log absolute determinant 0. A split block's cells have `level=:mean`
or `level=(:contrast, level)`, and their locations are those of these coordinates.
With `block_means=true` every random-effect `location` also has `sums`, rows
`(; cell, weight)`: add `weight * e_a` for each listed cell `a`, with `e_a` its effect
as in `containers`. Cells inside a split grouping's head level have them.
Pass `block_means=false` here and to the wrapper for one cell per level instead.
"""
function adaptive_centering_frame(rk::RKBRMI, unc_names=_rk_layout_coordinate_names(rk);
        fields=false, hsgp=true, hsgp_levels=false, population=true,
        cdar_coordinates=:level, centeredness=nothing, block_means=true)
    _adaptive_centering_cells(rk, String.(unc_names); fields, hsgp, hsgp_levels,
        population, cdar_coordinates, centeredness, describe_frame=true, block_means)
end

function adaptive_centering_frame(model, unc_names; population=true,
        cdar_coordinates=:level, centeredness=nothing, block_means=true)
    _adaptive_centering_cells(model, String.(unc_names); population, cdar_coordinates,
        centeredness, describe_frame=true, block_means)
end
