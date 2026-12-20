# WarmupHMC's public fixed-map protocol. The compiled target remains outside
# this map: composing it after indexed adaptation returns the original model
# coordinates and lets WarmupHMC retain its own selection and transport rules.
struct _BRMCDARFixedMap{F} <: WarmupHMC.AbstractReparametrization
    frame::F
    forward::Bool
end

_BRMCDARFixedMap(frame::BRM._CDARFixedFrame) = _BRMCDARFixedMap(frame, true)

function WarmupHMC.with_logabsdet_jacobian!(y::AbstractVector,
        map::_BRMCDARFixedMap, x::AbstractVector)
    jac = map.forward ? BRM._adaptive_cdar_fixed_to_model!(y, x, map.frame) :
        BRM._adaptive_cdar_fixed_from_model!(y, x, map.frame)
    jac, y
end

WarmupHMC.InverseFunctions.inverse(map::_BRMCDARFixedMap) =
    _BRMCDARFixedMap(map.frame, !map.forward)

WarmupHMC.reparam_controls(map::_BRMCDARFixedMap) =
    (; definition=:brm_cdar_deviations_v2, forward=map.forward,
        frame=BRM._adaptive_cdar_frame_definition(map.frame))

# `adaptive` is one `IndexedReparametrization`, or an `OrderedReparametrization`
# when the level chains read coordinates that earlier adaptive cells rewrite
# (`_cdar_level_reparametrizer`).
_cdar_composed_reparametrizer(frame::BRM._CDARFixedFrame, adaptive) =
    WarmupHMC.ComposedReparametrization(_BRMCDARFixedMap(frame), adaptive)

struct _CDARMarginalAccessor{A}
    accessor::A
    paths::Vector{BRM._CDARAdaptiveCenteringBlock}
end
(f::_CDARMarginalAccessor)(x) = f.accessor(BRM._CDARMarginalCoordinates(x, f.paths))
_cdar_marginal_accessor(f::Real, paths) = f
_cdar_marginal_accessor(f, paths) = _CDARMarginalAccessor(f, paths)

# Pass deviations to the fixed map. WarmupHMC's offset keeps the sampled
# coordinate (level - phi * conditional_level) / scale^(1-c), but applies
# the baseline as (1-phi)*m. At phi=1 even an innovation below one ulp of m
# reaches the fixed map intact. Selection still regresses absolute levels.
struct _CDARLevelChainStage{F}
    frame::F
    path::Int
    group::Int
end
function (stage::_CDARLevelChainStage)(x)
    frame = stage.frame
    block = frame.paths[stage.path]
    marginal = BRM._CDARMarginalCoordinates(x, frame.paths)
    m = BRM._adaptive_cdar_fixed_location(marginal, frame.locations[stage.path],
                                         frame.commons, stage.group)
    rho = BRM._adaptive_cdar_rho(block, x)
    ls, lq = BRM._adaptive_cdar_frame_scales(block, x)
    scales = fill(lq, block.n_steps)
    scales[1] = ls
    (; offset=m, coefficient=rho, log_scale=scales)
end

function _cdar_level_chains(frame::BRM._CDARFixedFrame, pair_indices=Int[];
        centeredness=nothing)
    BRM._adaptive_cdar_check_chain_dependencies(frame, pair_indices)
    count = sum(b.n_groups * b.n_steps for b in frame.paths; init=0)
    isnothing(centeredness) || length(centeredness) == count ||
        throw(DimensionMismatch("one centeredness value is required per cdar state"))
    first_control = 1
    chains = map([(b, p) for (b, block) in enumerate(frame.paths)
                          for p in 1:block.n_groups]) do (b, p)
        block = frame.paths[b]
        stage = _CDARLevelChainStage(frame, b, p)
        states = block.effects[p:block.n_groups:end]
        c = isnothing(centeredness) ? ones(block.n_steps) :
            centeredness[first_control:(first_control + block.n_steps - 1)]
        phi = isnothing(centeredness) ? zeros(block.n_steps) : 1 .- c
        first_control += block.n_steps
        WarmupHMC.MarkovChain(states;
            offset=WarmupHMC.SharedAccessor(stage, :offset),
            coefficient=WarmupHMC.SharedAccessor(stage, :coefficient),
            log_scale=WarmupHMC.SharedAccessor(stage, :log_scale), phi, c)
    end
    Tuple(chains)
end

# `current` holds the pair cells' controls before any start is applied.
function _cdar_start_controls(centeredness, state, current, nstates)
    isnothing(centeredness) && return nothing, nothing
    npairs = length(current)
    # Preserve the existing midpoint policy: only ordinary random effects
    # start halfway. Derived-scale cells and paths keep their compiled frame.
    centeredness === :midpoint &&
        return _start_controls(centeredness, state, collect(Float64, current)), nothing
    controls = if centeredness isa Real
        fill(Float64(centeredness), npairs + nstates)
    elseif centeredness isa AbstractVector{<:Real}
        collect(Float64, centeredness)
    else
        throw(ArgumentError("centeredness must be a real in [0, 1], a vector, " *
                            "or :midpoint"))
    end
    length(controls) == npairs + nstates || throw(DimensionMismatch(
        "cdar level coordinates need $npairs pair controls and $nstates state controls; " *
        "common coordinates are untouched"))
    all(c -> isfinite(c) && 0 <= c <= 1, controls) || throw(ArgumentError(
        "centeredness values must be finite and in [0, 1]"))
    controls[1:npairs], controls[(npairs + 1):end]
end

# Keep the existing cell machinery for every unaffected block. For a common
# block, the fixed map owns the original rotation and compiled centering;
# native pairs operate on its standardized contrasts. Their population
# intercept lies entirely in the untouched common direction.
function _cdar_level_pair_blocks(ordinary, derived, locations, frame)
    replacements = IdDict(b => BRM._adaptive_cdar_contrast_block(b) for b in frame.commons)
    converted = IdDict{Any,Any}()
    convert_block(b) = get(replacements, b, b)
    out_ordinary = BRM.AdaptiveCenteringBlock[]
    out_derived = BRM.R2D2AdaptiveCenteringBlock[]
    for (input, output) in ((ordinary, out_ordinary), (derived, out_derived))
        for b in input
            replacement = convert_block(b)
            isnothing(replacement) && continue
            push!(output, replacement)
            if !haskey(replacements, b) && haskey(locations, b)
                loc = locations[b]
                # Existing scalar container reads should remain within the
                # unaffected family. Intercept descendants on this predictor
                # have their own common rotation, and joint parents already
                # obey the existing projection eligibility rules.
                if loc isa BRM._AdaptiveRanefLocations && !isnothing(loc.containers)
                    any(c -> haskey(replacements, first(c)),
                        Iterators.flatten(loc.containers)) && throw(ArgumentError(
                        "a retained adaptive location reads a rotated cdar common block; " *
                        "its container projection must be expressed in the new frame"))
                end
                converted[b] = loc
            end
        end
    end
    out_ordinary, out_derived, converted
end

# BRM's learned-order wrapper as one stage of the ordered map. Its locations
# and derived scales read a walk's marginal SD, as the per-pair accessors do
# (`_CDARMarginalAccessor`), while the sampling frame stores the shifted
# innovation-scale coordinate; it writes only its cells and the correlation
# coordinates it reorders, so the scale coordinate itself is never written.
struct _CDARMarginalStage{M} <: WarmupHMC.AbstractReparametrization
    map::M
    paths::Vector{BRM._CDARAdaptiveCenteringBlock}
end

# `x` with each walk's scale coordinate decoded to its marginal SD, as the lazy
# `BRM._CDARMarginalCoordinates` reads it, but as a plain vector: Enzyme's type
# analysis rejects that view inside the learned map's level cells.
function _cdar_marginal_values(x, paths)
    marginal = copy(x)
    for path in paths
        iszero(path.sigma) ||
            (marginal[path.sigma] -= BRM._adaptive_cdar_log_complement(path, x))
    end
    marginal
end

# The learned map writes only its cells and correlation coordinates into `y`,
# which holds `x` on entry, so the scale coordinates keep the frame's values.
function WarmupHMC.with_logabsdet_jacobian!(y::AbstractVector,
        stage::_CDARMarginalStage, x::AbstractVector)
    jac, _ = WarmupHMC.with_logabsdet_jacobian!(y, stage.map,
        _cdar_marginal_values(x, stage.paths))
    jac, y
end
WarmupHMC.InverseFunctions.inverse(stage::_CDARMarginalStage) =
    _CDARMarginalStage(WarmupHMC.InverseFunctions.inverse(stage.map), stage.paths)
WarmupHMC.reparam_controls(stage::_CDARMarginalStage) = WarmupHMC.reparam_controls(stage.map)
WarmupHMC.restore_reparam_controls!(stage::_CDARMarginalStage, controls) =
    (WarmupHMC.restore_reparam_controls!(stage.map, controls); stage)

# The learned order's window rule (`_ordered_select!`) on the stage's evidence,
# with each walk's scale coordinate decoded to its marginal SD. Only effect and
# correlation gradients enter that rule, and the decoding leaves them unchanged.
function _cdar_marginal_select!(stage::_CDARMarginalStage, positions, gradients)
    marginal = reduce(hcat, [_cdar_marginal_values(view(positions, :, j), stage.paths)
                             for j in axes(positions, 2)]; init=similar(positions, size(positions, 1), 0))
    _ordered_select!(stage.map, marginal, gradients)
end

# `learned` is a `BRMOrderedCenteringReparametrization`, defined after this file.
function _cdar_learned_stage(learned, paths)
    state = learned.state
    cells = [_joint_cell_index(state, p) for p in eachindex(learned.targets)]
    correlations = reduce(vcat, (b.cholesky_free for b in state.ranef.blocks
                                 if b.ranef.n_terms > 1); init=Int[])
    WarmupHMC.AdaptiveStage(_CDARMarginalStage(learned, paths);
        coordinates=vcat(cells, correlations),
        selection_plan=WarmupHMC.WindowSelectionPlan(_cdar_marginal_select!;
            synchronize! = stage -> _derive_orders!(stage.map)))
end

# The adaptive map before the fixed frame, and the joint cell state behind its
# pairs. Pair/chain selection is WarmupHMC's own. A level chain reads its path's
# location, and that may include an `rw` walk's projected contribution whose
# innovations are pairs; one indexed map runs its chains before its pairs, so
# then the pairs form an earlier stage of an `OrderedReparametrization` and the
# chains read them at their model values. `ranef_order = :learned` makes the
# pair cells BRM's learned-order stage (`_cdar_learned_stage`), likewise first.
function _cdar_level_reparametrizer(frame, ordinary, derived, hsgp, levels, car,
        locations; centeredness=nothing, ranef_order=:declared,
        population_blocks=_NO_POPULATION_BLOCKS)
    paths = frame.paths
    pair_ordinary, pair_derived, pair_locations =
        _cdar_level_pair_blocks(ordinary, derived, locations, frame)
    nstates = sum(b.n_groups * b.n_steps for b in paths; init=0)
    if ranef_order === :learned && any(b -> b.ranef.n_terms > 1,
            vcat(BRM.AbstractAdaptiveCenteringBlock[], pair_ordinary, pair_derived))
        state, learned = _adaptive_ordered_centering_reparametrizer(pair_ordinary, hsgp,
            pair_derived, _NO_SCALAR_CELLS, car; locations=pair_locations,
            level_blocks=levels, population_blocks)
        pair_controls, state_controls = _cdar_start_controls(centeredness, state,
            WarmupHMC.reparam_controls(learned), nstates)
        isnothing(pair_controls) ||
            WarmupHMC.restore_reparam_controls!(learned, pair_controls)
        chains = _cdar_level_chains(frame; centeredness=state_controls)
        return state, WarmupHMC.OrderedReparametrization(
            _cdar_learned_stage(learned, paths),
            WarmupHMC.IndexedReparametrization(Pair{Int,Any}[]; chains))
    end
    state, pairs_only = _adaptive_joint_centering_reparametrizer(
        pair_ordinary, hsgp, pair_derived, _NO_SCALAR_CELLS, car;
        locations=pair_locations, level_blocks=levels, population_blocks)
    pair_controls, state_controls = _cdar_start_controls(centeredness, state,
        [last(p).source.c for p in pairs_only.pairs], nstates)
    _initial_centering!(state, pairs_only, pair_controls)
    pairs = [i => WarmupHMC.Reparametrization(p.target, p.source,
        _cdar_marginal_accessor(p.args[1], paths),
        _cdar_marginal_accessor(p.args[2], paths)) for (i, p) in pairs_only.pairs]
    if isdisjoint(BRM._adaptive_cdar_chain_dependencies(frame), first.(pairs))
        chains = _cdar_level_chains(frame, first.(pairs); centeredness=state_controls)
        return state, WarmupHMC.IndexedReparametrization(pairs; chains)
    end
    chains = _cdar_level_chains(frame; centeredness=state_controls)
    state, WarmupHMC.OrderedReparametrization(WarmupHMC.IndexedReparametrization(pairs),
        WarmupHMC.IndexedReparametrization(pairs[1:0]; chains))
end

function _cdar_level_centering_problem(model, problem, ad_backend, names,
        ordinary, derived, hsgp, levels, paths, car, locations;
        walks=BRM._AdaptiveWalkTerm[], centeredness=nothing, ranef_order=:declared,
        population_blocks=_NO_POPULATION_BLOCKS)
    frame = BRM._adaptive_cdar_fixed_frame(model, names, paths,
        vcat(BRM.AbstractAdaptiveCenteringBlock[], ordinary, derived); walks)
    _, adaptive = _cdar_level_reparametrizer(frame, ordinary, derived,
        hsgp, levels, car, locations; centeredness, ranef_order, population_blocks)
    WarmupHMC.ReparametrizedProblem(
        _cdar_composed_reparametrizer(frame, adaptive), problem, ad_backend)
end

# ---- Public `cdar_coordinates` policy ---------------------------------------

_check_cdar_coordinates(cdar_coordinates) =
    cdar_coordinates in (:level, :innovations) || throw(ArgumentError(
        "cdar_coordinates must be :level or :innovations; got $(repr(cdar_coordinates))"))

# `cdar_coordinates = :level`: the walks become level chains behind the fixed
# frame; every other cell keeps its family's pair (or its learned-order stage).
_cdar_level_cells_problem(model, problem, ad_backend, names, ordinary, derived,
        hsgp, levels, paths, car, locations; walks, centeredness, ranef_order,
        population_blocks=_NO_POPULATION_BLOCKS) =
    _cdar_level_centering_problem(model, problem, ad_backend, names, ordinary,
        derived, hsgp, levels, paths, car, locations; walks, centeredness, ranef_order,
        population_blocks)

const _CDARLevelMap = WarmupHMC.ComposedReparametrization{<:_BRMCDARFixedMap}
const _CDARLevelProblem = WarmupHMC.ReparametrizedProblem{<:_CDARLevelMap}

# Earlier level checkpoints put the offset in the fixed map. Their sampler
# coordinates and (phi,c) are identical, including in an ordered chain stage.
# Translate the two metadata tags only. WarmupHMC still checks the entire
# frame, coordinate layout and controls before applying anything.
_cdar_offset_controls(c) = c
_cdar_offset_controls(c::NamedTuple{(:pairs, :chains)}) =
    (; c.pairs, chains=[(; offset=true, chain...) for chain in c.chains])
_cdar_offset_controls(c::NamedTuple{(:ordered, :layout, :stages)}) =
    merge(c, (; stages=map(_cdar_offset_controls, c.stages)))

function WarmupHMC.restore_reparam_controls!(ir::_CDARLevelMap,
        controls::NamedTuple{(:composed, :fixed, :layout, :indexed)})
    fixed = controls.fixed
    if fixed isa NamedTuple && get(fixed, :definition, nothing) === :brm_cdar_levels_v1
        controls = merge(controls, (;
            fixed=merge(fixed, (; definition=:brm_cdar_deviations_v2)),
            indexed=_cdar_offset_controls(controls.indexed)))
    end
    invoke(WarmupHMC.restore_reparam_controls!,
           Tuple{WarmupHMC.ComposedReparametrization,Any}, ir, controls)
end

# As for per-innovation cells (`_outside_cdar_support`): a finite proposal
# whose marginal or innovation SD rounds to zero or infinity has log density
# -Inf, instead of a NaN from dividing a level path by that scale. The scale
# and persistence coordinates are hyperparameters no adaptive cell rewrites,
# so the sampler position holds them in the fixed frame's meaning.
function _outside_cdar_level_support(problem, x)
    for block in problem.reparametrizer.fixed.frame.paths
        # Even with fixed sigma, persistence can drive the innovation SD to zero.
        iszero(block.sigma) || isfinite(x[block.sigma]) || continue
        ls, lq = BRM._adaptive_cdar_frame_scales(block, x)
        s, q = exp(ls), exp(lq)
        if iszero(s) || s == Inf || iszero(q) || q == Inf
            length(x) == LogDensityProblems.dimension(problem) ||
                throw(DimensionMismatch("position length does not match the model dimension"))
            return true
        end
    end
    false
end

function LogDensityProblems.logdensity(problem::_CDARLevelProblem, x::AbstractVector)
    _outside_cdar_level_support(problem, x) && return -Inf
    invoke(LogDensityProblems.logdensity,
        Tuple{WarmupHMC.ReparametrizedProblem,AbstractVector}, problem, x)
end

function LogDensityProblems.logdensity_and_gradient(problem::_CDARLevelProblem,
        x::AbstractVector)
    _outside_cdar_level_support(problem, x) &&
        return (-Inf, zeros(eltype(x), length(x)))
    invoke(LogDensityProblems.logdensity_and_gradient,
        Tuple{WarmupHMC.ReparametrizedProblem,AbstractVector}, problem, x)
end

# Controls report: stage by stage, the order of `centeredness`: pair cells
# (or the learned-order stage's cells, with their current ranks), then every
# level chain's states, path by path, group by group, step by step. A chain
# state's `c = 1` endpoint samples the absolute level path, so that is its
# `target`. A common block's cells are its standardized
# contrasts (`level = (:contrast, i)`).
_accessor_state(a::_CDARMarginalAccessor) = _accessor_state(a.accessor)
_accessor_state(a) = a.state

_cdar_stages(adaptive::WarmupHMC.IndexedReparametrization) = (adaptive,)
_cdar_stages(adaptive::WarmupHMC.OrderedReparametrization) = adaptive.stages

function _cdar_stage_values(stage::WarmupHMC.IndexedReparametrization)
    states = [c for chain in stage.chains for c in chain.c]
    (vcat([Float64(last(p).source.c) for p in stage.pairs], states),
     vcat([Float64(last(p).target.c) for p in stage.pairs], ones(length(states))))
end
_cdar_stage_values(stage::WarmupHMC.AdaptiveStage) =
    (WarmupHMC.reparam_controls(stage.map), copy(stage.map.map.targets))

_centering_state(ir::_CDARLevelMap) = ir
_centering_orders(::_CDARLevelMap) = nothing
function _centering_values(ir::_CDARLevelMap)
    values = map(_cdar_stage_values, _cdar_stages(ir.indexed))
    (reduce(vcat, first.(values)), reduce(vcat, last.(values)))
end

function _cdar_stage_rows!(rows, stage::WarmupHMC.AdaptiveStage, chain, frame, offset,
        values, names, margins)
    learned = stage.map.map
    offset = _control_rows!(rows, learned.state, learned.orders, offset, values, names,
                            margins)
    offset, chain
end

function _cdar_stage_rows!(rows, stage::WarmupHMC.IndexedReparametrization, chain,
        frame, offset, values, names, margins)
    controls, targets = values
    pairs = stage.pairs
    isempty(pairs) || (offset = _control_rows!(rows,
        _accessor_state(first(pairs).second.args[1]), nothing, offset, values, names,
        margins))
    isempty(stage.chains) && return offset, chain
    for block in frame.paths, group in 1:block.n_groups
        markov = stage.chains[chain += 1]
        for (step, index) in enumerate(markov.states)
            cell = (step - 1) * block.n_groups + group
            block.effects[cell] == index || throw(ArgumentError(
                "cdar level chain $chain addresses coordinate $index at step $step, " *
                "but the model metadata requires $(block.effects[cell]); chain order changed"))
            push!(rows, _control_row(offset + 1, index, names, :cdar;
                binding=block.logical, margin=(; predictor=block.logical,
                coefficient=block.term), term=cell, c=controls[offset + 1],
                target=targets[offset + 1]))
            offset += 1
        end
    end
    chain == length(stage.chains) || throw(DimensionMismatch(
        "the cdar level frame has $chain chains but the map has $(length(stage.chains))"))
    offset, chain
end

function _control_rows!(rows, ir::_CDARLevelMap, _, offset, values, names, margins)
    chain = 0
    for stage in _cdar_stages(ir.indexed)
        offset, chain = _cdar_stage_rows!(rows, stage, chain, ir.fixed.frame, offset,
                                          values, names, margins)
    end
    offset
end
