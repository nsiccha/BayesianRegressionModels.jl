# WarmupHMC's side of the grouping-mean split (`src/adaptive_centering_means.jl`):
# the fixed map of a `WarmupHMC.ComposedReparametrization` around whatever
# adaptive map the model's cells have. Selection, transport and checkpoints stay
# WarmupHMC's, and returned positions are the model's own coordinates.
#
# `inner` is another fixed map applied before this one, the `cdar` level frame
# (`_BRMCDARFixedMap`), or `nothing`.
struct _BRMBlockMeansMap{I} <: WarmupHMC.AbstractReparametrization
    means::Vector{BRM._AdaptiveBlockMeans}
    inner::I
    forward::Bool
end

function WarmupHMC.with_logabsdet_jacobian!(y::AbstractVector, map::_BRMBlockMeansMap,
                                            x::AbstractVector)
    if map.forward
        jac = _inner_map!(y, map.inner, x)
        BRM._adaptive_means_to_model!(y, y, map.means)
        return jac, y
    end
    isnothing(map.inner) &&
        return zero(eltype(x)), BRM._adaptive_means_from_model!(y, x, map.means)
    split = BRM._adaptive_means_from_model!(similar(x), x, map.means)
    _inner_map!(y, map.inner, split), y
end
_inner_map!(y, ::Nothing, x) = (copyto!(y, x); zero(eltype(x)))
_inner_map!(y, inner, x) = first(WarmupHMC.with_logabsdet_jacobian!(copyto!(y, x), inner, x))

_inverse_inner(::Nothing) = nothing
_inverse_inner(inner) = WarmupHMC.InverseFunctions.inverse(inner)
WarmupHMC.InverseFunctions.inverse(map::_BRMBlockMeansMap) =
    _BRMBlockMeansMap(map.means, _inverse_inner(map.inner), !map.forward)

const _BLOCK_MEANS_DEFINITION = :brm_block_means_v1
WarmupHMC.reparam_controls(map::_BRMBlockMeansMap) =
    (; definition=_BLOCK_MEANS_DEFINITION, forward=map.forward,
        means=BRM._adaptive_means_definition(map.means),
        inner=isnothing(map.inner) ? nothing : WarmupHMC.reparam_controls(map.inner))

# The hand-written pullback: linear in the coordinates it reads, against an
# Enzyme pass over the whole position on every gradient.
function WarmupHMC._reparam_gradient(backend, map::_BRMBlockMeansMap, x, y, g_y)
    if !map.forward
        g = isnothing(map.inner) ? g_y : WarmupHMC._reparam_gradient(backend, map.inner,
            BRM._adaptive_means_from_model!(similar(x), x, map.means), y, g_y)
        return BRM._adaptive_means_inverse_pullback(x, map.means, g)
    end
    g = BRM._adaptive_means_pullback(y, map.means, g_y)
    isnothing(map.inner) && return g
    WarmupHMC._reparam_gradient(backend, map.inner, x,
        BRM._adaptive_means_from_model!(similar(y), y, map.means), g)
end

const _BlockMeansReparametrization =
    WarmupHMC.ComposedReparametrization{<:_BRMBlockMeansMap}
const _BlockMeansProblem = WarmupHMC.ReparametrizedProblem{<:_BlockMeansReparametrization}

# ---- Composition --------------------------------------------------------------

# `problem`, a wrapper of split cells, composed with the fixed map that returns
# its positions to the model. Without a split block it is the wrapper itself.
_with_block_means(problem, ::Nothing) = problem
function _with_block_means(problem, means::Vector{BRM._AdaptiveBlockMeans})
    isempty(means) && return problem
    inner, adaptive = _fixed_and_adaptive(problem.reparametrizer)
    adaptive, plan = _composable(adaptive, problem.scoring_plan)
    WarmupHMC.ReparametrizedProblem(
        WarmupHMC.ComposedReparametrization(_BRMBlockMeansMap(means, inner, true), adaptive),
        problem.problem, problem.ad_backend; scoring_plan=plan)
end

_fixed_and_adaptive(ir) = (nothing, ir)
_fixed_and_adaptive(ir::WarmupHMC.ComposedReparametrization) = (ir.fixed, ir.indexed)

# WarmupHMC composes an indexed or an ordered map. BRM's scoring plan of an
# indexed map synchronizes the pairs, and a composition hands it itself. An
# ordered map carries its own selection. Any other map is BRM's own, with a
# window rule: one adaptive stage.
_composable(ir::WarmupHMC.IndexedReparametrization, plan::WarmupHMC.CandidateScoringPlan) =
    ir, WarmupHMC.CandidateScoringPlan(plan.prepare, plan.score;
        synchronize! = _SynchronizeIndexed(plan.synchronize!))
_composable(ir::Union{WarmupHMC.IndexedReparametrization,WarmupHMC.OrderedReparametrization},
            _) = ir, nothing
_composable(ir, plan::WarmupHMC.WindowSelectionPlan) =
    WarmupHMC.OrderedReparametrization(WarmupHMC.AdaptiveStage(ir;
        coordinates=_written_coordinates(ir), selection_plan=plan)), nothing

struct _SynchronizeIndexed{F}
    synchronize!::F
end
(s::_SynchronizeIndexed)(ir::WarmupHMC.ComposedReparametrization) = s.synchronize!(ir.indexed)
(s::_SynchronizeIndexed)(ir) = s.synchronize!(ir)

# The coordinates a BRM window-selected map writes: its cells and, under a
# learned order, the correlation coordinates it reorders.
_written_coordinates(ir::WarmupHMC.IndexedReparametrization) = Int[first(p) for p in ir.pairs]
_written_coordinates(ir::BRMOrderedCenteringReparametrization) = vcat(
    Int[_joint_cell_index(ir.state, p) for p in eachindex(ir.targets)],
    (b.cholesky_free for b in ir.state.ranef.blocks if b.ranef.n_terms > 1)...)
_written_coordinates(ir::BRMTotalsBesideCenteringReparametrization) =
    vcat(_written_coordinates(ir.primary), ir.totals.state.indices)

# ---- Evaluation ---------------------------------------------------------------

# The model seen from the split coordinates.
struct _BlockMeansTarget{P}
    problem::P
    means::Vector{BRM._AdaptiveBlockMeans}
end
LogDensityProblems.capabilities(::Type{<:_BlockMeansTarget{P}}) where {P} =
    LogDensityProblems.capabilities(P)
LogDensityProblems.dimension(t::_BlockMeansTarget) = LogDensityProblems.dimension(t.problem)
LogDensityProblems.logdensity(t::_BlockMeansTarget, x::AbstractVector) =
    LogDensityProblems.logdensity(t.problem,
        BRM._adaptive_means_to_model!(similar(x), x, t.means))
function LogDensityProblems.logdensity_and_gradient(t::_BlockMeansTarget, x::AbstractVector)
    y = BRM._adaptive_means_to_model!(similar(x), x, t.means)
    ld, g_y = LogDensityProblems.logdensity_and_gradient(t.problem, y)
    ld, BRM._adaptive_means_pullback(y, t.means, g_y)
end

# The wrapper without the split: BRM's own gradient passes and its guards
# against scales outside the floating-point range dispatch on that map's type,
# so the composition evaluates through it around `_BlockMeansTarget`. The map is
# an indexed one or BRM's own, so building the wrapper synchronizes nothing.
_split_map(ir::_BlockMeansReparametrization) = _split_map(ir.fixed.inner, ir.indexed)
_split_map(::Nothing, ir) = ir
_split_map(::Nothing, ir::WarmupHMC.OrderedReparametrization{<:Tuple{WarmupHMC.AdaptiveStage}}) =
    only(ir.stages).map
_split_map(inner, ir) = WarmupHMC.ComposedReparametrization(inner, ir)

_split_problem(p::_BlockMeansProblem) = WarmupHMC.ReparametrizedProblem(
    _split_map(p.reparametrizer),
    _BlockMeansTarget(p.problem, p.reparametrizer.fixed.means), p.ad_backend)

LogDensityProblems.logdensity(p::_BlockMeansProblem, x::AbstractVector) =
    LogDensityProblems.logdensity(_split_problem(p), x)
LogDensityProblems.logdensity_and_gradient(p::_BlockMeansProblem, x::AbstractVector) =
    LogDensityProblems.logdensity_and_gradient(_split_problem(p), x)

# With a `cdar` level frame inside, the map is ordered and constructing a wrapper
# would derive its learned conditioning order anew on every evaluation. No pass
# of BRM's own dispatches on it, so WarmupHMC evaluates the composition itself,
# behind the frame's guard.
const _WalkedMeansProblem = WarmupHMC.ReparametrizedProblem{
    <:WarmupHMC.ComposedReparametrization{<:_BRMBlockMeansMap{<:_BRMCDARFixedMap}}}

function LogDensityProblems.logdensity(p::_WalkedMeansProblem, x::AbstractVector)
    _outside_cdar_level_support(p, p.reparametrizer.fixed.inner.frame, x) && return -Inf
    invoke(LogDensityProblems.logdensity,
        Tuple{WarmupHMC.ReparametrizedProblem,AbstractVector}, p, x)
end
function LogDensityProblems.logdensity_and_gradient(p::_WalkedMeansProblem, x::AbstractVector)
    _outside_cdar_level_support(p, p.reparametrizer.fixed.inner.frame, x) &&
        return (-Inf, zeros(eltype(x), length(x)))
    invoke(LogDensityProblems.logdensity_and_gradient,
        Tuple{WarmupHMC.ReparametrizedProblem,AbstractVector}, p, x)
end

# ---- Checkpoints and the controls report ----------------------------------------

function _check_split_controls(controls)
    fixed = controls isa NamedTuple ? get(controls, :fixed, nothing) : nothing
    fixed isa NamedTuple && get(fixed, :definition, nothing) === _BLOCK_MEANS_DEFINITION ||
        throw(ArgumentError(
            "these controls were recorded without BRM's separate coordinates for the " *
            "grouping means. Resume with the original BRM version or start a fresh run. " *
            "Only if the factor-slope locations are unchanged can you reuse these controls " *
            "with `adaptive_centering_problem(...; block_means = false)`. " *
            "Supply initial values via centeredness."))
end

# WarmupHMC refuses these controls on every path, because the fixed part differs.
# This method and the resume check below also name the option that reuses them.
function WarmupHMC.restore_reparam_controls!(ir::_BlockMeansReparametrization, controls)
    _check_split_controls(controls)
    invoke(WarmupHMC.restore_reparam_controls!,
           Tuple{WarmupHMC.ComposedReparametrization,Any}, ir, controls)
end

# A resume compares the kinds of scoring plan first. The map without the split
# may have another kind (a learned order's own), so say what differs before that.
function WarmupHMC._check_candidate_scoring_compatible(p, lpdf::_BlockMeansProblem)
    _check_split_controls(get(p, :reparam_sources, nothing))
    invoke(WarmupHMC._check_candidate_scoring_compatible, Tuple{Any,Any}, p, lpdf)
end

_reported_map(ir) = ir
_reported_map(ir::_BlockMeansReparametrization) = _split_map(ir)

# A split block's cells are no levels: the head coordinate is the block's mean,
# each other one the contrast at its level.
_label_split_cells(rows, ir) = rows
function _label_split_cells(rows, ir::_BlockMeansReparametrization)
    kinds = BRM._adaptive_split_kinds(ir.fixed.means)
    map(row -> merge(row, (; level=BRM._adaptive_split_level(kinds, row.index, row.level))),
        rows)
end
