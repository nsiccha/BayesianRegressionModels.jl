# src/nlme_laplace.jl — the per-unit (embedded) Laplace approximation of an
# RK-lowered population model.
#
# With f(u) the RK sampler density over the packed unconstrained point
# u = (φ, z_1, …, z_n), where z_i are unit i's standardized random effects
# (`BRMNLMEView.subject_coordinates`) and φ is every other coordinate, units are
# conditionally independent given φ: f is a sum of one term per unit in z_i
# plus a term in φ alone. Integrating every z_i out by a Laplace approximation
# at its conditional mode ẑ_i(φ) gives the marginal
#
#     L(φ) = f(φ, ẑ) + Σ_i d_i/2 log 2π − 1/2 Σ_i log det(−H_i),
#
# H_i = ∇²_{z_i z_i} f at (φ, ẑ). It is exact when f is Gaussian in z. Its
# gradient follows from the implicit-function theorem (the approach of TMB and
# of Stan's `laplace_marginal`):
#
#     ∇L = ∇_φ f + 1/2 Σ_m T_m[φ] + 1/2 (∇²f w)[φ],
#
# where T_m = D³f[v_m, v_m, ·], v_m holds column m of C_i⁻ᵀ in every unit's
# block (−H_i = C_i C_iᵀ; units never interact, so one colored direction per
# within-unit position serves every unit), and w_i = (−H_i)⁻¹ Σ_m T_m[z_i].
# Connected units, whose size grows with the subjects a few shared effects join,
# take a structural coloring of their cells' supports for both sums instead
# (src/nlme_laplace_coloring.jl).

const _BRM_LAP_MAXITER = 200

# An optimizer often asks for the value and then the gradient at one point, or
# the other way round, in separate calls (Pathfinder's L-BFGS does, through
# Optimization and NLSolversBase), and each call would repeat the whole mode
# search. Each Laplace problem keeps its last mode search with the exact
# population point it was made at (`p.last`), and a call at that same point
# reuses it. A search depends on the point alone, never on earlier evaluations,
# so this returns what a new search would. The record is dropped before every
# new search, so a search that raises cannot leave an earlier point's state
# behind it in workspaces the two share (the sparse factor), and wherever a
# problem's numerical setup changes (`_brm_spl_algebra!`, a plan's target).
function _brm_laplace_last!(search!, p, φ::AbstractVector)
    last = p.last
    last !== nothing && isequal(last.φ, φ) && return last.state
    p.last = nothing
    state = search!(p, φ)
    p.last = (; φ=collect(Float64, φ), state)
    state
end

# A copy (one per chain) runs its own searches: it starts without the last one,
# so its first evaluation exercises its own workspaces.
function _brm_laplace_deepcopy(p, stackdict::IdDict)
    haskey(stackdict, p) && return stackdict[p]
    fields = map(fieldnames(typeof(p))) do f
        f === :last ? nothing : Base.deepcopy_internal(getfield(p, f), stackdict)
    end
    stackdict[p] = typeof(p)(fields...)
end

"""
    BRMLaplaceProblem
    brm_laplace_problem(backend::RKBRMI; ad_backend, subject_group=nothing,
        nested_groups=NamedTuple(), shared_groups=(), unit_partition=:subjects, tol=1e-24, maxiter=200,
        structured=:auto, integrate=nothing, max_cell_width=128,
        solver=:auto, matrixfree=MatrixFreeLaplace(), progress=nothing)

Integrate every unit's standardized random effects out of an RK-lowered model
by a Laplace approximation at their conditional mode, leaving the population
coordinates for HMC. The units, and which coordinates are their random
effects, are the partition of [`brm_nlme_view`](@ref); every other packed
coordinate (population coefficients, scalars, shared latents and the
random-effect scales and correlation factors) is a population coordinate.

The returned problem implements the LogDensityProblems interface (order 1)
over the population coordinates, in packed order (`problem.names`). Its log
density is the Laplace approximation of the model's marginal log posterior
density in those unconstrained coordinates, exact when the model is Gaussian
in the random effects and exact determinant algebra is selected (see `solver`
below). Each evaluation finds every unit's mode by continuation from the prior:
it starts the effects at their prior's mode and follows each unit's mode while
the likelihood's weight rises from 0 to 1, in steps of at most 1/10 that each
unit shortens for itself wherever plain Newton steps would leave its mode. (A
sparse component or structured unit whose density is known to be log-concave has
one mode and needs no path: it is searched at weight 1 with a backtracking line
search.) Below weight 1 the whole-model and sparse searches can use a
sharp corner as the starting point for the next weight. At weight 1 each
unit still has to converge. Its Newton decrement gᵀ(−H)⁻¹g must fall to
`tol` or reach the rounding floor. The log determinant moves
with the modes to first order; the standardized draws' N(0, I) prior makes
−H ≥ I for log-concave likelihoods, so the default `tol` keeps the modes to
about 1e-12. The gradient comes from the implicit-function theorem with
third-derivative contractions of the model density.

Two kinds of population point have log density `-Inf`, which a sampler treats
as a divergent step, as at the extreme points a diverging warm-up trajectory
reaches:

- the model's density, gradient or unit Hessians overflow during the mode
  search, or the sparse problem cannot factor the final conditional precision
  as positive definite. `problem.nonfinite` counts these points;
- a unit's search at one weight has not converged after `maxiter` Newton steps
  (default 200), as when a start lies far up an exponential's slope, where
  Newton gains about one unit per step; `problem.unconverged` counts them, and a warning names the point,
  the unit and its last decrements. At a point a sampler would accept this
  marks a defect.

A mode search must not depend on preceding evaluations: in a non-concave
conditional density, a warm start can select a different local maximum and
change the target. Continuation from the prior defines a single-mode
approximation at the mode connected to the prior's mode, which changes only
where that mode ceases to exist before the weight reaches 1: the search then goes
on from the mode the density leads to there, and the marginal can jump.
`problem.folds` counts evaluations in which a unit met such a point. This does not
sum over multiple conditional modes or guarantee a global maximum.

A problem holds the last result and prepared AD workspaces as mutable state: use one per chain
(`deepcopy` gives a copy its own prepared AD workspaces).
A call at the same population point as the last mode search (bit for bit), such as
an optimizer's value and then gradient at one point, reuses that search instead of
repeating it, and returns what a new search would; the counters above count it once.
A copy starts without it.

When every likelihood term's parameters depend on its unit's random effects
only through linear predictors (Poisson-log, Bernoulli/binomial-logit,
negative-binomial or Gamma with log mean and log shape, Normal; unweighted,
uncensored, flat groupings), the problem is a
[`BRMStructuredLaplaceProblem`](@ref): each unit's mode is its own Newton
search on its own rows from per-row derivatives, and the gradient
is one reverse sweep of the likelihood parameters. Otherwise it is a
`BRMLaplaceProblem`, which differentiates the whole model. `structured=true`
requires the first (refusing with the reason), `false` forces the second.

A `BRMLaplaceProblem` assembles the units' Hessians from η Hessian-vector
products and its gradient from third-order contractions, each one pass over
the whole model. By default it takes one of each per within-unit position, so
their number follows the largest unit. With `unit_partition = :connected`, a
unit can join many subjects through a few effects they all read (one site's
effect read with every path through the site), and it then takes one product
per color of a star coloring of its likelihood cells' structural supports, and
two contractions per color: their number follows the effects one cell couples,
not the unit's size. It falls back to positions where they are fewer.

Declared independent Gaussian vectors can also be named by declaration, e.g.
`integrate = (:field,)` for `field[1:n] .~ Normal.(mean, scale)`. Their means
and scales can depend on outer coordinates; each element retains its authored
coordinate and prior. Width screening applies to the whole vector.

`integrate = :auto` chooses the latent terms itself ([`brm_laplace_plan`](@ref)
with its defaults): every term only Normal rows read, and every term read by
counts, binomial rows or `@plate` cells whose per-block importance diagnostic
admits it. `integrate = plan` takes a [`BRMLaplacePlan`](@ref) as given; the
problem's `plan` field holds the plan it was built from. With `integrate`,
`progress` reports the preparation through Treebars as in
[`brm_laplace_plan`](@ref).

`integrate = :g` or `integrate = (:g, :h, …)` instead integrates every level
of the named grouping columns' latent blocks by one sparse Laplace, whatever
their nesting: random-effect blocks over the grouping, `cdar(step; by=g)` walks
(their standardized innovations) and `car(g; edges)` fields over an area column
(ICAR values under their graph precision, BYM2's iid parts too; the default
lowering, not `car_units`). Groupings may be crossed, nested with any number
of levels per parent, or cut across the NLME units. The problem is then a
[`BRMSparseLaplaceProblem`](@ref) over every other coordinate, the latent
draws of the other groupings included. The name `:coefficients` adds the
formula's population coefficients, each one its own integrated block (each
level of a factor block with per-level priors too). INLA keeps fixed effects
in the latent Gaussian field the same way. Every coefficient must have a
Normal prior of constant mean and scale: literal numbers, scalar data fields
or `name = constant(expr)` values. A field's
per-component soft sum-to-zero stays out of the sparse factor (Woodbury);
every component must be read by some row. Every observation is a regression response of one of the
structured problem's four families, whose rows it shares, or sits in a
`@plate` cell. A cell is one term over the coordinates it reads, its gradient,
Hessian block and third derivatives by Enzyme over that selection
(ReactiveKernelsPPL's compact-cell AD), which needs the Enzyme dogfood line
from `7a886d9`. The integrated effects' negative
Hessian `I + Cᵀ W C` (with the cells' blocks added) has sparse local structure;
each group of integrated effects that share likelihood terms
(a unit, or the units a crossed grouping joins) takes its own Newton steps,
backtracking and stop. `subject_group`, `nested_groups`, `shared_groups` and
`structured` describe the per-unit Laplace and do not apply with it.

For the `integrate` path, `solver=:auto` keeps exact algebra on components of
at most `matrixfree.exact_limit` coordinates (default 1024) and uses operator
solves and approximate determinants on larger components. `solver=:exact`
retains the sparse Cholesky/augmented-factor implementation, while
`solver=:matrixfree` forces operator algebra. [`MatrixFreeLaplace`](@ref)
configures fixed probes, numerical tolerances and iteration caps. The
large-component gradient differentiates the reported finite determinant
approximation, including its dependence on the conditional mode. Probes and
policy stay fixed throughout a prepared target's use and copies.
`problem.algebra.diagnostics` reports per-component determinant probe MCSE;
this is not a bound on the error of Laplace integration.
Operator curvature checks cover Krylov search directions; they do not certify
global positive definiteness. Failed capped linear solves raise an error.

`subject_group`, `nested_groups` and `shared_groups` are those of
[`brm_nlme_view`](@ref); the shared latents (a block over a grouping in
`shared_groups`, a `car(...)` field) are population coordinates.
Refused, with [`BRMNLMEViewError`](@ref): everything `brm_nlme_model`
refuses, including Student-t random-effect blocks.
"""
mutable struct BRMLaplaceProblem{M<:BRMNLMEModel,B}
    model::M
    ad_backend::B
    population::Vector{Int}
    names::Vector{Symbol}
    third::Base.RefValue{Any}
    u::Vector{Float64}
    factors::Base.RefValue{Any}
    tol::Float64
    maxiter::Int
    nonfinite::Int
    unconverged::Int
    # evaluations in which a unit's followed mode ceased to exist along its
    # path (`_BRMLapPath`)
    folds::Int
    # a structural coloring of the units' η Hessian, or `nothing` for one
    # direction per within-unit position (src/nlme_laplace_coloring.jl)
    coloring::Union{Nothing,_BRMLaplaceColoring}
    # the last mode search and its population point (`_brm_laplace_last!`)
    last::Any
end

Base.deepcopy_internal(p::BRMLaplaceProblem, stackdict::IdDict) =
    _brm_laplace_deepcopy(p, stackdict)

Base.show(io::IO, p::BRMLaplaceProblem) = print(io, "BRMLaplaceProblem(",
    length(p.population), " population coordinates, ",
    length(p.model.view.levels), " units, ",
    sum(length, p.model.view.subject_coordinates), " integrated random effects)")

function brm_laplace_problem(backend::RKBRMI; ad_backend, subject_group=nothing,
        nested_groups=NamedTuple(), shared_groups=(), unit_partition=:subjects, tol=1e-24,
        maxiter=_BRM_LAP_MAXITER, structured=:auto, integrate=nothing, max_cell_width=128,
        solver=nothing, matrixfree=nothing, progress=nothing)
    max_cell_width = _brm_spl_width_limit(max_cell_width)
    integrate === nothing && progress !== nothing && throw(ArgumentError(
        "brm_laplace_problem: `progress` reports the sparse Laplace's preparation, which needs `integrate`"))
    policy = integrate isa BRMLaplacePlan ? integrate.algebra_policy :
        (; solver=:auto, matrixfree=MatrixFreeLaplace())
    solver = something(solver, policy.solver)
    matrixfree = something(matrixfree, policy.matrixfree)
    if integrate !== nothing
        subject_group === nothing && isempty(nested_groups) && isempty(shared_groups) &&
            structured === :auto && unit_partition === :subjects || throw(ArgumentError("brm_laplace_problem: " *
            "integrate = $(repr(integrate)) chooses the integrated effects itself; " *
            "subject_group, nested_groups, shared_groups and structured describe the " *
            "per-unit Laplace and do not apply with it"))
        integrate === :auto && return _brm_sparse_laplace_problem_from_plan(backend,
            _brm_laplace_plan(backend; ad_backend, integrate=:auto, sample=(),
                ess_floor=0.5, draws=200, at=nothing, rng=Random.Xoshiro(20261031), tol,
                maxiter, max_cell_width, solver, matrixfree, progress); ad_backend, tol, maxiter,
                solver, matrixfree, progress)
        integrate isa BRMLaplacePlan && return _brm_sparse_laplace_problem_from_plan(
            backend, (; plan=integrate, problem=nothing); ad_backend, tol, maxiter,
            solver, matrixfree, progress)
        return _brm_sparse_laplace_problem(backend, integrate; ad_backend, tol, maxiter,
            max_cell_width, solver, matrixfree, progress)
    end
    solver in (:auto, :exact) || throw(ArgumentError(
        "brm_laplace_problem: solver=:matrixfree applies to the integrate path"))
    structured in (:auto, true, false) || throw(ArgumentError(
        "brm_laplace_problem: structured = $(repr(structured)); pass :auto, true or false"))
    if structured !== false
        view = brm_nlme_view(backend; subject_group, nested_groups, shared_groups, unit_partition)
        observations = _brm_slap_observations(backend)
        refusal = _brm_slap_refusal(backend, view, observations)
        refusal === nothing && return _brm_structured_laplace_problem(backend, view,
            observations.responses; ad_backend, tol, maxiter)
        structured === true && _brm_nlme_error(
            "brm_laplace_problem: structured = true, but the model has no row structure: " *
            refusal)
    end
    m = brm_nlme_model(backend; ad_backend, subject_group, nested_groups,
        shared_groups, unit_partition)
    population = findall(!=(:subject_effect), m.view.role)
    BRMLaplaceProblem(m, ad_backend, population, m.view.coordinates[population],
        Ref{Any}(nothing), copy(m.unit), Ref{Any}(nothing), Float64(tol), Int(maxiter),
        0, 0, 0, _brm_laplace_coloring(m.view), nothing)
end

# Implemented by `BayesianRegressionModelsReactiveKernelsEnzymeExt`: a prepared
# third-order query of the sampler density, and its contractions
# `D³f(u)[v, v, ·]`, one full-length vector per direction `v`.
function _rk_laplace_third_query end
function _rk_laplace_third end

function _brm_laplace_third_query(p::BRMLaplaceProblem)
    p.third[] === nothing || return p.third[]
    p.third[] = _rk_laplace_third_query(p.model.backend, p.model.prepared, p.ad_backend)
end

# Each unit's share of the sampler density, up to constants: its attributed
# observation densities and its standardized draws' N(0, I) prior.
function _brm_laplace_unit_values(m::BRMNLMEModel, pointwise, u)
    values = _brm_nlme_sum_by_subject(m, pointwise)
    for (i, block) in enumerate(m.view.subject_coordinates)
        values[i] -= 0.5 * sum(abs2, view(u, block))
    end
    values
end

_brm_laplace_finite(x) = all(isfinite, x)

# A population point whose mode search overflows: the model density is not
# finite near it, so it scores -Inf.
function _brm_laplace_nonfinite!(p::BRMLaplaceProblem, u, iterations)
    p.nonfinite += 1
    (; u, value=-Inf, finite=false, iterations)
end

function _rk_nlme_is_numerical_failure end

function _brm_laplace_evaluate(m::BRMNLMEModel, u::Vector{Float64})
    gradient = Vector{Float64}(undef, length(u))
    value, gradient, pointwise = try
        _rk_value_gradient_and_pointwise!(m.sampler, gradient, u)
    catch err
        _rk_nlme_is_numerical_failure(err) || rethrow()
        # A failed solve leaves no retained pointwise values for this batch.
        # Backtrack the trial, or reject the population point at the first step.
        return (; value=-Inf, gradient=fill!(gradient, NaN),
            units=fill(-Inf, length(m.view.subject_coordinates)))
    end
    (; value, gradient, units=_brm_laplace_unit_values(m, pointwise, u))
end

# The Cholesky factor of −H; `nothing` when −H is not positive definite.
function _brm_laplace_factor(block)
    F = cholesky(Symmetric(-block); check=false)
    issuccess(F) ? F : nothing
end

# A Newton step for one unit. Away from its mode a unit's density need not be
# concave (a likelihood that is not log-concave in its effects, such as a
# random effect on a negative-binomial shape). The step then uses −H with its
# eigenvalues reflected to their magnitudes and floored at 1, the curvature of
# the standardized draws' prior: an ascent direction scaled by the curvature
# along each eigenvector.
function _brm_laplace_step(block, g)
    F = _brm_laplace_factor(block)
    F === nothing || return F \ g
    E = eigen(Symmetric(-block))
    E.vectors * ((E.vectors' * g) ./ max.(abs.(E.values), 1.0))
end

# The continuation density's unit value (`v` a unit's density) or gradient
# (`v` its gradient) at stage s, for the unit's standardized effects z.
_brm_laplace_blend(s, v::Real, z) = s * v - (1 - s) * sum(abs2, z) / 2
_brm_laplace_blend(s, v::AbstractVector, z) = s .* v .- (1 - s) .* z

# A Newton step for one unit (`_brm_laplace_step`) and whether it is the plain
# Newton step.
function _brm_laplace_step_exact(block, g)
    F = _brm_laplace_factor(block)
    F === nothing || return F \ g, true
    _brm_laplace_step(block, g), false
end

# A plain Newton step's decrement below 1e-8 that has stopped shrinking fourfold
# is either at the rounding floor the density's scale sets, or in a stretch where
# Newton converges only linearly: on an exponential's slope it falls by a factor
# e per step, along a stiff curved valley more slowly, and the gradient is far
# from zero there. The gradient tells them apart. Moved a small fraction ξ along
# the Newton direction, a gradient that curvature sets scales by 1 − ξ, up to
# order ξ²; one that rounding sets stays put or jumps. So a candidate is at its
# floor when r = g(z + ξδ) − (1 − ξ) g(z), in the decrement's norm, is at least
# half the expected response ξ√λ.
const _BRM_LAP_FLOOR_PROBE = 1 / 64
_brm_lap_floor_candidate(λ, previous, tol) = tol < λ <= 1e-8 && λ >= previous / 4
_brm_lap_at_floor(ρ, λ) = ρ >= (_BRM_LAP_FLOOR_PROBE / 2)^2 * λ

# Whether a mode search takes the step of length t along a direction of
# decrement λ (the density's slope along it at t = 0), which moves the density
# from f to ft and its slope along the direction to `slope`.
#
# Armijo's test asks for a gain of at least 1e-4 t λ. Near the mode the gain
# (λ/2 for a full Newton step) falls below what f can show: a density of
# magnitude 3e7 has neighbouring floating-point values 3.7e-9 apart, so a
# decrement of 1.5e-8 changes it by two of them and the two sums' own rounding
# decides the comparison. A refused step then backtracks to nothing and the
# search repeats it until its budget is spent. So where f and ft differ by less
# than the density's rounding error (`_BRM_LAP_VALUE_ROUNDING`, relative) the
# slope decides, which the gradient gives without that cancellation: the step
# is taken when slope ≥ (2 × 1e-4 − 1) λ. On a quadratic that is Armijo's test
# exactly (its gain is t (λ + slope) / 2). This is Hager and Zhang's
# approximate Wolfe condition (their CG_DESCENT line search, which
# `brm_laplace_mode` uses through LineSearches.HagerZhang), with their relative
# bound on the value's error set at this rounding level instead of 1e-6. A
# trial that lowers the density by more than its rounding error is refused as
# before.
const _BRM_LAP_ARMIJO = 1e-4
const _BRM_LAP_VALUE_ROUNDING = 1e-12
@inline function _brm_lap_gains(ft, f, t, λ, slope)
    ft >= f + _BRM_LAP_ARMIJO * t * λ && return true
    ft >= f - _BRM_LAP_VALUE_ROUNDING * abs(f) && slope >= (2 * _BRM_LAP_ARMIJO - 1) * λ
end

# A small decrement on one side of a corner can still give a large loss
# across it. Keep the rounding shortcut except in damped intermediate searches.
_brm_lap_skip_gain(λ, damped, weight) = λ <= 1e-8 && (!damped || weight == 1)

# The path from the prior's mode. A unit's mode is followed while the weight of
# its likelihood rises from 0 to 1: numerical continuation in the weight, with
# each unit's own step (units never share one). Between the stages of
# `_brm_lap_stages`, the longest steps, a unit's next weight is searched from its
# last mode by plain Newton steps alone, and that mode counts as lost as soon as
#
# - its precision is not positive definite,
# - a full Newton step does not raise its density (`_brm_lap_gains`), or
# - Newton contracts too slowly (`_brm_lap_strays`).
#
# The unit then goes back to its last mode and tries a quarter of the step (a
# sixteenth from the prior's mode, where the right step can lie orders of
# magnitude below a stage); each mode it holds doubles the step again, except the
# first after a loss. The first Newton step at a new weight is the path's tangent
# step (the gradient there is the weight's change times the likelihood's), so no
# separate predictor is taken.
#
# A step below `_BRM_LAP_STEP_FLOOR` of the weight means that the mode ceases to
# exist there (a fold), which no shorter step passes. One damped search
# (shifted precision, backtracking) `_BRM_LAP_FOLD_JUMP` of the weight further on
# picks the mode the density then leads to, and the path goes on from it. The
# density is nearly flat there, so a Newton step can pass over the next mode:
# each step moves a unit by at most one prior standard deviation
# (`_brm_lap_reach`). Every choice depends on the population point alone, never on
# earlier evaluations.
#
# HomotopyContinuation.jl's path tracker controls its steps alike: it rejects on
# the contraction and does not lengthen a step straight after a rejection. Stan's
# `laplace_marginal` and TMB's inner problem follow no path: they take the mode
# their start leads to, zero effects or the last best modes.
const _BRM_LAP_STEP_SHRINK = 1 / 4
const _BRM_LAP_FIRST_SHRINK = 1 / 16
const _BRM_LAP_STEP_GROW = 2.0
const _BRM_LAP_STEP_FLOOR = 1e-4
const _BRM_LAP_FOLD_JUMP = 1e-2
const _BRM_LAP_REACH = 1.0
# At weight 0 the mode always exists, so its floor only ends a search whose
# likelihood is too steep for any weight.
const _BRM_LAP_STEP_TINY = 1e-30
# The stopping decrements below weight one (`_brm_lap_tol`): the least, and the
# factor of the squared step in the weight.
const _BRM_LAP_STAGE_TOL = 1e-12
const _BRM_LAP_PATH_TOL = 1e-3
# Weights a unit may try in one evaluation. Past that it takes the rest of the
# stages damped, as after a fold.
const _BRM_LAP_PATH_TRIES = 2000

struct _BRMLapPath
    stages::Int         # 1 for a density known to have one mode, which needs no path
    stage::Int          # the stage being walked, which ends at weight stage / stages
    follow::Bool        # false: each stage is one damped search
    weight::Float64     # the weight of the last mode held: 1 at the path's end
    step::Float64       # the next step in the weight
    target::Float64     # the weight now searched
    damped::Bool        # whether that search may leave plain Newton steps
    rejected::Bool      # the last target was lost: holding the next keeps the step
    tries::Int          # targets lost or held so far
    folds::Int          # modes that ceased to exist
end

# A unit's path at the prior's mode, with the stages of `_brm_lap_stages`.
_brm_lap_path(stages) = _brm_lap_aim(length(stages), 1, length(stages) > 1, 0.0,
    1 / length(stages), false, 0, 0)

# The path with its next target: the stage's end, or short of it by the step.
function _brm_lap_aim(stages, stage, follow, weight, step, rejected, tries, folds;
        damped=!follow)
    stop = stage / stages
    target = !follow || weight + step >= stop * (1 - 1e-12) ? stop : weight + step
    _BRMLapPath(stages, stage, follow, weight, step, target, damped, rejected, tries, folds)
end

# Keep damping for one more weight when leaving a sharp corner. Otherwise a
# corner persisting over several weights would trigger a fresh fold at each one.
function _brm_lap_held(q::_BRMLapPath; corner=false)
    step = q.rejected ? q.step : min(_BRM_LAP_STEP_GROW * q.step, 1 / q.stages)
    stage = min(q.stages, q.target == q.stage / q.stages ? q.stage + 1 : q.stage)
    _brm_lap_aim(q.stages, stage, q.follow, q.target, step, false, q.tries + 1, q.folds;
        damped=corner || !q.follow)
end

# The search at the target lost the mode: a shorter step, or past a fold.
function _brm_lap_lost(q::_BRMLapPath)
    tried = q.target - q.weight
    q.tries >= _BRM_LAP_PATH_TRIES && return _brm_lap_aim(q.stages, q.stage, false,
        q.weight, q.step, true, q.tries + 1, q.folds + 1)
    step = tried * (q.weight == 0 ? _BRM_LAP_FIRST_SHRINK : _BRM_LAP_STEP_SHRINK)
    step < max(_BRM_LAP_STEP_FLOOR * q.weight, _BRM_LAP_STEP_TINY) ||
        return _brm_lap_aim(q.stages, q.stage, true, q.weight, step, true, q.tries + 1,
            q.folds)
    target = min(q.stage / q.stages, q.weight + max(_BRM_LAP_FOLD_JUMP * q.weight, tried))
    _BRMLapPath(q.stages, q.stage, true, q.weight, target - q.weight, target, true, false,
        q.tries + 1, q.folds + 1)
end

# Whether a plain Newton step's decrement λ, after one of `previous`, contracts
# too slowly to trust that the unit on path q stays beside the mode it follows.
# √(λ / previous) is the ratio of successive step lengths in the precision's norm.
# Above 1/2 it rules out the Newton–Kantorovich condition, under which the only
# mode near the start is the one Newton finds. The step from the prior's mode must
# contract by 1/8, HomotopyContinuation.jl's bound: it is the longest one for the
# effects, and with 1/2 it could pass over a fold at a weight of a few thousandths
# into a mode many prior standard deviations away. Below 1e-8 the step is in
# Newton's quadratic region, where rounding can hold the decrement up
# (`_brm_lap_floor_candidate`).
_brm_lap_strays(λ, previous, q::_BRMLapPath) =
    λ > 1e-8 && λ > previous / (q.weight == 0 ? 64 : 4)

# The part a search on path q takes of a step whose length is `len` prior standard
# deviations. A density known to have one mode is searched with full steps.
_brm_lap_reach(q::_BRMLapPath, len) =
    q.damped && q.stages > 1 ? min(1.0, _BRM_LAP_REACH / len) : 1.0

# The decrement at which path q's search stops, with `tol` at weight one. Below
# it, a mode is only the next search's start. The mode moves in proportion to the
# step in the weight, so a decrement in proportion to the squared step leaves the
# search the same small part of its own step behind: loose on long steps, whose
# remainder the next search takes back anyway, and tight on the short steps near
# a fold, from where a search that lags can pass over the mode next to it. A
# damped search goes on to the least one, since a nearly flat stretch past a fold
# can have a small decrement without being at a mode.
_brm_lap_tol(q::_BRMLapPath, tol) = q.target == 1 ? tol : max(tol, _BRM_LAP_STAGE_TOL,
    q.damped ? 0.0 : _BRM_LAP_PATH_TOL * (q.target - q.weight)^2)

# In a damped intermediate search, probe only on arrival or when unmodified
# steps stop contracting. A shifted or reflected direction is ineligible.
_brm_lap_corner_candidate(q, λ, previous, taken, tol) =
    q.damped && q.target < 1 && λ > _brm_lap_tol(q, tol) &&
    (taken == 0 || λ >= previous / 4)

# At a corner the gradient on either smooth piece can point straight across
# to the other piece. Both directions then lower the density, even very close
# to the current point. Check that the loss on each side is resolved and roughly
# proportional to distance at two scales. A smooth peak gives a quadratic loss.
# This tests a direction only: the point can seed another damped search below
# weight one, but cannot supply a mode or curvature for the Laplace approximation.
function _brm_lap_corners!(loss!, corner, fc)
    near = similar(fc); far = similar(fc)
    for t in (1 / 64, -1 / 64)
        loss!(near, t / 16)
        for c in eachindex(corner)
            corner[c] &= isfinite(near[c]) && near[c] > 32 * eps(fc[c])
        end
        any(corner) || break
        loss!(far, t)
        for c in eachindex(corner)
            # A linear loss grows 16-fold (allow 25% error), a quadratic 256-fold.
            corner[c] &= isfinite(far[c]) && 12 * near[c] <= far[c] <= 20 * near[c]
        end
        any(corner) || break
    end
    corner
end

# One whole-model evaluation per distance, with each candidate at its own
# weight. Reset dropped candidates to their current point before the next probe.
function _brm_laplace_corners!(corner, m, weights, u, current, steps)
    blocks = m.view.subject_coordinates
    value(i, units, point) = _brm_laplace_blend(weights[i], units[i], view(point, blocks[i]))
    fc = [value(i, current.units, u) for i in eachindex(blocks)]
    probe_u = similar(u)
    _brm_lap_corners!(corner, fc) do out, t
        copyto!(probe_u, u)
        for (i, block) in enumerate(blocks)
            corner[i] && (probe_u[block] .+= t .* steps[i])
        end
        probe = _brm_laplace_evaluate(m, probe_u)
        for i in eachindex(blocks)
            out[i] = fc[i] - value(i, probe.units, probe_u)
        end
    end
end

# Which of the candidate units are at their rounding floor (above), by one
# evaluation at every candidate's probe point. `weights` holds each unit's weight.
function _brm_laplace_at_floor(m, weights, u, current, hessians, steps, decrements, candidate)
    blocks = m.view.subject_coordinates
    ξ = _BRM_LAP_FLOOR_PROBE
    probe_u = copy(u)
    for (i, block) in enumerate(blocks)
        candidate[i] && (probe_u[block] .+= ξ .* steps[i])
    end
    probe = _brm_laplace_evaluate(m, probe_u)
    map(eachindex(blocks)) do i
        candidate[i] || return false
        block = blocks[i]
        s = weights[i]
        r = _brm_laplace_blend(s, view(probe.gradient, block), view(probe_u, block)) .-
            (1 - ξ) .* _brm_laplace_blend(s, view(current.gradient, block), view(u, block))
        all(isfinite, r) || return false
        direction, _ = _brm_laplace_step_exact(s * hessians[i] - (1 - s) * I, r)
        _brm_lap_at_floor(dot(r, direction), decrements[i])
    end
end

"""
    _brm_laplace_mode!(p::BRMLaplaceProblem, φ) -> state

Every unit's conditional mode at population point `φ`, by continuation from
zero standardized effects, independently of preceding evaluations: Newton's
method on the continuation density (1 − s)·(−|z|²/2) + s·f, which is the
standardized effects' prior plus s times the rest of the sampler density f, as
each unit's weight s rises to 1 along its own path (`_BRMLapPath`). The modes
reached are the ones connected to the prior's mode.
`state` holds the packed point `u`
at the modes, the sampler density's `value` and `gradient` there, each unit's
Hessian block, the Cholesky factor of its negation, and the number of Newton
steps taken. A call at the point of the last search returns that search's
`state` (`_brm_laplace_last!`); callers only read it.
"""
_brm_laplace_mode!(p::BRMLaplaceProblem, φ::AbstractVector) =
    _brm_laplace_last!(_brm_laplace_search!, p, φ)

function _brm_laplace_search!(p::BRMLaplaceProblem, φ::AbstractVector)
    m = p.model
    blocks = m.view.subject_coordinates
    length(φ) == length(p.population) || throw(DimensionMismatch(
        "the population point has length $(length(φ)), the problem has " *
        "$(length(p.population)) population coordinates"))
    # Previous modes can belong to another basin. Even a converged search
    # from them need not define the same density at this population point.
    u = zeros(length(p.u))
    u[p.population] .= φ
    current = _brm_laplace_evaluate(m, u)
    isfinite(current.value) && _brm_laplace_finite(current.gradient) ||
        return _brm_laplace_nonfinite!(p, u, 0)
    # The density is a black box here, so its concavity in the effects is
    # unknown: every evaluation takes all stages.
    units = eachindex(blocks)
    paths = fill(_brm_lap_path(_brm_lap_stages(false)), length(blocks))
    # each unit's last mode held, which a lost search goes back to
    modes = [u[block] for block in blocks]
    previous = fill(Inf, length(blocks))
    taken = zeros(Int, length(blocks))      # Newton steps at each unit's target
    corner = falses(length(blocks))
    total = 0
    history = Vector{Float64}[]
    # The blocks are the model density's own Hessian, which a unit's weight
    # enters only through the step below: they change only where `u` does.
    hessians = nothing
    # Every unit walks its own path; one at its end rests until all are.
    while any(q -> q.weight < 1, paths)
        if hessians === nothing
            hessians = _brm_laplace_hessian_blocks(p, u)
        end
        moving = [q.weight < 1 for q in paths]
        # A unit on its path goes back from a step to a point without curvature.
        curved = [_brm_laplace_finite(h) for h in hessians]
        all(i -> curved[i] || (taken[i] > 0 && !paths[i].damped), units) ||
            return _brm_laplace_nonfinite!(p, u, total)
        weights = [q.target for q in paths]
        steps = [zeros(length(block)) for block in blocks]
        exact = trues(length(blocks))
        decrements = zeros(length(blocks))
        for i in units
            moving[i] && curved[i] || continue
            g = _brm_laplace_blend(weights[i], view(current.gradient, blocks[i]),
                view(u, blocks[i]))
            steps[i], exact[i] = _brm_laplace_step_exact(
                weights[i] * hessians[i] - (1 - weights[i]) * I, g)
            decrements[i] = dot(g, steps[i])
        end
        push!(history, decrements)
        lost = [moving[i] && !paths[i].damped &&
            (!curved[i] || !exact[i] ||
             _brm_lap_strays(decrements[i], previous[i], paths[i])) for i in units]
        # A unit is at its mode once its Newton decrement is below its tolerance,
        # or at its rounding floor on a plain Newton step
        # (`_brm_lap_floor_candidate`, `_brm_laplace_at_floor`). A modified step's
        # decrement can shrink slowly away from the mode.
        held = [moving[i] && !lost[i] && decrements[i] <= _brm_lap_tol(paths[i], p.tol)
            for i in units]
        candidate = [moving[i] && !lost[i] && !held[i] && exact[i] &&
            _brm_lap_floor_candidate(decrements[i], previous[i],
                _brm_lap_tol(paths[i], p.tol)) for i in units]
        any(candidate) && (held .|= _brm_laplace_at_floor(m, weights, u, current, hessians,
            steps, decrements, candidate))
        for i in units
            corner[i] = exact[i] && _brm_lap_corner_candidate(paths[i], decrements[i],
                previous[i], taken[i], p.tol)
        end
        any(corner) && _brm_laplace_corners!(corner, m, weights, u, current, steps)
        trial_u = copy(u)
        scale = zeros(length(blocks))       # each stepping unit's step length
        # Back to the last mode held, with a shorter step in the weight.
        lose!(i) = (trial_u[blocks[i]] .= modes[i]; scale[i] = 0.0; taken[i] = 0;
            previous[i] = Inf; paths[i] = _brm_lap_lost(paths[i]))
        for i in units
            moving[i] || continue
            if lost[i]
                lose!(i)
            elseif held[i] || corner[i]
                modes[i] .= view(u, blocks[i])
                paths[i] = _brm_lap_held(paths[i]; corner=corner[i])
                previous[i] = Inf
                taken[i] = 0
            else
                taken[i] == p.maxiter && return _brm_laplace_unconverged!(p, m, φ, u,
                    history, i, weights[i])
                taken[i] += 1
                previous[i] = exact[i] ? decrements[i] : Inf
                scale[i] = _brm_lap_reach(paths[i], norm(steps[i]))
                trial_u[blocks[i]] .+= scale[i] .* steps[i]
            end
        end
        # Where only weights changed, the density and its Hessian blocks stand.
        trial_u == u && continue
        # Units are conditionally independent, so one evaluation scores every
        # unit's trial. Near a smooth mode the gain can lie below the density's
        # rounding error. Take small steps unchecked except in damped searches
        # below weight one, where even a small step can overshoot a corner.
        # Otherwise `_brm_lap_gains` reads the slope where the density cannot
        # show the gain. A refused full step loses the mode on a plain path.
        # A damped search backtracks.
        trial = _brm_laplace_evaluate(m, trial_u)
        for _ in 1:60
            rejected = [i for i in units if scale[i] > 0 && !(isfinite(trial.units[i]) &&
                _brm_laplace_finite(view(trial.gradient, blocks[i])) &&
                (_brm_lap_skip_gain(decrements[i], paths[i].damped, weights[i]) ||
                 _brm_lap_gains(
                    _brm_laplace_blend(weights[i], trial.units[i], view(trial_u, blocks[i])),
                    _brm_laplace_blend(weights[i], current.units[i], view(u, blocks[i])),
                    scale[i], decrements[i],
                    dot(_brm_laplace_blend(weights[i], view(trial.gradient, blocks[i]),
                        view(trial_u, blocks[i])), steps[i]))))]
            isempty(rejected) && break
            for i in rejected
                if paths[i].damped
                    scale[i] /= 2
                    trial_u[blocks[i]] .= view(u, blocks[i]) .+ scale[i] .* steps[i]
                else
                    lose!(i)
                end
            end
            trial = _brm_laplace_evaluate(m, trial_u)
        end
        all(isfinite, trial.units) && _brm_laplace_finite(trial.gradient) ||
            return _brm_laplace_nonfinite!(p, u, total + 1)
        u = trial_u
        current = trial
        hessians = nothing
        total += 1
    end
    any(q -> q.folds > 0, paths) && (p.folds += 1)
    # The last mode was held without a step, so the blocks are those at `u`.
    factors = map(_brm_laplace_factor, hessians)
    any(isnothing, factors) && _brm_nlme_error(
        "brm_laplace_problem: a unit's density has a stationary point that " *
        "is not a maximum at this population point")
    p.u = u
    p.factors[] = factors
    (; u, value=current.value, gradient=current.gradient, hessians,
        factors, finite=true, iterations=total)
end

function _brm_laplace_unconverged!(p::BRMLaplaceProblem, m, φ, u, history, worst, weight)
    @warn("brm_laplace_problem: the unit modes did not converge in " *
        "$(p.maxiter) Newton iterations at likelihood weight $weight and " *
        "population point $(repr(collect(φ))); its log density is -Inf. Unit " *
        "$(repr(m.view.levels[worst]))'s Newton decrements, last iterations first: " *
        "$(reverse([h[worst] for h in history[max(1, end - 5):end]])) " *
        "(tol = $(p.tol))", maxlog=3)
    p.unconverged += 1
    (; u, value=-Inf, finite=false, iterations=p.maxiter)
end

_brm_laplace_value(state) = state.finite ? state.value +
    sum(F -> size(F, 1) / 2 * log(2π) - logdet(F) / 2, state.factors; init=0.0) :
    state.value

# The units' Hessian blocks of the sampler density at `u`: one HVP per color of
# the problem's structural coloring, or per within-unit position without one.
# The first colored assembly is checked against one more HVP; a pattern that
# misses curvature is dropped for the position coloring, which is exact for any
# unit, with a warning, since it is a BRM defect that costs the speed.
function _brm_laplace_hessian_blocks(p::BRMLaplaceProblem, u::Vector{Float64})
    c = p.coloring
    c === nothing && return _brm_nlme_sampler_hessian_blocks(p.model, u)
    blocks = _brm_laplace_colored_hessian_blocks(p.model, c, u)
    c.checked[] && return blocks
    difference = _brm_laplace_coloring_error(p.model, blocks, u)
    if difference <= sqrt(eps(Float64))
        c.checked[] = true
        return blocks
    end
    @warn "BRMLaplaceProblem: the units' η Hessian has curvature outside its " *
        "likelihood cells' structural supports (relative difference $difference along " *
        "a test direction), so it takes one Hessian-vector product per " *
        "within-unit position instead of one per color. Values are exact, but " *
        "each evaluation costs as many model passes as the largest unit has " *
        "effects. This is a BayesianRegressionModels defect; please report it " *
        "with the model."
    p.coloring = nothing
    _brm_nlme_sampler_hessian_blocks(p.model, u)
end

# `D³f[v_m, v_m, ·]` summed over the colored directions v_m: column m of every
# unit's C⁻ᵀ, or the same sum over the structural coloring's colors.
function _brm_laplace_third_sum(p::BRMLaplaceProblem, state)
    blocks = p.model.view.subject_coordinates
    query = _brm_laplace_third_query(p)
    p.coloring !== nothing && p.coloring.third &&
        return _brm_laplace_colored_third_sum(p.coloring, query, state.factors, state.u)
    total = zeros(length(state.u))
    for k in 1:maximum(length, blocks)
        direction = zeros(length(state.u))
        for (i, block) in enumerate(blocks)
            k <= length(block) || continue
            e = zeros(length(block))
            e[k] = 1.0
            direction[block] .= state.factors[i].U \ e
        end
        total .+= _rk_laplace_third(query, direction, state.u)
    end
    total
end

function _brm_laplace_gradient(p::BRMLaplaceProblem, state)
    blocks = p.model.view.subject_coordinates
    third = _brm_laplace_third_sum(p, state)
    w = zeros(length(state.u))
    for (i, block) in enumerate(blocks)
        w[block] .= state.factors[i] \ third[block]
    end
    implicit = _rk_eta_hvp(p.model.eta_hvp, w, state.u)
    [state.gradient[j] + (third[j] + implicit[j]) / 2 for j in p.population]
end

LogDensityProblems.capabilities(::Type{<:BRMLaplaceProblem}) =
    LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.dimension(p::BRMLaplaceProblem) = length(p.population)
LogDensityProblems.logdensity(p::BRMLaplaceProblem, φ::AbstractVector) =
    _brm_laplace_value(_brm_laplace_mode!(p, φ))
function LogDensityProblems.logdensity_and_gradient(p::BRMLaplaceProblem,
        φ::AbstractVector)
    state = _brm_laplace_mode!(p, φ)
    state.finite || return state.value, fill(NaN, length(p.population))
    _brm_laplace_value(state), _brm_laplace_gradient(p, state)
end

"""
    brm_laplace_draws(p::BRMLaplaceProblem, P::AbstractMatrix;
        rng=Random.default_rng(), conditional=0) -> (; draws, diagnostics)

Complete draws from population draws `P` (`p.names` rows × draws, e.g. a
sampler's `posterior_position`). At each population draw every unit's random
effects are drawn from its Laplace approximation, the Gaussian at its
conditional mode with covariance (−H_i)⁻¹, or, with `conditional = K > 0`, from
its exact conditional posterior by importance resampling: `K` proposals per
unit from that Gaussian, weighted by the model's conditional density, one
resampled. One model evaluation scores all units' `k`-th proposals together.
A failed ODE solve can prevent scoring the other units in that evaluation.
If a unit has no finite log weight, BRM scores its `K` proposals again with
the other units at their modes. A failed solve or nonfinite density gives
the proposal zero weight. If no proposal is usable, the call raises an error.

- `draws` — the model's packed unconstrained coordinates (rows, the order of
  `rk_restore_draws`) × draws; its population rows are `P`. Pass it to
  [`rk_restore_draws`](@ref) and the other readers of a full RK fit.
- `diagnostics` — `newton_steps`, the Newton steps each draw's mode search
  took from the prior's mode; with `conditional > 0` also
  `importance_ess`, units × draws, each unit's effective number of proposals
  (`(Σw)²/Σw²`, at most `K`). A small value marks a unit whose conditional
  posterior is far from Gaussian, where more proposals are needed.
"""
function brm_laplace_draws(p::BRMLaplaceProblem, P::AbstractMatrix;
        rng=Random.default_rng(), conditional::Integer=0)
    size(P, 1) == length(p.population) || throw(DimensionMismatch(
        "population draws have $(size(P, 1)) rows, the problem has " *
        "$(length(p.population)) population coordinates"))
    conditional >= 0 || throw(ArgumentError(
        "brm_laplace_draws: conditional = $conditional proposals; pass 0 for " *
        "Laplace draws or a positive count for importance resampling"))
    blocks = p.model.view.subject_coordinates
    draws = Matrix{Float64}(undef, length(p.u), size(P, 2))
    newton_steps = Vector{Int}(undef, size(P, 2))
    importance_ess = Matrix{Float64}(undef, conditional > 0 ? length(blocks) : 0,
        size(P, 2))
    for k in axes(P, 2)
        state = _brm_laplace_mode!(p, view(P, :, k))
        state.finite || _brm_nlme_error(
            "brm_laplace_draws: population draw $k has a nonfinite density")
        newton_steps[k] = state.iterations
        draws[:, k] .= state.u
        if conditional == 0
            for (i, block) in enumerate(blocks)
                draws[block, k] .+= state.factors[i].U \ randn(rng, length(block))
            end
        else
            picks = _brm_laplace_resample(p, state, conditional, rng)
            for (i, block) in enumerate(blocks)
                draws[block, k] .= picks.z[i]
            end
            importance_ess[:, k] .= picks.ess
        end
    end
    diagnostics = conditional > 0 ? (; newton_steps, importance_ess) : (; newton_steps)
    (; draws, diagnostics)
end

# Importance resampling of every unit's conditional posterior with its Laplace
# Gaussian as the proposal. A proposal z = ẑ + C⁻ᵀε has log proposal density
# −|ε|²/2 up to a per-unit constant, so its log weight is the unit's model
# density there plus |ε|²/2.
function _brm_laplace_resample(p::BRMLaplaceProblem, state, K, rng)
    m = p.model
    _brm_laplace_resample(m.view.subject_coordinates, state, K, rng) do u
        _brm_laplace_proposal_values(m, u)
    end
end
function _brm_laplace_resample(values_at, blocks, state, K, rng)
    ε = [randn(rng, length(block), K) for block in blocks]
    proposals = [state.u[block] .+ state.factors[i].U \ ε[i]
        for (i, block) in enumerate(blocks)]
    logw = fill(-Inf, length(blocks), K)
    u = copy(state.u)
    function score!(units, j)
        for i in units
            u[blocks[i]] .= view(proposals[i], :, j)
        end
        values = values_at(u)
        values === nothing && return
        for i in units
            logw[i, j] = values[i] + sum(abs2, view(ε[i], :, j)) / 2
        end
    end
    foreach(j -> score!(eachindex(blocks), j), 1:K)
    # One unit's failed solve fails the evaluation of all units' `j`-th
    # proposals. The others' are independent of it, so leaving them out keeps
    # the rest a sample. If no weight is usable by `_brm_importance_pick`,
    # score the unit alone with the other units at their modes.
    for i in eachindex(blocks)
        any(isfinite, view(logw, i, :)) && continue
        copyto!(u, state.u)
        foreach(j -> score!((i,), j), 1:K)
    end
    z = Vector{Vector{Float64}}(undef, length(blocks))
    ess = Vector{Float64}(undef, length(blocks))
    for i in eachindex(blocks)
        pick, ess[i] = _brm_importance_pick(view(logw, i, :), rng)
        z[i] = proposals[i][:, pick]
    end
    (; z, ess)
end

# Every unit's density with one proposal each, `nothing` where a solve fails.
function _brm_laplace_proposal_values(m::BRMNLMEModel, u)
    pointwise = try
        _rk_pointwise_values(m.pointwise, u)
    catch err
        _rk_nlme_is_numerical_failure(err) || rethrow()
        return nothing
    end
    _brm_laplace_unit_values(m, pointwise, u)
end

# Resample one proposal by its log weight; returns its index and the effective
# number of proposals. A proposal without a finite density has weight zero.
function _brm_importance_pick(logw, rng)
    top = maximum(l -> isfinite(l) ? l : -Inf, logw)
    top == -Inf && _brm_nlme_error("brm_laplace_draws: none of the $(length(logw)) " *
        "proposals has a finite density at this population draw; pass more proposals " *
        "(`conditional`), or `conditional = 0` for draws from the Laplace Gaussian")
    w = [isfinite(l) ? exp(l - top) : 0.0 for l in logw]
    pick = min(searchsortedfirst(cumsum(w), rand(rng) * sum(w)), length(w))
    # At the ends of the cumulative sum rounding can point at a weight of zero.
    w[pick] > 0 || (pick = argmax(w))
    pick, sum(w)^2 / sum(abs2, w)
end
