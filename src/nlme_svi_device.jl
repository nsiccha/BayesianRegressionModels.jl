# The device runtime lives outside BRM. The package continues to own the
# partition, the window transitions, checkpoints, and the returned fit.

"""
    BayesianRegressionModels.brm_svi_device_runner(::Val{:gpu})

Provider interface for `brm_svi_fit(...; device=:gpu)` and `brm_svi_resume`.
A loaded GPU runtime implements this method and returns a callable
`runner(advance, problem, run, controls)`. It checks that the requested device
is available, puts its state on that device, calls `advance(step!, synchronize!)` once and
returns a named tuple `(; device=:gpu, backend, device_name)` identifying the
device used. The fit exposes it as `diagnostics.execution`.

`problem.partition` holds the built RK model, binding, observation names, key
mapping and partition declarations. `problem.bound_data(source)` provides the
inputs of the partition module's `prepare_data` in its declared order.
The `kernels` named tuple contains RK graphs for the global draw, entropy
gradient, variance bound, antithetic pair, work weights, Adam, clipping,
dense-factor triangular solves, curvature, trust bounds and linear coupling.
For JAX fitting, use ReactiveKernels 0.1.369 or later with ReactiveKernelsPPL
0.1.256 or later. These versions support categorical station labels,
differentiate a selected station's density through bounded and positive
local parameters, select a station's rows of a shared matrix when stations
differ in length, and evaluate station densities that hold runtime checks
or loops, such as a Cholesky factor's.
`unit_design` takes the square matrix of normal draws. `design_curvature`
takes the whitened gradient differences and the design, both in columns.
`orthogonal_gap` returns the curvature difference from identity and its
spectral radius. The coupling kernels operate on the coupled rows of a unit.
For a dense unit, `coupling_direction` and `coupling_variances` take the
lower Cholesky factor of the precision block on those rows. The control
variate uses the unit gradient evaluated at the global and unit means.
`coupling_row_update` returns the scale from previous visits, the updated
mean square and the visit count. Use the factor from before the unit step.

For a structured station factor with covariance `Diagonal(exp.(2ρ)) + B*B'`,
split its unit noise into the first `d` entries (`epsilon`) and the remaining
rank entries (`eta`). Use `structured_offset(ρ, B, epsilon, eta)` for the
antithetic offset. Pass the mean and half-difference of the two local target
gradients to `structured_gradient(ρ, B, mean_gradient, difference, epsilon, eta)`.
Pack its parameters as `x = vcat(mean, ρ, vec(B))`.
`structured_adam(ρ, B, x, gradient, moment, variance, count, beta1, beta2,
rate, rank_step, clip)` returns the proposed parameters, next moments, next
visit count and a Boolean clip indicator. Use the unit's own Adam state, the phase controls
`structured_step` and `structured_rank`, and `problem.global_clip`. Apply `structured_trust(ρ, B, x, proposed)`
before unpacking. For structured coupling, pass the selected rows of `ρ`
and `B` to `structured_direction`, `structured_variances` and
`structured_metric`. Their direction and squared-distance operands use
the same row ordering. The structured unit's entropy contribution is
`global_logdet(ρ, B) / 2`.

`global_entropy`, `global_logdet` and the `structured_*` kernels hold the
Cholesky form of a diagonal-plus-low-rank factor. They apply while
`narrow_geometry(log_scale, loading)` is false. Once a diagonal scale is
very small relative to its loadings it becomes true, and the CPU fit
continues on a QR geometry that these kernels do not contain. Evaluate
`narrow_geometry` for the global factor and for each structured unit you
step, and throw before applying an update when it is true. BRM applies the
same test to the starting state and to every state it receives from
`synchronize!(:state)`. It stops the fit with an error naming the factor,
before saving a checkpoint from that state.

For ordinary reader sites, `problem.sites.globals` indexes `problem.globals`.
`sites.slot[p]` gives the inverse index or zero for a minibatch global.
For entry `e` of unit `i`, use `p = problem.touched[i][sites.entries[i][e]]`.
The layout is `nothing` without sites. Collapsed sites require the CPU.

Upload `run.sites.precision[i][e]` and `pull[i][e]` (the natural parameter ν),
`seen[i]`, and the two totals `precision_sum` and `pull_sum` indexed by slot.
Visit units in batch order, including repeats. For each entry call
`site_visit(precision, pull, seen, mean, log_scale, draw, epsilon,
gradient_sum, site_step, site_scale)` with that global's parameters and
draw, the reader's unweighted antithetic gradient sum including its own
centering contribution, and both site controls from `iteration_controls`.
Store the returned precision and pull and add the last two outputs to the
totals. Mark the unit seen after all its entries, skipping empty units.
On `synchronize!(:state)` copy all five buffers back into `run.sites`,
including the accumulated totals with their original rounding. Transfer
once per completed `step!` so a repeated sync cannot overwrite host changes.

Skip the minibatch contributions for these globals. To the gradient from
the global term and entropy apply `site_gradient(mean, log_scale,
precision_sum, pull_sum, grad_mean, grad_log_scale)` and, on each loading
row, `site_loading_gradient(loading, precision_sum, grad_loading)`. These
return the updated gradients. `sparse_entropy()` adds zero to the ELBO.

Pack the global parameters as `x = [μ; ρ; vec(B)]` with `D, r = size(B)`
and `n = length(x)`. Use the gradient after any site updates. Set
`scale = global_step_scale(ρ, B, mean_scale, rank_step)` with `mean_scale`
equal to `exp.(ρ)` when the iteration control `whiten` is true (settling
and polishing) and `ones(D)` in exploration.

On a whitened step with `r > 0`, append `global_mean_projection(B, grad[1:D])`
to `scale .* grad`. The projection uses the unscaled mean gradient.
If `run.adam.m` and `v` still have length `n` (including older checkpoints),
append `r` zeros to each before this step. Preserve existing entries and
`t`. Reuse the full `n + r` entries on subsequent steps and on resume.
Exploration and rank zero use only `n` entries.

Apply `clip_gradient` to the full vector with the previous variance
correction when `t > 0` and the clip is finite. Count at most
one clipped step. Call `adam` from a zero step with the corrections for
`t + 1`. Add `scale .* step[1:n]` to `x` and, for the extra entries, add
`global_mean_displacement(B, step[n+1:end], lr)` to its first `D` entries.
This limits the joint coefficient norm to the current learning rate before
multiplying by the **pre-step** loading matrix. Apply `bound_sd` afterward.
On `synchronize!(:state)` resize the host moment vectors as needed and
copy back all entries, `t` and `clipped`. Honor BRM's phase and recovery
resets when uploading state again.

For the ELBO, `unit_entropy(root)` is the unit's entropy contribution and
`global_logdet(log_scale, loading) / 2` is the globals' contribution, both
up to constants. Polishing initializes a dense unit's covariance average with
`unit_covariance(precision)`. Use `weighted_average(previous, current, weight)`
for lazy unit means, covariances and coupling loadings, and
`running_average(previous, current, count)` for the global factors.

A stationarity slot contains the mean followed by marginal log standard
deviations. For globals use `marginal_logsd(log_scale, loading_row)` per row.
A dense unit starts from `dense_logsd(precision)`. For each coupled row, apply
`marginal_logsd` to its conditional log width and the matching coupling row.
Append the unit's `centering_control(x)` values and its coupling loadings in
Julia column-major order. Record a unit only on its visits.

`global_factors` and the unit-indexed `unit_factors` are selections on
the model's original factor catalogue. `expected_layout` is that model's
packed layout. Their underlying events are in `factor_buckets[1]` for global
prior/Jacobian events; `factor_buckets[i+1]` contains unit `i`'s events.
`point` is the packed base point, `globals` and `units` are its one-based
coordinate indices, and `touched[i]` indexes the globals unit `i` reads.
`owner[j]` is the unit index for packed coordinate `j` (zero for shared).
`levels[i]` names unit `i`. `observation_units` contains the integer unit
indices with observations. Units outside this set can still own prior factors.
The remaining fields carry the native centering, field and streaming plans
and the prior projection. All problem fields are read-only.

`problem.prior` is `nothing` on the first window. Otherwise the carried
Gaussian replaces the global prior and each unit prior with `prior.carried[i]`.
Their event buckets and selections are empty. Retain the observation
likelihood for every unit and the authored events for each new unit.
The carry is frozen over the window. Streaming with `field_states=:units`
requires the CPU.

For globals use `δ = g - prior.global_factor.μ` and `h = prior.geometry`.
Pass `δ`, `factor_precision(h.s, h.V, h.lower, δ)` and `h.logdet_cov` to
`streaming_global` for the normalized log density and global gradient.
For a carried unit use `δ = z - prior.units.M[i]` in the old coordinates
(use `prior.controls[i]` for centering transport, including its Jacobian).
If `c = prior.coupling[i]` is present, subtract
`carried_shift(c.W, g[c.columns], c.center)` on `δ[c.rows]`.
`streaming_dense(δ, prior.units.Λ[i], prior.units.U[i])` returns the
normalized log density and unit gradient. For a structured precision
use its `factor.ρ` and `factor.Β` in
`streaming_unit(δ, structured_precision(ρ, Β, δ), -global_logdet(ρ, Β)/2)`.
Add `carried_gradient(c.W, gradient[c.rows])` on the coupled global columns
before transporting the unit gradient back.

`problem.iteration_draws(run, controls, phase, n; rng=run.rng)` draws `n`
iterations in native order. Each contains `batch` (indices, weights and
multiplicities), the global `epsilon` and `eta`, `field`, `units`,
`reoptimization` and the base `unit_gradient_calls`. A unit vector is
the noise for a pair. A unit matrix contains the raw normals for `unit_design`.
Extra re-optimization designs follow all ordinary unit draws.
Field draws contain reader indices and aligned noise, plus owner visits for a
field sweep. Negative reader indices carry a saved unit draw before its
conditional shift. A field sweep counts its additional evaluated neighbor terms
separately. Only the supplied RNG advances. For lookahead, pass a copy and
commit its state with the completed iterations before publishing a checkpoint.
Generate bounded chunks within a long window.

`problem.iteration_controls(run, controls, phase, it)` returns the native
`lr`, `β` and iteration options for the absolute one-based iteration `it`.
It reads the saved polishing start and legacy defaults. `sd_bound` is the
multiplier of the prior standard deviations.

For `reoptimize > 0` and `reoptimize_newton=true`, use the extra designs
in order for a copy of each eligible dense unit. Start with its own terms
at the drawn globals and coupled mean. Skip a failed base evaluation.
Use `unit_objective(value, neighbor_value, root)` for the initial and trial
objectives (zero neighbor contribution without a sweep). Require finite
curvature before calling `newton_factor(root, gradient, curvature, positive_part)`.
It returns a new lower precision root and a mean displacement capped at four
old standard deviations. Each directional precision changes by at most
a factor of 100. Evaluate the next design at that root and shifted mean.

Call `newton_accept(valid, trial_curvature, trial_gradient, objective, best)`
with `valid` true only for a successful trial evaluation. Keep ties. Stop
on the first rejection, retaining the last accepted terms or the originals.
Only the global gradient and its centering contributions use the copy.
Keep the original factor, local terms, coupling, control gradients and ELBO.
Generate the complete design sequence even on early rejection. Legacy
checkpoints with `reoptimize > 0` and `reoptimize_newton=false` use the
in-place square-root update and require the CPU.

`step!(n, phase)` advances exactly `n` numerical iterations in the given
`:exploring`, `:settling` or `:polishing` phase. On return it updates
`run.iteration` and appends one ELBO per iteration to `run.trace`.
`synchronize!(:histories)` transfers the iterate histories used to assess
drift and stationarity. `synchronize!(:state)` transfers the complete current
state before a phase change, save, snapshot, or return, and when BRM saves
or compares a recovery factor. It includes the
factors, moments, sampling counts, random stream, entropy and polishing
average. A repeated synchronization at the same iteration must preserve any
updates BRM has since made to the host state. Providers that already update
the complete host run in `step!` can call `advance(step!)`.
Partitioning calls to `step!` differently must preserve the
random stream and the updates. BRM owns window summaries, phase transitions,
stopping, checkpoint/snapshot callbacks and the final packed draws. A phase
transition may update the host factors, moments or averaging state before
the next `step!`. A provider releases its resources even if a callback throws.
"""
brm_svi_device_runner(::Val) = throw(ArgumentError(
    "brm_svi_fit: device=:gpu needs a loaded GPU fitting runtime implementing brm_svi_device_runner"))

function _brm_svi_runner(device)
    device === :cpu && return nothing
    device === :gpu || throw(ArgumentError("brm_svi_fit: device must be :cpu or :gpu, got $(repr(device))"))
    runner = brm_svi_device_runner(Val(:gpu))
    runner === nothing && error("brm_svi_device_runner returned no GPU executor")
    runner
end

_brm_svi_laplace_device(device) = device === :cpu || throw(ArgumentError(
    "GaussianBlockLaplace supports device=:cpu; device=:gpu selects the minibatch SVI method"))

_brm_svi_device_sites(::Nothing) = nothing
_brm_svi_device_sites(s::_BRMSVISites) = (; s.globals, s.slot, s.entries)
_brm_svi_device_sites(::_BRMSVICollapsedSites) = throw(ArgumentError(
    "brm_svi_fit: collapsed sparse globals require device=:cpu"))

_brm_svi_device_prior(t, prior) = nothing

function _brm_svi_device_problem(t, sites=nothing)
    (; owner, factors) = t.ownership
    factor_buckets = _rk_svi_factor_buckets(owner, length(t.units), factors)
    prior = _brm_svi_device_prior(t, t.prior)
    if prior !== nothing
        # Fresh buckets of authored priors and Jacobians only. Observation
        # factors belong to the partition, including for carried units.
        empty!(first(factor_buckets))
        for i in eachindex(prior.carried)
            prior.carried[i] && empty!(factor_buckets[i + 1])
        end
    end
    selections = _rk_svi_device_selections(factors, factor_buckets)
    partition = t.partition.context
    bound_data = source -> _rk_jax_bound_data(partition.bound, source)
    iteration_draws(run, c, phase, n; rng=run.rng) = _brm_svi_iteration_draws(t, run, c, phase, n; rng)
    (; backend=t.m.backend, partition, bound_data, factor_buckets, selections...,
        iteration_draws, iteration_controls=_brm_svi_iteration_controls,
        kernels=_rk_svi_kernels(), sites=_brm_svi_device_sites(sites), prior,
        global_clip=_BRM_SVI_GLOBAL_CLIP,
        unit_trust=_BRM_SVI_UNIT_TRUST, unit_mean_trust=_BRM_SVI_UNIT_MEAN_TRUST,
        coupling_trust=_BRM_SVI_COUPLING_TRUST,
        expected_layout=t.m.backend.model.layout, owner,
        levels=_brm_svi_unit_levels(t), observation_units=t.plan.labels,
        point=t.m.unit, coordinates=t.m.view.coordinates, t.globals, t.units,
        t.touched, t.prior_mean, t.sd_prior, centering=_brm_svi_centering(t),
        t.fields, field_sweep=get(t, :field_sweep, nothing), t.previous)
end

function _rk_jax_bound_data end
function _rk_svi_device_selections end
function _rk_svi_kernels end

function _brm_gpu_execution(info)
    info isa NamedTuple && get(info, :device, nothing) === :gpu &&
        get(info, :backend, nothing) isa Symbol &&
        get(info, :device_name, nothing) isa AbstractString && !isempty(info.device_name) ||
        throw(ArgumentError("GPU fitting runtime must identify its accelerator with (; device=:gpu, backend, device_name)"))
    info
end

function _brm_svi_execute!(fit!, ::Nothing, target, run, controls)
    fit!(nothing, identity)
    (; device=:cpu, backend=:julia)
end

# The shared kernels stop at `_svi_narrow_geometry`. A device state past it
# has left the equations the CPU fit uses there, so a device run neither starts
# from one nor yields a checkpoint, snapshot, phase change or result from one.
function _brm_svi_require_device_geometry(q, iteration)
    structured(Λ) = Λ isa _BRMSVIUnitPrecision && _brm_svi_narrow(Λ.factor)
    factor = _brm_svi_narrow(q) ? "the global factor" :
        (i = findfirst(structured, q.Λ); i === nothing ? nothing : "the factor of unit $i")
    factor === nothing && return nothing
    error("brm_svi_fit: device=:gpu cannot continue at iteration $iteration. A diagonal scale of ",
        "$factor is so small relative to its rank loadings that the fit needs ",
        "the QR geometry, which only device=:cpu provides. Continue from the last ",
        "checkpoint with device=:cpu.")
end

function _brm_svi_execute!(fit!, runner, target, run, controls)
    if _brm_svi_unit_reoptimize(controls) > 0 && !_brm_svi_reoptimize_newton(controls)
        throw(ArgumentError("brm_svi_resume: legacy unit re-optimization requires device=:cpu"))
    end
    advanced = false
    function advance(step!, synchronize! = identity)
        advanced && error("GPU fitting runtime called advance more than once")
        step! === nothing && error("GPU fitting runtime supplied no iteration method")
        _brm_svi_require_device_geometry(run.q, run.iteration)
        fit!(step!, function (what)
            synchronize!(what)
            what === :state && _brm_svi_require_device_geometry(run.q, run.iteration)
            nothing
        end)
        advanced = true
        nothing
    end
    execution = runner(advance, _brm_svi_device_problem(target, run.sites), run, controls)
    advanced || error("GPU fitting runtime returned before advancing the fit")
    _brm_gpu_execution(execution)
end
