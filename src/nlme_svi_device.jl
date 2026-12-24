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

Four functions and one type beside this one belong to the interface. They are not
exported:

- [`BayesianRegressionModels.brm_svi_state`](@ref) and
  [`BayesianRegressionModels.brm_svi_set_state!`](@ref) copy the state out of
  `run` and back into it. Upload the first, and call the second with the
  downloaded values on `synchronize!(:state)`.
- [`BayesianRegressionModels.brm_svi_unit_factor`](@ref) reads one unit's
  factor.
- [`BayesianRegressionModels.brm_svi_record_iterate!`](@ref) adds a record to an
  iterate history.
- [`BayesianRegressionModels.BRMBoundRecord`](@ref) is the type of the records
  among the bound data.

Of the fields of `run` the runner itself reads `q` (only to pass it on),
`polish_start` and `sampling.stationarity`. It updates `iteration`, `trace`,
`rng`, `unit_gradient_calls`, `sampling.visits`, `sampling.draws` and with a
field sweep `sampling.field_neighbor_calls`. The other fields of `run`, and
those of `q`, can change between versions of BRM.

`problem.partition` holds the built RK model, binding, observation names, key
mapping and partition declarations. `problem.bound_data(source)` provides the
inputs of the partition module's `prepare_data` in its declared order.
`problem.unit_curvature` (`:pair` or `:orthogonal`) and
`problem.unit_reoptimize` (the number of extra designs per visit) are the
controls that fix the shape of a unit's draws. They equal `curvature` and
`reoptimize` of every iteration's `problem.iteration_controls`.
The `kernels` named tuple contains RK graphs for the global draw, entropy
gradient, variance bound, antithetic pair, work weights, Adam, clipping,
dense-factor triangular solves, curvature, trust bounds and linear coupling.
For JAX fitting, use ReactiveKernels 0.2.196 or later with ReactiveKernelsPPL
0.2.118 or later. RK exports the Matérn correlation and slope and
ReactiveKernelsPPL exports the compact channel transform.
These versions support categorical station labels,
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

`brm_svi_unit_factor(run.q, i)` tells a structured unit from a dense one. For a
structured station factor with covariance `Diagonal(exp.(2ρ)) + B*B'`, where
`ρ` is its `log_scale` and `B` its `loading`, split its unit noise into the
first `d` entries (`epsilon`) and the remaining rank entries (`eta`). Use
`structured_offset(ρ, B, epsilon, eta)` for the antithetic offset. Pass the
mean and half-difference of the two local target gradients to
`structured_gradient(ρ, B, mean_gradient, difference, epsilon, eta)`.
Pack its parameters as `x = vcat(mean, ρ, vec(B))`.
`structured_adam(ρ, B, x, gradient, moment, variance, count, beta1, beta2,
rate, rank_step, clip)` returns the proposed parameters, next moments, next
visit count and a Boolean clip indicator. Use the unit's own Adam state (`adam`
in its group of `brm_svi_state`), `beta1` and `beta2` of `problem.adam`, the
phase controls `structured_step` and `structured_rank`, and
`problem.global_clip`. Apply `structured_trust(ρ, B, x, proposed)`
before unpacking. For structured coupling, pass the selected rows of `ρ`
and `B` to `structured_direction`, `structured_variances` and
`structured_metric`. Their direction and squared-distance operands use
the same row ordering. The structured unit's entropy contribution is
`global_logdet(ρ, B) / 2`.

`problem.coupling` is `nothing` without linear coupling. Otherwise `rows[i]`
are the coordinates of unit `i` that its coupling matrix moves and `columns[i]`
the globals whose noise its first columns read. Its last columns read the
global rank's noise. Multiply `step` by the iteration control `coupling_scale`.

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

The `sites` of `brm_svi_state` hold `precision` and `pull` (the natural
parameter ν) with the entries of all units end to end, `seen[i]`, and the two
totals `precision_sum` and `pull_sum` indexed by slot. Entry `e` of unit `i` is
at `e + sum(length, sites.entries[1:i-1]; init=0)`.
Visit units in batch order, including repeats. For each entry call
`site_visit(precision, pull, seen, mean, log_scale, draw, epsilon,
gradient_sum, site_step, site_scale)` with that global's parameters and
draw, the reader's unweighted antithetic gradient sum including its own
centering contribution, and both site controls from `iteration_controls`.
Store the returned precision and pull and add the last two outputs to the
totals. Mark the unit seen after all its entries, skipping empty units.
On `synchronize!(:state)` return all five buffers, the accumulated totals with
their original rounding. Transfer once per completed `step!` so a repeated sync
cannot overwrite host changes.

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
These steps need `n + r` entries in each Adam moment. Read the state with
`brm_svi_state(run; whiten=true)`: it returns the entries the run has and `r`
zeros where it still has `n` (including older checkpoints). Reuse the full
`n + r` entries on subsequent steps and on resume.
Exploration and rank zero use only `n` entries.

Apply `clip_gradient` to the full vector with the previous variance
correction when the step count `t` (`globals.adam.count`) is positive and the
clip is finite. Count at most one clipped step. Call `adam` from a zero step
with `beta1` and `beta2` of `problem.adam` and the corrections for `t + 1`.
Add `scale .* step[1:n]` to `x` and, for the extra entries, add
`global_mean_displacement(B, step[n+1:end], lr)` to its first `D` entries.
This limits the joint coefficient norm to the current learning rate before
multiplying by the **pre-step** loading matrix. Apply `bound_sd` afterward.
On `synchronize!(:state)` return all entries, `count` and `clipped`.
`brm_svi_set_state!` resizes the host moments as needed. Honor BRM's phase and
recovery resets: read the state from `run` again after a synchronization.

For the ELBO, `unit_entropy(root)` is the unit's entropy contribution and
`global_logdet(log_scale, loading) / 2` is the globals' contribution, both
up to constants. Polishing initializes a dense unit's covariance average with
`unit_covariance(precision)`. Use `weighted_average(previous, current, weight)`
for lazy unit means, covariances and coupling loadings, and
`running_average(previous, current, count)` for the global factors. The count
at iteration `it` is `it - run.polish_start`.

A stationarity slot contains the mean followed by marginal log standard
deviations. For globals use `marginal_logsd(log_scale, loading_row)` per row.
A dense unit starts from `dense_logsd(precision)`. For each coupled row, apply
`marginal_logsd` to its conditional log width and the matching coupling row.
Append the unit's `centering_control(x)` values and its coupling loadings in
Julia column-major order. Pass each record to `brm_svi_record_iterate!`, for the
globals with `run.sampling.stationarity.globals`, for unit `i` with
`run.sampling.stationarity.units[i]` and only on its visits. Fits without
stationarity checks have no `sampling.stationarity`.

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

`problem.centering` is `nothing` without learned centering. Otherwise
`ncells[i]` is the number of centering controls of unit `i`. A group of units
without controls has `centering=nothing` in `brm_svi_state`. For a family with
`spectral` set (an HSGP), `problem.centering` also gives the rule for a log
scale `s` that is very small: use `s` itself above `log_scale_exact`, and
otherwise `log_scale_floor + log1p(exp(s - log_scale_floor))`.

`problem.bound_data` can contain a
[`BayesianRegressionModels.BRMBoundRecord`](@ref), such as a field's fitted
support. The partition module reads its fields by position, so upload it as the
tuple of its fields in declared order.

For packed `field_states=:units` fits, `problem.fields` contains `fields`
and `blanket`. Entry `i+1` of the blanket lists owners read by owner `i`
across fields. Owner zero holds shared states. Each iteration's `field`
contains the sorted union `readers` for zero and the sampled owners, with
one aligned `noise` entry per reader. Compute `field_reader(mean, offset)`
once per reader using its coupled mean at the global draw and its factor's
unit offset. Reuse that draw on both signs and in extra designs. Replace
the selected unit's own coordinates with the design being evaluated.

For each entry `f` in `problem.fields.fields`, `f.positions` maps its
channel-fast coordinates into the packed point. `f.bucket(i)` returns
the following one-based arrays for one owner. Optional `terms`, `parents`
and `states` keyword sizes pad only this bucket.

- `ids` maps state columns into the field. Read `slot[c,j]` of the
  globals if `owner[j] == 0`, or of that owner's unit otherwise. Mask by
  `state_mask[j]`. Padding repeats the first real state. For an empty owner,
  supply zeros for its dummy states and skip the gather.
- Term `r` names a child column `state[r]`, field-wide `pattern[r]` and
  parent columns `parent[:,r]`. Mask terms by `active` and parent slots by
  `parent_mask`. Padding gathers column one and contributes zero.
  `owned[r]` selects terms for the ELBO and all global derivatives.
  Include the other active terms only in the selected unit's local gradient.
- `f.geometry(p; parents=m)` gives east, north, lag and an active mask,
  child first, for pattern `p`. Solve once per distinct active pattern.
  With zero parent slots, use variance one and skip both solves.
  At scaled distance `x = κ * distance`, use `field_matern(x)` for the
  spatial correlation and `x * field_matern_slope(x) / κ` for its derivative
  in κ. Both kernels handle zero distance. Use `field_time` for the
  temporal correlation and its derivative in the temporal length.
  `field_correlation` pads the conditioning matrix with an identity block
  and the cross vector with zeros. `field_system` returns weights, variance,
  the factor (lower triangle) and a pivot flag. Reject a flag other than
  one or a nonpositive or nonfinite variance. Apply `field_solve` to the
  factor and the accumulated weight numerator for the length pullback.

`f.spatial` and `f.temporal` use `field_length(known, floor, coordinate,
sampled)` for value and derivative. A zero `place` means fixed. Otherwise
read `g[place]`. Use `f.factor.known` for fixed channels. Otherwise use
`field_lkj(g[f.factor.places], channels)` with one entry in `channels` per
channel. Differentiate in the compact segment. Whiten channels in order with
its lower triangle and reverse in descending order. For a sampled factor,
`field_law_gradient` takes the Jacobian of its column-major vector and
the owned factor gradient, including the log determinant.

`problem.prior` is `nothing` on the first window. Otherwise the carried
Gaussian replaces the global prior and each unit prior with `prior.carried[i]`.
Their event buckets and selections are empty. Retain the observation
likelihood for every unit and the authored events for each new unit.
The carry is frozen over the window. For `field_states=:units` the saved
Gaussian replaces the whole field prior. In that case `problem.fields`
is `nothing` and `problem.field_geometry` retains the fitted layout. Apply
no packed field density. Continue to evaluate the observation factors.

A learned field map has a `problem.field_sweep`. Its `authored` flag
selects the field prior and map Jacobian. In a carried window both cancel
against the previous map. Apply the saved Gaussian to the coordinates
before the field map, transport the ordinary controls as usual and leave
the carried field controls fixed. Map fields for observations even then.

For each iteration use `field.visits[j]` for `batch.indices[j]` in the
supplied order. `field_sweep.visits(field, j; terms=n)` pads them with
inactive entries, returning `owner`, `weight` and `active`. Skip inactive
entries even for counters. Duplicate draws share one weighted visit. Use the
same visits on both signs, curvature probes and Newton designs. Evaluate
the focal visit for the ELBO and global derivatives. Other visits add
their weighted local gradients and a separate Newton objective through
`sweep_objective`. Count a positive external owner once per evaluation,
including probes. Add these counts to both `sampling.field_neighbor_calls`
and `unit_gradient_calls` in addition to the packet's base count. Increment
`visits` once for a selected unit and `draws` by its batch multiplicity.

For each sweep field call `bucket(field.owners, focus)` with the selected
units in `focus`, prepending zero for an authored law. Optional `rows`
and `parents` sizes pad the input rows and their parent columns. `ids`
are channel coordinates, `row` selects the local representative for each
pattern and channel, and `parent` points into `ids`. Use `active` and
`parent_mask` before reading. `outputs[o+1]` lists the states to map for
owner `o`, and `owned[o+1]` the states whose conditionals it owns.

Each sweep field has a compact `reader`. Select a representative with
`reader.row(ids[row[r]]; parents=m)`. Here `m` counts spatial and temporal
neighbors, before expanding their channels. Use at least one padded
neighbor when tracing a bucket of isolated points. The result names the channel
`c` and the actual number of neighbors `count`. The first
`(count + 1) * c - 1` entries of a row multiply the corresponding parent
coordinates in order. Skip the zero padding before the final scale slot.

- A fixed row's `values` already end in log SD and have no derivatives.
- Otherwise `reader.spatial`, `reader.temporal` and `reader.factor` index
  **only** `g[places]`. Use `field_length` for the lengths, and the known
  channel matrix or `field_lkj(segment, reader.channels)`. For every pair
  of points in the returned `geometry` use `sweep_correlation(east, north,
  lag, active, i, j, spatial, temporal)` with one-based indices and both
  lengths. It gives the padded correlation and both length derivatives.
  Use the child at index one for the cross vector. Apply `field_system`
  to the parent matrix and cross vector with the same checks as above.
  Pass the weights, variance, `count`, channel matrix and `c` to
  `sweep_row`. Its last slot is the SD. Use `sweep_logsd` to convert
  that slot and its derivatives to log SD.
- For `full`, propagate the two explicit correlation derivatives and
  channel derivatives through the solve and row with forward mode. For
  `scale_only`, take derivatives of the last slot alone. Otherwise read
  only values. Never contract a skipped derivative, even with zero.

Use `cell` to read each owner's control, one for a shared coordinate, or
`retained[k].c` for a saved coordinate. A retained coordinate has zero
owner and zero slot.
Its negative reader `-i` names `field_sweep.absent.sources[i]`. Apply
the saved conditional shift to the supplied draw once and gather by
`entries`. Include the retained slope in the global derivative and in
the shift of a probe with fixed noise.

For globals use `δ = g - prior.global_factor.μ` and `h = prior.geometry`.
Pass `δ`, `factor_precision(h.s, h.V, h.lower, δ)` and `h.logdet_cov` to
`streaming_global` for the normalized log density and global gradient.
For a carried unit take its point `z` in the old coordinates (use
`prior.controls[i]` for centering transport, including its Jacobian).
`carried_density(z, coupled, carried)` is its normalized log density. With
`c = prior.coupling[i]`, `coupled` is `g[c.columns]` and `carried` is
`(; mean=prior.units.M[i], precision, root, log_scale, loading, coupling)`
with `coupling=(; c.rows, weights=c.W, c.center)`. Take `precision` and `root`
of a dense unit, and `log_scale` and `loading` of a structured one, from
`brm_svi_unit_factor(prior.units, i)`. The other two are `nothing`, as are
`coupled` and `coupling` for a unit without coupling.
In reverse mode the slopes of `carried_density` in `z` and `coupled` are the
gradients the CPU fit adds, so differentiate the whole term, transport
included. `carried_term` takes the same arguments and returns the density
with both slopes. A derivative through `centering_control(x)` is `c * (1 - c)`
in its value `c`, exactly zero at the saved logits ±Inf that fix a cell.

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
or compares a recovery factor. It includes what `brm_svi_state` returns (the
factors, moments, entropy, sites and polishing average), which
`brm_svi_set_state!` writes back, and the sampling counts and random stream,
which the runner keeps in `run` itself. A repeated synchronization at the same
iteration must preserve any updates BRM has since made to the host state.
Providers that already update the complete host run in `step!` can call
`advance(step!)`.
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

# Pattern geometry is independent of the owners. Keep it as a vector of
# points, child first, in the order of the conditional's parent slots.
function _brm_svi_field_pattern(f, p; parents=nothing)
    start = f.item_ptr[p]
    required = f.item_ptr[p + 1] - start
    width = something(parents, required)
    width >= required || throw(DimensionMismatch("field pattern $p needs $required parents"))
    east, north, lag = zeros(width + 1), zeros(width + 1), zeros(width + 1)
    active = falses(width + 1)
    for j in 0:required
        u = j == 0 ? 1 : Int(f.item_position[start + j - 1])
        l = j == 0 ? 1 : Int(f.item_lag[start + j - 1])
        pos = f.geometry_position[f.geometry_ptr[p] + u - 1]
        east[j + 1], north[j + 1] = f.east[pos], f.north[pos]
        lag[j + 1] = f.lag[f.lag_ptr[p] + l - 1]
        active[j + 1] = true
    end
    (; east, north, lag, active)
end

# Materialize one requested bucket, never the Cartesian product of owners
# and field coordinates. State and parent indices address this bucket's
# state axis, which has at least one entry even in an empty plan.
function _brm_svi_field_bucket(field, i; terms=nothing, parents=nothing, states=nothing)
    f = field.f
    plan = field.plans[i + 1]
    required = length(plan.own) + length(plan.other)
    width = maximum((f.neighbor_ptr[s + 1] - f.neighbor_ptr[s]
        for s in Iterators.flatten((plan.own, plan.other))); init=0)
    n = something(terms, required)
    m = something(parents, width)
    d = something(states, max(1, length(plan.states)))
    n >= required && m >= width && d >= max(1, length(plan.states)) ||
        throw(DimensionMismatch("field bucket is too small for owner $i"))
    active, owned = falses(n), falses(n)
    state, pattern = ones(Int, n), ones(Int, n)
    parent, parent_mask = ones(Int, m, n), falses(m, n)
    ids, state_mask = ones(Int, d), falses(d)
    owner = zeros(Int, d)
    slot = ones(Int, f.nchannels, d)
    # A padded gather must refer to an available reader, even when
    # the model has no global coordinates. Empty plans need no gather.
    for j in 1:d
        isempty(plan.states) && break
        state_mask[j] = j <= length(plan.states)
        s = plan.states[state_mask[j] ? j : 1]
        ids[j] = s
        start = (s - 1) * f.nchannels
        owner[j] = field.owner[start + 1]
        for c in 1:f.nchannels
            slot[c, j] = field.slot[start + c]
        end
    end
    r = 0
    for (k, p) in enumerate(plan.patterns)
        for (mine, list, ptr) in ((true, plan.own, plan.own_ptr), (false, plan.other, plan.other_ptr))
            for idx in ptr[k]:(ptr[k + 1] - 1)
                s = list[idx]
                r += 1
                active[r], owned[r] = true, mine
                state[r], pattern[r] = searchsortedfirst(plan.states, s), p
                first = f.neighbor_ptr[s]
                for a in first:(f.neighbor_ptr[s + 1] - 1)
                    parent[a - first + 1, r] = searchsortedfirst(plan.states, f.neighbor[a])
                    parent_mask[a - first + 1, r] = true
                end
            end
        end
    end
    (; ids, state_mask, owner, slot, active, owned, state, pattern, parent, parent_mask)
end

function _brm_svi_device_field(field, ownership)
    owner = ownership.owner[field.positions]
    slot = zeros(Int, length(owner))
    for pairs in field.unit_slots, (k, j) in pairs
        slot[k] = j
    end
    for pairs in field.global_slots, (k, j) in pairs
        slot[k] = j
    end
    layout = (; field.f, field.positions, field.plans, field.unit_slots, field.global_slots,
        field.global_states, field.spatial, field.temporal, field.factor, owner, slot)
    bucket(i; kwargs...) = _brm_svi_field_bucket(layout, i; kwargs...)
    geometry(p; kwargs...) = _brm_svi_field_pattern(layout.f, p; kwargs...)
    (; layout..., bucket, geometry)
end

function _brm_svi_device_fields(t, state=t.fields)
    state === nothing && return nothing
    fields = map(field -> _brm_svi_device_field(field, t.ownership), state.fields)
    (; fields, state.blanket)
end

# One input row per channel coordinate, one solve per (pattern, channel).
# Only the rows needed by this batch appear. Shared global rows with c=1
# can have no parents in the batch even when their full conditional does.
function _brm_svi_sweep_bucket(f, owners, focus; rows=nothing, parents=nothing)
    (; needed, whole, scaled) = _brm_svi_sweep_requests(f, owners; focus)
    mapped(k) = f.cell[k] > 0 || haskey(f.retained, k)
    output = Set(k for o in owners for k in f.outputs[o+1])
    prior = Set(k for o in owners for k in f.owned[o+1])
    use(k) = k in output && (mapped(k) || (f.authored && k in prior))
    width = maximum((length(f.parents[k]) for k in needed if use(k)); init=0)
    n = something(rows, length(needed))
    m = something(parents, width)
    n >= length(needed) && m >= width ||
        throw(DimensionMismatch("field sweep bucket is too small"))
    ids, row = ones(Int, n), ones(Int, n)
    active, full, scale_only = falses(n), falses(n), falses(n)
    parent, parent_mask = ones(Int, m, n), falses(m, n)
    representatives = Dict{Tuple{Int,Int},Int}()
    for (r, k) in enumerate(needed)
        key = _brm_svi_sweep_key(f, k)
        ids[r], active[r] = k, true
        row[r] = get!(representatives, key, r)
        full[r] = !isempty(f.places) && key in whole
        scale_only[r] = !isempty(f.places) && !full[r] && key in scaled
        use(k) || continue
        for (a, j) in enumerate(f.parents[k])
            parent[a,r] = searchsortedfirst(needed, j)
            parent_mask[a,r] = true
        end
    end
    (; ids, active, row, full, scale_only, parent, parent_mask)
end

# Pad the supplied order. An inactive visit has a valid owner, zero
# weight and no objective or counter contribution, even when owner 0
# itself is among the active visits.
function _brm_svi_device_visits(packet, j; terms=nothing)
    visits = packet.visits[j]
    n = something(terms, length(visits))
    n >= length(visits) || throw(DimensionMismatch("field visit bucket is too small"))
    owner = fill(first(visits).o, n)
    weight, active = zeros(n), falses(n)
    for (r, visit) in enumerate(visits)
        owner[r], weight[r], active[r] = visit.o, visit.weight, true
    end
    (; owner, weight, active)
end

# Keep the draw cache, differentiated Julia reader and mutable work buffers
# private to the native iteration. Expose one static descriptor per field.
# A native indexed query can return a different number of coefficients
# at every coordinate. Give an RK runner a fixed-width row per bucket,
# with the same law, ordering and selected hyperparameters as that query.
function _brm_svi_sweep_reader(f)
    field, places, layout, rows = f.field, f.places, f.layout, f.reader.rows
    position(j) = j == 0 ? 0 : searchsortedfirst(places, j)
    compact(h) = (; h.known, h.floor, place=position(h.place))
    factor = (; field.factor.known, places=position.(field.factor.places))
    channels = collect(layout.channel_ids)
    footprint = field.f
    function row(k; parents=nothing)
        p, c = layout.pattern[k], layout.channel[k]
        count = footprint.item_ptr[p+1] - footprint.item_ptr[p]
        m = something(parents, count)
        m >= count || throw(DimensionMismatch("field pattern $p needs $count neighbors"))
        if rows !== nothing
            src = rows[k]
            values = zeros((m + 1) * length(channels))
            copyto!(values, 1, src, 1, length(src) - 1)
            values[end] = src[end]
            return (; c, count, values, geometry=nothing)
        end
        geometry = _brm_svi_field_pattern(footprint, p; parents=m)
        (; c, count, values=nothing, geometry)
    end
    (; row, spatial=compact(field.spatial), temporal=compact(field.temporal), factor, channels)
end

function _brm_svi_device_sweep(s)
    s === nothing && return nothing
    fields = map(s.fields) do f
        layout = (; f.field.positions, f.layout, f.parents, f.owner, f.slot, f.owned,
            f.outputs, f.inputs, f.places, f.cell, f.retained, s.authored)
        bucket(owners, focus; kwargs...) = _brm_svi_sweep_bucket(layout, owners, focus; kwargs...)
        (; layout..., bucket, reader=_brm_svi_sweep_reader(f))
    end
    (; fields, s.readers, s.authored, s.absent, visits=_brm_svi_device_visits)
end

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
        t.touched, t.prior_mean, t.sd_prior,
        centering=_brm_svi_device_centering(_brm_svi_centering(t)),
        fields=_brm_svi_device_fields(t),
        field_geometry=_brm_svi_device_fields(t, get(t, :field_geometry, nothing)),
        field_sweep=_brm_svi_device_sweep(get(t, :field_sweep, nothing)), t.previous)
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
    execution = runner(advance, _brm_svi_device_problem(target, run, controls), run, controls)
    advanced || error("GPU fitting runtime returned before advancing the fit")
    _brm_gpu_execution(execution)
end
