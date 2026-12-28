# Iterate diagnostics, not diagnostics of draws from the fitted approximation.
# Dhaka et al. (2020), arxiv:2009.00666; Welandawe et al. (2024), JMLR 25(219),
# section 5.1: search recent windows for split-Rhat <= 1.1.
# Reuse MCMCDiagnosticTools' rank-normalized/folded split-Rhat. Report bulk ESS
# separately: the paper's ESS floor belongs to precision of the subsequent
# iterate average (section 5.2), not the stationarity transition itself.
#
# Each block has its own update clock. A unit that was not selected contributes
# no observation: repeated copies of an unvisited unit cannot establish stability.
# Dyadic thinning keeps at most 512 observations per moment while extending the
# time span. This is bounded-memory storage, not a change to the optimizer stream.
const _BRM_SVI_STATIONARITY_CAPACITY = 512
# At least 100 observations in each half of the split. Shorter candidate
# windows can mistake a slow autocorrelated drift for a stationary segment.
const _BRM_SVI_STATIONARITY_MIN = 200
const _BRM_SVI_STATIONARITY_RHAT = 1.1

mutable struct _BRMSVIIterates
    values::Matrix{Float64}
    count::Int
    updates::Int
    stride::Int
end
_BRMSVIIterates(d::Int) = _BRMSVIIterates(zeros(d, 0), 0, 0, 1)
Base.isequal(a::_BRMSVIIterates, b::_BRMSVIIterates) =
    all(n -> isequal(getfield(a, n), getfield(b, n)), fieldnames(_BRMSVIIterates))

# Return a writable sample slot, or nothing when this update is thinned out.
function _brm_svi_iterate_slot!(h::_BRMSVIIterates)
    h.updates += 1
    h.updates % h.stride == 0 || return nothing
    if h.count == _BRM_SVI_STATIONARITY_CAPACITY
        for j in 1:h.count÷2
            h.values[:, j] .= view(h.values, :, 2j)
        end
        h.count ÷= 2
        h.stride *= 2
        h.updates % h.stride == 0 || return nothing
    end
    if h.count == size(h.values, 2)
        n = min(_BRM_SVI_STATIONARITY_CAPACITY, max(16, 2h.count))
        # Keep unused capacity deterministic too: checkpoints compare and serialize
        # the whole buffer, including slots that have not been observed yet.
        values = zeros(size(h.values, 1), n)
        values[:, 1:h.count] .= view(h.values, :, 1:h.count)
        h.values = values
    end
    h.count += 1
    view(h.values, :, h.count)
end

_brm_svi_stationarity_enabled(c) = get(c, :stationarity, false)
_brm_svi_stationarity_state(run) = get(run.sampling, :stationarity, nothing)
_brm_svi_stationarity_empty() = (;
    passed=false, reason=:insufficient_history, rhat=nothing, ess=nothing,
    samples=0, updates=0, stride=1)

mutable struct _BRMSVIStationarity
    globals::_BRMSVIIterates
    units::Vector{_BRMSVIIterates}
    explored::Int
    settled::Bool
    next_check::Int
    checks::Int
    report::NamedTuple
    exploration::Union{Nothing,NamedTuple}
end
Base.isequal(a::_BRMSVIStationarity, b::_BRMSVIStationarity) =
    all(n -> isequal(getfield(a, n), getfield(b, n)), fieldnames(_BRMSVIStationarity))

_brm_svi_centering_dimension(q, i) = hasproperty(q, :centering) ? length(q.centering.x[i]) : 0
_brm_svi_coupling_dimension(q, i) =
    _brm_svi_coupling(q) === nothing ? 0 : length(q.coupling.V[i])
_brm_svi_unit_history_dimension(q, i) = 2length(q.M[i]) +
    _brm_svi_centering_dimension(q, i) + _brm_svi_coupling_dimension(q, i)
function _brm_svi_stationarity_state(q, c)
    _BRMSVIStationarity(_BRMSVIIterates(2length(q.μ)),
        [_BRMSVIIterates(_brm_svi_unit_history_dimension(q, i))
            for i in eachindex(q.M)],
        0, false, c.window * max(c.min_windows, c.patience + 1), 0,
        _brm_svi_stationarity_empty(), nothing)
end

function _brm_svi_record_global!(h, q)
    slot = _brm_svi_iterate_slot!(h)
    slot === nothing && return
    d = length(q.μ)
    slot[1:d] .= q.μ
    for j in 1:d
        # Marginal log SD: invariant to rotations of the low-rank loadings.
        slot[d+j] = _svi_marginal_logsd(q.ρ[j], view(q.Β, j, :))
    end
end

_brm_svi_marginal_logsd(Λ::AbstractMatrix) = _svi_dense_logsd(Λ)
function _brm_svi_marginal_logsd(Λ::_BRMSVIUnitPrecision)
    f = Λ.factor
    [_svi_marginal_logsd(f.ρ[j], view(f.Β, j, :)) for j in eachindex(f.ρ)]
end
function _brm_svi_record_unit!(h, q, i, sites=nothing)
    slot = _brm_svi_iterate_slot!(h)
    slot === nothing && return
    d = length(q.M[i])
    slot[1:d] .= q.M[i]
    slot[d+1:2d] .= _brm_svi_marginal_logsd(q.Λ[i])
    nc = _brm_svi_centering_dimension(q, i)
    if hasproperty(q, :centering)
        slot[2d+1:2d+nc] .= _brm_svi_unit_controls(q, i)
    end
    coupling = _brm_svi_coupling(q)
    if coupling !== nothing
        V = coupling.V[i]
        widening = _brm_svi_correlated_widening(sites, coupling, i)
        for (k, j) in enumerate(coupling.rows[i])
            slot[d+j] = widening === nothing ? _svi_marginal_logsd(slot[d+j], view(V, k, :)) :
                _svi_marginal_logsd(slot[d+j], sqrt(widening[k]))
        end
        # Stable marginal widths can conceal a moving global-unit dependence.
        # Keep the represented coupling coefficients too, on this unit's clock.
        slot[2d+nc+1:end] .= vec(V)
    end
end

function _brm_svi_record_iterates!(run, indices, c)
    _brm_svi_stationarity_enabled(c) || return
    h = _brm_svi_stationarity_state(run)
    _brm_svi_record_global!(h.globals, run.q)
    foreach(i -> _brm_svi_record_unit!(h.units[i], run.q, i, run.sites), indices)
end

# Whether a row of recorded iterates moves by more than rounding error. Split-Rhat
# compares ranks, so it reads a mean that settled exactly and now only flips its last
# bits as a drift. Those flips scale with the numbers an update adds, a mean and a
# draw around it, not with a mean that happens to be near zero: hence the floor of 1.
# The allowance (2e-13 at that scale) is far below any width a factor resolves.
const _BRM_SVI_ROUNDING_ULPS = 1024
function _brm_svi_moves(row)
    allequal(row) && return false
    lo, hi = extrema(row)
    # Negated, so that a row with a NaN still counts as moving.
    !(hi - lo <= _BRM_SVI_ROUNDING_ULPS * eps(max(1.0, abs(lo), abs(hi))))
end

# Compute in bounded coordinate chunks: rank normalization must not allocate a
# second whole-model history. A settled row is stable only after real observations.
function _brm_svi_iterate_diagnostics(values)
    n, d = size(values, 2), size(values, 1)
    rhat, ess = 1.0, Float64(n)
    for first in 1:256:d
        rows = first:min(first + 255, d)
        all(isfinite, view(values, rows, :)) || return (; rhat=Inf, ess=0.0)
        active = filter(j -> _brm_svi_moves(view(values, j, :)), rows)
        isempty(active) && continue
        x = permutedims(values[active, :])
        all(isfinite, x) || return (; rhat=Inf, ess=0.0)
        stats = _brm_rank_ess_rhat(reshape(x, n, 1, length(active)))
        all(isfinite, stats.rhat) && all(isfinite, stats.ess) || return (; rhat=Inf, ess=0.0)
        rhat = max(rhat, maximum(stats.rhat))
        ess = min(ess, minimum(stats.ess))
    end
    (; rhat, ess)
end

function _brm_svi_stationarity_check(h::_BRMSVIIterates; limit=_BRM_SVI_STATIONARITY_RHAT)
    size(h.values, 1) == 0 && return merge(_brm_svi_stationarity_empty(),
        (; passed=true, reason=:empty))
    h.count >= _BRM_SVI_STATIONARITY_MIN || return merge(_brm_svi_stationarity_empty(),
        (; samples=h.count, updates=h.updates, stride=h.stride))
    best = nothing
    for n in unique(round.(Int, range(_BRM_SVI_STATIONARITY_MIN, h.count; length=5)))
        stats = _brm_svi_iterate_diagnostics(view(h.values, :, h.count-n+1:h.count))
        passed = stats.rhat <= limit
        report = (; passed, reason=passed ? :stationary : :not_stationary,
            rhat=isfinite(stats.rhat) ? stats.rhat : nothing, ess=stats.ess,
            samples=n, updates=h.updates, stride=h.stride)
        passed && return report
        if best === nothing || (stats.rhat < something(best.rhat, Inf))
            best = report
        end
    end
    best
end

function _brm_svi_stationary!(run, c)
    _brm_svi_stationarity_enabled(c) || return true
    h = _brm_svi_stationarity_state(run)
    run.iteration >= h.next_check || return false
    # As in RABVI, space checks out as the phase (or ladder stage) grows. Checking
    # diagnostics does not consume gradients or random numbers. A skipped check never
    # passes.
    elapsed = run.iteration - _brm_svi_stage_start(run, h) * c.window
    h.next_check = run.iteration + max(c.window, cld(elapsed, 10))
    h.checks += 1
    global_report = _brm_svi_stationarity_check(h.globals)
    _brm_svi_ladder_stage(run) > 0 && (global_report = _brm_svi_global_band(h.globals, global_report))
    # A later stage of settling's ladder reads the globals alone, and keeps the
    # first stage's unit reports (see the ladder's section below).
    unit_drift = get(h.report, :unit_drift, nothing)
    unit_reports = if _brm_svi_ladder_stage(run) == 0
        unit_reports, unit_drift = _brm_svi_unit_reports(run, h)
        unit_reports
    else
        h.report.units
    end
    reports = vcat([global_report], unit_reports)
    passed = all(r -> r.passed, reports)
    rhats = [r.rhat for r in reports if r.rhat !== nothing]
    esses = [r.ess for r in reports if r.ess !== nothing]
    h.report = (; passed, reason=passed ? :stationary : :not_stationary,
        rhat=isempty(rhats) ? nothing : maximum(rhats),
        ess=isempty(esses) ? nothing : minimum(esses),
        globals=global_report, units=unit_reports, unit_drift, iteration=run.iteration)
    passed
end

# In a later stage of settling's ladder, a global whose iterates barely move can fail
# split-R̂ on a movement far below anything the ladder resolves: R̂ weighs a drift
# against the iterates' own jitter, and such a global has almost none. This first
# showed up when a low-rank mean stepped on the diagonal scale alone. The mean
# now also steps along the loading columns, but the test still applies to any
# moment with very little jitter. In a later stage, the globals
# that fail split-R̂ over the last half of the stage's history still pass when
# every iterate there stays within `_BRM_SVI_LADDER_TOLERANCE` of the factor's sd
# (a mean in units of its sd, a log sd in units of 1/√2, as the ladder compares
# them; `reason = :within_tolerance`, the widest such range as `band`). The stage's
# average is then read over that half. A global with jitter of its own still faces
# R̂, and the first stage, which settles from exploration's step, is unchanged.
function _brm_svi_global_band(h::_BRMSVIIterates, report)
    report.reason === :not_stationary || return report
    D = size(h.values, 1) ÷ 2
    n = min(h.count, max(_BRM_SVI_STATIONARITY_MIN, h.count ÷ 2))
    x = view(h.values, :, h.count-n+1:h.count)
    rhats = _brm_svi_iterate_rhats(x)
    band = (; range=0.0, coordinate=0, moment=:mean)
    for j in axes(x, 1)
        rhats[j] <= _BRM_SVI_STATIONARITY_RHAT && continue
        row = view(x, j, :)
        all(isfinite, row) || return report
        lo, hi = extrema(row)
        mean_row = j <= D
        s = mean_row ? exp(Statistics.mean(view(x, D + j, :))) : inv(sqrt(2))
        z = (hi - lo) / s
        isfinite(z) || return report
        z > band.range && (band = (; range=z, coordinate=mean_row ? j : j - D,
            moment=mean_row ? :mean : :log_sd))
    end
    band.range <= _BRM_SVI_LADDER_TOLERANCE || return report
    merge(report, (; passed=true, reason=:within_tolerance, samples=n, band))
end

# Each unit's split-R̂ alone cannot certify many units: a stationary unit whose
# iterates wander slowly reads above the limit by chance, and every unit must pass.
# On the exact-Gaussian probe of 1,000 two-coordinate units (todo 1507e0u's
# `floor.jl`) 557 failed at 60,000 iterations, though none trended: a failing unit's
# second mean moved 0.0002 against its factor's sd of 0.02. That held a stationary
# fit to its budget. So where some units fail, every unit has a full history and no
# failing unit reads a steady drift (split-R̂ above `_BRM_SVI_DRIFT_RHAT`, as the
# drift gate reads a global; a line reads about 2.1), the units also pass together
# when their recent drift is negligible on the factor's own scale. The R̂ bound
# carries the per-unit test: within a trending half the trend reads as
# autocorrelation, so its effective sample size, and with it the allowance's
# degrees of freedom, collapse. Each unit's last half history is split into halves, and the
# averages of every unit mean and marginal log sd are compared as the ladder
# compares stage averages (`_brm_svi_ladder_compare`), pooled over all units. The
# allowance is sized for every coordinate of every unit, and the mean square over
# all of them, which a coherent drift of the units along a ridge moves, is precise
# however few samples each unit has. A unit's other rows (centering controls,
# coupling coefficients) have no scale of the factor's to read them in: they must
# still pass split-R̂ on that window. Returns the unit reports and the pooled test.
function _brm_svi_unit_reports(run, h)
    reports = _brm_svi_stationarity_check.(h.units)
    failed = findall(r -> !r.passed, reports)
    isempty(failed) && return reports, nothing
    all(i -> reports[i].reason === :not_stationary &&
        something(reports[i].rhat, Inf) <= _BRM_SVI_DRIFT_RHAT, failed) || return reports, nothing
    dims = [length(m) for m in run.q.M]
    tails = [max(_BRM_SVI_STATIONARITY_MIN, u.count ÷ 2) ÷ 2 for u in h.units]
    # A unit without coordinates has nothing to compare.
    active = filter(i -> dims[i] > 0, eachindex(h.units))
    halves = map((true, false)) do early
        parts = [_brm_svi_history_summary(h.units[i], tails[i], 2dims[i];
            last=early ? tails[i] : 0) for i in active]
        moments(f) = vcat([f(p)[1:dims[i]] for (p, i) in zip(parts, active)]...,
            [f(p)[dims[i]+1:2dims[i]] for (p, i) in zip(parts, active)]...)
        (; globals=(; mean=moments(p -> p.mean), se2=moments(p -> p.se2),
            dof=moments(p -> p.dof)))
    end
    owners = vcat([fill(i, dims[i]) for i in active]...)
    offsets = Dict(zip(active, cumsum([0; dims[active][1:end-1]])))
    r = _brm_svi_ladder_compare(halves...;
        names=j -> (owners[j], j - offsets[owners[j]]))
    drift = Base.structdiff(r, NamedTuple{(:change,)})
    r.agree || return reports, drift
    passing = map(failed) do i
        u, d, n = h.units[i], dims[i], 2tails[i]
        size(u.values, 1) == 2d && return true
        rows = view(u.values, 2d+1:size(u.values, 1), u.count-n+1:u.count)
        all(<=(_BRM_SVI_STATIONARITY_RHAT), _brm_svi_iterate_rhats(rows))
    end
    reports = copy(reports)
    for (i, ok) in zip(failed, passing)
        ok && (reports[i] = merge(reports[i], (; passed=true, reason=:negligible_drift)))
    end
    reports, drift
end

function _brm_svi_stationarity_explored!(run, c)
    _brm_svi_stationarity_enabled(c) || return
    h = _brm_svi_stationarity_state(run)
    h.explored = length(run.windows)
    h.exploration = h.report
    h.settled = _brm_svi_settle_windows(c) == 0
    h.globals = _BRMSVIIterates(size(h.globals.values, 1))
    h.units = [_BRMSVIIterates(size(u.values, 1)) for u in h.units]
    h.report = _brm_svi_stationarity_empty()
    h.next_check = run.iteration + c.window * (c.patience + 1)
end

# A deferred fit's centering moved its centred units' factors into new
# coordinates (`_brm_svi_activate_centering!`): their histories restart. The
# globals' do not, since the globals did not move, and the drift gate reads them.
function _brm_svi_stationarity_restart_units!(run, c)
    _brm_svi_stationarity_enabled(c) || return
    h = _brm_svi_stationarity_state(run)
    h.units = [_BRMSVIIterates(size(u.values, 1)) for u in h.units]
    nothing
end

# ── Exploration's drift gate ─────────────────────────────────────────────────
#
# Exploration's ELBO test cannot see a slow climb once many units share a batch,
# and settling's step, which moves each global mean in units of its own q sd,
# cannot finish one. A non-centred per-unit step `m + s z_i` that every unit's
# data pin is such a climb: `s` falls only as fast as every `z_i` grows. On a
# public toy of that shape at 256 units (batch 4) the ELBO test ended exploration
# at 23,000 iterations with log `s` at -1.40 of its plateau's -4.7, and settling
# then moved it by about 1e-6 per iteration, to a gain ratio of 0.963 against the
# generating 1.18 after 100,000 iterations (snag brm-svi-fit-unco-182711a4).
# Exploration's own step covers that descent at about the same rate per
# iteration at 32 and 256 units.
#
# So when the ELBO test would end exploration, it ends only once the globals'
# recent iterates are no longer dominated by a steady drift: some recent window
# of the global history reads split-Rhat at most `_BRM_SVI_DRIFT_RHAT`, searched
# as the averaging check searches for 1.1. A steady drift reads about 2.1 on
# every window (a line's split-Rhat), while an iterate that only wanders under
# exploration's constant step reads near 1: the exact Gaussian fixture of
# test/nlme_svi_settling.jl read 1.12 to 1.31 there. The gate reads no unit
# histories and consumes no random numbers; its last reading lives on the
# stationarity report, so a checkpoint resumes it exactly. It never holds
# exploration past half of `max_iterations`, so settling and averaging keep at
# least the other half.
const _BRM_SVI_DRIFT_RHAT = 1.5

_brm_svi_drift_enabled(c) = _brm_svi_stationarity_enabled(c) &&
    get(c, :exploration_drift, false) && _brm_svi_settle_windows(c) > 0
_brm_svi_drift_cap(c) = c.max_iterations ÷ 2

# Each row's rank-normalized split-Rhat (1 for a settled row, Inf for a non-finite
# one), computed in the same bounded chunks as `_brm_svi_iterate_diagnostics`.
function _brm_svi_iterate_rhats(values)
    n, d = size(values, 2), size(values, 1)
    rhat = ones(d)
    for first in 1:256:d
        rows = first:min(first + 255, d)
        bad = filter(j -> !all(isfinite, view(values, j, :)), rows)
        rhat[bad] .= Inf
        active = filter(j -> !(j in bad) && _brm_svi_moves(view(values, j, :)), rows)
        isempty(active) && continue
        x = permutedims(values[active, :])
        stats = _brm_rank_ess_rhat(reshape(x, n, 1, length(active)))
        rhat[active] .= ifelse.(isfinite.(stats.rhat), stats.rhat, Inf)
    end
    rhat
end

# The globals whose recent iterates move most: the `top` rows of the global history
# with the largest split-Rhat over its last `_BRM_SVI_STATIONARITY_MIN` samples, as
# (global index, :mean or :log_sd, Rhat). The history keeps D means, then D log sds.
function _brm_svi_moving_globals(h::_BRMSVIIterates; top=3, limit=_BRM_SVI_STATIONARITY_RHAT)
    D = size(h.values, 1) ÷ 2
    (D == 0 || h.count < _BRM_SVI_STATIONARITY_MIN) && return NamedTuple[]
    r = _brm_svi_iterate_rhats(view(h.values, :, h.count-_BRM_SVI_STATIONARITY_MIN+1:h.count))
    order = filter(k -> r[k] > limit, sortperm(r; rev=true))
    [(; index=k <= D ? k : k - D, moment=k <= D ? :mean : :log_sd, rhat=r[k])
        for k in order[1:min(top, length(order))]]
end

# Whether exploration must go on although its ELBO test passed (above), or
# `nothing` when the gate is off: old checkpoints' controls, `stationarity=false`,
# and `settle_windows=0`, where exploration already waits for the averaging check.
function _brm_svi_exploration_drift(run, c)
    _brm_svi_drift_enabled(c) || return nothing
    h = _brm_svi_stationarity_state(run)
    # A reading costs a rank-normalized split-Rhat over every global's history, so
    # a held reading is re-read only every tenth of the windows run so far, as the
    # averaging check spaces its checks. The reading rides the current report, which
    # a checkpoint carries.
    previous = get(h.report, :drift, nothing)
    w = length(run.windows)
    previous !== nothing && previous.held && run.iteration < _brm_svi_drift_cap(c) &&
        w - previous.window < max(1, previous.window ÷ 10) && return previous
    r = _brm_svi_stationarity_check(h.globals; limit=_BRM_SVI_DRIFT_RHAT)
    drifting = r.reason === :not_stationary
    capped = drifting && run.iteration >= _brm_svi_drift_cap(c)
    (; held=drifting && !capped, capped, rhat=r.rhat, rhat_limit=_BRM_SVI_DRIFT_RHAT,
       samples=r.samples, iteration=run.iteration, window=length(run.windows),
       moving=drifting ? _brm_svi_moving_globals(h.globals; limit=_BRM_SVI_DRIFT_RHAT) :
           NamedTuple[])
end

# Keep the gate's last reading on the current report, counting the windows it held
# exploration; `_brm_svi_stationarity_explored!` carries it into `exploration`.
function _brm_svi_note_drift!(run, drift, previous=get(_brm_svi_stationarity_state(run).report,
        :drift, nothing))
    h = _brm_svi_stationarity_state(run)
    held_windows = (previous === nothing ? 0 : previous.held_windows) + drift.held
    h.report = merge(h.report, (; drift=merge(drift, (; held_windows))))
    nothing
end

# ── Settling's step ladder ───────────────────────────────────────────────────
#
# A constant step is stationary around a point that the step itself biases, so an
# iterate test passes there and cannot see the bias. The unit step is the clear case.
# At the whole natural-gradient step (`unit_step` 1 on the orthogonal design), each
# visit moves a unit's mean to its conditional optimum under that iteration's draw of
# the globals, so the mean jitters with the draw. The globals' gradient reads that
# jitter as unit variance. Take a random effect `a + τ z_i` with an estimated `log τ`,
# fitted mean-field on 8 subjects with 72 rows each. There `log τ` settled 0.10 below
# the exact mean-field optimum and the fit reported convergence. Its ELBO was 0.085
# nats short, while the exact gradient still read +1. The model of that iteration in
# research/streaming_svi/sim_panel_svi.py puts the bias linear in the unit step
# (-0.16 at 1, -0.008 at 1/16) and independent of the global step. Settling lowers
# only the global step, so it keeps the bias (todo 03rfuds of
# BayesianRegressionModels:scaling-svi).
#
# So settling runs in stages, as RABVI does (Welandawe et al. 2024, JMLR 25(219),
# Algorithm 2). A stage ends where the two-window ELBO test and the iterate check
# pass on that stage's own history. Its summary is the average of each global mean
# and marginal log sd over the window the check passed on, with the squared Monte
# Carlo error of each average (variance / ESS). The next stage then halves the
# unit-side steps: unit, sites, structured and coupling. The global step stays at
# `polish_lr`. Halving it too left that panel's stage averages where they were, and
# each stage then took about twice as long as the last to reach its new stationary
# point: 80,000-90,000 settling iterations against 8,400-17,000. Polishing's decay
# and average still act on the global step. Under a bias linear in the step
# (κ = 1), the change between two successive stage averages estimates what remains
# at the later one (ρ / (1 - ρ) = 1 at ρ = ½; their Eq. A.17).
#
# The ladder reads the globals alone. The units pass their own iterate check in the
# first stage, which is settling as it was before the ladder. A unit's history gains
# one observation per visit, so refilling it for every later stage would cost about
# 200 N / B iterations a stage; on a 1,000-unit toy at batch 8 the fit never
# finished its second stage. A later stage halves the unit step, so the units only
# move less. Their bias reaches the globals, through the jitter they read as unit
# variance, and that is what each stage compares; on the panel every disagreeing
# comparison was led by `log τ`.
#
# Settling ends when that change is small in units of the factor's own scale. A mean
# reads in its marginal sd, a log sd in 1/√2, so the squares sum to the symmetric KL
# to second order. Under the same linear bias, each change is half the one before,
# so half the previous change estimates what remains as well. Each coordinate reads
# the larger of the two. A stage cut short at its minimum length (patience + 1
# windows) can end before its average has relaxed: on the panel, seed 90's third
# stage moved 0.17 sd where the halving predicted 0.31, and stopping there left
# `log τ` 0.29 sd off. Two conditions must hold:
# - no single coordinate moved more than `_BRM_SVI_LADDER_TOLERANCE` beyond its
#   noise, and
# - the mean square over all coordinates, less its noise, is at most
#   `_BRM_SVI_LADDER_MEAN_TOLERANCE`².
# The noise allowance is multiplicity-aware: its quantile is that of the largest of
# D squared t statistics at level `_BRM_SVI_LADDER_ALPHA`, so a run with no bias
# passes at its first comparison however many globals it has. Each t has the
# Welch–Satterthwaite degrees of freedom of the two averages' effective sample sizes,
# each the median over its coordinates (`_brm_svi_pooled_dof`):
# a stage's iterate check passes at an ESS of tens, and against normal quantiles the
# test-suite fixture of tight globals (test/nlme_svi_settling.jl) read single
# coordinates 4.2 noise sds off in 2 of 8 comparisons, a different coordinate each
# time and none in the comparison after.
#
# The averages must also be precise enough for the tolerances to mean anything: the
# mean square's limit, noise included, must stay below the per-coordinate tolerance's
# square, so that a change of the tolerance in every coordinate would fail it, or the
# next stage starts. That is RABVI's own criterion, the symmetric KL summed over the
# globals. A single coordinate is resolved only to its allowance: on that fixture the
# stage averages carry 0.1 to 0.13 sds of noise, from the global step's minibatch
# gradients, which no unit-step halving reduces (8 halvings left it there and the gap
# unchanged); demanding 0.2 sds per coordinate there held every fit to its budget.
# The ladder is not an optimality certificate either: a step-size bias is the only
# one it measures.
const _BRM_SVI_LADDER_RATIO = 0.5
const _BRM_SVI_LADDER_TOLERANCE = 0.2
const _BRM_SVI_LADDER_MEAN_TOLERANCE = 0.1
const _BRM_SVI_LADDER_ALPHA = 0.01

_brm_svi_ladder_enabled(c) = _brm_svi_stationarity_enabled(c) &&
    get(c, :settle_ladder, false) && _brm_svi_settle_windows(c) > 0
_brm_svi_ladder(run) = get(run.sampling, :ladder, nothing)
_brm_svi_ladder_stage(run) = (l = _brm_svi_ladder(run); l === nothing ? 0 : l.stage)
_brm_svi_ladder_factor(run) = _BRM_SVI_LADDER_RATIO^_brm_svi_ladder_stage(run)
# The window at which the current phase or ladder stage began.
_brm_svi_stage_start(run, h=_brm_svi_stationarity_state(run)) =
    (l = _brm_svi_ladder(run); l === nothing ? h.explored : l.start)

# The average and squared Monte Carlo error of the first `rows` moments of `h` over
# the `n` observations that end `last` observations from its end (by default its last
# `n`), with the error's degrees of freedom: the effective sample size less one.
function _brm_svi_history_summary(h::_BRMSVIIterates, n, rows; last=0)
    n = min(n, h.count - last)
    x = view(h.values, 1:rows, h.count-last-n+1:h.count-last)
    mean = vec(Statistics.mean(x; dims=2))
    se2 = zeros(rows)
    dof = fill(Inf, rows)
    for first in 1:256:rows
        chunk = first:min(first + 255, rows)
        active = filter(j -> _brm_svi_moves(view(x, j, :)), chunk)
        isempty(active) && continue
        stats = _brm_rank_ess_rhat(reshape(permutedims(x[active, :]), n, 1, length(active)))
        for (k, j) in enumerate(active)
            ess = stats.ess[k]
            se2[j] = isfinite(ess) && ess > 0 ? Statistics.var(view(x, j, :)) / ess : Inf
            dof[j] = isfinite(ess) ? max(ess - 1, 1.0) : 1.0
        end
    end
    (; mean, se2, dof)
end

# A stage's summary, read on the window its passing iterate check found
# (`_brm_svi_stationary!`): the globals' means, then their marginal log sds.
function _brm_svi_ladder_summary(run)
    h = _brm_svi_stationarity_state(run)
    (; iteration=run.iteration,
       globals=_brm_svi_history_summary(h.globals, h.report.globals.samples, 2length(run.q.μ)))
end

# The χ²₁ quantile at upper tail `p`: the square of the normal's at `p / 2`.
_brm_svi_chisq1_upper(p) = 2erfcinv(p)^2
# The square of Student's t with `ν` degrees of freedom at two-sided tail `p`: F(1, ν).
_brm_svi_t2_upper(ν, p) = ν >= 1e7 ? _brm_svi_chisq1_upper(p) : StatsFuns.fdistinvccdf(1, ν, p)
# A summary's degrees of freedom: the median over its coordinates. One coordinate's
# own effective sample size is too noisy an estimate to size its quantile: on 512
# iterates of autocorrelation 0.95 (ESS about 13) single coordinates read 1 to 26,
# and at 1 the allowance blinds that coordinate entirely.
function _brm_svi_pooled_dof(s)
    hasproperty(s, :dof) || return Inf
    ν = filter(isfinite, s.dof)
    isempty(ν) ? Inf : Statistics.median(ν)
end
# Welch–Satterthwaite degrees of freedom of the difference of two averages.
function _brm_svi_welch_dof(sa, νa, sb, νb)
    s = sa + sb
    s > 0 && isfinite(s) || return Inf
    s^2 / (sa^2 / νa + sb^2 / νb)
end

# Whether stage summaries `a` and `b` agree within the ladder's tolerances (above),
# with the statistics that decide it. `previous` holds the per-coordinate changes of
# the comparison before this one (its `change`): half of each bounds this one's from
# below. `names(j)` labels the worst global.
function _brm_svi_ladder_compare(a, b; previous=nothing, names=identity)
    x, y = a.globals, b.globals
    D = length(y.mean)
    d = D ÷ 2
    p = _BRM_SVI_LADDER_ALPHA / max(D, 1)
    νx, νy = _brm_svi_pooled_dof(x), _brm_svi_pooled_dof(y)
    excess = noise = noise2 = 0.0
    worst = (; z2=0.0, noise=0.0, allowance=0.0, dof=Inf, excess=-Inf, coordinate=nothing,
        moment=:mean)
    z2s, n2s, allowances = zeros(D), zeros(D), zeros(D)
    for j in 1:D
        s2 = j <= d ? exp(2y.mean[d+j]) : 0.5
        z2s[j] = (y.mean[j] - x.mean[j])^2 / s2
        n2s[j] = (x.se2[j] + y.se2[j]) / s2
        ν = _brm_svi_welch_dof(x.se2[j], νx, y.se2[j], νy)
        allowances[j] = _brm_svi_t2_upper(ν, p)
        # Half the previous change, in squares a quarter, with its noise.
        z2, n2, A = previous === nothing || previous.z2[j] / 4 <= z2s[j] ?
            (z2s[j], n2s[j], allowances[j]) :
            (previous.z2[j] / 4, previous.n2[j] / 4, previous.allowance[j])
        excess += z2 - n2
        noise += n2
        noise2 += n2^2
        e = z2 - A * n2
        e > worst.excess && (worst = (; z2, noise=n2, allowance=A, dof=ν, excess=e,
            coordinate=names(j <= d ? j : j - d), moment=j <= d ? :mean : :log_sd))
    end
    mean_excess = D == 0 ? 0.0 : excess / D
    # The mean excess's own noise: Var(z²) ≈ 2 n² for a coordinate with no bias.
    slack = D == 0 ? 0.0 : 3sqrt(2noise2) / D
    mean_limit = _BRM_SVI_LADDER_MEAN_TOLERANCE^2 + slack
    worst_limit = _BRM_SVI_LADDER_TOLERANCE^2
    rms_error = D == 0 ? 0.0 : sqrt(noise / D)
    precise = mean_limit < worst_limit
    agree = precise && worst.excess <= worst_limit && mean_excess <= mean_limit
    (; agree, precise, coordinates=D, mean_excess, mean_limit,
       worst=worst.coordinate === nothing ? nothing : worst, worst_limit, rms_error,
       change=(; z2=z2s, n2=n2s, allowance=allowances))
end

# Called where a ladder stage has passed its ELBO test and iterate check. Returns
# whether settling ends here. Otherwise the next stage starts: its unit-side steps are
# halved, and its global history, check schedule and ELBO test begin afresh. A
# comparison whose averages are too imprecise to read starts the next stage too. A
# history holds at most `_BRM_SVI_STATIONARITY_CAPACITY` observations, so waiting
# gains little, while a smaller step shrinks the jitter the averages carry.
function _brm_svi_ladder_step!(run, c; names=identity)
    h = _brm_svi_stationarity_state(run)
    summary = _brm_svi_ladder_summary(run)
    l = _brm_svi_ladder(run)
    comparisons = l === nothing ? NamedTuple[] : l.comparisons
    change = nothing
    if l !== nothing && l.previous !== nothing
        r = _brm_svi_ladder_compare(l.previous, summary; previous=get(l, :change, nothing), names)
        record = merge((; stage=l.stage, step_factor=_brm_svi_ladder_factor(run),
            iteration=run.iteration, start_window=l.start),
            Base.structdiff(r, NamedTuple{(:agree, :change)}), (; agreed=r.agree))
        push!(comparisons, record)
        r.agree && return true
        change = r.change
    end
    stage = l === nothing ? 1 : l.stage + 1
    run.sampling = merge(run.sampling, (; ladder=(; stage, start=length(run.windows),
        previous=summary, change, comparisons)))
    h.globals = _BRMSVIIterates(size(h.globals.values, 1))
    h.next_check = run.iteration + c.window * (c.patience + 1)
    false
end

# The name of the `j`th global, as a ladder comparison reports it.
_brm_svi_ladder_names(t) = j -> j <= length(t.globals) ? t.m.view.coordinates[t.globals[j]] : (:global, j)

# What the ladder reports: its stage, the step factor it reached and each comparison.
function _brm_svi_ladder_report(run)
    l = _brm_svi_ladder(run)
    l === nothing && return (; stage=0, step_factor=1.0, comparisons=NamedTuple[])
    (; l.stage, step_factor=_brm_svi_ladder_factor(run), comparisons=copy(l.comparisons))
end

# The warning of a fit that ended without converging: its end status, the iterate
# check's reading and the globals it reads as still moving, named.
function _brm_svi_unconverged_message(run, c, names; caller)
    status = _brm_svi_end_status(run, c)
    h = _brm_svi_stationarity_state(run)
    detail = if _brm_svi_stationarity_enabled(c) && h isa _BRMSVIStationarity
        rhat = get(h.report, :rhat, nothing)
        moving = _brm_svi_moving_globals(h.globals)
        l = _brm_svi_ladder(run)
        last = l === nothing || isempty(l.comparisons) ? nothing : l.comparisons[end]
        if last !== nothing && h.report.passed
            string("its iterates were stable, but settling's step ladder (stage ", l.stage,
                ", steps × ", _brm_svi_ladder_factor(run), ") had not found two successive ",
                "stage averages that agree: ", !last.precise ?
                    "the last two were not yet precise enough to compare" :
                last.worst === nothing ? "the last two differed" :
                    "the last two differed most in $(last.worst.coordinate) " *
                    "($(last.worst.moment === :mean ? "mean" : "log sd"), " *
                    "$(round(sqrt(max(last.worst.z2, 0)); sigdigits=2)) of its sds)",
                ", so the step may still bias the factor (`fit.diagnostics.stationarity.ladder`)")
        else
            string("its parameter-iterate check did not pass",
                rhat === nothing ? "" : " (split-Rhat $(round(rhat; sigdigits=3)), limit " *
                    "$(_BRM_SVI_STATIONARITY_RHAT))",
                isempty(moving) ? "" : "; globals still moving: " * join(
                    ["$(names[g.index]) ($(g.moment === :mean ? "mean" : "log sd"), Rhat " *
                        "$(round(g.rhat; sigdigits=3)))" for g in moving], ", "))
        end
    else
        "its ELBO had not stopped rising"
    end
    string("$caller: stopped ($status) after $(run.iteration) iterations without ",
        "converging: ", detail, ". The factor and its draws are those of an unconverged ",
        "fit; see `fit.diagnostics.stationarity` and `fit.diagnostics.stages`, and raise ",
        "`max_iterations`")
end

function _brm_svi_warn_unconverged(run, c, names; caller)
    _brm_svi_finished(run, c) && !run.converged || return nothing
    @warn _brm_svi_unconverged_message(run, c, names; caller)
    nothing
end

function _brm_svi_stationarity_report(run)
    h = _brm_svi_stationarity_state(run)
    h === nothing && return (; enabled=false)
    deepcopy((; enabled=true, rhat_limit=_BRM_SVI_STATIONARITY_RHAT,
       capacity=_BRM_SVI_STATIONARITY_CAPACITY,
       checks=h.checks, exploration=h.exploration, current=h.report, settled=h.settled,
       ladder=_brm_svi_ladder_report(run)))
end

_brm_svi_sampling_report(run) = Base.structdiff(run.sampling, NamedTuple{(:stationarity, :reference, :score_checks, :ladder)})

function _brm_svi_stationarity_consistent(run, c)
    _brm_svi_stationarity_enabled(c) || return true
    h = _brm_svi_stationarity_state(run)
    h isa _BRMSVIStationarity || return false
    q = run.q
    valid(x, d) = size(x.values, 1) == d &&
        0 <= x.count <= size(x.values, 2) <= _BRM_SVI_STATIONARITY_CAPACITY &&
        x.stride >= 1 && ispow2(x.stride) && x.count <= x.updates ÷ x.stride
    valid(h.globals, 2length(q.μ)) && length(h.units) == length(q.M) &&
        all(i -> valid(h.units[i], _brm_svi_unit_history_dimension(q, i)), eachindex(q.M)) &&
        0 <= h.explored <= length(run.windows)
end
