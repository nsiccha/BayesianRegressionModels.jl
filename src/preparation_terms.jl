# Backend-neutral fitted preparation for formula terms that own latent state.

struct _BRMPreparedTerm{F,S,ST,D}
    callable::F
    source::S
    state::ST
    dependencies::D
end

_brm_prepare_term(_term, _target, _context) = nothing
_brm_prepares_term(_term) = false
_brm_prepares_term(term::ExprColumn{typeof(s)}) = true
_brm_prepares_term(term::ExprColumn{typeof(t2)}) = true
_brm_prepares_term(term::ExprColumn{typeof(me)}) = true
_brm_prepares_term(term::ExprColumn{typeof(mo)}) = true
_brm_prepares_term(term::ExprColumn{typeof(mo1)}) = true
_brm_prepares_term(term::ExprColumn{typeof(interval_censored)}) = true
_brm_prepares_term(term::ExprColumn{typeof(ar)}) = true
_brm_prepares_term(term::ExprColumn{typeof(dar)}) = true
_brm_prepares_term(term::ExprColumn{typeof(rw)}) = true
_brm_prepares_term(term::ExprColumn{typeof(cdar)}) = true
_brm_prepares_term(term::ExprColumn{typeof(car)}) = true

_brm_term_arg_name(value::NamedColumn) = name(value)
_brm_term_arg_name(_value) = nothing
# Canonical key for a term as a backend sees it. Must agree character for
# character with `_term_address_key` in `macro.jl`, which builds the same key
# from surface syntax: that agreement is the address resolution. Numeric and
# keyword arguments are excluded on both sides, so `me(x, 0.5)` and `me(x)`
# name one term.
_brm_prepared_term_key(term::ExprColumn) = Symbol(nameof(getf(term)), "(",
    join((value for value in (_brm_term_arg_name(arg) for arg in getargs(term))
          if !isnothing(value)), ","), ")")

function _brm_term_prior_spec(term, target, context, class; component=nothing)
    brmi = hasproperty(context, :parent) ? context.parent :
           hasproperty(context, :brmi) ? context.brmi : nothing
    isnothing(brmi) && return nothing
    resolved = hasproperty(context, :term_priors) ? context.term_priors :
               _brm_resolve_term_priors(brmi)
    per_term = something(_brm_term_override(get(resolved, target, Dict()), term), Dict())
    slots = filter(slot -> slot.class === class && slot.component === component,
                   _brm_term_prior_slots(term))
    isempty(slots) && return nothing
    entry = get(per_term, only(slots).name, nothing)
    isnothing(entry) ? nothing : entry.spec
end

_brm_term_prior_expression(term, target, context, class; component=nothing,
                           default=ExprColumn(Normal, 0.0, 1.0)) =
    something(_brm_term_prior_spec(term, target, context, class; component),
              (; expression=default)).expression

function _brm_term_data(term_name::Symbol, value, context)
    value isa NamedColumn || error(
        "BRM term preparation: `$term_name` expects a data-column argument",
        _brm_inline_gather_hint(value))
    key = name(value)
    haskey(context.data, key) || error(
        "BRM term preparation: `$term_name` data column `$key` is unavailable")
    key, context.data[key]
end

function _brm_prepare_term(term::ExprColumn{typeof(s)}, target::Symbol,
                           context)
    args = getargs(term)
    length(args) == 1 || error(
        "BRM term preparation: `s(x)` expects one positional argument")
    isempty(getkwargs(term)) || error(
        "BRM term preparation: `s(x)` does not support keyword arguments")
    source, raw = _brm_term_data(:s, only(args), context)
    raw isa AbstractVector{<:Real} || error(
        "BRM term preparation: `s($source)` requires numeric data")
    # A frozen replay fits the basis to the training data (`_brm_fitted`).
    fit = _brm_fitted(_brm_fit_spline, :spline, source, raw)
    Xnull, Zpen = _brm_apply_spline(fit, raw)
    sd_prior = _brm_term_prior_expression(term, target, context, :term_sd)
    _BRMPreparedTerm(s, source, (; target, fit, Xnull, Zpen, sd_prior), (source,))
end

function _brm_prepare_term(term::ExprColumn{typeof(t2)}, target::Symbol,
                           context)
    args = getargs(term)
    length(args) == 2 || error(
        "BRM term preparation: `t2(x, z)` expects two positional margins")
    _brm_check_frozen_setting(:t2, :k, get(getkwargs(term), :k, nothing))
    k, _, _ = _brm_t2_options(getkwargs(term))
    first_source, x = _brm_term_data(:t2, args[1], context)
    second_source, z = _brm_term_data(:t2, args[2], context)
    (x isa AbstractVector{<:Real} && z isa AbstractVector{<:Real}) || error(
        "BRM term preparation: `t2` margins must be numeric data columns")
    fit = _brm_fitted(Symbol(:t2_, second_source, :_k, k), first_source, x) do x_fit
        _brm_fit_t2(x_fit, _brm_fit_source(second_source, z); k)
    end
    Xfixed, Zrr, Zrn, Znr = _brm_apply_t2(fit, x, z)
    sources = (first_source, second_source)
    sd_priors = ntuple(3) do index
        _brm_term_prior_expression(term, target, context, :term_sd;
            component=(:rr, :rn, :nr)[index])
    end
    state = (; target, fit, Xfixed, Zrr, Zrn, Znr, sd_priors,
        k_source=_brm_t2_k_source(getkwargs(term)))
    _BRMPreparedTerm(t2, sources, state, sources)
end

function _brm_prepare_term(term::ExprColumn{typeof(me)}, target::Symbol,
                           context)
    args = getargs(term)
    length(args) == 2 || error(
        "BRM term preparation: `me(x, sd)` expects two positional arguments")
    isempty(getkwargs(term)) || error(
        "BRM term preparation: `me(x, sd)` does not accept keywords")
    source, raw = _brm_term_data(:me, args[1], context)
    raw isa AbstractVector{<:Real} || error(
        "BRM term preparation: `me($source, sd)` requires numeric observations")
    sd_x = args[2]
    (sd_x isa Real && !(sd_x isa Bool) && isfinite(sd_x) && sd_x > 0) || error(
        "BRM term preparation: `me($source, sd)` requires finite numeric sd > 0")
    latent_prior = _brm_term_prior_expression(
        term, target, context, :term_latent)
    state = (; target, x_obs=collect(Float64, raw), sd_x=Float64(sd_x),
             latent_prior)
    _BRMPreparedTerm(me, source, state, (source,))
end

_brm_simplex_alpha_metadata(_constructor, _prior) = nothing
function _brm_simplex_alpha_metadata(::Type{<:Dirichlet}, prior)
    alpha = only(getargs(prior))
    alpha isa AbstractVector{<:Real} ? alpha : nothing
end

function _brm_prepare_monotonic(term, target, context)
    args = getargs(term)
    length(args) == 1 || error("BRM term preparation: monotonic term needs one argument")
    isempty(getkwargs(term)) || error(
        "BRM term preparation: monotonic term does not accept keywords")
    source, raw = _brm_term_data(nameof(getf(term)), only(args), context)
    # A frozen replay codes the training levels (`_brm_fitted`).
    levels = _brm_fitted_levels(source, raw)
    idx = _brm_apply_levels(levels, raw)
    simplex_prior = _brm_normalize_simplex_prior(_brm_term_prior_expression(
        term, target, context, :term_simplex; default=ExprColumn(Dirichlet, 1.0)),
        length(levels) - 1)
    alpha = _brm_simplex_alpha_metadata(getf(simplex_prior), simplex_prior)
    _BRMPreparedTerm(getf(term), source,
        (; target, levels, idx, alpha, simplex_prior), (source,))
end


_brm_term_prior_expressions(term::_BRMPreparedTerm{typeof(s)}) =
    (; sd=term.state.sd_prior)
_brm_term_prior_expressions(term::_BRMPreparedTerm{typeof(t2)}) =
    (; sd=term.state.sd_priors)
_brm_term_prior_expressions(term::_BRMPreparedTerm{typeof(me)}) =
    (; latent=term.state.latent_prior)
_brm_term_prior_expressions(term::_BRMPreparedTerm{typeof(mo)}) =
    (; simplex=term.state.simplex_prior)
_brm_term_prior_expressions(term::_BRMPreparedTerm{typeof(mo1)}) =
    (; simplex=term.state.simplex_prior)
_brm_term_prior_expressions(
    term::_BRMPreparedTerm{typeof(interval_censored)}) =
    (; latent=term.state.latent_prior)
_brm_term_prior_expressions(term::_BRMPreparedTerm{typeof(ar)}) = NamedTuple()
_brm_term_prior_expressions(term::_BRMPreparedTerm{typeof(dar)}) =
    (; ar=term.state.ar_prior, sd=term.state.sd_prior)
_brm_term_prior_expressions(term::_BRMPreparedTerm{typeof(rw)}) =
    (; sd=term.state.sd_prior)
_brm_term_prior_expressions(term::_BRMPreparedTerm{typeof(cdar)}) =
    (; ar=term.state.ar_prior, sd=term.state.sd_prior)
_brm_term_prior_expressions(term::_BRMPreparedTerm{typeof(car)}) =
    term.state.type === :bym2 ?
        (; sd=term.state.sd_prior, mixing=term.state.mixing_prior) :
        (; sd=term.state.sd_prior)
_brm_prepare_term(term::ExprColumn{typeof(mo)}, target::Symbol, context) =
    _brm_prepare_monotonic(term, target, context)
_brm_prepare_term(term::ExprColumn{typeof(mo1)}, target::Symbol, context) =
    _brm_prepare_monotonic(term, target, context)

function _brm_interval_predictor_plan(x_raw, upper_raw, lower::Real)
    x = collect(Float64, x_raw)
    upper = collect(Float64, upper_raw)
    length(x) == length(upper) || error(
        "BRM term preparation: interval predictor bounds have unequal lengths")
    all(isfinite, x) && all(isfinite, upper) && isfinite(lower) || error(
        "BRM term preparation: interval predictor data must be finite")
    any(x .< upper) && error(
        "BRM term preparation: quantified interval predictor values must not be below upper bounds")
    Jinterval = findall(x .== upper)
    isempty(Jinterval) && error(
        "BRM term preparation: interval predictor has no interval-censored rows")
    all(lower .< upper[Jinterval]) || error(
        "BRM term preparation: interval predictor lower bounds must be below upper bounds")
    Jexact = findall(x .> upper)
    (; x_exact=x[Jexact], x_lower=fill(Float64(lower), length(Jinterval)),
     x_upper=upper[Jinterval], Jexact=collect(Int, Jexact),
     Jinterval=collect(Int, Jinterval), nobs=length(x))
end

function _brm_prepare_term(term::ExprColumn{typeof(interval_censored)},
                           target::Symbol, context)
    args, kw = getargs(term), getkwargs(term)
    length(args) == 1 && haskey(kw, :upper) || error(
        "BRM term preparation: interval_censored predictor needs x and upper")
    all(key -> key in (:lower, :upper), keys(kw)) || error(
        "BRM term preparation: unsupported interval_censored predictor keyword")
    source, x = _brm_term_data(:interval_censored, only(args), context)
    upper_source, upper = _brm_term_data(:interval_censored, kw.upper, context)
    lower = get(kw, :lower, 0.0)
    lower isa Real || error("BRM term preparation: interval lower bound must be numeric")
    plan = _brm_interval_predictor_plan(x, upper, lower)
    latent_prior = _brm_term_prior_expression(
        term, target, context, :term_latent)
    _BRMPreparedTerm(interval_censored, (source, upper_source),
        (; target, plan..., lower=Float64(lower), latent_prior),
        (source, upper_source))
end

# `differenced`: the term integrates its increments (dar, rw); `persistence`: the
# increments carry a sampled AR(1) coefficient (dar) — a random walk (rw) has
# none, so it owns no `ar` slot.
function _brm_prepare_ar_term(term, target, context, differenced;
                              persistence::Bool=differenced)
    args, kw = getargs(term), getkwargs(term)
    length(args) == 1 || error("BRM term preparation: AR term needs one time axis")
    all(key -> key === :p, keys(kw)) && get(kw, :p, 1) == 1 || error(
        "BRM term preparation: AR terms currently require p=1")
    source, raw = _brm_term_data(nameof(getf(term)), only(args), context)
    time = _brm_ar_time(getf(term), source, raw; prefix="BRM term preparation")
    ar_prior = persistence ? _brm_term_prior_expression(
        term, target, context, :term_ar;
        default=ExprColumn(Normal, 0.5, 0.2)) : nothing
    sd_prior = differenced ? _brm_term_prior_expression(
        term, target, context, :term_sd;
        default=ExprColumn(Normal, 0.0, 0.2)) : nothing
    _BRMPreparedTerm(getf(term), source,
        (; target, time, ar_prior, sd_prior), (source,))
end

# The times of an `ar(t)` or `dar(t)` path. The path has one state per row, each
# following the state of the row before, so the rows must be one series in the
# order of time: unsorted rows would link the wrong observations, and rows that
# share a time would be two steps.
function _brm_ar_time(callable, source, raw; prefix)
    (raw isa CA.CategoricalVector || nonmissingtype(eltype(raw)) === Bool) && error(
        "$prefix: the time axis of `$(nameof(callable))($source)` must be a plain " *
        "numeric vector")
    time = collect(Float64, raw)
    isempty(time) && error("$prefix: AR time axis cannot be empty")
    all(isfinite, time) || error("$prefix: AR time axis must be finite")
    row = findfirst(<=(0), diff(time))
    isnothing(row) || error(
        "$prefix: the time axis of `$(nameof(callable))($source)` must be strictly " *
        "increasing: each row is one step after the row before it, but row " *
        "$(row + 1) has time $(time[row + 1]) after $(time[row]). Sort the rows by " *
        "`$source`; for several series use `cdar($source; by=series)`, and for rows " *
        "that share a time `rw($source)`")
    time
end
_brm_prepare_term(term::ExprColumn{typeof(ar)}, target::Symbol, context) =
    _brm_prepare_ar_term(term, target, context, false)
_brm_prepare_term(term::ExprColumn{typeof(dar)}, target::Symbol, context) =
    _brm_prepare_ar_term(term, target, context, true)
# `rw(time; order, sum_to_zero)`: a random walk over the SORTED DISTINCT values of
# `time`; each row reads the point of its own time value, so rows may share times (a
# long frame with several groups per day gets one shared walk). Unique increasing
# times reduce to the plain path. `order` and `sum_to_zero` select the law
# (`rw`'s docstring); a sum-to-zero walk needs a difference to constrain.
function _brm_prepare_term(term::ExprColumn{typeof(rw)}, target::Symbol, context)
    args, kw = getargs(term), getkwargs(term)
    length(args) == 1 || error("BRM term preparation: `rw(time)` needs one time axis")
    (; order, sum_to_zero) = _brm_rw_options(kw)
    source, raw = _brm_term_data(:rw, only(args), context)
    time = collect(Float64, raw)
    isempty(time) && error("BRM term preparation: `rw` time axis cannot be empty")
    all(isfinite, time) || error("BRM term preparation: `rw` time axis must be finite")
    steps = collect(Float64, _brm_walk_grid(source, raw))
    _brm_check_walk_replay_rows(:rw, source, "step", time, steps)
    sum_to_zero && length(steps) <= order && error(
        "BRM term preparation: `rw($source; order = $order, sum_to_zero = true)` needs " *
        "at least $(order + 1) distinct `$source` values, got $(length(steps)): with " *
        "fewer, no $(order == 1 ? "first" : "second") difference constrains the walk")
    time_idx = [searchsortedfirst(steps, v) for v in time]
    sd_prior = _brm_term_prior_expression(term, target, context, :term_sd;
                                          default=ExprColumn(Normal, 0.0, 0.2))
    _BRMPreparedTerm(rw, source, (; target, time, steps, n_steps=length(steps), time_idx,
                     sd_prior, order, sum_to_zero), (source,))
end
function _brm_replay_rw(training, raw)
    time = collect(Float64, raw)
    all(isfinite, time) || error("BRM term replay: `rw` time axis must be finite")
    steps, _ = _brm_walk_replay_steps(training.state.steps, time, :rw)
    time_idx = [searchsortedfirst(steps, v) for v in time]
    _BRMPreparedTerm(rw, training.source,
        merge(training.state, (; time, steps, n_steps=length(steps), time_idx)),
        training.dependencies)
end
function _brm_replay_term(::typeof(rw), training, fresh::ExprColumn, context)
    source, raw = _brm_term_data(:rw, only(getargs(fresh)), context)
    source === training.source || error("BRM term replay: `rw` source changed")
    _brm_replay_rw(training, raw)
end
_brm_replay_term(::typeof(rw), training, fresh::_BRMPreparedTerm, context) =
    _brm_replay_rw(training, context.data[training.source])

# `cdar(step; by=group, cor=C)`: per-group deviations that follow a damped walk
# over the sorted distinct `step` values with innovations correlated across
# groups by the Cholesky factor of `C` (independent without `cor`, or `cor=I`).
# The row contribution is the deviation of the row's group at the row's step, so
# the term needs both index maps.
_brm_cdar_levels(values) = sort!(unique(collect(values)))
function _brm_cdar_levels(values::AbstractVector{<:AbstractString})
    sort!(unique(collect(String, values)))
end
# The grid a walk term (`cdar`, `rw`) is prepared on: the sorted distinct values
# of its column, fitted (`_brm_fitted`) like the level sets the RK program
# computes in-graph from the same column's fit-role input
# (`brm_fit_levels(<column>_fit)`), so the Julia side and the program agree: the
# data's own values in a fit, the training column's on a frozen replay (unless
# `resample_groups` names it), and the exported grid on a data-free replay.
_brm_walk_grid(source::Symbol, raw) = _brm_fitted(_brm_cdar_levels, :walk_grid, source, raw)
# On a frozen replay each row reads the fitted walk at its own step (and group),
# so a replay may repeat, reorder or leave out grid cells. A value the fitted
# grid lacks has no fitted innovation. After the last fitted step it is a
# forecast, which SBBRMI's replay appends (`_brm_walk_replay_steps`) and this
# planning does not; inside or before the grid it is refused on every backend.
function _brm_check_walk_replay_rows(term::Symbol, source::Symbol, what, raw, grid)
    _brm_frozen_replay() === nothing && return nothing
    for value in raw
        k = searchsortedfirst(grid, value)
        k <= length(grid) && grid[k] == value && continue
        shown = isempty(grid) ? "" : " ($(first(grid)) to $(last(grid)))"
        after = what == "step" && !isempty(grid) && value > last(grid)
        error("BRM replay: `$term` $what value $(repr(value)) of `$source` is not on ",
            "the fitted grid$shown. A frozen replay reads the fitted walk at the ",
            "fitted $(what)s only. ", after ?
                "Forecasting steps after the fitted grid is not built on RKBRMI " *
                "yet; SBBRMI's `reprocess` appends them." :
            what == "step" ? "A step inside or before the fitted grid has no fitted " *
                "innovation: refit with that step." :
                "Rebuild with `freeze_constants=false` to fit a walk of the new levels.")
    end
    nothing
end
# A replay of a walk term (`rw`, `cdar`) keeps the fitted grid, whose steps own
# the fitted innovations, and may append steps after its last one (a forecast).
# A step the fit did not have inside or before the fitted grid would shift every
# later innovation onto the wrong step, so it is refused. Returns the fitted
# grid followed by the appended steps and how many were appended.
function _brm_walk_replay_steps(fitted, raw, term::Symbol; prefix="BRM term replay")
    fresh = setdiff(_brm_cdar_levels(raw), fitted)
    for s in fresh
        s > last(fitted) || error(
            "$prefix: `$term` step value $s is not on the fitted grid ",
            "($(first(fitted)) to $(last(fitted))) and lies inside the fitted grid or ",
            "before it. A replay appends steps only after the last fitted one (a ",
            "forecast): a step inside the fitted grid has no fitted innovation. Refit ",
            "with that step.")
    end
    vcat(fitted, fresh), length(fresh)
end
# `cor` read as data: a field (its key and value) or a literal (no key). The
# identity, `LinearAlgebra.I`, is independent levels and stays `nothing`: no
# `P × P` matrix is formed, so the term's cost is linear in the levels.
function _brm_cdar_cor(value, context)
    if value isa NamedColumn
        key, raw = _brm_term_data(:cdar, value, context)
        return key, _brm_cdar_cor_matrix(raw)
    end
    nothing, _brm_cdar_cor_matrix(value)
end
const _BRM_CDAR_COR = "cdar(...; cor=...)"
_brm_cdar_cor_matrix(x) = _brm_correlation_matrix(x; what=_BRM_CDAR_COR)
function _brm_cdar_cor_matrix(x::LinearAlgebra.UniformScaling)
    isone(x.λ) || error(
        "BRM term preparation: `$_BRM_CDAR_COR` got `$(x.λ) * I`; a correlation has ",
        "a unit diagonal, so independent levels are `I` (or no `cor=`), and ",
        "`sd(lp, cdar(step))` is the walk's scale")
    nothing
end
_brm_cdar_factor(C) = _brm_correlation_factor(C; what=_BRM_CDAR_COR)
_brm_cdar_factor(::Nothing) = nothing

# A known correlation matrix supplied as data: a matrix, or a flattened square
# matrix (one data-frame column), checked and factored once in Julia. Shared by
# `cdar(...; cor=C)` and the level correlation of a grouping (`cor=C`,
# src/level_correlation.jl); `what` names the spelling in the errors.
_brm_correlation_matrix(C::AbstractMatrix{<:Real}; what) = Matrix{Float64}(C)
function _brm_correlation_matrix(v::AbstractVector{<:Real}; what)
    P = isqrt(length(v))
    P * P == length(v) || error(
        "BRM term preparation: `$what` got a vector of length $(length(v)), " *
        "which is not a flattened square matrix")
    Matrix{Float64}(reshape(collect(Float64, v), P, P))
end
_brm_correlation_matrix(x; what) = error(
    "BRM term preparation: `$what` needs a `P × P` numeric matrix " *
    "(a data field or a literal), got $(typeof(x))")
function _brm_correlation_factor(C::AbstractMatrix{<:Real}; what)
    size(C, 1) == size(C, 2) || error(
        "BRM term preparation: `$what` needs a square matrix, got $(size(C))")
    all(isfinite, C) || error("BRM term preparation: `$what` must be finite")
    maximum(abs.(C .- C')) <= 1e-10 * max(1.0, maximum(abs.(C))) || error(
        "BRM term preparation: `$what` must be symmetric")
    F = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(Matrix{Float64}(C)); check=false)
    LinearAlgebra.issuccess(F) || error(
        "BRM term preparation: `$what` must be positive definite")
    Matrix{Float64}(F.L)
end
# `by` names a replay's group column: its unseen levels are drawn by `resample_groups`.
function _brm_cdar_indices(step_raw, steps, group_raw, groups; prefix="BRM term preparation",
                           by=nothing)
    step_idx = Vector{Int}(undef, length(step_raw))
    for (i, s) in enumerate(step_raw)
        j = searchsortedfirst(steps, s)
        (j <= length(steps) && steps[j] == s) || error(
            "$prefix: `cdar` step value $s is not on the step grid")
        step_idx[i] = j
    end
    group_idx = Vector{Int}(undef, length(group_raw))
    position = Dict(g => j for (j, g) in enumerate(groups))
    for (i, g) in enumerate(group_raw)
        j = get(position, g, nothing)
        isnothing(j) && error("$prefix: `cdar` group `$g` is not a fitted group level",
            isnothing(by) ? "" : "; `resample_groups=[:$by]` draws the levels of " *
            "`$by` from the fitted law, a level the fit did not see included")
        group_idx[i] = j
    end
    step_idx, group_idx
end
# Without `cor=`, or with `cor=I`, the levels are independent: `cor` and `L` are
# `nothing` and no `P × P` matrix exists anywhere downstream.
function _brm_prepare_term(term::ExprColumn{typeof(cdar)}, target::Symbol, context)
    args, kw = getargs(term), getkwargs(term)
    length(args) == 1 || error(
        "BRM term preparation: `cdar(step; by=group, cor=C)` needs exactly one step axis")
    haskey(kw, :by) || error("BRM term preparation: `cdar(step; by=group, cor=C)` needs `by=`")
    extra = setdiff(keys(kw), (:by, :cor))
    isempty(extra) || error(
        "BRM term preparation: `cdar` takes only `by=` and `cor=`, got $(collect(extra))")
    source, step_raw = _brm_term_data(:cdar, only(args), context)
    group_source, group_raw = _brm_term_data(:cdar, kw.by, context)
    cor_source, C = haskey(kw, :cor) ? _brm_cdar_cor(kw.cor, context) : (nothing, nothing)
    all(isfinite, step_raw) || error("BRM term preparation: `cdar` step axis must be finite")
    steps = _brm_walk_grid(source, step_raw)
    groups = _brm_walk_grid(group_source, group_raw)
    _brm_check_walk_replay_rows(:cdar, source, "step", step_raw, steps)
    _brm_check_walk_replay_rows(:cdar, group_source, "group", group_raw, groups)
    P, W = length(groups), length(steps)
    isnothing(C) || size(C) == (P, P) || error(
        "BRM term preparation: `cdar(...; cor=...)` is $(size(C)) but `by` has $P levels")
    L = _brm_cdar_factor(C)
    step_idx, group_idx = _brm_cdar_indices(step_raw, steps, group_raw, groups)
    ar_prior = _brm_term_prior_expression(term, target, context, :term_ar;
                                          default=ExprColumn(Normal, 0.5, 0.2))
    sd_prior = _brm_term_prior_expression(term, target, context, :term_sd;
                                          default=ExprColumn(Normal, 0.0, 0.2))
    sources = isnothing(cor_source) ? (source, group_source) : (source, group_source, cor_source)
    _BRMPreparedTerm(cdar, (source, group_source),
        (; target, steps, groups, n_groups=P, n_steps=W, cor=C, L, step_idx, group_idx,
           ar_prior, sd_prior), sources)
end

# `car(area; edges=(from, to), type=:icar|:bym2)`: an areal field over the graph
# whose nodes are every label in `edges` and in `area` — or, with
# `nodes=<data vector>`, exactly that vector's labels: the complete known
# support, declared apart from the observed rows, so an area with no rows and
# no neighbours (an island whose every row a hold-out withholds) keeps its
# place and a replay onto its rows finds it (snag atlas-conditiona-48d4086a);
# a row or edge naming a label outside it is refused. Labels compare by value
# after normalisation (integer-valued numbers become `Int`, strings `String`),
# so an edge list read as `Float64` codes still names the `Int` areas.
const _BRM_CAR_TYPES = (:icar, :bym2)
_brm_car_label(x::AbstractString, what) = String(x)
_brm_car_label(x::Integer, what) = Int(x)
_brm_car_label(x::Real, what) = isfinite(x) && isinteger(x) ? Int(x) : error(
    "BRM term preparation: `car` $what label $x is not an integer code or a string")
_brm_car_label(x::CA.CategoricalValue, what) = _brm_car_label(CA.unwrap(x), what)
_brm_car_label(::Missing, what) = error(
    "BRM term preparation: `car` $what holds a missing label")
_brm_car_label(x, what) = error(
    "BRM term preparation: `car` $what label $(repr(x)) is neither an integer code " *
    "nor a string")
# The comprehension keeps the labels' one type (`Vector{Int}` or
# `Vector{String}`; mixed kinds widen and `_brm_car_graph` refuses them), so
# the graph's node labels, which RK binds as the `<term>_nodes` data column,
# are concretely typed (snag car-separator-em-f5c71279).
_brm_car_labels(raw, what) = [_brm_car_label(x, what) for x in raw]

function _brm_car_arguments(term)
    args, kw = getargs(term), getkwargs(term)
    length(args) == 1 || error(
        "BRM term preparation: `car(area; edges=(from, to), type=...)` takes exactly " *
        "one area column, got $(length(args)) positional arguments")
    extra = setdiff(keys(kw), (:edges, :nodes, :type, :scaled))
    isempty(extra) || error(
        "BRM term preparation: `car` takes only `edges=`, `nodes=`, `type=` and " *
        "`scaled=`, got $(collect(extra))")
    haskey(kw, :edges) || error(
        "BRM term preparation: `car(area; edges=(from, to), type=...)` needs `edges=`")
    haskey(kw, :type) || error(
        "BRM term preparation: `car(area; edges=(from, to), type=...)` needs `type=` " *
        "(`:icar` or `:bym2`)")
    kw.type in _BRM_CAR_TYPES || error(
        "BRM term preparation: `car(...; type=$(repr(kw.type)))` is not supported; " *
        "use `:icar` or `:bym2`")
    edges = kw.edges
    edges isa Tuple && length(edges) == 2 && all(e -> e isa NamedColumn, edges) || error(
        "BRM term preparation: `car(...; edges=...)` must name two data vectors, " *
        "`edges=(from, to)`, got $(repr(edges))")
    nodes = get(kw, :nodes, nothing)
    nodes === nothing || nodes isa NamedColumn || error(
        "BRM term preparation: `car(...; nodes=...)` must name one data vector " *
        "holding every area of the graph, got $(repr(nodes))",
        _brm_inline_gather_hint(nodes))
    only(args), edges, nodes, kw.type, _brm_car_scaled(kw)
end

# `scaled=true` divides each area's ICAR value by `sqrt(s_c)`, the scaling factor
# of its connected component, so `sd(lp, car(area))` is the field's marginal SD
# (R-INLA's `besag` with `scale.model = TRUE`; Sørbye and Rue 2014), and gives
# each island its own `Normal(0, sigma)` effect (Freni-Sterrantino et al. 2018):
# the BYM2 field with its mixing share held at 1. BYM2 is scaled by definition,
# since its mixing share is a share of the variance only when its ICAR part is
# scaled (Riebler et al. 2016), so `scaled=false` is refused there.
function _brm_car_scaled(kw)
    scaled = get(kw, :scaled, kw.type === :bym2)
    scaled isa Bool || error(
        "BRM term preparation: `car(...; scaled=...)` must be `true` or `false`, " *
        "got $(repr(scaled))")
    kw.type === :bym2 && !scaled && error(
        "BRM term preparation: `car(...; type=:bym2, scaled=false)` is refused: " *
        "BYM2's mixing share is the spatial share of the variance only when its " *
        "ICAR part is scaled (Riebler et al. 2016). For an unscaled field write " *
        "`type=:icar`")
    scaled
end
# Whether a prepared `car` term's state (or an RK plan term's options) is the
# variance-scaled ICAR field, `type=:icar, scaled=true`.
_brm_car_scaled_icar(st) = st.type === :icar && get(st, :scaled, false) === true

# Connected components of the structured nodes, each as the ascending node list,
# ordered by their smallest node.
function _brm_car_components(n::Int, pairs)
    parent = collect(1:n)
    root(i) = (while parent[i] != i; parent[i] = parent[parent[i]]; i = parent[i]; end; i)
    for (a, b) in pairs
        ra, rb = root(a), root(b)
        ra == rb || (parent[max(ra, rb)] = min(ra, rb))
    end
    members = Dict{Int,Vector{Int}}()
    for i in 1:n
        push!(get!(members, root(i), Int[]), i)
    end
    sort!(collect(values(members)); by=first)
end

# BYM2 scaling factor of one connected component: the geometric mean of the
# diagonal of the generalized inverse of its ICAR precision `Q = D - W`, which
# is the covariance of the field under its sum-to-zero constraint (Riebler et al.
# 2016; Morris et al. 2019). Exact and sparse, linear in the factor's entries
# (snag `car-units-border-aa5e8712`): grounding the last area,
# `G₀ = [Q_g⁻¹ 0; 0 0]` is a generalized inverse of `Q`, the Moore–Penrose one
# is `(I - J) G₀ (I - J)` with `J = 11'/n`, so its diagonal is
# `(Q_g⁻¹)_ii - 2 y_i / n + 1'y / n²` with `y = Q_g⁻¹1` (`1'y / n²` at the
# ground), and `diag(Q_g⁻¹)` is the selected inverse of the grounded
# Laplacian's sparse Cholesky factor.
function _brm_car_scaling_factor(n::Int, pairs)
    rows, cols = Int[], Int[]
    for (a, b) in pairs
        append!(rows, (a, b, a, b))
        append!(cols, (a, b, b, a))
    end
    Q = sparse(rows, cols, repeat([1.0, 1.0, -1.0, -1.0], length(pairs)), n, n)
    factor = LinearAlgebra.cholesky(Q[1:(n - 1), 1:(n - 1)])
    y = factor \ ones(n - 1)
    total = sum(y)
    diagonal = vcat(_brm_selinv_diag(factor) .-
        2 .* y ./ n .+ total / n^2, total / n^2)
    all(>(0), diagonal) || error(
        "BRM term preparation: internal: a connected `car` component of $n areas " *
        "has a non-positive generalized-inverse variance")
    exp(sum(log, diagonal) / n)
end

function _brm_car_graph(area_labels, from_labels, to_labels, node_labels=nothing)
    length(from_labels) == length(to_labels) || error(
        "BRM term preparation: `car` edge vectors have unequal lengths " *
        "($(length(from_labels)) and $(length(to_labels)))")
    declared = node_labels !== nothing
    declared && isempty(node_labels) && error(
        "BRM term preparation: `car(...; nodes=...)` names no area; list every area " *
        "of the graph")
    all_labels = declared ? vcat(node_labels, area_labels, from_labels, to_labels) :
        vcat(area_labels, from_labels, to_labels)
    kinds = unique(map(typeof, all_labels))
    length(kinds) <= 1 || error(
        "BRM term preparation: `car` area, edge and node labels mix " *
        "$(join(kinds, " and ")); write them all as integer codes or all as strings")
    nodes = sort!(unique(declared ? node_labels : all_labels))
    lookup = Dict(label => k for (k, label) in enumerate(nodes))
    # A declared support is the whole graph: a row or an edge naming an area
    # outside it is a mistake to refuse, not a new island to mint.
    if declared
        for (what, labels) in (("area", area_labels), ("edge", from_labels), ("edge", to_labels)),
                label in labels
            haskey(lookup, label) || error(
                "BRM term preparation: `car` $what label $(repr(label)) is not among " *
                "the areas `nodes=` declares")
        end
    end
    seen = Set{Tuple{Int,Int}}()
    pairs = Tuple{Int,Int}[]
    for (a, b) in zip(from_labels, to_labels)
        i, j = lookup[a], lookup[b]
        i == j && error("BRM term preparation: `car` edge $(repr(a)) – $(repr(b)) is a self-loop")
        e = (min(i, j), max(i, j))
        e in seen && error(
            "BRM term preparation: `car` edge $(repr(a)) – $(repr(b)) is listed twice; " *
            "list each undirected pair once")
        push!(seen, e)
        push!(pairs, e)
    end
    degree = zeros(Int, length(nodes))
    for (i, j) in pairs
        degree[i] += 1; degree[j] += 1
    end
    structured = findall(>(0), degree)
    local_of = Dict(k => p for (p, k) in enumerate(structured))
    local_pairs = [(local_of[i], local_of[j]) for (i, j) in pairs]
    components = _brm_car_components(length(structured), local_pairs)
    # Number the structured nodes component by component, so each component is
    # one contiguous `phi` segment.
    order = reduce(vcat, components; init=Int[])
    position = zeros(Int, length(structured))
    position[order] = 1:length(order)
    struct_idx = zeros(Int, length(nodes))
    for (p, k) in enumerate(structured)
        struct_idx[k] = position[p]
    end
    comp_size = Int[length(c) for c in components]
    comp_start = cumsum(vcat(1, comp_size))[1:end-1]
    node1 = Int[struct_idx[i] for (i, _) in pairs]
    node2 = Int[struct_idx[j] for (_, j) in pairs]
    inv_scale = zeros(length(nodes))
    scaling = Float64[]
    for c in components
        members = Set(c)
        comp_pairs = [(searchsortedfirst(c, a), searchsortedfirst(c, b))
                      for (a, b) in local_pairs if a in members]
        s = _brm_car_scaling_factor(length(c), comp_pairs)
        push!(scaling, s)
        for p in c
            inv_scale[structured[p]] = 1 / s
        end
    end
    # Islands (areas without neighbours) numbered in sorted label order: a
    # scaled ICAR field gives each its own standard-normal `theta`.
    island_idx = zeros(Int, length(nodes))
    n_island = 0
    for k in eachindex(island_idx)
        struct_idx[k] == 0 && (island_idx[k] = (n_island += 1))
    end
    (; nodes, n_nodes=length(nodes), n_struct=length(structured),
       n_edges=length(pairs), n_comp=length(components), node1, node2,
       comp_start, comp_size, struct_idx, inv_scale, scaling, island_idx, n_island)
end

# The graph is a fit of its area and edge columns: an RK frozen replay builds it
# from the training columns (`_BRMFrozenReplay`), so the replay rows only find
# their areas in it.
function _brm_car_fitted_graph(names::Tuple{Vararg{Symbol}}, columns::Tuple)
    # `(area, from, to)`, plus the declared `nodes=` vector when there is one
    fit(area, from, to, nodes...) = _brm_car_graph(_brm_car_labels(area, "area"),
        _brm_car_labels(from, "edge"), _brm_car_labels(to, "edge"),
        isempty(nodes) ? nothing : _brm_car_labels(only(nodes), "node"))
    frozen = _brm_frozen_replay()
    (frozen === nothing || first(names) in frozen.resample) && return fit(columns...)
    _brm_frozen_fit(frozen, (:car_graph, first(names))) do
        fit(map((name, values) -> get(frozen.training, name, values), names, columns)...)
    end
end

# The position of `value` among sorted `levels` (an RK `car` field's node
# labels, read per row in-graph by `brm_sorted_positions`). Interpolate the
# label directly: `repr` calls `sprint`, which JAX's `prepare_data` cannot emit.
function _brm_sorted_position(levels::AbstractVector, value)
    k = searchsortedfirst(levels, value)
    k <= length(levels) && isequal(levels[k], value) || error(
        "RK backend: `car` area `$value` is not an area of the fitted graph")
    k
end
# The position of `value` among a walk's sorted fitted groups or steps
# (read per row in-graph by `brm_walk_positions`).
@_brm_source function _brm_walk_position(levels::AbstractVector, value)
    k = searchsortedfirst(levels, value)
    if k > length(levels) || !isequal(levels[k], value)
        throw(ErrorException("RK backend: value `$value` is not a fitted group or step of the walk"))
    end
    k
end
# Each group's positions in the column-major groups × steps grid
# (`g, g + P, …`). An RK program binds them as data, so the group plate of
# `brm_cdar_walk` gathers each group's innovations at its own positions and a
# cell reads only its group's. Construct each row in the comprehension:
# C++ treats a row read back from the outer vector as read-only. For `rw`,
# P = 1 even when W = 0 (one fitted step and no innovations).
@_brm_source function brm_walk_rows(P::Integer, W::Integer)
    # An empty fitted axis gives W = -1. A range alone would hide the
    # invalid dimension that allocating the row used to catch.
    if W < 0
        throw(ArgumentError("a walk needs at least one fitted step"))
    end
    [[Int(g + P * (w - 1)) for w in 1:W] for g in 1:P]
end

function _brm_car_row_idx(nodes, area_labels; prefix="BRM term preparation")
    lookup = Dict(label => k for (k, label) in enumerate(nodes))
    map(area_labels) do label
        k = get(lookup, label, nothing)
        isnothing(k) && error(
            "$prefix: `car` area $(repr(label)) is not an area of the fitted graph")
        k
    end
end

function _brm_prepare_term(term::ExprColumn{typeof(car)}, target::Symbol, context)
    area, (from, to), nodes, type, scaled = _brm_car_arguments(term)
    source, area_raw = _brm_term_data(:car, area, context)
    from_source, from_raw = _brm_term_data(:car, from, context)
    to_source, to_raw = _brm_term_data(:car, to, context)
    sources, columns = (source, from_source, to_source), (area_raw, from_raw, to_raw)
    if nodes !== nothing
        node_source, node_raw = _brm_term_data(:car, nodes, context)
        sources, columns = (sources..., node_source), (columns..., node_raw)
    end
    area_labels = _brm_car_labels(area_raw, "area")
    graph = _brm_car_fitted_graph(sources, columns)
    graph.n_struct > 0 || error(
        "BRM term preparation: `car` graph has no edges; an areal field needs neighbours")
    row_idx = _brm_car_row_idx(graph.nodes, area_labels)
    sd_prior = _brm_term_prior_expression(term, target, context, :term_sd;
                                          default=ExprColumn(Normal, 0.0, 1.0))
    mixing_spec = _brm_term_prior_spec(term, target, context, :term_mixing)
    type === :icar && !isnothing(mixing_spec) && error(
        "BRM term preparation: `$(_brm_term_prior_spelling(mixing_spec))` addresses " *
        "a BYM2 mixing share, but `car(...; type=:icar)` has none")
    mixing_prior = type === :bym2 ? something(mixing_spec,
        (; expression=ExprColumn(Beta, 0.5, 0.5))).expression : nothing
    _BRMPreparedTerm(car, source,
        (; target, type, scaled, graph..., row_idx, edge_sources=(from_source, to_source),
           sd_prior, mixing_prior),
        sources)
end

# Frozen replay: the graph and its numbering are constants of the fit; each new
# row must name a fitted area.
function _brm_replay_car(training, area_raw)
    row_idx = _brm_car_row_idx(training.state.nodes,
                               _brm_car_labels(area_raw, "area");
                               prefix="BRM term replay")
    _BRMPreparedTerm(car, training.source, merge(training.state, (; row_idx)),
                     training.dependencies)
end
function _brm_replay_term(::typeof(car), training, fresh::ExprColumn, context)
    area, _, _, _ = _brm_car_arguments(fresh)
    source, raw = _brm_term_data(:car, area, context)
    source === training.source || error("BRM term replay: `car` area column changed")
    _brm_replay_car(training, raw)
end
_brm_replay_term(::typeof(car), training, fresh::_BRMPreparedTerm, context) =
    _brm_replay_car(training, context.data[training.source])

function _brm_replay_term(training::_BRMPreparedTerm,
                          fresh::ExprColumn, context::_BRMBackendContext)
    getf(fresh) === training.callable || error(
        "BRM term replay: fitted `$(nameof(training.callable))` term changed callable")
    _brm_replay_term(training.callable, training, fresh, context)
end

function _brm_replay_term(training::_BRMPreparedTerm,
                          fresh::_BRMPreparedTerm, context::_BRMBackendContext)
    training.callable === fresh.callable || error(
        "BRM term replay: fitted term changed callable")
    training.source == fresh.source || error(
        "BRM term replay: fitted term source changed")
    _brm_replay_term(training.callable, training, fresh, context)
end

function _brm_replay_term(::typeof(s), training, fresh::ExprColumn, context)
    source, raw = _brm_term_data(:s, only(getargs(fresh)), context)
    source === training.source || error("BRM term replay: `s` source changed")
    Xnull, Zpen = _brm_apply_spline(training.state.fit, raw)
    _BRMPreparedTerm(s, source,
        merge(training.state, (; Xnull, Zpen)), training.dependencies)
end

function _brm_replay_term(::typeof(s), training, fresh::_BRMPreparedTerm, context)
    Xnull, Zpen = _brm_apply_spline(
        training.state.fit, context.data[training.source])
    _BRMPreparedTerm(s, training.source,
        merge(training.state, (; Xnull, Zpen)), training.dependencies)
end

function _brm_replay_term(::typeof(t2), training, fresh::ExprColumn, context)
    args = getargs(fresh)
    length(args) == 2 || error("BRM term replay: `t2` needs two margins")
    sx, x = _brm_term_data(:t2, args[1], context)
    sz, z = _brm_term_data(:t2, args[2], context)
    (sx, sz) == training.source || error("BRM term replay: `t2` sources changed")
    Xfixed, Zrr, Zrn, Znr = _brm_apply_t2(training.state.fit, x, z)
    state = merge(training.state, (; Xfixed, Zrr, Zrn, Znr))
    _BRMPreparedTerm(t2, training.source, state, training.dependencies)
end


function _brm_replay_term(::typeof(t2), training, fresh::_BRMPreparedTerm, context)
    sx, sz = training.source
    Xfixed, Zrr, Zrn, Znr = _brm_apply_t2(
        training.state.fit, context.data[sx], context.data[sz])
    state = merge(training.state, (; Xfixed, Zrr, Zrn, Znr))
    _BRMPreparedTerm(t2, training.source, state, training.dependencies)
end

function _brm_replay_term(::typeof(me), training, fresh::ExprColumn, context)
    args = getargs(fresh)
    length(args) == 2 || error("BRM term replay: `me` needs two arguments")
    source, raw = _brm_term_data(:me, args[1], context)
    source === training.source || error("BRM term replay: `me` source changed")
    args[2] == training.state.sd_x || error(
        "BRM term replay: `me` measurement sd changed from its fitted value")
    state = merge(training.state, (; x_obs=collect(Float64, raw)))
    _BRMPreparedTerm(me, source, state, training.dependencies)
end


function _brm_replay_term(::typeof(me), training, fresh::_BRMPreparedTerm, context)
    state = merge(training.state,
        (; x_obs=collect(Float64, context.data[training.source])))
    _BRMPreparedTerm(me, training.source, state, training.dependencies)
end

function _brm_replay_monotonic(callable, training, fresh::ExprColumn, context)
    source, raw = _brm_term_data(nameof(callable), only(getargs(fresh)), context)
    source === training.source || error("BRM term replay: monotonic source changed")
    idx = _brm_apply_levels(training.state.levels, raw)
    _BRMPreparedTerm(callable, source,
        merge(training.state, (; idx)), training.dependencies)
end
_brm_replay_term(callable::Union{typeof(mo),typeof(mo1)}, training,
                 fresh::ExprColumn, context) =
    _brm_replay_monotonic(callable, training, fresh, context)
function _brm_replay_term(callable::Union{typeof(mo),typeof(mo1)}, training,
                          fresh::_BRMPreparedTerm, context)
    idx = _brm_apply_levels(training.state.levels,
                            context.data[training.source])
    _BRMPreparedTerm(callable, training.source,
        merge(training.state, (; idx)), training.dependencies)
end

function _brm_replay_ar(callable, training, fresh::ExprColumn, context)
    source, raw = _brm_term_data(nameof(callable), only(getargs(fresh)), context)
    source === training.source || error("BRM term replay: AR source changed")
    time = _brm_ar_time(callable, source, raw; prefix="BRM term replay")
    _BRMPreparedTerm(callable, source,
        merge(training.state, (; time)), training.dependencies)
end
_brm_replay_term(callable::Union{typeof(ar),typeof(dar)}, training,
                 fresh::ExprColumn, context) =
    _brm_replay_ar(callable, training, fresh, context)
function _brm_replay_term(callable::Union{typeof(ar),typeof(dar)}, training,
                          fresh::_BRMPreparedTerm, context)
    time = _brm_ar_time(callable, training.source, context.data[training.source];
        prefix="BRM term replay")
    _BRMPreparedTerm(callable, training.source,
        merge(training.state, (; time)), training.dependencies)
end

# cdar replay: group levels and the correlation factor are frozen from the fit;
# a replay may append steps after the last fitted one (`_brm_walk_replay_steps`),
# which is how a forecast extends it.
function _brm_replay_cdar(training, step_raw, group_raw)
    all(isfinite, step_raw) || error("BRM term replay: `cdar` step axis must be finite")
    steps, _ = _brm_walk_replay_steps(training.state.steps, step_raw, :cdar)
    step_idx, group_idx = _brm_cdar_indices(step_raw, steps, group_raw,
                                            training.state.groups; prefix="BRM term replay")
    _BRMPreparedTerm(cdar, training.source,
        merge(training.state, (; steps, n_steps=length(steps), step_idx, group_idx)),
        training.dependencies)
end
function _brm_replay_term(::typeof(cdar), training, fresh::ExprColumn, context)
    args, kw = getargs(fresh), getkwargs(fresh)
    source, step_raw = _brm_term_data(:cdar, only(args), context)
    group_source, group_raw = _brm_term_data(:cdar, kw.by, context)
    (source, group_source) == training.source || error(
        "BRM term replay: `cdar` step or group source changed")
    _brm_replay_cdar(training, step_raw, group_raw)
end
function _brm_replay_term(::typeof(cdar), training, fresh::_BRMPreparedTerm, context)
    source, group_source = training.source
    _brm_replay_cdar(training, context.data[source], context.data[group_source])
end

function _brm_replay_term(::typeof(interval_censored), training,
                          fresh::ExprColumn, context)
    args, kw = getargs(fresh), getkwargs(fresh)
    source, x = _brm_term_data(:interval_censored, only(args), context)
    upper_source, upper = _brm_term_data(:interval_censored, kw.upper, context)
    (source, upper_source) == training.source || error(
        "BRM term replay: interval predictor sources changed")
    lower = Float64(get(kw, :lower, 0.0))
    lower == training.state.lower || error(
        "BRM term replay: interval predictor lower bound changed")
    plan = _brm_interval_predictor_plan(x, upper, lower)
    _BRMPreparedTerm(interval_censored, training.source,
        merge(training.state, plan), training.dependencies)
end


function _brm_replay_term(::typeof(interval_censored), training,
                          fresh::_BRMPreparedTerm, context)
    sx, su = training.source
    state = merge(training.state, _brm_interval_predictor_plan(
        context.data[sx], context.data[su], training.state.lower))
    _BRMPreparedTerm(interval_censored, training.source, state,
                     training.dependencies)
end

function _brm_replay_term(callable, training, fresh, context)
    error("BRM term replay: unsupported prepared callable `$(nameof(callable))`")
end
