# ---- Primary-event and double interval censored delays ---------------------
#
# Delays between a primary and a secondary event (infection -> symptoms,
# onset -> report) are usually recorded as two calendar windows: the primary
# event happened somewhere in [p_L, p_L + w_P], the secondary one somewhere in
# [s_L, s_L + w_S], and only pairs whose secondary event happened before the
# observation time T are in the data. The delay X has a parametric law F.
#
# Measured from the start of the primary window, the secondary event is at
# D = U + X with U ~ Uniform(0, w_P). Its law, the primary-censored delay, has
#
#     F_pc(d) = (1 / w_P) ∫_{d - w_P}^{d} F(t) dt
#             = (G(d) - G(d - w_P)) / w_P,      G(q) = ∫_0^q F(t) dt = q F(q) - E[X; X <= q]
#     S_pc(d) = 1 - F_pc(d)
#             = (H(d - w_P) - H(d)) / w_P,      H(q) = ∫_q^∞ S(t) dt = E[X; X > q] - q S(q)
#
# with closed forms of the partial expectations for a lognormal, gamma or
# Weibull delay (the primarycensored / CensoredDistributions.jl analytical
# solutions). One observation contributes the probability of its secondary
# window, conditioned on the truncation window [L, U]:
#
#     log P(D in [y, y + w_S] | L <= D <= U)
#       = log(F_pc(y + w_S) - F_pc(y)) - log(F_pc(U) - F_pc(L))
#
# (epidist's marginal model; Park et al. 2024, Charniga et al. 2024). Without a
# secondary window the observation contributes the density f_pc(y) =
# (F(y) - F(y - w_P)) / w_P instead.
#
# Accuracy: every interval probability is the difference of the two CDF values
# when the lower end sits below the median of D, and the difference of the two
# survival values otherwise, so the upper tail never subtracts two numbers close
# to one. The survival forms use complementary CDFs (`normccdf`, the upper
# regularised incomplete gamma) directly.
#
# The same mathematics is the observation law of both backends: SBBRMI emits
# the Stan functions in `sb_censored_delays.jl`, RKBRMI calls these Julia
# methods. `test/censored_delays.jl` checks them against an independent
# 256-bit quadrature of the convolution.

"""
    PrimaryCensored(dist, primary_event)

The law of `U + X`: a delay `X ~ dist` that starts at a primary event
`U ~ primary_event` known only to lie in a window. Construct it with
[`primary_censored`](@ref).
"""
struct PrimaryCensored{D<:Distributions.ContinuousUnivariateDistribution,
                       P<:Distributions.Uniform} <:
       Distributions.ContinuousUnivariateDistribution
    dist::D
    primary_event::P
end

"""
    primary_censored(dist, primary_event)

The distribution of a delay `X ~ dist` measured from the start of the time axis
when its primary event happened at an unknown time `U ~ primary_event`: the law
of `U + X`. `dist` is a `LogNormal`, `Gamma` or `Weibull`; `primary_event` is a
`Uniform(a, b)` window. Same signature and meaning as CensoredDistributions.jl's
`primary_censored` with its analytical solutions.

In a `@brm` model, `delay ~ primary_censored(LogNormal(mu, sigma), Uniform(0, w))`
observes exact secondary-event times (measured from each primary window's
start) with a primary-event window of width `w`, a number or a data column. For
secondary events known only to a window, and for truncation by the observation
time, use [`double_interval_censored`](@ref).
"""
function primary_censored(dist::Distributions.ContinuousUnivariateDistribution,
                          primary_event::Distributions.Uniform)
    _cd_check_delay(dist)
    PrimaryCensored(dist, primary_event)
end
primary_censored(dist, primary_event) = throw(ArgumentError(
    "primary_censored: the delay must be a LogNormal, Gamma or Weibull distribution " *
    "and the primary event a Uniform(a, b) window; got $(typeof(dist)) and " *
    "$(typeof(primary_event))"))

"""
    DoubleIntervalCensored(pc, lower, upper, interval)

A [`PrimaryCensored`](@ref) delay truncated to `[lower, upper]` and observed
through a secondary window of width `interval` starting at the observed value.
Construct it with [`double_interval_censored`](@ref).
"""
struct DoubleIntervalCensored{PC<:PrimaryCensored,T<:Real} <:
       Distributions.ContinuousUnivariateDistribution
    pc::PC
    lower::T
    upper::T
    interval::T   # 0: the secondary event time is observed exactly
end

"""
    double_interval_censored(dist; primary_event = Uniform(0, 1), lower = nothing,
                             upper = nothing, interval = nothing)

A delay with a censored primary event, truncation and a censored secondary
event: `X ~ dist` starts at an unknown time `U ~ primary_event`, only delays
`U + X` in `[lower, upper]` are observed (right truncation by the observation
time is `upper`), and each observation `y` is the start of its secondary-event
window `[y, y + interval]`. Its log density at `y` is

    log(F_pc(y + interval) - F_pc(y)) - log(F_pc(upper) - F_pc(lower))

with `F_pc` the CDF of [`primary_censored`](@ref)`(dist, primary_event)`. This
is epidist's marginal delay model. The keywords follow CensoredDistributions.jl's
`double_interval_censored` (primary censoring, then truncation, then the
secondary window), except that `y` is the window's start as recorded rather
than rounded down onto a grid of width `interval`; for data on that grid the
two coincide. Without `interval` the observation is an exact secondary-event
time and contributes the truncated density.

In a `@brm` model:

```julia
delay ~ double_interval_censored(LogNormal(mu, sigma);
    primary_event = Uniform(0, pwindow), upper = obs_time, interval = swindow)
```

where `delay` is the start of the secondary window measured from the start of
the primary window, and `pwindow`, `obs_time` and `swindow` are numbers or data
columns. Wrap it in `weighted(..., fweights(n))` for aggregated rows.
"""
function double_interval_censored(dist; primary_event=Distributions.Uniform(0, 1),
                                  lower=nothing, upper=nothing, interval=nothing)
    pc = primary_censored(dist, primary_event)
    lo = something(lower, -Inf)
    hi = something(upper, Inf)
    width = something(interval, 0)
    lo < hi || throw(ArgumentError(
        "double_interval_censored: `lower` must be below `upper`, got $lo and $hi"))
    width >= 0 || throw(ArgumentError(
        "double_interval_censored: `interval` must be nonnegative, got $width"))
    lo, hi, width = promote(float(lo), float(hi), float(width))
    DoubleIntervalCensored(pc, lo, hi, width)
end

# ---- the delay families ------------------------------------------------------
_cd_check_delay(::Distributions.LogNormal) = nothing
_cd_check_delay(::Distributions.Gamma) = nothing
_cd_check_delay(::Distributions.Weibull) = nothing
_cd_check_delay(dist) = throw(ArgumentError(
    "primary_censored: the delay must be a LogNormal, Gamma or Weibull " *
    "distribution (closed-form primary censoring); got $(typeof(dist))"))

# (F(q), S(q), E[X; X <= q], E[X; X > q]) of the delay at q > 0, from the
# family parameters. Kept parameter-level (not `Distributions` objects) so the
# RK law and the Stan functions share one argument order. One function for all
# four (not a lower and an upper pair): measured faster on RKBRMI, where the
# unused values are dropped after inlining (64 against 109 µs per gradient on
# epidist's 94 rows).
#
# The bodies use only functions ReactiveKernels' JAX and C++ emitters
# translate: `erfc`, `loggamma` and the two-argument `gamma_inc`. The normal
# CDF is StatsFuns' own definition `erfc(-z / √2) / 2` (0.7071067811865476 is
# Float64(1 / √2), the constant StatsFuns multiplies by), and Γ(a) for a > 1
# is `exp(loggamma(a))`.
@_brm_source function _cd_lognormal_parts(q, mu, sigma)
    z = (log(q) - mu) / sigma
    m = exp(mu + sigma^2 / 2)
    (SpecialFunctions.erfc(-z * 0.7071067811865476) / 2,
     SpecialFunctions.erfc(z * 0.7071067811865476) / 2,
     m * SpecialFunctions.erfc(-(z - sigma) * 0.7071067811865476) / 2,
     m * SpecialFunctions.erfc((z - sigma) * 0.7071067811865476) / 2)
end
@_brm_source function _cd_gamma_parts(q, shape, scale)
    x = q / scale
    p, c = SpecialFunctions.gamma_inc(shape, x)
    p1, c1 = SpecialFunctions.gamma_inc(shape + 1, x)
    (p, c, shape * scale * p1, shape * scale * c1)
end
@_brm_source function _cd_weibull_parts(q, shape, scale)
    x = (q / scale)^shape
    s = exp(-x)
    a = 1 + 1 / shape
    p1, c1 = SpecialFunctions.gamma_inc(a, x)
    m = scale * exp(SpecialFunctions.loggamma(a))
    (-expm1(-x), s, m * p1, m * c1)
end
@_brm_source _cd_mean_lognormal(mu, sigma) = exp(mu + sigma^2 / 2)
@_brm_source _cd_mean_gamma(shape, scale) = shape * scale
@_brm_source _cd_mean_weibull(shape, scale) =
    scale * exp(SpecialFunctions.loggamma(1 + 1 / shape))

# The law, stamped out once per family with its parts and mean called
# directly: ReactiveKernels traces these bodies into the RKBRMI program, and a
# call through a function-valued argument (or a `typeof`/`promote_type`
# computed in a branch) is one it cannot infer statically, which turns every
# row into a dynamically dispatched call (measured 45x slower). The generic
# names below (`_cd_cdf(parts, ...)`, `censored_delay_logpdf(parts, ...)`)
# dispatch to these by the parts function's type.
#
# The functions the daily masses (`censored_pmf`, below) call are
# `@_brm_source` definitions (`traceable_definitions.jl`): BRM's
# ReactiveKernels extension hands their source to RK's JAX and C++ emitters,
# which translate the loops and branches from it.
for (family, parts) in ((:lognormal, :_cd_lognormal_parts), (:gamma, :_cd_gamma_parts),
                        (:weibull, :_cd_weibull_parts))
    G, H = Symbol(:_cd_G_, family), Symbol(:_cd_H_, family)
    mean_ = Symbol(:_cd_mean_, family)
    cdf_, ccdf_ = Symbol(:_cd_cdf_, family), Symbol(:_cd_ccdf_, family)
    mass, density = Symbol(:_cd_mass_, family), Symbol(:_cd_density_, family)
    logpdf_ = Symbol(:_cd_logpdf_, family)
    @eval begin
        # G(q) = ∫_0^q F and H(q) = ∫_q^∞ S.
        @_brm_source function $G(q, a, b)
            q <= 0 && return zero(q * a * b)
            F, _, M, _ = $parts(q, a, b)
            q * F - M
        end
        @_brm_source function $H(q, a, b)
            q <= 0 && return $mean_(a, b) - q
            _, S, _, Mc = $parts(q, a, b)
            Mc - q * S
        end
        # Primary-censored CDF and survival at d (measured from the window start).
        @_brm_source function $cdf_(d, w, a, b)
            d <= 0 && return zero(d * w * a * b)
            isinf(d) && return one(d * w * a * b)
            ($G(d, a, b) - $G(d - w, a, b)) / w
        end
        @_brm_source function $ccdf_(d, w, a, b)
            d <= 0 && return one(d * w * a * b)
            isinf(d) && return zero(d * w * a * b)
            ($H(d - w, a, b) - $H(d, a, b)) / w
        end
        # P(l <= D <= u), l <= u, from whichever side subtracts small numbers.
        @_brm_source function $mass(l, u, w, a, b)
            lower = $cdf_(l, w, a, b)
            lower <= 0.5 && return $cdf_(u, w, a, b) - lower
            $ccdf_(l, w, a, b) - $ccdf_(u, w, a, b)
        end
        # Density of D at d: (F(d) - F(d - w)) / w, or the survival form above the median.
        function $density(d, w, a, b)
            d <= 0 && return zero(d * w * a * b)
            F, S, _, _ = $parts(d, a, b)
            if F <= 0.5
                lo = d - w <= 0 ? zero(F) : first($parts(d - w, a, b))
                return (F - lo) / w
            end
            hi = d - w <= 0 ? one(S) : $parts(d - w, a, b)[2]
            (hi - S) / w
        end
        # Log density of one observation; y, lower, upper from the window start.
        function $logpdf_(y, w, lower, upper, interval, a, b)
            hi = interval > 0 ? y + interval : y
            (lower <= y && hi <= upper) || return oftype(y * w * a * b, -Inf)
            numerator = interval > 0 ? $mass(y, hi, w, a, b) : $density(y, w, a, b)
            normaliser = lower <= 0 && isinf(upper) ? one(numerator) :
                $mass(max(lower, zero(lower)), upper, w, a, b)
            (numerator > 0 && normaliser > 0) || return oftype(numerator, -Inf)
            log(numerator) - log(normaliser)
        end
        _cd_mean(::typeof($parts), a, b) = $mean_(a, b)
        _cd_G(::typeof($parts), q, a, b) = $G(q, a, b)
        _cd_H(::typeof($parts), q, a, b) = $H(q, a, b)
        _cd_cdf(::typeof($parts), d, w, a, b) = $cdf_(d, w, a, b)
        _cd_ccdf(::typeof($parts), d, w, a, b) = $ccdf_(d, w, a, b)
        _cd_mass(::typeof($parts), l, u, w, a, b) = $mass(l, u, w, a, b)
        _cd_density(::typeof($parts), d, w, a, b) = $density(d, w, a, b)
        censored_delay_logpdf(::typeof($parts), y, w, lower, upper, interval, a, b) =
            $logpdf_(y, w, lower, upper, interval, a, b)
    end
end

@doc """
    censored_delay_logpdf(parts, y, primary_width, lower, upper, interval, a, b)

Log density of one double interval censored delay observation, shared by
RKBRMI and the Julia methods: `parts` names the delay family
(`_cd_lognormal_parts`, `_cd_gamma_parts`, `_cd_weibull_parts`) with parameters
`(a, b)`; `y`, `lower` and `upper` are measured from the primary window's start.
""" censored_delay_logpdf

_cd_parts(::Distributions.LogNormal) = _cd_lognormal_parts
_cd_parts(::Distributions.Gamma) = _cd_gamma_parts
_cd_parts(::Distributions.Weibull) = _cd_weibull_parts
_cd_params(d::Distributions.LogNormal) = Distributions.params(d)
_cd_params(d::Distributions.Gamma) = Distributions.params(d)         # (shape, scale)
_cd_params(d::Distributions.Weibull) = Distributions.params(d)       # (shape, scale)

# ---- daily masses ------------------------------------------------------------
#
# The masses of whole-day lags, P(lag <= D < lag + 1) for lags first:last,
# divided by the mass of those lags when normalising: what a renewal model
# convolves with. Each is `_cd_mass_*`, the interval probability the
# `double_interval_censored` law observes, so the two agree and keep the same
# tail accuracy. Stamped once per family, like the law above.
#
# `@_brm_source`, like the law it calls: RK's JAX and C++ emitters translate
# the loop from this source.
for family in (:lognormal, :gamma, :weibull)
    pmf, mass = Symbol(:_cd_pmf_, family), Symbol(:_cd_mass_, family)
    @eval @_brm_source function $pmf(D, w, drop_zero, normalise, a, b)
        first_lag = drop_zero ? 1 : 0
        total = normalise ? $mass(first_lag, D, w, a, b) : one(w * a * b)
        masses = fill(zero(total), D - first_lag)
        for k in 1:(D - first_lag)
            lag = first_lag + k - 1
            masses[k] = $mass(lag, lag + 1, w, a, b) / total
        end
        return masses
    end
end
_cd_pmf(::typeof(_cd_lognormal_parts), args...) = _cd_pmf_lognormal(args...)
_cd_pmf(::typeof(_cd_gamma_parts), args...) = _cd_pmf_gamma(args...)
_cd_pmf(::typeof(_cd_weibull_parts), args...) = _cd_pmf_weibull(args...)

"""
    censored_pmf(dist; D, primary_window = 1, drop_zero = false, normalise = true)

The daily probability masses of a delay `X ~ dist` whose primary event
happened at an unknown time within a window of width `primary_window`: entry
`k` is the probability that the secondary event falls on day `k - 1` counted
from the start of the primary window, `P(k - 1 <= U + X < k)` with
`U ~ Uniform(0, primary_window)`, for the lags `0, 1, …, D - 1`. `dist` is a
`LogNormal`, `Gamma` or `Weibull`, whose parameters may be sampled values.

- `D` is the truncation point: only delays below `D` count, and the masses are
  divided by their total `P(U + X < D)`, so they sum to one. A model that
  considers delays up to `delay_max` days passes `D = delay_max + 1`.
- `drop_zero = true` leaves out lag 0 and divides by the mass of lags
  `1:D-1` instead: a generation interval, which is at least one day. The
  vector then has `D - 1` entries, for lags `1:D-1`.
- `normalise = false` returns the masses without that division: the
  unconditional probabilities of the lags kept.

The masses are those of R primarycensored's
`dpcens(0:(D - 1), pdist, pwindow = primary_window, swindow = 1, D = D)` and of
[`double_interval_censored`](@ref)`(dist; primary_event = Uniform(0, primary_window),
upper = D, interval = 1)` at each lag, from the same closed forms: below the
median each mass is a difference of two CDF values and above it a difference
of two survival values, so the tail masses keep their relative accuracy. It is
differentiable in the parameters of `dist` and in `primary_window`.

```julia
pmf = censored_pmf(LogNormal(1.6, 0.4); D = 15)                  # lags 0:14
gen = censored_pmf(Gamma(2.5, 1 / 0.6); D = 15, drop_zero = true) # lags 1:14
```
"""
function censored_pmf(dist::Union{Distributions.LogNormal,Distributions.Gamma,
                                  Distributions.Weibull};
                      D, primary_window=1, drop_zero=false, normalise=true)
    D isa Integer || throw(ArgumentError(
        "censored_pmf: the truncation point `D` must be an integer number of days, got $(repr(D))"))
    D >= (drop_zero ? 2 : 1) || throw(ArgumentError(
        "censored_pmf: `D = $D` leaves no lag" * (drop_zero ? " once lag 0 is dropped; " *
        "`drop_zero = true` needs `D >= 2`" : "; it needs `D >= 1`")))
    primary_window > 0 || throw(ArgumentError(
        "censored_pmf: `primary_window` must be positive, got $primary_window"))
    _cd_pmf(_cd_parts(dist), D, float(primary_window), drop_zero, normalise,
            _cd_params(dist)...)
end
censored_pmf(dist; kwargs...) = throw(ArgumentError(
    "censored_pmf: the delay must be a LogNormal, Gamma or Weibull distribution " *
    "(the closed-form primary censoring); got $(typeof(dist))"))

_cd_shift(d::PrimaryCensored) = Distributions.minimum(d.primary_event)
_cd_width(d::PrimaryCensored) = Distributions.maximum(d.primary_event) - _cd_shift(d)

Distributions.minimum(d::PrimaryCensored) = _cd_shift(d)
Distributions.maximum(::PrimaryCensored) = Inf
Distributions.insupport(d::PrimaryCensored, x::Real) = x >= _cd_shift(d)
Distributions.cdf(d::PrimaryCensored, x::Real) =
    _cd_cdf(_cd_parts(d.dist), x - _cd_shift(d), _cd_width(d), _cd_params(d.dist)...)
Distributions.ccdf(d::PrimaryCensored, x::Real) =
    _cd_ccdf(_cd_parts(d.dist), x - _cd_shift(d), _cd_width(d), _cd_params(d.dist)...)
Distributions.logcdf(d::PrimaryCensored, x::Real) = log(Distributions.cdf(d, x))
Distributions.logccdf(d::PrimaryCensored, x::Real) = log(Distributions.ccdf(d, x))
Distributions.pdf(d::PrimaryCensored, x::Real) =
    _cd_density(_cd_parts(d.dist), x - _cd_shift(d), _cd_width(d), _cd_params(d.dist)...)
Distributions.logpdf(d::PrimaryCensored, x::Real) = log(Distributions.pdf(d, x))
Base.rand(rng::Random.AbstractRNG, d::PrimaryCensored) =
    rand(rng, d.primary_event) + rand(rng, d.dist)

Distributions.minimum(d::DoubleIntervalCensored) = max(d.lower, Distributions.minimum(d.pc))
Distributions.maximum(d::DoubleIntervalCensored) = d.upper
Distributions.insupport(d::DoubleIntervalCensored, x::Real) =
    d.lower <= x && x + d.interval <= d.upper
function Distributions.logpdf(d::DoubleIntervalCensored, x::Real)
    shift = _cd_shift(d.pc)
    censored_delay_logpdf(_cd_parts(d.pc.dist), x - shift, _cd_width(d.pc),
        d.lower - shift, d.upper - shift, d.interval, _cd_params(d.pc.dist)...)
end
Distributions.pdf(d::DoubleIntervalCensored, x::Real) = exp(Distributions.logpdf(d, x))
# A draw from the truncated primary-censored law (rejection), reported as the
# start of its secondary window on the grid of width `interval` from zero.
function Base.rand(rng::Random.AbstractRNG, d::DoubleIntervalCensored)
    for _ in 1:1_000_000
        x = rand(rng, d.pc)
        d.lower <= x <= d.upper || continue
        d.interval > 0 || return x
        start = floor(x / d.interval) * d.interval
        start + d.interval <= d.upper && start >= d.lower && return start
    end
    error("double_interval_censored: rejection sampling found no draw in " *
          "[$(d.lower), $(d.upper)] in 10^6 tries")
end

# ---- formula plan shared by both backends ------------------------------------
#
# `y ~ primary_censored(Base(a, b), Uniform(p_lo, p_hi))` and
# `y ~ double_interval_censored(Base(a, b); primary_event, lower, upper, interval)`
# plan to one record: the family id (1 LogNormal, 2 Gamma, 3 Weibull, in their
# Julia parameterizations), the base arguments and the window/bound
# expressions, each a number, a data column or (bounds only) `nothing`.
struct _BRMCensoredDelayPlan
    family::Int
    base::Any
    a::Any
    b::Any
    primary_lo::Any
    primary_hi::Any
    lower::Any
    upper::Any
    interval::Any
end

_brm_censored_delay_family_id(::Type{<:Distributions.LogNormal}) = 1
_brm_censored_delay_family_id(::Type{<:Distributions.Gamma}) = 2
_brm_censored_delay_family_id(::Type{<:Distributions.Weibull}) = 3
_brm_censored_delay_family_id(f) = nothing
_brm_is_censored_delay(f) = f === primary_censored || f === double_interval_censored

function _brm_censored_delay_plan(f, args, kwargs::NamedTuple; prefix="BRM backend lowering")
    name = f === primary_censored ? "primary_censored" : "double_interval_censored"
    if f === primary_censored
        length(args) == 2 && isempty(kwargs) || error(
            "$prefix: `primary_censored` takes a delay distribution and a primary-event " *
            "window, `primary_censored(LogNormal(mu, sigma), Uniform(0, w))`")
        base, primary = args
        lower = upper = interval = nothing
    else
        length(args) == 1 || error(
            "$prefix: `double_interval_censored` takes one delay distribution and " *
            "keywords: `double_interval_censored(LogNormal(mu, sigma); " *
            "primary_event = Uniform(0, w), upper = obs_time, interval = 1)`")
        unknown = setdiff(collect(keys(kwargs)), [:primary_event, :lower, :upper, :interval])
        isempty(unknown) || error(
            "$prefix: `double_interval_censored` accepts the keywords `primary_event`, " *
            "`lower`, `upper` and `interval`; got $unknown")
        base = only(args)
        primary = get(kwargs, :primary_event, nothing)
        lower = _brm_normalize_response_bound(get(kwargs, :lower, nothing))
        upper = _brm_normalize_response_bound(get(kwargs, :upper, nothing))
        interval = _brm_normalize_response_bound(get(kwargs, :interval, nothing))
    end
    base_call = _as_expr_column(base)
    family = isnothing(base_call) ? nothing : _brm_censored_delay_family_id(getf(base_call))
    isnothing(family) && error(
        "$prefix: `$name` needs a `LogNormal`, `Gamma` or `Weibull` delay as its " *
        "first argument (the closed-form primary censoring); got " *
        "$(isnothing(base_call) ? typeof(base) : getf(base_call))")
    isempty(getkwargs(base_call)) && length(getargs(base_call)) == 2 || error(
        "$prefix: `$name` needs the delay's two positional parameters, " *
        "e.g. `LogNormal(mu, sigma)`, `Gamma(shape, scale)`, `Weibull(shape, scale)`")
    a, b = getargs(base_call)
    primary_lo, primary_hi = if isnothing(primary)
        (0.0, 1.0)
    else
        window = _as_expr_column(primary)
        !isnothing(window) && getf(window) <: Distributions.Uniform &&
            length(getargs(window)) == 2 && isempty(getkwargs(window)) || error(
            "$prefix: `$name` needs the primary event as a `Uniform(a, b)` window " *
            "(numbers or data columns); got $(isnothing(window) ? typeof(primary) : getf(window))")
        Tuple(getargs(window))
    end
    _BRMCensoredDelayPlan(family, base_call, a, b, primary_lo, primary_hi,
                          lower, upper, interval)
end

# Row checks on the observed values: each window lies inside the truncation
# bounds and the primary window has positive width. `values(x)` materializes a
# plan field (number, data column or `nothing`) to a number or a vector.
function _brm_censored_delay_check(plan::_BRMCensoredDelayPlan, target, y::AbstractVector,
                                   values; prefix="BRM backend lowering")
    at(x, i) = x isa AbstractVector ? x[i] : x
    lo, hi = values(plan.primary_lo), values(plan.primary_hi)
    lower = isnothing(plan.lower) ? -Inf : values(plan.lower)
    upper = isnothing(plan.upper) ? Inf : values(plan.upper)
    interval = isnothing(plan.interval) ? 0.0 : values(plan.interval)
    for x in (lo, hi, lower, upper, interval)
        x isa Real || x isa AbstractVector{<:Real} || error(
            "$prefix: censored-delay windows and bounds of `$target` must be numbers " *
            "or numeric data columns")
        x isa AbstractVector && length(x) != length(y) && error(
            "$prefix: a censored-delay window or bound of `$target` has $(length(x)) " *
            "rows; expected $(length(y))")
    end
    for i in eachindex(y)
        at(hi, i) > at(lo, i) || error(
            "$prefix: `$target` row $i: the primary-event window must have positive width")
        at(interval, i) >= 0 || error(
            "$prefix: `$target` row $i: the secondary window `interval` must be nonnegative")
        at(lower, i) <= y[i] && y[i] + at(interval, i) <= at(upper, i) || error(
            "$prefix: `$target` row $i: the observation window " *
            "[$(y[i]), $(y[i] + at(interval, i))] lies outside the truncation bounds " *
            "[$(at(lower, i)), $(at(upper, i))]")
    end
    nothing
end

# The authored censored-delay family as the backend family call
# `brm_censored_delay(fam, p_lo, p_hi, lower, upper, interval, a, b)`, through
# a `weighted(...)` wrapper. SBBRMI emits it as the Stan family of that name
# (`sb_censored_delays.jl`); RKBRMI observes it through the `LogDensity` law
# its `_rk_observation_source!` provider defines.
function _brm_canonical_censored_delay(x)
    x isa ExprColumn || return x
    f = getf(x)
    if f === weighted
        args = getargs(x)
        isempty(args) && return x
        inner = _brm_canonical_censored_delay(first(args))
        inner === first(args) && return x
        return ExprColumn(weighted, inner, args[2:end]...; getkwargs(x)...)
    end
    _brm_is_censored_delay(f) || return x
    plan = _brm_censored_delay_plan(f, getargs(x), getkwargs(x); prefix="BRM preparation")
    ExprColumn(brm_censored_delay, plan.family, plan.primary_lo, plan.primary_hi,
        something(plan.lower, -Inf), something(plan.upper, Inf),
        something(plan.interval, 0.0), plan.a, plan.b)
end

# The censored-delay plan under an optional `weighted(...)`, or `nothing`.
function _brm_censored_delay_observation_plan(x; prefix="BRM preparation")
    x isa ExprColumn || return nothing
    getf(x) === weighted && !isempty(getargs(x)) &&
        return _brm_censored_delay_observation_plan(first(getargs(x)); prefix)
    _brm_is_censored_delay(getf(x)) || return nothing
    _brm_censored_delay_plan(getf(x), getargs(x), getkwargs(x); prefix)
end

# `censored_pmf(Base(a, b); D, primary_window, drop_zero, normalise)` in a
# `@brm` assignment, as the arguments of SBBRMI's Stan function
# `brm_censored_pmf(fam, a, b, n, first_lag, w, normalise)` (the `n` masses of
# lags `first_lag:first_lag + n - 1`). RKBRMI runs the assignment as Julia.
function _brm_censored_pmf_plan(x; prefix="BRM backend lowering")
    args, kwargs = getargs(x), getkwargs(x)
    length(args) == 1 || error(
        "$prefix: `censored_pmf` takes one delay distribution and keywords: " *
        "`censored_pmf(LogNormal(mu, sigma); D = delay_max + 1)`")
    base = _as_expr_column(only(args))
    family = isnothing(base) ? nothing : _brm_censored_delay_family_id(getf(base))
    isnothing(family) && error(
        "$prefix: `censored_pmf` needs a `LogNormal`, `Gamma` or `Weibull` delay as its " *
        "argument (the closed-form primary censoring); got " *
        "$(isnothing(base) ? typeof(only(args)) : getf(base))")
    isempty(getkwargs(base)) && length(getargs(base)) == 2 || error(
        "$prefix: `censored_pmf` needs the delay's two positional parameters, " *
        "e.g. `LogNormal(mu, sigma)`, `Gamma(shape, scale)`, `Weibull(shape, scale)`")
    unknown = setdiff(collect(keys(kwargs)), [:D, :primary_window, :drop_zero, :normalise])
    isempty(unknown) || error(
        "$prefix: `censored_pmf` accepts the keywords `D`, `primary_window`, `drop_zero` " *
        "and `normalise`; got $unknown")
    haskey(kwargs, :D) || error(
        "$prefix: `censored_pmf` needs the truncation point `D` (the masses are those " *
        "of lags `0:D-1`), e.g. `D = delay_max + 1`")
    drop_zero = get(kwargs, :drop_zero, false)
    normalise = get(kwargs, :normalise, true)
    drop_zero isa Bool && normalise isa Bool || error(
        "$prefix: `censored_pmf`'s `drop_zero` and `normalise` choose the program's " *
        "shape, so they are written as `true` or `false`")
    D = kwargs.D
    D isa Real && !(D isa Integer) && error(
        "$prefix: `censored_pmf`'s truncation point `D` must be an integer number of " *
        "days, got $D")
    D isa Integer && D < (drop_zero ? 2 : 1) && error(
        "$prefix: `censored_pmf(…; D = $D)` leaves no lag" *
        (drop_zero ? " once lag 0 is dropped" : ""))
    a, b = getargs(base)
    (; family, a, b, D, primary_window=get(kwargs, :primary_window, 1.0),
       first_lag=Int(drop_zero), normalise)
end

# The RKBRMI observation law: the Julia closed forms, selected by family id.
function _brm_censored_delay_logpdf(y, fam, p_lo, p_hi, lower, upper, interval, a, b)
    w, d, lo, hi = p_hi - p_lo, y - p_lo, lower - p_lo, upper - p_lo
    fam == 1 && return _cd_logpdf_lognormal(d, w, lo, hi, interval, a, b)
    fam == 2 && return _cd_logpdf_gamma(d, w, lo, hi, interval, a, b)
    _cd_logpdf_weibull(d, w, lo, hi, interval, a, b)
end
