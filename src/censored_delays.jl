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
# Accuracy: every interval probability is computed in log space — from the
# lower-tail integral log G(q) below the median and the upper-tail integral
# log H(q) above it — with cancellation-free asymptotic/series/continued-
# fraction tail forms so deep left and right tails never underflow Float64
# before normalisation. The daily masses (`censored_pmf`) normalise in log
# space (shifted softmax over the lag log-masses), so conditioning on a window
# deep in a tail stays finite, sums to one and keeps accurate gradients.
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

In a `@brm` model,
`delay .~ primary_censored.(LogNormal.(mu, sigma), Uniform.(0, w))` observes
exact secondary-event times (measured from each primary window's start) with a
primary-event window of width `w`, a number or a data column (keep `Uniform(0, w)`
undotted when `w` is a scalar shared across rows, and `LogNormal(mu, sigma)`
undotted when `mu` and `sigma` are scalars). For secondary events known only to
a window, and for truncation by the observation time, use
[`double_interval_censored`](@ref).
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

const _BRM_DOUBLE_INTERVAL_CENSORED_SLOTS = (:primary_event, :lower, :upper, :interval)

function _double_interval_censored(dist, primary_event, lower, upper, interval)
    pc = primary_censored(dist,
        isnothing(primary_event) ? Distributions.Uniform(0, 1) : primary_event)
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

"""
    double_interval_censored(dist; primary_event = Uniform(0, 1), lower = nothing,
                             upper = nothing, interval = nothing)
    double_interval_censored(dist, primary_event[, lower[, upper[, interval]]]; ...)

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

Positional methods match the keyword order `(dist, primary_event, lower, upper,
interval)` so row-varying windows and bounds broadcast in Julia, with `nothing`
for omitted slots (`primary_event = nothing` defaults to `Uniform(0, 1)`) and
trailing scalar arguments kept as keywords:

```julia
delay .~ double_interval_censored.(LogNormal.(mu, sigma),
    Uniform.(0, pwindow), nothing, obs_time, swindow)
delay .~ double_interval_censored.(LogNormal.(mu, sigma),
    Uniform.(0, pwindow), nothing, obs_time; interval = 1.0)
```

where `delay` is the start of the secondary window measured from the start of
the primary window, and `pwindow`, `obs_time` and `swindow` are numbers or data
columns. Wrap it in `weighted.(..., fweights(n))` for aggregated rows.
"""
double_interval_censored(dist; primary_event=nothing, lower=nothing,
                         upper=nothing, interval=nothing) =
    _double_interval_censored(dist, primary_event, lower, upper, interval)
double_interval_censored(dist, primary_event; lower=nothing,
                         upper=nothing, interval=nothing) =
    _double_interval_censored(dist, primary_event, lower, upper, interval)
double_interval_censored(dist, primary_event, lower;
                         upper=nothing, interval=nothing) =
    _double_interval_censored(dist, primary_event, lower, upper, interval)
double_interval_censored(dist, primary_event, lower, upper; interval=nothing) =
    _double_interval_censored(dist, primary_event, lower, upper, interval)
double_interval_censored(dist, primary_event, lower, upper, interval) =
    _double_interval_censored(dist, primary_event, lower, upper, interval)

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

# ---- log-space tail-safe partial integrals -----------------------------------
#
# Deep in either tail, G(q) = ∫_0^q F(t) dt and H(q) = ∫_q^∞ S(t) dt underflow
# Float64 well before the log-probability does (e.g. Gamma(200, 20) at D = 15,
# where P(D < 15) ≈ 10^-339). Evaluating log G(q) and log H(q) directly with
# cancellation-free tail forms keeps `censored_pmf` and
# `double_interval_censored` finite and differentiable across the full
# parameter space.
#
# All helpers below are `@_brm_source` and use only primitives translated by
# ReactiveKernels' JAX and C++ emitters (`exp`, `log`, `log1p`, `expm1`, `erf`,
# `erfc`, `loggamma`, `gamma_inc`, `LogExpFunctions.log1mexp`,
# `LogExpFunctions.logaddexp`, `isinf`, fixed-bound `for` loops without
# `break`).

# A sampled scale/shape can overflow or underflow after its unconstraining
# transform. These are failed numerical evaluations, not special-function
# arguments: let the density become non-finite so inference can reject it.
@_brm_source _cd_valid_lognormal(a, b) = isfinite(a) && isfinite(b) && b > 0.0
@_brm_source _cd_valid_gamma(a, b) = _cd_valid_lognormal(a, b) && a > 0.0
@_brm_source _cd_valid_weibull(a, b) = _cd_valid_gamma(a, b) && isfinite(inv(a))

# A log probability cannot be positive. Cancellation in a difference of
# partial integrals can violate that bound even at valid parameters. Propagate
# the lost precision as NaN rather than clamp the probability or throw from
# log1mexp; valid values and their derivatives pass through unchanged.
@_brm_source _cd_logprob(x) = x > 0.0 ? zero(x) + NaN : x

# log(exp(a) - exp(b)) for a >= b, returning -Inf when a <= b.
@_brm_source function _cd_logsubexp(a, b)
    if isinf(b) && b < 0.0
        return a
    elseif a <= b
        return zero(a + b) - Inf
    end
    return a + LogExpFunctions.log1mexp(b - a)
end

# Tail of Laplace's continued fraction for erfcx(x) at x >= 4:
# erfcx(x) = (1 / √π) / (x + 0.5 / (x + C_2(x))),
# -erfcx'(x) = (1 / √π) / (x * (x + C_2(x)) + 0.5) (strictly positive, zero
# cancellation).
@_brm_source function _cd_erfcx_c2(x)
    r = zero(x)
    for j in 0:30
        k = 32 - j
        r = (0.5 * k) / (x + r)
    end
    return r
end

# Scaled complementary error function erfcx(x) = exp(x^2) * erfc(x) for x >= 0,
# written from `erfc` and arithmetic alone so RK's C++ emitter translates it.
@_brm_source function _cd_erfcx(x)
    if x < 4.0
        return exp(x * x) * SpecialFunctions.erfc(x)
    elseif x < 10.0
        r = _cd_erfcx_c2(x)
        return 0.5641895835477563 / (x + 0.5 / (x + r))
    end
    r = inv(x)
    w = 0.5 * r * r
    s = 1.0 + w * (-1.0 + w * (3.0 + w * (-15.0 + w * (105.0 + w * (-945.0 +
        w * (10395.0 + w * (-135135.0 + w * (2027025.0 +
        w * (-34459425.0 + w * 654729075.0)))))))))
    return 0.5641895835477563 * r * s
end

# -d/dt erfcx(t) = 2/√π - 2 t erfcx(t) > 0 for t >= 0.
@_brm_source function _cd_neg_erfcx_deriv(t)
    if t < 4.0
        return 1.1283791670955126 - 2.0 * t * exp(t * t) * SpecialFunctions.erfc(t)
    end
    r = _cd_erfcx_c2(t)
    return 0.5641895835477563 / (t * (t + r) + 0.5)
end

# log(erfcx(a) - erfcx(a + delta)) for a >= 0, delta > 0 without cancellation:
# factored asymptotic difference for a >= 10, 3-point Gauss-Legendre on
# -erfcx'(t) for narrow delta < 0.05, direct difference otherwise.
@_brm_source function _cd_log_erfcx_diff(a, delta)
    b = a + delta
    if a >= 10.0
        ra = inv(a)
        rb = inv(b)
        ra2 = ra * ra
        rb2 = rb * rb
        rsum = ra + rb
        d = one(ra)
        rb_odd = rb
        coeff = one(ra)
        s = one(ra)
        for k in 1:11
            d = ra2 * d + rb_odd * rsum
            rb_odd = rb_odd * rb2
            coeff = -coeff * (2 * k - 1) * 0.5
            s = s + coeff * d
        end
        return log(delta) - log(a) - log(b) - 0.5723649429247001 + log(s)
    elseif delta < 0.05
        m = a + 0.5 * delta
        h = 0.3872983346207417 * delta
        acc = zero(m)
        for i in -1:1
            wt = i == 0 ? 8.0 : 5.0
            acc = acc + wt * _cd_neg_erfcx_deriv(m + i * h)
        end
        return log(delta) + log(acc / 18.0)
    end
    return log(_cd_erfcx(a) - _cd_erfcx(b))
end

# log Φ(z) without underflow in the left tail.
@_brm_source function _cd_log_normcdf(z)
    if z >= 0.0
        return log1p(-0.5 * SpecialFunctions.erfc(z * 0.7071067811865476))
    end
    return -0.5 * z * z - 0.6931471805599453 + log(_cd_erfcx(-z * 0.7071067811865476))
end

# LogNormal: q * Φ(z) - exp(μ + σ²/2) * Φ(z - σ), using q * φ(z) = exp(μ + σ²/2) * φ(z - σ)
# to factor exp(-z²/2) out in both tails so exp(μ + σ²/2) never overflows.
@_brm_source function _cd_log_G_lognormal(q, mu, sigma)
    _cd_valid_lognormal(mu, sigma) || return zero(q * mu * sigma) + NaN
    q <= 0.0 && return zero(q * mu * sigma) - Inf
    logq = log(q)
    z = (logq - mu) / sigma
    if z <= 0.0
        return logq - 0.5 * z * z - 0.6931471805599453 +
               _cd_log_erfcx_diff(-z * 0.7071067811865476, sigma * 0.7071067811865476)
    elseif z <= sigma
        u = z * 0.7071067811865476
        v = (sigma - z) * 0.7071067811865476
        if sigma < 1.0
            d2 = v * v - u * u
            val = 0.5 * (SpecialFunctions.erf(u) + exp(d2) * SpecialFunctions.erf(v) - expm1(d2))
            return logq + log(val)
        end
        val = 1.0 - 0.5 * SpecialFunctions.erfc(u) - 0.5 * exp(-u * u) * _cd_erfcx(v)
        return logq + log(val)
    end
    log_qF = logq + log1p(-0.5 * SpecialFunctions.erfc(z * 0.7071067811865476))
    log_M = mu + 0.5 * sigma * sigma + log1p(-0.5 * SpecialFunctions.erfc((z - sigma) * 0.7071067811865476))
    return _cd_logsubexp(log_qF, log_M)
end

@_brm_source function _cd_log_H_lognormal(q, mu, sigma)
    _cd_valid_lognormal(mu, sigma) || return zero(q * mu * sigma) + NaN
    log_mean = mu + 0.5 * sigma * sigma
    if q <= 0.0
        return q == 0.0 ? log_mean : LogExpFunctions.logaddexp(log_mean, log(-q))
    end
    logq = log(q)
    z = (logq - mu) / sigma
    if z >= sigma
        return logq - 0.5 * z * z - 0.6931471805599453 +
               _cd_log_erfcx_diff((z - sigma) * 0.7071067811865476, sigma * 0.7071067811865476)
    end
    log_Mc = log_mean + log1p(-0.5 * SpecialFunctions.erfc((sigma - z) * 0.7071067811865476))
    log_qS = logq + _cd_log_normcdf(-z)
    return _cd_logsubexp(log_Mc, log_qS)
end

# Stay on the G side until z > sigma - 3 when sigma is large so log_H never
# subtracts two numbers dominated by exp(mu + sigma^2/2).
@_brm_source _cd_above_median_lognormal(d, mu, sigma) =
    d > 0.0 && (log(d) - mu) / sigma > max(0.0, sigma - 3.0)

# Gamma lower tail: G(q) = b * z^(a+1) * e^(-z) / Γ(a+2) * Σ_{n>=0} (n+1) z^n / (a+2)_n,
# strictly positive with zero cancellation.
@_brm_source function _cd_gamma_log_G_series(q, a, b)
    z = q / b
    term = one(z)
    total = term
    for n in 1:512
        term = term * ((n + 1.0) / n) * (z / (a + 1.0 + n))
        total = total + term
    end
    return log(b) + (a + 1.0) * log(z) - z - SpecialFunctions.loggamma(a + 2.0) + log(total)
end

# Gamma upper tail via Legendre's continued fraction for Q(a, z) and Q(a+1, z):
# H(q) / b = z^a * e^(-z) / Γ(a) * (1 + C_1) / (z - a + 1 + C_1), C_1 = (a - 1) h_2.
@_brm_source function _cd_gamma_log_H_cf(q, a, b)
    z = q / b
    f = z + 3.0 - a
    cc = 1e300 * one(z)
    dd = inv(f)
    h2 = dd
    for k in 2:256
        num = k * (a - k)
        f = f + 2.0
        dd = f + num * dd
        dd = abs(dd) < 1e-300 ? 1e-300 * one(dd) : dd
        cc = f + num / cc
        cc = abs(cc) < 1e-300 ? 1e-300 * one(cc) : cc
        dd = inv(dd)
        h2 = h2 * (dd * cc)
    end
    c1 = (a - 1.0) * h2
    return log(b) + a * log(z) - z - SpecialFunctions.loggamma(a) +
           log((1.0 + c1) / (z - a + 1.0 + c1))
end

@_brm_source function _cd_log_G_gamma(q, a, b)
    _cd_valid_gamma(a, b) || return zero(q * a * b) + NaN
    q <= 0.0 && return zero(q * a * b) - Inf
    z = q / b
    p, _ = SpecialFunctions.gamma_inc(a, z)
    if p < 1e-20 && z < a + 1.0
        return _cd_gamma_log_G_series(q, a, b)
    end
    # P(a+1,z) = P(a,z) - z^a exp(-z)/Γ(a+1) (DLMF 8.8.5).
    # Combine the recurrence before evaluating the partial integral, avoiding
    # a second incomplete-gamma evaluation and its shape derivative.
    t = b * exp(a * log(z) - z - SpecialFunctions.loggamma(a))
    g = (q - a * b) * p + t
    # The recurrence subtracts in the lower tail. Use the existing positive
    # series when that subtraction would lose more than four decimal digits.
    if (g <= 0.0 || g < 1e-4 * t) && z < a + 1.0
        return _cd_gamma_log_G_series(q, a, b)
    end
    return log(g)
end

@_brm_source function _cd_log_H_gamma(q, a, b)
    _cd_valid_gamma(a, b) || return zero(q * a * b) + NaN
    if q <= 0.0
        return log(a * b - q)
    end
    z = q / b
    _, c = SpecialFunctions.gamma_inc(a, z)
    if c < 1e-20 && z > a + 1.0
        return _cd_gamma_log_H_cf(q, a, b)
    end
    # Q(a+1,z) = Q(a,z) + z^a exp(-z)/Γ(a+1) (DLMF 8.8.6).
    t = b * exp(a * log(z) - z - SpecialFunctions.loggamma(a))
    h = (a * b - q) * c + t
    if (h <= 0.0 || h < 1e-4 * t) && z > a + 1.0
        return _cd_gamma_log_H_cf(q, a, b)
    end
    return log(h)
end

# Mean a*b sits just above the Gamma median (P(a, a) ∈ (0.5, 1)), avoiding an
# extra gamma_inc call per evaluation while keeping both tails well conditioned.
@_brm_source _cd_above_median_gamma(d, a, b) = d > a * b

# log Γ(alpha, x) = alpha*log(x) - x + log(h(alpha, x)) via Legendre's continued
# fraction for x > alpha + 1.
@_brm_source function _cd_gamma_upper_cf_log(alpha, x)
    f = x + 1.0 - alpha
    cc = 1e300 * one(x)
    dd = inv(f)
    h = dd
    for k in 1:256
        num = k * (alpha - k)
        f = f + 2.0
        dd = f + num * dd
        dd = abs(dd) < 1e-300 ? 1e-300 * one(dd) : dd
        cc = f + num / cc
        cc = abs(cc) < 1e-300 ? 1e-300 * one(cc) : cc
        dd = inv(dd)
        h = h * (dd * cc)
    end
    return alpha * log(x) - x + log(h)
end

# Weibull lower tail: for x = (q/b)^a <= 1, integrating 1 - exp(-(t/b)^a)
# term-by-term gives log G(q) = log(q) + log(x) - log(a+1) + log(1 + Σ (-x)^n/((n+1)!) * (a+1)/((n+1)a+1)),
# exact to < 2e-20 with zero cancellation for any shape a > 0.
@_brm_source function _cd_log_G_weibull(q, a, b)
    _cd_valid_weibull(a, b) || return zero(q * a * b) + NaN
    q <= 0.0 && return zero(q * a * b) - Inf
    logq = log(q)
    logb = log(b)
    logx = a * (logq - logb)
    if logx <= 0.0
        x = exp(logx)
        s = one(x)
        p = one(x)
        for n in 1:19
            p = -p * x / (n + 1.0)
            s = s + p * (a + 1.0) / ((n + 1.0) * a + 1.0)
        end
        return logq + logx - log(a + 1.0) + log(s)
    end
    log_mean = logb + SpecialFunctions.loggamma(1.0 + inv(a))
    if logx >= 700.0
        return _cd_logsubexp(logq, log_mean)
    end
    x = exp(logx)
    log_qF = x > 40.0 ? logq : logq + log(-expm1(-x))
    p1, _ = SpecialFunctions.gamma_inc(1.0 + inv(a), x)
    log_M = log_mean + log(p1)
    return _cd_logsubexp(log_qF, log_M)
end

# Weibull upper tail: H(q) = ∫_q^∞ exp(-(t/b)^a) dt = (b/a) Γ(1/a, x) = b Γ(1 + 1/a) Q(1/a, x),
# a single strictly-positive term with no subtraction.
@_brm_source function _cd_log_H_weibull(q, a, b)
    _cd_valid_weibull(a, b) || return zero(q * a * b) + NaN
    alpha = inv(a)
    logb = log(b)
    log_mean = logb + SpecialFunctions.loggamma(1.0 + alpha)
    if q <= 0.0
        return q == 0.0 ? log_mean : LogExpFunctions.logaddexp(log_mean, log(-q))
    end
    logq = log(q)
    logx = a * (logq - logb)
    if logx >= 700.0
        return zero(logx) - Inf
    end
    x = exp(logx)
    _, q_inc = SpecialFunctions.gamma_inc(alpha, x)
    if x > alpha + 1.0 && q_inc < 1e-20
        return logb - log(a) + _cd_gamma_upper_cf_log(alpha, x)
    end
    return log_mean + log(q_inc)
end

# Median of Weibull(a, b) is b * (log 2)^(1/a); log(log 2) = -0.36651292058166435.
@_brm_source _cd_above_median_weibull(d, a, b) =
    d > 0.0 && a * (log(d) - log(b)) > -0.36651292058166435

# The law, stamped out once per family with its parts and mean called
# directly: ReactiveKernels traces these bodies into the RKBRMI program, and a
# call through a function-valued argument (or a `typeof`/`promote_type`
# computed in a branch) is one it cannot infer statically, which turns every
# row into a dynamically dispatched call (measured 45x slower). The generic
# names below (`_cd_cdf(parts, ...)`, `censored_delay_logpdf(parts, ...)`)
# dispatch to these by the parts function's type.
#
# The law's functions, which the observation law (`_brm_censored_delay_logpdf`)
# and the daily masses (`censored_pmf`, below) call, are
# `@_brm_source` definitions (`traceable_definitions.jl`): BRM's
# ReactiveKernels extension hands their source to RK's JAX and C++ emitters,
# which translate the loops and branches from it.
for (family, parts) in ((:lognormal, :_cd_lognormal_parts), (:gamma, :_cd_gamma_parts),
                        (:weibull, :_cd_weibull_parts))
    valid = Symbol(:_cd_valid_, family)
    G, H = Symbol(:_cd_G_, family), Symbol(:_cd_H_, family)
    logG, logH = Symbol(:_cd_log_G_, family), Symbol(:_cd_log_H_, family)
    above = Symbol(:_cd_above_median_, family)
    mean_ = Symbol(:_cd_mean_, family)
    cdf_, ccdf_ = Symbol(:_cd_cdf_, family), Symbol(:_cd_ccdf_, family)
    logcdf_, logccdf_ = Symbol(:_cd_logcdf_, family), Symbol(:_cd_logccdf_, family)
    logmass = Symbol(:_cd_logmass_, family)
    density = Symbol(:_cd_density_, family)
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
        # Log primary-censored CDF, survival and interval probability, staying
        # finite even when linear probabilities underflow Float64.
        @_brm_source function $logcdf_(d, w, a, b)
            d <= 0.0 && return zero(d * w * a * b) - Inf
            isinf(d) && return zero(d * w * a * b)
            if d >= w && $above(d, a, b)
                logS = _cd_logprob(_cd_logsubexp($logH(d - w, a, b), $logH(d, a, b)) - log(w))
                return LogExpFunctions.log1mexp(logS)
            end
            return _cd_logprob(_cd_logsubexp($logG(d, a, b), $logG(d - w, a, b)) - log(w))
        end
        @_brm_source function $logccdf_(d, w, a, b)
            d <= 0.0 && return zero(d * w * a * b)
            isinf(d) && return zero(d * w * a * b) - Inf
            if d >= w && $above(d, a, b)
                return _cd_logprob(_cd_logsubexp($logH(d - w, a, b), $logH(d, a, b)) - log(w))
            end
            logF = _cd_logprob(_cd_logsubexp($logG(d, a, b), $logG(d - w, a, b)) - log(w))
            return LogExpFunctions.log1mexp(logF)
        end
        @_brm_source function $logmass(l, u, w, a, b)
            if u <= 0.0 || u <= l
                return zero(l * u * w * a * b) - Inf
            end
            lo = max(l, zero(l))
            if lo <= 0.0
                return isinf(u) ? zero(l * u * w * a * b) : $logcdf_(u, w, a, b)
            elseif isinf(u)
                return $logccdf_(lo, w, a, b)
            elseif lo >= w && $above(lo, a, b)
                return _cd_logsubexp($logccdf_(lo, w, a, b), $logccdf_(u, w, a, b))
            end
            return _cd_logsubexp($logcdf_(u, w, a, b), $logcdf_(lo, w, a, b))
        end
        # Density of D at d: (F(d) - F(d - w)) / w, or the survival form above the median.
        @_brm_source function $density(d, w, a, b)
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
        @_brm_source function $logpdf_(y, w, lower, upper, interval, a, b)
            $valid(a, b) || return zero(y * w * a * b) - Inf
            hi = interval > 0 ? y + interval : y
            (lower <= y && hi <= upper) || return oftype(y * w * a * b, -Inf)
            log_num = interval > 0 ? $logmass(1.0 * y, 1.0 * hi, w, a, b) :
                begin
                    dens = $density(y, w, a, b)
                    dens > 0 ? log(dens) : oftype(dens, -Inf)
                end
            log_norm = lower <= 0 && isinf(upper) ? zero(log_num) :
                $logmass(1.0 * max(lower, zero(lower)), 1.0 * upper, w, a, b)
            (isfinite(log_num) && isfinite(log_norm)) || return oftype(log_num, -Inf)
            log_num - log_norm
        end
        _cd_cdf(::typeof($parts), d, w, a, b) = $cdf_(d, w, a, b)
        _cd_ccdf(::typeof($parts), d, w, a, b) = $ccdf_(d, w, a, b)
        _cd_logcdf(::typeof($parts), d, w, a, b) = $logcdf_(1.0 * d, w, a, b)
        _cd_logccdf(::typeof($parts), d, w, a, b) = $logccdf_(1.0 * d, w, a, b)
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
# The masses of whole-day lags, P(lag <= D + shift < lag + 1) for lags
# first:last, normalised in log space (shifted softmax over the lag log-masses)
# when normalising: what a renewal model convolves with. A whole-day `shift`
# reads the unshifted law at `lag - shift`; the law has no mass below 0, so
# lags below `shift` get log-mass `-Inf` (zero probability). Evaluating the log
# CDF and log survival once per lag boundary `d = (first_lag - shift):(D - shift)`
# keeps the same closed forms as `double_interval_censored`, avoids redundant
# boundary evaluations and keeps the emitted JAX/C++ graphs compact. Stamped
# once per family, like the law above.
#
# `@_brm_source`, like the law it calls: RK's JAX and C++ emitters translate
# the loops from this source.
# An integer primary window places both endpoints on the lag grid, so its
# integrals can be reused. A real-valued width must keep both evaluations:
# even at w == 1.0, d-w has a width derivative and d-1 does not.
@_brm_source _cd_pmf_grid_step(w, n) = 0
@_brm_source _cd_pmf_grid_step(w::Integer, n) = w <= n ? Int(w) : 0

for family in (:lognormal, :gamma, :weibull)
    pmf = Symbol(:_cd_pmf_, family)
    valid = Symbol(:_cd_valid_, family)
    logG, logH = Symbol(:_cd_log_G_, family), Symbol(:_cd_log_H_, family)
    above = Symbol(:_cd_above_median_, family)
    @eval @_brm_source function $pmf(D, w, drop_zero, normalise, shift, a, b)
        first_lag = drop_zero ? 1 : 0
        n = D - first_lag
        proto = zero(w * a * b)
        $valid(a, b) || return fill(proto + NaN, n)
        logw = log(w)
        logF = fill(proto, n + 1)
        logS = fill(proto, n + 1)
        upper = fill(false, n + 1)
        step = _cd_pmf_grid_step(w, n)
        logI = fill(proto, n + 1)
        for j in 1:(n + 1)
            d = 1.0 * (first_lag + j - 1 - shift)
            if d <= 0.0
                logF[j] = proto - Inf
                logS[j] = proto
                upper[j] = false
                if step > 0
                    logI[j] = proto - Inf
                end
            elseif d >= w && $above(d, a, b)
                hi = $logH(d, a, b)
                lo = step > 0 && j > step && upper[j - step] ?
                    logI[j - step] : $logH(d - w, a, b)
                ls = _cd_logprob(_cd_logsubexp(lo, hi) - logw)
                logS[j] = ls
                logF[j] = LogExpFunctions.log1mexp(ls)
                upper[j] = true
                if step > 0
                    logI[j] = hi
                end
            else
                hi = $logG(d, a, b)
                lo = step > 0 && j > step && !upper[j - step] ?
                    logI[j - step] : $logG(d - w, a, b)
                lf = _cd_logprob(_cd_logsubexp(hi, lo) - logw)
                logF[j] = lf
                logS[j] = LogExpFunctions.log1mexp(lf)
                upper[j] = false
                if step > 0
                    logI[j] = hi
                end
            end
        end
        masses = fill(proto, n)
        if !normalise
            for k in 1:n
                lm = upper[k] ? _cd_logsubexp(logS[k], logS[k + 1]) :
                                _cd_logsubexp(logF[k + 1], logF[k])
                masses[k] = exp(lm)
            end
            return masses
        end
        log_m = fill(proto, n)
        m_max = proto - Inf
        for k in 1:n
            lm = upper[k] ? _cd_logsubexp(logS[k], logS[k + 1]) :
                            _cd_logsubexp(logF[k + 1], logF[k])
            log_m[k] = lm
            if lm > m_max
                m_max = lm
            end
        end
        unnorm = fill(proto, n)
        total = proto
        for k in 1:n
            u = exp(log_m[k] - m_max)
            unnorm[k] = u
            total = total + u
        end
        for k in 1:n
            masses[k] = unnorm[k] / total
        end
        return masses
    end
end
_cd_pmf(::typeof(_cd_lognormal_parts), args...) = _cd_pmf_lognormal(args...)
_cd_pmf(::typeof(_cd_gamma_parts), args...) = _cd_pmf_gamma(args...)
_cd_pmf(::typeof(_cd_weibull_parts), args...) = _cd_pmf_weibull(args...)

# Marker for `censored_pmf(family_by(code, D1, …, DK); …)` in a prepared
# expression (`src/sb_censored_delays.jl`, `src/rk_values.jl`). RKBRMI lowers
# it directly to a nested lazy conditional over only the K authored
# `_cd_pmf_<family>` calls, so `jax_source` and `cpp_source` emit only those
# families and evaluate only the selected branch, for any K >= 1.
function _brm_censored_pmf_select end

# The checks every `censored_pmf` method makes of its keywords.
function _cd_pmf_check(D, primary_window, drop_zero, shift)
    D isa Integer || throw(ArgumentError(
        "censored_pmf: the truncation point `D` must be an integer number of days, got $(repr(D))"))
    D >= (drop_zero ? 2 : 1) || throw(ArgumentError(
        "censored_pmf: `D = $D` leaves no lag" * (drop_zero ? " once lag 0 is dropped; " *
        "`drop_zero = true` needs `D >= 2`" : "; it needs `D >= 1`")))
    primary_window > 0 || throw(ArgumentError(
        "censored_pmf: `primary_window` must be positive, got $primary_window"))
    shift isa Integer || throw(ArgumentError(
        "censored_pmf: `shift` must be an integer number of days, got $(repr(shift))"))
    shift < D || throw(ArgumentError(
        "censored_pmf: `shift = $shift` leaves no mass below `D = $D`: the shifted delay " *
        "is at least `shift` days; it needs `shift < D`"))
    nothing
end

"""
    censored_pmf(dist; D, primary_window = 1, drop_zero = false, normalise = true, shift = 0)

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
- `shift` moves the delay by a whole number of days: entry `k` is then
  `P(k - 1 <= U + X + shift < k)`. A generation time fitted as "serial
  interval + 6 days" (a gamma `X` of the interval plus 6) is `shift = -6`.
  Masses below `shift` are zero, since the delay is never negative, so a
  positive shift is a delay of at least `shift` days. `D` and `drop_zero`
  refer to the shifted lags.

`dist` may also be [`family_by`](@ref)`(code, D1, …, DK)` of such delays, a
family chosen by integer data: the masses are those of the law `code` selects,
with the same keywords. In a `@brm` program `code` is an integer, integer data,
or an integer expression over data only, so one program serves every choice.
EpiNow2's `delay_dist` (0 lognormal, 1 gamma; its gamma takes a rate) is
`family_by(delay_dist + 1, LogNormal(meanlog, sdlog), Gamma(shape, inv(rate)))`.

In a hand-written `@rkppl` model (with ReactiveKernels ≥ 0.1.610 and
ReactiveKernelsPPL ≥ 0.1.393 loaded), `LogNormal`, `Gamma` and `Weibull` pass
ReactiveKernels' own law values (`KernelObjectValue` for `lognormal`, `gamma`
with `(shape, scale)` or `(shape, rate)`, and `weibull`), which `censored_pmf`
dispatches natively (including Enzyme Reverse) as well as in `jax_source` and
`cpp_source`.

The masses are those of R primarycensored's
`dpcens(0:(D - 1), pdist, pwindow = primary_window, swindow = 1, D = D)` and of
[`double_interval_censored`](@ref)`(dist; primary_event = Uniform(0, primary_window),
upper = D, interval = 1)` at each lag, from the same closed forms evaluated in
log space: below the median each mass uses the log lower-tail integral and above
it the log upper-tail integral, and normalisation happens in log space so tail
masses stay finite and keep their relative accuracy even when `P(U + X < D)`
underflows `Float64`. It is differentiable in the parameters of `dist` and in
`primary_window`.

In Julia and RK evaluation, parameters outside the floating-point numerical
domain or cancellation that produces an impossible positive log probability
yield nonfinite masses, so inference can reject the evaluation.

```julia
pmf = censored_pmf(LogNormal(1.6, 0.4); D = 15)                  # lags 0:14
gen = censored_pmf(Gamma(2.5, 1 / 0.6); D = 15, drop_zero = true) # lags 1:14
# a gamma fitted to "serial interval + 6 days", as a generation time on lags 1:51
gt = censored_pmf(Gamma(2.262, 1 / 0.126); D = 52, drop_zero = true, shift = -6)
```
"""
function censored_pmf(dist::Union{Distributions.LogNormal,Distributions.Gamma,
                                  Distributions.Weibull};
                      D, primary_window=1, drop_zero=false, normalise=true, shift=0)
    _cd_pmf_check(D, primary_window, drop_zero, shift)
    _cd_pmf(_cd_parts(dist), D, primary_window, drop_zero, normalise, shift,
            _cd_params(dist)...)
end
censored_pmf(dist; kwargs...) = throw(ArgumentError(
    "censored_pmf: the delay must be a LogNormal, Gamma or Weibull distribution, " *
    "or a `family_by` of them (the closed-form primary censoring); got $(typeof(dist))"))

_cd_shift(d::PrimaryCensored) = Distributions.minimum(d.primary_event)
_cd_width(d::PrimaryCensored) = Distributions.maximum(d.primary_event) - _cd_shift(d)

Distributions.minimum(d::PrimaryCensored) = _cd_shift(d)
Distributions.maximum(::PrimaryCensored) = Inf
Distributions.insupport(d::PrimaryCensored, x::Real) = x >= _cd_shift(d)
Distributions.cdf(d::PrimaryCensored, x::Real) =
    _cd_cdf(_cd_parts(d.dist), x - _cd_shift(d), _cd_width(d), _cd_params(d.dist)...)
Distributions.ccdf(d::PrimaryCensored, x::Real) =
    _cd_ccdf(_cd_parts(d.dist), x - _cd_shift(d), _cd_width(d), _cd_params(d.dist)...)
Distributions.logcdf(d::PrimaryCensored, x::Real) =
    _cd_logcdf(_cd_parts(d.dist), x - _cd_shift(d), _cd_width(d), _cd_params(d.dist)...)
Distributions.logccdf(d::PrimaryCensored, x::Real) =
    _cd_logccdf(_cd_parts(d.dist), x - _cd_shift(d), _cd_width(d), _cd_params(d.dist)...)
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
# `y .~ primary_censored.(Base.(a, b), Uniform.(p_lo, p_hi))` and
# `y .~ double_interval_censored.(Base.(a, b), primary_event, lower, upper, interval)`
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
        1 <= length(args) <= 5 || error(
            "$prefix: `double_interval_censored` takes a delay distribution and up to " *
            "four optional slots `(primary_event, lower, upper, interval)` as positional " *
            "or keyword arguments: `double_interval_censored.(LogNormal.(mu, sigma), " *
            "Uniform.(0, w), nothing, obs_time; interval = 1)`")
        slots = _BRM_DOUBLE_INTERVAL_CENSORED_SLOTS
        unknown = setdiff(collect(keys(kwargs)), collect(slots))
        isempty(unknown) || error(
            "$prefix: `double_interval_censored` accepts the keywords `primary_event`, " *
            "`lower`, `upper` and `interval`; got $unknown")
        for i in 1:(length(args) - 1)
            slot = slots[i]
            haskey(kwargs, slot) && error(
                "$prefix: `double_interval_censored` got `$slot` twice, both as a " *
                "positional argument and as a keyword")
        end
        slot_value(i) = length(args) >= i + 1 ? args[i + 1] : get(kwargs, slots[i], nothing)
        base = args[1]
        primary = _brm_normalize_response_bound(slot_value(1))
        lower = _brm_normalize_response_bound(slot_value(2))
        upper = _brm_normalize_response_bound(slot_value(3))
        interval = _brm_normalize_response_bound(slot_value(4))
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
    elseif primary isa Distributions.Uniform
        (primary.a, primary.b)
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

# `censored_pmf(Base(a, b); D, primary_window, drop_zero, normalise, shift)` in
# a `@brm` assignment, as the arguments of SBBRMI's Stan function
# `brm_censored_pmf(fam, a, b, n, first_lag, w, normalise, shift)` (the `n`
# masses of lags `first_lag:first_lag + n - 1`). RKBRMI runs the assignment as
# Julia.
function _brm_censored_pmf_plan(x; prefix="BRM backend lowering")
    args, kwargs = getargs(x), getkwargs(x)
    length(args) == 1 || error(
        "$prefix: `censored_pmf` takes one delay distribution and keywords: " *
        "`censored_pmf(LogNormal(mu, sigma); D = delay_max + 1)`")
    base = _as_expr_column(only(args))
    code, laws = !isnothing(base) && getf(base) === family_by ?
        _brm_censored_pmf_family_by(base; prefix) :
        (nothing, [_brm_censored_pmf_law(only(args); prefix)])
    unknown = setdiff(collect(keys(kwargs)),
        [:D, :primary_window, :drop_zero, :normalise, :shift])
    isempty(unknown) || error(
        "$prefix: `censored_pmf` accepts the keywords `D`, `primary_window`, `drop_zero`, " *
        "`normalise` and `shift`; got $unknown")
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
    shift = get(kwargs, :shift, 0)
    shift isa Real && !(shift isa Integer) && error(
        "$prefix: `censored_pmf`'s `shift` must be an integer number of days, got $shift")
    D isa Integer && shift isa Integer && shift >= D && error(
        "$prefix: `censored_pmf(…; D = $D, shift = $shift)` leaves no mass below `D`; " *
        "it needs `shift < D`")
    (; code, laws, D, primary_window=get(kwargs, :primary_window, 1),
       first_lag=Int(drop_zero), normalise, shift)
end

# One delay law of `censored_pmf`: its family id and two positional parameters.
function _brm_censored_pmf_law(law; prefix)
    base = _as_expr_column(law)
    family = isnothing(base) ? nothing : _brm_censored_delay_family_id(getf(base))
    isnothing(family) && error(
        "$prefix: `censored_pmf` needs a `LogNormal`, `Gamma` or `Weibull` delay, or a " *
        "`family_by` of them (the closed-form primary censoring); got " *
        "$(isnothing(base) ? typeof(law) : getf(base))")
    isempty(getkwargs(base)) && length(getargs(base)) == 2 || error(
        "$prefix: `censored_pmf` needs the delay's two positional parameters, " *
        "e.g. `LogNormal(mu, sigma)`, `Gamma(shape, scale)`, `Weibull(shape, scale)`")
    a, b = getargs(base)
    (; family, a, b)
end

# `censored_pmf(family_by(code, D1, …, DK); …)`: the code, which must be an
# integer or integer data (read here from the bound data, as `family_by`'s
# priors are), and each law.
function _brm_censored_pmf_family_by(base; prefix)
    args = getargs(base)
    isempty(getkwargs(base)) && length(args) >= 2 || error(
        "$prefix: `censored_pmf(family_by(code, D1, D2, …); …)` needs a code and at " *
        "least one delay law")
    K = length(args) - 1
    code = first(args)
    value = _brm_data_value(code)
    value === nothing && error(
        "$prefix: the code of `censored_pmf(family_by(code, …))` must be an " *
        "integer, integer data, or an expression over data only, so one program " *
        "serves every choice; got `$code`")
    _brm_family_by_check_code(:censored_pmf, value, K, nothing; prefix)
    (code, [_brm_censored_pmf_law(law; prefix) for law in args[2:end]])
end

# The RKBRMI observation law: the Julia closed forms, selected by family id.
# `@_brm_source`, like the law: RK's JAX and C++ emitters translate it.
@_brm_source function _brm_censored_delay_logpdf(y, fam, p_lo, p_hi, lower, upper, interval, a, b)
    w, d, lo, hi = p_hi - p_lo, y - p_lo, lower - p_lo, upper - p_lo
    fam == 1 && return _cd_logpdf_lognormal(d, w, lo, hi, interval, a, b)
    fam == 2 && return _cd_logpdf_gamma(d, w, lo, hi, interval, a, b)
    _cd_logpdf_weibull(d, w, lo, hi, interval, a, b)
end
