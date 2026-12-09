# Moved from src/sb_censored_delays.jl: the definitions that use StanBlocks.

# SBBRMI's observation law for `primary_censored` / `double_interval_censored`
# (`censored_delays.jl`): the same mathematics as the Julia methods, as Stan
# functions. The delay family is an integer id (1 LogNormal(mu, sigma),
# 2 Gamma(shape, scale), 3 Weibull(shape, scale), the Julia parameterizations),
# as primarycensored selects its closed forms by `dist_id`.
#
# `brm_censored_delay(fam, p_lo, p_hi, trunc_lo, trunc_hi, interval, a, b)` observes
# the start `y` of a secondary window of width `interval` (0: an exact time)
# for a delay whose primary event lies in [p_lo, p_hi], truncated to
# [trunc_lo, trunc_hi]; all positions on the response's time axis.
#
# The regularized incomplete gamma functions P(a, x) and Q(a, x) = 1 - P(a, x)
# (Gamma CDF and survival, the Gamma and Weibull partial moments) are written
# out below: P's power series where x <= a + 1, Q's Legendre continued fraction
# where x > a + 1, the other as one minus it, as in Numerical Recipes. Every
# Gamma and Weibull term calls them. Stan autodiff through them is accurate to
# rounding, as Enzyme through SpecialFunctions' `gamma_inc` is for RKBRMI. Stan
# Math's `gamma_p`/`gamma_q` are not, in their shape argument: `gamma_p`'s
# derivative is exactly zero over part of the upper tail (a = 0.85, x = 9:
# d log P/da = -2.5e-4, Stan Math gives 0; its reverse mode cuts off for
# x / a > 10) and off by 1.7% in the lower tail of a peaked delay (a = 20,
# x = 2); `gamma_q`'s is right only to about 1e-5 relative, which window
# differences amplify (measured against BigFloat; `test/censored_delays.jl`,
# delays that vary by zone). In deep tails (P < 1e-20, Q < 1e-6, or x > 5 a)
# the log-space helpers switch to series and continued fractions evaluated in
# log space, as the Julia law does, so no value underflows Float64.
StanBlocks.@deffun begin
    # Q(a, x) for x > a + 1: the Legendre continued fraction by modified Lentz
    # (Numerical Recipes' gcf). Each step's derivative in `a` is carried along
    # (`d_`), and the loop stops only once the step and its derivative have both
    # converged: at an integer `a` the partial numerator -i (i - a) is zero at
    # i = a, which ends the value's fraction but not its derivative's.
    brm_cd_gamma_q_cf(a::real, x::real)::real = begin
        f = x + 1 - a
        c = 1e300
        d = 1 / f
        h = d
        d_c = 0.0
        d_d = d * d
        for i in 1:2000
            an = -i * (i - a)
            f = f + 2
            den = an * d + f
            d_den = i * d + an * d_d - 1
            if abs(den) < 1e-300
                den = 1e-300
                d_den = 0.0
            end
            d_c = -1 + i / c - an * d_c / (c * c)
            c = f + an / c
            if abs(c) < 1e-300
                c = 1e-300
                d_c = 0.0
            end
            d = 1 / den
            d_d = -d_den * d * d
            ratio = d * c
            h = h * ratio
            if abs(ratio - 1) < 3e-16 && abs(d_d * c + d * d_c) < 3e-16
                break
            end
        end
        exp(a * log(x) - x - lgamma(a)) * h
    end
    # P(a, x) for 0 < x <= a + 1: the power series (Numerical Recipes' gser).
    brm_cd_gamma_p_series(a::real, x::real)::real = begin
        term = 1 / a
        total = term
        for n in 1:2000
            term = term * x / (a + n)
            total = total + term
            if abs(term) < abs(total) * 1e-17
                break
            end
        end
        exp(a * log(x) - x - lgamma(a)) * total
    end
    brm_cd_gamma_P(a::real, x::real)::real =
        x <= 0 ? 0.0 : x > a + 1 ? 1 - brm_cd_gamma_q_cf(a, x) : brm_cd_gamma_p_series(a, x)
    brm_cd_gamma_Q(a::real, x::real)::real =
        x <= 0 ? 1.0 : x > a + 1 ? brm_cd_gamma_q_cf(a, x) : 1 - brm_cd_gamma_p_series(a, x)
    brm_cd_F_base(q::real, fam::int, a::real, b::real)::real =
        fam == 1 ? 0.5 * erfc(-((log(q) - a) / b) / sqrt(2.0)) :
        fam == 2 ? brm_cd_gamma_P(a, q / b) : -expm1(-((q / b) ^ a))
    brm_cd_S_base(q::real, fam::int, a::real, b::real)::real =
        fam == 1 ? 0.5 * erfc(((log(q) - a) / b) / sqrt(2.0)) :
        fam == 2 ? brm_cd_gamma_Q(a, q / b) : exp(-((q / b) ^ a))
    brm_cd_density(d::real, w::real, fam::int, a::real, b::real)::real =
        d <= 0.0 ? 0.0 :
        brm_cd_F_base(d, fam, a, b) <= 0.5 ?
            (brm_cd_F_base(d, fam, a, b) -
             (d - w <= 0.0 ? 0.0 : brm_cd_F_base(d - w, fam, a, b))) / w :
            ((d - w <= 0.0 ? 1.0 : brm_cd_S_base(d - w, fam, a, b)) -
             brm_cd_S_base(d, fam, a, b)) / w

    # ---- log-space tail-safe partial integrals -------------------------------
    # Kept as small @deffun helpers so StanBlocks' AST passes stay fast.
    brm_cd_logsubexp(a::real, b::real)::real =
        (is_inf(b) && b < 0.0) ? a : a <= b ? negative_infinity() : a + log1m_exp(b - a)
    brm_cd_erfcx_c2(x::real)::real = begin
        r = 0.0
        for j in 0:30
            r = (0.5 * (32 - j)) / (x + r)
        end
        return r
    end
    brm_cd_erfcx_asymp(x::real)::real = begin
        r = 1.0 / x
        w = 0.5 * r * r
        term = 1.0
        s = 1.0
        for k in 1:10
            term = -term * (2 * k - 1) * w
            s = s + term
        end
        return 0.5641895835477563 * r * s
    end
    brm_cd_erfcx(x::real)::real =
        x < 4.0 ? exp(x * x) * erfc(x) :
        x < 10.0 ? 0.5641895835477563 / (x + 0.5 / (x + brm_cd_erfcx_c2(x))) :
        brm_cd_erfcx_asymp(x)
    brm_cd_neg_erfcx_deriv(t::real)::real =
        t < 4.0 ? 1.1283791670955126 - 2.0 * t * exp(t * t) * erfc(t) :
        0.5641895835477563 / (t * (t + brm_cd_erfcx_c2(t)) + 0.5)
    brm_cd_log_erfcx_diff_asymp(a::real, b::real, delta::real)::real = begin
        ra = 1.0 / a
        rb = 1.0 / b
        d = 1.0
        rb_odd = rb
        coeff = 1.0
        s = 1.0
        for k in 1:11
            d = (ra * ra) * d + rb_odd * (ra + rb)
            rb_odd = rb_odd * (rb * rb)
            coeff = -coeff * (2 * k - 1) * 0.5
            s = s + coeff * d
        end
        return log(delta) - log(a) - log(b) - 0.5723649429247001 + log(s)
    end
    brm_cd_log_erfcx_diff_gl(a::real, delta::real)::real = begin
        m = a + 0.5 * delta
        h = 0.3872983346207417 * delta
        val = (5.0 * brm_cd_neg_erfcx_deriv(m - h) + 8.0 * brm_cd_neg_erfcx_deriv(m) +
               5.0 * brm_cd_neg_erfcx_deriv(m + h)) / 18.0
        return log(delta) + log(val)
    end
    brm_cd_log_erfcx_diff(a::real, delta::real)::real =
        a >= 10.0 ? brm_cd_log_erfcx_diff_asymp(a, a + delta, delta) :
        delta < 0.05 ? brm_cd_log_erfcx_diff_gl(a, delta) :
        log(brm_cd_erfcx(a) - brm_cd_erfcx(a + delta))
    brm_cd_log_normcdf(z::real)::real =
        z >= 0.0 ? log1p(-0.5 * erfc(z * 0.7071067811865476)) :
        -0.5 * z * z - 0.6931471805599453 + log(brm_cd_erfcx(-z * 0.7071067811865476))
    brm_cd_gamma_log_G_series(q::real, a::real, b::real)::real = begin
        z = q / b
        term = 1.0
        total = 1.0
        for n in 1:2000
            term = term * ((n + 1.0) / (1.0 * n)) * (z / (a + 1.0 + n))
            total = total + term
            if n > 10 && term <= total * 1e-16
                break
            end
        end
        return log(b) + (a + 1.0) * log(z) - z - lgamma(a + 2.0) + log(total)
    end
    brm_cd_gamma_log_H_cf(q::real, a::real, b::real)::real = begin
        z = q / b
        f = z + 3.0 - a
        cc = 1e300
        dd = 1.0 / f
        h2 = dd
        for k in 2:256
            num = k * (a - k)
            f = f + 2.0
            dd = f + num * dd
            dd = abs(dd) < 1e-300 ? 1e-300 : dd
            cc = f + num / cc
            cc = abs(cc) < 1e-300 ? 1e-300 : cc
            dd = 1.0 / dd
            delta = dd * cc
            h2 = h2 * delta
            if k > a + 2.0 && abs(delta - 1.0) < 1e-15
                break
            end
        end
        c1 = (a - 1.0) * h2
        return log(b) + a * log(z) - z - lgamma(a) + log((1.0 + c1) / (z - a + 1.0 + c1))
    end
    brm_cd_gamma_upper_cf_log(alpha::real, x::real)::real = begin
        f = x + 1.0 - alpha
        cc = 1e300
        dd = 1.0 / f
        h = dd
        for k in 1:256
            num = k * (alpha - k)
            f = f + 2.0
            dd = f + num * dd
            dd = abs(dd) < 1e-300 ? 1e-300 : dd
            cc = f + num / cc
            cc = abs(cc) < 1e-300 ? 1e-300 : cc
            dd = 1.0 / dd
            delta = dd * cc
            h = h * delta
            if k > alpha + 2.0 && abs(delta - 1.0) < 1e-15
                break
            end
        end
        return alpha * log(x) - x + log(h)
    end
    brm_cd_log_G_ln_mid(logq::real, z::real, b::real)::real = begin
        u = z * 0.7071067811865476
        v = (b - z) * 0.7071067811865476
        d2 = v * v - u * u
        val = b < 1.0 ? 0.5 * (erf(u) + exp(d2) * erf(v) - expm1(d2)) :
            1.0 - 0.5 * erfc(u) - 0.5 * exp(-u * u) * brm_cd_erfcx(v)
        return logq + log(val)
    end
    brm_cd_log_G_ln(q::real, a::real, b::real)::real = begin
        logq = log(q)
        z = (logq - a) / b
        if z <= 0.0
            return logq - 0.5 * z * z - 0.6931471805599453 +
                   brm_cd_log_erfcx_diff(-z * 0.7071067811865476, b * 0.7071067811865476)
        elseif z <= b
            return brm_cd_log_G_ln_mid(logq, z, b)
        end
        log_qF = logq + log1p(-0.5 * erfc(z * 0.7071067811865476))
        log_M = a + 0.5 * b * b + log1p(-0.5 * erfc((z - b) * 0.7071067811865476))
        return brm_cd_logsubexp(log_qF, log_M)
    end
    brm_cd_log_G_gamma(q::real, a::real, b::real)::real = begin
        z = q / b
        if z > a + 1.0 && z > 5.0 * a
            return log_sum_exp(log(q - a * b), brm_cd_gamma_log_H_cf(q, a, b))
        end
        p = brm_cd_gamma_P(a, z)
        if p < 1e-20 && z < a + 1.0
            return brm_cd_gamma_log_G_series(q, a, b)
        end
        g = q * p - a * b * brm_cd_gamma_P(a + 1.0, z)
        return (g <= 0.0 && z < a + 1.0) ? brm_cd_gamma_log_G_series(q, a, b) : log(g)
    end
    brm_cd_log_G_weibull_small(logq::real, logx::real, a::real)::real = begin
        x = exp(logx)
        s = 1.0
        p = 1.0
        for n in 1:19
            p = -p * x / (n + 1.0)
            s = s + p * (a + 1.0) / ((n + 1.0) * a + 1.0)
        end
        return logq + logx - log(a + 1.0) + log(s)
    end
    brm_cd_log_G_weibull(q::real, a::real, b::real)::real = begin
        logq = log(q)
        logb = log(b)
        logx = a * (logq - logb)
        if logx <= 0.0
            return brm_cd_log_G_weibull_small(logq, logx, a)
        end
        a1 = 1.0 + 1.0 / a
        lg1 = lgamma(a1)
        log_mean = logb + lg1
        if logx >= 700.0
            return brm_cd_logsubexp(logq, log_mean)
        end
        x = exp(logx)
        log_qF = x > 40.0 ? logq : logq + log(-expm1(-x))
        log_p1 = x > 5.0 * a1 ?
            log1m_exp(brm_cd_gamma_upper_cf_log(a1, x) - lg1) :
            log(brm_cd_gamma_P(a1, x))
        return brm_cd_logsubexp(log_qF, log_mean + log_p1)
    end
    brm_cd_log_G(q::real, fam::int, a::real, b::real)::real =
        q <= 0.0 ? negative_infinity() :
        fam == 1 ? brm_cd_log_G_ln(q, a, b) :
        fam == 2 ? brm_cd_log_G_gamma(q, a, b) :
        brm_cd_log_G_weibull(q, a, b)
    brm_cd_log_H_ln(q::real, a::real, b::real)::real = begin
        log_mean = a + 0.5 * b * b
        if q <= 0.0
            return q == 0.0 ? log_mean : log_sum_exp(log_mean, log(-q))
        end
        logq = log(q)
        z = (logq - a) / b
        if z >= b
            return logq - 0.5 * z * z - 0.6931471805599453 +
                   brm_cd_log_erfcx_diff((z - b) * 0.7071067811865476, b * 0.7071067811865476)
        end
        log_Mc = log_mean + log1p(-0.5 * erfc((b - z) * 0.7071067811865476))
        return brm_cd_logsubexp(log_Mc, logq + brm_cd_log_normcdf(-z))
    end
    brm_cd_log_H_gamma(q::real, a::real, b::real)::real = begin
        if q <= 0.0
            return log(a * b - q)
        end
        z = q / b
        if z > 5.0 * a && z > 0.5
            return brm_cd_gamma_log_H_cf(q, a, b)
        end
        c = brm_cd_gamma_Q(a, z)
        if c < 1e-6 && z > a + 1.0
            return brm_cd_gamma_log_H_cf(q, a, b)
        end
        h = a * b * brm_cd_gamma_Q(a + 1.0, z) - q * c
        return (h <= 0.0 && z > a + 1.0) ? brm_cd_gamma_log_H_cf(q, a, b) : log(h)
    end
    brm_cd_log_H_weibull(q::real, a::real, b::real)::real = begin
        alpha = 1.0 / a
        logb = log(b)
        log_mean = logb + lgamma(1.0 + alpha)
        if q <= 0.0
            return q == 0.0 ? log_mean : log_sum_exp(log_mean, log(-q))
        end
        logx = a * (log(q) - logb)
        if logx >= 700.0
            return negative_infinity()
        end
        x = exp(logx)
        if x > 5.0 * alpha
            return logb - log(a) + brm_cd_gamma_upper_cf_log(alpha, x)
        end
        q_inc = brm_cd_gamma_Q(alpha, x)
        return (x > alpha + 1.0 && q_inc < 1e-6) ?
            logb - log(a) + brm_cd_gamma_upper_cf_log(alpha, x) : log_mean + log(q_inc)
    end
    brm_cd_log_H(q::real, fam::int, a::real, b::real)::real =
        fam == 1 ? brm_cd_log_H_ln(q, a, b) :
        fam == 2 ? brm_cd_log_H_gamma(q, a, b) :
        brm_cd_log_H_weibull(q, a, b)
    brm_cd_above_median(d::real, fam::int, a::real, b::real)::int =
        d <= 0.0 ? 0 :
        fam == 1 ? ((log(d) - a) / b > fmax(0.0, b - 3.0) ? 1 : 0) :
        fam == 2 ? (d > a * b ? 1 : 0) :
        (a * (log(d) - log(b)) > -0.36651292058166435 ? 1 : 0)
    brm_cd_logcdf(d::real, w::real, fam::int, a::real, b::real)::real =
        d <= 0.0 ? negative_infinity() :
        is_inf(d) ? 0.0 :
        brm_cd_above_median(d - w, fam, a, b) == 1 ?
            log1m_exp(brm_cd_logsubexp(brm_cd_log_H(d - w, fam, a, b),
                                       brm_cd_log_H(d, fam, a, b)) - log(w)) :
            brm_cd_logsubexp(brm_cd_log_G(d, fam, a, b),
                             brm_cd_log_G(d - w, fam, a, b)) - log(w)
    brm_cd_logccdf(d::real, w::real, fam::int, a::real, b::real)::real =
        d <= 0.0 ? 0.0 :
        is_inf(d) ? negative_infinity() :
        brm_cd_above_median(d - w, fam, a, b) == 1 ?
            brm_cd_logsubexp(brm_cd_log_H(d - w, fam, a, b),
                             brm_cd_log_H(d, fam, a, b)) - log(w) :
            log1m_exp(brm_cd_logsubexp(brm_cd_log_G(d, fam, a, b),
                                       brm_cd_log_G(d - w, fam, a, b)) - log(w))
    brm_cd_logmass_above(lo::real, u::real, w::real, fam::int, a::real, b::real)::real = begin
        logSl = brm_cd_logccdf(lo, w, fam, a, b)
        return logSl <= -0.6931471805599453 ?
            brm_cd_logsubexp(logSl, brm_cd_logccdf(u, w, fam, a, b)) :
            brm_cd_logsubexp(brm_cd_logcdf(u, w, fam, a, b), log1m_exp(logSl))
    end
    brm_cd_logmass_below(lo::real, u::real, w::real, fam::int, a::real, b::real)::real = begin
        logFl = brm_cd_logcdf(lo, w, fam, a, b)
        return logFl <= -0.6931471805599453 ?
            brm_cd_logsubexp(brm_cd_logcdf(u, w, fam, a, b), logFl) :
            brm_cd_logsubexp(log1m_exp(logFl), brm_cd_logccdf(u, w, fam, a, b))
    end
    brm_cd_logmass(l::real, u::real, w::real, fam::int, a::real, b::real)::real = begin
        if u <= 0.0 || u <= l
            return negative_infinity()
        end
        lo = fmax(l, 0.0)
        return lo <= 0.0 ? (is_inf(u) ? 0.0 : brm_cd_logcdf(u, w, fam, a, b)) :
            is_inf(u) ? brm_cd_logccdf(lo, w, fam, a, b) :
            brm_cd_above_median(lo - w, fam, a, b) == 1 ?
                brm_cd_logmass_above(lo, u, w, fam, a, b) :
                brm_cd_logmass_below(lo, u, w, fam, a, b)
    end
    brm_cd_logdens(d::real, w::real, fam::int, a::real, b::real)::real = begin
        dens = brm_cd_density(d, w, fam, a, b)
        return dens <= 0.0 ? negative_infinity() : log(dens)
    end
    brm_cd_logpdf(y::real, fam::int, p_lo::real, p_hi::real, trunc_lo::real,
            trunc_hi::real, interval::real, a::real, b::real)::real = begin
        if y < trunc_lo || y + interval > trunc_hi
            return negative_infinity()
        end
        w = p_hi - p_lo
        d = y - p_lo
        lo_t = trunc_lo - p_lo
        hi_t = trunc_hi - p_lo
        log_num = interval > 0.0 ? brm_cd_logmass(d, d + interval, w, fam, a, b) :
            brm_cd_logdens(d, w, fam, a, b)
        log_norm = (lo_t <= 0.0 && is_inf(hi_t)) ? 0.0 :
            brm_cd_logmass(fmax(lo_t, 0.0), hi_t, w, fam, a, b)
        return (is_inf(log_num) || is_inf(log_norm)) ? negative_infinity() : log_num - log_norm
    end
    # The family's scalar density (the Stan `_lpdf` name must return a real, so
    # the vectorised companions broadcast `brm_cd_logpdf`, not this name).
    @lpxf brm_censored_delay_lpdf(y::real, fam::int, p_lo::real, p_hi::real, trunc_lo::real,
            trunc_hi::real, interval::real, a::real, b::real)::real =
        brm_cd_logpdf(y, fam, p_lo, p_hi, trunc_lo, trunc_hi, interval, a, b)
    brm_censored_delay_lpdf(y::anything[n], fam::int, p_lo, p_hi, trunc_lo, trunc_hi, interval,
                            a, b)::real =
        sum(brm_censored_delay_lpdfs(y, fam, p_lo, p_hi, trunc_lo, trunc_hi, interval, a, b))
    brm_censored_delay_lpdfs(y::real, fam::int, p_lo, p_hi, trunc_lo, trunc_hi, interval, a, b)::real =
        brm_cd_logpdf(y, fam, p_lo, p_hi, trunc_lo, trunc_hi, interval, a, b)
    brm_censored_delay_lpdfs(y::anything[n], fam::int, p_lo, p_hi, trunc_lo, trunc_hi, interval,
                             a, b)::vector[n] =
        jbroadcasted(brm_cd_logpdf, y, fam, p_lo, p_hi, trunc_lo, trunc_hi, interval, a, b)
    # The `n` daily masses of `censored_pmf`, lags first_lag:first_lag + n - 1,
    # each P(lag <= D + shift < lag + 1), normalised in log space when
    # normalise == 1.
    brm_censored_pmf(fam::int, a::real, b::real, n::int, first_lag::int, w::real,
                     normalise::int, shift::int)::vector[n] = begin
        log_m::vector[n]
        for k in 1:n
            log_m[k] = brm_cd_logmass(1.0 * (first_lag + k - 1 - shift),
                                      1.0 * (first_lag + k - shift), w, fam, a, b)
        end
        if normalise == 1
            return softmax(log_m)
        end
        return exp(log_m)
    end
    # `censored_pmf(family_by(code, D1, …, DK); …)` (src/sb_censored_delays.jl):
    # one function for any K >= 1, indexing only the selected law's family id
    # and parameters. BRM's plan has refused a code outside 1:K.
    brm_censored_pmf_by(code::int, fams::vector[K], as::vector[K], bs::vector[K],
                        n::int, first_lag::int, w::real, normalise::int,
                        shift::int)::vector[n] = begin
        f = fams[code]
        fam = f == 1 ? 1 : f == 2 ? 2 : 3
        brm_censored_pmf(fam, as[code], bs[code], n, first_lag, w, normalise, shift)
    end
    # A draw of the truncated primary-censored delay (rejection), reported as
    # the start of its secondary window on the grid of width `interval`.
    brm_censored_delay_rng(fam::int, p_lo::real, p_hi::real, trunc_lo::real, trunc_hi::real,
                           interval::real, a::real, b::real)::real = begin
        x = 0.0
        found = 0
        tries = 0
        while found == 0
            tries += 1
            if tries > 1000000
                reject("brm_censored_delay_rng: no draw inside the truncation window in 10^6 tries")
            end
            x = uniform_rng(p_lo, p_hi) +
                (fam == 1 ? lognormal_rng(a, b) : fam == 2 ? gamma_rng(a, 1 / b) : weibull_rng(a, b))
            if interval > 0
                x = floor(x / interval) * interval
            end
            if x >= trunc_lo && x + interval <= trunc_hi
                found = 1
            end
        end
        x
    end
    brm_censored_delay_cell_rng(dummy, fam::int, p_lo, p_hi, trunc_lo, trunc_hi, interval, a, b)::real =
        brm_censored_delay_rng(fam, p_lo, p_hi, trunc_lo, trunc_hi, interval, a, b)
    brm_censored_delay_rng(vector[n], fam::int, p_lo, p_hi, trunc_lo, trunc_hi, interval,
                           a, b)::vector[n] =
        jbroadcasted(brm_censored_delay_cell_rng, rep_vector(0., n), fam, p_lo, p_hi,
                     trunc_lo, trunc_hi, interval, a, b)
end
