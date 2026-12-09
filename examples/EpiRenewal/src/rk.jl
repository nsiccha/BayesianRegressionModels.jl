# ── ReactiveKernels side: the same operators and families on RKBRMI ──────────
#
# The Stan functions above are the reference. Each operator is reimplemented
# here, statement by statement, as a ReactiveKernels graph (`@kernel`), and BRM's
# RK backend receives it through BRM's two source hooks:
#
# - `_rk_callable_source!(definitions, bindings, entry, ::typeof(op))` for an
#   operator called in a `@brm` top-level assignment (or inside a `do` body);
# - `_rk_observation_source!(definitions, bindings, entry, ::typeof(family))`
#   for an observation family, as one scalar log density per row.
#
# They are graphs, not opaque Julia calls, so RK's planner and its emitters
# (`jax_source`, `cpp_source`) see their loops, plates and scans. BRM evaluates
# the definitions in the build's own module, which binds Base, `ReactiveKernels`
# and RKPPL's exports and nothing of this package: every name a body reads is
# Base, one of the `epirenewal_*` graphs below, or a leaf bound from `entry`.
#
# An RK entry takes exactly the arguments its call passes, so an operator with
# Stan overloads of several argument counts answers one `::Val{N}` method per
# count. Overloads of one count share an entry whose branches are decided by the
# argument types, so RK lowers only the arm a call takes.

import BayesianRegressionModels: _rk_callable_source!, _rk_observation_source!
import SpecialFunctions

# The growth rate r with sum_s gen[s] exp(-r s) = 1 / R: the Stan function's
# two Newton steps from r = 0, clamped to [-2, 2]. Each sum starts where the
# Stan loop starts (`f = -1 / R`, `df = 0`) and adds its terms in the same
# order. One template, spliced into `growth_rate` and both `seeded_history`
# forms.
_rk_newton_step(rate, R, gen) = :($rate -
    sum($gen[s] * exp(-$rate * s) for s in 1:length($gen); init = -1.0 / $R) /
    sum(-(s * $gen[s] * exp(-$rate * s)) for s in 1:length($gen); init = 0.0))
_rk_growth_rate_body(R, gen) = :(let rate1 = $(_rk_newton_step(0.0, R, gen))
    let rate2 = $(_rk_newton_step(:rate1, R, gen))
        rate2 < -2.0 ? -2.0 : (rate2 > 2.0 ? 2.0 : rate2)
    end
end)

# Stan's `clamp_between(x, 0.0, 1e15)` on a new day's infections.
_rk_clamp_infections(x) = :($x < 0.0 ? 0.0 : ($x > 1e15 ? 1e15 : $x))

const RK_GROWTH_RATE = :(ReactiveKernels.@kernel epirenewal_growth_rate(R, gen_pmf) = begin
    r = $(_rk_growth_rate_body(:R, :gen_pmf))
    return r
end)

# ── seeding: past[h] = exp(log_I0) * exp(r * (h - H - 1)), day h - H ──
# One seed per patch, R read patch by patch (T × P): the H × P values column by
# column. The entry gives one population (a real `log_I0`, one patch) the
# H-vector and several patches the H × P matrix.
const RK_SEEDED_HISTORY = :(ReactiveKernels.@kernel epirenewal_seeded_history(seeds, R, gen_pmf, H) = begin
    P = length(seeds)
    T = div(length(R), P)
    r = plate(1:P) do g
        $(_rk_growth_rate_body(:(R[(g - 1) * T + 1]), :gen_pmf))
    end
    past = plate(1:(H * P)) do j
        g = div(j - 1, H) + 1
        h = j - (g - 1) * H
        exp(seeds[g]) * exp(r[g] * (h - H - 1))
    end
    return past
end)

# ── renewal: I[t] = R[t] * sum_{s = 1}^{G} gen[s] * I[t - s] ──
# A scan whose history is the seeded past: `earlier[H + d]` is day d, a seed for
# d <= 0 and an earlier step for d >= 1; a lag beyond the history reads nothing.
const RK_RENEWAL = (
    :(ReactiveKernels.@kernel epirenewal_renewal_one(gen_pmf, R, past) = begin
        H = length(past)
        G = length(gen_pmf)
        path = ReactiveKernels.scan(R, eachindex(R); init = 0, history = past) do carry, Rt, t, earlier
            force = sum(gen_pmf[s] * earlier[H + t - s] for s in 1:min(G, H + t - 1); init = 0.0)
            infections = Rt * force
            (carry, $(_rk_clamp_infections(:infections)))
        end
        I = path[(H + 1):end]
        return I
    end),
    # the generation interval as a function of the lag s = 1 .. G
    :(ReactiveKernels.@kernel epirenewal_renewal_function(gen, R, past, G) = begin
        H = length(past)
        path = ReactiveKernels.scan(R, eachindex(R); init = 0, history = past) do carry, Rt, t, earlier
            force = sum(gen(s) * earlier[H + t - s] for s in 1:min(G, H + t - 1); init = 0.0)
            infections = Rt * force
            (carry, $(_rk_clamp_infections(:infections)))
        end
        I = path[(H + 1):end]
        return I
    end),
    # coupled patches: I[t, g] = R[t, g] * sum_h K[g, h] * sum_s gen[s] * I[t - s, h].
    # The scan runs day by day, patch by patch (cell (t, g) at (t - 1) P + g), so
    # its history is the past read the same way; the result is patch by patch.
    # No plates: this kernel is the other arm of the function form's branch.
    :(ReactiveKernels.@kernel epirenewal_renewal_patches(gen_pmf, R, past, K) = begin
        H = size(past, 1)
        P = size(past, 2)
        T = div(length(R), P)
        G = length(gen_pmf)
        # the past day by day (cell (h, g) at (h - 1) P + g), and back
        seeds = vec(permutedims(past))
        path = ReactiveKernels.scan(1:(T * P); init = 0, history = seeds) do carry, cell, earlier
            t = div(cell - 1, P) + 1
            g = cell - (t - 1) * P
            pressure = sum(K[g, h] * sum(gen_pmf[s] * earlier[(H + t - s - 1) * P + h]
                for s in 1:min(G, H + t - 1); init = 0.0) for h in 1:P; init = 0.0)
            infections = R[(g - 1) * T + t] * pressure
            (carry, $(_rk_clamp_infections(:infections)))
        end
        I = vec(permutedims(reshape(path[(H * P + 1):end], P, T)))
        return I
    end),
)

# ── delay: Y[t] = sum_{d = 0}^{D - 1} pmf[d] * I[t - d] ──
# Day s is `I[s]` from day 1 on and `past[H + s]` before, as Stan's `at_day`
# reads it; days before the past contribute nothing (the sum stops there).
_rk_at_day(I, past, s) = :($s >= 1 ? $I[$s] : $past[H + $s])
_rk_at_day(I, past, s, g) = :($s >= 1 ? $I[($g - 1) * T + $s] : $past[H + $s, $g])
const RK_DELAY = (
    :(ReactiveKernels.@kernel epirenewal_delay_one(pmf, I, past) = begin
        H = length(past)
        D = length(pmf)
        Y = plate(eachindex(I)) do t
            sum(pmf[d + 1] * $(_rk_at_day(:I, :past, :(t - d))) for d in 0:min(D - 1, H + t - 1); init = 0.0)
        end
        return Y
    end),
    :(ReactiveKernels.@kernel epirenewal_delay_function(pmf, I, past, D) = begin
        H = length(past)
        Y = plate(eachindex(I)) do t
            sum(pmf(d) * $(_rk_at_day(:I, :past, :(t - d))) for d in 0:min(D - 1, H + t - 1); init = 0.0)
        end
        return Y
    end),
    # several patches, each delayed on its own; rows patch by patch
    :(ReactiveKernels.@kernel epirenewal_delay_patches(pmf, I, past) = begin
        H = size(past, 1)
        P = size(past, 2)
        T = div(length(I), P)
        D = length(pmf)
        Y = plate(eachindex(I)) do j
            g = div(j - 1, T) + 1
            t = j - (g - 1) * T
            sum(pmf[d + 1] * $(_rk_at_day(:I, :past, :(t - d), :g)) for d in 0:min(D - 1, H + t - 1); init = 0.0)
        end
        return Y
    end),
    :(ReactiveKernels.@kernel epirenewal_delay_patches_function(pmf, I, past, D) = begin
        H = size(past, 1)
        P = size(past, 2)
        T = div(length(I), P)
        Y = plate(eachindex(I)) do j
            g = div(j - 1, T) + 1
            t = j - (g - 1) * T
            sum(pmf(d) * $(_rk_at_day(:I, :past, :(t - d), :g)) for d in 0:min(D - 1, H + t - 1); init = 0.0)
        end
        return Y
    end),
)

# ── the operators' entries ──
function _rk_callable_source!(definitions, bindings, entry, ::typeof(growth_rate))
    push!(definitions, RK_GROWTH_RATE)
    push!(definitions, :(ReactiveKernels.@kernel $entry(R, gen_pmf) = begin
        r = epirenewal_growth_rate(R, gen_pmf)
        return r
    end))
    :done
end

# Only the shape is decided by the argument types, outside every plate: RK
# also analyses the arm a call does not take, which must still type.
function _rk_callable_source!(definitions, bindings, entry, ::typeof(seeded_history))
    push!(definitions, RK_SEEDED_HISTORY)
    push!(definitions, :(ReactiveKernels.@kernel $entry(log_I0, R, gen_pmf, H) = begin
        flat = epirenewal_seeded_history(vcat(log_I0), R, gen_pmf, H)
        past = typeof(log_I0) <: Number ? flat : reshape(flat, H, length(log_I0))
        return past
    end))
    :done
end

# `renewal(gen_pmf, R, past)`: one population
function _rk_callable_source!(definitions, bindings, entry, ::typeof(renewal), ::Val{3})
    append!(definitions, RK_RENEWAL)
    push!(definitions, :(ReactiveKernels.@kernel $entry(gen_pmf, R, past) = begin
        I = epirenewal_renewal_one(gen_pmf, R, past)
        return I
    end))
    :done
end
# `renewal(R, past, G) do s ... end` (a matrix `past`: coupled patches,
# `renewal(gen_pmf, R, past, K)`)
function _rk_callable_source!(definitions, bindings, entry, ::typeof(renewal), ::Val{4})
    append!(definitions, RK_RENEWAL)
    push!(definitions, :(ReactiveKernels.@kernel $entry(gen, R, past, extra) = begin
        I = typeof(past) <: AbstractMatrix ? epirenewal_renewal_patches(gen, R, past, extra) :
            epirenewal_renewal_function(gen, R, past, extra)
        return I
    end))
    :done
end

# `delay(pmf, I, past)`, one population or (a matrix `past`) several patches
function _rk_callable_source!(definitions, bindings, entry, ::typeof(delay), ::Val{3})
    append!(definitions, RK_DELAY)
    push!(definitions, :(ReactiveKernels.@kernel $entry(pmf, I, past) = begin
        Y = typeof(past) <: AbstractMatrix ? epirenewal_delay_patches(pmf, I, past) :
            epirenewal_delay_one(pmf, I, past)
        return Y
    end))
    :done
end
# `delay(I, past, D) do d ... end`
function _rk_callable_source!(definitions, bindings, entry, ::typeof(delay), ::Val{4})
    append!(definitions, RK_DELAY)
    push!(definitions, :(ReactiveKernels.@kernel $entry(pmf, I, past, D) = begin
        Y = typeof(past) <: AbstractMatrix ? epirenewal_delay_patches_function(pmf, I, past, D) :
            epirenewal_delay_function(pmf, I, past, D)
        return Y
    end))
    :done
end

# gravity weights: K[g, h] is the share of patch g's infection pressure from
# patch h, filled column by column like Stan's matrix
function _rk_callable_source!(definitions, bindings, entry, ::typeof(gravity))
    push!(definitions, :(ReactiveKernels.@kernel $entry(pop, dist_flat, gamma) = begin
        P = length(pop)
        mean_pop = sum(pop) / P
        weights = plate(1:(P * P)) do j
            h = div(j - 1, P) + 1
            g = j - (h - 1) * P
            g == h ? 1.0 : (pop[g] / mean_pop) * (pop[h] / mean_pop) /
                exp(gamma * log(dist_flat[g + (h - 1) * P]))
        end
        totals = plate(1:P) do g
            sum(weights[g + (h - 1) * P] for h in 1:P; init = 0.0)
        end
        shares = plate(1:(P * P)) do j
            h = div(j - 1, P) + 1
            g = j - (h - 1) * P
            weights[j] / totals[g]
        end
        K = reshape(shares, P, P)
        return K
    end))
    :done
end

# a per-row predictor that is constant within a patch, as one value per patch
function _rk_callable_source!(definitions, bindings, entry, ::typeof(per_patch))
    push!(definitions, :(ReactiveKernels.@kernel $entry(x, like) = begin
        T = div(length(x), length(like))
        out = plate(eachindex(like)) do g
            x[(g - 1) * T + 1]
        end
        return out
    end))
    :done
end

# ── delay distributions with both ends known to the day ──
# Stan's Phi, branch for branch (`stan/math/prim/fun/Phi.hpp`).
_rk_phi(z, erf, erfc) = quote
    $z < -37.5 ? 0.0 : ($z < -5.0 ? 0.5 * $erfc(-$z / sqrt(2.0)) :
        ($z > 8.25 ? 1.0 : 0.5 * (1.0 + $erf($z / sqrt(2.0)))))
end
# G(a) = a Phi((log a - mu) / sigma) - exp(mu + sigma^2 / 2) Phi((log a - mu) / sigma - sigma)
_rk_lnorm_G(a, mu, sigma, erf, erfc) = quote
    $a <= 0.0 ? 0.0 : let z = (log($a) - $mu) / $sigma
        $a * $(_rk_phi(:z, erf, erfc)) -
            exp($mu + 0.5 * $sigma * $sigma) * $(_rk_phi(:(z - $sigma), erf, erfc))
    end
end
_rk_lnorm_F(x, mu, sigma, erf, erfc) = :($(_rk_lnorm_G(x, mu, sigma, erf, erfc)) -
    $(_rk_lnorm_G(:($x - 1.0), mu, sigma, erf, erfc)))
# P(delay = d | delay < D)
_rk_censored_lognormal_mass(d, mu, sigma, D, erf, erfc) = :(
    ($(_rk_lnorm_F(:($d + 1.0), mu, sigma, erf, erfc)) - $(_rk_lnorm_F(:($d + 0.0), mu, sigma, erf, erfc))) /
        $(_rk_lnorm_F(:($D + 0.0), mu, sigma, erf, erfc)))

function _rk_normal_leaves!(bindings, entry)
    erf, erfc = Symbol(entry, :_erf), Symbol(entry, :_erfc)
    push!(bindings, erf => SpecialFunctions.erf, erfc => SpecialFunctions.erfc)
    erf, erfc
end

function _rk_callable_source!(definitions, bindings, entry, ::typeof(censored_lognormal_mass))
    erf, erfc = _rk_normal_leaves!(bindings, entry)
    push!(definitions, :(ReactiveKernels.@kernel $entry(d, mu, sigma, D) = begin
        mass = $(_rk_censored_lognormal_mass(:d, :mu, :sigma, :D, erf, erfc))
        return mass
    end))
    :done
end

# ── observation families, one row's log density ──
# cases ~ NegBin(mean Y, variance Y + cluster^2 Y^2) on a row with observed == 1;
# Stan's neg_binomial_2_lpmf(n | mu, phi) with phi = 1 / cluster^2.
function _rk_observation_source!(definitions, bindings, entry, ::typeof(nb_cases))
    lgamma = Symbol(entry, :_loggamma)
    push!(bindings, lgamma => SpecialFunctions.loggamma)
    push!(definitions, :(ReactiveKernels.@kernel $entry(value, Y, cluster, observed) = begin
        lp = observed == 1 ? let phi = 1.0 / (cluster * cluster)
            $lgamma(value + phi) - $lgamma(value + 1.0) - $lgamma(phi) +
                (value == 0 ? 0.0 : value * log(Y)) - phi * log1p(Y / phi) - value * log(Y + phi)
        end : 0.0
        return lp
    end))
    :done
end

# linelist delays, right-truncated at each event's window
function _rk_observation_source!(definitions, bindings, entry, ::typeof(censored_delay))
    erf, erfc = _rk_normal_leaves!(bindings, entry)
    push!(definitions, :(ReactiveKernels.@kernel $entry(value, mu, sigma, window) = begin
        lp = log($(_rk_censored_lognormal_mass(:value, :mu, :sigma, :window, erf, erfc)))
        return lp
    end))
    :done
end
