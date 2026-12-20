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
# argument types, so RK lowers only the arm a call takes. A call with keywords
# (`renewal(...; pop)`, `renewal(...; infect)`) is its own signature: one
# `::Val{N}, ::Val{(:pop,)}` method, whose entry takes the keyword's value as
# its last port.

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
# Each day's `pressure` is R times its force of infection: the new infections of
# the plain renewal. With a pool (`pop`) the scan carries the susceptibles left,
# `S`, and a day infects `S * (1 - exp(-pressure / pop))` of them, as Stan's
# `infections_from` and `pool_after` do. With a rule (`infect`) it carries the
# infections so far, the past's included, and the model's own function turns a
# day's pressure into its infections. One template per shape gives all three:
# `law` (`:plain`, `:pool` or `:rule`) adds the port, the carry and the day.
#
# A pool of `Inf` is no pool: its share is 0 and its susceptibles are counted as
# 0, so the arm a day does not take stays finite (JAX evaluates both arms of a
# branch, and their derivatives).
_rk_unlimited(pop) = :(isinf($pop))
_rk_pool_start(pop, seeded) = :($(_rk_unlimited(pop)) ? 0.0 :
    let rest = $pop - $seeded
        rest > 0.0 ? rest : 0.0
    end)
_rk_pool_share(pressure, pop) = :($(_rk_unlimited(pop)) ? 0.0 :
    let x = $pressure / $pop
        x > 0.0 ? x : 0.0
    end)
# A day out of a pool with `left` susceptibles: its `share` and `infections`;
# `left * exp(-share)` are left after it.
_rk_pooled_day(pressure, left, pop) = (
    :(share = $(_rk_pool_share(pressure, pop))),
    :(infections = $(_rk_unlimited(pop)) ? $(_rk_clamp_infections(pressure)) :
        $left * -expm1(-share)),
)

# What the scan carries into day 1: the susceptibles left of the pool, the
# infections so far, or nothing.
_rk_law_start(law, pop, seeded) = law === :pool ? _rk_pool_start(pop, seeded) : law === :rule ? seeded : 0
# A day under the law: the statements that bind its `infections`, and the carry
# after it. `rule` is the call of the model's function.
_rk_law_day(law, pressure, carry, pop, rule) =
    law === :pool ? (_rk_pooled_day(pressure, carry, pop), :($carry * exp(-share))) :
    law === :rule ? ((:(infections = $rule),), :($carry + infections)) :
    ((:(infections = $(_rk_clamp_infections(pressure))),), carry)

# one population: `kernel` is the generation-interval mass at lag `s`; the
# vector form reads G off the masses, the function form takes it
_rk_renewal_one(name, ports, kernel, law) = let (day, after) =
        _rk_law_day(law, :pressure, :S, :pop, :(infect(pressure, S, t)))
    :(ReactiveKernels.@kernel $name($(ports...)) = begin
        H = length(past)
        $((:G in ports ? () : (:(G = length($(first(ports)))),))...)
        S0 = $(_rk_law_start(law, :pop, :(sum(past))))
        path = ReactiveKernels.scan(R, eachindex(R); init = S0, history = past) do S, Rt, t, earlier
            force = sum($kernel * earlier[H + t - s] for s in 1:min(G, H + t - 1); init = 0.0)
            pressure = Rt * force
            $(day...)
            ($after, infections)
        end
        I = path[(H + 1):end]
        return I
    end)
end

# A day starts with all P origin contributions (none for independent
# patches). Then each patch writes its incidence and, for a pool or a rule,
# its new state. A single numeric history works in both native and JAX scans.
# The H seeded days contain only incidence, in day order.
_rk_incidence(offset, g, stride) = :($offset + origins + ($g - 1) * $stride + 1)
_rk_origin(q) = :(earlier[offset + $q])
_rk_own_pressure(force) = :(R[(g - 1) * T + t] * $force)
# patch g's pool: its own, or the one size of all
_rk_pool_of(g) = :(pop[length(pop) == 1 ? 1 : $g])

function _rk_renewal_patches(name, ports, mix, law)
    stride = law === :plain ? 1 : 2
    lag = :(earlier[s >= t ? (H + t - s - 1) * P + g :
        $(_rk_incidence(:(offset - s * width), :g, stride))])
    force = :(sum(gen_pmf[s] * $lag for s in 1:min(G, H + t - 1); init = 0.0))
    pressure = mix === :independent ? _rk_own_pressure(force) :
        mix === :coupled ? _rk_own_pressure(RK_COUPLED_FORCE) : RK_REDISTRIBUTED_PRESSURE

    day, after = _rk_law_day(law, :pressure, :left, :pool, :(infect(pressure, left, t, g)))
    pool = law === :pool ? (:(pool = $(_rk_pool_of(:g))),) : ()
    start = law === :plain ? () : (:(S0 = plate(1:P) do g
        $(pool...)
        $(_rk_law_start(law, :pool, :(sum(past[h, g] for h in 1:H; init = 0.0))))
    end),)
    # Carry the updated state just one step to write it beside its incidence.
    left = law === :plain ? () : (:(left = t == 1 ? S0[g] : earlier[H * P + cell - width + 1]),)
    step = :(( $(law === :plain ? 0.0 : after), infections ))
    for binding in reverse((:(pressure = $pressure), left..., pool..., day...))
        step = :(let $binding
            $step
        end)
    end
    if law !== :plain
        step = :(isodd(slot - origins) ? $step : (0.0, carry))
    end
    if mix !== :independent
        contribution = mix === :coupled ? force : _rk_own_pressure(force)
        step = :(slot <= P ? (0.0, $contribution) : $step)
    end

    :(ReactiveKernels.@kernel $name($(ports...)) = begin
        H = size(past, 1)
        P = size(past, 2)
        T = div(length(R), P)
        G = length(gen_pmf)
        origins = $(mix === :independent ? 0 : :P)
        width = origins + $stride * P
        seeds = vec(permutedims(past))
        $(start...)
        path = ReactiveKernels.scan(1:(T * width); init = 0.0, history = seeds) do carry, cell, earlier
            t = div(cell - 1, width) + 1
            offset = H * P + (t - 1) * width
            slot = cell - (t - 1) * width
            g = slot <= origins ? slot : div(slot - origins - 1, $stride) + 1
            result = $step
            (result[1], result[2])
        end
        I = plate(1:(T * P)) do i
            g = div(i - 1, T) + 1
            t = i - (g - 1) * T
            path[$(_rk_incidence(:(H * P + (t - 1) * width), :g, stride))]
        end
        return I
    end)
end

# coupled patches: I[t, g] = R[t, g] * sum_h K[g, h] * sum_s gen[s] * I[t - s, h]
const RK_COUPLED_FORCE = :(sum(K[g, h] * $(_rk_origin(:h)) for h in 1:P; init = 0.0))

# The four shapes under one law; a pool or a rule is each graph's last port.
_rk_renewals(prefix, law, port...) = (
    _rk_renewal_one(Symbol(prefix, :_one), (:gen_pmf, :R, :past, port...), :(gen_pmf[s]), law),
    # the generation interval as a function of the lag s = 1 .. G
    _rk_renewal_one(Symbol(prefix, :_function), (:gen, :R, :past, :G, port...), :(gen(s)), law),
    # independent patches: I[t, g] = R[t, g] * sum_s gen[s] * I[t - s, g]
    _rk_renewal_patches(Symbol(prefix, :_independent), (:gen_pmf, :R, :past, port...),
        :independent, law),
    _rk_renewal_patches(Symbol(prefix, :_patches), (:gen_pmf, :R, :past, :K, port...),
        :coupled, law),
)
const RK_RENEWAL = _rk_renewals(:epirenewal_renewal, :plain)
# with a finite susceptible pool (`renewal(...; pop)`)
const RK_POOLED_RENEWAL = _rk_renewals(:epirenewal_pooled, :pool, :pop)
# with the model's own rule for a day's infections (`renewal(...; infect)`)
const RK_RULED_RENEWAL = _rk_renewals(:epirenewal_ruled, :rule, :infect)

# ── redistributed_renewal: each origin's transmission, a share of it exported ──
# Patch q generates R[t, q] * force[q] with its own R; a share share[t, q] of it
# leaves along column q of `flows`. Patch g keeps its own less what it exports
# (out[g] = sum_p flows[p, g]) and receives each origin's exports:
#     y[g] = (1 - share[t, g] * out[g]) * gen_g + sum_q flows[g, q] * share[t, q] * gen_q,
# as Stan's `redistributed_renewal` adds them. The share arrives patch by patch
# (T × P read column by column, like R), as `export_share`: `share` is the pool's
# daily share in `_rk_pooled_day`.
_rk_export_share(q) = :(export_share[($q - 1) * T + t])
const RK_REDISTRIBUTED_PRESSURE = :(
    (1.0 - $(_rk_export_share(:g)) * sum(flows[p, g] for p in 1:P; init = 0.0)) * $(_rk_origin(:g)) +
        sum(flows[g, q] * $(_rk_export_share(:q)) * $(_rk_origin(:q)) for q in 1:P; init = 0.0))
const RK_REDISTRIBUTED = Dict(name => _rk_renewal_patches(name,
        (:gen_pmf, :R, :past, :flows, :export_share, port...), :redistributed, law)
    for (name, law, port) in ((:epirenewal_redistributed, :plain, ()),
        (:epirenewal_pooled_redistributed, :pool, (:pop,)),
        (:epirenewal_ruled_redistributed, :rule, (:infect,))))

# ── delay: Y[t] = sum_{d = 0}^{D - 1} pmf[d] * I[t - d] ──
# Day s is `I[s]` from day 1 on and `past[H + s]` before, as Stan's `at_day`
# reads it; days before the past contribute nothing (the sum stops there).
_rk_at_day(I, past, s) = :($s >= 1 ? $I[$s] : $past[H + $s])
_rk_at_day(I, past, s, g) = :($s >= 1 ? $I[($g - 1) * T + $s] : $past[H + $s, $g])
# one population: `kernel` is the delay mass at lag `d`; the vector form reads D
# off the masses, the function form takes it. Without a `past` port the series
# has no history before day 1, and the sum stops there.
_rk_delay_one(name, ports, kernel) = let past = :past in ports
    :(ReactiveKernels.@kernel $name($(ports...)) = begin
        $((past ? (:(H = length(past)),) : ())...)
        $((:D in ports ? () : (:(D = length(pmf)),))...)
        Y = plate(eachindex(I)) do t
            sum($kernel * $(past ? _rk_at_day(:I, :past, :(t - d)) : :(I[t - d]))
                for d in 0:min(D - 1, $(past ? :(H + t - 1) : :(t - 1))); init = 0.0)
        end
        return Y
    end)
end
# several patches, the long vector patch by patch: a `past` port's columns say
# how many patches it holds and its rows how far back each history reaches;
# without one, a `T` port gives the days per patch and the sum stops at day 1.
_rk_delay_patches(name, ports, kernel) = let past = :past in ports
    :(ReactiveKernels.@kernel $name($(ports...)) = begin
        $((past ? (:(H = size(past, 1)), :(P = size(past, 2)), :(T = div(length(I), P))) : ())...)
        $((:D in ports ? () : (:(D = length(pmf)),))...)
        Y = plate(eachindex(I)) do j
            g = div(j - 1, T) + 1
            t = j - (g - 1) * T
            sum($kernel * $(past ? _rk_at_day(:I, :past, :(t - d), :g) : :(I[(g - 1) * T + t - d]))
                for d in 0:min(D - 1, $(past ? :(H + t - 1) : :(t - 1))); init = 0.0)
        end
        return Y
    end)
end
const RK_DELAY = (
    _rk_delay_one(:epirenewal_delay_one, (:pmf, :I, :past), :(pmf[d + 1])),
    # the delay distribution as a function of the lag d = 0 .. D - 1
    _rk_delay_one(:epirenewal_delay_function, (:pmf, :I, :past, :D), :(pmf(d))),
    # no history before day 1
    _rk_delay_one(:epirenewal_delay_nopast, (:pmf, :I), :(pmf[d + 1])),
    _rk_delay_one(:epirenewal_delay_nopast_function, (:pmf, :I, :D), :(pmf(d))),
    # several patches, each delayed on its own; rows patch by patch
    _rk_delay_patches(:epirenewal_delay_patches, (:pmf, :I, :past), :(pmf[d + 1])),
    _rk_delay_patches(:epirenewal_delay_patches_function, (:pmf, :I, :past, :D), :(pmf(d))),
    # several patches with no history before day 1 (a T × P series says how many)
    _rk_delay_patches(:epirenewal_delay_patches_nopast, (:pmf, :I, :T), :(pmf[d + 1])),
    _rk_delay_patches(:epirenewal_delay_patches_nopast_function, (:pmf, :I, :T, :D), :(pmf(d))),
)

# ── the operators' entries ──
# A patch form's series (R, or I for `delay`) is its long vector, patch by
# patch, or the T × P matrix that vector reads, patch g in column g. The graphs
# read the long vector; a matrix series gets its result back T × P. Both are
# decided by the argument type. Check the count while the column boundaries
# still exist, even if the history has no rows. A vector has no width to check.
function _rk_checked_series(x, expected, actual, label, unit="columns")
    :(typeof($x) <: AbstractMatrix ?
        ($actual == $expected ? vec($x) :
            throw(ArgumentError(string($label, $expected, $(" $unit, got "), $actual)))) : $x)
end
_rk_long_series(x) = :(typeof($x) <: AbstractMatrix ? vec($x) : $x)
# The third delay argument can also be the integer lag count for a do body.
_rk_history_series(x) = :(typeof(past) <: AbstractMatrix ?
    $(_rk_checked_series(x, :(size($x, 2)), :(size(past, 2)), "EpiRenewal: past must have ")) :
    $(_rk_long_series(x)))
_rk_seed_series() = _rk_checked_series(:R, :(size(R, 2)), :(length(log_I0)),
    "EpiRenewal.seeded_history: log_I0 must have ", "seeds")
# With a matrix R, both inputs must match R. A bad history must not make
# a correctly shaped share look wrong when RK evaluates that input first.
_rk_share_series() = _rk_checked_series(:share,
    :(typeof(R) <: AbstractMatrix ? size(R, 2) : size(past, 2)), :(size(share, 2)),
    "EpiRenewal.redistributed_renewal: share must have ")
_rk_shaped_series(flat, like) = :(typeof($like) <: AbstractMatrix ?
    reshape($flat, size($like, 1), size($like, 2)) : $flat)
# A T × P series is several patches. Beside one population's past (a vector)
# or one seed (a number) it has no reading: Stan has no such overload, and the
# RK arm refuses it rather than read the matrix as one long series.
_rk_refuse_series(op, series, wanted) = :(throw(ArgumentError($(
    "EpiRenewal.$op: `$series` is a T × P matrix (several patches, patch g in column g), " *
    "so $wanted"))))
const _RK_PATCH_PAST = "`past` must be their H × P matrix of histories, not one population's vector"
const _RK_PATCH_DELAY_PAST = _RK_PATCH_PAST *
    "; with nothing before day 1, leave `past` out and each patch is delayed from its own day 1"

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
        flat = typeof(log_I0) <: Number && typeof(R) <: AbstractMatrix ?
            $(_rk_refuse_series(:seeded_history, :R, "the seeds must be one per patch, a vector, not one number")) :
            epirenewal_seeded_history(vcat(log_I0), $(_rk_seed_series()), gen_pmf, H)
        past = typeof(log_I0) <: Number ? flat : reshape(flat, H, length(log_I0))
        return past
    end))
    :done
end

# The renewal entries under each law. BRM passes the law's keyword as the
# entry's last port (`port`). A patch form reads one pool per patch, or one size
# for all (`vcat` of a number is its one-element vector, as `seeded_history`'s
# seeds are), and calls the rule with the patch number as well.
_rk_patch_port(port) = port === :pop ? :(vcat(pop)) : port
_rk_renewal_graphs(port...) = port === () ? (RK_RENEWAL, :epirenewal_renewal) :
    port === (:pop,) ? (RK_POOLED_RENEWAL, :epirenewal_pooled) : (RK_RULED_RENEWAL, :epirenewal_ruled)

# `renewal(gen_pmf, R, past)`: one population, or (a matrix `past`)
# independent patches
function _rk_renewal_three!(definitions, entry, port...)
    graphs, prefix = _rk_renewal_graphs(port...)
    append!(definitions, graphs)
    push!(definitions, :(ReactiveKernels.@kernel $entry(gen_pmf, R, past, $(port...)) = begin
        series = $(_rk_history_series(:R))
        flat = typeof(past) <: AbstractMatrix ?
            $(Symbol(prefix, :_independent))(gen_pmf, series, past, $(_rk_patch_port.(port)...)) :
            typeof(R) <: AbstractMatrix ? $(_rk_refuse_series(:renewal, :R, _RK_PATCH_PAST)) :
            $(Symbol(prefix, :_one))(gen_pmf, R, past, $(port...))
        I = $(_rk_shaped_series(:flat, :R))
        return I
    end))
    :done
end
# `renewal(R, past, G) do s ... end` (a matrix `past`: coupled patches,
# `renewal(gen_pmf, R, past, K)`)
function _rk_renewal_four!(definitions, entry, port...)
    graphs, prefix = _rk_renewal_graphs(port...)
    append!(definitions, graphs)
    push!(definitions, :(ReactiveKernels.@kernel $entry(gen, R, past, extra, $(port...)) = begin
        series = $(_rk_history_series(:R))
        flat = typeof(past) <: AbstractMatrix ?
            $(Symbol(prefix, :_patches))(gen, series, past, extra, $(_rk_patch_port.(port)...)) :
            typeof(R) <: AbstractMatrix ? $(_rk_refuse_series(:renewal, :R, _RK_PATCH_PAST)) :
            $(Symbol(prefix, :_function))(gen, R, past, extra, $(port...))
        I = $(_rk_shaped_series(:flat, :R))
        return I
    end))
    :done
end
# `redistributed_renewal(gen_pmf, R, past, flows, share)`; `share` a row vector
# or a T × P matrix (`vec` reads it patch by patch), and `R` too, its T × P
# result then T × P
function _rk_redistributed_five!(definitions, entry, port...)
    name = port === () ? :epirenewal_redistributed :
        port === (:pop,) ? :epirenewal_pooled_redistributed : :epirenewal_ruled_redistributed
    push!(definitions, RK_REDISTRIBUTED[name])
    push!(definitions, :(ReactiveKernels.@kernel $entry(gen_pmf, R, past, flows, share, $(port...)) = begin
        flat = $name(gen_pmf, $(_rk_history_series(:R)), past, flows, $(_rk_share_series()),
            $(_rk_patch_port.(port)...))
        I = $(_rk_shaped_series(:flat, :R))
        return I
    end))
    :done
end
_rk_callable_source!(definitions, bindings, entry, ::typeof(renewal), ::Val{3}) =
    _rk_renewal_three!(definitions, entry)
_rk_callable_source!(definitions, bindings, entry, ::typeof(renewal), ::Val{4}) =
    _rk_renewal_four!(definitions, entry)
_rk_callable_source!(definitions, bindings, entry, ::typeof(redistributed_renewal), ::Val{5}) =
    _rk_redistributed_five!(definitions, entry)
const _RK_LAW = Union{Val{(:pop,)},Val{(:infect,)}}
_rk_law_port(::Val{K}) where {K} = only(K)
_rk_callable_source!(definitions, bindings, entry, ::typeof(renewal), ::Val{3}, law::_RK_LAW) =
    _rk_renewal_three!(definitions, entry, _rk_law_port(law))
_rk_callable_source!(definitions, bindings, entry, ::typeof(renewal), ::Val{4}, law::_RK_LAW) =
    _rk_renewal_four!(definitions, entry, _rk_law_port(law))
_rk_callable_source!(definitions, bindings, entry, ::typeof(redistributed_renewal), ::Val{5}, law::_RK_LAW) =
    _rk_redistributed_five!(definitions, entry, _rk_law_port(law))
# A day follows one law: a pool beside a rule is refused.
_rk_callable_source!(definitions, bindings, entry, f::Union{typeof(renewal),typeof(redistributed_renewal)},
                     ::Val, ::Val{(:infect, :pop)}) = throw(ArgumentError(
    "EpiRenewal.$(nameof(f)): `pop` and `infect` both say how a day's pressure becomes infections; " *
    "pass one, and let the `infect` rule read the population itself"))

# `delay(pmf, I)`: one population, or (a T × P `I`) several patches, with no
# history before day 1
function _rk_callable_source!(definitions, bindings, entry, ::typeof(delay), ::Val{2})
    append!(definitions, RK_DELAY)
    push!(definitions, :(ReactiveKernels.@kernel $entry(pmf, I) = begin
        series = $(_rk_long_series(:I))
        flat = typeof(I) <: AbstractMatrix ? epirenewal_delay_patches_nopast(pmf, series, size(I, 1)) :
            epirenewal_delay_nopast(pmf, I)
        Y = $(_rk_shaped_series(:flat, :I))
        return Y
    end))
    :done
end
# `delay(pmf, I, past)`, one population or (a matrix `past`) several patches;
# `delay(I, D) do d ... end` (the third port an integer `D`, not a past): one
# population, or (a T × P `I`) several patches, with no history before day 1
function _rk_callable_source!(definitions, bindings, entry, ::typeof(delay), ::Val{3})
    append!(definitions, RK_DELAY)
    push!(definitions, :(ReactiveKernels.@kernel $entry(pmf, I, past) = begin
        series = $(_rk_history_series(:I))
        flat = typeof(past) <: Integer ?
            (typeof(I) <: AbstractMatrix ? epirenewal_delay_patches_nopast_function(pmf, series, size(I, 1), past) :
                epirenewal_delay_nopast_function(pmf, I, past)) :
            typeof(past) <: AbstractMatrix ? epirenewal_delay_patches(pmf, series, past) :
            typeof(I) <: AbstractMatrix ? $(_rk_refuse_series(:delay, :I, _RK_PATCH_DELAY_PAST)) :
            epirenewal_delay_one(pmf, I, past)
        Y = $(_rk_shaped_series(:flat, :I))
        return Y
    end))
    :done
end
# `delay(I, past, D) do d ... end`
function _rk_callable_source!(definitions, bindings, entry, ::typeof(delay), ::Val{4})
    append!(definitions, RK_DELAY)
    push!(definitions, :(ReactiveKernels.@kernel $entry(pmf, I, past, D) = begin
        series = $(_rk_history_series(:I))
        flat = typeof(past) <: AbstractMatrix ? epirenewal_delay_patches_function(pmf, series, past, D) :
            typeof(I) <: AbstractMatrix ? $(_rk_refuse_series(:delay, :I, _RK_PATCH_DELAY_PAST)) :
            epirenewal_delay_function(pmf, I, past, D)
        Y = $(_rk_shaped_series(:flat, :I))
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

# ── convolve_delays: the distribution of the sum of two delays ──
# At entry k the contributing indices of a run from 1 + max(0, k - B) to min(k, A).
# Shift that interval to start at 1 and bound its width by the shorter vector for JAX.
# This visits just the overlapping lags in either argument order.
const RK_CONVOLVE_DELAYS = :(ReactiveKernels.@kernel epirenewal_convolve_delays(a, b, K) = begin
    A = length(a)
    B = length(b)
    width = min(A, B)
    out = plate(1:K) do k
        offset = max(0, k - B)
        n = min(k, A) - offset
        sum(a[offset + i] * b[k - offset - i + 1] for i in 1:min(n, width); init = 0.0)
    end
    return out
end)
function _rk_callable_source!(definitions, bindings, entry, ::typeof(convolve_delays), ::Val{2})
    push!(definitions, RK_CONVOLVE_DELAYS)
    push!(definitions, :(ReactiveKernels.@kernel $entry(a, b) = begin
        out = epirenewal_convolve_delays(a, b, length(a) + length(b) - 1)
        return out
    end))
    :done
end
function _rk_callable_source!(definitions, bindings, entry, ::typeof(convolve_delays), ::Val{2}, ::Val{(:D,)})
    push!(definitions, RK_CONVOLVE_DELAYS)
    push!(definitions, :(ReactiveKernels.@kernel $entry(a, b, D) = begin
        K = D > 0 ? D : length(a) + length(b) - 1
        kept = epirenewal_convolve_delays(a, b, K)
        total = D > 0 ? sum(kept) : 1.0
        out = plate(1:K) do k
            kept[k] / total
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
