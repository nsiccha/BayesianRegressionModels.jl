"""
    EpiRenewal

An example package on top of BayesianRegressionModels.jl: the mechanics of a
renewal-equation epidemic model as operators for `@brm` top-level assignments.
BayesianRegressionModels knows nothing about epidemics; the statistical parts of a
model stay formula lines (`log_R ~ 1 + rw(time)`), and this package supplies what
sits between the reproduction number and the counts:

    past = seeded_history(log_I0, exp.(log_R), gen_pmf, 14)   # infections before day 1
    I    = renewal(gen_pmf, exp.(log_R), past)                # I[t] = R[t] * sum_s gen[s] * I[t - s]
                                                             # (`; pop = N`: out of a finite pool)
                                                             # (`; infect = (x, used, day) -> …`: the
                                                             #  model's own rule for a day's infections)
                                                             # (patches exporting a share of what they
                                                             #  generate: `redistributed_renewal`)
    Y    = delay(delay_pmf, I, past)                         # Y[t] = sum_d pmf[d] * I[t - d]
    cases ~ nb_cases(Y, cluster, observed)

A series that has nothing before its first day leaves the past out:
`delay(delay_pmf, I)` (and `delay(I, D) do d … end`) is the same sum with no
history, `I[t - d]` counting only from day 1.

Every operator takes its kernel FIRST, as a data vector or as a function, so a
`do` block works and its body may read sampled parameters:

    Y = delay(I, past, 15) do d
        censored_lognormal_mass(d, mu_delay, sigma_delay, 15)
    end

The operators are Stan functions (`StanBlocks.@deffun`); a model that uses them
is built with `SBBRMI(model; mod=@__MODULE__)` from a module that has
`using EpiRenewal`. `RKBRMI(model)` builds the same model on ReactiveKernels:
`src/rk.jl` supplies each operator and family as an RK graph.

## The row-order contract

The operators see plain vectors, so the frame has to be laid out the way they
read it: **one row per (group, day), ordered by group and then by day, every
group covering the same equally spaced days.** [`epi_frame`](@ref) sorts a table
into that order and refuses one that cannot satisfy it. With several groups
("patches") a row vector is read as a `T × P` matrix, patch `g` in column `g`.

A model that keeps its per-patch series as `T × P` matrices passes that matrix
instead (`R` to `seeded_history`, `renewal` and `redistributed_renewal`, `I` to
`delay`), and a `T × P` series gives a `T × P` result:

    I = renewal(gen_pmf, R_patch, past; pop = N)   # R_patch T × P in, T × P out
    Y = delay(delay_pmf, I, past)                  # T × P
    Z = delay(delay_pmf, I)                        # T × P, each patch from its own day 1

A `T × P` series pairs with an `H × P` past (or, for `delay`, none) and one seed
per patch; beside one population's past vector or seed number it is refused.

## Two delays in a row

`convolve_delays(a, b)` returns all `length(a) + length(b) - 1` daily masses
of the sum of two independent delays. Its first lag is the sum of their
first lags. A positive `D` in `convolve_delays(a, b; D)` keeps the first `D`
entries and renormalises them. The default `D = 0` keeps the full distribution.
"""
module EpiRenewal

using StanBlocks
using BayesianRegressionModels: BayesianRegressionModels, censored_pmf
using Distributions: UnivariateDistribution, cdf
using Statistics: mean

export censored_pmf, epi_frame
export growth_rate, seeded_history, renewal, redistributed_renewal, delay, gravity, per_patch
export censored_lognormal_mass, nb_cases, censored_delay, convolve_delays

# ── Julia side ────────────────────────────────────────────────────────────────

# `censored_pmf` is BayesianRegressionModels' (re-exported above): the closed
# form for a LogNormal, Gamma or Weibull delay, with sampled parameters too.
# For any other continuous delay this method computes the same masses by a
# midpoint quadrature of the primary event over its day.
"""
    censored_pmf(dist; D, drop_zero=false, nq=400)

Daily probability masses of a continuous delay `dist` that has no closed form
in BayesianRegressionModels' [`censored_pmf`](@ref BayesianRegressionModels.censored_pmf)
(which serves `LogNormal`, `Gamma` and `Weibull`), when both ends are only
known to the day: `p_d = P(d <= P + T < d + 1 | P + T < D)` for `d = 0, …, D - 1`,
with `P ~ Uniform(0, 1)` the time of the first event within its day and
`T ~ dist`, by an `nq`-point midpoint quadrature over `P`. `drop_zero=true`
removes lag 0 and renormalises (a generation interval: nobody infects on the
day of their own infection).
"""
function BayesianRegressionModels.censored_pmf(dist::UnivariateDistribution; D::Integer,
                                               drop_zero::Bool=false, nq::Integer=400)
    D >= 1 || throw(ArgumentError("censored_pmf: `D` must be at least 1, got $D"))
    midpoints = ((1:nq) .- 0.5) ./ nq
    F(x) = mean(cdf(dist, max(x - p, 0.0)) for p in midpoints)        # P(P + T < x)
    pmf = [(F(d) - F(d - 1)) / F(D) for d in 1:D]
    drop_zero ? pmf[2:end] ./ sum(pmf[2:end]) : pmf
end

"""
    epi_frame(rows::NamedTuple; time::Symbol, by=nothing) -> NamedTuple

Sort the row columns of `rows` into the order the operators read — by `by`
(if given), then by `time` — and check the row-order contract: equal-length
columns, no duplicated `(by, time)` cell, every group covering the same days,
and equally spaced days. Anything else is an error that names the offending
group or day; a gap is never filled in silently.

Shared fields that are not one-per-row (a generation-interval vector, a distance
matrix) do not belong in `rows`; `merge` them into the result.
"""
function epi_frame(rows::NamedTuple; time::Symbol, by::Union{Nothing,Symbol}=nothing)
    haskey(rows, time) || throw(ArgumentError("epi_frame: no column `$time`; columns are $(keys(rows))"))
    isnothing(by) || haskey(rows, by) || throw(ArgumentError("epi_frame: no column `$by`; columns are $(keys(rows))"))
    n = length(rows[time])
    for (name, column) in pairs(rows)
        column isa AbstractVector && length(column) == n || throw(ArgumentError(
            "epi_frame: column `$name` is not a vector with one entry per row ($n rows); " *
            "merge shared fields in after `epi_frame`"))
    end
    groups = isnothing(by) ? fill(1, n) : rows[by]
    order = sortperm(collect(zip(groups, rows[time])))
    sorted_groups, sorted_times = groups[order], rows[time][order]
    for i in 2:n
        (sorted_groups[i], sorted_times[i]) == (sorted_groups[i-1], sorted_times[i-1]) && throw(ArgumentError(
            "epi_frame: more than one row for " * (isnothing(by) ? "" : "`$by` = $(sorted_groups[i]), ") *
            "`$time` = $(sorted_times[i])"))
    end
    days = sort!(unique(sorted_times))
    steps = unique(diff(days))
    length(steps) <= 1 || throw(ArgumentError(
        "epi_frame: `$time` is not equally spaced (steps $(steps)); the renewal recursion needs every day"))
    for group in unique(sorted_groups)
        mine = sorted_times[sorted_groups .== group]
        mine == days || throw(ArgumentError(
            "epi_frame: " * (isnothing(by) ? "the frame" : "`$by` = $group") * " does not cover the same " *
            "`$time` values as the rest (missing: $(setdiff(days, mine)))"))
    end
    NamedTuple{keys(rows)}(Tuple(column[order] for column in values(rows)))
end

# ── Stan side: the operators and the observation families ─────────────────────

StanBlocks.@deffun begin
    clamp_between(x::real, lo::real, hi::real)::real = x < lo ? lo : (x > hi ? hi : x)

    # growth rate r implied by a reproduction number R (Euler–Lotka, two Newton steps from r = 0)
    growth_rate(R::real, gen_pmf::vector[G])::real = begin
        r = 0.0
        for iter in 1:2
            f = -1.0 / R
            df = 0.0
            for s in 1:G
                f += gen_pmf[s] * exp(-r * s)
                df -= s * gen_pmf[s] * exp(-r * s)
            end
            r = r - f / df
        end
        clamp_between(r, -2.0, 2.0)
    end

    # a path at day s: the path itself from day 1 on, its history before;
    # `past[h]` is day h - H, so `past[H]` is day 0; beyond the history it is 0
    at_day(x::vector[T], past::vector[H], s::int)::real =
        s >= 1 ? x[s] : (s + H >= 1 ? past[s + H] : 0.0)

    # ── seeding: infections before day 1 grow at the rate the first R implies ──
    # past[h] = exp(log_I0) * exp(r * (s - 1)) at day s = h - H
    seeded_history(log_I0::real, R::vector[T], gen_pmf::vector[G], H::int)::vector[H] = begin
        r = growth_rate(R[1], gen_pmf)
        past::vector[H]
        for h in 1:H
            past[h] = exp(log_I0) * exp(r * (h - H - 1))
        end
        past
    end
    # several patches: one seed per patch, R read as T × P (rows ordered by patch, then day)
    seeded_history(log_I0::vector[P], R::vector[N], gen_pmf::vector[G], H::int)::matrix[H, P] = begin
        T = N ÷ P
        past::matrix[H, P]
        for g in 1:P
            r = growth_rate(R[(g - 1) * T + 1], gen_pmf)
            for h in 1:H
                past[h, g] = exp(log_I0[g]) * exp(r * (h - H - 1))
            end
        end
        past
    end

    # ── a finite susceptible pool, `renewal(...; pop)` ──
    # A day's pressure x (R times its force of infection: the plain renewal's new
    # infections) infects S * (1 - exp(-x / pop)) of the S susceptibles left and
    # leaves S * exp(-x / pop): mass action (Reed–Frost), so R is the basic
    # reproduction number and S / pop scales it. `expm1` keeps a small share
    # exact. The pool starts at pop less the seeded past. `pop = Inf` is no pool:
    # the plain renewal, as is `no_pool`, the default.
    positive_part(x::real)::real = x > 0.0 ? x : 0.0
    pool_start(pop::real, seeded::real)::real = is_inf(pop) ? 0.0 : positive_part(pop - seeded)
    pool_share(pressure::real, pop::real)::real = is_inf(pop) ? 0.0 : positive_part(pressure / pop)
    infections_from(pressure::real, left::real, pop::real)::real =
        is_inf(pop) ? clamp_between(pressure, 0.0, 1e15) : left * -expm1(-pool_share(pressure, pop))
    pool_after(pressure::real, left::real, pop::real)::real = left * exp(-pool_share(pressure, pop))

    # ── the model's own rule, `renewal(...; infect)` ──
    # `infect(x, used, day)` turns a day's pressure x into that day's infections;
    # `used` is the infections so far, the seeded past included, and a patch form
    # passes the patch number fourth. Its value is taken as it is: no clamp.
    # `no_rule`, the default, leaves the day to `pop`. A day follows one law, so a
    # renewal carries one number: the susceptibles left, or the infections so far.
    no_rule(x::real, used::real, day::int)::real = x
    no_pool(pop::real)::real = pop
    # The pool of a population, or of patch g (its own, or the one size of all). A
    # population beside a rule has no method, so the model is refused when it is built.
    # Called where it is read: a local would carry a data pool as a parameter.
    pop_without_infect(infect, pop::typeof(no_pool))::real = positive_infinity()
    pop_without_infect(infect::typeof(no_rule), pop::real)::real = pop
    pop_without_infect(infect, pop::typeof(no_pool), g::int)::real = positive_infinity()
    pop_without_infect(infect::typeof(no_rule), pop::real, g::int)::real = pop
    pop_without_infect(infect::typeof(no_rule), pop::vector[P], g::int)::real = pop[g]
    carry_start(infect, pool::real, seeded::real)::real = seeded
    carry_start(infect::typeof(no_rule), pool::real, seeded::real)::real = pool_start(pool, seeded)
    day_infections(infect, x::real, carry::real, pool::real, day::int)::real = infect(x, carry, day)
    day_infections(infect::typeof(no_rule), x::real, carry::real, pool::real, day::int)::real = infections_from(x, carry, pool)
    day_infections(infect, x::real, carry::real, pool::real, day::int, g::int)::real = infect(x, carry, day, g)
    day_infections(infect::typeof(no_rule), x::real, carry::real, pool::real, day::int, g::int)::real = infections_from(x, carry, pool)
    carry_after(infect, x::real, carry::real, pool::real, infections::real)::real = carry + infections
    carry_after(infect::typeof(no_rule), x::real, carry::real, pool::real, infections::real)::real = pool_after(x, carry, pool)

    # ── renewal: I[t] = R[t] * sum_{s = 1}^{G} gen[s] * I[t - s] ──
    renewal(gen_pmf::vector[G], R::vector[T], past::vector[H]; pop = no_pool, infect = no_rule)::vector[T] = begin
        I::vector[T]
        S = carry_start(infect, pop_without_infect(infect, pop), sum(past))
        for t in 1:T
            force = 0.0
            for s in 1:G
                force += gen_pmf[s] * at_day(I, past, t - s)
            end
            I[t] = day_infections(infect, R[t] * force, S, pop_without_infect(infect, pop), t)
            S = carry_after(infect, R[t] * force, S, pop_without_infect(infect, pop), I[t])
        end
        I
    end
    # the generation interval as a function of the lag s = 1 .. G
    renewal(gen, R::vector[T], past::vector[H], G::int; pop = no_pool, infect = no_rule)::vector[T] = begin
        I::vector[T]
        S = carry_start(infect, pop_without_infect(infect, pop), sum(past))
        for t in 1:T
            force = 0.0
            for s in 1:G
                force += gen(s) * at_day(I, past, t - s)
            end
            I[t] = day_infections(infect, R[t] * force, S, pop_without_infect(infect, pop), t)
            S = carry_after(infect, R[t] * force, S, pop_without_infect(infect, pop), I[t])
        end
        I
    end
    # independent patches: I[t, g] = R[t, g] * sum_s gen[s] * I[t - s, g]
    renewal(gen_pmf::vector[G], R::vector[N], past::matrix[H, P]; pop = no_pool, infect = no_rule)::vector[N] = begin
        T = N ÷ P
        Rm = to_matrix(R, T, P)
        I::matrix[T, P]
        for g in 1:P
            S = carry_start(infect, pop_without_infect(infect, pop, g), sum(col(past, g)))
            for t in 1:T
                force = 0.0
                for s in 1:G
                    force += gen_pmf[s] * at_day(col(I, g), col(past, g), t - s)
                end
                I[t, g] = day_infections(infect, Rm[t, g] * force, S, pop_without_infect(infect, pop, g), t, g)
                S = carry_after(infect, Rm[t, g] * force, S, pop_without_infect(infect, pop, g), I[t, g])
            end
        end
        to_vector(I)
    end
    # coupled patches: I[t, g] = R[t, g] * sum_h K[g, h] * sum_s gen[s] * I[t - s, h]
    renewal(gen_pmf::vector[G], R::vector[N], past::matrix[H, P], K::matrix[P, P]; pop = no_pool, infect = no_rule)::vector[N] = begin
        T = N ÷ P
        Rm = to_matrix(R, T, P)
        I::matrix[T, P]
        force::vector[P]
        S::vector[P]
        for g in 1:P
            S[g] = carry_start(infect, pop_without_infect(infect, pop, g), sum(col(past, g)))
        end
        for t in 1:T
            for h in 1:P
                force[h] = 0.0
                for s in 1:G
                    force[h] += gen_pmf[s] * at_day(col(I, h), col(past, h), t - s)
                end
            end
            for g in 1:P
                mixed = 0.0
                for h in 1:P
                    mixed += K[g, h] * force[h]
                end
                I[t, g] = day_infections(infect, Rm[t, g] * mixed, S[g], pop_without_infect(infect, pop, g), t, g)
                S[g] = carry_after(infect, Rm[t, g] * mixed, S[g], pop_without_infect(infect, pop, g), I[t, g])
            end
        end
        to_vector(I)
    end

    # ── redistributed_renewal: each origin's transmission, a share of it exported ──
    # Patch q generates gen_q = R[t, q] * force[q] with its OWN R; a share share[t, q]
    # of it leaves along column q of `flows` (flows[p, q]: the part of q's exports
    # that lands in p), so patch p's pressure is
    #     y[p] = (1 - share[t, p] * out[p]) * gen_p + sum_q flows[p, q] * share[t, q] * gen_q,
    # out[q] = sum_p flows[p, q]. Transmission is moved, not created (sum_p y = sum_q gen_q)
    # and the diagonal of `flows` cancels. Each patch then draws from its own pool.
    # `share` is read as T × P, like R; a T × P matrix is taken as it is.
    redistributed_renewal(gen_pmf::vector[G], R::vector[N], past::matrix[H, P], flows::matrix[P, P],
                          share::vector[N]; pop = no_pool, infect = no_rule)::vector[N] = begin
        T = N ÷ P
        Rm = to_matrix(R, T, P)
        Em = to_matrix(share, T, P)
        I::matrix[T, P]
        generated::vector[P]
        out::vector[P]
        S::vector[P]
        for q in 1:P
            S[q] = carry_start(infect, pop_without_infect(infect, pop, q), sum(col(past, q)))
            out[q] = sum(col(flows, q))
        end
        for t in 1:T
            for q in 1:P
                force = 0.0
                for s in 1:G
                    force += gen_pmf[s] * at_day(col(I, q), col(past, q), t - s)
                end
                generated[q] = Rm[t, q] * force
            end
            for p in 1:P
                pressure = (1.0 - Em[t, p] * out[p]) * generated[p]
                for q in 1:P
                    pressure += flows[p, q] * Em[t, q] * generated[q]
                end
                I[t, p] = day_infections(infect, pressure, S[p], pop_without_infect(infect, pop, p), t, p)
                S[p] = carry_after(infect, pressure, S[p], pop_without_infect(infect, pop, p), I[t, p])
            end
        end
        to_vector(I)
    end
    redistributed_renewal(gen_pmf::vector[G], R::vector[N], past::matrix[H, P], flows::matrix[P, P],
                          share::matrix[T, P]; pop = no_pool, infect = no_rule)::vector[N] =
        redistributed_renewal(gen_pmf, R, past, flows, to_vector(share); pop = pop, infect = infect)

    # ── delay: Y[t] = sum_{d = 0}^{D - 1} pmf[d] * I[t - d] ──
    delay(pmf::vector[D], I::vector[T], past::vector[H])::vector[T] = begin
        Y::vector[T]
        for t in 1:T
            acc = 0.0
            for d in 0:(D - 1)
                acc += pmf[d + 1] * at_day(I, past, t - d)
            end
            Y[t] = acc
        end
        Y
    end
    # the delay distribution as a function of the lag d = 0 .. D - 1
    delay(pmf, I::vector[T], past::vector[H], D::int)::vector[T] = begin
        Y::vector[T]
        for t in 1:T
            acc = 0.0
            for d in 0:(D - 1)
                acc += pmf(d) * at_day(I, past, t - d)
            end
            Y[t] = acc
        end
        Y
    end
    # a series with no history before day 1: the two forms above with an empty past
    delay(pmf::vector[D], I::vector[T])::vector[T] = delay(pmf, I, rep_vector(0.0, 0))
    delay(pmf, I::vector[T], D::int)::vector[T] = delay(pmf, I, rep_vector(0.0, 0), D)
    # several patches, each delayed on its own
    delay(pmf::vector[D], I::vector[N], past::matrix[H, P])::vector[N] = begin
        T = N ÷ P
        Im = to_matrix(I, T, P)
        Y::matrix[T, P]
        for g in 1:P
            for t in 1:T
                acc = 0.0
                for d in 0:(D - 1)
                    acc += pmf[d + 1] * at_day(col(Im, g), col(past, g), t - d)
                end
                Y[t, g] = acc
            end
        end
        to_vector(Y)
    end
    delay(pmf, I::vector[N], past::matrix[H, P], D::int)::vector[N] = begin
        T = N ÷ P
        Im = to_matrix(I, T, P)
        Y::matrix[T, P]
        for g in 1:P
            for t in 1:T
                acc = 0.0
                for d in 0:(D - 1)
                    acc += pmf(d) * at_day(col(Im, g), col(past, g), t - d)
                end
                Y[t, g] = acc
            end
        end
        to_vector(Y)
    end

    # ── several patches, the series as a T × P matrix (patch g in column g) ──
    # The patch forms above with R (or I) given as the matrix their long vector
    # reads: `to_vector` of it is that vector, patch by patch, and the result
    # comes back T × P.
    seeded_history(log_I0::vector[P], R::matrix[T, P], gen_pmf::vector[G], H::int)::matrix[H, P] =
        seeded_history(log_I0, to_vector(R), gen_pmf, H)
    renewal(gen_pmf::vector[G], R::matrix[T, P], past::matrix[H, P]; pop = no_pool, infect = no_rule)::matrix[T, P] =
        to_matrix(renewal(gen_pmf, to_vector(R), past; pop = pop, infect = infect), T, P)
    renewal(gen_pmf::vector[G], R::matrix[T, P], past::matrix[H, P], K::matrix[P, P]; pop = no_pool, infect = no_rule)::matrix[T, P] =
        to_matrix(renewal(gen_pmf, to_vector(R), past, K; pop = pop, infect = infect), T, P)
    delay(pmf::vector[D], I::matrix[T, P], past::matrix[H, P])::matrix[T, P] =
        to_matrix(delay(pmf, to_vector(I), past), T, P)
    delay(pmf, I::matrix[T, P], past::matrix[H, P], D::int)::matrix[T, P] =
        to_matrix(delay(pmf, to_vector(I), past, D), T, P)
    # with nothing before day 1 the T × P series itself says how many patches it holds
    delay(pmf::vector[D], I::matrix[T, P])::matrix[T, P] = delay(pmf, I, rep_matrix(0.0, 0, P))
    delay(pmf, I::matrix[T, P], D::int)::matrix[T, P] = delay(pmf, I, rep_matrix(0.0, 0, P), D)
    redistributed_renewal(gen_pmf::vector[G], R::matrix[T, P], past::matrix[H, P], flows::matrix[P, P],
                          share::vector[N]; pop = no_pool, infect = no_rule)::matrix[T, P] =
        to_matrix(redistributed_renewal(gen_pmf, to_vector(R), past, flows, share; pop = pop, infect = infect), T, P)
    redistributed_renewal(gen_pmf::vector[G], R::matrix[T, P], past::matrix[H, P], flows::matrix[P, P],
                          share::matrix[T, P]; pop = no_pool, infect = no_rule)::matrix[T, P] =
        to_matrix(redistributed_renewal(gen_pmf, to_vector(R), past, flows, to_vector(share); pop = pop, infect = infect), T, P)

    # ── mixing between patches ──
    # gravity weights: K[g, h] is the share of patch g's infection pressure that comes from patch h;
    # `dist_flat` is the P × P distance matrix as a vector
    gravity(pop::vector[P], dist_flat::vector[PP], gamma::real)::matrix[P, P] = begin
        mean_pop = sum(pop) / P
        K::matrix[P, P]
        for g in 1:P
            total = 0.0
            for h in 1:P
                K[g, h] = g == h ? 1.0 : (pop[g] / mean_pop) * (pop[h] / mean_pop) / exp(gamma * log(dist_flat[g + (h - 1) * P]))
                total += K[g, h]
            end
            for h in 1:P
                K[g, h] = K[g, h] / total
            end
        end
        K
    end
    # a per-row predictor that is constant within a patch, as one value per patch
    # (`like` only supplies the number of patches)
    per_patch(x::vector[N], like::vector[P])::vector[P] = begin
        T = N ÷ P
        out::vector[P]
        for g in 1:P
            out[g] = x[(g - 1) * T + 1]
        end
        out
    end

    # ── convolve_delays: the distribution of the sum of two delays ──
    # Entries i and j contribute to entry i + j - 1. Beyond the full support the inner
    # range is empty. A data-only call uses the Julia method supplied by @juliacompat.
    @juliacompat convolve_delays(a::vector[A], b::vector[B]; D::int = 0)::vector[D > 0 ? D : A + B - 1] = begin
        K = D > 0 ? D : A + B - 1
        out::vector[K]
        for k in 1:K
            acc = 0.0
            for i in max(1, k - B + 1):min(k, A)
                acc += a[i] * b[k - i + 1]
            end
            out[k] = acc
        end
        D > 0 ? out / sum(out) : out
    end

    # ── delay distributions with both ends known to the day ──
    # F(x) = P(P + T < x) for P ~ Uniform(0, 1), T ~ LogNormal(mu, sigma), in closed form: G(x) - G(x - 1)
    lnorm_G(a::real, mu::real, sigma::real)::real =
        a <= 0.0 ? 0.0 : a * Phi((log(a) - mu) / sigma) - exp(mu + 0.5 * sigma * sigma) * Phi((log(a) - mu) / sigma - sigma)
    lnorm_F(x::real, mu::real, sigma::real)::real = lnorm_G(x, mu, sigma) - lnorm_G(x - 1.0, mu, sigma)
    # P(delay = d | delay < D): the daily mass `censored_pmf(LogNormal(mu, sigma); D)` has at lag d
    censored_lognormal_mass(d::int, mu::real, sigma::real, D::int)::real =
        (lnorm_F(d + 1.0, mu, sigma) - lnorm_F(d + 0.0, mu, sigma)) / lnorm_F(D + 0.0, mu, sigma)

    # ── observation family: negative-binomial counts on the rows marked observed ──
    # cases ~ NegBin(mean Y, variance Y + cluster^2 Y^2); a row with observed == 0 is not scored,
    # and the generator draws every row, so an unobserved row's draw is its forecast
    @lhs @lpxf nb_cases_lpmf(cases::int[N], Y::vector[N], cluster::real, observed::int[N])::real = begin
        lp = 0.0
        for i in 1:N
            if observed[i] == 1
                lp += neg_binomial_2_lpmf(cases[i], Y[i], 1.0 / (cluster * cluster))
            end
        end
        lp
    end
    nb_cases_lpmfs(cases::int[N], Y::vector[N], cluster::real, observed::int[N])::vector[N] = begin
        lp::vector[N]
        for i in 1:N
            lp[i] = observed[i] == 1 ? neg_binomial_2_lpmf(cases[i], Y[i], 1.0 / (cluster * cluster)) : 0.0
        end
        lp
    end
    nb_cases_rng(int[N], Y::vector[N], cluster::real, observed::int[N])::int[N] = begin
        out::int[N]
        for i in 1:N
            out[i] = neg_binomial_2_rng(Y[i], 1.0 / (cluster * cluster))
        end
        out
    end

    # ── observation family: linelist delays, right-truncated at each event's window ──
    @lhs @lpxf censored_delay_lpmf(d::int[N], mu::real, sigma::real, window::int[N])::real = begin
        lp = 0.0
        for j in 1:N
            lp += log(censored_lognormal_mass(d[j], mu, sigma, window[j]))
        end
        lp
    end
    censored_delay_lpmfs(d::int[N], mu::real, sigma::real, window::int[N])::vector[N] = begin
        lp::vector[N]
        for j in 1:N
            lp[j] = log(censored_lognormal_mass(d[j], mu, sigma, window[j]))
        end
        lp
    end
    censored_delay_rng(int[N], mu::real, sigma::real, window::int[N])::int[N] = begin
        out::int[N]
        for j in 1:N
            W = window[j]
            probs::vector[W]
            for k in 1:W
                probs[k] = censored_lognormal_mass(k - 1, mu, sigma, W)
            end
            out[j] = categorical_rng(probs / sum(probs)) - 1
        end
        out
    end
end

include("rk.jl")

end # module
