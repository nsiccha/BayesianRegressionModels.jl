# Line lists and counts that share one sampled reporting delay, in four zones.
#
# The data-generating process and the data `epirenewal_shared_delay_model`
# (`models.jl`) reads. The package's tests read `shared_delay_data`;
# `shared_delay_fit.jl` fits it on RKBRMI and checks the model recovers the
# delay and every zone's reproduction number.
#
# The truth:
# - one LogNormal(1.6, 0.45) delay from infection-day window to report, the
#   primary event uniform within its day;
# - log R(t, zone) = log(1.25) + a walk shared by every zone (step sd 0.04)
#   + a zone effect (sd 0.15);
# - each zone seeded with about 30 infections, growing at the rate its first R
#   implies, renewing with the generation interval of the documentation page;
# - reports: the daily masses of the delay convolving each zone's infections,
#   observed as negative binomial counts (cluster 0.1) for 56 days;
# - a line list of 300 cases, their infection day drawn in proportion to the
#   infections, each reported by the analysis day (day 56): a case whose report
#   comes later is not in it, so the observation time truncates its delay.

using Random, Statistics, Distributions
using BayesianRegressionModels

const SHARED_DELAY_TRUTH = (; mu_delay=1.6, sigma_delay=0.45, log_R0=log(1.25), walk_sd=0.04,
                              zone_sd=0.15, log_I0=log(30.0), cluster=0.1)
const SHARED_DELAY_ZONES = ["east", "north", "south", "west"]

# The Euler–Lotka growth rate of R, as `seeded_history` computes it (two Newton steps from 0).
function shared_delay_growth(R, gen)
    r = 0.0
    for _ in 1:2
        f = sum(g * exp(-r * s) for (s, g) in enumerate(gen)) - 1 / R
        df = -sum(s * g * exp(-r * s) for (s, g) in enumerate(gen))
        r -= f / df
    end
    clamp(r, -2.0, 2.0)
end
# sum_i pmf[i] x[t - lag_i], the history before day 1 being x0 exp(r (s - 1)).
function shared_delay_lagged(x, t, pmf, x0, r, first_lag)
    acc = 0.0
    for (i, w) in enumerate(pmf)
        s = t - (first_lag + i - 1)
        acc += w * (s >= 1 ? x[s] : x0 * exp(r * (s - 1)))
    end
    acc
end

function simulate_shared_delay(; T=56, n_linelist=300, seed=2026, truth=SHARED_DELAY_TRUTH)
    rng = Xoshiro(seed)
    zones = SHARED_DELAY_ZONES
    P = length(zones)
    gen = censored_pmf(Gamma(6.5, 0.62); D=14, drop_zero=true)          # lags 1 … 13
    law = LogNormal(truth.mu_delay, truth.sigma_delay)
    delay_pmf = censored_pmf(law; D=15)                                  # lags 0 … 14
    walk = vcat(0.0, truth.walk_sd .* cumsum(randn(rng, T - 1)))
    zone_effect = truth.zone_sd .* randn(rng, P)
    R = [exp(truth.log_R0 + walk[t] + zone_effect[g]) for t in 1:T, g in 1:P]
    log_I0 = truth.log_I0 .+ 0.3 .* randn(rng, P)
    I0 = exp.(log_I0)
    growth = [shared_delay_growth(R[1, g], gen) for g in 1:P]
    I = zeros(T, P); Y = zeros(T, P)
    for g in 1:P, t in 1:T
        I[t, g] = min(R[t, g] * shared_delay_lagged(view(I, :, g), t, gen, I0[g], growth[g], 1), 1e15)
    end
    for g in 1:P, t in 1:T
        Y[t, g] = shared_delay_lagged(view(I, :, g), t, delay_pmf, I0[g], growth[g], 0)
    end
    cases = [rand(rng, NegativeBinomial(1 / truth.cluster^2, 1 / (1 + truth.cluster^2 * y))) for y in Y]
    # The line list: infection days in proportion to infections, reported by day T.
    weights = vec(I) ./ sum(I)
    linelist = map(1:n_linelist) do _
        k = rand(rng, Categorical(weights))
        day, g = mod1(k, T), fld1(k, T)
        horizon = Float64(T + 1 - day)            # days from the infection day's start to the analysis day's end
        d = rand(rng, double_interval_censored(law; primary_event=Uniform(0, 1), upper=horizon, interval=1))
        (; zone=zones[g], report_delay=d, obs_time=horizon)
    end
    (; T, P, zones, gen, delay_pmf, R, zone_effect, walk, log_I0, I, Y, cases, linelist, truth)
end

# The model's data: one row per (zone, day), ordered by zone, then day (`epi_frame`'s
# contract), and the line list aggregated into its distinct (delay, observation time)
# rows with their counts. The delay column is `report_delay`: `delay` is the operator.
function shared_delay_data(sim = simulate_shared_delay())
    T, P = sim.T, sim.P
    rows = epi_frame((; time=repeat(collect(1.0:T); outer=P), zone=repeat(sim.zones; inner=T),
                       cases=vec(sim.cases), observed=ones(Int, T * P),
                       seed_mean=fill(SHARED_DELAY_TRUTH.log_I0, T * P)); time=:time, by=:zone)
    cases_seen = [(r.report_delay, r.obs_time) for r in sim.linelist]
    distinct = sort(unique(cases_seen))
    n = [count(==(k), cases_seen) for k in distinct]
    merge(rows, (; report_delay=first.(distinct), obs_time=last.(distinct), n,
                   gen_pmf=sim.gen, pop=ones(P),                     # `pop` only counts the zones
                   mixing=[g == h ? 1.0 : 0.0 for g in 1:P, h in 1:P]))   # no infection crosses zones
end
