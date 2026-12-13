# epidist's marginal delay model on BRM and RKPPL: parity and timing

[epidist](https://epidist.epinowcast.org/) (epinowcast, 1.0.0) estimates epidemiological
delay distributions from line lists with double interval censoring (daily primary and
secondary event windows) and right truncation (the observation time). It is a brms
extension: a custom brms family per model, Stan through brms. Its recommended model,
the *marginal* model, integrates the primary event time out analytically
(primarycensored's closed form for a uniform primary window and a lognormal, gamma or
Weibull delay) and aggregates identical rows into weighted ones.

This directory compares that model across four implementations on epidist's own
simulated data:

| Target | What it is |
|---|---|
| `epidist (brms Stan)` | epidist's generated Stan program and Stan data, read through BridgeStan |
| `BRM SBBRMI` | one `@brm` declaration lowered to Stan by StanBlocks |
| `BRM RKBRMI` | the same `@brm` declaration lowered to an RKPPL program (ReactiveKernels, Enzyme reverse) |
| `RKPPL @rkppl` | a hand-written `@rkppl` program with a caller-owned `LogDensity` law |

All four use the same closed-form primary-censored lognormal likelihood and epidist's
default priors, which are read from its generated program.

## Files

| File | Role |
|---|---|
| `epidist_reference.R` | Simulates epidist's "approximate inference" data (`simulate_gillespie(seed = 101)`, lognormal delay meanlog 1.8, sdlog 0.5, observation time 25, daily windows), prepares the marginal model, writes epidist's Stan program, Stan data and rows, and times epidist's own fit (brms + cmdstanr, 4 chains × 1000 + 1000, one core). |
| `epidist_models.jl` | The stopgap likelihood in Julia and as StanBlocks `@deffun`s, the stopgap and native `@brm` declarations and the `@rkppl` program. |
| `epidist_page.jl` | Executable delay example linked from `docs/src/renewal.md`: epidist's rows and the native model. |
| `epidist_parity.jl` | Density and gradient parity of all four targets at 200 points, density-plus-gradient timing, and (with `fit`) WarmupHMC fits of all four. |
| `epidist_zones_reference.R` | Four zones with their own lognormal delays (meanlog 1.5, 1.7, 1.9, 2.1; sdlog 0.40, 0.50, 0.60, 0.45), 60 line-list cases each from `simulate_gillespie`, observation time 25: epidist's program and data for `bf(mu ~ 1 + (1 \| zone), sigma ~ 1 + (1 \| zone))`, and its fit. |
| `epidist_zones.jl` | Likelihood parity of that model on RKBRMI with epidist's program at 100 points, both against a 256-bit quadrature where they differ, and (with `fit`) a WarmupHMC fit next to epidist's. |
| `results/zones/` | Its outputs: epidist's program and data, `epidist_fit.json`, `zones_parity.json`, `zones_fits.json`. |
| `results/n200/`, `results/nall/` | The vignette's 200 cases (94 aggregated rows) and every observed case (2287 cases, 221 rows): epidist's program and data, `epidist_fit.json`, `parity.json`, `fits.json`, BRM's emitted Stan. `epidist_marginal.stan` is epidist's generated program verbatim; it embeds primarycensored 1.6.0's Stan functions (both packages MIT). |

```sh
# R library with epidist 1.0.0, brms 2.23.0, cmdstanr 0.9.0 (R_EPIDIST_LIB), CmdStan 2.40.0 (CMDSTAN)
Rscript research/epidist/epidist_reference.R research/epidist/results/n200 200 101
Rscript research/epidist/epidist_reference.R research/epidist/results/nall 1000000 101
julia --project=test test/setup_env.jl
julia --project=test research/epidist/epidist_parity.jl research/epidist/results/n200 fit
julia --project=test research/epidist/epidist_parity.jl research/epidist/results/nall fit
Rscript research/epidist/epidist_zones_reference.R research/epidist/results/zones 60 101
julia --project=test research/epidist/epidist_zones.jl research/epidist/results/zones fit
```

(With a read-only CmdStan installation, set `PRECOMPILED_HEADERS=false` for the R
scripts: cmdstanr otherwise tries to rebuild the precompiled header inside it.)

## Results (2026-11-06, one CPU per run of a shared, loaded 32-core Linux host)

Six targets: epidist's program; BRM SBBRMI and RKBRMI with the native family
`double_interval_censored` (BRM 0.2.204, "native"); the same two with the
pre-family stopgap (a computed row probability observed as `Binomial(n, p)`);
a hand-written `@rkppl` program. Density parity in the posterior bulk (25 of
200 random points) against epidist's program: max |Δ log density| 2.7e-12
(200 cases) and 1.1e-10 (2287 cases), gradients to 2.9e-12 and 2.1e-11, for
every BRM target; SBBRMI sits a constant 0.921586 higher (Stan's `~` drops the
two normal priors' normalising constants). In the far tails epidist's program
is non-finite at 2 and 5 of the 200 points; the native family at none.

| | epidist (brms Stan) | native SBBRMI | native RKBRMI | stopgap SBBRMI | stopgap RKBRMI | `@rkppl` |
|---|---|---|---|---|---|---|
| density + gradient, 94 rows | 154 µs | 152 µs | 62 µs | 78 µs | 36 µs | 35 µs |
| density + gradient, 221 rows | 378 µs | 384 µs | 164 µs | 186 µs | 94 µs | 89 µs |
| WarmupHMC 4 × (1000 + 1000), 200 cases | 3.1 s | 2.8 s | 1.3 s | 1.4 s | 0.8 s | 0.6 s |
| WarmupHMC 4 × (1000 + 1000), 2287 cases | 7.0 s | 7.7 s | 3.3 s | 3.7 s | 2.1 s | 1.8 s |

The native family costs about twice the stopgap because it takes the upper
tail from survival differences (and checks each window), which is what keeps
it finite and accurate where the stopgap and epidist lose precision. Fits run
after one untimed fit per target, chains in sequence, every chain kept
(`min_completed = 4`). epidist's own fit (brms + cmdstanr NUTS, same
iterations, chains in sequence) spent 10.6 s and 23.4 s in Stan's sampler.
All fits recover meanlog 1.8 and log sdlog −0.693 inside their 90 % intervals,
R-hat ≤ 1.003, bulk ESS 1800–3600 per 4000 draws. Numbers:
`results/*/parity.json`, `results/*/fits.json`, `results/*/epidist_fit.json`.

## Delays that vary by zone (2026-12-09)

epidist's grouped model, `bf(mu ~ 1 + (1 | zone), sigma ~ 1 + (1 | zone))` with
its default priors, is in BRM

```julia
@brm begin
    mu ~ 1 + (1 | zone)
    log(sigma) ~ 1 + (1 | zone)
    effect(mu, Intercept) ~ Normal(1.0, 1.0)
    effect(sigma, Intercept) ~ Normal(-0.7, 0.4)
    sd(mu, zone) ~ truncated(LocationScale(0.0, 3.0, TDist(3.0)); lower=0.0)
    sd(sigma, zone) ~ truncated(LocationScale(0.0, 3.0, TDist(3.0)); lower=0.0)
    delay ~ weighted(double_interval_censored(LogNormal(mu, sigma);
        primary_event=Uniform(0, pwindow), upper=obs_time, interval=swindow), fweights(n))
end
```

on epidist's own 184 aggregated rows (240 cases in four zones). Likelihood
parity, with epidist's likelihood read as its full log density minus its
`prior_only` one, at 100 points whose per-row `mu` and `sigma` RKBRMI
reproduces exactly: equal to 5e-15 relative (median) at 90 points. At the
other 10, which have a small sdlog (about 0.17), the two differ by up to
4.4e-6 relative; there RKBRMI is within 1.1e-12 of a 256-bit quadrature of
the law, epidist within 3.5e-3.

Fits (4 chains × 1000 draws; one CPU each, chains in sequence; shared loaded
host):

| zone | truth meanlog | BRM RKBRMI meanlog [90 %] | epidist | truth sdlog | BRM sdlog [90 %] | epidist |
|---|---|---|---|---|---|---|
| A | 1.50 | 1.432 [1.305, 1.577] | 1.429 | 0.40 | 0.480 [0.402, 0.561] | 0.478 |
| B | 1.70 | 1.767 [1.620, 1.931] | 1.765 | 0.50 | 0.509 [0.434, 0.606] | 0.505 |
| C | 1.90 | 1.790 [1.647, 1.945] | 1.789 | 0.60 | 0.501 [0.431, 0.588] | 0.497 |
| D | 2.10 | 2.155 [1.978, 2.371] | 2.153 | 0.45 | 0.504 [0.428, 0.604] | 0.501 |

epidist's column is its posterior mean of the intercept plus the zone effect
(sdlog: the exponential of that mean on the log scale). The two fits agree to
0.003 in meanlog and 0.004 in sdlog. Both shrink the zones' sdlog toward each
other: 60 cases a zone identify its spread poorly (epidist's zone scale for
sigma has posterior mean 0.13). BRM: R-hat ≤ 1.004, bulk ESS ≥ 657, 69 s
(after a first fit of 1595 s, almost all of it compilation on the loaded
host). epidist: 17 divergent transitions of 4000, 131 s in Stan's sampler,
167 s with compilation. Numbers: `results/zones/*.json`.

## The BRM spellings

Since BRM 0.2.204 the model is one line (`epidist_brm_native`, and the docs
page "Epidemiological delays", source `epidist_page.jl`):

```julia
delay_lwr ~ weighted(double_interval_censored(LogNormal(mu, sigma);
    primary_event = Uniform(0, pwindow), upper = relative_obs_time,
    interval = swindow), fweights(n))
```

Before it, the declaration computed each row's probability in a top-level
assignment and observed it through a Binomial whose response equals its trial
count (`log Binomial(n | n, p) = n log p`, the frequency-weighted row log
probability), kept here as the "stopgap" targets:

```julia
@brm begin
    mu ~ 1
    log(sigma) ~ 1
    effect(mu, Intercept) ~ Normal(prior_mu_location, prior_mu_scale)
    effect(sigma, Intercept) ~ Normal(prior_sigma_location, prior_sigma_scale)
    p = epidist_marginal_prob(delay_lwr, delay_upr, pwindow, relative_obs_time, mu, sigma)
    count .~ Binomial.(n, p)
end
```

`epidist_marginal_prob` is a StanBlocks `@deffun` for SBBRMI with Julia methods of the
same name for RKBRMI.

## Limits of this comparison

- The stopgap Julia/Stan helper is the plain closed form, `(G(d) − G(d − w)) / w` differenced
  in linear space. It matches epidist to 1e-10 or better in the posterior bulk, but
  loses precision deep in the tails, where epidist's log-space primarycensored code
  is more careful (and, at a few extreme points, returns NaN where this one returns −Inf).
- Timings come from a shared, loaded Linux host and one CPU per run; compare
  them within one run.
