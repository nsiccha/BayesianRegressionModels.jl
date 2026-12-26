# EpiRenewal — an example package on top of BayesianRegressionModels.jl

BayesianRegressionModels knows nothing about epidemics. This package supplies the
mechanics of a renewal-equation model as **operators for `@brm` top-level
assignments**, so a model reads as formula lines for the statistics and one line
per mechanical step:

```julia
using BayesianRegressionModels, EpiRenewal, Distributions

model = @brm data begin
    log_I0  ~ Normal(log(50.0), 0.5)
    cluster ~ Normal(0.0, 0.1; lower=0.0)
    log_R   ~ 1 + rw(time)                                    # log R(t): a random walk
    effect(log_R, Intercept) ~ Normal(log(1.3), 0.1)
    sd(:, rw(time)) ~ Normal(0.0, 0.05)
    past    = seeded_history(log_I0, exp.(log_R), gen_pmf, 14) # infections on days -13 … 0
    I       = renewal(gen_pmf, exp.(log_R), past)              # I[t] = R[t] * Σ_s gen[s] I[t-s]
    Y       = delay(delay_pmf, I, past)                       # Y[t] = Σ_d pmf[d] I[t-d]
    cases   ~ nb_cases(Y, cluster, observed)                  # masked negative binomial
end
sb = SBBRMI(model; mod=@__MODULE__)                           # Stan: the operators are Stan functions
rk = RKBRMI(model)                                            # ReactiveKernels: the same operators as RK graphs
```

It is the package form of the documentation page
[Epidemic renewal models](https://nsiccha.github.io/BayesianRegressionModels.jl/dev/renewal),
whose hand-written Stan functions it replaces. The package's test checks that the
models above have **the same log density and gradient** as the page's, so the
page's fits and figures are this package's fits and figures.

## What it owns

| Piece | Spelling |
|---|---|
| infections before day 1, growing at the rate the first `R` implies | `seeded_history(log_I0, R, gen_pmf, H)` |
| renewal recursion, one population | `renewal(gen_pmf, R, past)` |
| renewal recursion, independent patches (`past` is `H × P`) | `renewal(gen_pmf, R, past)` |
| renewal recursion, coupled patches | `renewal(gen_pmf, R, past, mixing)` |
| a finite susceptible pool, in any of the renewal forms | `renewal(...; pop = N)` |
| the model's own rule for a day's infections, in any of the renewal forms | `renewal(...; infect = (x, used, day) -> …)` |
| patches that export a share of the transmission they generate (each origin's own `R`) | `redistributed_renewal(gen_pmf, R, past, flows, share; pop = N)` |
| gravity mixing matrix | `gravity(pop, dist_flat, gamma)` |
| one value per patch from a per-row predictor | `per_patch(x, pop)` |
| reporting delay | `delay(pmf, I, past)` |
| a delay of a series with nothing before day 1 (one population, or `T × P` patches) | `delay(pmf, I)` |
| negative-binomial counts with a row mask (a forecast is a mask) | `cases ~ nb_cases(Y, cluster, observed)` |
| linelist delays, doubly interval-censored and right-truncated (BayesianRegressionModels' family) | `delay .~ double_interval_censored.(LogNormal(mu, sigma), Uniform(0, 1), nothing, window; interval=1)` |
| daily masses of a continuous delay (BayesianRegressionModels' closed form for LogNormal, Gamma and Weibull, with sampled parameters too; a quadrature for other laws) | `censored_pmf(dist; D, drop_zero)` |
| the distribution of the sum of two delays (infection to onset, then onset to report), whole or capped at `D` days | `convolve_delays(first, second; D)` |
| sort and validate a frame | `epi_frame(rows; time, by)` |

## The kernel comes first, as a vector or as a function

Every operator takes its kernel as the **first** argument. A vector can be data or
follow **sampled parameters**. This estimates the reporting delay inside the
renewal model:

```julia
mu_delay    ~ Normal(1.5, 0.2)
sigma_delay ~ Normal(0.5, 0.1; lower=0.0)
masses = censored_pmf(LogNormal(mu_delay, sigma_delay); D=15)  # lags 0 … 14
Y = delay(masses, I, past)
```

The kernel can also be a `do` block, for masses with a formula of the lag:

```julia
p_delay ~ Beta(2.0, 4.0)
Y = delay(I, past, 15) do d                                   # d = 0 … 14
    p_delay * (1 - p_delay)^d / (1 - (1 - p_delay)^15)
end
```

`renewal(R, past, G) do s … end` does the same for the generation interval
(`s = 1 … G`).

A series with nothing before its first day (onsets delayed into reports)
leaves the past out: `delay(pmf, I)`
and `delay(I, D) do d … end` sum only from day 1, the same as passing an empty
past. Several patches given as a long vector keep their `past` argument,
because a long vector does not say how many patches it holds; with no history
it is a `0 × P` matrix (`zeros(0, P)` in the data). A `T × P` series does say
it, so `delay(pmf, I)` with `I` `T × P` delays each patch from its own day 1
([Several patches stated in matrices](#several-patches-stated-in-matrices)).

## A finite susceptible pool

`pop` gives the renewal a pool of susceptibles that its infections use up. A
day's pressure `x[t] = R[t] * Σ_s gen[s] I[t-s]`, the plain renewal's new
infections, infects a share of the susceptibles left (mass action, Reed–Frost):

    S[0] = max(pop - sum(past), 0)
    I[t] = S[t-1] * (1 - exp(-x[t] / pop))
    S[t] = S[t-1] * exp(-x[t] / pop)            # = S[t-1] - I[t]

While the pool is large this is the plain renewal scaled by `S[t-1] / pop`, so
`R` is the basic reproduction number. A pressure that would overflow takes what
is left of the pool, and the past and the infections together never exceed
`pop`. The share is computed with `expm1`, so a pool far larger than the
epidemic gives the plain renewal to full precision.

```julia
I = renewal(gen_pmf, exp.(log_R), past; pop = N)             # one population, N a number
I = renewal(exp.(log_R), past, 13; pop = N) do s             # the same, the kernel a function
    gen_pmf[s]
end
I = renewal(gen_pmf, exp.(log_R), past; pop = pop)           # independent patches, one pool each
I = renewal(gen_pmf, exp.(log_R), past, mixing; pop = pop)   # coupled patches
```

Patches take a vector (one pool per patch) or a number (every patch the same
size). Without `pop`, or with `pop = Inf` (also per patch), the renewal is the
plain one. On RKBRMI the keyword reaches the operator's graph as an ordinary
port: BRM asks `_rk_callable_source!(…, renewal, ::Val{3}, ::Val{(:pop,)})` for
it and passes the pool after the positional arguments.

## The model's own rule for a day's infections

`infect` hands the last step of each day to the model. It is a function of the
day's pressure `x`, the infections so far `used` (the seeded past included) and
the day number, and returns that day's infections. This is the depletion of
EpiNow2, which takes the *effective* reproduction number: infections follow the
pressure until they approach the people left, on the days the data choose:

```julia
I = renewal(gen_pmf, exp.(log_R), past; infect = (x, used, day) -> begin
    left = max(population - used, pop_floor)
    depleted = use_pop == 2 || (use_pop == 1 && day > n_time - future_time)
    depleted ? left * max(-expm1(-x / left), 0.0) : x
end)
```

`use_pop`, `pop_floor` and `future_time` are data here, so one compiled program
per backend covers every setting. The rule may read sampled parameters as well.

- With several patches the rule takes the patch number fourth,
  `(x, used, day, g) -> …`, and `used` is that patch's own count. This holds
  for `redistributed_renewal` too.
- The value is used as it is. The operator adds no floor and no clamp, so what
  the rule does to a negative or overflowing pressure is the model's choice.
- `pop` and `infect` are two answers to the same question, so passing both is
  refused when the model is built. RKBRMI says why; on Stan the call has no
  method (`pop_without_infect`).
- `pop = N` is the rule for the *basic* reproduction number, where the pressure
  is divided by `N` instead of by the people left.

## Transmission exported between patches

In `renewal(gen_pmf, R, past, mixing)` a patch's own `R` acts on a mixture of
every patch's force of infection: `R` belongs to the patch that is infected.
`redistributed_renewal` puts `R` at the other end. Each patch generates
transmission with its own `R`, exports a share of it that changes by day, and
receives what the others export. On day `t`, with `F[q]` patch `q`'s force of
infection (`Σ_s gen[s] I[t-s, q]`):

    G[q] = R[t, q] * F[q]                      # transmission patch q generates
    o[q] = Σ_p flows[p, q]                     # the part of it its exports take
    y[p] = (1 - share[t, p] * o[p]) * G[p] + Σ_q flows[p, q] * share[t, q] * G[q]

`flows[p, q]` is the part of origin `q`'s exports that lands in patch `p`, so a
column describes where one patch's exports go. `share[t, q]` is the share of
what `q` generates on day `t` that it exports. Transmission is moved, not
created: `Σ_p y[p] = Σ_q G[q]` for any `flows` and `share`. The diagonal of
`flows` cancels (a patch exporting to itself changes nothing), so only the
off-diagonal entries matter. With `share` in `[0, 1]` and those entries summing
to at most 1 in each column, every patch keeps a non-negative part of what it
generates. Nothing checks this, since both are usually computed from sampled
parameters; a negative pressure infects nobody, as in every form. Each patch
then draws `y[p]` from its own pool, as `renewal(...; pop)` does. Without `pop`
the infections are the pressure itself, and with `share = 0` the patches are
independent.

```julia
I = redistributed_renewal(gen_pmf, exp.(log_R), past, flows, exp.(log_share); pop = pool)
```

`share` is a row vector in the frame's row order (one value per patch and day,
read as `T × P` like `R`, for example from a formula line) or a `T × P`
matrix. `flows` is a `P × P` matrix. The operator is differentiable in `R`, the
past, `flows` and `share` on both backends, and its result can be contracted
(`X * I`) like the other forms.

## The row-order contract

The operators see plain vectors, so the frame must be laid out the way they read
it: **one row per (group, day), ordered by group and then by day, every group
covering the same equally spaced days.** With several groups a row vector is
read as a `T × P` matrix, patch `g` in column `g`. `epi_frame` sorts a table into
that order and refuses one that cannot satisfy it — a gap is an error, never
filled in silently:

```julia
rows = epi_frame((; day, patch, cases, observed, seed_mean); time=:day, by=:patch)
data = merge(rows, (; gen_pmf, delay_pmf, pop, dist_flat, C))   # shared fields go in after
```

## Several patches stated in matrices

A model that keeps its per-patch series as `T × P` matrices (days by patches,
patch `g` in column `g`) passes that matrix where the patch forms read the long
vector, and gets a `T × P` result. This is `R` for `seeded_history`, `renewal`
(independent or coupled) and `redistributed_renewal` (its `share` either way),
with or without `pop`, and `I` for `delay` (a data vector or a `do` body). No
`vec`, no `reshape`, and no extra data constants for the shapes:

```julia
past  = seeded_history(seeds, R_patch, gen_pmf, 14)     # R_patch: a T × P model value
I     = renewal(gen_pmf, R_patch, past; pop = pop)       # T × P
Y     = delay(delay_pmf, I, past)                        # T × P
```

Each matrix form is the long-vector form, read back `T × P`: `vec(I)` is what
`renewal(gen_pmf, vec(R), past; pop)` returns. Its Stan function calls that one
through `to_vector` and `to_matrix`, and its RK entry runs the same graph. The
long-vector forms remain for rows that come from a formula (patch, then day).

A `T × P` series with nothing before day 1 needs no past at all, since the
matrix says how many patches it holds: `delay(pmf, I)` and
`delay(I, D) do d … end` delay each column from its own day 1, which is the
same as passing a `0 × P` past.

For a `T × P` series, supply an `H × P` history or a vector of `P` seeds.
Matrix redistribution shares also need `P` columns, even when the series
is given as a long vector. Both backends check these counts before reading
the columns as one long vector. For example, delaying two patches with a
`0 × 1` history would carry the last days of the first patch into the
second. Use `zeros(0, 2)` or omit the history. Both backends also refuse
a single population's history vector or scalar seed beside a matrix series.

## Two delays in a row

The time from infection to reporting is the sum of two delays, from infection
to symptom onset and from onset to reporting. If the delays are independent
given the model parameters, convolve their daily masses to get the distribution
of the total delay.

```julia
inc_pmf    = censored_pmf(LogNormal(inc_mu, inc_sigma); D = 15)       # lags 0 … 14
report_pmf = censored_pmf(Gamma(report_shape, report_scale); D = 9)   # lags 0 … 8
inf_report = convolve_delays(inc_pmf, report_pmf)                     # lags 0 … 22
Y          = delay(inf_report, I, past)
```

`convolve_delays(a, b)` returns all `length(a) + length(b) - 1` masses.
Swapping the inputs gives the same distribution. Both SBBRMI and RKBRMI
differentiate through both vectors when their parameters are sampled.

`convolve_delays(a, b; D = 12)` keeps the first 12 masses and divides by
their sum, which must be positive. For two inputs starting at lag 0 this
gives the distribution conditional on a total delay below 12 days. If one
input starts at lag 1 (`drop_zero = true`), the first output lag is 1 and
the same call keeps lags 1 through 12. In general the first lags add.
A cap beyond the support pads the result with zeros. Omitting `D` or setting
`D = 0` keeps the full convolution without rescaling it.

## Line lists and counts that share one delay

`epirenewal_shared_delay_model` (`models.jl`) samples one LogNormal reporting
delay and reads it twice. A line list observes each case's delay through BRM's
`double_interval_censored` family, right-truncated at the analysis day. The
delay's daily masses (`censored_pmf`) convolve each zone's infections into its
expected case counts. The zones' reproduction numbers share an intercept and a
daily walk, and each zone adds its own effect.

`shared_delay.jl` simulates four zones for 56 days and a line list of 300
cases (91 distinct delay and observation-time rows). `shared_delay_fit.jl` fits
it on RKBRMI with WarmupHMC's `completion_warmup_mcmc` (4 chains of 1000 draws,
Enzyme reverse mode) and writes `results/shared_delay.json`. Its last run took
1567 s on one thread, on a host loaded above its CPU count:

| | truth | posterior mean | 90% band |
|---|---|---|---|
| `mu_delay` | 1.60 | 1.621 | [1.555, 1.694] |
| `sigma_delay` | 0.45 | 0.409 | [0.369, 0.454] |

- R(t, zone): the 90% bands cover the truth on 81.7% of the 224 zone-days
  (80–84% in each zone). The posterior median is 0.061 from the truth on
  average, and the posterior mean is 1.3% below it. A zone's days share the walk
  and the intercept, so their misses are not independent.
- 69 coordinates; the smallest ESS is 746 and the largest R-hat 1.006.
- Each chain picks its own metric: diagonal, adaptive, diagonal and
  pathfinder here. They diverged on 0, 2, 6 and 17 of their 1000 draws; the
  first halved its step size once (`divergence_tolerance=0.05`). An
  earlier run without that keyword lost a chain at completion's admission
  checks.

## Scope

- Deterministic renewal only: infections are a function of `R` and the seeds.
  Latent (sampled) infections need a sequential sampling primitive
  (StanBlocks `@scan`) that the StanBlocks version pinned by this repository's
  test environment does not have.
- Both backends. On StanBlocks the operators are Stan functions; on RKBRMI
  (`src/rk.jl`) each is the same computation written as a ReactiveKernels
  graph, reached through BRM's `_rk_callable_source!` and
  `_rk_observation_source!` hooks. The test requires the RK program to have the
  Stan program's log density and gradient, and its JAX module (`jax_source`)
  the RK program's.
- One population translates to C++ (`cpp_source` with `runtime = :portable`):
  `seeded_history`, `renewal` plain, with a pool (`pop`) and with a rule
  (`infect`), and `renewal` and `delay` with `do` bodies. The test compiles that
  chain and requires the native kernel's value. Passing a function (`infect` or
  a `do` body) needs ReactiveKernels 0.2.9 or later.
- Several patches translate in part; the test does not cover them. On
  ReactiveKernels 0.2.47, independent patches with `R` or `I` as a long vector
  gave the native kernel's value: `renewal` with and without `infect`, and
  `delay` with a `do` body. `cpp_source` refuses coupled patches
  (`renewal(gen_pmf, R, past, K)`) and `redistributed_renewal`, which read a
  matrix inside a scan, and `renewal` with `R` as a T × P matrix, whose size
  check builds its error message with `string`.
- On RKBRMI the `do` forms (`renewal(R, past, G) do s … end`, `delay(I, past,
  D) do d … end`) build and equal Stan with the ReactiveKernels that BRM
  0.2.527's test environment pins (RK 0.1.610, RKPPL 0.1.393). Earlier RKPPL
  read the lambda's parameter as a model name and refused the model.
  Their JAX module equals the native RK program from ReactiveKernels
  0.1.611 on (BRM 0.2.528's test environment pins RK 0.1.613), where
  `jax_source` translates a lambda passed to a kernel.
- A whole RKBRMI program does not translate to C++ yet: its `rw`/`cdar` terms
  pass row lists (`Vector{Vector{Int}}`) the C++ ABI has no form for.
- The history before day 1 is the exponential seeding of the documentation page.
  A lag that reaches further back than `H` days counts as zero, so choose `H` at
  least as long as the longest kernel.

## Run the tests

From the repository root, with its test environment (no sampling):

```sh
julia --startup-file=no --project=test examples/EpiRenewal/test/runtests.jl
```
