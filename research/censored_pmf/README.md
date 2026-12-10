# Gamma daily-mass benchmark

After preparing the repository's test environment, compare the current
implementation with a full Git commit that is available locally:

```sh
julia -t 1 --startup-file=no --project=test research/censored_pmf/benchmark.jl <baseline-sha>
```

The script loads the baseline's numerical helpers into a separate module.
Both implementations run in one process with the same dependencies and
synthetic inputs. It times a weighted sum of log masses and its Enzyme reverse
derivative with respect to Gamma shape and scale. The three-PMF case combines
lengths 40, 31 and 31. This is a helper benchmark, not a complete likelihood or
sampler benchmark.

After compilation and warmup, eleven batches alternate which implementation
runs first. Each batch contains 300 evaluations. CSV output reports minimum
and median time per evaluation, the ratio of medians, and the largest absolute
value/gradient difference. BLAS uses one thread. Shared-host load can affect
absolute times; compare the interleaved ratios as well.

Integer primary windows can reuse lag-grid endpoints. Floating-point windows
retain separate endpoint evaluations, including at `1.0`, because changing
the width moves one endpoint. Both paths use the Gamma adjacent-shape
recurrences ([DLMF 8.8.5–6](https://dlmf.nist.gov/8.8)) with the existing
series and continued-fraction fallbacks for extreme tails and cancellation.
The numerical and backend regression checks are in `test/censored_delays.jl`.

## Measurement on 2026-12-10

Baseline: `8d7e30155f81299dc9009c6d3f0be2e7585d4f45`. Julia 1.10.12,
Enzyme 0.13.223 at `8d569e3360f5c2cd52d46cfac862eeab67d16931`,
one Julia/BLAS thread on a shared Linux host. The compute grant reported
1/5/15-minute loads of 35.65/41.83/40.99 on 32 logical CPUs; these are
interleaved measurements under contention, not isolated-core latency.
Full results: [CSV](benchmark-2026-12-10.csv).

| Synthetic case | Gradient median before (µs) | After (µs) | Speedup |
| --- | ---: | ---: | ---: |
| 40 generation masses | 138.87 | 55.67 | 2.49× |
| 31 observation masses | 93.06 | 30.31 | 3.07× |
| Three Gamma PMFs | 268.58 | 126.59 | 2.12× |
| Floating width `1.0` | 88.47 | 68.77 | 1.29× |

Across all cases the largest absolute difference in the score or its two
derivatives was `2.05e-12`. The floating-width case benefits from the Gamma
recurrence alone; it does not reuse endpoints.
