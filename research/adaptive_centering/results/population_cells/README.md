# Population cells on the reporter-shaped synthetic model

Script: [`population_cells.jl`](../../population_cells.jl), whose header fixes
the data, model, priors, sampler settings, timing and chain RNGs. Run as

    julia -t 2 --project=test research/adaptive_centering/population_cells.jl 1 8 1000 <dir>

on BRM `4f445012a` (snag `adaptive-centrin-fe1c24fa`'s branch before it merged main's 0.3.78)
with Julia 1.10.12, WarmupHMC 0.3.47, StanBlocks 0.2.112, BridgeStan 2.9.0 and
Enzyme 0.13.224, as a fleet job holding two CPUs of a shared eight-CPU host
(load about 6). Each arm ran 8 chains of 1000 draws on two threads, every
chain kept to the end with no admission screen. `arms_seed1.tsv` holds the arm
summaries and `chains_seed1.tsv` the per-chain rows.

The model has 229 coordinates and 205 cells, 22 of them population cells: 8
R2D2 slopes each on `a_lp` and `c_lp`, and 6 slopes on `b_lp` sharing
`s ~ Exponential(1)`.

| | population cells (default) | `population = false` |
|---|---|---|
| µs per gradient (plain Stan target: 141) | 232 | 251 |
| gradient calls per draw, min–max over chains | 19.0–24.3 (1.28×) | 24.3–94.9 (3.90×) |
| gradient calls, all chains | 166,498 | 422,599 |
| wall time of the timed run | 74.7 s | 117.1 s |
| minimum bulk / tail ESS, every coordinate | 2171 / 1231 | 151 / 53 |
| maximum R-hat, every coordinate | 1.004 | 1.047 (`r2d2_a_lp_phi.2`) |
| `s` and `b_lp`'s slopes: minimum bulk ESS, maximum R-hat | 2171, 1.003 | 230, 1.036 |
| divergent transitions (of 8000 draws) | 135 (one chain 59) | 1914 |

"Gradient calls" counts every call to the model gradient: warm-up,
initialization and sampling. Gradients are timed before sampling (50 fixed
points, after compilation), and each arm first runs one short untimed chain,
so neither timed arm pays for compilation.

An earlier run of the same comparison on the first candidate (`db1cbc7f9`,
five threads on another host) found the same mixing gains (calls-per-draw
spread 1.08× against 2.73×, minimum bulk ESS 988 against 433), but its
population arm took 371 s against 75.5 s: a random-effect location read
every population slope through each group's mean of its predictor, and the
gradient rebuilt the slope's model value inside every read, about 13 times
the cost of a gradient without population cells. `ad73d0186` builds each
value once per evaluation; the table above is after that fix.
