# Eight-schools native AoV rendering

This environment loads BayesianRegressionModels (BRM) and its optional
AlgebraOfVega extension. From the repository root, run

```sh
julia --startup-file=no --project=test \
  research/eight_schools_centering/plots/bootstrap.jl
```

The bootstrap reads shared revisions from `test/setup_env.jl` and plotting-only
sources from this directory's `Project.toml`. It develops them together with
this checkout of BRM, including on Julia 1.10.
It uses the [test package store](../../../test/README.md) and needs the
native libEnzyme build specified by the pinned Enzyme checkout. It locates
the resolver at `~/github/nsiccha/Claude/lib-resolve.sh` by default. Set
`BRM_TEST_KB_RESOLVER` to the script's path if it lives elsewhere.

The manifest and library preferences stay local. Rerun the command after a
pin change to refresh them and reuse unchanged checkouts. To set up a
separate environment, pass its directory as the last argument and use that
directory for `--project` when rendering.

To render from the saved tables, run

```sh
julia --startup-file=no --project=research/eight_schools_centering/plots \
  research/eight_schools_centering/plot_results.jl \
  /absolute/full-fit-directory /absolute/diagnostics-directory \
  /absolute/figure-directory
```

Rendering consumes saved tables. Each paired geometry figure has one column
per configuration and one row per school. Pair panels use all 10,000 draws;
gradient panels use 1,000 evenly spaced draws per facet. Posterior and
predictive summaries use individual 50% and 90% intervals. Observed estimates
are overlaid in the original school order. Every school has a distinct colour
in objective plots. The renderer records figure hashes and dependency identities.
