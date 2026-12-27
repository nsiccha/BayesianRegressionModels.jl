# BayesianRegressionModels.jl

Bayesian regression models in Julia, inspired by brms and bambi. Write a model
with `@brm`, then execute it with StanBlocks (`SBBRMI`) or
ReactiveKernels/RKPPL (`RKBRMI`). The Stan backend is a package extension:
write `using BayesianRegressionModels, StanBlocks` to use `SBBRMI`. An
environment that only uses `RKBRMI` carries neither StanBlocks nor BridgeStan.

The formula language covers population and group effects, distributional
regression, structured terms, priors, missing values, and custom calculations
inside `@plate` cells. Both backends start from the same `BRMI` model.

See the [documentation](https://nsiccha.github.io/BayesianRegressionModels.jl/dev/)
for executable examples, backend contracts, fitting, and prediction. The
[Start page](docs/src/index.md) shows a fitted model alongside its generated
representations. Development checks use the
[test environment](test/README.md).

## Precompile workload

The first `RKBRMI` of a Julia process compiles much of the code that plans and
lowers a model. An environment that pins its packages and starts several
processes can keep that code in the package image instead. List
BayesianRegressionModels under `[deps]` or `[extras]` and write this beside the
environment's `Project.toml`:

```toml
# LocalPreferences.toml
[BayesianRegressionModels]
precompile_workload = true
```

The image of the ReactiveKernels extension then builds one small model
(`ext/rk_workload.jl`). On one CPU that adds nearly five minutes to every
build of this image, and a large model built in about 180 instead of 275 CPU
seconds. Three processes per build earn that time back, so it pays from the
fourth. It is off by default, because the image is built again after every
change to this package or to one of its dependencies.
