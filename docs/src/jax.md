````@raw html
---
title: A Python/JAX module
description: "Export a BRM hierarchical regression to Python, sample it with NumPyro, and compare its density, gradients and posterior with native Julia."
---
````

# A Python/JAX module

`jax_source` writes a Python module from an `RKBRMI`. The module evaluates
the model's log density and constrained parameters with JAX; NumPyro or
BlackJAX can sample it without a Julia process. This example fits a
varying-intercepts, varying-slopes regression in Julia and Python, then
compares the gradients and posterior distributions.

## Model

Each group has its own intercept and slope around a population line. Their
deviations share a correlation parameter; the observation noise has one
residual standard deviation. The data are synthetic.

```@eval
mod = Main.BRMDocsComparisons.example_module(:jax)
Main.BRMDocsComparisons.evaluate_source_prelude(mod, "research/jax/reproduce.jl";
    before=:varying_slopes_model)
Base.include(mod, joinpath(Main.BRMDocsComparisons.REPOSITORY_ROOT, "research/jax/presentation.jl"))
Base.include(mod, joinpath(Main.BRMDocsComparisons.REPOSITORY_ROOT, "research/jax/figures.jl"))
Main.BRMDocsComparisons.comparison(mod,
    Main.BRMDocsComparisons.source_function("research/jax/reproduce.jl", :varying_slopes_model),
    :varying_slopes_model; title="Correlated group intercepts and slopes", require_stan=true)
```

```@eval
using Markdown
results = Main.BRMDocsComparisons.example_module(:jax).JAXExampleResults
run = Dict(r.key => r.value for r in results.table("run"))
Markdown.parse("The dataset has " * string(Int(run["rows"])) * " observations in " *
    string(Int(run["groups"])) * " groups. The fitted model has " *
    string(Int(run["dimension"])) * " unconstrained coordinates.")
```

## Module export

Use ReactiveKernelsJAX 0.1.83 or later with ReactiveKernels 0.2.559 or later.
ReactiveKernelsJAX 0.1.9 added support for the correlation factor for
the intercepts and slopes in this model.

**Export existing modules again** if ReactiveKernelsJAX 0.1.82 or earlier
wrote them, and prepare their data again with the new module. Updating the
Julia packages leaves existing Python files unchanged. Some of those modules
give a wrong value or gradient without an error. Three examples:

- **Before 0.1.66**, the slope of `sqrt` at 0 was infinite. A scale such as
  `s * sqrt(1 - rho^2)` at `rho = 1` made the whole gradient `NaN`.
- **Before 0.1.73**, `sqrt(a * a - b * b)` with `a == b` could give `NaN` or
  about `1e-8` in place of 0 on a CPU.
- **Before 0.1.20**, `w[getindex(q, end - 1)]` could take `end` from `q`.
  Julia takes it from `w`. In `w[q[end - 1]]`, `end` belongs to `q` and the
  export was correct.

Which modules are affected depends on the expressions in the model. For the
other cases, check the
[exporter's release notes](https://github.com/nsiccha/ReactiveKernels.jl/blob/a183e3602afaa7300b84f6f7c5011dbb275cf8a6/packages/ReactiveKernelsJAX/CHANGELOG.md)
for the versions since you generated the module.

```@eval
using Markdown
mod = Main.BRMDocsComparisons.example_module(:jax)
code = """
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsJAX

model = varying_slopes_model()
rk = RKBRMI(model)
source = jax_source(rk.model, rk_bound_plan(rk); values=(:mu,))
inputs = rk_bound_data(rk, source)
"""
Main.BRMDocsComparisons.evaluate_source(mod, code)
folder = joinpath(pwd(), "downloads", "jax")
mkpath(folder)
write(joinpath(folder, "model.py"), mod.source.text)
Markdown.MD([Markdown.Code("julia", code),
    Markdown.Paragraph(["The export contains $(ncodeunits(mod.source.text)) bytes of Python source."])])
```

```@raw html
<p>The resulting <a href="downloads/jax/model.py" target="_self" download><code>model.py</code></a> contains these entry points:</p>
```

| Entry point | Result |
|:--|:--|
| `prepare_data(**inputs)` | Data-only calculations in NumPy, performed once per dataset |
| `log_density(u, **prepared)` | Log density in unconstrained coordinates, including the transform Jacobian |
| `log_prior(u, **prepared)` | Prior contribution |
| `log_likelihood(u, **prepared)` | Observation contribution |
| `log_jacobian(u, **prepared)` | Coordinate-transform contribution |
| `constrain(u, **prepared)` | Parameters on their declared supports, nested by model scope |
| `dimension(prepared)` | Number of unconstrained coordinates for this dataset |
| `parameters(prepared)` | Parameter names, shapes, transforms and zero-based coordinate ranges |

`values=(:mu,)` also includes the expected response in `constrain`'s output.
Request authored names such as `mu`, rather than generated implementation
variables. Parameter sizes that depend on the data are resolved by
`dimension(prepared)` and `parameters(prepared)`; `DIMENSION` and
`PARAMETERS` constants are available only for a fixed-size layout.

### Retained plate values

To export a vector calculated in each plate cell, retain it with an indexed
assignment and select its authored name. For example, author
`mean_cell[i] = mu[i] .* exp.(-t[i] ./ onset)` in the cell, then use
`y[i] .~ Normal.(mean_cell[i], sigma)` for its response. Here `t[i]` holds that
patient's visit times. The likelihood and exported value use the same mean:

```julia
source = jax_source(rk.model, rk_bound_plan(rk); values=(:mean_cell,))
inputs = rk_bound_data(rk, source)
```

With ReactiveKernels 0.1.231 or later, `constrain(u, **prepared)["mean_cell"]`
returns the visit vectors concatenated in patient order, preserving the visit
order within each patient. Its length is `sum(length, data.t)`; the known visit
counts delimit the patients. The mean is evaluated from the model's expression
at each draw. A bare `mean_cell = ...` inside the plate is scratch and cannot
be selected through `values`.

### Python packages

`jax_requirements(source)` lists the Python packages to install. If a module
can report a numerical failure at a trial point, the first entry names a JAX
fork. The module refuses to import on a released JAX.

ReactiveKernels 0.2.496 and later select a fork revision with two repairs:
for checked responses with batched loops, and for the gradient of a checked
scan inside a checkpointed subject. Install the requirements returned by
`jax_requirements(source)`. If an older ReactiveKernels lists an earlier
fork revision, replace that entry with

```text
jax @ git+https://github.com/nsiccha/jax.git@25d5e1f6bcac5be69a49c5928c5b4e9958435177
```

For example, a truncated `family_by` with Normal and Gamma responses evaluates
a Gamma series whose rows can finish at different iterations. With `cd740566d`
the module imports, but calling `log_density` raises a `ValueError` when JAX
applies the argument checks around the batched loop.

The following models need the fork.

- a `BetaBinomial`, `Gumbel`, `Chi`, `Chisq`, `Rayleigh`, `InverseGamma`, `FDist` or
  `BetaPrime` response with a sampled or computed scale, rate or shape
  (ReactiveKernelsPPL 0.2.135 or later);
- `family_by` with a sampled or computed scale, rate or shape in one of its laws
  (ReactiveKernelsPPL 0.2.136 or later);
- `MvNormal(mu, K)` with a covariance matrix `K`;
- `hsgp(x; by=g, cor=multigroup(Omega, tau))`;
- an ODE solved in the model.

At a point where the parameter underflows to zero or is `NaN`, a matrix has no
Cholesky factor or the solver fails, `log_density`, `log_prior`, `log_likelihood` and
`log_jacobian` return `-inf`, so a sampler rejects the point and goes on. Other
functions of the module, such as `constrain`, raise if they reach the failure.

To run such a model on a released JAX, export it with `runtime_checks = :debug_check`.
This needs ReactiveKernelsPPL 0.2.152 or later:

```julia
source = jax_source(rk.model, rk_bound_plan(rk); runtime_checks=:debug_check)
```

**This module does not reject a bad point.** A failed check goes unnoticed, and the
density is what the arithmetic gives: `NaN`, infinite or a finite wrong number. A
sampler may then accept a point that the default module rejects. To look for a failure
at a point `u`, run the function through JAX's `checkify`:

```python
from jax.experimental import checkify

error, value = checkify.checkify(m.log_density)(u, **prepared)
error.throw()   # raises the first failed check
```

A model with an exact `gp(x)` has no JAX module: `jax_source` refuses it with a
`JAXEmissionError`. The approximation `hsgp(x)` can be exported.

## Data preparation

`rk_bound_data(rk, source)` returns exactly the columns listed by `model.DATA`,
by name, including scalar constants and untranslated data-only definitions.
The one-argument `rk_bound_data(rk)` is the native graph binding: it can contain
extra intermediates and use internal names for scalar inputs.

The Python environment is separate from the documentation build. The reproduction
script executes this workflow; the tables below read its cached results.

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import model as m

# inputs: the Julia binding transferred to Python arrays and label lists
prepared = m.prepare_data(**inputs)
u = jnp.zeros(m.dimension(prepared), dtype=jnp.float64)
log_density = jax.jit(m.log_density)
value = log_density(u, **prepared)
gradient = jax.grad(lambda u: m.log_density(u, **prepared))(u)
expected_response = m.constrain(u, **prepared)["mu"]
```

Enable [64-bit values](https://docs.jax.dev/en/latest/default_dtypes.html)
before creating the JAX arrays to match Julia's `Float64` calculation.
`PREPARED` describes the data accepted by the density functions. JIT compilation
can reuse an executable when the new prepared inputs have the same shapes
and static shape-setting values; changing the number of groups changes the
parameter dimension.

`UNTRANSLATED` identifies data-only definitions that still need values from
Julia. Exporting those values allows Python inference to run independently;
preparing arbitrary new raw data entirely in Python requires an empty
`UNTRANSLATED` mapping.

For a `car` term, `prepare_data` finds each row's area in the fitted graph
using the row labels and sorted node labels. This also works when a predictor
reads the field through an index. A joint projection such as
`hsgp(x; orthogonal_to = (:intercept, year, area))` still takes its fitted
basis from Julia through `rk_bound_data(rk, source)`. The module uses the
stored levels and coefficients to prepare the new rows.

```@eval
results = Main.BRMDocsComparisons.example_module(:jax).JAXExampleResults
run = Dict(r.key => r.value for r in results.table("run"))
results.mdtable(["Module metadata", "This example"], [
    ["DATA", string(run["data_inputs"])],
    ["PREPARED", string(run["prepared_inputs"])],
    ["UNTRANSLATED", isempty(string(run["untranslated"])) ? "None" : string(run["untranslated"])],
])
```

The reproduction script writes a JSON representation of these columns with
their types, shapes and column-major values. Its `decode` function restores
the Python inputs before calling `prepare_data`.

## Density and gradient agreement

The comparison evaluates the same unconstrained points from the native
posterior with Julia and JAX. JAX runs eagerly and under `jax.jit`; its
gradient comes from `jax.grad`, while the native gradient uses Enzyme.

```@eval
Main.BRMDocsComparisons.example_module(:jax).JAXExampleResults.parity_table()
```

These checks compare the implemented target at fixed points. Independently
sampled posterior draws need not be equal, so their comparison also reports
sampling uncertainty and convergence diagnostics.

## Posterior sampling

[NumPyro's NUTS sampler](https://num.pyro.ai/en/stable/mcmc.html#numpyro.infer.hmc.NUTS)
accepts the negative log density as its `potential_fn`. This uses the
exported density directly, including its coordinate Jacobian.

Sampling runs only in the reproduction environment and is cached, so this block
is not rerun during the documentation build.

```python
import numpy as np
from numpyro.infer import MCMC, NUTS

potential = lambda u: -m.log_density(u, **prepared)
sampler = MCMC(NUTS(potential_fn=potential, target_accept_prob=0.8),
               num_warmup=1000, num_samples=1000, num_chains=4,
               chain_method="sequential", progress_bar=False)
initial = jnp.asarray(0.1 * np.random.default_rng(7).standard_normal(
    (4, m.dimension(prepared))))
sampler.run(jax.random.PRNGKey(7), init_params=initial)
draws = sampler.get_samples(group_by_chain=True)
```

The native fit uses `rk_logdensity_problem` and WarmupHMC's
`completion_warmup_mcmc`, requesting four chains with a completion quorum
of three. It runs with one Julia thread because concurrent RK/Enzyme
gradients are currently unsupported. NumPyro starts independently near zero
in unconstrained space. The two samplers have different warmup procedures;
the timings depend on those procedures and the host load. Stopping after a
quorum selects chains by completion time, which can bias a posterior if
runtime depends on the sampled region. The diagnostics below do not rule
out that selection effect.

```@eval
Main.BRMDocsComparisons.figure(
    Main.BRMDocsComparisons.example_module(:jax).JAXExampleFigures.population_figure();
    caption="Population parameters from Julia and JAX: posterior medians, central 50% intervals (thick) and 95% intervals (thin). Each panel has its own horizontal scale.")
```

```@eval
Main.BRMDocsComparisons.example_module(:jax).JAXExampleResults.posterior_table()
```

The correlation panel shows the intercept–slope correlation, and the group
scales are standard deviations. The last column divides the absolute
difference between posterior means by the square root of the sum of their
squared Monte Carlo standard errors. The diagnostics below summarize all
nonconstant constrained scalar parameters, including each group's
standardized effects.

```@eval
Main.BRMDocsComparisons.example_module(:jax).JAXExampleResults.diagnostics_table()
```

```@eval
Main.BRMDocsComparisons.figure(
    Main.BRMDocsComparisons.example_module(:jax).JAXExampleFigures.group_figure();
    caption="Group intercept and slope deviations on the response scale. Both samplers give similar medians and central 50% and 95% intervals; groups retain their data labels.")
```

These are deviations from the population intercept or slope, after transforming the
standardized effects by their scales and correlation factor.

## New designs

Use `reprocess` to keep fitted preprocessing when changing the design:

```@eval
using Markdown
mod = Main.BRMDocsComparisons.example_module(:jax)
code = """
training = varying_slopes_data().data
new_data = merge(training, (; x=training.x .+ 0.5))
replay = reprocess(rk, new_data)
replay_source = jax_source(replay.model, rk_bound_plan(replay); values=(:mu,))
replay_inputs = rk_bound_data(replay, replay_source)
"""
Main.BRMDocsComparisons.evaluate_source(mod, code)
Markdown.MD([Markdown.Code("julia", code),
    Markdown.Paragraph(["The replay binds $(length(mod.replay_inputs[:x])) predictor values."])])
```

A saved fitted state can also reconstruct a replay without the training
rows: `RKBRMI(builder(new_data), brm_fitted_state(rk))`, where `builder` is
the original data-free BRM builder. Collect its inputs with
`rk_bound_data(replay, replay_source)` and pass them to `prepare_data` by name.
A replay that omits a response needed by `log_density` is refused with a
`ContractValidationError`; retaining that response and requesting `values`
is different from exporting a response-free predictive program.

```@raw html
<details><summary>Reproduce</summary>
```

The [reproduction notes](https://github.com/nsiccha/BayesianRegressionModels.jl/blob/ns/devibe/research/jax/README.md)
cover the synthetic data, environment, cached fits, export limitations and
value/gradient checks. Rebuilding this page exports the model and renders
figures from the stored summaries; it does not repeat sampling.

```sh
julia --startup-file=no --project=test test/setup_env.jl
RK_JAX_PYTHON=/path/to/python julia --startup-file=no --threads=1 --project=test research/jax/reproduce.jl
```

```@eval
Main.BRMDocsComparisons.receipts_table([
    "WarmupHMC" => "research/jax/results/native/receipt.tsv",
    "NumPyro" => "research/jax/results/jax/receipt.tsv"])
```

```@raw html
</details>
```
