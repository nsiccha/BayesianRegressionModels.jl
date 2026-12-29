# Backends and model inspection

Lower one declaration to a Julia density, a Stan program or a Python/JAX
module. Inspect the intermediate representation and effective priors before
choosing a fitting method.

## The lowering chain

An `@brm` builder binds data into a [`BRMI`](@ref), a typed collection of
declarations, assignments, prior selectors and data. It has not fitted the
model. Each backend consumes these same operations and records the fitted
preprocessing needed to evaluate new rows consistently.

| Entry point | Result | Uses |
| :--- | :--- | :--- |
| `SBBRMI(model)` | StanBlocks representation and emitted Stan | BridgeStan density and gradients; Stan generated quantities |
| `RKBRMI(model)` | ReactiveKernelsPPL program | Julia density and gradients; MCMC, variational inference, filters and JAX export |

The backends share formula interpretation; their supported terms, custom
functions and prediction surfaces differ. See the [terms reference](terms-reference.md)
for individual contracts. Start with RK for a Julia workflow and use Stan
when a needed term or observation mechanism is supported there.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:BackendGuide), raw"""
model = (@brm begin
    mu ~ 1 + x + (1 | subject)
    y .~ Normal.(mu, sigma)

    effect(mu, Intercept) ~ Normal(0, 1)
    effect(mu, x) ~ Normal(0, 0.5)
    sd(mu, subject) ~ Exponential(0.5)
    sigma ~ Exponential(0.3)
end)((; x=[-1., 0., 1., -1., 0., 1.],
    subject=["a", "a", "a", "b", "b", "b"], y=[-0.5, 0.2, 0.8, -0.2, 0.4, 1.1]))
""", :model; title="One declaration, two backends and a JAX export", require_stan=true)
```

Compare opens with the BRM declaration, StanBlocks model and RKPPL model.
Stan source and the JAX module are available from the same tabs on every page.
The generated panes come from the bound model during the documentation build;
an unsupported backend shows its diagnostic in its tab.

```@example backend_inspection
using BayesianRegressionModels, StanBlocks, ReactiveKernels, ReactiveKernelsPPL
model = Main.BRMDocsComparisons.example_module(:BackendGuide).model
sb = SBBRMI(model; total_groups=())
rk = RKBRMI(model)
(columns=data_columns(model), priors=priors_of(model),
    stan_characters=length(stan_code(sb)))
```

[`rk_logdensity_problem`](@ref) provides the `LogDensityProblems` interface.
Choose an automatic differentiation backend when constructing it.
`stan_instantiate` compiles the Stan density through
BridgeStan. Neither lowering call alone runs MCMC. The
[adaptive-centering guide](adaptive-centering.md) explains coordinate choices.

## Reuse gradient storage

For repeated evaluations at packed `Vector{Float64}` positions `u`, allocate
the gradient once. Give each concurrent caller its own problem and buffer.

```julia
using DifferentiationInterface: AutoEnzyme
import Enzyme, LogDensityProblems

u = brm_start(rk, (;); base=:prior_median)
problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse), u0=u)
g = Vector{Float64}(undef, LogDensityProblems.dimension(problem))
value, gradient = ReactiveKernelsPPL.sampler_value_and_gradient!(problem, g, u)
@assert gradient === g
```

Keep `g` separate from `u`. Reuse it only after the previous gradient is no
longer needed. If a sampler retains a trajectory of gradients,
`LogDensityProblems.logdensity_and_gradient(problem, u)` gives each point
its own vector.

[`rk_sampler_query`](@ref) returns the existing preparation. Check what
automatic selection chose for both the density and the gradient.

```julia
q = rk_sampler_query(problem)
(density = q.kernel isa ReactiveKernels.NonAllocatingKernel,
 gradient = q.ad.kernel isa ReactiveKernels.NonAllocatingKernel)
```

Measure the warmed in-place call separately. A kernel that reuses its
workspace can still allocate elsewhere in the evaluation.

## Replay and outputs

Keep the prepared model with its fit. `reprocess` binds new rows while
retaining fitted factor levels, centering and scaling constants, group
structure and basis information. Rebuilding from an unbound formula can
change those constants and therefore change the meaning of a posterior draw.

Use declared output paths when reading predictions or latent quantities.
[`brm_outputs`](@ref) and [`brm_output`](@ref) expose a Stan descriptor's
output inventory. RK's `rk_draw_values` and `rk_draw_tree`
evaluate requested quantities from model-coordinate draws. A latent field,
a linear predictor and a predictive response are different outputs; adding
observation noise belongs to prediction.

A replay keeps the fitted effects of every group level, or with
`resample_groups` draws them all anew. New rows often name both.
[`brm_predictive_draws`](@ref)`(fit, draws, names, rows; seed, new_levels=[:site])`
on an `SBBRMI` keeps the effects of the sites the fit has seen, draws those of
the others from the fitted population, and returns one column per row.

To compare designs under the joint prior, build the RK fit with the response
columns omitted. Generate the parameters once, then read the same draws on
each design. The following model has a slope whose scale varies across draws.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:PriorReplay), raw"""
model = (@brm begin
    scale ~ Exponential(1.0)
    slope ~ Normal(0.0, scale)
    mu = slope * dose
    y .~ Normal.(mu, 1.0)
end)((; dose=[1.0, 2.0]))
""", :model; title="Joint prior for a dose response", require_stan=true)
```

```@example prior_replay
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
model = Main.BRMDocsComparisons.example_module(:PriorReplay).model # hide
prior = RKBRMI(model)
draws = rk_prior_draws(prior, 100; seed=42)
low = rk_draw_values(reprocess(prior, (; dose=[1.0])), draws, (:mu,))
high = rk_draw_values(reprocess(prior, (; dose=[3.0])), draws, (:mu,))
@assert all(high.mu[i] ≈ 3 * low.mu[i] for i in eachindex(low.mu))
length(draws)
```

For each draw `i`, `high.mu[i]` is three times `low.mu[i]`. Both use the same
slope. The fit has zero sampler coordinates. Each frozen replay uses the
training group levels and preprocessing. [`rk_prior_draws`](@ref) uses
ReactiveKernelsPPL 0.1.265 or later and requires a normalized generator at
each parameter site. A fixed-bound restriction such as a standard Normal
scale restricted to positive values draws from the corresponding truncated
law. A restriction whose mass varies with an ancestor requires joint sampling.

### Drawing an omitted series

Suppose a plate over `groups(subject; order=t)` declares
`z[p] ~ AR1Normal(mu[p], 0.5, phi; time=t[p])`. Leave the entire `z`
column out of the input to generate a trajectory for each subject after
fitting. If only this series needs `phi`, the model draws `phi` at that
time too. Supplying the measured column puts its density back in the fit.

For the trajectories themselves, call
`draw = prepare_generated(rk_bound_plan(fit))(u, rng)` with a vector of fitted
coordinates and a random number generator. Read `draw.z.y` for the
`AR1Normal` call or `draw.z` for an inline `@scan` that draws `z`
directly. For a summary, write `total = sum.(z)` after the plate.
With one fitted draw per column of `U`, make
`batch = rk_generated_draws(fit, U; seed=42)`.
`rk_draw_values(fit, batch, (:total,)).total` gives one vector of subject
totals per draw in `batch`. With `reprocess(fit, new_rows)`, each draw
keeps its parameters and generates new trajectories for the new groups
and times.

## Descriptions and inspection

Pass the fitted `RKBRMI` to [`brm_description`](@ref) for equations, component
prose and effective priors. The RK method covers ordinary population terms,
offsets, factors, plain grouped regressions and most structured terms: areal
fields, splines, Gaussian processes and random walks. It names a term it cannot
describe completely in an error. For a Stan reference model, pass its
descriptor. Check `complete` and `diagnostics` before using the report.

```@example backend_description
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
model = Main.BRMDocsComparisons.example_module(:BackendGuide).model
rk = RKBRMI(model)
description = brm_description(rk)
@assert description.complete
(complete=description.complete, components=length(description.components),
    priors=length(description.priors), diagnostics=description.diagnostics)
```

Pass `labels` for scientific meanings, symbols and units; names alone do
not establish them. `description_texts(:de)` selects German throughout the
generated prose. Presentation metadata does not change model identity,
data or inference caches. Custom description hooks and inventory fields
are documented in the [API](api.md); the
[description protocol](https://github.com/nsiccha/BayesianRegressionModels.jl/tree/ns/devibe/research/model_descriptions)
retains the detailed extension and rendering contracts.

With HTMXObjects loaded, [`brm_model_view`](@ref) displays source, roles,
ranks and documentation as one semantic tree. An unbound builder shows
source and inputs; a bound model supplies data shapes; an explicitly
prepared backend can add parameter dimensions. Inspection never fits a
model or evaluates a custom helper to guess its shape. Unknown dimensions
remain unknown. Component source and declaration docstrings are retained
under their logical call paths. The view supports HTML, Markdown and text;
HTMXObjects can also export it to a PDF.

## Reading an RK fit

Keep the fit and its unconstrained draws together. The sampler returns
`U` with one draw per **column**. The named reporting calls take one draw
per **row**. The following example compares the response mean before and
after removing the population slope for `x` in the model above.

```julia
names = coordinate_names(rk.model.layout)
draws = permutedims(U)
grid = brm_prediction_grid(rk; focal=:x, n=25)
full = brm_conditional_draws(rk, draws, grid)
removed = term_draws(rk, draws, names; predictor=:mu, term=:x)
reduced = brm_conditional_draws(rk, removed, grid)
difference = full.draws - reduced.draws
```

Each column of `difference` corresponds to a grid row. The same fitted
transformations apply to both predictions. [`brm_contrast_draws`](@ref)
pairs grid rows within each draw. [`brm_slope_draws`](@ref) computes a
central difference. To change a declared scalar, pass its constrained
value, for example `parameter_draws(rk, draws, names; parameter=:sigma, to=0.5)`.

[`brm_ranef_draws`](@ref) accepts `(rk, draws, names)` or
`(rk, rk_restore_draws(rk, U))`. The fitted levels index its effects.
[`brm_powerscale_inputs`](@ref) takes `(rk, draws, names)` and returns
the joint log prior and log likelihood for each row, excluding the sampler
Jacobian. Pass those vectors, the same matrix and the same names to
[`brm_powerscale_sensitivity`](@ref) for sensitivity on the sampler scale.

## Python/JAX export

Export the RK program together with its bound plan. The generated module
owns its data preparation and unconstrained-coordinate layout. Keep the
bound inputs with it; the Python source alone does not contain the data.

`ReactiveKernelsJAX` and, for the C++ exports below, `ReactiveKernelsCpp` are
packages in the ReactiveKernels repository since version 0.2.286. With an
earlier version, leave them out: ReactiveKernels itself writes the code.

```@example backend_export
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsJAX
model = Main.BRMDocsComparisons.example_module(:BackendGuide).model
rk = RKBRMI(model)
source = jax_source(rk.model, rk_bound_plan(rk))
inputs = rk_bound_data(rk, source)
path = joinpath(mktempdir(), "model.py")
write(path, source)
@assert occursin("def log_density", read(path, String))
(source_bytes=filesize(path), input_names=sort!(collect(keys(inputs)); by=string))
```

The accessor returns exactly the module's `DATA` inputs, including scalar
constants by their authored names. In Python, call `prepare_data(**inputs)`,
then `log_density` with an unconstrained position. JAX can differentiate and
compile that density. A Julia callable needs a supported translation;
inspect the generated `UNTRANSLATED` report before using an export. Compare
values and gradients at common positions before comparing fits.

The [JAX example](jax.md) performs that parity check and fits the exported
model with NumPyro, with reproduction instructions for both runtimes.

## C++ export from declaration inputs

Pass an `RKBRMI` directly to `entry_data`, `entry_kernel`, `cpp_entry`,
`cpp_source`, `cpp_r_bindings` and `cpp_wasm_bindings` for first-fit C++, R and
WebAssembly callers that have no Julia runtime:

```julia
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsCpp

raw = entry_data(rk; derived = false)
data_entry = cpp_entry(rk; want = :data, name = :model_data)
sampler_entry = cpp_entry(rk; want = :sampler, name = :model_sampler,
    gradient = :unconstrained)
r = cpp_r_bindings([data_entry, sampler_entry])
wasm = cpp_wasm_bindings([data_entry, sampler_entry])
```

`entry_data(rk; derived = false)` contains only the fields named in the `@brm`
declaration. The `want = :data` entry derives BRM's internal lowered inputs
(declared vector and matrix extents, HSGP modes, `cov_by` codes and kernel
tables, boundary factors, periods, fixed domains, anchors, `rows=` masks,
fit-role twins, prior arrays and linear-predictor design matrices) together
with ReactiveKernelsPPL's `:data` outputs in one call, returning a named record
that joins directly with the declaration inputs and `unconstrained` for
`model_sampler` in Julia (`merge(raw, prep)`), R (`c(list(unconstrained = u),
raw, prep)`) and JavaScript (`{ ...raw, ...prep, unconstrained: u }`).

Frozen-setting replay keeps `replay = true` on `entry_data`, `entry_kernel`,
`cpp_entry` and `cpp_source` (equivalent to calling ReactiveKernelsPPL's
`(rk.model, rk_bound_plan(rk))` methods directly). Models whose first-fit
preparation relies on host-only constructs (such as Julia-fitted factor or
monotonic level tables) refuse loudly at export time.

## C++ export of HSGP models

Pass the same model and bound plan to ReactiveKernels' C++ entry emitter:

```julia
entry = cpp_entry(rk.model, rk_bound_plan(rk);
    want = :sampler, name = :log_density, gradient = :unconstrained)
```

ReactiveKernels 0.1.644 supports one-axis nonperiodic HSGPs with
`cov = :exp_quad`, `:matern12`, `:matern32` or `:matern52`, using either a
fitted `c =` interval or a fixed `domain =`. Cumulative paths built with
`cumsum` and the periodic HSGP form also translate. Row counts, basis sizes
and numerical settings remain runtime inputs; keep them in the model's data.
The model's existing in-graph preparation does not need to be rewritten.

Compile gradient entries with the static Enzyme plugin, following the
[ReactiveKernelsPPL C++ guide](https://nsiccha.github.io/ReactiveKernelsPPL.jl/dev/cpp-rkppl).
Use `entry_data(rk_bound_plan(rk))` for the bound data inputs and
`cpp_header(entry)` for their ABI. A C++ value/gradient check does not establish
exported-C or WebAssembly parity; validate those artifacts in their own runtime.

## C++ export of random walks

With ReactiveKernels 0.1.689 or later, export two entries for a walk over
numeric week labels. Call `week_data` once per dataset, then reuse its
results at every sampler position.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:WeeklyWalk), raw"""
model = (@brm begin
    mu ~ 0 + rw(week)
    sd(mu, rw(week)) = 0.3
    y .~ Normal.(mu, 1.0)
end)((; week=[12, 3, 7, 3, 12], y=[1., 2., 3., 4., 5.]))
""", :model; title="A weekly random walk with repeated observations")
```

```@example week_export
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsCpp
model = Main.BRMDocsComparisons.example_module(:WeeklyWalk).model # hide
rk = RKBRMI(model)
plan = rk_bound_plan(rk)
raw = entry_data(plan; derived=false)
data_entry = cpp_entry(rk.model, plan; want=:data, name=:week_data)
target = cpp_entry(rk.model, plan; want=:sampler, name=:week_sampler)
entries = [data_entry, target]
r = cpp_r_bindings(entries)
wasm = cpp_wasm_bindings(entries)
prepare_data = prepare(entry_kernel(rk.model, plan; want=:data))
prepare_data(raw)
```

The last line evaluates the same preparation in Julia. The fitted weeks
`[3, 7, 12]` give three steps, one row of innovation indices `[[1, 2]]`
and observation positions `[3, 1, 2, 1, 3]`. A single fitted week keeps
one empty row. The same compiled library handles both sizes.

In the [generated bindings](https://nsiccha.github.io/ReactiveKernels.jl/dev/cpp-bindings),
give `week_data` the fields of `raw`, including the fitted labels
`week_fit`. Join the returned fields with the raw inputs and the current
`unconstrained` vector for `week_sampler`. Keep the nested rows intact.

In R, the generated `.Call` functions take named lists.

```r
derived <- .Call("rk_r_week_data", raw)
.Call("rk_r_week_sampler", c(list(unconstrained = z), raw, derived))
```

In JavaScript, use the object returned by `bind(instance.exports)`.

```js
const derived = api.week_data(raw)
api.week_sampler({ ...raw, ...derived, unconstrained: z })
```

The sampler also accepts a range-valued response such as
`0.2 .* (1:nt) ./ nt`. The bound Julia model keeps the range. Pass its
values as a contiguous vector at the C interface.

The example above needs no differentiation. For gradients, add
`gradient=:unconstrained` to the `week_sampler` entry before generating
the bindings. With the same sampler inputs, call `rk_r_week_sampler_gradient`
via `.Call` in R or `api.week_sampler_gradient` in JavaScript.

For wasm32, build the LLVM 21 plugin from the `dogfood` branch of
[`nsiccha/Enzyme`](https://github.com/nsiccha/Enzyme/commit/cdada2f71cde615e2bf63d4bc9dcf05b96fdd600)
at `cdada2f7` or later. That revision fixes how Enzyme tracks copies
of indexed rows. Native gradients also work with the earlier `f9225657` build.
