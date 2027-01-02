# Model syntax

Build a regression with several predictors, shared group effects and reusable
components from one `@brm` declaration. The examples use named tuples; a data
frame works too. Columns may have different lengths when they describe
different observation or group axes.

## Formulas and links

This model predicts both the mean and the standard deviation. The subject's
intercept and slope are correlated, and the scale stays positive through its
explicit log link.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:SyntaxGuide), raw"""
using BayesianRegressionModels

builder = @brm begin
    mu ~ 1 + x + (1 + x | person | subject)
    log(sigma) ~ 1 + x
    y .~ Normal.(mu, sigma)

    effect(mu, :) ~ Normal(0, 1)
    effect(sigma, Intercept) ~ Normal(-1, 0.5)
    effect(sigma, x) ~ Normal(0, 0.2)
    sd(:, person) ~ Exponential(0.5)
    cor(:, person) ~ LKJCholesky(2, 2)
end
data = (; subject=["a", "a", "b", "b", "c", "c"],
          x=[-1., 1., -1., 1., -1., 1.],
          y=[-0.6, 0.9, -0.2, 1.4, -0.8, 0.5])
model = builder(data)
""", :model; title="Mean and scale regression", require_stan=true)
```

`~` introduces a formula or a probability law; `=` computes a value. A formula
allocates coefficients for its terms. Write `1` for an intercept: BRM does not
insert one. The name `sigma` above holds the response-scale value
`exp(linear predictor)`. Its prior address is `effect(sigma, ...)`; applying
`exp` to `sigma` again would apply the link twice.

The BRM, intermediate-representation, StanBlocks and Stan panes all come from
the same bound model. The following inspection checks the authored inputs and
keeps the prior declarations visible.

```@example syntax
using BayesianRegressionModels
model = Main.BRMDocsComparisons.example_module(:SyntaxGuide).model
(inputs=data_columns(model), priors=string(priors_of(model)))
```

| Familiar formula | BRM meaning |
| :--- | :--- |
| `1 + x + z` | An intercept and two population effects |
| `x * z` / `x & z` | Main effects plus interaction / interaction alone |
| `(1 + x \| subject)` | Correlated subject intercepts and slopes |
| `(1 + x \|\| subject)` | Independent subject intercepts and slopes |
| `(1 \| p \| subject)` in two predictors | One correlation block spanning both predictors |
| `(1 \| gr(subject; by=arm))` | Separate group-effect distributions by stratum |
| Two response statements | A joint model; shared names share parameters |
| `y .~ Normal.(@brm(1 + x), exp.(@brm(1)))` | Nested mean and log-scale formulas |

Integer, string and categorical columns are factors; use floating-point values
for a numeric trend. With an intercept, factors use treatment contrasts.
Without one, the first eligible factor uses one coefficient per level.
`factor(g; cmc=false)` keeps treatment coding; `factor(g; ref=k)` chooses a
reference level. [The reference](terms-reference.md#Columns-and-formula-operators) gives
the interaction and ordinal exceptions.

## Model code is Julia

In BRM 0.3, operators and function calls outside a predictor formula follow
Julia's rules.

- An undotted call takes its arguments whole. A dotted call broadcasts over
  their entries, as in `mu = a .+ x .* w .- exp.(x) ./ 2`. `A * v` is a
  matrix product and `x .* w` multiplies entry by entry.
- `lhs ~ Law(args...)` is one law and one draw. One law per entry is
  `y .~ Normal.(mu, sigma)`, and `z[1:4] .~ Normal.(0, 1)` declares a vector
  of four draws.
- An argument that each entry's law takes whole is written `Ref(arg)`, as in
  `k .~ Categorical.(Ref(p))`. Equivalently, the law stays undotted under
  `.~`: `k .~ Categorical(p)` draws every entry from the one law.
- Pass a bound or window that differs by row as a positional argument, as in
  `y .~ censored.(Normal.(mu, s), lloq, nothing)`,
  `y .~ interval_censored.(Normal.(mu, s), upper)`, or
  `delay .~ double_interval_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow), nothing, obs_time; interval=1.0)`.
  Julia passes a keyword whole to each call, so
  `y .~ truncated.(Normal.(mu, s); lower=0.0)` uses the same lower bound for
  all rows.
- Predictor formulas keep their own operators. In `mu ~ 1 + x * z + (1 | g)`,
  `*` stands for both main effects and their interaction, `x + z + x & z`, and
  `|` for the grouping.

### Migrating a model from BRM 0.2

Run the following commands from the BRM checkout with a fresh report file.
Replace `ENV` with the project that loads BRM and the model's dependencies.
The harvest command **executes the input files**. Use trusted code and supply
the data that the models need.

```sh
report=$(mktemp)
BRM_SYNTAX_REPORT="$report" julia --project=ENV tools/syntax_harvest.jl model.jl
julia tools/explicit_syntax.jl "$report" --dry-run
julia tools/explicit_syntax.jl "$report"
```

Check the harvest for errors and for models it did not build. It only reads a
model that the files build: a function that returns a `@brm` model has to be
called. From BRM 0.3.4 the last lines of the harvest name each `@brm` block
that nothing built. Call those functions with their data from a small file
that includes your source, and harvest that file. The dry run lists files and edit
counts. The last command edits the source and lists unplaced statements.
Use the report only with the source that produced it. If the reported law
no longer matches the source, regenerate the report. The tool leaves nested
predictor formulas intact. In `y .~ Normal.(@brm(1 + log(x)), log.(x))`,
only the second `log` needs a dot.

Review the diff, then repeat with a fresh report. One rewrite can reveal
another. Run the models with their backends afterwards.

## Nonlinear models and plates

Ordinary assignments combine sampled values without adding coefficients.
This exponential-decay model has one rate per unit and several observations
per unit. A `groups` binding connects the two axes.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:PlateGuide), raw"""
decay = @brm begin
    log(rate) ~ 1 + (1 | unit)
    rows = groups(observation_unit => unit)
    @plate for i in eachindex(rate)
        mean_y = amplitude * exp.(-rate[i] .* time[rows[i]])
        y[rows[i]] .~ Normal.(mean_y, noise)
    end

    amplitude ~ LogNormal(0, 0.5)
    noise ~ Exponential(0.2)
    effect(rate, Intercept) ~ Normal(-1, 0.5)
    sd(rate, unit) ~ Exponential(0.3)
end
model = decay((; unit=["a", "b"],
    observation_unit=["a", "b", "a", "b", "b"],
    time=[0., 0., 1., 1., 2.], y=[1.1, 0.9, 0.7, 0.6, 0.4]))
""", :model; title="Two axes connected by a plate", require_stan=true)
```

The loop follows the unit-level `rate` vector. Inside the cell, `rate[i]` is a unit's value, `time[rows[i]]` its observations,
and bare `amplitude` is shared. Cell code uses Julia broadcasting explicitly.
An assignment to a bare name is local. An assignment to `name[i]` exposes a
model output. Observe the response slice directly, as in `y[rows[i]]` above.

For four independent standard-normal draws in each cell, write
`z[1:4] .~ Normal.(0, 1)` and read the vector as `z` inside the cell.
Use `z[1:K]` when an integer data field sets the width. When the location
is a vector, `z .~ Normal.(mu[i], s)` follows its length in each cell,
including when cells differ in length. A scalar draw uses `a ~ Normal(0, 1)`.
A single joint draw also uses `~`, as in `p ~ Dirichlet(alpha[i])`.

For long-format series, `@plate for p in groups(unit; order=time)` iterates
each unit's ordered row indices. An `@scan` within the cell states a recurrence;
`AR1Normal(mu[p], sigma, phi; time=time[p])` supplies an AR(1) residual law
that accounts for gaps. [Response families](response-families.md) distinguishes
residual dependence from a latent `rw`, `dar` or `cdar` term.

A recurrence may observe the cell's response entry by entry. When each entry
is a vector, one value per margin, observe every margin under its own law:
`y[i][1] .~ Normal.(mu .+ shift[i], 1)`, then
`y[i][t] .~ Normal.(mu .+ 0.2 .* y[i][t - 1], 1)` for later times. Outside a
`@scan`, `y[i][1] ~ Normal(mu, 1)` observes one entry of each cell's series
and leaves the rest unread.

## Reusable components

A function-style component gives each call its own parameters. Shared values
are explicit arguments. This calibration is used twice with separate local
intercepts and slopes.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:ComponentGuide), raw"""
"A calibration curve; every call owns its intercept and slope."
@brm function calibration(x, shared_scale)
    value = a .+ b * x
    a ~ Normal(0, shared_scale)
    b ~ Normal(1, 0.2)
    return value
end

joint = @brm begin
    left ~ calibration(x_left, shared_scale)
    right ~ calibration(x_right, shared_scale)
    y_left .~ Normal.(left, noise)
    y_right .~ Normal.(right, noise)
    shared_scale ~ Exponential(1)
    noise ~ Exponential(0.5)
end
model = joint((; x_left=[-0.4, 0.2, 0.7], x_right=[0.3, -0.2],
    y_left=[0.1, 0.4, 0.8], y_right=[0.3, -0.1]))
""", :model; title="Independent calls with a shared prior scale", require_stan=true)
```

```@example components
using BayesianRegressionModels
model = Main.BRMDocsComparisons.example_module(:ComponentGuide).model
calls = brm_components(model)
@assert length(calls) == 2
[call.path for call in calls]
```

Components accept positional and keyword inputs, including defaults, and resolve
functions in their defining module. A named return such as
`return (; recovery, decay)` exposes `kin.recovery` and `kin.decay` after
`kin ~ kinetics(...)`. Before indexing a returned field in a plate, bind it
at model scope, `recovery = kin.recovery`, then read `recovery[i]`.
`brm_components` discovers the definitions and call paths; descriptor queries
use `submodel=:left` rather than generated names.

### Repeating a component over records

Bind one member per record when the channels in a measurement vary between
datasets. An `if` on the record's settings selects which declarations enter
the model. Here the calibrated channels each get their own shift.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:RecordComponentGuide), raw"""
@brm function sensor(settings)
    if settings.calibrated
        shift ~ Normal(0, settings.scale)
        reading = settings.offset + shift
    else
        reading = settings.offset
    end
    return reading
end

signals = @brm begin
    for item in sensors
        channels[item.id] ~ sensor(item)
    end
    y .~ Normal.(channels, 1)
end

sensors = [(id=:left, calibrated=true, offset=0.4, scale=0.7),
           (id=:right, calibrated=false, offset=1.2, scale=0.5)]
data = (; sensors, y=[0.2, 1.0])
model = signals(data)
""", :model; title="Sensor shifts selected by record", require_stan=true)
```

```@example record_components
using BayesianRegressionModels
model = Main.BRMDocsComparisons.example_module(:RecordComponentGuide).model
[call.path for call in brm_components(model)]
```

Members whose settings select the same declarations form one group, and the
model declares each group once. The generated names tell the groups apart by a
code. A printed model and its description show the members' keys instead, and
`brm_collections` lists both.

```@example record_components
first(brm_collections(model)).names
```

`channels` follows the order of the supplied records. Fitted parameters keep
their labels when `reprocess` receives the same members in a different order.
For example, `brm_outputs(brm_descriptor(SBBRMI(model)); submodel=(:channels,
:left), logical=:shift)` finds the calibrated channel's shift. Binding with
`channels[item]` uses positions as keys. For a fit with a different selection
of members or declaration flags, call the builder on the new records.

When instruments measure different covariates, store the fixed-effect formula
on each record. In this calibration model the left sensor adjusts for
temperature and the right sensor fits only an intercept. Its offset vector
gives each instrument the rows on which to evaluate its calibration.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:RecordFormulaGuide), raw"""
@brm function calibration(entry)
    level ~ rhs(entry.formula) + offset(entry.offset)
    effect(level, :) ~ Normal(0, entry.width)
    effect(level, Intercept) ~ Normal(0, 1)
    return sum(level)
end

survey = @brm begin
    for sensor in sensors
        channels[sensor.id] ~ calibration(sensor)
    end
    y .~ Normal.(channels, 1)
end

sensors = [(id=:left, formula="1 + standardize(temp)", temp=[8., 10., 12.],
            offset=zeros(3), width=0.4),
           (id=:right, formula=1, offset=zeros(2), width=0.7)]
model = survey((; sensors, y=[0.2, 1.0]))
""", :model; title="Calibration covariates selected by instrument", require_stan=true)
```

```@example record_formulas
using BayesianRegressionModels, StanBlocks
model = Main.BRMDocsComparisons.example_module(:RecordFormulaGuide).model
sb = SBBRMI(model)
left = brm_transform_constants(sb, :standardize_entry_temp; submodel=(:channels, :left))
(left.center, left.scale, brm_transform_constants(sb; submodel=(:channels, :right)))
```

A formula may be text, a Julia expression such as `:(1 + standardize(temp))`,
a column symbol, or the integer `0` or `1`. Combine record columns with `+`
and `&`, transform a column with `center`, `standardize` or `zscale`, or index
by a record column. BRM uses the same coefficient labels as the written-out
member formula. For example, `temp` is `:entry_temp` and `standardize(temp)`
is `:standardize_entry_temp`. To give that term its own prior wherever it
appears, write `optional(effect(level, :standardize_entry_temp)) ~ Normal(0, 0.3)`.
Pass the label as `coefficient` and the same
`submodel` key to `brm_population_effect_coordinates`. Each predictor can
read a different formula field. A change to the selected terms needs a new fit.

To give selected instruments their own smooth time effects, put the formula
inside the guard. Each enabled instrument supplies its time grid and basis
size. The fixed instrument below contributes its known mean.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:SmoothComponentGuide), raw"""
@brm function drift(instrument)
    if instrument.smooth
        trend ~ 0 + hsgp(instrument.time; k=instrument.k, c=1.5)
        prediction = sum(trend)
    else
        prediction = instrument.offset
    end
    return prediction
end

survey = @brm begin
    for item in instruments
        estimates[item.id] ~ drift(item)
    end
    reading .~ Normal.(estimates, 1)
end

instruments = [(id=:early, smooth=true, time=[0.1, 0.4, 0.7], k=3),
               (id=:fixed, smooth=false, offset=0.2),
               (id=:late, smooth=true, time=[1.0, 1.3, 1.8, 2.1], k=4)]
model = survey((; instruments, reading=[0.5, 0.3, 0.7]))
""", :model; title="Instruments with independent time smooths", require_stan=true)
```

```@example smooth_components
using BayesianRegressionModels
model = Main.BRMDocsComparisons.example_module(:SmoothComponentGuide).model
[call.path for call in brm_components(model)]
```

Here `early` and `late` each fit a marginal scale and a length scale,
with three and four basis weights respectively. A second guard can add a
seasonal term with `cov=:periodic, period=instrument.period`, or deviations
by subject with `by=instrument.subject, anchor=0.0`. Each term reads the
same instrument's time grid.

For prediction on new time grids, keep the data-bound backend and call
`reprocess` with the same member keys. The RK fitted-state export currently
requires fitted summaries at model scope, so these per-member smooths need
the original fitted backend for replay.

A member can score its readings against a trajectory computed in a parent
plate. Pass the trajectory to the component as an ordinary argument and
observe the readings in the member's own subject plate. Here each sensor
supplies its readings as one vector per subject, in the order of `input`. An
empty vector represents a subject with no readings from that sensor.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:ObservedComponentGuide), raw"""
@brm function instrument(setting, trajectory)
    bias ~ Normal(0, setting.scale)
    @plate for s in eachindex(setting.y)
        loc[s] = trajectory[s] .+ bias
        setting.y[s] .~ Normal.(loc[s], 1)
    end
    return (; bias, loc)
end

experiment = @brm begin
    @plate for s in eachindex(input)
        trajectory[s] = 0.5 * input[s]
    end
    for setting in instruments
        meters[setting.id] ~ instrument(setting, trajectory)
    end
end

instruments = [(id=:left, scale=0.5, y=[[1.2, 1.0], Float64[]]),
               (id=:right, scale=0.8, y=[[0.9], [1.7]])]
model = experiment((; instruments, input=[2.0, 3.0]))
""", :model; title="Sensors observing a shared subject trajectory", require_stan=true)
```

```@example observed_components
using BayesianRegressionModels
model = Main.BRMDocsComparisons.example_module(:ObservedComponentGuide).model
[call.path for call in brm_components(model)]
```

The member reads its own values in the plate. If it computes a vector on
its own time grid, `curve[setting.read_index[s]]` selects one grid position
per reading. Put the plate under an ordinary `if setting.robust` guard to
give different members different likelihoods. Returning `loc` lets
`rk_draw_values(rk, U, (:loc,); submodel=(:meters, :left))` read each
member's fitted location for every subject. A grouped intercept
`(1 | p | setting.site)` belongs to that member. Use
`(1 | parentblock(:p) | setting.site)` to put its margin in the parent's
`p` correlation block. The site labels match rows across members and the
parent, including when their rows have different orders or lengths. The
member's formula can carry its own terms beside that margin, as in
`shift ~ 1 + (1 | parentblock(:p) | setting.site)`, and
`effect(shift, Intercept) ~ Normal(0, 1)` then sets that member's intercept
prior.

!!! note "Removed: `@observe` clauses"
    The older `@observe s trajectory member begin … end` clause, with
    `observe(meters, s, trajectory[s])` in the parent's plate, hid that
    subject loop behind four positional names. BRM 0.3.113 deprecated it and
    BRM 0.3.118 refuses it, showing this rewrite: `member` becomes the
    component's own value and `trajectory` its argument.

The member can also set the between-site SD prior of its own margin. Here each
meter's site effects are measured against its own residual `scale`:

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:MemberMarginGuide), raw"""
@brm function meter(setting)
    scale ~ LogNormal(log(0.5), 1)
    shift ~ 1 + (1 | parentblock(:p) | setting.site)
    sd(shift, parentblock(:p)) ~ r2d2(reference_scale=scale)
    @plate for i in eachindex(setting.y)
        setting.y[i] ~ Normal(shift[i], scale)
    end
    return shift
end

network = @brm begin
    sigma ~ Exponential(1)
    level ~ 1 + (1 | p | site)
    for setting in settings
        meters[setting.id] ~ meter(setting)
    end
    sd(:, p) ~ r2d2(mean_R2=0.5, prec_R2=2, concentration=1, reference_scale=sigma)
    y .~ Normal.(level, sigma)
end

settings = [(id=:left, site=["north", "south"], y=[0.1, 0.4]),
            (id=:right, site=["south", "north", "south"], y=[0.2, 0.1, 0.5])]
model = network((; settings, site=["north", "south"], y=[0.3, -0.1]))
""", :model; title="Meters sharing one random-effect budget", require_stan=true)
```

Every member's margin shares the one `R2` of the parent's
`sd(:, p) ~ r2d2(...)` and is measured against that member's `scale`; a
member without a statement keeps the parent's `sigma`. The reference
can be a parameter or assignment of the member, a record field, a component
input or a number, and the statement can sit under `if setting.flag`. When the
parent gives no block-wide R2D2 prior, the same address takes a full
`r2d2(...)` for that margin alone, a direct law such as
`Exponential(setting.rate)`, or a known value
`sd(shift, parentblock(:p)) = setting.sd`. A direct law or known value cannot
read a parameter of the member, because the parent samples the SD first.

For RK prediction, select groupings by the authored field name.
`rk_design_binder(fit; resample_groups=[:site])` selects the parent's
site effects and member margins joined through `parentblock(:p)`. Select a
member's own grouping, including `hsgp(...; by=setting.group)`, with
`:group`. The inputs in `binder.level_inputs` take zeros for a prediction
without group effects. To draw effects for new levels, use
`rk_new_population_effects(binder, design, U; seed=42)`, where the columns
of `U` are posterior draws of the fit.

RKPPL uses the population law at each fitted draw. A member input has
one array per member and draw, in fitted member order. Changing one
member's level count leaves every other member's draws unchanged.
If each member shares an R2D2 budget across its random intercept and
population slope, the new intercepts use that member's fitted scale.
A saved fit supports the same group draws.

To pair predictions across designs with the same ordered levels, reuse
the effects or keep the seed and original draw positions fixed. For example,
to reproduce the effects for columns 3 and 1 in that order, call
`rk_new_population_effects(binder, design, U[:, [3, 1]]; seed=42, draw_positions=[3, 1])`.
RKPPL's keyed `prepare_generated` query draws Gaussian innovations using
ReactiveKernels' counter-based random numbers. Each record member has its own
key, so changing another member's level count leaves these draws unchanged.
The switch changes the values for a given seed once, preserving their law.
Rebuild paired predictions together after upgrading, or save the effect arrays
for exact replay. Student-t blocks and draws conditional on readings keep
their previous streams.

Named returns remain available as RK graph ports even when no parent
expression consumes them. For example, `return (; curve, scale)` from
`meters` exposes `:meters_curve` and `:meters_scale`, which can be requested
with `ReactiveKernels.prepare(fit.model.spec; have, want, bound)` or composed
with another kernel. These values follow the design's record order.

A member's values are also available without being returned.
`brm_output(fit, :shift; submodel=(:meters, :left))` says where the graph holds
one: `name` is the graph value to put in `want`, and `member` is the entry of it
that belongs to `:left`. `rk_draw_values(fit, U, (:shift,);
submodel=(:meters, :left))` reads it at each draw. For a declaration that the
member's settings leave out, both stop with an error that lists the values the
member has. Components called once take the same address, `submodel=:left` or
`submodel=(:left, :part)` for a call inside another component. Ask for the
address again after `reprocess`.

If a value reads a parameter that no response reaches, the fitted draws do not
determine it, and `brm_output(…).kind` is `:generated_quantity`. Draw those
parameters once with `batch = rk_generated_draws(fit, U; seed=1)` and pass
`batch` in place of `U`. Every value of the member then comes from the same
draw, on the fit and on a `reprocess` design.

To read such a member with a graph reader of your own, for example to predict
it for new sites together with the others, pass the batch to
[`rk_generated_replay`](@ref):

```julia
(; backend, points) = rk_generated_replay(fit, batch)
```

The graph of `fit` leaves out what no response reads. The graph of `backend`
holds it, so `:meters_curve` there has an entry for the unmeasured member too.
Each column of `points` is one draw in the coordinates of `backend`. It has the
fitted parameters at their values in `U`, and the unmeasured member's own
parameters at the batch's draw. Use `backend` and `points` wherever you would
use `fit` and `U` to read or predict. To sample, use `fit`.

Query a member's observation draws with
`brm_output_coordinates(descriptor, :y, names; role=:posterior_predictive,
submodel=(:meters, :left))`. The same call reads a member that observes its
field in a plate of its own, `setting.y[s] .~ Normal.(loc[s], scale)`: the
coordinates cover that member's readings in subject order, and
`role=:pointwise_loglik` selects its log densities, one per subject.
For a member with a formula predictor, use `brm_term_coordinates` with the
same `submodel` address to select its term parameters, such as
`parameter=:basis_weights` on a time smooth.
For a shared intercept margin, `brm_ranef_sd_coordinates(descriptor,
:shift, names; id=:p, submodel=(:meters, :left))` selects the fitted
between-site standard deviation for the member's `shift` predictor, with the
link of that predictor. When
that SD is measured against a parameter of the member, it is the product of two
coordinates: add `relative=true` to get both, or read the SD and the site
effects from `brm_ranef_draws(descriptor, draws, names; id=:p)`.

Use `merge(structure_a, structure_b, priors_a, priors_b)` for fragments that
share one namespace. Put structure first and priors last within each scope;
moving a cell-local prior outside the plate changes the model. A name has one
declaration, so two fragments that declare the same name are refused, as two
statements of one block are, with both statements in the message. A retained
builder can bind new data; `reprocess(backend, new_data)` instead preserves
the fit's preprocessing. These are different operations.

The [Warfarin example](warfarin.md) combines group predictors, nonlinear
time courses and observations on several axes.

## Drawing new subjects in a compiled reader

The fit below has three groups. To draw a correlated intercept and slope for
five new groups, keep the fit's packed draw and change only the count. The
query generates standard normals and applies the scales and correlation of
that draw. Its output has one matrix per block, even with just one block.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:NewGroupsGuide), raw"""
using BayesianRegressionModels, Distributions

builder = @brm begin
    mu ~ 1 + x + (1 + x | q | g)
    y .~ Normal.(mu, 1)
end
model = builder((; g=[1, 2, 1, 3], x=[0.1, 0.3, 0.5, 0.7], y=[0.1, 0.2, 0.3, 0.4]))
""", :model; title="Correlated intercepts and slopes for three groups", require_stan=true)
```

Build the reader from this model. The same compiled function draws effects
for one group and for five groups.

```@example new_groups
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsCpp
model = Main.BRMDocsComparisons.example_module(:NewGroupsGuide).model # hide
fit = RKBRMI(model)
binder = rk_design_binder(fit; resample_groups=:g)
q = rk_new_population_query(binder, (; g=[4, 4]))
draw = prepare(entry_kernel(q))
streams = rk_new_population_keys(binder, 19)
u = fill(0.35, length(coordinate_names(fit.model.layout)))
data = entry_data(q)
one_group = draw(u, data, streams, Int64(9))
five = merge(data, (; counts=(; b_q_g=5)))
effects = draw(u, five, streams, Int64(9))
expected = rk_new_population_effects(binder, (; g=collect(4:8)),
    reshape(u, :, 1); seed=19, draw_positions=[9])
@assert effects.b_q_g ≈ expected.b_q_g[:, :, 1]
entry = cpp_entry(q; name=:new_groups)
wasm = cpp_wasm_bindings(entry)
(q.sites, size(one_group.b_q_g), size(effects.b_q_g))
```

In the host language, pass the fitted vector, the data record, the record
of keys and the absolute draw position in that order. Blocks using the same
grouping share a count. Each has a separate site in `q.sites`, which gives its
grouping columns, count field and output name. Results follow
`binder.level_inputs` order. Row order is the binder's level order.

Change only `data.counts` between designs. Keep `data.widths` fixed at
the fit's number of terms or basis functions per matrix. Grouped curves
also return a vector for each scalar effect on a curve parameter.
The fitted transformation can
still need runtime inputs to locate parameters in `u`. In this example,
`data.fitted.g_fit_levels` holds the three original levels even when
requesting five new ones. Inspect the fitted inputs before distributing a
reader, as they can include labels from the fit.

For each site, join the seed in decimal, each column name in order and the
full site name with one zero byte between fields and none at the end.
Hash the UTF-8 bytes with SHA-256. Read bytes 1 through 8 in big-endian
order. For `19`, `g`, `b_q_g.z` this gives `0x8b2e64f90b1374e8`. Pass the
bits unchanged as a signed 64-bit integer. Do the same for the positive
position, so `2^64 - 1` travels as `-1`. Preserve all 64 bits in JavaScript
with `BigInt`. For example, compute the key once outside the draw loop.

```js
async function siteKey(seed, columns, site) {
    const text = [seed.toString(), ...columns, site].join("\0");
    const bytes = new TextEncoder().encode(text);
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    return new DataView(digest).getBigInt64(0, false);
}
const streams = { "b_q_g.z": await siteKey(19n, ["g"], "b_q_g.z") };
const position = BigInt.asIntN(64, (1n << 64n) - 1n);
```

In the generated JavaScript binding, `new_groups({unconstrained: u, data,
streams, position}).b_q_g` has fields `rows`, `cols` and `data`. The last
holds the matrix entries in column-major order.

RKPPL consumes the normals in column-major order, so changing
the number of levels can change the draws in later columns. To pair designs,
keep the ordered levels, seed and positions fixed. Compile C++ with
`-ffp-contract=off` for agreement with Julia.

This query draws whole Gaussian blocks. Use `rk_new_population_effects`
for Student-t mixing weights, retained margins, groups conditioned
on readings and record members with individual level tables.
