# Adaptive centering

Adapt the coordinates of hierarchical Gaussian effects during warmup while
preserving the model's posterior. Different groups, margins and HSGP
frequencies can benefit from different amounts of centering.

## Coordinates and the posterior

A noncentered scalar effect is `b = tau*z`, with `z ~ Normal(0,1)`.
A centered effect samples `b ~ Normal(0,tau)` directly. Partial centering
uses `u = tau^c*z`, so `b = tau^(1-c)*u`. The endpoints `c=0` and `c=1`
are NCP and CP. A coordinate change includes its Jacobian; it does not
change the prior or add information.

```@example centering_identity
using Distributions
tau, z = 0.3, 1.2
controls = [0., 0.5, 1.]
logdensities = [logpdf(Normal(0, tau^c), tau^c*z) + c*log(tau) for c in controls]
@assert all(v -> isapprox(v, logpdf(Normal(), z)), logdensities)
collect(zip(controls, logdensities))
```

Weakly informed groups often suit NCP, while dense measurements can favor
CP. Correlation, uncertain scales and unequal group sizes make a single
choice less useful. For correlated blocks the partial coordinates use
conditional means and scales in a defined ordering, not independent
rescaling of each marginal.

## An ordinary hierarchy

Eight schools has eight estimated effects, one population location and one
between-school scale. The known measurement SDs differ across schools.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:CenteringGuide), raw"""
model = (@brm begin
    theta ~ 1 + (1 | schools | school)
    y .~ Normal.(theta, sigma)

    effect(theta, Intercept) ~ Normal(0, 5)
    sd(:, schools) ~ Cauchy(0, 5)
end)((; school=collect(1:8), y=[28., 8., -3., 7., -1., 1., 18., 12.],
    sigma=[15., 10., 16., 11., 9., 11., 10., 18.]))
""", :model; title="Eight schools in conventional coordinates", require_stan=true)
```

`SBBRMI` defaults to conventional noncentered random effects.
`centered_groups=(:school,)` chooses a fixed centered Stan representation.
RK emits noncentered effects; its adaptive wrapper changes the sampler's
frame at runtime. Exact-total and S2Z coordinates are separate preparation
choices described in the [terms reference](terms-reference.md).

## The fitting workflow

For Stan, prepare `SBBRMI(model; total_groups=())`, instantiate its density
with `stan_instantiate`, then call
`adaptive_centering_problem(sb, problem, ad_backend)`. For RK, prepare
`RKBRMI(model)` and `rk_logdensity_problem(rk; ad_backend)`, then pass
`rk`, that problem and the same backend to `adaptive_centering_problem`.
WarmupHMC samples the wrapped problem. Its completion-based workflow runs
independent chains; a fit receipt must report any omitted chains.

Inspect `adaptive_centering_blocks` and `adaptive_centering_controls` to
relate controls to model quantities. `adaptive_centering_cells(model)` lists
every cell as plain data, in the wrapper's cell order: what a random-effect
cell is centred on (population coefficient, factor levels, containing cells), the
earlier terms it conditions on, and each block's scales, correlation and
mixing. Its docstring states the map those rows define, so code outside BRM
can rebuild the wrapper's exact map and Jacobian, for example in another
language. An HSGP cell's log scale need not be rebuilt from its row:
[`adaptive_centering_scale_table`](@ref) collects the rows into numeric arrays and
[`adaptive_centering_log_scale`](@ref) computes it from them, natively or in the
source ReactiveKernels' `jax_source` and `cpp_source` emit.

For a factor slope, the per-level projection uses the fitted levels and reference of
the random-effect term. For example, suppose `h` takes values 2, 3 and 4.
With `1 + factor(h; ref=3) + (1 + factor(h; ref=3) | a)`, a group containing
all three levels has two slope locations, the population contrasts for 2
and 4 against 3. If the population and group terms use different references
or a group lacks a level, inspect the weights in each cell's `location.terms`.
They come from the fit on that group's rows.

The separate RK chart returned by `rk_centering_cells` covers these slopes
too. Its `design` lists each as `(; column, level)`, the data column and
fitted level whose indicator the slope multiplies.

Earlier versions could omit these contributions or use another level's
coefficient. If the correction changes a location, WarmupHMC rejects the
old controls before restoring a position. Resume or back-transform that
checkpoint with the original BRM version, or start a fresh run. Unchanged
locations need no migration for this correction. Draws already in model
coordinates remain valid. With grouping means separated, a contribution
common to all groups can cancel in the contrasts. The compatibility check
uses the resulting locations. Turning off `block_means` leaves the factor
correction in place.

From BRM 0.3.186, a column computed from data in the model body enters the
locations like a supplied column. For example, with `x = log.(dose)` and
`mu ~ 1 + x + (1 | g)`, the slope of `x` contributes to each group’s
intercept location with weight equal to the group mean of `log.(dose)`.

WarmupHMC rejects older controls when this changes a location or the split
of grouping means. There is one extra case on `RKBRMI`. Between the
coefficient fix and this release, `mo(u)` with a computed `u` and
`factor(site)` with a computed `site` could already use the new locations.
Their controls lack the new marker, so they too require the original BRM
revision to resume. Alternatively, start a fresh run. Draws already in
model coordinates remain valid.

BRM versions that require WarmupHMC 0.3.66 save the rule behind such
locations as the `definition` of WarmupHMC's indexed map. They refuse a
checkpoint that an earlier version wrote under one of these rules, even if
the location is the same. Let such a run finish on the version that started
it. This also applies to a replay whose locations follow its own rows.
Checkpoints of models without such a location still resume.

From 0.3.191, `reprocess(sb, new_data)` on an `SBBRMI` centres each group
using its rows in `new_data`. For example, the weight of `x` in a group
intercept now uses the mean for that group on the new rows. With frozen
preprocessing the replay keeps fitted scales, factor levels and walk steps.
A group with no new rows keeps its coordinates. To use this change with an
older saved replay, repeat `reprocess` from the fit. WarmupHMC rejects older
controls where the location or the split of grouping means changed.
Resume those runs with the original version or start fresh.

A replay of an `RKBRMI` fit, `reprocess(rk, new_data)` or
`RKBRMI(model, state)`, has the cells of a model fitted on the replay's rows.
Each group's weights come from its rows there, read with the fit's levels,
standardization and constants. A fitted group without rows in the replay
keeps its coordinates, and its cells are centred on their matched population
coefficients alone. `rk_centering_cells` covers these replays.

Through 0.3.179 these cells read the fitted rows instead, and those inside a
record component standardized the new rows anew. Where that changes a location,
WarmupHMC also rejects the controls of a run on such a replay. Runs on the
fitted data are not affected.

When two groupings vary the same coefficient, as in
`mu ~ 1 + (1 | a) + (1 | b)`, a constant can move between the intercept and the
mean of either grouping's effects without changing the predictor. No centering
of a level removes that direction. The wrapper therefore samples the intercept
plus the groupings' weighted means, each of those means, and the contrasts
between levels. It does the same for a slope, on a covariate or a factor. This is
a fixed change of coordinates with a Jacobian determinant of one: the model, its
priors and the returned draws stay the same. The rows of such a grouping in
`adaptive_centering_controls` have `level = :mean` or `(:contrast, level)`. Pass
`block_means = false` for one cell per level instead, which is also what
`adaptive_centering_cells` lists. `adaptive_centering_frame(rk)` describes the
default (an `SBBRMI` also needs its `unc_names`) and takes the same keyword.
Before 0.3.194 it left the grouping means out unless you passed
`block_means = true`.

The sampler's positions are therefore not the model's coordinates. The returned
draws are, but a position you pass as `init` is read in the sampler's coordinates.
Map a model point, such as one of [`brm_start`](@ref), first:

```julia
to_sampler = WarmupHMC.InverseFunctions.inverse(WarmupHMC.reparametrizer(adaptive))
init = [last(to_sampler(start)) for start in brm_start(rk; chains = 4)]
```

The wrapper exposes a grid from zero
to one per supported cell. A position loss measures scale variation in
candidate frames; a gradient loss measures position–gradient dependence.
WarmupHMC chooses each control from these losses during warm-up, so no pilot
fit is needed.

A `cdar` walk starts by default in level-path coordinates
(`cdar_coordinates = :level`). Each path group's absolute level includes
the intercept and common group effect. WarmupHMC adapts each state between
that level and its standardized innovation. At the innovation endpoint
the map works with deviations from the baseline directly, preserving
innovations too small to change the baseline in floating-point arithmetic.

To reconstruct this map, use `adaptive_centering_frame(rk; fields=true)`
or `adaptive_centering_frame(sb, unc_names)`. Its `cells` list the pair
controls, followed in control order by the states in `chains`. Each state
gives its starting regression weight `phi` and centering fraction `c`.
Follow `stages` for the order of computation. For example, a walk whose
baseline includes an `rw` contribution must read the transformed increments
before mapping its states. The `fixed` data describe the projected baselines,
scale shifts and rotations into common effects and contrasts. The
[`adaptive_centering_frame`](@ref) docstring gives the equations.

For per-innovation cells only, pass `cdar_coordinates = :innovations` to
both `adaptive_centering_cells` and the wrapper. The two-table function
raises for active level walks.

When a shared walk's innovations are small compared with the noise in the
data, default warm-up can fail: some chains stay in coordinates that mix
poorly at small scales, and the fit can miss the lower tail of the walk's
standard deviation. On our synthetic panels with such weak walks, the maximum
R-hat exceeded 1.01 in 14 of 26 completed fits, and one more fit kept too few
chains. Check R-hat, divergences and effective sample sizes, and do not use
the draws of a fit that fails them.

No setting is reliable for both weak and strong walks yet. The default stayed
at or below 1.01 in all 9 fits on panels with strong walks. With
`cdar_coordinates = :innovations`, the maximum R-hat exceeded 1.01 in 5 of 21
fits on the weak panels and in all 6 on the strong ones. Do not choose between
the two from a trial fit. Do not use WarmupHMC's `scale_centering = true` for
this either: it is deprecated, because it chooses the centering from a first
run whose draws it discards.

Returned `posterior_position` draws are in the original model frame.
Checkpoint positions may be in the sampler's adapted frame. Keep their
frame and control metadata when resuming or auditing a fit; do not feed
checkpoint coordinates directly into ordinary prediction.

## HSGP frequencies

The same idea applies to HSGP weights: each basis function has a spectral
scale determined by its frequency and the GP hyperparameters. Low and high
frequencies need not select the same centering.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:CenteringSurfaceGuide), raw"""
model = (@brm begin
    mu ~ 1 + hsgp(time; k=8, domain=(-1.5, 1.5))
    y .~ Normal.(mu, sigma)

    effect(mu, Intercept) ~ Normal(0, 1)
    sd(mu, hsgp(time)) ~ Exponential(1)
    sigma ~ Exponential(0.3)
end)((; time=collect(range(-1, 1; length=9)),
    y=[-0.4, -0.5, -0.1, 0.2, 0.6, 0.8, 0.5, 0.2, 0.1]))
""", :model; title="One control per HSGP weight", require_stan=true)
```

Stan's adaptive wrapper supports ordinary Gaussian and R2D2 blocks, supported
HSGP weights, CAR and S2Z cells, and population coefficients whose prior scale
is a parameter. Each such coefficient is one cell, centred on its prior
location at its prior scale: an R2D2 coefficient (whole-predictor, or under a
joint `include` budget), a `Normal(m, s)` coefficient whose `s` is sampled (or
a product, quotient or power of sampled positives), and a Horseshoe
coefficient. Numeric slopes, factor levels and categorical contrasts are all
covered. A coefficient with a constant or data scale has no cell, and nor
does the R2D2 coefficient of a model-valued column such as a gathered latent
field, whose scale divides by that column's variance per draw, or a predictor
whose coefficients' prior families differ (a bounded prior beside `Normal`
ones); a warning names those.
`population = false` keeps every population coefficient in its emitted frame. Grouped HSGP weights can use correlated
levels and group-specific scales; their conditional ordering is fixed by
the fitted levels. `ranef_order=:learned` applies to supported ordinary
correlated blocks. Bounds that depend on other sampled parameters are
outside the HSGP adaptive-scale surface. Extremely small spectral scales
use a smooth numerical floor; controls observed only on that floor stay
noncentered.

RK's wrapper currently covers ordinary Gaussian effects with sampled scales,
and R2D2 and Horseshoe population coefficients as cells. In a top-level
joint R2D2 budget, the population and group effects can share a computed
`reference_scale`. RK follows helper calls through local assignments and a
single return. The result must reduce to supported scale operations such as
products, quotients, square roots and literal powers of positive scales.
Recursive helpers are unsupported. RK accepts only a literal or data scale
in `Normal(m, s)`, so it has no shared-scale cells for that prior.
Bounded or Student-t blocks, known level covariance and stratified group
blocks have narrower support. Unsupported field cells pass through in
their original frame. Check the prepared block inventory before assuming
that every latent quantity adapts. SVI's learned centering optimizes its
variational objective; it is a separate procedure, though its controls can
initialize supported MCMC adaptation.

## What a comparison can establish

The recorded eight-schools study compares fixed coordinates with position
and gradient adaptation. The figure uses minimum scientific-quantity bulk
ESS per total gradient, relative to NCP; pilot gradients are included.
These are historical single-chain runs with 10,000 retained draws per arm,
not current runtime benchmarks or evidence of multichain convergence.

```@eval
isdefined(Main, :BRMGuideFigures) || Base.include(Main, joinpath(Main.BRMDocsComparisons.REPOSITORY_ROOT, "docs", "guide_figures.jl"))
Main.BRMDocsComparisons.figure(Main.BRMGuideFigures.centering_efficiency();
    caption="Recorded eight-schools efficiency relative to fixed NCP. The denominator includes warmup and any pilot. Each arm retained one chain of 10,000 draws; the research receipt records versions, seeds and diagnostics.")
```

```@eval
Main.BRMDocsComparisons.results_table("research/centering_refresh/results/eight/comparison.tsv";
    columns=[:method => "Method", :min_bulk_ess => "Minimum bulk ESS",
        :divergences => "Divergences", :total_gradients => "Total gradients"])
```

Adaptation does not guarantee greater efficiency. Check divergences, bulk
and tail ESS, R-hat across independent chains, and agreement in scientific
quantities. Compare the same posterior and count all fitting work. A short
pilot that misses a region can select poor coordinates for a later fit.

## Reproduce

The [research index](https://github.com/nsiccha/BayesianRegressionModels.jl/tree/ns/devibe/research/adaptive_centering)
links the motorcycle, eight-schools, radon, pupil, pupil-scale, air and RBesT
protocols, source provenance and scripts. Their figures and draws are
regenerated outside the repository; the page reads small recorded summaries.
For adaptive fitting in a full model, continue to the
[Warfarin example](warfarin.md).
