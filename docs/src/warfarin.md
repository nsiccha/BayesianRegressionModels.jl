# Warfarin PK/PD

Thirty-two subjects took one oral dose of warfarin, 1.5 mg per kg of body
weight. Their plasma warfarin concentration was measured for up to 120 hours,
and their prothrombin complex activity, the anticoagulant effect in percent of
normal, for up to 144 hours. The data are O'Reilly's warfarin data as
Sebastian Weber distributed them with his StanCon 2018 example
([the file and its licence](https://github.com/nsiccha/BayesianRegressionModels.jl/tree/ns/devibe/research/warfarin/data)).

This page fits that example's models in BRM, on all 32 subjects, and shows
what they estimate:

- Weber's two-stage workflow: a population PK model, then a turnover PD model
  that takes each subject's PK posterior medians as fixed inputs;
- a joint model: one posterior, in which the PD data also inform the PK
  quantities;
- SAEM estimates of the PK and the joint model, beside their MCMC posteriors.

Every declaration below is read from the checked-in scripts when the docs are
built, and every table and figure comes from `research/warfarin/fit.jl`,
`research/warfarin/saem.jl`, `research/warfarin/rk_check.jl` and
`research/warfarin/figures.jl`.

```@eval
Main.BRMDocsComparisons.evaluate_source_prelude(
    Main.BRMDocsComparisons.example_module(:warfarin),
    "research/warfarin/reproduce.jl";
    before=:warfarin_pk_brmi,
    starting_at="StanBlocks.@deffun begin",
)
Main.BRMDocsComparisons.example_module(:warfarin).include(
    joinpath(Main.BRMDocsComparisons.REPOSITORY_ROOT, "research", "warfarin", "figures.jl"))
nothing
```

## The data

```@eval
using Markdown
d = Main.BRMDocsComparisons.example_module(:warfarin).warfarin_data()
Markdown.MD(Markdown.Paragraph([
    "`warfarin_data()` reads the file into one entry per subject (dose, weight) ",
    "and one vector per subject and channel (sampling times, observations): ",
    "$(length(d.subject)) subjects, $(sum(length, d.pk_dv)) concentration ",
    "measurements and $(sum(length, d.pd_dv)) activity measurements. ",
    "Five concentrations measured half an hour after the dose, all zero, are ",
    "left out, as in Weber's data preparation: the model lets the lag before ",
    "absorption be as long as one hour, so a measurement inside the lag carries ",
    "no information about the parameters.",
]))
```

## Stage 1: population PK

A one-compartment model with first-order absorption and a lag before
absorption starts. Each subject has four parameters: the lag time `tlag`, a
logistic fraction of one hour; the absorption rate `ka`; the clearance `CL`
and the volume `V`, which scale with body weight relative to 70 kg with the
allometric exponents 0.75 and 1. Each is a population value plus an
independent subject effect on the log (for the lag, the logit) scale, written
as a linear predictor with a random intercept; the weight scaling is a formula
`offset`. The plate computes the closed-form concentration course of one
subject, and observes it with Weber's `gamma2_overdisp` family, a gamma
distribution with mean `mu` and variance `sigma² + mu² / kappa`; `kappa` is
scaled by 25.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:warfarin),
    Main.BRMDocsComparisons.source_function(
        "research/warfarin/reproduce.jl", :warfarin_pk_brmi,
    ),
    :warfarin_pk_brmi;
    title="Population PK",
    require_stan=true,
)
```

The population priors, the half-normal priors on the four subject SDs, the
maximal lag of one hour and the overdispersion scaling are Weber's. One
spelling differs from his Stan program: `log_inv_logit(x)` is written
`-log1pexp(-x)`, the same function.

### Estimates

Four chains of WarmupHMC's quorum sampler, 1000 draws each; the run keeps the
first three chains that finish. The table gives each population quantity on
its natural scale: posterior median, 95 % interval, split R-hat, and bulk and
tail effective sample sizes.

```@eval
Main.BRMDocsComparisons.results_table(
    "research/warfarin/results/pk/population.tsv";
    columns=[:quantity => "quantity", :unit => "unit", :description => "",
             :median => "median", :q025 => "2.5 %", :q975 => "97.5 %",
             :rhat => "R-hat", :ess_bulk => "bulk ESS", :ess_tail => "tail ESS"],
)
```

```@eval
m = Main.BRMDocsComparisons.example_module(:warfarin)
Main.BRMDocsComparisons.figure(m.ppc_spec("pk", "pk_dv"; ylabel="warfarin (mg/L)");
    caption="Stage 1, population PK: posterior predictive median with its 50 % and 95 % bands (blue) and the observed concentrations, one panel per subject.")
```

Each panel is one subject: the observed concentrations, and the median with
the 50 % and 95 % bands of the posterior predictive distribution at the
sampling times. The bands include the observation noise, so a well-fitted
subject has about half its points inside the inner band. The figures on this
page are drawn when the docs are built, from the committed tables.

## The handoff

The PD stage takes, for each subject, the posterior medians of `log(tlag)`,
`log(ka)`, `log(CL)` and `log(V)` from the PK fit, with the weight effect
inside `log(CL)` and `log(V)`. They enter the PD model as the data columns
`pk_log_tlag`, `pk_log_ka`, `pk_log_cl` and `pk_log_v`
(`research/warfarin/results/pk_subject_medians.tsv`), not as parameters, so the
PD data cannot update them and the PK uncertainty does not reach the PD
predictions.

## Stage 2: turnover PD

Prothrombin complex activity `R` is produced at a constant rate `kin` and
removed at the rate `kout R`; warfarin inhibits the production:
`dR/dt = kin (1 - C / (C + EC50)) - kout R`, with `R(0) = R0 = kin / kout`,
the steady state before the dose. Each subject has `R0`, the turnover time
`1/kout` and `EC50`, each a population value with an independent subject
effect on the log scale. The plate solves the ODE for one subject with Stan's
`ode_rk45_tol` at that subject's fixed PK medians, and observes the activity
with the same gamma family, `kappa` scaled by 625.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:warfarin),
    Main.BRMDocsComparisons.source_function(
        "research/warfarin/reproduce.jl", :warfarin_pd_brmi,
    ),
    :warfarin_pd_brmi;
    title="Turnover PD on fixed PK medians",
    require_stan=true,
)
```

The solver settings are Weber's: start at `t = -1e-4`, relative tolerance
`1e-5`, absolute tolerance `1e-3`, at most 500 steps.

### Estimates

```@eval
Main.BRMDocsComparisons.results_table(
    "research/warfarin/results/pd/population.tsv";
    columns=[:quantity => "quantity", :unit => "unit", :description => "",
             :median => "median", :q025 => "2.5 %", :q975 => "97.5 %",
             :rhat => "R-hat", :ess_bulk => "bulk ESS", :ess_tail => "tail ESS"],
)
```

```@eval
m = Main.BRMDocsComparisons.example_module(:warfarin)
Main.BRMDocsComparisons.figure(m.ppc_spec("pd", "pd_dv"; ylabel="prothrombin complex activity (%)");
    caption="Stage 2, turnover PD on the fixed PK medians: posterior predictive bands and the observed activity, one panel per subject.")
```

## The joint model

The joint model declares the four PK and the three PD subject quantities
once. Both plates read the same latent PK values: the PK plate predicts the
concentrations, the PD plate solves the turnover ODE driven by them. So the
PD data update the PK quantities too, and the PK uncertainty reaches the PD
predictions. The observation families are unchanged, and the two channels
keep independent residuals: they are measured at different times, in
different units.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:warfarin),
    Main.BRMDocsComparisons.source_function(
        "research/warfarin/joint_reproduce.jl", :warfarin_joint_brmi,
    ),
    :warfarin_joint_brmi;
    title="Joint PK/PD",
    require_stan=true,
)
```

### Estimates

```@eval
Main.BRMDocsComparisons.results_table(
    "research/warfarin/results/joint/population.tsv";
    columns=[:quantity => "quantity", :unit => "unit", :description => "",
             :median => "median", :q025 => "2.5 %", :q975 => "97.5 %",
             :rhat => "R-hat", :ess_bulk => "bulk ESS", :ess_tail => "tail ESS"],
)
```

```@eval
m = Main.BRMDocsComparisons.example_module(:warfarin)
subjects = unique(r.source_subject for r in m.table("joint", "ppc.tsv"))[1:8]
Main.BRMDocsComparisons.figure(m.ppc_spec("joint", "pk_dv"; ylabel="warfarin (mg/L)", subjects);
    caption="Joint model, PK channel, first eight subjects: posterior predictive bands and the observed concentrations.")
```

```@eval
m = Main.BRMDocsComparisons.example_module(:warfarin)
subjects = unique(r.source_subject for r in m.table("joint", "ppc.tsv"))[1:8]
Main.BRMDocsComparisons.figure(m.ppc_spec("joint", "pd_dv"; ylabel="prothrombin complex activity (%)", subjects);
    caption="Joint model, PD channel, the same eight subjects: posterior predictive bands and the observed activity, from the same posterior.")
```

### Two-stage against joint

```@eval
m = Main.BRMDocsComparisons.example_module(:warfarin)
Main.BRMDocsComparisons.figure(m.population_spec();
    caption="Population estimates of the two-stage fits (blue) and the joint model (orange): median and 95 % interval, one panel per quantity on its own scale.")
```

Each panel is one population quantity; the blue interval is the two-stage
estimate, the orange one the joint model's. The two agree on this data. The
PK quantities move by less than their interval widths: clearance at 70 kg
0.134 against 0.135 L/h, volume 8.05 against 7.97 L, absorption rate 1.09
against 1.07 per hour, lag 0.88 against 0.89 h. The PD quantities move as
little: baseline activity 99.1 against 99.0 %, turnover time 18.3 h in both,
EC50 1.12 mg/L in both, and the between-subject SDs of the log turnover time
(0.129 against 0.116) and of log EC50 (0.46 against 0.45) within a few
hundredths. What the joint model adds here is small because the PK posterior
is tight: 253 concentrations pin each subject's clearance and volume, so
fixing their medians loses little, and the PD data have little to say about
the PK quantities. The visible changes are on the noise side: the joint
model's PK noise scale is 0.37 against 0.34 mg/L and its between-subject SD
of log volume 0.149 against 0.135, since the PD channel now also weighs on
the latent PK values.

## SAEM beside MCMC

`brm_nlme_fit` estimates the same declarations by SAEM. It takes a model's
RKBRMI backend and NLMEEstimation's `saem`, starts every population quantity
at its prior median, and returns the population estimates under the model's
own names together with each subject's conditional modes.

```julia
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
using NLMEEstimation: saem, SAEMOptions
using Enzyme, Random

fit = brm_nlme_fit(RKBRMI(warfarin_pk_brmi()), saem;
                   rng=Random.Xoshiro(20261208),
                   options=SAEMOptions(; iterations=300, burnin=150))

exp(fit.estimates.point.log_cl0.Intercept)    # clearance at 70 kg (L/h)
only(fit.estimates.point.cl_bsv.sd)           # between-subject SD of log clearance
fit.estimates.eta.values                      # subject effects, one column per subject
```

The declarations put priors on the population quantities, so SAEM maximises
their marginal posterior, with the subject effects integrated out: the
estimate is a posterior mode (`MAP` in the table of fits below). The MCMC
columns summarise the same posterior by its median and 95 % interval. A mode
and a median differ where a posterior is skewed, as it is for the standard
deviations.

On RKBRMI a plate cell runs as Julia. `research/warfarin/reproduce.jl`
therefore gives each helper a Julia method beside its StanBlocks definition,
and the turnover ODE goes through BRM's `ode_rk45`, which needs
OrdinaryDiffEqLowOrderRK, SciMLBase and SciMLSensitivity loaded.
`research/warfarin/rk_check.jl` compares the two backends' log density and
gradient at five random points per model.

```@eval
Main.BRMDocsComparisons.results_table(
    "research/warfarin/results/rk_check/deviations.tsv";
    columns=[:model => "model", :ode_tolerances => "ODE tolerances",
             :parameters => "parameters", :logdensity => "log density",
             :logdensity_relative => "relative", :gradient_relative => "gradient, relative"],
)
```

Each row is the largest deviation between RKBRMI and the compiled Stan
program over the five points. The PK model is closed form and agrees to
rounding. The PD and the joint model solve the turnover ODE with the same
method in two implementations, and their deviation is the solvers' error: on
the PD model it falls from a relative 1.4e-4 at the declared tolerances to
5.0e-10 with both tolerances at 1e-8. Compiled Stan refuses the joint model's
gradient from a tolerance of 1e-6 on (`gamma_lpdf: Shape parameter is -nan`),
so the joint model is compared at its declared tolerances only.

### PK model

```@eval
Main.BRMDocsComparisons.joined_results_table(
    ["research/warfarin/results/saem/pk/population.tsv" =>
         [:quantity => "quantity", :unit => "unit", :description => "", :estimate => "SAEM"],
     "research/warfarin/results/pk/population.tsv" =>
         [:median => "MCMC median", :q025 => "2.5 %", :q975 => "97.5 %"]];
    on=:quantity)
```

```@eval
m = Main.BRMDocsComparisons.example_module(:warfarin)
Main.BRMDocsComparisons.figure(m.saem_population_spec("pk");
    caption="PK model: the MCMC posterior (blue, median and 95 % interval) and the SAEM estimate (orange diamond), one panel per quantity on its own scale.")
```

All ten SAEM estimates lie inside the MCMC 95 % intervals. The lag, the
absorption rate, the clearance and the volume are within 0.6 % of the
posterior medians. The largest difference is in the between-subject SD of the
lag on the logit scale, 0.76 against a median of 0.63, where the posterior
interval runs from 0.04 to 1.41.

### Subject parameters

```@eval
m = Main.BRMDocsComparisons.example_module(:warfarin)
Main.BRMDocsComparisons.figure(m.saem_subject_spec();
    caption="PK model, 32 subjects: each subject's SAEM conditional mode against its MCMC posterior median, with the line on which the two are equal.")
```

Each point is one subject: the mode of its parameters given the SAEM
population estimate, against its MCMC posterior median. Clearance and volume
agree within 1.2 % for every subject. The absorption rate differs by up to
25 % (subject 3) and the lag by up to 18 % (subject 100); half the subjects
differ by less than 3.3 % and 1.1 %.

### Joint model

```@eval
Main.BRMDocsComparisons.joined_results_table(
    ["research/warfarin/results/saem/joint/population.tsv" =>
         [:quantity => "quantity", :unit => "unit", :description => "", :estimate => "SAEM"],
     "research/warfarin/results/joint/population.tsv" =>
         [:median => "MCMC median", :q025 => "2.5 %", :q975 => "97.5 %"]];
    on=:quantity)
```

```@eval
m = Main.BRMDocsComparisons.example_module(:warfarin)
Main.BRMDocsComparisons.figure(m.saem_population_spec("joint");
    caption="Joint model: the MCMC posterior (blue, median and 95 % interval) and the SAEM estimate (orange diamond), one panel per quantity on its own scale.")
```

All 18 SAEM estimates lie inside the MCMC 95 % intervals. Clearance, volume,
baseline activity, turnover time and EC50 are within 2.2 % of the posterior
medians. The absorption rate is 0.95 per hour against a median of 1.07, and
the lag 0.85 h against 0.89 h. The largest differences are again in
between-subject SDs whose posteriors reach down towards zero: 0.036 against a
median of 0.020 for log R0 (interval 0.0007 to 0.065), and 0.77 against 0.57
for the lag. The two PD noise parameters are below their medians, 0.64
against 0.81 and 0.107 against 0.130.

### Conditional modes with an ODE

```julia
using OrdinaryDiffEqLowOrderRK, SciMLBase, SciMLSensitivity

joint = brm_nlme_fit(RKBRMI(warfarin_joint_brmi()), saem;
                     rng=Random.Xoshiro(20261209),
                     options=SAEMOptions(; iterations=300, burnin=150),
                     ebes=(; require_convergence=false))

count(joint.ebes.converged)    # subjects with a conditional mode
```

After the SAEM iterations, `brm_nlme_fit` searches each subject's conditional
mode at the estimate. In the joint model the search finds a mode for 3 of the
32 subjects. `ebes=(; require_convergence=false)` keeps that outcome in
`joint.ebes`; without it the fit ends in an `EBEConvergenceError`. The
population estimates are computed before the search and do not depend on it.

```@eval
Main.BRMDocsComparisons.results_table(
    "research/warfarin/results/saem/joint/scan.tsv";
    columns=[:step => "step", :h_1e_3 => "spacing 1e-3", :h_1e_5 => "spacing 1e-5",
             :h_1e_7 => "spacing 1e-7"],
)
```

The table follows the conditional log-likelihood of subject 100, the first
in the data, along its R0 effect from the point where the search stopped. A
row is a number of steps, a column the size of a step in prior standard
deviations of the effect, and an entry the log-likelihood there minus its
value at the centre. A smooth log-likelihood would give entries proportional
to the step, a hundred times smaller from one column to the next. Here the
entries lie near three levels at every step size: 0, -0.009 and -0.07.

The solver chooses its steps to meet the tolerances the model declares
(relative 1e-5, absolute 1e-3). A small change of a parameter changes the
sequence of steps, and two sequences give solutions that differ by the
solver's error. The mode search compares log-likelihoods far closer together
than that error, so it cannot tell an increase from a jump. The subject
figure above is therefore the PK model's, whose concentrations are closed
form.

### The SAEM fits

```@eval
Main.BRMDocsComparisons.results_tables(
    ["PK" => "research/warfarin/results/saem/pk/fits.tsv",
     "joint" => "research/warfarin/results/saem/joint/fits.tsv"];
    columns=[:subjects => "subjects", :objective => "objective",
             :iterations => "iterations", :seconds => "seconds"],
    label="model",
)
```

The seconds are wall-clock on one thread of the machine that ran the fit,
from the call of `brm_nlme_fit` to its return: preparing and compiling the
model, the SAEM iterations and the search for the conditional modes. Like
the MCMC fits, each ran once, into its own directory under
`research/warfarin/results/saem/`, and the page reads the committed tables.

```@eval
Main.BRMDocsComparisons.receipts_table(
    ["PK" => "research/warfarin/results/saem/pk/receipt.tsv",
     "joint" => "research/warfarin/results/saem/joint/receipt.tsv",
     "RKBRMI against Stan" => "research/warfarin/results/rk_check/receipt.tsv"],
)
```

The joint fit and the comparison with Stan ran on the commit their receipt
names. That commit carried the changes to `brm_nlme_model` under the number
0.2.511, and they are released as
BRM 0.2.512.

## Sampling

```@eval
Main.BRMDocsComparisons.results_tables(
    ["two-stage PK" => "research/warfarin/results/pk/fits.tsv",
     "two-stage PD" => "research/warfarin/results/pd/fits.tsv",
     "joint" => "research/warfarin/results/joint/fits.tsv"];
    columns=[:dimension => "parameters",
             :chains_requested => "chains run", :chains_kept => "chains kept",
             :omitted_chains => "omitted", :draws => "draws",
             :divergent => "divergent", :divergent_pct => "divergent %",
             :seconds => "seconds"],
    label="model",
)
```

Each fit runs its chains through `completion_warmup_mcmc`, which returns once
three of the four hold their draws; the chain still warming up is left out
and named here. Divergent transitions are counted over the retained draws:
two in the PK fit and one in the PD fit, 64 of 3000 draws (2.1 %) in the joint
model, whose 242 parameters couple each subject's seven latent quantities
through the ODE. Every R-hat in the tables above is at most 1.014 and every
bulk ESS at least 246 (the lag's between-subject SD, whose posterior reaches
down to zero). The seconds are wall-clock on four threads of the machine that
ran the fit. The fits are not part of the docs build: each ran once, into its
own directory under `research/warfarin/results/`, and the page reads the
committed tables. The receipts say what they are the numbers of.

```@eval
Main.BRMDocsComparisons.receipts_table(
    ["two-stage PK" => "research/warfarin/results/pk/receipt.tsv",
     "two-stage PD" => "research/warfarin/results/pd/receipt.tsv",
     "joint" => "research/warfarin/results/joint/receipt.tsv"],
)
```

## Provenance

Weber's StanCon 2018 contribution, [Solving ODEs in the wild: Scalable pharmacometrics with Stan](https://github.com/stan-dev/stancon_talks/tree/master/2018-helsinki/Contributed-Talks/weber/stancon18-master),
holds the data, the two Stan programs
([PK](https://github.com/stan-dev/stancon_talks/blob/master/2018-helsinki/Contributed-Talks/weber/stancon18-master/warfarin_pk_tlagMax.stan),
[PD](https://github.com/stan-dev/stancon_talks/blob/master/2018-helsinki/Contributed-Talks/weber/stancon18-master/warfarin_pd_tlagMax_2.stan))
and the R scripts. The two-stage models here follow those programs statement
by statement, on the data as his `munge.R` prepares them. His notebook prints
no estimates, so the fits above have nothing published to be compared with;
they are BRM's own. The joint model is not part of his example.

## Reproduce

From the repository root, with the test environment bootstrapped
(`julia --project=test test/setup_env.jl`):

```sh
julia -t 4 --startup-file=no --project=test research/warfarin/fit.jl
```

It writes one directory of tables per fit under `research/warfarin/results/`.
The figures are AlgebraOfVega specifications in `research/warfarin/figures.jl`,
drawn from those tables when the docs are built; `julia
--project=research/adaptive_centering/plots research/warfarin/figures.jl`
writes PNG previews of them to a scratch directory. The lowering and `stanc`
checks of the three declarations run without a fit:

```sh
BRM_WARFARIN_RUNTIME=0 julia --startup-file=no --project=test research/warfarin/reproduce.jl
BRM_WARFARIN_JOINT_RUNTIME=0 julia --startup-file=no --project=test research/warfarin/joint_reproduce.jl
```

The SAEM fits and the comparison of RKBRMI with compiled Stan need
NLMEEstimation.jl and the ODE solver packages, which the test environment
does not carry. They run from a copy of it that adds them:

```sh
cp test/Project.toml test/Manifest.toml test/LocalPreferences.toml <scratch-env>/
julia --project=<scratch-env> -e 'using Pkg
    Pkg.develop(path="<NLMEEstimation checkout>")
    Pkg.add(["OrdinaryDiffEqLowOrderRK", "SciMLBase", "SciMLSensitivity"])'
julia --startup-file=no --project=<scratch-env> research/warfarin/saem.jl
julia --startup-file=no --project=<scratch-env> research/warfarin/rk_check.jl
```

`saem.jl` writes `research/warfarin/results/saem/` and `rk_check.jl` writes
`research/warfarin/results/rk_check/`.
