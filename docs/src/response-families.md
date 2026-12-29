# Response families

Specify the sampling distribution beside each response and use formulas for
any of its parameters. Links are explicit: `log(sigma) ~ 1 + x` declares a
positive scale, while `sigma ~ 1 + x` declares an unconstrained predictor.

## Support and parameters

Choose support first, then a parameterization whose priors you can interpret.
The [terms reference](terms-reference.md#Response-families) lists every mapped
constructor and the supported compositions.

| Response | Family examples | Parameters | Common explicit link |
| :--- | :--- | :--- | :--- |
| Real | `Normal(mu, sigma)`, `LocationScale(mu, sigma, TDist(nu))` | Location, scale; degrees of freedom | Identity for `mu`, log for scale |
| Positive | `Gamma(shape, scale)`, `InverseGaussian(mu, lambda)` | Shape/scale or mean/concentration | Log |
| Probability | `Beta(a, b)` | Two positive shapes | Log on shapes, or transform mean and precision |
| Binary/trials | `BernoulliLogit(eta)`, `BinomialLogit(n, eta)` | Log odds; trials are data | Identity on the log odds |
| Count | `Poisson(lambda)`, `NegativeBinomial2(mu, phi)` | Rate or mean/precision | Log |
| Unordered category | `CategoricalLogit(eta2, eta3, ...)` | Log odds against the first level | Identity on each log odds |
| Ordered category | `Ordinal(Cumulative(), ProbitLink(), eta)` | Predictor and inferred thresholds | Link supplied by the tag |
| Ordered category, thresholds given | `Ordinal(Cumulative(), ProbitLink(), eta, cuts)` | Predictor and the model's threshold vector (per group in a `@plate` cell) | Response holds codes `1:(length(cuts) + 1)` |
| Direction | `CircularVonMises(mu, kappa)` | Direction and concentration | Identity for direction, log for concentration |
| Joint real vector | `MvNormalCholesky([mu1, mu2], L)` | Mean vector, covariance factor | Identity for means |

Julia's `Exponential` and `Gamma` arguments are scales. BRM converts them to
Stan's rate convention when emitting Stan. `NormalCanon(eta, lambda)` uses
precision, `NegativeBinomial2(mu, phi)` has variance `mu + mu^2 / phi`, and
the scale in a Student-t model is not its standard deviation.

For a probit regression, write `norminvcdf(p) ~ 1 + x` and
`y .~ Bernoulli.(p)` or `k .~ Binomial.(n, p)`. On `RKBRMI` the likelihood
uses the linear predictor directly. At a predictor of 9, `p` rounds to 1 in
double precision, but an observed Bernoulli zero still contributes about
−43.63 to the log likelihood. Other expressions that read `p` receive the
probability.

This model uses one covariate in a real-valued measurement and a positive
waiting time. Each response has its own distributional predictors.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:ContinuousFamilies), raw"""
model = (@brm begin
    mu ~ 1 + x
    log(sigma) ~ 1
    log(wait_mean) ~ 1 + x
    y .~ Normal.(mu, sigma)
    waiting .~ InverseGaussian.(wait_mean, concentration)

    effect(mu, :) ~ Normal(0, 1)
    effect(sigma, Intercept) ~ Normal(-1, 0.5)
    effect(wait_mean, :) ~ Normal(0, 0.5)
    concentration ~ Exponential(1)
end)((; x=[-1., 0., 1.], y=[-0.2, 0.4, 0.8], waiting=[0.5, 0.9, 1.8]))
""", :model; title="Real and positive responses", require_stan=true)
```

## Counts and extra zeros

`HurdlePoisson(lambda, p_zero)` assigns probability `p_zero` to zero and uses
a zero-truncated Poisson for positive counts. With
`ZeroInflatedPoisson(lambda, zi)`, the ordinary Poisson component can also
produce zeros. These probabilities therefore have different meanings.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:CountFamilies), raw"""
model = (@brm begin
    log(lambda) ~ 1 + x
    logit(p_zero) ~ 1
    eta ~ 1 + x
    count .~ HurdlePoisson.(lambda, p_zero)
    successes .~ BinomialLogit.(trials, eta)

    effect(lambda, :) ~ Normal(0, 0.5)
    effect(p_zero, Intercept) ~ Normal(0, 1)
    effect(eta, :) ~ Normal(0, 1)
end)((; x=[-1., 0., 1., 2.], count=[0, 1, 0, 4],
    trials=[10, 10, 12, 12], successes=[2, 5, 8, 10]))
""", :model; title="Hurdle counts and trial outcomes", require_stan=true)
```

## Categories and thresholds

A nested formula gives `CategoricalLogit` its own coefficients for each
non-reference level. Plain vectors use sorted unique levels; a categorical
vector uses its declared level order. The first level has logit zero. Fitted
levels remain fixed during replay. `effect(choice, x) ~ Normal(0, s)` addresses
the nested formula's coefficients through the response: it sets `x`'s
coefficient in every non-reference level. When the formula is an intercept and
continuous data columns, as below, it is one predictor with a coefficient
column per non-reference level, and the number of levels is data: 3 and 4
levels build one program on both backends. Any other term, such as a factor
column or group-level effects, gives one predictor per non-reference level, and
there the number of levels sets the number of predictors. On the
ReactiveKernels backend the level labels are data, so responses that differ
only in their labels share one program.

An ordinal model supplies its location through thresholds, so its common
predictor has no intercept. `Cumulative()` has ordered thresholds;
`StoppingRatio()` has separate stage intercepts. Both accept `LogitLink()`,
`ProbitLink()` or `CloglogLink()`.

```@eval
Main.BRMDocsComparisons.comparison(
    Main.BRMDocsComparisons.example_module(:CategoryFamilies), raw"""
model = (@brm begin
    choice .~ CategoricalLogit.(@brm(1 + x))
    eta ~ 0 + x
    rating .~ Ordinal.(Cumulative(), ProbitLink(), eta)

    effect(eta, x) ~ Normal(0, 1)
end)((; x=[-1., -0.5, 0., 0.5, 1., 1.5],
    choice=["a", "b", "c", "a", "c", "b"], rating=[1, 1, 2, 2, 3, 3]))
""", :model; title="Unordered and ordered categories", require_stan=true)
```

A rating known only up to a range of categories, such as "marked to severe"
on a `0:4` scale, is coarsened evidence:
`y_min .~ coarsened.(Ordinal.(Cumulative(), ProbitLink(), eta), y_max)`.
Each row's response holds its lowest allowed category and `upper` its highest,
both inclusive, so equal labels are an exact rating, and the row contributes
the summed probability of its categories. Declare the levels on a
`CategoricalVector` to keep a level that no row observed.

## Observation mechanisms

Truncation conditions on being inside a sampling interval. Censoring records
a limit in place of an unobserved value. An interval-censored response is the
lower endpoint, and the likelihood is the probability of the interval
`(response, upper]`. A row open below gives `-Inf` as its response and
contributes `P(Y <= upper)`; a row open above gives `Inf` as its upper end and
contributes `P(Y > response)`. One response can mix those rows with closed
intervals, as classed data with an open lowest and highest class does. These
are different observations of the same base law.

| Observation | Declaration | Predictive quantity |
| :--- | :--- | :--- |
| Selected positive values | `y .~ truncated.(Normal.(mu, sigma); lower=0)` | Truncated values |
| Detection limit | `y .~ censored.(Normal.(mu, sigma), lloq, nothing)` | Values with the same clamping |
| Known interval | `y .~ interval_censored.(Normal.(mu, sigma), hi)` | Uncoarsened values from the base law |
| Partly missing continuous values | `mi(y) .~ Normal.(mu, sigma)` | A latent value for each missing row |
| Known relative precision | `y .~ weighted.(Normal.(mu, sigma), aweights(w))` | Normal SD `sigma / sqrt(w)` per row |
| Replicated or powered density | `y .~ weighted.(Normal.(mu, sigma), fweights(w))` | Base-law prediction with the density contribution raised to the weight |

The reference identifies supported base families. In `truncated` and
`censored`, use `nothing` to leave a side open. A lower `-Inf` or an upper
`Inf` has the same effect. For example, `truncated.(Normal.(mu, sigma), 0.5, Inf)`
keeps only the lower limit of 0.5. If the bounds are data columns, each
row can have its own open side.

Inside a predictor, `interval_censored(x; upper=lloq)` imputes a censored covariate.

## Mixtures and correlated outcomes

Each row of a mixture needs a vector of components and a vector of weights.
Use `vcat.(...)` to build a vector per row and `Ref(...)` to share a vector
across rows. With two location predictors and a shared weight vector, write
`y .~ MixtureModel.(vcat.(Normal.(mu1, s), Normal.(mu2, s)), Ref(share))`.
With fixed components and a probability predictor `logit(w) ~ 1 + x`, write
`y .~ MixtureModel.(Ref([Normal(0, 1), Normal(2, 1)]), vcat.(1 .- w, w))`.
Both declarations marginalize component membership. The reference describes allowed
component families. Stan can return membership probabilities as well as
predictive draws. RK supplies the density, gradient, pointwise likelihood and
membership probabilities, which it computes from a fit's unconstrained draws
(`brm_output_draws(rk, draws, names; logical=:y, role=:membership)`), but not
mixture prediction. Under `censored` and `interval_censored`, both backends
weigh each component by its probability mass of the row's evidence (the CDF at
or below a lower limit, `P(Y >= upper)` at or above an upper one, the interval
mass); `truncated` and frequency weights leave membership unchanged.

## A family chosen by data

`y .~ family_by.(code, D1.(...), ..., DK.(...))` observes each row by the law its
integer code selects, `code` in `1:K` in the order written. The code is data:
one compiled program serves every assignment of codes, so switching a row's
family rebinds data instead of building a new program.

```julia
y .~ weighted.(family_by.(model_type, Poisson.(mu), NegativeBinomial2.(mu, phi)),
               weights(w))
```

The code is one integer for every row or one per row, a data name or an
expression over data; a code outside `1:K` is refused when the model is bound.
The laws are scalar and share one value support. Each row evaluates only the
law its code selects, so an argument another law cannot take there is never
read. `weighted`, `truncated`, `censored` and `interval_censored` apply to the
selected law. Unlike a mixture, every row has one known law. RK supplies the
density, gradient and pointwise likelihood; Stan also supplies predictive draws.

A `@plate` cell observes its vector of rows the same way. Write the laws without
dots there:

```julia
@plate for i in eachindex(y)
    m = a .+ b .* x[i]
    y[i] ~ family_by(code[i], Normal(m, s), Laplace(m, s))
end
```

`RKBRMI` needs a vector of rows per cell. For a cell that observes one number,
use `SBBRMI`, or write the response as a formula.

One law can have bounds of its own. Only the rows its code selects are bounded.
A law that no row selects does not restrict the response, and the order of its
bounds is not checked:

```julia
y .~ family_by.(code, truncated.(Normal.(mu, s), 0, nothing), Normal.(mu, s))
```

`truncated` and `censored` work this way on both backends, also in a `@plate`
cell. On Stan, a bound around the whole `family_by` cannot be combined with a
`censored` law inside it. `RKBRMI` cannot yet fit three of these models:

- A bound column of one law holds `Inf`. The gradient can be `NaN`.
- `truncated` is around the `family_by` and around one of its laws. The gradient
  can be `NaN`.
- The bounded law is `NegativeBinomial2`. The density throws an error.

Use `SBBRMI` for them.

For the weighted Poisson and `NegativeBinomial2` model above, `brm_start(rk)`
can use the data to initialize an RKBRMI fit even when every row selects
`NegativeBinomial2`. The Laplace calculation needs the Enzyme repair
`logbeta_mixed_type_partials` for integer counts and a real dispersion.

With graph-mapped component laws, RKBRMI also exports unmodified and weighted
model-scope responses to JAX and C++. The Poisson/`NegativeBinomial2` example
above retains row weights and reads family codes as runtime data in both exports.

For residual correlation, declare
`L ~ LKJCovarianceFactor(2; scale_prior=Exponential(1), shape=2)` and observe
`[y1, y2] ~ MvNormalCholesky([mu1, mu2], L)`. This is a joint Gaussian
observation per complete row. Non-Gaussian residual copulas and partially
missing response vectors are outside that surface.

Continue to the [Warfarin example](warfarin.md) for responses with different
observation scales and a shared mechanistic model.
