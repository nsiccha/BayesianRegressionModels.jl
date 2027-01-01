using OrderedCollections

"""
    @brm formula_block
    @brm df formula_block

Parse a brms-style formula block into a [`BRMI`](@ref) (BRM Intermediate).

The one-argument form returns a function `model(df) -> BRMI` (the model
name is gensym-ed). The two-argument form bakes `df` in and returns the
`BRMI` directly. Inside `formula_block`, each line is one of:

- `lhs ~ rhs` — a sampling statement (likelihood or linear predictor).
- `(x, y, z) ~ rhs` — broadcast one RHS over several sampling LHSs, sugar
  for repeating the `~` row once per name. Each slot takes one ordinary
  sampling LHS; `[y1, y2] ~ ...` stays the joint multivariate response.
- `lhs = rhs` — a literal binding (named intermediate).
- `@plate for i in eachindex(x) ... end` — a group-local kernel cell. In
  `x[i] + sum(x)`, `x[i]` reads the cell's slice of the input and `sum(x)`
  uses the whole input vector. For an output `result[i] = ...`, read
  `result[i]` in the cell. The whole `result` is available after the plate.
  Bare assignments remain cell locals.
- `rows = groups(event_subject => subject)` — a model-scope binding: for each
  entry of `subject`, the indices of `event_subject` that hold it. A
  `@plate for i in …` cell reads a vector at them, `x[rows[i]]`, and observes
  `y[rows[i]] ~ …`; `@plate for p in groups(g; order = t)` iterates the groups
  of `g` itself (see [`groups`](@ref)).
- `effect(lp, coefficient) ~ Normal(location, scale)` — an SBBRMI
  population-coefficient prior override.
- `sd(lp, ID[, coefficient]) ~ Exponential(scale)` and
  `cor(:, ID) ~ LKJCholesky(K, eta)` — priors for a shared `|ID|`
  random-effect block; a block written without an ID is addressed by its
  grouping column (`sd(lp, g)`, `cor(lp, g)`, see [`effect`](@ref)).

Multiple `~` lines produce a multi-response / distributional model.
Inside an observed family's argument expression, nested `@brm(expr)` is the
explicit opt-in for a coefficient-bearing predictor formula. Unmarked family
arguments remain ordinary expressions.

```julia
brmi = @brm df begin
    y .~ Normal.(loc, err)
    loc ~ 1 + age + (1 | subj)
    err ~ Exponential(1)
end
```

The resulting `BRMI` feeds either backend: `SBBRMI(brmi)` (StanBlocks → Stan)
or `RKBRMI(brmi)` (ReactiveKernels → RKPPL).

The `BRMI` holds its own copy of every column the formula reads, made once when
it is built. Changing `df` afterwards, also in place (`df.age ./= 10`), changes
neither the model nor its fits; build the model again to use the changed data.
Arrays inside a column (one vector per subject, the fields of named-tuple
records) are copied too, a view becomes an array, and columns the formula does
not read are not copied.
"""
macro brm(x)
    esc(_brm(x))
end
macro brm(df, x)
    esc(_brm(x; df=df))
end

"""
    @n lhs = rhs

Lower a parsed-formula LHS into a [`NamedColumn`](@ref) binding. Used
internally by [`@brm`](@ref); not normally called by hand.
"""
macro n(x)
    esc(_n(x))
end

"""
    @x expr

Lower a parsed-formula RHS into the column-type tree
([`ExprColumn`](@ref) / [`NamedColumn`](@ref)). Used internally by
[`@brm`](@ref); not normally called by hand.
"""
macro x(x)
    esc(_x(x))
end

"""
    @getproperty obj.field

Expands to `hasproperty(obj, :field) ? obj.field : :field` — used by the
`@brm` `df`-baked path to fall back from "column from the dataframe" to
"bare symbol" without erroring on missing columns.
"""
macro getproperty(x)
    esc(_getproperty(x))
end
# Generated plumbing belongs to BRM even when the caller only imports the
# package or defines its own macros with these names.
_brm_plumbing_call(name::Symbol, x) =
    Expr(:macrocall, GlobalRef(@__MODULE__, name), LineNumberNode(0), x)

_getproperty(x::Expr) = begin 
    @assert x.head == :(.)
    @assert length(x.args) == 2
    lhs, qrhs = x.args
    :(hasproperty($lhs, $qrhs) ? $x : $NamedColumn($(Meta.quot(qrhs.value)), $MissingColumn()))
end
begin
isxcall(x, f) = Meta.isexpr(x, :call) && x.args[1] == f
fixcall(x) = x
fixcall(x::Expr) = if Meta.isexpr(x, :call)
    f = x.args[1]
    pargs = []
    args = []
    for arg in fixcall.(x.args[2:end])
        if Meta.isexpr(arg, :parameters)
            append!(pargs, arg.args)
        else
            push!(args, arg)
        end
    end
    if length(pargs) > 0
        Expr(x.head, f, Expr(:parameters, pargs...), args...)
    else
        Expr(x.head, f, args...)
    end
else
    Expr(x.head, fixcall.(x.args)...)
end
"""Marker function for literal-binding (`lhs = rhs`) operations in a `@brm` block. Dispatch tag only — never called."""
function assign end

"""
    _brm_comprehension(body, reads...)

Internal head of a comprehension, or of a call consuming a generator, written in
a model-scope value expression: `A = [i == j ? exp(d[i]) : 0.0 for i in 1:n, j in 1:n]`,
`s = sum(exp(d[k]) for k in 1:n)`. Such an expression is Julia, as an `@plate`
cell body is. `body` is the authored
expression as a lambda over the names it reads from the model (`d`, `n`), and
`reads` are those names' columns, so every backend sees its dependencies.
Methods live in `model_comprehensions.jl`.
"""
function _brm_comprehension end

# A comprehension or generator binds its iteration names itself (`i` in
# `for i in 1:n`). It reads its other free value names from the model, except
# the index words `begin`/`end` and a bare `:`. A typed comprehension's element
# type (`Float64[… for …]`) is a binding of the module it is written in. A
# generator is the argument of the call that consumes it
# (`sum(exp(d[k]) for k in 1:n)`), so that call is the Julia expression.
_brm_is_comprehension(x) = Meta.isexpr(x, (:comprehension, :typed_comprehension, :generator)) ||
    Meta.isexpr(x, :call) && any(_brm_is_generator, x.args[2:end])
_brm_is_generator(x) = Meta.isexpr(x, (:generator, :flatten))
# In `for i in I, j in J` both ranges see the enclosing scope. Only the
# body and filter see i and j. A second `for` nests a generator in the body,
# so its ranges do see the first generator's bindings.
const _BRM_COMPREHENSION_UNREAD = (:begin, :end, :(:))
function _brm_comprehension_reads(x::Expr)
    generator = Meta.isexpr(x, :typed_comprehension) ? x.args[2] : x
    reads = _brm_cell_value_refs!(Set{Symbol}(), generator)
    sort!(collect(setdiff(reads, _BRM_COMPREHENSION_UNREAD)))
end
# The column of a model-scope comprehension: the authored expression, kept
# verbatim with its module, over the columns of the names it reads.
function _brm_comprehension_column(x::Expr)
    reads = _brm_comprehension_reads(x)
    lambda = Expr(:->, Expr(:tuple, reads...), x)
    body = Expr(:call, _BRMInlineBody, Meta.quot(lambda),
        Expr(:macrocall, Symbol("@__MODULE__"), LineNumberNode(0)))
    Expr(:call, ExprColumn, _brm_comprehension, body, reads...)
end

"""
    effect(linear_predictor, coefficient)
    sd(linear_predictor, id[, coefficient])
    cor(:, id)
    cor(linear_predictor, group)

Address a prior BRM owns, by naming the **parameter** as the head and the
target in the slots. Every slot is one name or `:`, and `:` means *the
default* — the base layer that a more specific statement overrides:

```julia
@brm begin
    log_ka ~ 1 + weight + (1 | pk | subject)
    effect(log_ka, Intercept) ~ Normal(log(1 / 8), 0.8)
    effect(log_ka, weight)    ~ Normal(0, 0.1)
    sd(:, pk)                 ~ Exponential(2 / 3)
    cor(:, pk)                ~ LKJCholesky(2, 2)
end
```

The grammar is `<quantity>(<linear predictor | :>, <target…>)`. `effect`
addresses a population coefficient, a categorical column's `K-1` treatment
contrasts, or — for the first categorical term of a predictor without an
intercept — its `K` cell means, each also addressable as `<column>_lvl_<k>`; `sd` and `cor` address a shared `|ID|` random-effect covariance
block. `sd`'s trailing coefficient slot may be omitted and means `:`, so
`sd(:, pk)` is the block-wide scale and `sd(log_ka, pk, weight)` is one
margin, while `sd(log_ka, pk)` sets every margin `log_ka` contributes.
Because `:` is positional rather than a trailing omission,
`sd(:, pk, weight)` addresses the `weight` margin across *every* predictor
slicing the block. Correlation priors on a shared `|ID|` are block-wide by
construction — one covariance spans every predictor that slices it — so
`cor(:, ID)` takes `:` in the predictor slot.

A random-effect block written without an ID — plain `(… | g)` or uncorrelated
`(… || g)` — is addressed by its grouping column, as brms' `group =` is:

```julia
@brm begin
    mu ~ 1 + c1 + (1 + c1 || probe)
    log(sigma) ~ 1 + (1 | probe)
    sd(:, probe)     ~ Exponential(50)   # every margin grouped by `probe`
    sd(sigma, probe) ~ Exponential(1)    # more specific: `sigma`'s block
    sd(mu, probe, c1) = 0.5              # a known value
end
```

One column can group several independent blocks — each predictor's block and
one block per `||` term — and an `sd` statement sets every margin of them it
matches, most specific first. `cor(:, g)` sets the correlation of the one
correlated block grouped by `g`; with one per predictor, write
`cor(<linear_predictor>, g)`. `ranef(<linear_predictor|:>, g) ~ TDist(nu)` sets
the law of the matching blocks. An addressed block lowers as a one-predictor
`|ID|` block under a generated ID (`|lp__g|`, the `k`-th `||` term
`|lp__g__nocor__k|`); a block no statement reaches is left as written. An `|ID|`
block keeps its ID address only, and a name that is both an `|ID|` and the
grouping column of a block without one is refused as ambiguous.

An interaction term is addressed the way the formula spells it:
`effect(mu, gen & mathz)` sets one shared `Normal` prior over every
`beta_pop` column the `gen & mathz` term emits — one column for a
continuous × continuous interaction; for a continuous × categorical one, one
slope per level when the formula has no main effect of the continuous column
(`mu ~ 1 + x & g`), else `K-1` differences from the first level's slope
(`mu ~ 1 + x + x & g`). Operand order does not matter (`a & b` and `b & a` are the same
address). Each emitted column keeps its own `int_…` label (see
[`popcoefnames`](@ref)), and addressing one of those labels directly refines
the whole-term address on that column alone.

There is deliberately no concise, predictor-inferring form: name the linear
predictor or write `:`. Two statements reaching the same parameter resolve
most-specific-wins — fewer `:` slots wins — and an exact tie is an error.

The whole-predictor `Colon` address is also how the joint
variance-decomposition family [`r2d2`](@ref) attaches: `effect(lp, :) ~
r2d2(...)` decomposes every population coefficient of `lp` at once, while
`effect(lp, :) ~ Normal(...)` is simply the default layer for those columns.

`effect` is an address marker, not a callable function; `sd` and `cor` are
rewritten onto it by the macro and are not exported. Use
[`effect_priors`](@ref), [`ranef_effect_priors`](@ref), [`r2d2_priors`](@ref),
and [`ranefcoefnames`](@ref) to inspect the captured statements and margin
labels.
"""
function effect end

"""
    r2d2(; R2=Beta(1, 1), tau_bsv=nothing, alpha=1)

R²-induced Dirichlet Decomposition prior for a whole linear predictor, applied
through a [`effect`](@ref) `Colon` address:

```julia
@brm begin
    log_CL ~ 1 + weight + age + (1 | p | subject)
    effect(log_CL, :) ~ r2d2(R2 = Beta(1, 1), tau_bsv = 0.5)
end
```

One total between-subject scale `tau_bsv` is split by `R2` into an explained
and a residual part. The explained part is allocated across the predictor's
population columns by a Dirichlet simplex `phi ~ Dirichlet(alpha)`, giving
column `k` the derived prior scale

```
beta_scale[k] = sqrt(phi[k] * R2 * tau_bsv^2 / Var(x_k))
```

while the predictor's random-effect margins take the residual scale
`sqrt((1 - R2) * tau_bsv^2)` — for a latent per-subject parameter the random
effect *is* the residual, which is the motivating PK reading (decision
`kx8wkd`).

Keywords:

- `R2` — a `Beta` prior on the explained fraction. Defaults to `Beta(1, 1)`.
- `tau_bsv` — the total scale. A positive number fixes it; omitted, it becomes
  a sampled half-standard-normal parameter, which is the only option for a
  latent predictor with no observed response to anchor it.
- `alpha` — the symmetric Dirichlet concentration over population columns.

Within a shared brms-style `|ID|` bucket the decomposition is all-or-nothing:
if any linear predictor slicing the bucket is `r2d2`-scoped, all of them must
be, so the bucket's `tau` is one wholly derived vector rather than a
part-sampled hybrid (decision `1db6zkr`). The correlation factor `L` stays free
and shared — `r2d2` constrains marginal variances and says nothing about
cross-predictor correlation.

`r2d2` is a formula marker, not a callable function; the SBBRMI backend lowers
it. Inspect captured statements with [`r2d2_priors`](@ref).

The same marker on a random-effect SD address is the partial-R2D2M2 form:

```julia
@brm begin
    sigma_pk ~ Exponential(1)
    sigma_qt ~ Exponential(1)
    log_CL   ~ 1 + (1 | p | subject)
    qt_base  ~ 1 + (1 | p | subject)

    sd(:, p) ~ r2d2(mean_R2=0.5, prec_R2=2,
                    concentration=1, reference_scale=sigma_pk)
    sd(qt_base, p) ~ r2d2(reference_scale=sigma_qt)
    cor(:, p) ~ LKJCholesky(2, 2)
end
```

This spelling samples one block-wide `R2`, allocates its odds
`R2 / (1 - R2)` across the addressed marginal variances with a Dirichlet
simplex, and derives margin `j` as
`tau[j] = reference_scale[j] * sqrt(phi[j] * R2 / (1 - R2))`. `R2=Beta(a,b)`
and the equivalent mean/precision spelling are both accepted; `alpha=` and
`concentration=` are aliases. A more-specific `sd(lp, id[, coefficient])`
statement under a block-wide decomposition may override only
`reference_scale`, which is how one correlated block can span observation
channels with different residual units. `cor(:, id)` remains an independent
LKJ prior and the non-centred draw geometry is unchanged.

Without a block-wide `sd(:, id)` statement, every R2D2 SD address owns its own
R2 and simplex. A one-margin address has a deterministic `simplex[1]` and is
therefore the per-margin ICC construction. Unaddressed margins retain their
ordinary half-standard-Normal scale prior. SBBRMI and RKBRMI both emit
random-effect R2D2; centered and stratified buckets remain unsupported, while
non-centred `resample_groups` replay redraws only the standardised group
coordinates and transports the fitted R2, simplex, reference scales, and
correlation factor.

`reference_scale=` reads a number, a data scalar, a sampled scalar or a value
computed from them. A record component states it for its own margin in the
parent's block, where it can also be a quantity of that member:

```julia
@brm function assay(entry)
    scale ~ LogNormal(log(0.5), 1)
    base ~ 1 + (1 | parentblock(:p) | entry.site)
    sd(base, parentblock(:p)) ~ r2d2(reference_scale=scale)
    @plate for i in eachindex(entry.y)
        entry.y[i] ~ Normal(base[i], scale)
    end
    return base
end
```

Under the parent's `sd(:, p) ~ r2d2(...)` each member's margin shares the one
`R2` and simplex and is measured against that member's `scale`. Without a
block-wide statement the member's `r2d2(...)` is that margin's own ICC prior.
The same address takes a direct law, `sd(base, parentblock(:p)) ~
Exponential(entry.rate)`, or a known value, when it reads numbers, record
fields and component inputs: the parent samples that SD before any member's
parameters exist.

Adding `include=` to the block-wide statement makes it the JOINT R2D2M2 budget:
the block's one `R2` and one Dirichlet simplex also allocate population
components of every linear predictor slicing the block —

```julia
@brm begin
    sigma_pk ~ Exponential(1)
    sigma_qt ~ Exponential(1)
    log_CL  ~ 1 + wt + indication + (1 | p | subject)
    qt_base ~ 1 + wt + indication + (1 | p | subject)

    sd(:, p) ~ r2d2(mean_R2=0.5, prec_R2=2, concentration=1,
                    reference_scale=sigma_pk,
                    include=(:population, :contrasts))
    sd(qt_base, p) ~ r2d2(reference_scale=sigma_qt)
    cor(:, p) ~ LKJCholesky(2, 2)
end
```

`:population` adds each predictor's non-intercept `beta_pop` columns,
`:contrasts` its categorical treatment-contrast coefficients; `:ranef` names
the margins, which are always allocated. A component of predictor `m` is scaled
by `m`'s own margin reference: a margin keeps
`tau[j] = reference_scale[m] * sqrt(phi[j] * R2 / (1 - R2))` and a coefficient
or contrast takes
`reference_scale[m] * sqrt(phi[k] * R2 / ((1 - R2) * Var(x_k)))`, the
design-column variance adjustment of the whole-predictor form (a contrast's
dummy variance is its level frequency's `p * (1 - p)`). Intercepts stay
outside. With `include=`, `reference_scale=` is optional: an omitted margin
reference is a sampled half-standard-normal, so the statement then allocates
LATENT between-group variation rather than an observed-outcome R². Per-column
`effect(lp, coef) ~ Normal(...)` and `effect(lp, categorical) ~ Normal(...)`
statements inside the scope are refused, as is a scoped predictor that also
carries `effect(lp, :) ~ r2d2(...)`; `include=` belongs on the block-wide
statement only. The emitted carriers (`pop_<lp>_beta_pop`,
`cat_<lp>_<col>_beta`, the block's derived `tau`) and every descriptor reader
are unchanged.
"""
function r2d2 end

"""Marker function for the brms `||` zero-correlation random-effects operator. Dispatch tag only — never called."""
function doublepipe end

"""
    weighted(distribution, weights)

Formula marker for a typed observation weight. The second argument is a
StatsBase weight constructor over a dataframe column, for example
`aweights(replicate_k)`, `fweights(repeats)`, or `weights(power)`.

The weight type is semantic. Analytic weights modify a supported observation
distribution's precision (currently `Normal`); frequency and generic weights
scale model and pointwise log-likelihood contributions while preserving the
base distribution's predictive RNG. Lowering is implemented by the StanBlocks
backend; this marker is never called directly.
"""
function weighted end

"""
    interval_censored(base; upper)
    interval_censored(x; upper, lower=0)

Formula marker for genuine interval evidence. On a response RHS, the observed
response column supplies each interval's lower endpoint and `upper` supplies
its upper endpoint:

```julia
y_lower .~ interval_censored.(Normal.(mu, sigma), y_upper)
```

Each row contributes the base family's probability over `(y_lower, y_upper]`,
exactly `CDF(y_upper) - CDF(y_lower)`. The lower endpoint is open for discrete
families too; unlike inclusive truncation it receives no predecessor shift.
Posterior prediction remains on the uncoarsened base-response scale. This is
separate from Distributions.jl's `censored`, which is the distribution of
`clamp(X, lower, upper)` and therefore has atoms at its thresholds.

Inside a linear predictor, `x` is the observed covariate and `upper` is its
row-specific quantification limit:

```julia
mu ~ 1 + interval_censored(concentration; upper=lloq)
```

By convention, `concentration == lloq` marks a BLOQ row; values above `lloq`
are exact. BLOQ rows allocate latent predictor values between `lower` (zero by
default) and `lloq` with a truncated Normal prior; configure that
prior with `latent(<lp|:>, interval_censored(concentration)) ~ Normal(...)`.
This predictor form is implemented by `SBBRMI`.

The marker is intentionally formula-local: unlike `truncated` and `censored`,
there is no existing Distributions.jl value with these per-row evidence
semantics for BRM to construct outside `@brm`. It lives in the backend-neutral
formula layer so weak-dependency backends can inspect it without loading
StanBlocks.
"""
function interval_censored end

"""
    coarsened(Ordinal(structure, link, eta; ...); upper)

Formula marker for coarsened ordinal evidence: a record that says only that
the category lies in an inclusive range of the response's ordered levels.
The observed response column holds the lowest category the record allows,
and `upper` names a column holding the highest:

```julia
y_min .~ coarsened.(Ordinal.(Cumulative(), ProbitLink(), eta), y_max)
```

Each row contributes `log P(y_min ≤ Y ≤ y_max)`, the summed probability of its
categories; equal labels are an exact category. Both columns hold labels of
one ordered level set, which the response column defines as for `Ordinal`: a
`CategoricalVector` keeps its declared levels, so `levels = 0:4` keeps an
unobserved `4`, and a plain vector uses `sort(unique(y_min))`. Every `upper`
label must be one of those levels and must not precede its row's lower label.
Thresholds, `discrimination=` and `per_threshold=` are the base `Ordinal`'s.
Predictions draw single categories from the uncoarsened `Ordinal` law.

Unlike `interval_censored`, whose response column is an *open* lower endpoint
`(y, upper]`, both endpoints here are inclusive category labels. `SBBRMI` and
`RKBRMI` (native density, gradients and `jax_source`) implement it.
"""
function coarsened end

"""
    gr(group; by=strata)

brms-style stratified grouping marker. `(1 | gr(subj, by=diagnosis))`
gives each level of `by` its own random-effect covariance structure.
Dispatch tag only — backend interpretation lives in the shared preparation
layer, the sbimpl ranef walker and the RK emitter.
"""
function gr end

"""
    mm(group1, group2, ...; weights=nothing, normalize=true)

Multi-membership grouping marker for random effects. Each observation belongs
to two or more grouping levels and receives the weighted sum of their shared
random-effect coefficients. `weights` is either omitted (equal weights) or a
tuple of one data column per group. Supplied weights must be finite and
nonnegative. By default each row is normalized to sum to one, so every row
needs a positive total. Set `normalize=false` to use the weights as given,
such as exposures: a row may then have weight zero in every slot, and it gets
no contribution from the block.

A `missing` group label marks an absent member: a row with fewer than `M`
members leaves its other slots `missing`. An absent member has weight 0 and
is never a level. Its supplied weight must be 0 or `missing`, and a present
member's weight must not be `missing`. With omitted weights, the members
present in a row share it equally under `normalize=true`, and each keeps
`1/M` under `normalize=false`. A row without any member is refused under
`normalize=true` and gets no contribution under `normalize=false`.

`@brm` lowers this surface immediately to a typed
`MultiMembershipTerm`; the Stan backend validates and materializes it, including
when data are replayed through [`reprocess`](@ref).
"""
function mm end

"""
    gp(x...; cov=:exp_quad, iso=true, jitter=1e-9)
    gp(x; cov=:periodic, period, jitter=1e-9)

Exact latent Gaussian-process predictor for the StanBlocks backend. Accepts
one-or-more real-valued axes, with an isotropic squared-exponential kernel by
default; set `iso=false` for one length scale per axis. `cov=:periodic`
selects Stan's periodic kernel `sigma^2 exp(-2 sin^2(pi |x - x'| / period) /
rho^2)` over exactly one axis and requires the numeric formula constant
`period`. `jitter` stabilizes the covariance Cholesky factor. Dispatch tag —
lowering lives in `_sb_gp` / `_sb_gp_aniso` / `_sb_gp_periodic` (sbimpl).
"""
function gp end

"""
    hsgp(x...; k=20, c=1.5, cov=:exp_quad, iso=true, by=nothing,
         domain=nothing, orthogonal_to=nothing, at=nothing, multiply=nothing)
    hsgp(x...; cov=:matern12 | :matern32 | :matern52, ...)
    hsgp(x; k=20, cov=:periodic, period)
    hsgp(x...; cov=cov_by(code, K1, K2, …), ...)

Hilbert-space approximate Gaussian-process predictor. The StanBlocks backend
supports variadic axes, per-axis `k`/`c` tuples, isotropic or anisotropic length
scales, and optional group-specific basis weights via `by=`. For raw data axes,
`domain=(lower, upper)` fixes the approximation interval instead of deriving it
through `c`. A one-dimensional model-derived axis, such as the sampled `x` from
`log(x) ~ ...`, requires that explicit domain and evaluates its basis inside
Stan. `orthogonal_to=:linear` removes the intercept and current linear-`x`
directions from a one-dimensional basis, so `x + hsgp(x; ...)` separates the
linear slope from residual nonlinear shape. `orthogonal_to=:intercept` removes
only the intercept direction, from a basis over any number of axes: every basis
column is centered over the term's rows, so the term sums to zero over them and
a level elsewhere in the model is not shared with the field. With `by=g` both
projections are fitted per level: each group's basis is centered (and, for
`:linear`, de-trended) over that group's own rows, so every group's field sums
to zero over its rows. Both projections are fitted on the training rows and
frozen on replay; neither combines with `anchor=`.

`orthogonal_to=(year, cell)` projects a raw-data exp-quad basis off the joint
span of those grouping indicators, so one shared field sums to zero within
every year and every cell, even for an unbalanced table. `:intercept` may be
included in that tuple; the indicators already span it. The factors align with
the basis rows before any gather, and the projection is fitted once, not at
every draw. Frozen prediction reuses its coefficients and requires known
factor levels; it does not re-center a prediction subset. This form supports
anisotropy and fixed domains, but not latent axes, `by=`, or periodic kernels.
It changes the field's prior by removing those directions.

`at=position` reads the finished field at the observation rows named by an
integer position column. The basis and any `orthogonal_to=` projection are
evaluated on the original distinct axis rows, so repeated observations do not
change the centring measure or multiply the basis work. The positions must be
one-based indices into those axis rows. `at=` is available for ungrouped raw
data HSGPs, including a one-axis periodic HSGP; it does not combine with `by=`.
`multiply=column` multiplies the finished field on each output row by a finite
numeric data column. With `at=`, it is read on the observation rows after the
field is gathered; the basis and its projection remain on their original rows.
It also does not combine with `by=`.

`k`, `c`, `domain`, `period` and `anchor` are numbers the model reads: a
literal, or a data field holding the scalar or per-axis value (or
`name = constant(expr)`), as `hsgp(t; k = kk, c = cc)` with `kk` and `cc` in the
data. Models that differ only in them build one Stan program and emit one RK
program (RKBRMI reads them as inputs); the basis has `prod(k)` functions.
`k = 0` (on any axis) leaves the basis empty, so the term adds zero: a data
`k` switches the term off without another program. Its sampled `sd(...)` and
`length_scale(...)` then stay in the model, informed by their priors alone, and
its length-scale floor is 0.
ReactiveKernelsPPL lowers that program once across them too, and across a moved
fitted length-scale floor (ReactiveKernels snag `rkppl-sized-vect-69604d32`, from
ReactiveKernelsPPL 0.1.108, which BRM's floor exceeds). A frozen replay keeps the
fitted values and refuses data that holds others.

`cov=:matern12`, `:matern32` and `:matern52` select the Matérn kernels of
smoothness 1/2, 3/2 and 5/2 (brms's names; `:exponential` is `:matern12`).
They use the squared-exponential term's sine basis and options, with each
basis function weighted by the square root of the Matérn spectral density,
`sigma * exp((c + sum(log, rho) - (nu + d/2) * log(2nu + sum(rho.^2 .* omega2))) / 2)`
over the `d` axes (`StatisticalPreparation.hsgp_matern_sqrt_spd`; in one
dimension Stan's `diagSPD_Matern12/32/52`). A Matérn spectrum decays
polynomially, so the default length-scale floor is the squared-exponential
floor times the ratio of the kernels' basis-size constants in Riutort-Mayol et
al. (2023): 2.65/1.75 for Matérn 5/2, 3.42/1.75 for Matérn 3/2, and 8.88/1.75
for Matérn 1/2, whose constant BRM derives by the paper's criterion. A
Matérn kernel refuses partial centering (`centeredness=`) and
`cor=multigroup(...)`; the exact `gp(...)` refuses it.

`cov=:periodic` selects the periodic-kernel approximation of Riutort-Mayol et
al. (2023) over exactly one raw-data axis: `k` harmonics of `2pi / period`
give `2k` cosine/sine basis functions whose spectral weights come from the
kernel's modified-Bessel expansion. It needs no boundary factor, so `c`,
`domain`, `by`, `orthogonal_to`, and `iso=false` are refused, and the numeric
formula constant `period` is required. In formulas this method is used only
as a dispatch tag.

`cov=cov_by(code, K1, K2, …)` chooses the kernel by data: integer `code` in
`1:K` selects the `code`-th of the listed kernels, any of the literal ones above
(see [`cov_by`](@ref)). Changing `code` rebinds data, so one Stan program and
one RK program serve every listed kernel.
"""
hsgp(args...; kwargs...) = error("hsgp is a formula marker and cannot be called directly")

"""
    cov_by(code, K1, K2, …)

The covariance kernel of an `hsgp(...)` term chosen by data, as
[`family_by`](@ref) chooses a law: `hsgp(x; cov = cov_by(code, :exp_quad,
:matern32, :periodic), period = p)` uses the `code`-th listed kernel. `code` is
an integer or an integer data field in `1:K`, Julia's 1-based convention. The
kernels are the literal `cov=` values of [`hsgp`](@ref) (`:exp_quad`,
`:matern12`, `:matern32`, `:matern52`, `:periodic`; `:exponential` is
`:matern12`), each listed once. Only the listed kernels enter the program, and
one Stan program and one RK program serve every `code`.

The term is the selected kernel's term: its basis, its spectral weights and its
default length-scale floor. Parameters, priors and addresses are shared by
every code. The term takes the options every listed kernel takes:

- Without `:periodic`, everything a Matérn term takes: several axes,
  `iso=false`, `domain=`, `by=`, hyper-predictors, model-derived axes,
  `orthogonal_to=`, `at=`, `multiply=`, `rows=`, `anchor=` and
  `extrapolate=`. Partial centering (`centeredness=`) and
  `cor=multigroup(...)` are refused.
- With `:periodic`, one raw-data axis with `iso=true`, the periodic kernel's
  `period=` and, for the other listed kernels, `c=` (default 1.5) or
  `domain=`. It refuses `by=`, `orthogonal_to=`, `extrapolate=`,
  hyper-predictors and partial centering, as `cov=:periodic` does.

A frozen replay keeps the fitted code and refuses data that holds another.
In formulas `cov_by` is a dispatch tag.
"""
cov_by(args...; kwargs...) = error("cov_by is a formula marker for " *
    "`hsgp(...; cov = cov_by(code, K1, K2, …))` and cannot be called directly")

"""
    offset(x)

Fixed-slope (no beta) contribution to a linear predictor. brms-style
`offset(...)` — adds `x` directly to the predictor without allocating
any parameters. Dispatch tag only.
"""
function offset end

"""Marker for `zscale(x)` — z-standardise `x` (subtract mean, divide by SD). Dispatch tag only."""
function zscale end

"""Marker for `center(x)` — mean-centre `x`. Dispatch tag only."""
function center end

"""Marker for `standardize(x)` — alias-style mean/SD standardisation. Dispatch tag only."""
function standardize end

"""
    name = constant(expr)

A scalar or array computed from the data when the model is built, such as a
prior hyperparameter calibrated on the observations, a grid a plate cell reads
or a known correlation matrix:

```julia
@brm begin
    ec50_loc = constant(mean(log.(conc)))
    log_ec50 ~ Normal(ec50_loc, 1)
    ...
end
```

`expr` is ordinary Julia, evaluated once on whole columns of the data, when the
data is bound (`builder(df)`): the model and every backend built from it hold
that one value. An `expr` that fails then is reported by the backend. A bare
name in it that is not a field of the data resolves in the builder's scope.
The result must be one finite real number or an array of them (a vector, a
matrix, …); an array's shape is fixed by that evaluation. The constant is Stan
data on `SBBRMI` and a bound value on `RKBRMI`, usable wherever a data field of
the same value is.

Replay keeps the fitted value, like `standardize`'s mean and SD: `reprocess`,
`reprocess(...; resample_groups)` and `generative_plan(plan, new_df)` reuse it
without the new data supplying it, and `reprocess(...; freeze_constants=false)`
evaluates `expr` again on the new data.

A named component's constants are evaluated once per call when a backend
first binds its arguments. Both backends built from the same model use
that value. A component argument takes precedence over a same-named global
even when only `constant(expr)` reads it.
When a data-only assignment reads a constant, the RK graph can
compute it too, so use an expression that depends only on its inputs there.
Dispatch tag — see `_brm_resolve_constants`.
"""
function constant end

"""
    protect(x)

brms `I(...)` analogue: literal-escape wrapper around an expression so
the formula parser doesn't try to re-interpret it. In formula-eval
contexts it's a no-op on `Real` — generic broadcast/materialise paths
handle `protect(expr)` without a dedicated dispatch.
"""
function protect end
protect(x::Real) = x

"""
    factor(x; ref=k, cmc=true)

Treat `x` as a categorical predictor with optional reference level
`ref`. Dispatch tag — backend buckets it into the categorical-predictor
path in `introspection.jl` and `_sb_cat` (sbimpl).

`ref` names a level by its value: `factor(sex; ref=1)` on codes 0 and 1 compares
with 1, and `factor(site; ref=3)` is refused when no row has site 3. Without it
the smallest level is the reference.

Under an intercept the term is K−1 treatment contrasts against `ref`. As the
first categorical term of a predictor WITHOUT an intercept it is cell-mean coded
(K coefficients, no reference) — brms / R `model.matrix` semantics. `cmc=false`
(brms' name, "cell-mean coding") switches that off and keeps the treatment
contrasts, e.g. to pin one group of an intercept-free predictor at zero.
"""
function factor end

"""
    mi(y)

Missing-data marker. Wrap a response LHS (`mi(y) .~ Normal.(...)`) to opt
into the brms-style observed/imputed split: observed rows feed the
likelihood, missing rows become parameters drawn from the same family.
For a correlated continuous block, use
`mi([x, z]) ~ MvNormalCholesky([x_loc, z_loc], L)` with an earlier
`L ~ LKJCovarianceFactor(2; ...)` declaration. Rows may have different
missing patterns; later formulas read completed `x` and `z` columns.
See `_sb_emit_mi!` (sbimpl) for backend dispatch.
"""
function mi end

# Structural formula marker shared by the parser and sbimpl. Its full public
# contract is documented beside the lowering in `sbimpl.jl`.
function ragged end

"""
    LKJCovarianceFactor(K; scale_prior=Exponential(1), shape=1)

Formula-only composite prior for the Cholesky factor of a `K`-dimensional
covariance matrix. The StanBlocks backend samples positive marginal scales and
an LKJ correlation Cholesky factor, then binds
`diag_pre_multiply(scales, L_corr)` to the declaration's left-hand side.

Use the result with [`MvNormalCholesky`](@ref). This is a formula marker rather
than a Distributions.jl constructor.
"""
function LKJCovarianceFactor end

"""
    MvNormalCholesky(mean, factor)

Formula-only multivariate Normal family whose second argument is already the
lower Cholesky factor of the covariance. A vector response such as
`[y1, y2] ~ MvNormalCholesky([mu1, mu2], L_res)` is one row-wise joint
likelihood, not two conditionally independent scalar likelihoods.
Wrap the vector LHS in `mi(...)` for explicit joint missing-value completion.
"""
function MvNormalCholesky end

"""
    BRMBuilder

What `@brm begin … end` returns when no data is given: a model builder. Call it
on a data frame, `builder(df)`, to get the [`BRMI`](@ref); every API that takes
a builder (`brm_descriptor(builder, df)`, `generative_plan(builder, df)`, …)
accepts it unchanged. It keeps the authored source, so a model can be
inspected and composed before any data exists:

- [`brm_columns(builder)`](@ref brm_columns(::BRMBuilder)) lists the data
  columns the model reads;
- `merge(a, b, …)` concatenates the fragments' sources into one builder;
- `structure_of(builder)` and `priors_of(builder)` split the source into the
  model and its prior-address statements, each a builder;
- `show(builder)` prints the source.

[`brm(expr; mod)`](@ref brm) returns the same builder for a source `Expr`
without evaluating code, so a model family can be assembled from interpolated
`Expr` fragments at run time, in a precompile workload or from code compiled
before the family existed.
"""
struct BRMBuilder{F} <: Function
    f::F
    source::Expr
    columns::Tuple{Vararg{Symbol}}
    scope::Module
end
# A builder obtained by evaluating `_brm` code defines its function in a newer
# world; calling it through `invokelatest` keeps it usable from code compiled
# before that.
(b::BRMBuilder)(df) = Base.invokelatest(b.f, df)

"""
    brm_columns(builder::BRMBuilder) -> Tuple{Vararg{Symbol}}

The data columns a model reads, sorted, without any data: predictors, grouping
factors, `@plate` cell reads and the columns they capture, the columns a
`groups(...)` binding reads, bound and weight columns, imputed covariates, the inputs of
`name = constant(expr)` that are not Julia values in the builder's scope, and
observed responses. A `~` statement whose name no other statement reads is an
observed response; one that another statement reads is a parameter or
predictor. So for a model that declares every parameter it reads
(`sigma ~ …`), the result equals `brm_columns(brm_descriptor(builder, df))`,
except that a column only a `constant(...)` reads is listed here but not in
the descriptor's replay schema, because replay keeps the fitted constant. A
name read but declared nowhere is listed as a column. A `@plate` cell's own
names, its `=` locals and the latents it declares with `~` on a bare name
(`z ~ Normal(m[i], s)`, `T::shares(total[i]) .~ …`), are never columns.
"""
brm_columns(b::BRMBuilder) = b.columns

"""
    merge(a::BRMBuilder, b::BRMBuilder, rest::BRMBuilder...) -> BRMBuilder

One builder whose source is the fragments' statements in order, exactly as if
they had been written in one `@brm` block: a fragment may read names another
defines, and a `@plate` cell may read a `groups(...)` binding declared in
another fragment. A name two fragments declare is refused with both
statements, as in one block: a name has one declaration. To replace a built
model's statements by name or address, `merge` the built [`BRMI`](@ref)s
instead.

The merged builder is [`brm`](@ref)`(source; mod)` of the composed source, so
merging evaluates no code: names resolve in the fragments' module.
"""
function Base.merge(a::BRMBuilder, b::BRMBuilder, rest::BRMBuilder...)
    builders = (a, b, rest...)
    scope = a.scope
    all(x -> x.scope === scope, builders) || error(
        "merge: the builders were defined in different modules " *
        "($(join(unique(string(x.scope) for x in builders), ", "))); names " *
        "their statements call would resolve in only one of them. Define the " *
        "fragments in one module.")
    source = Expr(:block, (stmt for x in builders for stmt in x.source.args)...)
    brm(source; mod=scope)
end

Base.show(io::IO, b::BRMBuilder) = begin
    statements = filter(x -> !(x isa LineNumberNode), b.source.args)
    for (i, stmt) in enumerate(statements)
        i == 1 || print(io, "\n")
        _brm_print_source(io, stmt)
    end
end
Base.show(io::IO, ::MIME"text/plain", b::BRMBuilder) = show(io, b)
_brm_documentation(b::BRMBuilder) = _brm_source_documentation(b.source)

# The names `parselocals!` classifies while parsing one block, for the
# data-free column inventory (`brm_columns(::BRMBuilder)`):
# `reads` every name a right-hand side reads, `responses` every `~` left-hand
# name, `assigned` every `=` left-hand name, `data` names that are always data
# (an imputed `mi(z)`, joint responses), `latent` `~` targets that are model
# values whatever reads them (kernel cell outputs), `cell_bound` the parameters
# and locals of kernel cell bodies, `constant_reads` the inputs of
# `name = constant(expr)` statements.
_brm_inventory() = (; reads=Set{Symbol}(), responses=Set{Symbol}(),
                      assigned=Set{Symbol}(), data=Set{Symbol}(),
                      latent=Set{Symbol}(), cell_bound=Set{Symbol}(),
                      constant_reads=Set{Symbol}())

function _brm_inventory_statement!(inventory, lhs, rhs, legacy_kernel_doblock, read_before)
    isxcall(lhs, :mi) && length(lhs.args) == 2 && lhs.args[2] isa Symbol &&
        push!(inventory.data, lhs.args[2])
    (isxcall(rhs, :kernel) || legacy_kernel_doblock) && lhs isa Symbol &&
        push!(inventory.latent, lhs)
    # A statement that reads its own response (`y ~ Normal(mu, 0.1 * y)`) leaves
    # it an observed response; only another statement's read makes it a
    # parameter. A later statement that reads it adds the read back.
    lhs isa Symbol && !(lhs in read_before) && delete!(inventory.reads, lhs)
    inventory
end

# The names a cell binds itself: its formals, its `=` locals, the latents it
# declares (`z ~ Law(…)` on a bare name; a typed `T::shares(total) ~ …` is a
# bare name by now) and its `@scan` state. An observation's target is always a
# formal (`@plate for` slices `y[i]` into the input `y`), so a bare `~` target
# that is not one is a cell latent or a component cell's value, never data.
function _brm_cell_bound_names!(acc, lambda::Expr)
    _brm_bound_symbols!(acc, lambda.args[1])
    body = lambda.args[2]
    for stmt in (Meta.isexpr(body, :block) ? body.args : Any[body])
        Meta.isexpr(stmt, :(=), 2) && _brm_bound_symbols!(acc, stmt.args[1])
        isxcall(stmt, :~) && length(stmt.args) == 3 && _brm_bound_symbols!(acc, stmt.args[2])
    end
    _brm_scan_bound_names!(acc, body)
    acc
end

# The names a cell's `@scan` blocks bind: each loop variable, and every array or
# local a seed or step writes (`h[1] = …`, `h[t] ~ …`, `z ~ …`). They are scan
# locals, never data columns, even when a column happens to share the name.
function _brm_scan_bound_names!(acc, body)
    for stmt in (Meta.isexpr(body, :block) ? body.args : Any[body])
        _is_brm_scan(stmt) && _brm_scan_block_bound!(acc, stmt.args[end])
    end
    acc
end
function _brm_scan_block_bound!(acc, block)
    for stmt in (Meta.isexpr(block, :block) ? block.args : Any[block])
        if Meta.isexpr(stmt, :for)
            Meta.isexpr(stmt.args[1], :(=)) && _brm_bound_symbols!(acc, stmt.args[1].args[1])
            _brm_scan_block_bound!(acc, stmt.args[2])
        elseif Meta.isexpr(stmt, :(=), 2) || isxcall(stmt, :~)
            lhs = Meta.isexpr(stmt, :(=)) ? stmt.args[1] : stmt.args[2]
            Meta.isexpr(lhs, :ref) ? _brm_bound_symbols!(acc, lhs.args[1]) :
                _brm_bound_symbols!(acc, lhs)
        end
    end
    acc
end
_brm_bound_symbols!(acc, x::Symbol) = push!(acc, x)
function _brm_bound_symbols!(acc, x::Expr)
    if Meta.isexpr(x, :tuple)
        foreach(a -> _brm_bound_symbols!(acc, a), x.args)
    elseif Meta.isexpr(x, :(::), 2) || Meta.isexpr(x, :..., 1)
        _brm_bound_symbols!(acc, first(x.args))
    end
    acc
end
_brm_bound_symbols!(acc, _) = acc

# A `~` name another statement (or a kernel cell) reads is a parameter or
# predictor; one nothing reads is an observed response.
function _brm_inventory_columns(inventory, captures)
    latent = union(inventory.assigned, inventory.latent,
                   intersect(inventory.responses, union(inventory.reads, captures)))
    names = union(inventory.reads, inventory.responses,
                  setdiff(captures, inventory.cell_bound))
    Tuple(sort!(collect(union(setdiff(names, latent), inventory.data))))
end

# The builder's column inventory as an expression. A `constant(expr)` input is
# a data field unless the builder's scope binds that name (`pi`, a captured
# local), exactly as `_brm_constant_input` resolves it, so that test runs
# where the builder is defined. The descriptor's `brm_columns` is the REPLAY
# schema and omits such an input, because replay keeps the fitted constant.
function _brm_inventory_columns_expr(inventory, captures, formula_names)
    columns = _brm_inventory_columns(inventory, captures)
    scoped = sort!([s for s in inventory.constant_reads
                    if !(s in columns) && !(s in formula_names)])
    static = Expr(:tuple, map(QuoteNode, columns)...)
    isempty(scoped) && return static
    Expr(:call, _brm_builder_columns, static,
         (:($(Expr(:macrocall, Symbol("@isdefined"), LineNumberNode(0), s)) ?
            () : ($(QuoteNode(s)),)) for s in scoped)...)
end
_brm_builder_columns(static, scoped...) =
    Tuple(sort!(unique!(Symbol[static..., (s for x in scoped for s in x)...])))

"""
    _brm(formula::Union{Expr,AbstractString}; df=nothing) -> Expr

The macro-free entry point behind [`@brm`](@ref). Parses a formula block
and returns either a function definition (`df=nothing`, default) or a
`let`-wrapped BRMI construction (`df` supplied): code that the macro compiles
where it is written. To build a model from a runtime `Expr` without evaluating
code, use [`brm`](@ref).
"""
_brm(x::AbstractString; kwargs...) = _brm(_brm_source_block(x); kwargs...)
_brm_source_block(x::AbstractString) = Meta.parse("""
begin
    $x
end
""")
_brm(x::Expr; df=nothing) = begin
    component = _brm_component_source(x)
    if component !== nothing
        isnothing(df) || throw(ArgumentError("@brm: a component definition takes its inputs as arguments, not a data frame"))
        return _brm_component_definition(component)
    end
    collection_body = _brm_collection_source(x)
    if collection_body !== nothing
        scope = Expr(:macrocall, Symbol("@__MODULE__"), LineNumberNode(0))
        builder = Expr(:call, _brm_collection_builder, QuoteNode(collection_body), scope)
        if x.head === :(=)
            lhs = first(x.args)
            return Expr(:(=), lhs, Expr(:call, builder, only(lhs.args[2:end])))
        end
        return isnothing(df) ? builder : Expr(:call, builder, df)
    end
    (; named, lhs, body, source, columns) = _brm_builder_code(x; df)
    if isnothing(df) && named
        # named no-df: the caller's `f(df) = body` function definition.
        Expr(:(=), lhs, body)
    elseif isnothing(df)
        # no-df: `gensym_model(__df__) = body`, a reusable `df -> BRMI` builder,
        # wrapped with its authored source and data-free column inventory.
        Expr(:block, Expr(:(=), lhs, body),
             Expr(:call, BRMBuilder, lhs.args[1], QuoteNode(source), columns,
                  Expr(:macrocall, Symbol("@__MODULE__"), LineNumberNode(0))))
    else
        # baked: the SAME body with `__df__` bound to the literal df.
        Expr(:let, Expr(:block, :(__df__ = $df)), body)
    end
end

_brm_parse_info(groupings) = (; alllocals=OrderedDict{Symbol,Symbol}(),
    jointkeys=Set{Symbol}(), captures=Set{Symbol}(), groupings,
    grouped_reads=Set{Symbol}(), inventory=_brm_inventory())

# The parsed formula as the pieces `_brm` assembles into code and `brm`
# interprets: the `__df__ -> BRMI` builder body, the authored source, and, for
# an unnamed builder, the expression of its column inventory.
function _brm_builder_code(x::Expr; df=nothing)
    (x.head == :block || x.head == :(=) || _brm_sampling_statement(x) || _brm_is_doc(x) ||
     _is_brm_plate(x)) || error(
        "@brm: a standalone predictor fragment such as `@brm(1 + x)` is " *
        "not implemented. Use nested `@brm(1 + x)` inside an outer `@brm` " *
        "likelihood, or write a top-level `lhs ~ rhs` formula.")
    named = x.head == :(=)
    lhs, x = named ? x.args : (:($(gensym("model"))(__df__)), x)
    source = _brm_normalize_docs(Meta.isexpr(x, :block) ? x : Expr(:block, x))
    documentation = _brm_source_documentation(source)
    x = _brm_strip_docs(x)
    # `(name = terms)` summands of a formula (named_terms.jl).
    x = _brm_desugar_named_terms(x)
    # `T::shares(total) ~ Law(…)` in a `@plate` cell (cell_total_coordinates.jl).
    x = _brm_desugar_cell_bijections(x)
    info = _brm_parse_info(_brm_plate_groupings(x))
    (; alllocals, captures, groupings, grouped_reads, inventory) = info
    statements = x
    # `mi(x)::shares(total, rows) ~ Law(…)` (cell_total_coordinates.jl).
    x = _brm_desugar_mi_totals(x, groupings, grouped_reads)
    x = parse!(x; info)
    _brm_refuse_repeated_names(statements, x)
    # A builder fragment may declare groupings that a cell in another fragment
    # reads: `merge` re-parses the composed source, which checks them again.
    # The fragment itself refuses only when built on its own.
    fragment = isnothing(df) && !named
    unread = _brm_unread_plate_groupings(groupings, grouped_reads)
    fragment || isnothing(unread) || error(unread)
    nonlocals = [key for (key, value) in pairs(alllocals) if value == :nonlocal]
    maybelocals = [key for (key, value) in pairs(alllocals) if value == :maybelocal]
    # kernel(...) do-block captures: body free-symbols that are NOT already a
    # formula name. `capturedata` keeps only those present as df columns, so a
    # do-block param, cell-local, or typo that is not a column is silently
    # dropped (and a non-column typo still errors loudly at the backend/StanBlocks
    # trace, exactly as before this capture path existed).
    real_captures = sort!(collect(setdiff(captures, keys(alllocals))))
    # Names a statement reads before the statement that declares them: the body
    # binds such a read like any other nonlocal, and finalization replaces it by
    # the declaration (`_brm_resolve_forward_reads`).
    forward = Tuple(sort!([key for (key, value) in pairs(alllocals)
        if value == :nonlocal && (key in inventory.assigned ||
            key in inventory.responses || key in inventory.latent ||
            key in inventory.data)]))
    finalize = :($_brm_with_documentation($_brm_finalize_operations(
        (;$(keys(alllocals)...)), __caps__, $forward,
        $(QuoteNode(_brm_statement_locations(source)))), $(QuoteNode(documentation))))
    # ONE shared builder body, parameterised on the `__df__` symbol. Nonlocals
    # bind via the @getproperty (hasproperty→MissingColumn) fallback so a name
    # that isn't a df column (e.g. a multi-equation predictor/param like
    # `loc`/`err`) becomes a MissingColumn instead of erroring; `data` and
    # `maybedata` are interpolated as values so the generated code resolves in
    # ANY consumer scope (`data` is unexported). Both forms below reuse THIS
    # body, so the two builder forms cannot diverge.
    body = Expr(:block,
        (isnothing(unread) ? () : (:($error($unread)),))...,
        :(__ddf__ = $data(__df__)),
        [Expr(:(=), nonlocal,
            _brm_plumbing_call(Symbol("@getproperty"), :(__ddf__.$nonlocal)))
            for nonlocal in nonlocals]...,
        :((;$(maybelocals...)) = $maybedata(__df__)),
        x,
        :(__caps__ = $capturedata(__df__, ($(map(QuoteNode, real_captures)...),))),
        finalize,
    )
    # Hygiene: the body assigns every formula name (nonlocal bindings, the
    # maybelocals destructuring, `@n` literal/response bindings) plus the
    # `__ddf__`/`__caps__` temporaries. Without an explicit local scope, a
    # builder defined in local scope (a function, loop, or let block) is a
    # closure that CAPTURES same-named enclosing bindings and overwrites them
    # when it runs — e.g. an in-loop `@brm` silently replaces the loop variable
    # with a NamedColumn (snag bambi-quantile-r-36bd8217). Declare every
    # assigned name `let`-local so the builder can neither read nor clobber
    # enclosing state; reads of never-assigned names (call heads, spliced
    # values) still resolve outward exactly as before.
    # The builder reads every column through one frame that copies it on first
    # read (`_brm_owned_data`), so a later change to the caller's data reaches
    # neither the model nor anything built from it.
    body = Expr(:let, Expr(:block, :(__df__ = $_brm_owned_data(__df__)),
        unique!([keys(alllocals)..., :__ddf__, :__caps__])...), body)
    columns = fragment ? _brm_inventory_columns_expr(inventory, captures, keys(alllocals)) :
        nothing
    (; named, lhs, body, source, columns)
end

# A name has one declaration. Statements may stand in any order, and a read of a
# name refers to its declaration wherever that stands (`_brm_resolve_forward_reads`),
# so two declarations of one name leave its readers without a meaning. The body
# would run both and keep what the name holds at its end: the first statement
# would leave the model, with every parameter only it reads, and its readers
# would read the second (snag repeated-name-in-2755931b). Refuse the pair and
# show both, for a block, builders `merge`d into one and a component's body
# alike. `parsed` is what `parse!` made of `statements`, position by position: it
# holds exactly the names the body binds.
#
# One pair is no repetition: `ly = log.(yp)` followed by `ly .~ Normal.(mu, s)`
# observes the value assigned above it, which the likelihood carries as its
# left-hand side. Whether that value is data is known once the data is bound
# (`_brm_refuse_observed_model_values`).
struct _BRMDeclarationSite
    statement::Any
    location::LineNumberNode
end
function _brm_refuse_repeated_names(statements, parsed)
    _brm_refuse_repeated_names!(Dict{Symbol,_BRMDeclarationSite}(), statements, parsed,
        LineNumberNode(0))
    nothing
end
function _brm_refuse_repeated_names!(declared, statement, parsed, location)
    if Meta.isexpr(statement, :block)
        for (inner, inner_parsed) in zip(statement.args, parsed.args)
            inner isa LineNumberNode ? (location = inner) :
                _brm_refuse_repeated_names!(declared, inner, inner_parsed, location)
        end
        return declared
    end
    site = _BRMDeclarationSite(statement, location)
    names = _is_brm_plate_binding(statement) ? Any[first(statement.args)] :
        _brm_body_bound_names!(Any[], parsed)
    for name in names
        previous = get(declared, name, nothing)
        isnothing(previous) || _brm_observes_assigned(previous.statement, statement, name) ||
            error(_brm_repeated_name_message(name, previous, site))
        declared[name] = site
    end
    declared
end

# The names one parsed statement assigns in the builder's body.
_brm_body_bound_names!(names, _parsed) = names
function _brm_body_bound_names!(names, parsed::Expr)
    if parsed.head === :block
        foreach(p -> _brm_body_bound_names!(names, p), parsed.args)
    elseif parsed.head === :macrocall && first(parsed.args) == GlobalRef(@__MODULE__, Symbol("@n"))
        _brm_body_bound_names!(names, last(parsed.args))
    elseif Meta.isexpr(parsed, :(=), 2)
        _brm_declared_names!(names, first(parsed.args))
    end
    names
end
# The names of an assigned left-hand side, as `xassignable` unwraps it.
_brm_declared_names!(names, _lhs) = names
_brm_declared_names!(names, lhs::Symbol) = push!(names, lhs)
function _brm_declared_names!(names, lhs::Expr)
    if Meta.isexpr(lhs, (:tuple, :vect))
        foreach(l -> _brm_declared_names!(names, l), lhs.args)
    elseif Meta.isexpr(lhs, :call, 2) || Meta.isexpr(lhs, :call, 3) && Meta.isexpr(lhs.args[2], :parameters)
        _brm_declared_names!(names, last(lhs.args))
    end
    names
end

# Whether `statement` observes the value `assignment` gives `name`: the name
# itself, bare or as the completion `mi(name)`, on the left of `~` or `.~`.
_brm_observes_assigned(assignment, statement, name) =
    Meta.isexpr(assignment, :(=), 2) && first(assignment.args) === name &&
    !_is_brm_plate_binding(assignment) && _brm_sampling_statement(statement) &&
    count(lhs -> _brm_observed_name(lhs) === name, _brm_sampling_targets(statement.args[2])) == 1
_brm_sampling_targets(lhs) = Meta.isexpr(lhs, :tuple) ? lhs.args : Any[lhs]
_brm_observed_name(lhs) =
    Meta.isexpr(lhs, :(::), 2) ? _brm_observed_name(first(lhs.args)) :
    isxcall(lhs, :mi) && length(lhs.args) >= 2 ? last(lhs.args) : lhs

function _brm_repeated_name_message(name, above::_BRMDeclarationSite, below::_BRMDeclarationSite)
    above === below && return "@brm: $(_brm_site_text(above)) declares `$name` twice. A name " *
        "has one declaration."
    response = _brm_shared_plate_response(above.statement, below.statement)
    what = isnothing(response) ? "two statements declare `$name`" :
        "two `@plate` cells observe `$response`"
    data = something(response, name)
    law = _brm_sampling_statement(above.statement)
    advice = if !isnothing(response) || law && _brm_sampling_statement(below.statement)
        "Give one of them another name. If `$data` is data, the second law can observe a " *
            "copy of it, such as `$(data)_copy = copy($data)`."
    elseif law && Meta.isexpr(below.statement, :(=), 2)
        "Give one of them another name, or, to observe a value computed from data, write " *
            "its assignment above the `~` statement."
    else
        "Give one of them another name."
    end
    "@brm: $what: $(_brm_site_text(above)) and $(_brm_site_text(below)). A name has one " *
        "declaration, and every statement that reads it, above or below, reads that one. " *
        advice
end
function _brm_site_text(site::_BRMDeclarationSite)
    (; file, line) = site.location
    text = "`$(_brm_statement_text(site.statement))`"
    line == 0 ? text : "$text ($(basename(string(something(file, "none")))):$line)"
end
# A statement as written; a `@plate` or `@scan` block by its first line.
function _brm_statement_text(statement)
    text = sprint(io -> _brm_print_cell_statements(io, Any[statement], ""))
    String(_is_brm_plate(statement) || _is_brm_scan(statement) ?
        first(split(text, '\n'; limit=2)) : chomp(text))
end
# The response two observation-only cells both observe first, or `nothing`. It
# names such a cell (`_brm_plate_effect_name`), which the model never writes.
function _brm_shared_plate_response(statements...)
    responses = map(_brm_plate_first_response, statements)
    allequal(responses) ? first(responses) : nothing
end
function _brm_plate_first_response(statement)
    _is_brm_plate(statement) || return nothing
    i, _, body = _brm_plate_loop(statement)
    stmts, outputs = _brm_plate_outputs(body, i)
    isempty(outputs) || return nothing
    for stmt in _brm_plate_flat_statements(stmts)
        _brm_sampling_statement(stmt) || continue
        name = _brm_plate_observed_name(stmt.args[2], i)
        isnothing(name) || return name
    end
    nothing
end

"""
    parse!(x; info) -> Expr

Walk a formula expression once, classifying every bare `Symbol` into
`info.alllocals` (as `:nonlocal` for data columns, `:local` for literal
bindings, `:maybelocal` for response-side names that may or may not be
observed). Returns the rewritten expression with `~`/`=` statements
lowered into [`@n`](@ref)/[`@x`](@ref) calls. Used internally by
[`_brm`](@ref).
"""
parse!(x; info) = x

function _is_brm_legacy_kernel_doblock(x)
    Meta.isexpr(x, :do, 2) || return false
    call = x.args[1]
    Meta.isexpr(call, :call) && !isempty(call.args) || return false
    head = call.args[1]
    head === :kernel && return true
    head isa Expr && Meta.isexpr(head, :., 2) || return false
    name = head.args[2]
    name === :kernel || (name isa QuoteNode && name.value === :kernel)
end

function _brm_depwarn_kernel_doblock()
    Base.depwarn(
        "`kernel(...) do` inside `@brm` is deprecated; use an indexed " *
        "`@plate for i in eachindex(x) ... end` cell instead. The compatibility " *
        "spelling remains supported for now.",
        :_brm_depwarn_kernel_doblock,
    )
    nothing
end

# A closure cell, `kernel(args...) do slices... … end` or `kernel(slices -> …,
# args...)`, takes the dotted laws a `@plate for` cell takes: `yy .~
# Normal.(mu, sigma)` is one law per entry of `yy`. Every reader of a cell
# finds its laws as `~` statements of undotted calls, which is how
# `_brm_plate_kernel` lowers a plate's, so the outer dots come off here, before
# any of them reads the cell (snag kernel-do-cell-d-bb365c90). The lambda keeps
# the closure as a declaration stores it (`_brm_declaration_text`), which `show`
# prints without places. Its undotted laws keep the meaning they have in this
# deprecated spelling.
_brm_closure_cell(x, _checks) = x
function _brm_closure_cell(x::Expr, checks)
    at = _is_brm_legacy_kernel_doblock(x) ? 2 :
        isxcall(x, :kernel) ? findfirst(arg -> Meta.isexpr(arg, :->, 2), x.args) : nothing
    isnothing(at) && return x
    lambda = x.args[at]
    body = _brm_closure_draws(lambda.args[2], checks)
    body == lambda.args[2] && return x
    source = sprint(print, Base.remove_linenums!(deepcopy(lambda)))
    cell = copy(x)
    cell.args[at] = Expr(:->, lambda.args[1], body, (; source, outputs=(), plate=nothing))
    cell
end
_brm_closure_draws(x, _checks) = x
_brm_closure_draws(x::Expr, checks) = isxcall(x, :.~) ? _brm_cell_draw(x, checks) :
    Expr(x.head, (_brm_closure_draws(arg, checks) for arg in x.args)...)

parse!(x::Expr; info) = _brm_parse!(x, info)
_brm_parse!(x::Expr, info) = if x.head == :block
    Expr(:block, parse!.(x.args; info)...)
elseif _is_brm_plate(x)
    groupings = hasproperty(info, :groupings) ? info.groupings : Dict{Symbol,_BRMPlateGrouping}()
    grouped_reads = hasproperty(info, :grouped_reads) ? info.grouped_reads : Set{Symbol}()
    # `y[p] ~ AR1Normal(...)` stays in the cell as written, and each backend
    # calls its AR(1) submodel (`ar1_normal.jl`); its time checks run when the
    # model is built.
    checks = _brm_cell_ar1_normal_checks(x)
    kernel = _brm_plate_kernel(x; groupings, grouped_reads, checks)
    parsed = parse!(kernel; info)
    isempty(checks) ? parsed : Expr(:block, parsed, checks...)
elseif _is_brm_scan(x)
    _brm_parse_model_scan!(x, info)
elseif _is_brm_ar1_normal(x)
    # The series and its grouping are the plate's (decision `1pnob5t`).
    error("@brm: `AR1Normal(...)` observes one series per `@plate` cell: write " *
        "`@plate for p in groups(g; order = t)` with " *
        "`y[p] ~ AR1Normal(mu[p], sigma, phi; time = t[p])` in its cell; got " *
        "`$(sprint(Base.show_unquoted, x))`")
elseif _is_brm_plate_grouping(x) || _brm_lhs_reads_ragged(x)
    error(_brm_retired_ragged(x))
elseif _is_brm_plate_binding(x)
    # Collected by `_brm_plate_groupings` before parsing and read by the
    # `@plate for` cells; the binding itself emits nothing.
    hasproperty(info, :groupings) && haskey(info.groupings, x.args[1]) || error(
        "@brm: `$(sprint(Base.show_unquoted, x))` binds a plate grouping and must " *
        "be a statement of the `@brm` block")
    nothing
elseif x.head == :(=) && _is_optional_prior_lhs(x.args[1])
    lhs, rhs = x.args
    _parse_effect!(_optional_prior_address(lhs), rhs; info, known=true, optional=true)
elseif x.head == :(=) && _is_effect_lhs(x.args[1])
    lhs, rhs = x.args
    _parse_effect!(lhs, rhs; info, known=true)
elseif x.head == :(=) && isxcall(x.args[2], :constant)
    _parse_constant!(x.args...; info)
elseif x.head == :(=)
    lhs, rhs = x.args
    parselocals!(rhs; info, val=:nonlocal)
    parselocals!(lhs; info, val=:local)
    value = _brm_plumbing_call(Symbol("@x"), :($assign($(xname(lhs)), $rhs)))
    _brm_plumbing_call(Symbol("@n"), Expr(:(=), lhs, value))
elseif isxcall(x, :~) && _is_optional_prior_lhs(x.args[2])
    _, lhs, rhs = x.args
    _parse_effect!(_optional_prior_address(lhs), rhs; info, optional=true)
elseif isxcall(x, :~) && _is_effect_lhs(x.args[2])
    _, lhs, rhs = x.args
    _parse_effect!(lhs, rhs; info)
elseif isxcall(x, :~) && Meta.isexpr(x.args[2], :vect)
    _, lhs, rhs = x.args
    _parse_joint_response!(lhs, rhs; info)
elseif isxcall(x, :~) && isxcall(x.args[2], :mi) &&
       length(x.args[2].args) == 2 && Meta.isexpr(x.args[2].args[2], :vect)
    _, lhs, rhs = x.args
    _parse_joint_response!(lhs.args[2], rhs; info, impute=true)
elseif (isxcall(x, :~) || isxcall(x, :.~)) && Meta.isexpr(x.args[2], :tuple)
    head, lhs, rhs = x.args
    _parse_broadcast_lhs!(lhs, rhs; info, head)
elseif isxcall(x, :~) && _is_hyper_lhs(x.args[2])
    _, lhs, rhs = x.args
    _parse_hyper!(lhs, rhs; info)
elseif isxcall(x, :.~) && _is_optional_prior_lhs(x.args[2])
    _parse_effect!(_optional_prior_address(x.args[2]), _brm_elementwise_law(x);
                   info, optional=true)
elseif isxcall(x, :.~) && _is_effect_lhs(x.args[2])
    _parse_effect!(x.args[2], _brm_elementwise_law(x); info)
elseif isxcall(x, :.~) && !(x.args[2] isa Symbol) && !_brm_is_response_call(x.args[2])
    parse!(_brm_vector_declaration(x); info)
elseif _brm_sampling_statement(x)
    head, lhs, rhs = x.args
    # Under `.~`, `Family.(args...)` is one law per entry and `Family(args...)`
    # one law every entry is drawn from. The analyses below read the law's
    # call; the statement keeps which of the two was written.
    dotted_law = head === :.~ && _brm_is_broadcast_call(rhs)
    if head === :.~
        dotted_law || Meta.isexpr(rhs, :call) || throw(ArgumentError(
            "@brm: write an elementwise observation as `$lhs .~ Family.(args...)`"))
        dotted_law && (rhs = Expr(:call, rhs.args[1], rhs.args[2].args...))
    end
    legacy_kernel_doblock = _is_brm_legacy_kernel_doblock(rhs)
    checks = Any[]
    rhs = _brm_closure_cell(rhs, checks)
    # Shield brms-style `(e | ID | g)` ranef IDs from parselocals! so the bare
    # ID symbol doesn't get registered as a data-column name. Left-associative
    # `|` lowers to `Expr(:call, :|, Expr(:call, :|, e, id), g)`; rewrite to a
    # three-arg `|` whose middle is a QuoteNode so parselocals! treats it as a
    # literal, not a bare Symbol. _x then sees the three-arg form and emits an
    # ExprColumn{|} with the id as a Symbol value.
    rhs = rewrite_ranef_ids(rhs)
    read_before = hasproperty(info, :inventory) ? copy(info.inventory.reads) : nothing
    parselocals!(rhs; info, val=:nonlocal)
    # A completion with group totals reads its keywords' columns as data.
    totals = _brm_mi_totals_lhs(lhs)
    response = totals === nothing ? lhs : Expr(:call, :mi, totals.inner)
    totals === nothing || foreach(r -> parselocals!(r; info, val=:nonlocal), totals.reads)
    parselocals!(response; info, val=:maybelocal)
    hasproperty(info, :inventory) &&
        _brm_inventory_statement!(info.inventory, response, rhs, legacy_kernel_doblock, read_before)
    statement = head === :.~ ?
        Expr(:call, _brm_broadcast_observation, lhs, rhs, dotted_law) :
        Expr(:call, :~, lhs, rhs)
    value = _brm_plumbing_call(Symbol("@x"), statement)
    parsed = _brm_plumbing_call(Symbol("@n"), Expr(:(=), lhs, value))
    legacy_kernel_doblock || !isempty(checks) || return parsed
    Expr(:block, (legacy_kernel_doblock ? (:($_brm_depwarn_kernel_doblock()),) : ())...,
        checks..., parsed)
else
    error("Don't know how to handle parse!($x)!")
end

# ---- `@plate for` kernel-cell surface --------------------------------------
#
# BRM's annotated plate is intentionally a surface rewrite, not a second
# implementation of grouped cells. It lowers to the already-authoritative
# `target ~ kernel(positionals...) do slices... ... end` IR before `_x` sees
# the formula. SBBRMI and RKBRMI therefore share every grouping, ragged-input,
# omitted-outcome, capture, and cell-observation rule with the legacy spelling.
#
# The accepted subset is the group-local kernel shape rather than StanBlocks'
# entire general annotated-loop language:
#
#     doses = groups(dose_subject => subject)
#     @plate for i in eachindex(t)
#         loc[i] = cell(t[i], dose[doses[i]], theta[i])
#         y[i] ~ normal(loc[i], sigma)
#     end
#
# An indexed read becomes one kernel positional and one cell parameter. An
# indexed assignment becomes a named cell value; the final indexed assignment
# is the collected kernel result. When that assignment is the cell's last
# statement its right-hand side is the cell's return value, as in a closure
# ending in an expression; otherwise the named value is returned. Bare
# assignments remain cell locals. This
# retains the StanBlocks/RKPPL distinction between model-scope indexed outputs
# and per-cell bare locals without asking either backend to learn new IR.
#
# A vector indexed like another grouping vector is read at the cell's indices
# through a model-scope binding, `x[rows[i]]` with `rows = groups(g => labels)`.
# The rewrite reads it as the positional `ragged(x, g, labels)`, so the lowered
# kernel — and with it the Stan program, the RK graph and the descriptor — is
# exactly the one the `kernel(...)` spelling with that positional produces.
#
# A cell whose only indexed statements are observations (`y[i] ~ …`) has no
# collected result. It lowers to a kernel whose closure ends in `nothing`, the
# closure spelling of "no value", under a compiler-owned name derived from the
# first observed response (`_brm_plate_effect_name`). Both backends then emit the
# cell's statements without a collected result, so a prediction the cell only
# observes stays a cell local instead of becoming a model-scope output.
_is_brm_plate(x) = Meta.isexpr(x, :macrocall) && !isempty(x.args) &&
                   x.args[1] === Symbol("@plate")

# A `@scan begin … end` statement inside an `@plate for` cell is one recurrence
# per cell, exactly as in StanBlocks and RKPPL: the seeds fill the first
# entries, the trailing `for` steps the rest. Its reads of sliced inputs
# (`y[i][t]`, `mu[i][t - 1]`) become reads of the cell's slice like any other
# cell read; the block itself is passed to the backend unchanged.
_is_brm_scan(x) = Meta.isexpr(x, :macrocall) && !isempty(x.args) &&
                  x.args[1] === Symbol("@scan")

# A `@scan begin … end` statement of the `@brm` block itself is one recurrence
# over the whole model, as at the top of a StanBlocks or RKPPL model
# (stanblocks-use §35, rkppl-use §5): a model with one series states it here
# instead of in a `@plate` cell of one subject. Its seeds fill the first
# entries by literal index and its one `for` loop steps the rest at a fixed
# lag; every array the block writes at an index (`stock[t] = …`) is carried,
# and after the block each is a model value under its own name, read like an
# assignment's (`y .~ Poisson.(stock)`). A bare `=` local of the loop stays a
# local of the step.
#
# The block is one assignment of its first carried array, whose value is the
# block itself (`_brm_scan_block`), and one of each further array, whose value
# names the first (`_brm_scan_carried`): every reader of any carried array
# depends on the block, and each backend emits the block once, verbatim, where
# the first array is assigned. The block reads model values and data by name,
# as a `@plate` cell does, so its body travels as the same `_BRMInlineBody`.
#
# Its seeds and steps assign: a `~` would declare a sampled state or observe a
# series at model scope, and neither has the declaration, coordinate and
# pointwise bookkeeping BRM keeps for a parameter or a response. A cell's
# `@scan` has it, so that is where `~` is written.
function _brm_model_scan_carried(x::Expr)
    shown = sprint(Base.show_unquoted, _brm_display_source(x, true))
    block = x.args[end]
    count(arg -> !(arg isa LineNumberNode), x.args[2:end]) == 1 &&
        Meta.isexpr(block, :block) || error(
        "@brm: a model-scope `@scan` takes `@scan begin … end`; got `$shown`")
    carried = Symbol[]
    loops = 0
    refuse(what) = error(
        "@brm: a model-scope `@scan` holds `=` seeds (`x[1] = …`), then one " *
        "`for t in …` loop of `=` steps (`x[t] = …`, or a local `z = …`); $what in `$shown`")
    function statement!(stmt, step::Bool)
        stmt isa LineNumberNode && return
        if Meta.isexpr(stmt, :for)
            step && refuse("got a loop inside the loop")
            loops == 0 || refuse("got a second loop")
            loops += 1
            binding = stmt.args[1]
            Meta.isexpr(binding, :(=), 2) && binding.args[1] isa Symbol ||
                refuse("the loop takes one variable, `for t in …`")
            body = stmt.args[2]
            foreach(s -> statement!(s, true), Meta.isexpr(body, :block) ? body.args : Any[body])
        elseif !step && loops > 0
            refuse("got `$(sprint(Base.show_unquoted, stmt))` after the loop")
        elseif _brm_sampling_statement(stmt) || isxcall(stmt, :~)
            error(
                "@brm: a model-scope `@scan` assigns its carried arrays with `=`; " *
                "`$(sprint(Base.show_unquoted, stmt))` would declare a sampled state " *
                "or observe a series at model scope, which BRM does not lower. Write " *
                "a recurrence with `~` seeds or steps in a `@plate for` cell's `@scan` " *
                "(brm-use, \"Recurrences in a cell\")")
        elseif Meta.isexpr(stmt, :(=), 2)
            lhs = stmt.args[1]
            if Meta.isexpr(lhs, :ref, 2) && lhs.args[1] isa Symbol
                lhs.args[1] in carried || push!(carried, lhs.args[1])
            elseif !(step && lhs isa Symbol)
                refuse(step ? "a step assigns `x[t] = …` or a local `z = …`, got " *
                              "`$(sprint(Base.show_unquoted, lhs))`" :
                              "a seed assigns `x[1] = …`, got " *
                              "`$(sprint(Base.show_unquoted, lhs))`")
            end
        else
            refuse("got `$(sprint(Base.show_unquoted, stmt))`")
        end
    end
    foreach(stmt -> statement!(stmt, false), block.args)
    loops == 1 || refuse("found no loop")
    isempty(carried) && refuse("found no carried array")
    carried
end

function _brm_parse_model_scan!(x::Expr, info)
    carried = _brm_model_scan_carried(x)
    # A zero-argument lambda around the block: its free reads are the block's
    # captures, the names it writes and its loop variable are bound inside.
    # Its third argument carries the block as written, for `show`.
    source = chomp(sprint(io -> _brm_print_cell_statements(io, Any[x], "");
        context=:brm_declaration => true))
    lambda = Expr(:->, Expr(:tuple), Expr(:block, x), (; source, outputs=(), plate=nothing))
    parselocals!(lambda; info, val=:nonlocal)
    foreach(name -> parselocals!(name; info, val=:local), carried)
    carry(name, rhs) = _brm_plumbing_call(Symbol("@n"), Expr(:(=), name,
        _brm_plumbing_call(Symbol("@x"), Expr(:call, assign, xname(name), rhs))))
    first_name = first(carried)
    Expr(:block,
        carry(first_name, Expr(:call, _brm_scan_block, lambda, map(QuoteNode, carried)...)),
        (carry(name, Expr(:call, _brm_scan_carried, first_name, QuoteNode(name)))
            for name in carried[2:end])...)
end

"""Marker callee of a model-scope `@scan` block's first carried array: its
arguments are the block (as an inline body) and the names of every array it
carries. Dispatch tag only — never called."""
function _brm_scan_block end
"""Marker callee of a further carried array of a model-scope `@scan` block:
its arguments are the block's first carried array and this array's name.
Dispatch tag only — never called."""
function _brm_scan_carried end

# The authored `@scan` macrocall of a model-scope block's inline body.
_brm_model_scan_source(body) = only(filter(stmt -> !(stmt isa LineNumberNode),
    _brm_inline_expr(body).args[2].args))

# The cell's statements with every `@scan` block's seeds and step statements
# spliced in, for the checks that look at every observation of the cell.
function _brm_plate_flat_statements(stmts)
    flat = Any[]
    function visit(stmt)
        if _is_brm_scan(stmt)
            visit(stmt.args[end])
        elseif Meta.isexpr(stmt, :block)
            foreach(visit, stmt.args)
        elseif Meta.isexpr(stmt, :for)
            visit(stmt.args[2])
        elseif !(stmt isa LineNumberNode)
            push!(flat, stmt)
        end
    end
    foreach(visit, stmts)
    flat
end

# A model-scope binding `rows = groups(g => labels)` names, for each entry of
# the label vector `labels`, the indices of `g` that hold it ([`groups`](@ref)).
# A `@plate` cell over those labels reads a vector indexed like `g` at its own
# label's indices, `x[rows[i]]`, and `indexin(idx[rows[i]], other[i])` gives
# the positions of the indices `idx` holds among `other[i]`: what the same
# Julia loop computes. Both lower to the kernel input `ragged(x, g, labels)`
# (`into = ` the other grouping for `indexin`). Collected before parsing so a
# binding may follow the cells that read it. A `ragged(x, group)` statement,
# which changed what `x[i]` means in every cell without saying so there, is
# refused (todo `1nfukuv`, decision `0ivno7u`, guiding principle `1mwjios`).
const _BRMPlateGrouping =
    NamedTuple{(:group, :cells, :order),Tuple{Symbol,Symbol,Union{Nothing,Symbol}}}

_is_brm_plate_grouping(x) = isxcall(x, :ragged)
_is_brm_plate_binding(x) = Meta.isexpr(x, :(=), 2) && isxcall(x.args[2], :groups)
# A `ragged(...)` anywhere in a statement's LHS, bare or wrapped
# (`mi(ragged(y, g)) ~ …`, `log(ragged(y, g)) ~ …`).
_brm_lhs_reads_ragged(x) =
    isxcall(x, :~) ? _brm_reads_ragged(x.args[2]) :
    Meta.isexpr(x, :(=), 2) && _brm_reads_ragged(x.args[1])
_brm_reads_ragged(x) = false
_brm_reads_ragged(x::Expr) = isxcall(x, :ragged) || any(_brm_reads_ragged, x.args)

function _brm_retired_ragged(x, i=:i)
    "@brm: `$(sprint(Base.show_unquoted, x))`: `ragged(...)` statements and reads " *
    "are retired; they changed what a name means in a cell without saying so there " *
    "(todo `1nfukuv`). Bind the indices at model scope and read the vector at them " *
    "in the cell: `rows = groups(group => labels)` (one entry of `labels` per cell, " *
    "such as the plate's random-effect grouping vector), then `x[rows[$i]]` to read " *
    "and `y[rows[$i]] ~ …` to observe. An index vector into another grouping " *
    "(`ragged(idx, group; into = target)`) is `indexin(idx[rows[$i]], target_rows[$i])` " *
    "with `target_rows = groups(target => labels)`. A response observed against a " *
    "plate result is observed in that cell, `y[rows[$i]] ~ Family(pred[$i], …)`."
end

function _brm_plate_groupings(x)
    groupings = OrderedDict{Symbol,_BRMPlateGrouping}()
    function collect!(stmt)
        if Meta.isexpr(stmt, :block)
            foreach(collect!, stmt.args)
        elseif _is_brm_plate_grouping(stmt)
            error(_brm_retired_ragged(stmt))
        elseif _is_brm_plate_binding(stmt)
            name, call = stmt.args
            shown = sprint(Base.show_unquoted, stmt)
            binding = _brm_plate_binding(call)
            name isa Symbol && binding !== nothing || error(
                "@brm: a model-scope grouping binds `rows = groups(g => labels)` or " *
                "`rows = groups(g => labels; order = t)` with data names `g`, `labels` " *
                "and `t`; a plate over the groups of `g` itself is " *
                "`@plate for p in groups(g)`; got `$shown`")
            binding.group === binding.cells && error(
                "@brm: `$shown` matches `$(binding.group)` against itself; a plate over " *
                "the groups of `$(binding.group)` is `@plate for p in groups($(binding.group))`")
            haskey(groupings, name) && error(
                "@brm: `$name` is bound twice (`$(_brm_plate_grouping_repr(name, groupings[name]))` " *
                "and `$shown`)")
            groupings[name] = binding
        end
    end
    collect!(x)
    groupings
end

# `groups(g => labels)` or `groups(g => labels; order = t)` with data names, as
# `(; group, cells, order)`, or `nothing`.
function _brm_plate_binding(call)
    positional, keywords = Any[], Any[]
    for arg in call.args[2:end]
        Meta.isexpr(arg, :parameters) ? append!(keywords, arg.args) :
        Meta.isexpr(arg, :kw) ? push!(keywords, arg) : push!(positional, arg)
    end
    length(positional) == 1 || return nothing
    spec = only(positional)
    Meta.isexpr(spec, :call, 3) && spec.args[1] === :(=>) && spec.args[2] isa Symbol &&
        spec.args[3] isa Symbol || return nothing
    order = nothing
    for keyword in keywords
        Meta.isexpr(keyword, :kw, 2) && keyword.args[1] === :order &&
            keyword.args[2] isa Symbol && order === nothing || return nothing
        order = keyword.args[2]
    end
    (; group=spec.args[2], cells=spec.args[3], order)
end

# The positional arguments, `into=` target and `order=` column of a kernel
# input `ragged(...)` or a `groups(...)` header, or `nothing` when it carries
# any other keyword.
function _brm_plate_grouping_args(stmt)
    positional, keywords = Any[], Any[]
    for arg in stmt.args[2:end]
        Meta.isexpr(arg, :parameters) ? append!(keywords, arg.args) :
        Meta.isexpr(arg, :kw) ? push!(keywords, arg) : push!(positional, arg)
    end
    options = Dict{Symbol,Symbol}()
    matrix_rows = false
    for keyword in keywords
        # `matrix_rows = true`: the cell reads whole rows of a matrix, `x[p, :]`.
        if Meta.isexpr(keyword, :kw, 2) && keyword.args[1] === :matrix_rows &&
                keyword.args[2] === true && !matrix_rows
            matrix_rows = true
            continue
        end
        Meta.isexpr(keyword, :kw, 2) && keyword.args[1] in (:into, :order) &&
            keyword.args[2] isa Symbol && !haskey(options, keyword.args[1]) ||
            return nothing
        options[keyword.args[1]] = keyword.args[2]
    end
    (; positional, into=get(options, :into, nothing), order=get(options, :order, nothing),
       matrix_rows)
end

# `ragged(x, …)` read as whole rows of a matrix `x` (`x[p, :]`, `x[rows[i], :]`):
# the same input with `matrix_rows = true`.
function _brm_plate_matrix_rows(call)
    call = copy(call)
    k = findfirst(a -> Meta.isexpr(a, :parameters), call.args)
    keyword = Expr(:kw, :matrix_rows, true)
    k === nothing ? insert!(call.args, 2, Expr(:parameters, keyword)) :
        (call.args[k] = Expr(:parameters, call.args[k].args..., keyword))
    call
end

function _brm_plate_grouping_repr(name, (; group, cells, order)::_BRMPlateGrouping)
    "$name = groups($group => $cells" * (order === nothing ? ")" : "; order = $order)")
end

# The kernel input a cell read `x[rows[i]]` lowers to:
# `ragged(x, group, cells[; order = t])`.
function _brm_plate_grouping_input(name, (; group, cells, order)::_BRMPlateGrouping)
    call = Expr(:call, :ragged, name, group, cells)
    isnothing(order) || insert!(call.args, 2, Expr(:parameters, Expr(:kw, :order, order)))
    call
end

# The kernel input `indexin(idx[rows[i]], target_rows[i])` lowers to: `idx`'s
# entries for the cell, each the position of the index it holds among the
# cell's indices of the target grouping, `ragged(idx, group, cells; into =
# target)`. The positions are into the target's indices in index order, so
# neither binding takes an `order`.
function _brm_plate_indexin_input(idx, rows, target, groupings, shown)
    a, b = groupings[rows], groupings[target]
    a.cells === b.cells || error(
        "@brm: `$shown` reads `$rows[…]` and `$target[…]`, which list different " *
        "cells (`$(a.cells)` and `$(b.cells)`); one plate has one set of cells")
    a.order === nothing && b.order === nothing || error(
        "@brm: `$shown` takes positions among the target's indices in index order; " *
        "bind `$rows` and `$target` without `order`")
    Expr(:call, :ragged, Expr(:parameters, Expr(:kw, :into, b.group)), idx, a.group, a.cells)
end

# `x[rows[i]]` for a bound `rows`, as `(x, rows)`, or `nothing`.
_brm_plate_binding_read(ex, i, groupings) =
    Meta.isexpr(ex, :ref, 2) && ex.args[1] isa Symbol && _brm_plate_indexed(ex.args[2], i) &&
    haskey(groupings, ex.args[2].args[1]) ? (ex.args[1], ex.args[2].args[1]) : nothing

# `indexin(idx[rows[i]], target[i])` for bound `rows` and `target`, as
# `(idx, rows, target, zero)`, or `nothing`. `something.(indexin(…), 0)` keeps an
# index `0` ("no index") as `0` (`zero = true`); in plain `indexin(…)` it has
# no position, which the build refuses (`_brm_check_indexin_zero`).
function _brm_plate_indexin_read(ex, i, groupings)
    zero = Meta.isexpr(ex, :., 2) && ex.args[1] === :something &&
        Meta.isexpr(ex.args[2], :tuple, 2) && ex.args[2].args[2] == 0
    zero && (ex = ex.args[2].args[1])
    isxcall(ex, :indexin) && length(ex.args) == 3 || return nothing
    read = _brm_plate_binding_read(ex.args[2], i, groupings)
    target = ex.args[3]
    read !== nothing && _brm_plate_indexed(target, i) && haskey(groupings, target.args[1]) ||
        return nothing
    (read..., target.args[1], zero)
end

# A binding no cell reads would leave the author believing a vector is grouped
# somewhere it is not, for example in a top-level likelihood. Returns the
# refusal, or `nothing` when every binding is read.
function _brm_unread_plate_groupings(groupings, grouped_reads)
    unread = [name for name in keys(groupings) if !(name in grouped_reads)]
    isempty(unread) && return nothing
    "@brm: " * join(("`$(_brm_plate_grouping_repr(name, groupings[name]))`" for name in unread), ", ") *
    " binds indices that a `@plate for i in …` cell reads a vector at, `x[$(first(unread))[i]]`, " *
    "but no cell reads " * join(("`$name`" for name in unread), ", ")
end

function _brm_plate_loop(x::Expr)
    length(x.args) == 3 || error(
        "@brm: `@plate` takes exactly `@plate for i in eachindex(x) ... end`")
    loop = x.args[3]
    Meta.isexpr(loop, :for) || error(
        "@brm: `@plate` takes exactly `@plate for i in eachindex(x) ... end`")
    binding = loop.args[1]
    Meta.isexpr(binding, :(=), 2) && binding.args[1] isa Symbol || error(
        "@brm: a kernel `@plate` takes one loop variable, `for i in ...`")
    binding.args[1], binding.args[2], loop.args[2]
end

# `@plate for p in groups(g; order = t)`: one cell per distinct label of the
# data column `g`, and each read `x[p]` is `x`'s values on group `p`'s rows,
# ascending in `t` when `order` is given (decision `1pnob5t`). It lowers to the
# kernel positional `ragged(x, g, g; order = t)` for every name the cell reads.
# Returns `(; group, order)`, or `nothing` for an `eachindex`/`axes` range.
function _brm_plate_header_grouping(range)
    isxcall(range, :groups) || return nothing
    args = _brm_plate_grouping_args(range)
    args !== nothing && length(args.positional) == 1 && only(args.positional) isa Symbol &&
        args.into === nothing || error(
        "@brm: a grouped `@plate` range is `groups(g)` or `groups(g; order = t)` with a " *
        "grouping data column `g` and a time column `t`; got " *
        "`$(sprint(Base.show_unquoted, range))`")
    (; group=only(args.positional), args.order)
end
# Each read joins the header's grouping, which is also its own cell label
# column (`_brm_kernel_plate_cells`).
_brm_plate_header_input(name, (; group, order)) = order === nothing ?
    Expr(:call, :ragged, name, group, group) :
    Expr(:call, :ragged, Expr(:parameters, Expr(:kw, :order, order)), name, group, group)

function _brm_plate_range_input(range)
    Meta.isexpr(range, :call) || error(
        "@brm: a kernel `@plate` range must be `eachindex(x)`, `axes(x, 1)` or `groups(g)`")
    head = range.args[1]
    if head === :eachindex && length(range.args) == 2
        return range.args[2]
    elseif head === :axes && length(range.args) == 3 && range.args[3] == 1
        return range.args[2]
    end
    error("@brm: a kernel `@plate` range must be `eachindex(x)`, `axes(x, 1)` or `groups(g)`")
end

function _brm_plate_input_key(x)
    x isa Symbol && return (:column, x)
    # `ragged(x, group)`, or `ragged(x, group, cells)` lowered from a model-scope
    # `ragged(x, group => cells)`, either with an optional `into=target` and
    # `order=time`.
    args = isxcall(x, :ragged) ? _brm_plate_grouping_args(x) : nothing
    if args !== nothing && length(args.positional) in (2, 3) &&
       all(arg -> arg isa Symbol, args.positional)
        return (:ragged, args.positional..., args.into, args.order, args.matrix_rows)
    end
    # A property read, such as a component's returned field `kin.recovery`,
    # is a model value: name it at model scope and slice that name.
    if Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode
        shown = sprint(Base.show_unquoted, x)
        local_name = x.args[2].value
        error("@brm: a kernel `@plate` slices names (`x[i]`); bind `$shown` at model " *
            "scope, `$local_name = $shown`, and read `$local_name[i]` in the cell")
    end
    error(
        "@brm: a kernel `@plate` slices formula and data names (`x[i]`), and reads a " *
        "vector indexed like another grouping vector through a model-scope binding, " *
        "`x[rows[i]]` with `rows = groups(group => labels)`; got `$(repr(x))`")
end

_brm_plate_param(x::Symbol) = x
_brm_plate_param(x::Expr) = _brm_plate_grouping_args(x).positional[1]::Symbol # validated by `_brm_plate_input_key`

_brm_plate_indexed(x, i) = Meta.isexpr(x, :ref, 2) && x.args[2] === i

# Keep slices distinct from names until the entire cell has been rewritten.
# In `v[i] + sum(v)` only the second v is then a free read, in either order.
# A prior address reads no value: its slots name a target, a term and a
# component, so `time` in `length_scale(field, gmrf(…, time[p]), time)` leaves
# the slice `time[p]` its own name. Only the law or value it is given is read.
function _brm_plate_formals(positionals, aliases, body, rewritten)
    reads = _brm_cell_value_refs!(Set{Symbol}(), Expr(:block, (_is_prior_address_statement(stmt) ?
        _brm_prior_statement_value(stmt) : stmt for stmt in rewritten.args)...))
    # A generated alias must also avoid an inner binding that could hide it.
    taken = _brm_body_names!(Set{Symbol}(), body)
    params = Symbol[]
    for (j, source) in pairs(positionals)
        param = _brm_plate_param(source)
        if param in reads || param in params
            param = something(aliases[j], Symbol(param, :_, j))
            while param in taken || param in params
                param = Symbol(param, :_)
            end
        end
        push!(params, param)
    end
    params
end
_brm_plate_bind_inputs(x, params) = x
_brm_plate_bind_inputs(x::Expr, params) = x.head === :brm_plate_input ? params[only(x.args)] :
    Expr(x.head, map(a -> _brm_plate_bind_inputs(a, params), x.args)...)

# An ordinal read inside the cell is supplied by the backend's plate index.
# Keep it distinct from a model name and from names bound by an inner loop.
_brm_plate_has_index(x) = false
_brm_plate_has_index(x::Expr) = x.head === :brm_plate_index || any(_brm_plate_has_index, x.args)
_brm_plate_bind_index(x, index) = x
_brm_plate_bind_index(x::Expr, index) = x.head === :brm_plate_index ? index :
    Expr(x.head, map(a -> _brm_plate_bind_index(a, index), x.args)...)

# An observation samples data, so that omitting the data turns it into a prior
# draw; a name the cell defines by `=` has nothing to draw. StanBlocks refuses
# such a `~` inside every plate cell, but its message names BRM's lowered kernel
# formal (`qt_y = y`, "write `y ~ …`"), and `y ~ …` in an `@plate` cell reads
# the whole column. Refuse it here in the authored spelling instead.
function _brm_plate_check_observed(lhs, i, bare_bindings, output_set)
    if lhs isa Symbol && haskey(bare_bindings, lhs)
        rhs = bare_bindings[lhs]
        fix = _brm_plate_indexed(rhs, i) ? "write `$rhs ~ …` instead" :
              "observe the data it is computed from instead"
        error(
            "@brm: kernel `@plate` observation `$lhs ~ …` samples `$lhs`, which " *
            "this cell defines as `$lhs = $rhs`. An observation samples the data " *
            "itself, so that omitting the data turns it into a prior draw; a value " *
            "defined by `=` has nothing to draw — $fix")
    elseif _brm_plate_indexed(lhs, i) && lhs.args[1] in output_set
        error(
            "@brm: kernel `@plate` observation `$lhs ~ …` samples the plate output " *
            "`$lhs`, which this cell defines by `=`; observe the data itself")
    end
end

_brm_sampling_statement(x) = isxcall(x, :~) || isxcall(x, :.~)
# A response that is a column read through a marker, `mi(y)` or `ragged(y)`:
# `mi(y) .~ Normal.(mu, sigma)` is an observation by entry, not a declared
# vector.
_brm_is_response_call(lhs) = isxcall(lhs, :mi) || isxcall(lhs, :ragged)

_brm_cell_ref(scope, arg) = Meta.isexpr(arg, :call, 2) &&
    _sb_cell_binding(scope, first(arg.args)) === Ref

# Each ordinal cell supplies a single vector of cutpoints. Both emitters
# receive that vector as a whole value after the broadcast is lowered.
function _brm_cell_thresholds(scope, arg)
    cuts = _brm_cell_ref(scope, arg) ? arg.args[2] : arg
    (cuts === :nothing || cuts === nothing) && throw(ArgumentError(
        "@brm: an in-cell `Ordinal` takes its thresholds explicitly. " *
        "Only a model-scope response has a fitted level table."))
    cuts
end

function _brm_check_cell_broadcast_family(scope, law)
    head, tuple = law.args
    family = _sb_cell_binding(scope, head)
    _rk_joint_observation(family) && throw(ArgumentError(
        "@brm: a broadcast cell draw requires an elementwise law. " *
        "For one joint event write `x ~ $head(...)`."))
    if family === coarsened && !isempty(tuple.args) && _brm_is_broadcast_call(first(tuple.args))
        return _brm_check_cell_broadcast_family(scope, first(tuple.args))
    end
    if family === Ordinal
        args = filter(arg -> !Meta.isexpr(arg, (:kw, :parameters)), tuple.args)
        if length(args) in (4, 5) && !_brm_cell_ref(scope, args[4])
            cuts = args[4]
            _brm_cell_thresholds(scope, cuts)
            throw(ArgumentError("@brm: a cell's `Ordinal` takes one threshold vector " *
                "for the cell. Write `Ref($cuts)` in position four so every observation " *
                "receives the whole vector."))
        end
    end
    nothing
end

# The two emitters read a wrapper's base constructor one entry at a time.
# Keep the dots inside its arguments, e.g. the product in TDist.(nu .* w[i]).
_brm_cell_base_call(base) = _brm_is_broadcast_call(base) ?
    Expr(:call, first(base.args), last(base.args).args...) : base

# After _brm_cell_draw strips the outer broadcast, a bounded observation
# still has its base constructor and positional bounds. Both emitters take
# a scalar family expression and named bounds.
function _brm_cell_bound_arguments(f, law::Expr)
    names = _brm_julia_bound_arguments(f)
    (isempty(names) || length(law.args) != length(names) + 2) && return law
    head, base = law.args[1:2]
    base = _brm_cell_base_call(base)
    Meta.isexpr(base, :call) || return law
    bounds = Expr(:parameters)
    for (name, value) in zip(names, law.args[3:end])
        Meta.isexpr(value, (:kw, :parameters)) && return law
        value === :nothing || value === nothing ||
            push!(bounds.args, Expr(:kw, name, value))
    end
    Expr(:call, head, bounds, base)
end

# Strip only the outer broadcast. Dots in the arguments are Julia operations
# on a cell's actual values (for example, log.(scale[i])).
function _brm_cell_draw(stmt, checks)
    isxcall(stmt, :.~) || return stmt
    lhs, rhs = stmt.args[2:3]
    _brm_is_broadcast_call(rhs) || throw(ArgumentError(
        "@brm: write an elementwise cell law as `$lhs .~ Family.(args...)`"))
    head, tuple = rhs.args
    # A latent through a bijection (`T::shares(total) .~ Law.(args…)`) carries
    # it as internal keywords (`_brm_desugar_cell_statement`), kept on the draw.
    internal(arg) = Meta.isexpr(arg, :kw, 2) && arg.args[1] in (:_brm_bijection, :_brm_total)
    bijection = filter(internal, tuple.args)
    args = filter(!internal, tuple.args)
    any(arg -> Meta.isexpr(arg, :parameters) || Meta.isexpr(arg, :kw), args) &&
        throw(ArgumentError("@brm: a broadcast cell law takes positional arguments"))
    scope = Expr(:macrocall, Symbol("@__MODULE__"), LineNumberNode(0))
    push!(checks, Expr(:call, _brm_check_cell_broadcast_family, scope, QuoteNode(rhs)))
    if Meta.isexpr(lhs, :ref, 2) && isxcall(lhs.args[2], :(:))
        lhs.args[1] isa Symbol || throw(ArgumentError("@brm: a declared cell vector needs a name"))
        n = _brm_declared_extent(lhs.args[2], sprint(Base.show_unquoted, stmt))
        isempty(args) && throw(ArgumentError("@brm: give the declared cell vector's law its arguments"))
        # A literal can use fill directly. Other arguments may be a scalar or
        # a vector, whose broadcast must fit the declared destination.
        for j in eachindex(args)
            arg = args[j]
            if arg isa Number
                j == 1 && (args[j] = Expr(:call, :fill, arg, n))
            else
                args[j] = Expr(:call, GlobalRef(@__MODULE__, :_brm_cell_vector_arg), arg, n)
            end
        end
        lhs = lhs.args[1]
    end
    Expr(:call, :~, lhs, Expr(:call, head, args..., bijection...))
end

function _brm_plate_outputs(body, i)
    stmts = Meta.isexpr(body, :block) ? body.args : Any[body]
    outputs = Symbol[]
    for stmt in stmts
        stmt isa LineNumberNode && continue
        if Meta.isexpr(stmt, :(=), 2) && _brm_plate_indexed(stmt.args[1], i)
            lhs = stmt.args[1].args[1]
            lhs isa Symbol || error(
                "@brm: an indexed `@plate` output must be `name[$i] = ...`; " *
                "got `$(repr(stmt.args[1]))`")
            lhs in outputs && error(
                "@brm: kernel `@plate` output `$lhs[$i]` is assigned more than once")
            push!(outputs, lhs)
        end
    end
    isempty(outputs) && !any(_brm_sampling_statement, _brm_plate_flat_statements(stmts)) && error(
        "@brm: a kernel `@plate` cell needs an indexed output (`loc[$i] = ...`) " *
        "or an observation (`y[$i] ~ ...`); this one has neither")
    stmts, outputs
end

# The compiler-owned kernel name of an observation-only cell: its first observed
# response plus `_cell` (`y[i] ~ …` and `y[rows[i]] ~ …` both give `y_cell`).
# Backends derive the cell's emitted names from it, as they do from an output's.
function _brm_plate_effect_name(stmts, i)
    for stmt in _brm_plate_flat_statements(stmts)
        _brm_sampling_statement(stmt) || continue
        base = _brm_plate_observed_name(stmt.args[2], i)
        base === nothing || return Symbol(base, :_cell)
    end
    error("@brm: an observation-only kernel `@plate` cell observes a response " *
          "`y[$i] ~ …` or `y[rows[$i]] ~ …`")
end
# `y` for `y[i]`, `y[rows[i]]`, or a scan step's entry of either (`y[i][t]`).
function _brm_plate_observed_name(observed, i)
    Meta.isexpr(observed, :ref, 2) || return nothing
    _brm_plate_indexed(observed, i) || _brm_plate_indexed(observed.args[2], i) ||
        return _brm_plate_observed_name(observed.args[1], i)
    base = observed.args[1]
    base isa Symbol && return base
    Meta.isexpr(base, :., 2) || return nothing
    names = _brm_documentation_lhs(base)
    isempty(names) ? nothing : only(names)
end

# A kernel closure ending in `nothing` has no collected result; backends emit its
# statements without one. `_brm_cell_without_result` drops that terminal marker.
function _brm_cell_has_no_result(statements)
    final = findlast(statement -> !(statement isa LineNumberNode), statements)
    final !== nothing && statements[final] === :nothing
end
function _brm_cell_without_result(statements)
    final = findlast(statement -> !(statement isa LineNumberNode), statements)
    Any[statements[1:final-1]; statements[final+1:end]]
end

function _brm_plate_kernel(x::Expr; groupings=Dict{Symbol,_BRMPlateGrouping}(),
                           grouped_reads=Set{Symbol}(), authored=x, checks=Any[])
    i, range, body = _brm_plate_loop(x)
    stmts, outputs = _brm_plate_outputs(body, i)
    output_set = Set(outputs)

    positionals = Any[]
    aliases = Union{Nothing,Symbol}[]
    keys = Any[]

    # `alias` names a second read of the same vector, `x[other[i]]` beside
    # `x[rows[i]]`: each is its own gather, bound to its own cell name.
    function add_input(source, alias=nothing)
        key = _brm_plate_input_key(source)
        found = findfirst(isequal(key), keys)
        found === nothing || return Expr(:brm_plate_input, found)
        param = _brm_plate_param(source)
        param in output_set && error(
            "@brm: kernel `@plate` output `$param[$i]` also names a sliced input; " *
            "use a distinct output name")
        push!(keys, key)
        push!(positionals, source)
        push!(aliases, alias)
        Expr(:brm_plate_input, length(positionals))
    end

    # A cell reads a vector at its label's indices through a model-scope
    # binding, `x[rows[i]]` or `indexin(idx[rows[i]], target[i])`. In a
    # `groups(...)` plate every read `x[p]` is the header's group instead.
    cell_groupings = Symbol[]
    header = _brm_plate_header_grouping(range)
    header_source = sprint(Base.show_unquoted, range)
    # Nothing outside the plate could tell which group a collected value
    # belongs to: it would be matched to the groups by position, the hazard
    # `ragged(x, group => cells)` exists to rule out (`3681f4a`).
    header === nothing || isempty(outputs) || error(
        "@brm: a `@plate for $i in $header_source` cell observes its group's rows " *
        "and collects no result; `$(first(outputs))[$i] = …` would leave a value " *
        "per group that nothing outside the plate can match to its group. Keep " *
        "the value a cell local (`$(first(outputs)) = …`) and observe in the cell.")
    function grouped(source)
        if header !== nothing
            source isa Symbol || error(
                "@brm: a `@plate for $i in $header_source` cell reads names as " *
                "`x[$i]`, each the rows of group `$i`; got " *
                "`$(sprint(Base.show_unquoted, source))`")
            haskey(groupings, source) && error(
                "@brm: a `@plate for $i in $header_source` cell reads its group's " *
                "entries as `x[$i]`; `$source[$i]` reads the indices " *
                "`$(_brm_plate_grouping_repr(source, groupings[source]))` binds")
            return _brm_plate_header_input(source, header)
        elseif isxcall(source, :ragged)
            error(_brm_retired_ragged(Expr(:ref, source, i), i))
        elseif source isa Symbol && haskey(groupings, source)
            error(
                "@brm: `$source[$i]` is cell `$i`'s indices " *
                "(`$(_brm_plate_grouping_repr(source, groupings[source]))`); read a " *
                "vector at them, `x[$source[$i]]`")
        end
        source
    end
    function read_grouping!(rows)
        push!(grouped_reads, rows)
        rows in cell_groupings || push!(cell_groupings, rows)
    end

    # The range anchor participates even when the body does not read it: it is
    # the subject-count witness in the no-random-effects panel form. A
    # `groups(...)` plate's cells are its grouping's labels instead.
    anchor = isnothing(header) ? _brm_plate_range_input(range) : nothing
    first_axis = isnothing(header) && isxcall(range, :axes)
    header === nothing && add_input(grouped(anchor))

    function rewrite(ex, bound=Set{Symbol}())
        if ex === i && !(i in bound)
            header === nothing || error(
                "@brm: a grouped `@plate` index selects a group's rows; use it in `x[$i]` reads")
            return Expr(:brm_plate_index)
        elseif ex isa Symbol && ex in output_set && !(ex in bound)
            # Only an explicit output slice may lower to the cell-local name.
            # Otherwise e.g. sum(w) silently becomes sum(w[i]).
            error("@brm: this `@plate` defines `$ex[$i]` one cell at a time. " *
                "Read `$ex[$i]` for this cell's value or read the whole `$ex` after the plate.")
        end
        ex isa Expr || return ex
        if ex.head === :generator
            inner = copy(bound)
            function specification(spec)
                if Meta.isexpr(spec, :(=), 2)
                    source = rewrite(spec.args[2], bound)
                    _brm_bound_symbols!(inner, spec.args[1])
                    return Expr(:(=), spec.args[1], source)
                elseif Meta.isexpr(spec, :filter)
                    bindings = map(specification, spec.args[2:end])
                    return Expr(:filter, rewrite(first(spec.args), inner), bindings...)
                else
                    return rewrite(spec, bound)
                end
            end
            specs = map(specification, ex.args[2:end])
            return Expr(:generator, rewrite(first(ex.args), inner), specs...)
        elseif ex.head === :->
            inner = _brm_bound_symbols!(copy(bound), first(ex.args))
            return Expr(:->, first(ex.args), rewrite(last(ex.args), inner))
        elseif ex.head === :quote
            return ex
        elseif (ex.head in (:kw, :(=), :call, :macrocall) || _brm_is_broadcast_call(ex)) &&
                first(ex.args) isa Symbol && first(ex.args) in output_set
            # A keyword, field label or function name does not read the output.
            return Expr(ex.head, first(ex.args), map(a -> rewrite(a, bound), ex.args[2:end])...)
        elseif i in bound || (ex.head === :ref && first(ex.args) isa Symbol && first(ex.args) in bound)
            return Expr(ex.head, map(a -> rewrite(a, bound), ex.args)...)
        end
        read = _brm_plate_binding_read(ex, i, groupings)
        indexed = _brm_plate_indexin_read(ex, i, groupings)
        if header !== nothing && (read !== nothing || indexed !== nothing)
            error(
                "@brm: a `@plate for $i in $header_source` cell reads its group's " *
                "entries as `x[$i]`; got `$(sprint(Base.show_unquoted, ex))`")
        elseif read !== nothing
            name, rows = read
            name in output_set && error(
                "@brm: `$(sprint(Base.show_unquoted, ex))` reads the plate output " *
                "`$name` at indices; a plate output has one value per cell, `$name[$i]`")
            read_grouping!(rows)
            return add_input(_brm_plate_grouping_input(name, groupings[rows]), Symbol(name, :_, rows))
        elseif indexed !== nothing
            idx, rows, target, zero = indexed
            read_grouping!(rows)
            read_grouping!(target)
            shown = sprint(Base.show_unquoted, ex)
            zero || push!(checks, :($_brm_check_indexin_zero($shown, $idx)))
            return add_input(_brm_plate_indexin_input(idx, rows, target, groupings, shown),
                Symbol(idx, :_, rows, :_, target))
        end
        if _brm_plate_indexed(ex, i)
            source = ex.args[1]
            if source isa Symbol && source in output_set
                return source
            end
            return add_input(grouped(source))
        end
        # Whole rows of a matrix: `G[p, :]` in a `groups(...)` plate, or
        # `G[rows[i], :]` through a binding. The cell reads the rows as a matrix.
        if Meta.isexpr(ex, :ref, 3) && ex.args[3] === :(:) && ex.args[1] isa Symbol
            source = ex.args[1]
            row_read = Expr(:ref, source, ex.args[2])
            shown = sprint(Base.show_unquoted, ex)
            source in output_set && error(
                "@brm: `$shown` reads rows of the plate output `$source`; a plate " *
                "output has one value per cell, `$source[$i]`")
            # In an `eachindex`/`axes` plate, `M[i, :]` is row `i` at the cell's
            # position, read below with the cell index as one of `M`'s axes.
            if _brm_plate_indexed(row_read, i) && header !== nothing
                return add_input(_brm_plate_matrix_rows(grouped(source)), Symbol(source, :_rows))
            end
            read = _brm_plate_binding_read(row_read, i, groupings)
            if read !== nothing
                header === nothing || error(
                    "@brm: a `@plate for $i in $header_source` cell reads its group's " *
                    "rows as `x[$i, :]`; got `$shown`")
                name, rows = read
                read_grouping!(rows)
                return add_input(_brm_plate_matrix_rows(
                    _brm_plate_grouping_input(name, groupings[rows])), Symbol(name, :_, rows, :_rows))
            end
        end
        # A reference with the loop variable as one of ITS OWN axes (`M[i, :]`,
        # `M[:, i]`, `A[i, j]`) in an `eachindex`/`axes` plate reads the array
        # whole at the cell's position, as the Julia loop does: the cell index
        # is the plate's ordinal (`:brm_plate_index`), and the array is a
        # model-scope or data name read by the cell like any other. A plate
        # output holds one value per cell, and a `groups` binding holds a
        # cell's indices, so neither has such an axis.
        # Nested indexed lanes remain valid: `catalog[index[i]]` recursively
        # becomes `catalog[index]`, with `index` registered as the positional.
        if header === nothing && ex.head === :ref && length(ex.args) >= 3 &&
                any(a -> a === i, ex.args[2:end]) && ex.args[1] isa Symbol
            source = ex.args[1]
            !first_axis && source === anchor && error(
                "@brm: `@plate for $i in $header_source` has one cell per entry " *
                "`$anchor[$i]` of `$anchor`, not one per row, so the cell cannot read " *
                "`$anchor` along an axis. Use `@plate for $i in axes($anchor, 1)` for rows")
            shown = sprint(Base.show_unquoted, ex)
            source in output_set && error(
                "@brm: `$shown` reads the plate output `$source` along an axis; a " *
                "plate output has one value per cell, `$source[$i]`")
            grouped(source)
            return Expr(:ref, source, map(a -> rewrite(a, bound), ex.args[2:end])...)
        end
        if ex.head === :ref && any(a -> a === i, ex.args[2:end])
            error(
                "@brm: kernel `@plate` inputs use one cell slice `x[$i]`; got " *
                "`$(repr(ex))`")
        end
        Expr(ex.head, map(a -> rewrite(a, bound), ex.args)...)
    end

    rewritten = Any[]
    bare_bindings = Dict{Symbol,Any}() # cell local => authored right-hand side

    # A response observed through a binding has every entry in a cell
    # (`0q8hcwq`), so a second binding observing it would observe every entry
    # again. Reads through several bindings are independent gathers.
    observed_through = Dict{Symbol,Symbol}() # response => the binding observing it
    function observe!(lhs)
        while Meta.isexpr(lhs, :ref, 2) && _brm_plate_binding_read(lhs, i, groupings) === nothing
            lhs = lhs.args[1]
        end
        read = _brm_plate_binding_read(lhs, i, groupings)
        read === nothing && return
        name, rows = read
        seen = get!(observed_through, name, rows)
        seen === rows || error(
            "@brm: kernel `@plate` cell observes `$name` through both `$seen` and " *
            "`$rows`; a binding that observes a response places every entry in a " *
            "cell, so the second would observe every entry of `$name` again. " *
            "Observe `$name` through one binding.")
    end

    function rewrite_draw(stmt, bound=Set{Symbol}())
        draw = _brm_cell_draw(stmt, checks)
        lhs, rhs = draw.args[2:3]
        _brm_plate_check_observed(lhs, i, bare_bindings, output_set)
        observe!(lhs)
        Expr(:call, :~, rewrite(lhs, bound), rewrite(rhs, bound))
    end

    # A `@scan` block keeps its shape: seeds, then one `for` loop of steps. Its
    # slice reads are rewritten like every other cell read; its `=`/`~` targets
    # are the scan's carried arrays and step locals, or (`y[i][t] ~ …`) entries
    # of an observed slice.
    function rewrite_scan(block, bound=Set{Symbol}())
        Meta.isexpr(block, :block) || error(
            "@brm: a kernel `@plate` cell's `@scan` takes `@scan begin … end`")
        Expr(:block, map(stmt -> rewrite_scan_statement(stmt, bound), block.args)...)
    end
    function rewrite_scan_statement(stmt, bound)
        stmt isa LineNumberNode && return stmt
        if Meta.isexpr(stmt, :for) && Meta.isexpr(stmt.args[1], :(=), 2) &&
                stmt.args[1].args[1] isa Symbol
            loop = stmt.args[1]
            step, steps = loop.args
            return Expr(:for, Expr(:(=), step, rewrite(steps, bound)),
                rewrite_scan(stmt.args[2], push!(copy(bound), step)))
        elseif Meta.isexpr(stmt, :(=), 2)
            return Expr(:(=), rewrite(stmt.args[1], bound), rewrite(stmt.args[2], bound))
        elseif _brm_sampling_statement(stmt)
            return rewrite_draw(stmt, bound)
        end
        error(
            "@brm: a `@scan` block in a kernel `@plate` cell holds `=`/`~` seeds " *
            "and one `for t in …` loop of `=`/`~` steps; got `$(repr(stmt))`")
    end

    for stmt in stmts
        stmt isa LineNumberNode && (push!(rewritten, stmt); continue)
        if _is_prior_address_statement(stmt)
            # A formula declared in this lexical cell owns its prior addresses.
            # Preserve them for formula preparation after rewriting sliced reads.
            # The address names slots. Only its law or assigned value reads them.
            lhs = _brm_statement_lhs(stmt)
            push!(rewritten, Expr(stmt.head, (arg === lhs ? rewrite(arg, output_set) :
                rewrite(arg) for arg in stmt.args)...))
        elseif Meta.isexpr(stmt, :(=), 2)
            lhs, rhs = stmt.args
            if lhs isa Symbol
                bare_bindings[lhs] = rhs
                push!(rewritten, Expr(:(=), lhs, rewrite(rhs)))
            elseif _brm_plate_indexed(lhs, i) && lhs.args[1] isa Symbol
                push!(rewritten, Expr(:(=), lhs.args[1], rewrite(rhs)))
            else
                error(
                    "@brm: a kernel `@plate` assignment binds a bare cell local " *
                    "or `name[$i]`; got `$(repr(lhs))`")
            end
        elseif _brm_sampling_statement(stmt)
            push!(rewritten, rewrite_draw(stmt))
        elseif _is_brm_scan(stmt)
            push!(rewritten, Expr(:macrocall, stmt.args[1:end-1]..., rewrite_scan(stmt.args[end])))
        else
            error(
                "@brm: kernel `@plate` cells contain `=` assignments, `~` " *
                "statements and `@scan begin … end` blocks; got `$(repr(stmt))`")
        end
    end
    collision = findfirst(p -> haskey(bare_bindings, _brm_plate_param(p)), positionals)
    collision === nothing || error(
        "@brm: kernel `@plate` cell local `$(_brm_plate_param(positionals[collision]))` shadows a " *
        "sliced input of the same name")

    # A terminal `target[i] = expr` IS the cell's value: return `expr` directly,
    # exactly as a closure ending in `expr` does. Binding it to a cell local
    # first would make StanBlocks promote that local to a second, identical
    # posterior carrier and copy it into the collected result. An output that
    # later statements read stays a local and is returned by name. A cell with
    # no output ends in `nothing`: it has no collected result at all.
    if isempty(outputs)
        target = _brm_plate_effect_name(stmts, i)
        push!(rewritten, :nothing)
    else
        target = last(outputs)
        final = findlast(stmt -> !(stmt isa LineNumberNode), rewritten)
        if Meta.isexpr(stmts[final], :(=), 2) && _brm_plate_indexed(stmts[final].args[1], i) &&
           stmts[final].args[1].args[1] === target
            rewritten[final] = rewritten[final].args[2]
        else
            push!(rewritten, target)
        end
    end
    cell = _brm_plate_loop(authored)[3]
    authored_stmts = Meta.isexpr(cell, :block) ? cell.args : Any[cell]
    source = _brm_plate_source(i, range, authored_stmts, cell_groupings, groupings)
    # `statements` are the statements `rewritten` was lowered from, position by
    # position: what a reader of the cell quotes, and where it sees which of
    # `~` and `.~` the model wrote (`julia_cells.jl`).
    plate = (; index=i, anchor, first_axis,
        header, bindings=Tuple((; name, groupings[name]...) for name in cell_groupings),
        authored_reads=_brm_plate_authored_reads(cell, i, groupings),
        statements=Tuple(stmts), range, authored=Tuple(authored_stmts))
    block = Expr(:block, rewritten...)
    params = _brm_plate_formals(positionals, aliases, body, block)
    lambda = Expr(:->, Expr(:tuple, params...), _brm_plate_bind_inputs(block, params),
                  (; source, outputs=Tuple(outputs), plate))
    call = Expr(:call, :kernel, lambda, positionals...)
    Expr(:call, :~, target, call)
end

# `x => (; rows, target, zero)` for each `x[rows[i]]` and
# `indexin(x[rows[i]], target[i])` read in the authored cell statements.
function _brm_plate_authored_reads(body, i, groupings)
    reads = Dict{Symbol,NamedTuple}()
    function visit(ex)
        ex isa Expr || return
        indexed = _brm_plate_indexin_read(ex, i, groupings)
        if indexed !== nothing
            name, rows, target, zero = indexed
            reads[name] = (; rows, target, zero)
            return
        end
        read = _brm_plate_binding_read(ex, i, groupings)
        if read !== nothing
            name, rows = read
            haskey(reads, name) || (reads[name] = (; rows, target=nothing, zero=false))
            return
        end
        foreach(visit, ex.args)
    end
    visit(body)
    reads
end

# The cell as text: the model-scope bindings it reads, then the loop with one
# statement per line. A declaration keeps this text (`_brm_declaration_text`),
# so it is written as a declaration is; a reader gets `_brm_print_cell`.
function _brm_plate_source(i, range, stmts, cell_groupings, groupings)
    buffer = IOBuffer()
    io = IOContext(buffer, :brm_declaration => true)
    for name in cell_groupings
        println(io, _brm_plate_grouping_repr(name, groupings[name]))
    end
    _brm_print_plate(io, i, range, stmts)
    String(take!(buffer))
end
function _brm_print_plate(io::IO, i, range, stmts)
    print(io, "@plate for ", i, " in ")
    _brm_print_source(io, range)
    println(io)
    _brm_print_cell_statements(io, stmts, "    ")
    print(io, "end")
end
# One line per statement; a `@scan` block and its `for` loop nest one level.
function _brm_print_cell_statements(io::IO, stmts, indent)
    for stmt in stmts
        stmt isa LineNumberNode && continue
        print(io, indent)
        while _brm_is_doc(stmt)
            if get(io, :brm_documentation, true)
                _brm_print_doc(io, stmt.args[3])
                print(io, indent)
            end
            stmt = stmt.args[4]
        end
        if _is_brm_scan(stmt) || Meta.isexpr(stmt, :for)
            body = stmt.args[end]
            if _is_brm_scan(stmt)
                println(io, "@scan begin")
            else
                print(io, "for ", stmt.args[1].args[1], " in ")
                _brm_print_source(io, stmt.args[1].args[2])
                println(io)
            end
            _brm_print_cell_statements(io,
                Meta.isexpr(body, :block) ? body.args : Any[body], indent * "    ")
            print(io, indent, "end")
        else
            _brm_print_source(IOContext(io, :brm_indent => length(indent)), stmt)
        end
        println(io)
    end
end

# A function definition, such as a component's. A reader sees it one statement
# per line, each nested block one level deeper, without the places its line
# nodes and macro calls name. The text a declaration keeps is Julia's own print
# of it: a fitted state stores that text and compares it on replay.
function _brm_print_definition(io::IO, x::Expr)
    documentation = get(io, :brm_documentation, true)
    get(io, :brm_declaration, false) &&
        return Base.show_unquoted(io, _brm_display_source(x, documentation))
    _rk_print_code(io, documentation ? x : _brm_strip_docs(x), get(io, :brm_indent, 0))
end

# Formula source as written. Julia's own `Expr` printer renders a left-nested
# `(1 | p | g)` as `((1 | p) | g)`, `1e-3 * d` as `0.001d` and keywords as
# `ref = "b"`; this prints binary operators infix with the same precedence rule
# as `_brm_show_infix`, calls with `f(args; kw=value)`, and falls back to
# Julia's printer for any other syntax.
_brm_print_source(io::IO, x, outer::Int=0; left::Bool=false) = show(io, x)
_brm_print_source(io::IO, x::Symbol, outer::Int=0; left::Bool=false) = print(io, x)
# A negative literal is a prefix minus to the reader: `(-1) ^ k`.
_brm_print_source(io::IO, x::Real, outer::Int=0; left::Bool=false) =
    _brm_show_number(io, x, outer, left)
# A quoted literal prints as written (`:clamp`); `show` would print the
# `QuoteNode` itself, `:(:clamp)`.
_brm_print_source(io::IO, x::QuoteNode, outer::Int=0; left::Bool=false) = print(io, x)
_brm_print_source(io::IO, x::LineNumberNode, outer::Int=0; left::Bool=false) = nothing
function _brm_print_source(io::IO, x::Expr, outer::Int=0; left::Bool=false)
    # A cell latent through a bijection as written (`T::shares(total) .~ …`).
    x = _brm_cell_resugar(x)
    if _brm_is_doc(x)
        get(io, :brm_documentation, true) && _brm_print_doc(io, x.args[3])
        return _brm_print_source(io, x.args[4], outer; left)
    elseif _is_brm_plate(x)
        i, range, body = _brm_plate_loop(x)
        return _brm_print_plate(io, i, range, Meta.isexpr(body, :block) ? body.args : Any[body])
    end
    op = _brm_source_infix(x)
    if !isnothing(op)
        operands = x.head === :call ? x.args[2:end] : x.args
        precedence = Base.operator_precedence(op)
        parens = precedence < outer || (precedence == outer && !left)
        parens && print(io, "(")
        for (i, arg) in enumerate(operands)
            # A range is written `2:T`, as Julia prints it.
            i == 1 || print(io, op === :(:) ? ":" : " $op ")
            if op in (:~, Symbol(".~")) && _brm_source_bar(arg)
                # A statement side that is a bar keeps its parentheses (`_show_bare`).
                print(io, "(")
                _brm_print_source(io, arg)
                print(io, ")")
            else
                _brm_print_source(io, arg, precedence; left=i == 1)
            end
        end
        parens && print(io, ")")
    elseif Meta.isexpr(x, :call, 2) && x.args[1] in (:-, :+, :!)
        parens = _brm_prefix_parens(outer, left)
        parens && print(io, "(")
        print(io, x.args[1])
        _brm_print_source(io, x.args[2], typemax(Int))
        parens && print(io, ")")
    elseif Meta.isexpr(x, :call)
        _brm_print_source(io, x.args[1], typemax(Int))
        _brm_print_arguments(io, x.args[2:end], "(", ")")
    elseif _brm_is_broadcast_call(x)
        # An operator broadcast as a function reads `(-).(x)`, as Julia
        # prints it: `-.(x)` does not parse.
        callee = x.args[1]
        operator = callee isa Symbol && Base.isoperator(callee)
        operator && print(io, "(")
        _brm_print_source(io, callee, typemax(Int))
        operator && print(io, ")")
        _brm_print_arguments(io, x.args[2].args, ".(", ")")
    elseif Meta.isexpr(x, :ref)
        _brm_print_source(io, x.args[1], typemax(Int))
        _brm_print_arguments(io, x.args[2:end], "[", "]")
    elseif Meta.isexpr(x, :vect)
        _brm_print_arguments(io, x.args, "[", "]")
    elseif Meta.isexpr(x, :(=), 2)
        # Julia parses `sd(:, p) = 0.3` like a short function definition, its
        # value a one-statement block, so only a body of several statements or
        # a documented one prints as a definition; a one-statement value prints
        # as written, through the block branch below.
        if Meta.isexpr(first(x.args), :call) && Meta.isexpr(last(x.args), :block) &&
                !_brm_is_short_form_value(last(x.args))
            return _brm_print_definition(io, x)
        end
        # A named term inside a formula, `1 + (place = hsgp(x))` or
        # `(place = terms)[pos]`, keeps the parentheses Julia needs to read it
        # back (named_terms.jl); a statement prints bare.
        parens = outer > 0
        parens && print(io, "(")
        _brm_print_source(io, x.args[1])
        print(io, " = ")
        _brm_print_source(io, x.args[2])
        parens && print(io, ")")
    elseif Meta.isexpr(x, :block) && count(a -> !(a isa LineNumberNode), x.args) == 1
        # The value of a short-form `sd(:, p) = value` statement.
        _brm_print_source(io, only(filter(a -> !(a isa LineNumberNode), x.args)), outer; left)
    elseif _is_brm_plate(x)
        i, range, body = _brm_plate_loop(x)
        _brm_print_plate(io, i, range, Meta.isexpr(body, :block) ? body.args : Any[body])
    elseif Meta.isexpr(x, :function)
        _brm_print_definition(io, x)
    else
        Base.show_unquoted(io, _brm_display_source(x, get(io, :brm_documentation, true)))
    end
end
# The right-hand side of `lhs = value` as Julia parses a call on the left: a
# block of one undocumented statement, line numbers aside.
function _brm_is_short_form_value(body::Expr)
    statements = filter(a -> !(a isa LineNumberNode), body.args)
    length(statements) == 1 && !_brm_is_doc(only(statements))
end
function _brm_source_infix(x::Expr)
    x.head in (:||, :&&) && return x.head
    Meta.isexpr(x, :call) && length(x.args) >= 3 && x.args[1] isa Symbol &&
        !any(a -> Meta.isexpr(a, :parameters), x.args) &&
        _brm_is_infix_operator(x.args[1]) ? x.args[1] : nothing
end
_brm_source_bar(x) = false
_brm_source_bar(x::Expr) = (op = _brm_source_infix(x); !isnothing(op) && _brm_bar_side(op))
# `Base.isbinaryoperator` answers false for `.~`, which a vector parameter or an
# elementwise prior is written with (`phi[1:n] .~ Normal.(0, 1)`).
_brm_is_infix_operator(op::Symbol) = Base.isbinaryoperator(op) || op === Symbol(".~")
function _brm_print_arguments(io::IO, args, open, close)
    print(io, open)
    positional = filter(a -> !Meta.isexpr(a, :parameters), args)
    keywords = Any[kw for a in args if Meta.isexpr(a, :parameters) for kw in a.args]
    append!(keywords, filter(a -> Meta.isexpr(a, :kw), positional))
    filter!(a -> !Meta.isexpr(a, :kw), positional)
    for (i, arg) in enumerate(positional)
        i == 1 || print(io, ", ")
        _brm_print_source(io, arg)
    end
    for (i, kw) in enumerate(keywords)
        print(io, i == 1 ? (open == "(" || open == ".(" ? "; " : ", ") : ", ")
        if Meta.isexpr(kw, :kw, 2)
            print(io, kw.args[1], "=")
            _brm_print_source(io, kw.args[2])
        else
            _brm_print_source(io, kw)
        end
    end
    print(io, close)
end

function _joint_response_symbols(lhs::Expr)
    Meta.isexpr(lhs, :vect) || error(
        "@brm: a joint response must use vector syntax `[y1, y2]`")
    length(lhs.args) >= 2 || error(
        "@brm: a joint response needs at least two outcome columns; got " *
        "$(length(lhs.args))")
    all(x -> x isa Symbol, lhs.args) || error(
        "@brm: every entry of a joint response must be a bare data-column " *
        "name, got `$lhs`")
    names = Tuple(lhs.args)
    length(unique(names)) == length(names) || error(
        "@brm: joint response columns must be unique and ordered, got `$lhs`")
    names
end

function _parse_joint_response!(lhs::Expr, rhs; info, impute=false)
    names = _joint_response_symbols(lhs)
    hasproperty(info, :inventory) && union!(info.inventory.data, names)
    parselocals!(rhs; info, val=:nonlocal)

    key = _joint_response_operation_key(names)
    reserved = _joint_response_reserved_keys(names; impute)
    collision = findfirst(k -> haskey(info.alllocals, k), reserved)
    isnothing(collision) || error(
        "@brm: generated joint-response binding `$(reserved[collision])` " *
        "collides with another formula binding; rename that formula name or " *
        "one of the outcome columns")
    info.alllocals[key] = :local
    hasproperty(info, :jointkeys) && union!(info.jointkeys, reserved)

    columns = Expr(:tuple, map(names) do n
        qn = QuoteNode(n)
        :($NamedColumn($qn,
            hasproperty(__df__, $qn) ?
                $DataColumn(getproperty(__df__, $qn)) : $MissingColumn()))
    end...)
    joint = :($JointResponseColumn($columns, $impute))
    parsed_rhs = _x(rhs)
    declaration = :($key = $NamedColumn($(QuoteNode(key)),
        $ExprColumn(~, $joint, $parsed_rhs)))
    impute || return declaration
    # Completed columns are deterministic projections of ONE joint draw.
    # Retain the joint declaration on each reference for dependency ordering,
    # observed-only transform anchors, and frozen replay.
    aliases = map(enumerate(names)) do (i, n)
        haskey(info.alllocals, n) && info.alllocals[n] !== :nonlocal && error(
            "@brm: imputed joint column `$n` already has a model declaration")
        info.alllocals[n] = :local
        :($n = $NamedColumn($(QuoteNode(n)), $ExprColumn($assign,
            $NamedColumn($(QuoteNode(n)), $MissingColumn()),
            $ExprColumn($brm_joint_column, $key, $i, $(length(names)),
                        $(QuoteNode(Symbol(key, :_n)))))))
    end
    Expr(:block, declaration, aliases...)
end

function _parse_broadcast_lhs!(lhs::Expr, rhs; info, head::Symbol=:~)
    Meta.isexpr(lhs, :tuple) || error(
        "@brm: a broadcast LHS must use tuple syntax `(x, y)`")
    isempty(lhs.args) && error(
        "@brm: a broadcast LHS `(x, y, ...) ~ rhs` needs at least one name; " *
        "got `() ~ ...`. Write `x ~ rhs` or `(x, y) ~ rhs`.")
    for elem in lhs.args
        (Meta.isexpr(elem, :tuple) || Meta.isexpr(elem, :vect)) && error(
            "@brm: a broadcast LHS `(x, y, ...) ~ rhs` takes one sampling LHS " *
            "per slot; nested collections such as `$elem` are not supported. " *
            "Write one statement per target.")
        _is_effect_lhs(elem) && error(
            "@brm: a broadcast LHS `(x, y, ...) ~ rhs` takes sampling LHSs, " *
            "not prior addresses; got `$elem`. Write one " *
            "`effect(...)/sd(...)/cor(...) ~ ...` statement per target.")
    end
    Expr(:block, map(lhs.args) do elem
        parse!(Expr(:call, head, elem, deepcopy(rhs)); info)
    end...)
end

# Public prior-address heads. The user writes the PARAMETER as the head --
# `effect(mu, weight)`, `sd(:, p)`, `cor(:, p)` -- and every head normalises
# onto the ONE internal `effect(<role>, ...)` carrier built by
# `_prior_address`, so the introspection walkers and the SBBRMI resolver keep a
# single representation of an address.
#
# Keeping that carrier internal is also why `sd`/`cor` are NOT exported: the
# macro rewrites the head before `@x` ever evaluates it, so the user never
# needs them bound -- and exporting `cor` would collide with `Statistics.cor`
# for anyone doing `using BayesianRegressionModels, Statistics`.
const _PRIOR_HEADS = (:effect, :sd, :cor, :ranef, :ar, :simplex, :latent, :length_scale,
                      :mixing)

_is_effect_lhs(x) = any(h -> isxcall(x, h), _PRIOR_HEADS)

# `optional(<address>) ~ prior` (or `= value`) marks a prior that applies only
# where its address exists; `_brm_resolve_optional_priors` drops it before
# lowering when the model provably lacks the address. The marker wraps exactly
# one prior address and rides the `effect` carrier as `optional=true`.
_is_optional_prior_lhs(x) = isxcall(x, :optional)
function _optional_prior_address(x::Expr)
    length(x.args) == 2 && _is_effect_lhs(x.args[2]) || error(
        "@brm: `optional(...)` wraps exactly one prior address, as in " *
        "`optional(effect(mu, weight)) ~ Normal(0, 1)`; got `$x`.")
    x.args[2]
end

# A source statement is a PRIOR-address statement iff its left-hand side is a
# prior address, bare or wrapped in `optional(...)`: `address ~ prior`,
# `address .~ law` or the known value `address = value`. These are exactly the
# statements `parse!` lowers onto the `effect` carrier, so this test splits a
# builder's source (`priors_of(::BRMBuilder)`) the way `_is_effect_prior_op`
# splits a BRMI's operations.
_brm_statement_lhs(x) = _brm_is_doc(x) ? _brm_statement_lhs(x.args[4]) :
    isxcall(x, :~) || isxcall(x, :.~) ? x.args[2] :
    Meta.isexpr(x, :(=), 2) ? x.args[1] : nothing
# What a prior statement reads: its law, or the value it is set to.
_brm_prior_statement_value(x) = _brm_is_doc(x) ? _brm_prior_statement_value(x.args[4]) :
    Meta.isexpr(x, :(=), 2) ? x.args[2] : Expr(:tuple, x.args[3:end]...)
_is_prior_address_statement(x) =
    (lhs = _brm_statement_lhs(x); _is_optional_prior_lhs(lhs) || _is_effect_lhs(lhs))
# A bare `:` reaches the macro as an ordinary Symbol, so the address vector
# stays homogeneous and no separate Colon carrier is needed. `:` means "the
# default" -- the base layer that a more specific statement overrides.
const _EFFECT_COLON = Symbol(":")
_effect_address_symbol(x::Symbol) = x
_effect_address_symbol(x::QuoteNode) = x.value isa Symbol ? x.value : error(
    "@brm: prior addresses must be symbols, got $(repr(x.value))")
# Collections in a slot are deliberately reserved, not merely unparseable:
# decision `06lrbib` deferred them ("we might want to add it at some later
# point"), so refuse them by NAME rather than letting them fall through to the
# generic bare-symbol error. Adding them later is then purely additive.
_effect_address_symbol(x::Expr) =
    (Meta.isexpr(x, :tuple) || Meta.isexpr(x, :vect)) ? error(
        "@brm: a prior address slot names ONE target or `:`; collections such " *
        "as `$x` are not supported yet. Write one statement per target, or " *
        "use `:` for the default that more specific statements override.") :
    error("@brm: prior addresses must be bare symbols, got $(repr(x))")
_effect_address_symbol(x) = error(
    "@brm: prior addresses must be bare symbols, got $(repr(x))")

# ---- term-address slots -----------------------------------------------------
#
# A prior on a term's OWN parameter names the term the way the formula spells
# it: `sd(log_ka, s(age))`, `simplex(mu, mo1(dose))`, `latent(mu, me(x))`. That
# slot is a call, not a bare symbol, so it gets its own tokenizer and is
# canonicalised to `Symbol("s(age)")` -- the address vector stays homogeneous
# (plain Symbols, one QuoteNode per slot) and the backend matches the key
# against the terms it walks without re-parsing an `Expr`.
#
# Only the SYMBOL arguments are part of the key: `me(x, 0.5)` and `me(x)` name
# the same term, because the measurement SD is a constant OF the term, not part
# of its identity. Keyword arguments are likewise not part of the identity --
# `hsgp(x; k=20)` and `hsgp(x)` are the same term with different tuning. Their
# literal values (symbols, numbers, numeric tuples) still ride in the key after
# a `;`, as QUALIFIERS: the address reaches only terms whose keywords agree, so
# when one predictor carries several terms over the same axes,
# `hsgp(x; cov=:periodic)` picks one of them (decision 1fk9b29).
const _TERM_HEADS =
    (:s, :t2, :mo, :mo1, :me, :interval_censored, :gp, :hsgp, :ar, :dar, :rw, :cdar, :car, :gmrf)

_is_term_address(x) = Meta.isexpr(x, :call) && !isempty(x.args) &&
                      x.args[1] isa Symbol && x.args[1] in _TERM_HEADS

_term_address_literal(value::Union{Number,Bool}) = value
_term_address_literal(value::QuoteNode) =
    value.value isa Symbol ? value.value : nothing
_term_address_literal(value::Expr) =
    Meta.isexpr(value, :tuple) && all(v -> v isa Number, value.args) ?
        Tuple(value.args) : nothing
_term_address_literal(_value) = nothing

function _term_address_qualifiers(x::Expr)
    entries = Pair{Symbol,Any}[]
    for a in x.args[2:end]
        keywords = Meta.isexpr(a, :parameters) ? a.args :
                   Meta.isexpr(a, :kw) ? Any[a] : Any[]
        for kw in keywords
            Meta.isexpr(kw, :kw) && kw.args[1] isa Symbol || continue
            value = _term_address_literal(kw.args[2])
            isnothing(value) || push!(entries, kw.args[1] => value)
        end
    end
    sort!(entries; by=first)
    isempty(entries) ? "" : ";" * join(("$k=$(repr(v))" for (k, v) in entries), ",")
end

_is_record_field_address(a) =
    Meta.isexpr(a, :., 2) && a.args[1] isa Symbol &&
    a.args[2] isa QuoteNode && a.args[2].value isa Symbol

function _term_address_key(x::Expr)
    head = x.args[1]::Symbol
    names = Symbol[]
    for a in x.args[2:end]
        (Meta.isexpr(a, :parameters) || Meta.isexpr(a, :kw)) && continue
        a isa Number && continue
        if a isa Symbol
            push!(names, a)
        elseif a isa QuoteNode && a.value isa Symbol
            push!(names, a.value)
        elseif head === :gmrf && Meta.isexpr(a, :tuple, 2) && all(v -> v isa Symbol, a.args)
            push!(names, Symbol("(", join(a.args, ","), ")"))
        elseif _is_record_field_address(a)
            # A record component's `hsgp(entry.time)`, spelled as its formula
            # spells the term. Binding the component over records makes each
            # field read one data input before the body is parsed again
            # (`_brm_project_record`), so this spelling only has to parse here.
            push!(names, Symbol(a.args[1], ".", a.args[2].value))
        else
            error("@brm: `$head(...)` in a prior address takes plain column " *
                  "names; got $(repr(a)). Address the term the way the formula " *
                  "spells it, minus any numeric or keyword arguments.")
        end
    end
    isempty(names) && error(
        "@brm: `$x` names no data column, so it does not identify a term to " *
        "put a prior on.")
    Symbol(head, "(", join(names, ","), _term_address_qualifiers(x), ")")
end

# Split a term key into the term's identity key and its keyword qualifiers.
function _brm_split_term_key(key::Symbol)
    text = string(key)
    i = findfirst(';', text)
    isnothing(i) && return key, (;)
    parsed = Meta.parse(text)
    params = only(a for a in parsed.args if Meta.isexpr(a, :parameters))
    entries = [kw.args[1]::Symbol => _term_address_literal(kw.args[2])
               for kw in params.args]
    Symbol(text[1:prevind(text, i)], ")"), NamedTuple(entries)
end

# A canonicalised term key is the one address symbol that can contain `(`, so
# it needs no separate carrier to be told apart from a coefficient or group id.
_is_term_key(s::Symbol) = occursin('(', string(s)) && !_is_parentblock_key(s)

# ---- parent-block slots -----------------------------------------------------
#
# In a record component, `(1 | parentblock(:p) | entry.site)` puts the member's
# margin in the parent's `|p|` block, and `sd(base, parentblock(:p)) ~ ...`
# addresses that margin's SD the same way. The slot only has to parse here:
# binding the component over records resolves the statement against the parent's
# block (`_brm_parent_margins!`).
function _brm_parentblock_id(marker)
    length(marker.args) == 2 && marker.args[2] isa QuoteNode &&
        marker.args[2].value isa Symbol || throw(ArgumentError(
        "@brm: use parentblock(:id) to name the parent's correlation block"))
    marker.args[2].value
end
_parentblock_key(marker::Expr) = Symbol("parentblock(:", _brm_parentblock_id(marker), ")")
_is_parentblock_key(s::Symbol) = startswith(string(s), "parentblock(")

# ---- interaction-address slots ----------------------------------------------
#
# A prior on a whole interaction term names the term the way the formula
# spells it: `effect(mu, gen & mathz)`. That slot is a `&` call, not a bare
# symbol, so it gets its own tokenizer and is canonicalised to a sorted
# `&`-joined key -- the address vector stays homogeneous (plain Symbols, one
# QuoteNode per slot) and the backend matches the key against the `&` terms
# it walks without re-parsing an `Expr`.
#
# The operands are SORTED because the backends normalise emission order by
# operand type (a continuous × categorical interaction always emits the
# continuous operand first), which parse time cannot know. Sorting makes
# `a & b` and `b & a` the same key, so the address never depends on surface
# order. Only bare-symbol operands are accepted: a transformed operand such
# as `zscale(m) & g` is still addressable column by column through its
# emitted `int_…` labels (see `popcoefnames`).
_brm_interaction_key(a::Symbol, b::Symbol) =
    Symbol(join(sort!([a, b]), "&"))

_is_interaction_address(x) = Meta.isexpr(x, :call) && length(x.args) == 3 &&
                             x.args[1] === :&

function _interaction_address_key(x::Expr)
    _is_interaction_address(x) || error(
        "@brm: internal interaction-address error on `$x`")
    a, b = x.args[2], x.args[3]
    for operand in (a, b)
        operand isa Symbol || error(
            "@brm: an interaction prior address names two plain columns, " *
            "`effect(<linear_predictor|:>, <a & b>)`; got `$x`. Address a " *
            "transformed operand column by column through its emitted " *
            "`int_…` labels (`popcoefnames(brmi, lp)` lists them).")
    end
    _brm_interaction_key(a, b)
end

# A canonicalised interaction key is the one address symbol that can contain
# `&`: a bare `&` never survives Julia parsing as a Symbol (source `a&b` is
# always the call), so the marker is unambiguous.
_is_interaction_key(s::Symbol) = occursin('&', string(s))

# Split a canonicalised key back into its (sorted) operand pair.
_interaction_key_operands(s::Symbol) =
    Tuple(Symbol(p) for p in split(string(s), '&'))

_prior_slot(x) = isxcall(x, :parentblock) ? _parentblock_key(x) :
                 _is_term_address(x) ? _term_address_key(x) :
                 _is_interaction_address(x) ? _interaction_address_key(x) :
                 _effect_address_symbol(x)

# Public head -> internal class for the term-parameter heads whose target slot
# is ALWAYS a term. `sd` is absent because it is shared with the random-effect
# surface and is classified by whether its target slot holds a term key.
const _TERM_PRIOR_HEAD_CLASS =
    (; ar=:term_ar, simplex=:term_simplex, latent=:term_latent,
       length_scale=:term_length_scale, mixing=:term_mixing)

# One representative term per head, so a mis-slotted address gets told what a
# CORRECT `length_scale(...)` looks like rather than a `mo1(...)` example that
# its own head would refuse.
const _TERM_PRIOR_HEAD_EXAMPLE =
    (; ar="dar(time)", simplex="mo1(x)", latent="me(x)",
       length_scale="hsgp(x)", mixing="car(area)")

# Public head + slots -> the internal `effect(...)` address vector.
#
#     effect(<lp|:>, <coefficient|:>)   -> [lp, coefficient]
#     sd(<lp|:>, <ID>[, <coefficient>]) -> [:sd, ID, lp[, coefficient]]
#     cor(:, <ID>)                      -> [:cor, ID]
#     cor(<lp>, <group>)                -> [:cor, group, lp]
#     sd(<lp|:>, parentblock(:<ID>))    -> [:sd, key, lp], in a record component
#     sd(<lp|:>, <term>[, <block>])     -> [:term_sd, key, lp[, block]]
#     simplex(<lp|:>, <term>)           -> [:term_simplex, key, lp]
#     latent(<lp|:>, <term>)            -> [:term_latent, key, lp]
#     length_scale(<lp|:>, <term>[, component]) -> [:term_length_scale, key, lp[, component]]
#     ar(<lp|:>, <term>)                -> [:term_ar, key, lp]
#     mixing(<lp|:>, <term>)            -> [:term_mixing, key, lp]
#
# Every slot is one name, one term, or `:`. A trailing `sd` slot may be omitted
# and means `:`; that is a deterministic DEFAULT, not the predictor INFERENCE
# removed with the concise one-slot form -- nothing is searched here and
# nothing can fail to resolve.
#
# `sd` is deliberately ONE head across both surfaces: the marginal scale of a
# random-effect block and the smoothing scale of `s(x)` are both standard
# deviations, and the target slot says which is meant. A group id is a bare
# symbol, a term is a call, so the two can never be confused.
function _prior_address(head::Symbol, args::Vector{Symbol})
    spelling = "$head($(join(args, ", ")))"
    parent_slots = findall(_is_parentblock_key, args)
    if !isempty(parent_slots) && (head === :cor || head === :ranef)
        error("@brm: `$spelling`: the parent's block owns its one " *
              "$(head === :cor ? "correlation" : "random-effect law"), which every " *
              "member shares; write `$head(:, <ID>)` in the parent.")
    elseif !isempty(parent_slots) && (head !== :sd || parent_slots != [2])
        error("@brm: `parentblock(:id)` in a prior address names the block of a " *
              "member's own margin, as in `sd(<linear_predictor|:>, " *
              "parentblock(:id)) ~ ...`; got `$spelling`.")
    end
    term_slots = findall(_is_term_key, args)
    if !isempty(term_slots) && (head === :effect || head === :cor)
        error("@brm: `$head` addresses a coefficient or a grouping factor, not " *
              "a term's own parameters; got `$spelling`. Use `sd`, `ar`, " *
              "`simplex`, `latent`, `length_scale` or `mixing` with the term in " *
              "the target slot.")
    elseif !isempty(term_slots) && term_slots != [2]
        error("@brm: a term belongs in the TARGET slot — " *
              "`$head(<linear_predictor|:>, <term>)`; got `$spelling`.")
    end

    # An interaction key addresses population columns, so only `effect` takes
    # one, and only in the coefficient slot.
    interaction_slots = findall(_is_interaction_key, args)
    if !isempty(interaction_slots) && head !== :effect
        error("@brm: `$head` addresses a covariance or a term's own " *
              "parameters, not population interaction columns; got " *
              "`$spelling`. Address the interaction through `effect`, as in " *
              "`effect(<linear_predictor|:>, a & b)`.")
    elseif !isempty(interaction_slots) && interaction_slots != [2]
        error("@brm: an interaction belongs in the COEFFICIENT slot — " *
              "`effect(<linear_predictor|:>, <a & b>)`; got `$spelling`.")
    end

    if haskey(_TERM_PRIOR_HEAD_CLASS, head)
        (length(args) == 2 || (head === :length_scale && length(args) == 3)) || error(
            "@brm: `$head` takes `$head(<linear_predictor|:>, <term>)`" *
            (head === :length_scale ? " with an optional component slot" : "") * "; " *
            "got `$spelling`.")
        _is_term_key(args[2]) || error(
            "@brm: `$head` addresses a term's own parameter, so its target slot " *
            "must be a term as the formula spells it — `$head($(args[1]), " *
            "$(_TERM_PRIOR_HEAD_EXAMPLE[head]))`, not `$spelling`.")
        return Symbol[_TERM_PRIOR_HEAD_CLASS[head], args[2], args[1], args[3:end]...]
    end

    if head === :effect
        length(args) == 2 || error(
            "@brm: `effect` takes exactly two slots — " *
            "`effect(<linear_predictor|:>, <coefficient|:>)`; got `$spelling`. " *
            "The concise predictor-inferring form was removed: name the linear " *
            "predictor explicitly, or write `:` for the default.")
        return copy(args)
    elseif head === :sd && length(args) >= 2 && _is_term_key(args[2])
        length(args) in (2, 3) || error(
            "@brm: `sd` on a term takes `sd(<linear_predictor|:>, <term>)` or " *
            "`sd(<linear_predictor|:>, <term>, <block>)`; got `$spelling`.")
        return length(args) == 3 ?
            Symbol[:term_sd, args[2], args[1], args[3]] :
            Symbol[:term_sd, args[2], args[1]]
    elseif head === :sd
        length(args) in (2, 3) || error(
            "@brm: `sd` takes `sd(<linear_predictor|:>, <ID>)` or " *
            "`sd(<linear_predictor|:>, <ID>, <coefficient>)`; got `$spelling`.")
        # Build the full internal 4-slot form, then strip trailing `:` so the
        # common block-wide and per-predictor spellings normalise onto the
        # address shapes the walkers and backend already understand.
        full = Symbol[:sd, args[2], args[1], length(args) == 3 ? args[3] : _EFFECT_COLON]
        while length(full) > 2 && last(full) === _EFFECT_COLON
            pop!(full)
        end
        return full
    elseif head === :ranef
        # The standardized law of a block's effects: `ranef(:, p) ~ TDist(nu)`.
        # Same slot grammar as `sd`, so a per-coefficient law can later reuse
        # the margin addresses; the backend currently accepts block-wide only.
        length(args) in (2, 3) || error(
            "@brm: `ranef` takes `ranef(<linear_predictor|:>, <ID>)` or " *
            "`ranef(<linear_predictor|:>, <ID>, <coefficient>)`; got `$spelling`.")
        full = Symbol[:ranef, args[2], args[1], length(args) == 3 ? args[3] : _EFFECT_COLON]
        while length(full) > 2 && last(full) === _EFFECT_COLON
            pop!(full)
        end
        return full
    elseif head === :cor
        # `cor(:, ID)`, or `cor(lp, g)` for the correlated block of one
        # predictor grouped by a column `g` without an `|ID|`. Whether the
        # target is an ID is known only once the formula is bound, so the
        # backend refuses a predictor on a shared `|ID|` block.
        length(args) == 2 || error(
            "@brm: `cor` takes exactly `cor(<linear_predictor|:>, <ID|group>)`; " *
            "got `$spelling`.")
        return args[1] === _EFFECT_COLON ? Symbol[:cor, args[2]] :
            Symbol[:cor, args[2], args[1]]
    end
    error("@brm: unknown prior-address head `$head`; valid heads are " *
          join(("`$h`" for h in _PRIOR_HEADS), ", ") * ".")
end

# ---- known-value statements -------------------------------------------------
#
# `sd(<lp|:>, <ID>[, <coefficient>]) = value` and `cor(:, <ID>) = R` hold a
# shared random-effect block's marginal scale or correlation matrix at a KNOWN
# value instead of sampling it (nlmixr2's `fix()` on an omega). A term's own
# parameter address, `length_scale(<lp|:>, hsgp(x)) = value`,
# `sd(<lp|:>, hsgp(x)) = value`, `ar(<lp|:>, dar(t)) = value`, …, holds that
# parameter at a known value the same way. `=` keeps BRM's split: `~` declares
# something stochastic, `=` a known model value. The address grammar is
# exactly the `~` one.
#
# A known value lowers onto the same `effect(...)` carrier and the same
# generated key as its `~` twin, with the value wrapped in the `_brm_known`
# marker. So it is a prior-address statement everywhere downstream
# (`priors_of`/`structure_of`, `ranef_effect_priors`), a `~` statement on the
# same address is a duplicate, and `merge(structure, priors)` swaps an estimated
# scale for a known one by address.
"""
    _brm_known(value)

Internal marker for a known-value prior-address statement,
`sd(lp, ID) = value`, `cor(:, ID) = R` or a term's own
`length_scale(lp, hsgp(x)) = value`. Never called.
"""
function _brm_known end

const _KNOWN_VALUE_HEADS = (:sd, :cor, :length_scale, :ar, :mixing)

# `name[1:n] .~ Family.(args...; kwargs...)` declares a vector parameter: `n`
# elements, each drawn from `Family(args...; kwargs...)`, which is what Julia's
# broadcasting means and what RKPPL's declared arrays spell (decision
# `19ssmud`). A data-vector argument applies elementwise. The statement lowers
# to `name ~ _brm_vector_prior(n, Family(args...; kwargs...))`, so it is an
# ordinary parameter declaration everywhere downstream and prints back as
# written.
"""
    _brm_vector_prior(n, law)

Internal marker for a declared vector parameter, `name[1:n] .~ law`: `n`
elements, each with the scalar prior `law`. Never called.
"""
function _brm_vector_prior end

# A declared matrix (snag `hidden-markov-ob-6b35403a`) extends the same
# spelling to two axes, as RKPPL declares arrays (rkppl-use §3):
#
#   W[1:m, 1:n] .~ Family.(args...)           -> W ~ _brm_matrix_prior(m, n, Family(args...))
#   eachrow(G[1:m, 1:n]) .~ Dirichlet(n, a)   -> G ~ _brm_matrix_rows_prior(m, n, Dirichlet(n, a))
#   eachcol(G[1:m, 1:n]) .~ Dirichlet(m, a)   -> G ~ _brm_matrix_cols_prior(m, n, Dirichlet(m, a))
#
# Each element of `W` is drawn from the scalar law; each row (column) of `G`
# from the vector law, which Julia's `eachrow` (`eachcol`) broadcast means.
"""
    _brm_matrix_prior(m, n, law)

Internal marker for a declared matrix parameter, `name[1:m, 1:n] .~ law`:
`m × n` elements, each with the scalar prior `law`. Never called.
"""
function _brm_matrix_prior end
"""
    _brm_matrix_rows_prior(m, n, law)

Internal marker for a declared matrix whose rows are drawn from a vector law,
`eachrow(name[1:m, 1:n]) .~ law`. Never called.
"""
function _brm_matrix_rows_prior end
"""
    _brm_matrix_cols_prior(m, n, law)

Internal marker for a declared matrix whose columns are drawn from a vector
law, `eachcol(name[1:m, 1:n]) .~ law`. Never called.
"""
function _brm_matrix_cols_prior end
const _BRMMatrixMarker = Union{typeof(_brm_matrix_prior),
    typeof(_brm_matrix_rows_prior), typeof(_brm_matrix_cols_prior)}

# The extent `n` of a declared axis written `1:n`.
function _brm_declared_extent(range, spelled)
    isxcall(range, :(:)) && length(range.args) == 3 && range.args[2] == 1 || error(
        "@brm: `$spelled`: a declared index range must be `1:n`, with `n` an " *
        "integer, a scalar data field or an expression over data")
    range.args[3]
end

function _brm_matrix_declaration(x::Expr)
    lhs = x.args[2]
    spelled = sprint(Base.show_unquoted, x)
    sliced = isxcall(lhs, :eachrow) || isxcall(lhs, :eachcol)
    array = sliced ? (length(lhs.args) == 2 ? lhs.args[2] : nothing) : lhs
    Meta.isexpr(array, :ref, 3) && array.args[1] isa Symbol || error(
        "@brm: `$spelled`: a matrix parameter is declared `name[1:m, 1:n] .~ " *
        "Family.(args...)`, or with a vector law per row or column, " *
        "`eachrow(name[1:m, 1:n]) .~ Dirichlet(n, a)`")
    m, n = (_brm_declared_extent(range, spelled) for range in array.args[2:3])
    if sliced
        law = x.args[3]
        Meta.isexpr(law, :call) && !_brm_is_broadcast_call(law) || error(
            "@brm: `$spelled`: each $(lhs.args[1] === :eachrow ? "row" : "column") " *
            "is drawn from one vector law, such as `Dirichlet(n, 1)`; write it undotted")
        marker = lhs.args[1] === :eachrow ? _brm_matrix_rows_prior : _brm_matrix_cols_prior
        return Expr(:call, :~, array.args[1], Expr(:call, marker, m, n, law))
    end
    Expr(:call, :~, array.args[1],
        Expr(:call, _brm_matrix_prior, m, n, _brm_declared_element_law(x)))
end

function _brm_vector_declaration(x::Expr)
    lhs = x.args[2]
    spelled = sprint(Base.show_unquoted, x)
    (Meta.isexpr(lhs, :ref, 3) || isxcall(lhs, :eachrow) || isxcall(lhs, :eachcol)) &&
        return _brm_matrix_declaration(x)
    Meta.isexpr(lhs, :ref, 2) && lhs.args[1] isa Symbol || error(
        "@brm: `$spelled`: a vector parameter is declared " *
        "`name[1:n] .~ Family.(args...)`")
    range = lhs.args[2]
    isxcall(range, :(:)) && length(range.args) == 3 && range.args[2] == 1 || error(
        "@brm: `$spelled`: the declared index range must be `1:n`, with `n` an " *
        "integer, a scalar data field or an expression over data")
    Expr(:call, :~, lhs.args[1],
         Expr(:call, _brm_vector_prior, range.args[3], _brm_declared_element_law(x)))
end
# The element law of a declared vector or matrix, as written: `Normal.(log.(m),
# s)` is Julia's broadcast, lowered like any value, so each dotted call applies
# per entry and each undotted one is the call Julia makes of it.
function _brm_declared_element_law(x::Expr)
    law = x.args[3]
    Meta.isexpr(law, :call) || _brm_is_broadcast_call(law) || error(
        "@brm: `$(sprint(Base.show_unquoted, x))`: the right-hand side must be a " *
        "scalar distribution, such as `Normal.(0.0, 1.0)`")
    law
end
function _brm_element_law(x::Expr)
    law = _brm_undot(x.args[3])
    Meta.isexpr(law, :call) || error(
        "@brm: `$(sprint(Base.show_unquoted, x))`: the right-hand side must be a " *
        "scalar distribution, such as `Normal.(0.0, 1.0)`")
    law
end

# `effect(lp, block) .~ Family.(args...; kwargs...)` gives each coefficient of
# the addressed block, in coefficient-label order, `Family(args...; kwargs...)`
# with an array-valued argument read at that coefficient's position (decision
# `1xaf4fx`): the same broadcast reading as a declared vector, on an address.
"""
    _brm_elementwise(law)

Internal marker for an elementwise coefficient prior, `effect(lp, block) .~
law`: each coefficient the address reaches gets `law` with its array-valued
arguments read at the coefficient's position. Never called.
"""
function _brm_elementwise end

# A concise `y ~ CategoricalLogit(@brm(formula))` over population terms is one
# predictor with a column per non-reference class of `y`: `eta ~ formula` with
# coefficients `beta[1:P, 1:K-1]`, read row by row as
# `y ~ CategoricalLogit(_brm_class_logits(eta))`. The class count K is the
# response's level count when the backend binds the data, so one declaration
# serves every K. It prints as RKPPL spells it, `CategoricalLogit(eachrow(eta))`.
"""
    _brm_class_logits(eta)

Internal marker for a class-block predictor: `eta` holds one linear predictor
column per non-reference class of the `CategoricalLogit` response that reads
it. Never called.
"""
function _brm_class_logits end

function _brm_elementwise_law(x::Expr)
    address = _is_optional_prior_lhs(x.args[2]) ? x.args[2].args[2] : x.args[2]
    address.args[1] === :effect || error(
        "@brm: `$(sprint(Base.show_unquoted, x))`: an elementwise `.~` prior " *
        "addresses population coefficients, `effect(lp, block) .~ Family.(...)`; " *
        "write `~` for a `$(address.args[1])(...)` prior")
    Expr(:call, _brm_elementwise, _brm_element_law(x))
end
# The plain operator a dotted operator broadcasts (`.*` -> `*`), or `nothing`
# for any other call head.
_brm_plain_operator(head) = nothing
function _brm_plain_operator(head::Symbol)
    op = string(head)
    length(op) > 1 && startswith(op, ".") || return nothing
    plain = Symbol(op[2:end])
    Base.isoperator(plain) ? plain : nothing
end
# The element law of a broadcast prior: `f.(args...)` is the call `f(args...)`
# and a dotted operator `.*` is `*`, at every depth.
_brm_undot(x) = x
function _brm_undot(x::Expr)
    args = map(_brm_undot, x.args)
    Meta.isexpr(x, :., 2) && Meta.isexpr(x.args[2], :tuple) &&
        return Expr(:call, args[1], args[2].args...)
    Meta.isexpr(x, :call) && (args[1] = something(_brm_plain_operator(args[1]), args[1]))
    Expr(x.head, args...)
end

# The RHS of `f(args...) = value` reaches the macro as a short-form function
# body: `Expr(:block, LineNumberNode, value)`.
function _brm_known_value_expr(rhs, lhs)
    Meta.isexpr(rhs, :block) || return rhs
    values = [a for a in rhs.args if !(a isa LineNumberNode)]
    length(values) == 1 || error(
        "@brm: `$lhs = ...` takes exactly one known value; got " *
        "$(length(values)) expressions")
    only(values)
end

# The operation key of a prior statement with internal `effect(...)` address
# `address`: a generated LOCAL NAME. A term key carries `(`/`)`/`,`, which are
# legal inside a `Symbol` but not in emitted Julia source, so those three
# characters are folded out. An interaction key's `&` is folded the same way,
# to the `_x_` the emitted `int_a_x_b` columns already use. Nothing else is
# touched -- `:` already rode through this key before term addresses existed,
# and rewriting it would move the generated name of every ALREADY-configured
# model.
_brm_prior_statement_key(address) =
    Symbol("__effect__", replace(join(string.(address), "__"),
                                 "(" => "_", ")" => "", "," => "_",
                                 "&" => "_x_"))

function _parse_effect!(lhs::Expr, rhs; info, known::Bool=false, optional::Bool=false)
    head = lhs.args[1]::Symbol
    hyper = _brm_hyper_prior_address(lhs)
    if hyper !== nothing
        (known || optional) && error("@brm: write `$lhs ~ law` for a hyper-predictor prior")
        return _parse_hyper!(lhs, rhs; info, address=hyper)
    end
    args = map(_prior_slot, lhs.args[2:end])
    if known
        head === :latent && error(
            "@brm: `$lhs = ...`: a `latent(...)` address names the covariate " *
            "values a measurement-error term infers from its observations, so " *
            "a known value would leave nothing to infer; write the covariate " *
            "itself in the formula instead of the term.")
        head === :simplex && error(
            "@brm: `$lhs = ...`: a monotonic term with known shares is a " *
            "population coefficient on a fixed scoring of its levels; compute " *
            "that scoring as data and write it in the formula as a population " *
            "covariate instead of the term.")
        head in _KNOWN_VALUE_HEADS || error(
            "@brm: only random-effect `sd(...)` / `cor(...)` addresses and a " *
            "term's own `sd`, `length_scale`, `ar` and `mixing` addresses " *
            "take a known value with `=`; got `$lhs = ...`. Use `~` " *
            "for a prior" *
            (head === :effect ? ", or `offset(...)` for a known population term." : "."))
        rhs = Expr(:call, _brm_known, _brm_known_value_expr(rhs, lhs))
    end
    address = _prior_address(head, args)
    # The ADDRESS itself is untouched, so diagnostics stay spelled the way
    # the user wrote them.
    key = _brm_prior_statement_key(address)
    haskey(info.alllocals, key) && error(
        "@brm: duplicate `$head($(join(args, ", ")))` prior statement")
    info.alllocals[key] = :local
    parselocals!(rhs; info, val=:nonlocal)
    quoted_lhs = optional ?
        Expr(:call, :effect, Expr(:parameters, Expr(:kw, :optional, true)),
             map(QuoteNode, address)...) :
        Expr(:call, :effect, map(QuoteNode, address)...)
    value = _brm_plumbing_call(Symbol("@x"), Expr(:call, :~, quoted_lhs, rhs))
    _brm_plumbing_call(Symbol("@n"), Expr(:(=), key, value))
end

# ---- hyper-predictor statements ---------------------------------------------
#
# `log(length_scale(hsgp(x))) ~ 1 + (1 | g)` defines a distributional linear
# predictor for a GP/HSGP hyperparameter. The `log` wrap is what tells it
# apart from a prior statement (whose RHS is a distribution) and from a
# linked predictor (whose wrap holds a bare name, not a hyper address).
# Only `log` is supported.
#
# The macro only normalises the address syntax here, reusing the prior
# machinery, so the operation keeps a `log(effect(...))` LHS the backend
# matches without re-parsing (same principle as term keys). Every semantic
# refusal (unmatched term, smooths, ungrouped ranef, unsupported term kind,
# distribution RHS, non-term-hyper address) fires at SBBRMI construction,
# where the term context exists and function-wrapped builders stay testable.
function _is_hyper_lhs(x)
    isxcall(x, :log) || return false
    length(x.args) == 2 || return false
    inner = x.args[2]
    Meta.isexpr(inner, :call) || return false
    length(inner.args) >= 2 || return false
    head = inner.args[1]
    head isa Symbol || return false
    head === :length_scale || head === :sd || return false
    length(inner.args) in (2, 3)
end

function _brm_hyper_address(lhs)
    inner = lhs.args[2]
    head = inner.args[1]::Symbol
    slots = map(_prior_slot, inner.args[2:end])
    # A one-slot address names just the term (`length_scale(hsgp(x))`); expand
    # to the default-`:` two-slot form so it normalises exactly like its
    # prior-statement twin.
    length(slots) == 1 && (slots = [_EFFECT_COLON, first(slots)])
    _prior_address(head, slots)
end
_brm_hyper_statement_key(address) = Symbol("__hyper__", replace(join(string.(address), "__"),
                                      "(" => "_", ")" => "", "," => "_"))
# A nested prior names the same hyper-predictor as its log-linked formula.
# The two extra slots identify a population coefficient or a group SD. Keep
# the address inside log(effect(...)) so it never matches an ordinary prior.
function _brm_hyper_prior_address(lhs)
    first(lhs.args) in (:effect, :sd) && length(lhs.args) == 3 || return nothing
    head, inner, target = lhs.args
    linked = Expr(:call, :log, inner)
    _is_hyper_lhs(linked) && _is_term_address(last(inner.args)) || return nothing
    target isa Symbol && target !== _EFFECT_COLON || error(
        "@brm: `$lhs` needs the name of one slope column or grouping")
    [_brm_hyper_address(linked)..., head, target]
end

function _parse_hyper!(lhs, rhs; info, address=_brm_hyper_address(lhs))
    inner = lhs.args[2]
    head = inner.args[1]::Symbol
    key = _brm_hyper_statement_key(address)
    haskey(info.alllocals, key) && error(
        "@brm: duplicate `$head($(join(string.(inner.args[2:end]), ", ")))` " *
        "hyper-predictor statement")
    info.alllocals[key] = :local
    rhs = rewrite_ranef_ids(rhs)
    parselocals!(rhs; info, val=:nonlocal)
    quoted_lhs = Expr(:call, :log, Expr(:call, :effect, map(QuoteNode, address)...))
    value = _brm_plumbing_call(Symbol("@x"), Expr(:call, :~, quoted_lhs, rhs))
    _brm_plumbing_call(Symbol("@n"), Expr(:(=), key, value))
end
rewrite_ranef_ids(x) = x
rewrite_ranef_ids(x::Expr) = if isxcall(x, :|) && length(x.args) == 3 &&
                                isxcall(x.args[2], :|) && length(x.args[2].args) == 3
    _quote_ranef_id(x.args[2].args[3], x)
else
    Expr(x.head, rewrite_ranef_ids.(x.args)...)
end
# Dispatches the brms ranef-ID rewrite on the type of the candidate ID.
# Symbol → wrap as QuoteNode and rebuild the three-arg `|`. Anything else
# (already a QuoteNode, an Expr, …) → fall through to the generic recursion.
_quote_ranef_id(id_sym::Symbol, x::Expr) = begin
    inner = x.args[2]
    lhs = rewrite_ranef_ids(inner.args[2])
    g = rewrite_ranef_ids(x.args[3])
    Expr(:call, :|, lhs, QuoteNode(id_sym), g)
end
_quote_ranef_id(_, x::Expr) = Expr(x.head, rewrite_ranef_ids.(x.args)...)

_is_nested_brm(x) = Meta.isexpr(x, :macrocall) &&
                    !isempty(x.args) && x.args[1] === Symbol("@brm")
_contains_nested_brm_syntax(x) = false
_contains_nested_brm_syntax(x::Expr) =
    _is_nested_brm(x) || any(_contains_nested_brm_syntax, x.args)
function _nested_brm_payload(x::Expr)
    _is_nested_brm(x) || error("@brm: expected a nested `@brm(expr)` marker")
    length(x.args) == 3 || error(
        "@brm: nested `@brm` accepts exactly one parenthesized predictor " *
        "expression, got $(max(length(x.args) - 2, 0)) payloads")
    payload = x.args[3]
    if payload isa Expr &&
       (payload.head == :block || payload.head == :(=) || isxcall(payload, :~))
        error("@brm: nested `@brm(...)` marks one predictor expression; " *
              "blocks, assignments, and `~` statements belong in the outer model")
    end
    _contains_nested_brm_syntax(payload) && error(
        "@brm: a nested predictor formula cannot contain another nested `@brm`")
    payload
end

parselocals!(x; kwargs...) = x
function parselocals!(x::Symbol; info, val)
    # A bare `:` is Julia's `Colon()`: the whole dimension in `state[:, 1]` and
    # the callee of a range `1:n`, never a model column. `end` and `begin` are the
    # indexes of the array that they stand in.
    x in (:(:), :end, :begin) && return x
    hasproperty(info, :jointkeys) && x in info.jointkeys && error(
        "@brm: formula name `$x` collides with a generated joint-response " *
        "binding; rename that formula name or one of the outcome columns")
    hasproperty(info, :inventory) && push!(
        val === :nonlocal ? info.inventory.reads :
        val === :maybelocal ? info.inventory.responses : info.inventory.assigned, x)
    get!(info.alllocals, x, val)
end
parselocals!(x::Expr; info, val) = _brm_parselocals!(x, info, val)
_brm_parselocals!(x::Expr, info, val) = if Meta.isexpr(x, :->)
    # Shield a `do`-block lambda (see `_x`): its params are bound inside the
    # block and its body is verbatim SLIC — registering those symbols as data
    # columns would be wrong. Genuine outer params are registered by their own
    # `~`/`=` lines.
    #
    # But a FREE reference in the cell body to a shared model-data vector (e.g. a
    # generation-interval PMF) IS a capture. Collect the candidate names; `_brm`
    # keeps only those that are real df columns AND are not formula names, then
    # registers them as shared data so the emitted plate cell resolves them the
    # way a `plate` captures a `@slic` data kwarg. Cell params/locals and typos
    # that are not columns fall away in `_brm`.
    hasproperty(info, :captures) && union!(info.captures, setdiff(
        _brm_cell_value_refs!(Set{Symbol}(), x.args[2]),
        _brm_scan_bound_names!(Set{Symbol}(), x.args[2])))
    hasproperty(info, :inventory) && _brm_cell_bound_names!(info.inventory.cell_bound, x)
    x
elseif _brm_is_comprehension(x)
    # Its iteration names are its own, never formula names or data columns.
    foreach(read -> parselocals!(read; info, val), _brm_comprehension_reads(x))
    x
elseif _is_nested_brm(x)
    parselocals!(_nested_brm_payload(x); info, val)
elseif _brm_is_broadcast_call(x)
    parselocals!.(x.args[2].args; info, val)
elseif Meta.isexpr(x, (:call, :kw))
    parselocals!.(x.args[2:end]; info, val)
else
    parselocals!.(x.args; info, val)
end
_n(x::Expr) = begin 
    @assert x.head == :(=)
    lhs, rhs = x.args
    alhs = xassignable(lhs)
    nlhs = xname(alhs)
    :($alhs = $NamedColumn($nlhs, $rhs))
end
xassignable(x::Symbol) = x
xassignable(x::Expr) = if Meta.isexpr(x, (:tuple, :vect))
    Expr(x.head, xassignable.(x.args)...)
elseif x.head == :call
    if length(x.args) == 2
        xassignable(x.args[2])
    elseif length(x.args) == 3 && Meta.isexpr(x.args[2], :parameters)
        # A wrapper with keywords binds its one positional column
        # (`mi(x; _brm_shares_… = …)`, cell_total_coordinates.jl).
        xassignable(x.args[3])
    else
        @warn "Don't know how to handle xassignable($x)!"
        Symbol(x)
    end
elseif x.head == :(::)
    error("@brm: a typed left-hand side `$x` is not @brm syntax. Declare a " *
          "vector parameter as `$(x.args[1])[1:n] .~ Family.(args...)`, or a " *
          "joint normal one as `$(x.args[1]) ~ MvNormal(...)`")
else
    error("Don't know how to handle xassignable($x)!")
end
xname(x::Symbol) = Meta.quot(x)
xname(x::Expr) = if Meta.isexpr(x, (:tuple, :vect))
    Expr(x.head, xname.(x.args)...)
else
    @warn "Don't know how to handle xassignable($x)!"
    Symbol(x)
    # dump(x)
    # error("Don't know how to handle xname($x)!")
end
# The inline kernel body remains ordinary source. Retain its lexical module
# alongside it so a native emitter resolves the same authored callables that
# the Stan emitter resolves, including definitions outside Main.
struct _BRMInlineBody
    expression::Expr
    scope::Module
    # The authored `@plate for` cell this lambda was rewritten from, rendered
    # with the model-scope `groups` bindings it reads, or the closure cell whose
    # dotted laws it lowers (`_brm_closure_cell`, no `plate`), or `nothing`.
    # `show` and source listings read it; every backend lowers `expression`.
    source::Union{String,Nothing}
    # The cell's indexed outputs (`name[i] = …`) in authored order. The lambda
    # binds each as a cell value, exactly like a bare local, and returns the
    # last; RKBRMI collects every one of them as a graph value of its name.
    outputs::Tuple{Vararg{Symbol}}
    # Plate facts captured before printing can turn a callable into a listing.
    plate::Union{Nothing,NamedTuple}
    # Whether an undotted call of the cell means what Julia makes of it: a
    # `@plate for` cell, also one whose statements were pruned and which lost
    # its `plate`. The deprecated `kernel(...) do` reads such a call per entry.
    follows_julia::Bool
    # `expression` with each whole-array call of an operator or math function
    # (`exp(M)`, `M ^ 2`) headed by its `_BRMJuliaCall`, once a backend's build
    # has read the cell (`julia_cells.jl`); `nothing` where it has no such call.
    # SBBRMI and the descriptions read it (`_brm_julia_body`).
    julia::Union{Nothing,Expr}
end
_BRMInlineBody(expression::Expr, scope::Module, source, outputs, plate) =
    _BRMInlineBody(expression, scope, source, outputs, plate, plate !== nothing, nothing)
# `_brm_plate_kernel` hands the rendered cell and its indexed outputs to `_x` as
# a third `->` argument, which `parselocals!` never reads; split it off here so
# emitters only ever see the two-argument lambda.
function _BRMInlineBody(expression::Expr, scope::Module)
    expression.args[2] isa Expr && _brm_warn_legacy_ode(expression.args[2], scope)
    Meta.isexpr(expression, :->, 3) ?
        _BRMInlineBody(Expr(:->, expression.args[1], expression.args[2]), scope,
                       expression.args[3].source, expression.args[3].outputs, expression.args[3].plate) :
        _BRMInlineBody(expression, scope, nothing, (), nothing)
end
_brm_inline_expr(x) = x
_brm_inline_expr(x::_BRMInlineBody) = x.expression
_brm_inline_scope(x) = Main
_brm_inline_scope(x::_BRMInlineBody) = x.scope
# The body with its whole-array calls marked, for a reader that would otherwise
# take an undotted `exp(M)` for the function of each entry.
_brm_julia_body(x) = x
_brm_julia_body(x::_BRMInlineBody) = isnothing(x.julia) ? x :
    _BRMInlineBody(x.julia, x.scope, x.source, x.outputs, x.plate, x.follows_julia, nothing)
_brm_inline_outputs(x) = ()
_brm_inline_outputs(x::_BRMInlineBody) = x.outputs
# A fitted state stores and compares the text of a closure cell with the place of
# every macro call in it. A reader sees the cell without places.
function Base.show(io::IO, x::_BRMInlineBody)
    declared = get(io, :brm_declaration, false)
    if isnothing(x.plate) && !isnothing(x.source)
        print(io, declared ? x.source : _brm_without_places(x.source))
    else
        print(io, declared ? Base.remove_linenums!(deepcopy(x.expression)) :
            _brm_display_source(x.expression, true))
    end
end
Base.deepcopy_internal(x::_BRMInlineBody, stack::IdDict) =
    _BRMInlineBody(Base.deepcopy_internal(x.expression, stack), x.scope, x.source,
                   x.outputs, Base.deepcopy_internal(x.plate, stack), x.follows_julia,
                   Base.deepcopy_internal(x.julia, stack))

# `name = constant(expr)`: the expression and its value. The builder binds each
# name the expression reads, either to a field of the data or to a value in the
# builder's scope, and evaluates it on them, once (`_brm_bind_constant`): the
# model and every backend built from it read that value (snag
# `constant-expr-is-6beda64b`), or the fitted one on replay
# (`_brm_evaluate_constants`). `evaluate` takes those inputs in order.
struct _BRMConstantSpec{F}
    expression::Any
    inputs::Tuple{Vararg{Symbol}}
    evaluate::F
    # `Some(value)`, a `_BRMConstantFailure`, or `nothing` while the expression
    # has not been evaluated: an input is unbound, or a replay rebound them.
    outcome::Any
end
_BRMConstantSpec(expression, inputs, evaluate) =
    _BRMConstantSpec(expression, inputs, evaluate, nothing)

# An expression that gave no constant: it threw, or its result is none. The
# backend that needs the value raises it; a frozen replay never does.
struct _BRMConstantFailure
    threw::Bool
    detail::String
end

# A constant input that is not a field of the data: a value of that name in
# the builder's scope (a Julia constant such as `pi`, or a captured local).
struct _BRMConstantScopeValue{T}
    value::T
end

# Which names does `constant(expr)` read? Every symbol in a value position,
# except the names an anonymous function or a generator binds. Call and
# broadcast heads are functions resolved in the builder's scope, and keyword
# names, comparison operators and `end` inside indexing are syntax.
function _brm_constant_inputs(expr)
    found = Symbol[]
    _brm_constant_inputs!(found, expr, ())
    unique!(found)
end
_brm_constant_inputs!(found, _x, _bound) = found
_brm_constant_inputs!(found, x::Symbol, bound) =
    (x in bound || x === :end || x === :begin || push!(found, x); found)
function _brm_constant_inputs!(found, x::Expr, bound)
    walk(args, bound=bound) = foreach(a -> _brm_constant_inputs!(found, a, bound), args)
    if x.head === :call
        walk(x.args[2:end])
    elseif x.head === :. && length(x.args) == 2 && Meta.isexpr(x.args[2], :tuple)
        walk(x.args[2].args)                       # `f.(args...)`
    elseif x.head === :.
        walk(x.args[1:1])                          # `a.b` reads `a`
    elseif x.head === :kw
        walk(x.args[2:2])
    elseif x.head === :comparison
        walk(x.args[1:2:end])
    elseif x.head === :macrocall
        walk(x.args[3:end])
    elseif x.head === :->
        params = Meta.isexpr(x.args[1], :tuple) ? x.args[1].args : (x.args[1],)
        walk(x.args[2:2], (bound..., (p for p in params if p isa Symbol)...))
    elseif x.head === :generator
        inner = Set{Symbol}(bound)
        for spec in x.args[2:end]
            cond = nothing
            if Meta.isexpr(spec, :filter)
                cond, spec = spec.args[1], spec.args[2:end]
            else
                spec = (spec,)
            end
            for s in spec
                Meta.isexpr(s, :(=)) || continue
                walk(s.args[2:2], bound)
                _brm_bound_symbols!(inner, s.args[1])
            end
            isnothing(cond) || walk((cond,), inner)
        end
        walk(x.args[1:1], inner)
    else
        walk(x.args)
    end
    found
end

# Look up the same columns as an ordinary read, including a component's
# explicit arguments. Keep the column intact so inspection can carry an
# unbound argument and _brm_constant_argument can reject a model value.
#
# In `x = log.(x); c = constant(mean(x))` the constant names the assigned x, a
# model value, although the data hold a field of that name too.
function _brm_constant_input(columns, key::Symbol, input::Symbol, scope)
    value = try
        scope()
    catch err
        err isa UndefVarError && err.var === input || rethrow()
        NamedColumn(input, MissingColumn())
    end
    if hasproperty(columns, input)
        isnothing(_brm_assignment_column(value)) || error(
            "@brm: `$key = constant(...)` reads `$input`, which the model assigns " *
            "above. A constant reads only fields of the data and Julia values; it " *
            "is computed once, before anything is sampled. Declare `$key` above " *
            "`$input = ...` to read the data's `$input`, or write the assigned " *
            "expression inside `constant(...)`.")
        return getproperty(columns, input)
    end
    value isa NamedColumn || return _BRMConstantScopeValue(value)
    parent(value) isa Union{DataColumn,MissingColumn} && return NamedColumn(input, parent(value))
    _brm_constant_model_input(key, input)
end
function _brm_constant_model_input(key, input)
    error("@brm: `$key = constant(...)` reads `$input`, a model value. A " *
          "constant reads only fields of the data and Julia values; it is " *
          "computed once, before anything is sampled.")
end

function _parse_constant!(lhs, rhs; info)
    lhs isa Symbol || error(
        "@brm: a constant is declared as `name = constant(expr)`; got " *
        "`$(lhs) = $(rhs)`")
    args = rhs.args[2:end]
    (length(args) == 1 && !Meta.isexpr(args[1], (:parameters, :kw))) || error(
        "@brm: `constant` takes one expression, as in " *
        "`$lhs = constant(mean(x))`; got `$rhs`")
    expr = only(args)
    inputs = _brm_constant_inputs(expr)
    lhs in inputs && error("@brm: `$lhs = constant(...)` reads `$lhs` itself")
    hasproperty(info, :inventory) && union!(info.inventory.constant_reads, inputs)
    parselocals!(lhs; info, val=:local)
    evaluate = Expr(:->, Expr(:tuple, inputs...), expr)
    bound = [:($_brm_constant_input(__ddf__, $(QuoteNode(lhs)), $(QuoteNode(s)), () -> $s))
             for s in inputs]
    spec = :($_BRMConstantSpec($(QuoteNode(expr)), ($(map(QuoteNode, inputs)...),), $evaluate))
    node = :($_brm_bind_constant(__df__, $spec, $(bound...)))
    value = :($ExprColumn($assign, $(QuoteNode(lhs)), $node))
    _brm_plumbing_call(Symbol("@n"), Expr(:(=), lhs, value))
end

_x(x, owner=nothing) = x
# The dotted head itself is not a binding. Look up its scalar operator and
# keep the spelling for shape-dependent multiplication in a value expression.
const _BRM_DOTTED_ARITHMETIC = (:+, :-, :*, :/, :^)
function _brm_formula_call_head(x::Expr)
    head = first(x.args)
    plain = _brm_plain_operator(head)
    isnothing(plain) && return head
    plain in _BRM_DOTTED_ARITHMETIC || error(
        "@brm: `$(sprint(Base.show_unquoted, x))`: the dotted operator `$head` is not " *
        "admitted in a formula. The dotted arithmetic operators `.* ./ .+ .- .^` " *
        "are supported.")
    plain
end
# A formula call's head resolves as any Julia call's does: a local of the
# block first, then a global of the module the block is written in (`mod` for
# `brm(source; mod)`). A module variable named like a wrapper or a family
# (`censored = value .< limit` in a script) is such a global: it shadows the
# binding `using BayesianRegressionModels` brings in, and the node would carry
# the variable's value as its callable into a backend, which can only report
# that it does not lower that "distribution". A written head (a name or
# `A.b`) is therefore checked where the formula is built: a value with no call
# method is refused with the name, where it is bound and what it holds
# (snag `rkbrmi-shadowed-035220a8`). A spliced value is left as it is.
#
# A head the block's scope does not bind at all, though BRM exports it, means
# BRM's binding: the formula is written in BRM's vocabulary. Julia leaves such
# a name undefined in a module that loads two packages exporting it, as
# `ReactiveKernelsPPL` and GLM.jl both export a different `ProbitLink` ("both
# … export "ProbitLink"; uses of it in module Main must be qualified"), and in
# a module that only `import`s BRM. A local of the block or a global of the
# module still wins, so a shadowing variable is still refused above (snag
# `brm-ordinal-link-ca8cd39c`). `@isdefined` is false for an ambiguous name,
# and the walk of `brm(source; mod)` reads the same expression.
_brm_formula_callee_expr(head) = head
_brm_formula_callee_expr(head::Symbol) = Expr(:call, _brm_formula_callee,
    QuoteNode(head), _brm_scoped_name(head),
    Expr(:macrocall, Symbol("@__MODULE__"), LineNumberNode(0)))
_brm_scoped_name(name::Symbol) = _brm_exports(name) ?
    Expr(:if, Expr(:isdefined, name), name, GlobalRef(@__MODULE__, name)) : name
_brm_exports(name::Symbol) =
    Base.isexported(@__MODULE__, name) && isdefined(@__MODULE__, name)
# BRM's binding of an exported `name`, or `nothing`.
_brm_export_binding(name::Symbol) =
    _brm_exports(name) ? getglobal(@__MODULE__, name) : nothing
_brm_formula_callee_expr(head::Expr) =
    Meta.isexpr(head, :., 2) && last(head.args) isa QuoteNode ?
        Expr(:call, _brm_formula_callee, QuoteNode(head), head, nothing) : head

_brm_formula_callee(_name, f::Union{Function,Type}, _mod) = f
function _brm_formula_callee(name, @nospecialize(f), mod)
    isempty(methods(f)) || return f
    error(_brm_formula_callee_message(name, f, mod))
end

function _brm_formula_callee_message(name, @nospecialize(f), mod)
    shown = sprint(Base.show_unquoted, name)
    global_binding = name isa Symbol && mod isa Module && isdefined(mod, name) &&
        getglobal(mod, name) === f
    bound = global_binding ? "module `$mod` binds `$shown` to a $(summary(f))" :
        "`$shown` holds a $(summary(f)) where the block reads it"
    brm = @__MODULE__
    own = name isa Symbol && name !== nameof(brm) && isdefined(brm, name) ?
        getglobal(brm, name) : nothing
    remedy = own isa Union{Function,Type} ?
        " This binding shadows `$brm.$shown`, the $(own isa Type ? "type" : "function") " *
        "the formula means: rename the variable, or write the call as `$brm.$shown(...)`." :
        " Rename the variable, or bind `$shown` to the function or type the formula calls."
    "@brm: the formula calls `$shown(...)`, but $bound, which cannot be called.$remedy"
end
# A sampling RHS can also be a predictor formula. Resolve its callable in
# the builder's scope before interpreting products and dotted calls in its arguments.
_brm_needs_value_owner(x) = false
_brm_needs_value_owner(x::Expr) = _brm_is_broadcast_call(x) || _brm_is_comprehension(x) ||
    isxcall(x, :*) || isxcall(x, :.*) || any(_brm_needs_value_owner, x.args)

# A value call keeps the Julia binding for evaluation and the written name
# for printing. An alias or qualified name can differ from nameof(f).
struct _BRMBroadcastCall{F} <: Function
    f::F
    head
end
(call::_BRMBroadcastCall)(args...; kwargs...) = call.f.(args...; kwargs...)

"""
    _BRMJuliaCall(f)

The undotted call `f(args...)` of an operator or math function on operands
for which Julia gives it a whole-array meaning: the matrix power `M ^ 2`, the
matrix exponential `exp(M)`, the solve `v / w`, the comparison `v == w` of two
arrays as wholes. Calling it calls `f`; it prints as the call it is. The plain
node of such a function is its entrywise call (`_brm_is_elementwise_builtin`).
"""
struct _BRMJuliaCall{F} <: Function
    f::F
end
(call::_BRMJuliaCall)(args...; kwargs...) = call.f(args...; kwargs...)

_brm_broadcast_reads_model(x) = x isa AbstractColumn
_brm_broadcast_reads_model(x::Union{Tuple,AbstractArray}) = any(_brm_broadcast_reads_model, x)
_brm_broadcast_reads_model(::AbstractArray{<:Number}) = false

function _brm_formula_broadcast(owner, head, f, args...; kwargs...)
    valued = owner === assign || owner === _brm_broadcast_observation ||
        _brm_prior_constructor(owner)
    # A law written `Normal.(mu, sigma)` is one law per entry: the law's own
    # node, spelled dotted, whatever its arguments read.
    # A dotted interval wrapper inside another law also needs its positional
    # endpoint. The predictor term of the same name has no base law.
    if valued && (_brm_prior_constructor(f) ||
            _brm_keyword_bound_wrapper(f) && !isempty(args) && _brm_prior_expression(first(args)))
        return _brm_dotted_law(f, args...; kwargs...)
    end
    if valued && (any(_brm_broadcast_reads_model, args) ||
            any(_brm_broadcast_reads_model, values(kwargs)))
        return _brm_dotted_call(head, f, args...; kwargs...)
    end
    f.(args...; kwargs...)
end

# The dotted call `f.(args...)` over model values. An operator or function
# whose node already means the entrywise call (`_brm_is_elementwise_builtin`)
# keeps that node, so `exp.(v)` and `a .+ b` reach every backend and analysis
# as the entrywise `exp` and `+` they have always read; the node records the
# dotted spelling. Any other callable broadcasts as Julia does.
function _brm_dotted_call(head, f, args...; kwargs...)
    # A call written under another name (`exp_alias.(v)`, `Base.exp.(v)`) keeps
    # that name, as Julia's broadcast of the callable it binds.
    isempty(kwargs) && _brm_is_elementwise_builtin(f) && head === nameof(f) &&
        return _brm_dotted(f, args...)
    ExprColumn(_BRMBroadcastCall(f, head), args...; kwargs...)
end

# A dotted operator as the model wrote it, `a .+ b`. One over literals alone
# is the value Julia computes.
function _brm_dotted_operator(head::Symbol, f, args...)
    any(_brm_broadcast_reads_model, args) || return f.(args...)
    _brm_is_elementwise_builtin(f) ? _brm_dotted(f, args...) : _brm_dotted_call(head, f, args...)
end

function _x_sampling_rhs(rhs, explicit)
    Meta.isexpr(rhs, :call) || return _x(rhs)
    explicit && return _x(rhs, _brm_broadcast_observation)
    operands = rhs.args[2:end]
    if !any(_brm_needs_value_owner, operands)
        return _x(rhs)
    end
    family = gensym(:family)
    callee = _brm_formula_callee_expr(_x(_brm_formula_call_head(rhs)))
    args = map(arg -> _x(arg, family), operands)
    call = fixcall(Expr(:call, ExprColumn, family, args...))
    Expr(:let, Expr(:(=), family, callee), call)
end

_x(x::Expr, owner=nothing) = if isxcall(x, :~) || isxcall(x, _brm_broadcast_observation)
    op, lhs, rhs = x.args
    explicit = op === _brm_broadcast_observation
    law = _x_sampling_rhs(rhs, explicit)
    explicit ? Expr(:call, op, _x(lhs), law, x.args[4:end]...) :
        Expr(:call, ExprColumn, _brm_formula_callee_expr(op), _x(lhs), law)
elseif owner !== nothing && _brm_is_comprehension(x)
    # A comprehension in a value expression, or a call consuming a generator,
    # is Julia over model values; the builder must not iterate the columns of
    # its ranges.
    _brm_comprehension_column(x)
elseif x.head == :call
    head = first(x.args)
    # A dotted operator is the entrywise call of its plain operator, and the
    # node records which of the two the model wrote (`_brm_is_dotted`).
    plain = _brm_plain_operator(head)
    callee = _brm_formula_callee_expr(_x(something(plain, head)))
    # An offset is a value expression inside a formula: its arithmetic has
    # the same meaning as a model-scope assignment, including matrix products.
    argument_owner = head === assign || head === :offset ? assign : owner
    args = map(arg -> _x(arg, argument_owner), x.args[2:end])
    if owner !== nothing && head in (:*, :.*) && length(args) == 2 &&
            !any(a -> Meta.isexpr(a, (:kw, :parameters)), args)
        Expr(:call, _brm_value_product, owner, callee, head === :.*, args...)
    elseif isnothing(plain)
        fixcall(Expr(:call, ExprColumn, callee, args...))
    else
        fixcall(Expr(:call, _brm_dotted_operator, QuoteNode(head), callee, args...))
    end
elseif owner !== nothing && _brm_is_broadcast_call(x)
    callee = _brm_formula_callee_expr(x.args[1])
    args = map(arg -> _x(arg, owner), x.args[2].args)
    fixcall(Expr(:call, _brm_formula_broadcast, owner, QuoteNode(x.args[1]), callee, args...))
elseif _is_nested_brm(x)
    Expr(:call, NestedPredictorFormula, _x(_nested_brm_payload(x)))
elseif x.head ==  :||
    Expr(:call, ExprColumn, doublepipe, _x.(x.args)...)
elseif x.head == :do
    # At macro-expansion time `term(args...) do params ... end` is
    # `Expr(:do, term(args...), lambda)` (the lambda-first-arg lowering happens
    # LATER). Fold the lambda in as the term's FIRST positional arg, then process
    # the resulting call normally — so the term ExprColumn carries the do-block.
    call, lambda = x.args
    if Meta.isexpr(call, :call)
        newargs = copy(call.args)
        pos = (length(newargs) >= 2 && Meta.isexpr(newargs[2], :parameters)) ? 3 : 2
        insert!(newargs, pos, lambda)
        _x(Expr(:call, newargs...), owner)
    else
        Expr(x.head, _x.(x.args)...)
    end
elseif x.head === Symbol("'") && length(x.args) == 1
    # Julia's postfix `x'` is `adjoint(x)`.
    _x(Expr(:call, :adjoint, only(x.args)), owner)
elseif x.head == :->
    # The folded-in do-block lambda: capture it VERBATIM as an Expr rather than
    # recursing — its body is SLIC to splice into the emitted plate, NOT more @brm
    # formula. No existing formula uses a bare lambda (regression-safe).
    Expr(:call, _BRMInlineBody, Meta.quot(x),
        Expr(:macrocall, Symbol("@__MODULE__"), LineNumberNode(0)))
else
    Expr(x.head, map(arg -> _x(arg, owner), x.args)...)
end
# ---- the model's own copy of the data ------------------------------------------
#
# A model holds copies of the columns it reads, never the caller's arrays:
# a column changed in place after building would otherwise reach the finished
# model, and one prepared query read it beside an older copy of another column
# (snag `purity-audit-brm-0f61d969`). The caller's data enter in two places, a
# builder and a replay on new data. Both read them through this frame, which
# copies a column when it is first asked for and answers every later read with
# that copy. A column nothing reads is not copied.
struct _BRMOwnedData
    data::Any
    columns::Dict{Symbol,Any}
end
# Not specialized on the table, whose type spells the model's columns: a process
# compiles this once for every model (`test/rk_planning_specialization.jl`).
Base.@nospecializeinfer _brm_owned_data(@nospecialize(df)) =
    _BRMOwnedData(df, Dict{Symbol,Any}())
_brm_owned_data(df::_BRMOwnedData) = df
# The frame of `columns` BRM computed itself, which need no copy.
_brm_owned_columns(columns::Dict{Symbol,Any}) = _BRMOwnedData((;), columns)
# The frame without the caller's data, for a replay that keeps it: it answers
# as `df` answered so far, whatever happens to the caller's data afterwards.
Base.@nospecializeinfer _brm_sealed_data(@nospecialize(df)) = df
_brm_sealed_data(df::_BRMOwnedData) = _brm_owned_columns(copy(getfield(df, :columns)))

# Asking for a column reads it, so a sealed frame holds each one asked for.
function Base.hasproperty(df::_BRMOwnedData, key::Symbol)
    haskey(getfield(df, :columns), key) && return true
    hasproperty(getfield(df, :data), key) || return false
    getproperty(df, key)
    true
end
Base.getproperty(df::_BRMOwnedData, key::Symbol) = get!(getfield(df, :columns), key) do
    _brm_owned_value(getproperty(getfield(df, :data), key))
end

# A copy of the arrays in a data value, nested ones included (per-subject
# vectors, the fields of named-tuple records). Any other value, such as a number,
# a label or a record's function, stays the same object. `copy` keeps what a
# column's type states: a categorical column's levels, those no row has included,
# a sparse matrix's pattern, a range. A view becomes an array.
_brm_owned_value(x) = x
_brm_owned_value(x::Union{Tuple,NamedTuple}) = map(_brm_owned_value, x)
function _brm_owned_value(x::AbstractArray)
    nested = typeintersect(eltype(x), Union{AbstractArray,Tuple,NamedTuple}) !== Union{}
    nested && !isempty(x) || return copy(x)
    owned = map(_brm_owned_value, x)
    # `map` narrows the element type to the entries it saw.
    eltype(owned) <: eltype(x) ? convert(AbstractArray{eltype(x)}, owned) : owned
end

"""
    Data(df)

Wrapper that exposes every column of the underlying DataFrame as a
[`NamedColumn`](@ref) over a [`DataColumn`](@ref). Used by [`@brm`](@ref)
to lift `df` columns into the formula's column-type universe.
"""
struct Data{P}
    parent::P
end
Base.parent(d::Data) = getfield(d, :parent)
Base.hasproperty(d::Data, x::Symbol) = hasproperty(parent(d), x)
Base.getproperty(d::Data, x::Symbol) = NamedColumn(x, DataColumn(getproperty(parent(d), x)))
data(x) = Data(x)

"""
    MaybeData(df)

Like [`Data`](@ref), but for columns that may not be present in the
dataframe. Missing columns surface as [`NamedColumn`](@ref) wrapping a
[`MissingColumn`](@ref) — i.e. a parameter to be sampled rather than
observed.
"""
struct MaybeData{P}
    parent::P
end
Base.parent(d::MaybeData) = getfield(d, :parent)
Base.hasproperty(d::MaybeData, x::Symbol) = hasproperty(parent(d), x)
Base.getproperty(d::MaybeData, x::Symbol) = NamedColumn(x, hasproperty(d, x) ? DataColumn(getproperty(parent(d), x)) : MissingColumn())

"""
    maybedata(df) -> MaybeData

Convenience constructor for [`MaybeData`](@ref). Used by [`@brm`](@ref)
to surface response-side names that may be data (observed) or
parameters (sampled).
"""
maybedata(x) = MaybeData(x)

"""
    capturedata(df, names::Tuple) -> NamedTuple

Bind the subset of `names` that ARE columns of `df` as [`NamedColumn`](@ref)s
over [`DataColumn`](@ref)s, skipping absent names. Used by [`@brm`](@ref) to
register a `kernel(...)` do-block's free references to SHARED model-data vectors
(e.g. a generation-interval / delay PMF) as data, so the emitted plate cell
captures them the same way a `plate` captures a `@slic` data kwarg. A name that
is not a column is dropped here and left for the backend to resolve (a builtin,
or a loud "not found" at trace) — so this never turns a typo or a cell-local
into silent data.
"""
capturedata(df, names::Tuple) = (;
    (n => NamedColumn(n, DataColumn(getproperty(df, n)))
     for n in names if hasproperty(df, n))...)

# Collect bare Symbols in VALUE positions inside a `do`-block cell body — the
# candidate names a kernel cell references freely. Call and macro heads (`exp`,
# `renewal`), `:kw` names and the field half of `a.b` are never values. A
# broadcast call `f.(args...)` shares the `:.` head with field access, but its
# second argument is a tuple of value expressions, visited exactly like an
# ordinary call's arguments; its callee is skipped like a call head. Callers
# keep only names they can resolve — `_brm` real df columns (via `capturedata`)
# that are not formula names, the RK kernel planner model names. Inner lambda
# formals and comprehension bindings are excluded in their own lexical scopes;
# a same-named model or data value outside that scope remains a capture.
_brm_is_broadcast_call(x) = Meta.isexpr(x, :., 2) && Meta.isexpr(x.args[2], :tuple)
_brm_cell_value_refs!(acc, x, bound=Set{Symbol}()) = acc
_brm_cell_value_refs!(acc, x::Symbol, bound=Set{Symbol}()) =
    (x in bound || push!(acc, x); acc)
function _brm_cell_value_refs!(acc, x::Expr, bound=Set{Symbol}())
    if Meta.isexpr(x, :->)
        inner = _brm_bound_symbols!(copy(bound), x.args[1])
        return _brm_cell_value_refs!(acc, x.args[2], inner)
    elseif Meta.isexpr(x, :generator)
        return _brm_generator_refs!(_brm_cell_value_refs!, acc, x, bound)
    end
    values = if Meta.isexpr(x, :block) && _brm_cell_has_no_result(x.args)
        # A cell body's terminal `nothing` marks "no collected result"; it
        # reads no value (an observation-only `@plate` cell ends in it).
        _brm_cell_without_result(x.args)
    elseif Meta.isexpr(x, (:call, :macrocall, :kw))
        x.args[2:end]
    elseif _brm_is_broadcast_call(x)
        x.args[2].args
    elseif Meta.isexpr(x, :.)
        (x.args[1],)
    else
        x.args
    end
    foreach(value -> _brm_cell_value_refs!(acc, value, bound), values)
    acc
end

# Cells and ordinary provider functions differ on call heads, but share
# the scope of a generator's ranges, filter and body.
function _brm_generator_refs!(visit!, acc, x, bound)
    inner = copy(bound)
    function specification(spec)
        if Meta.isexpr(spec, :(=), 2)
            visit!(acc, spec.args[2], bound)
            _brm_bound_symbols!(inner, spec.args[1])
        elseif Meta.isexpr(spec, :filter)
            foreach(specification, spec.args[2:end])
            visit!(acc, first(spec.args), inner)
        else
            visit!(acc, spec, bound)
        end
    end
    foreach(specification, x.args[2:end])
    visit!(acc, first(x.args), inner)
end

"""
    AbstractColumn

Supertype of every column-shape token the `@brm` parser produces.
Subtypes include [`MissingColumn`](@ref), [`DataColumn`](@ref),
[`NamedColumn`](@ref), [`ExprColumn`](@ref), `MultiMembershipTerm`,
and [`LikelihoodColumn`](@ref).

Backend dispatchers (`_sb_emit!`, the RK emitter, the
introspection walkers) branch on this hierarchy rather than on
`Symbol` tags.
"""
abstract type AbstractColumn end

"""
    MissingColumn()

LHS marker for response columns that aren't in the dataframe — the
backend treats them as parameters rather than observations.
"""
struct MissingColumn <: AbstractColumn end

"""
    DataColumn(vec)

Wraps an observed vector from the dataframe. Surfaces as the leaf of a
[`NamedColumn`](@ref) for any data-backed predictor or response.
"""
struct DataColumn{P} <: AbstractColumn
    parent::P
end
Base.parent(d::DataColumn) = getfield(d, :parent)
# An array whose element type is erased (`Any[...]`: an empty comprehension
# over a DataFrame column, `push!` onto `[]`) holds its entries' common type,
# as the same values written typed would, so every reader sees the shape its
# entries have. The entries themselves are not converted. An empty one has no
# entries to take a type from and stays as it is.
DataColumn(parent::AbstractArray{Any}) = (values = isempty(parent) ? parent :
    map(identity, parent); DataColumn{typeof(values)}(values))

# A count column can be stored in a wider numeric vector (Real[1, 2]).
# Give the backends the same integer column as [1, 2], without rounding
# or changing the type of any entry in a mixed column.
function DataColumn(parent::Vector{T}) where {T<:Number}
    values = !isconcretetype(T) && !isempty(parent) && all(x -> x isa Integer, parent) ?
        map(identity, parent) : parent
    DataColumn{typeof(values)}(values)
end

"""
    NestedPredictorFormula(parent)

Internal parser node for an explicit nested `@brm(expr)` predictor formula.
The outer builder consumes every such node before returning a [`BRMI`](@ref),
replacing it with ordinary named `~` operations. It is intentionally not
exported and never reaches a backend.
"""
struct NestedPredictorFormula{P} <: AbstractColumn
    parent::P
end
Base.parent(x::NestedPredictorFormula) = getfield(x, :parent)

"""
    NamedColumn(name, parent)

Assigns a formula-local symbol `name` to its `parent` column. Every
`lhs ~ rhs` and `lhs = rhs` line produces a `NamedColumn` keyed by
`lhs`. Access via [`name`](@ref) / `parent`.

The parent's type is not a type parameter: a reference to a named value
holds its whole definition, so a parameter would spell that definition's
expression tree in the type of every column that reads the name, and every
method that touches such a column would compile once per tree (see
[`ExprColumn`](@ref)).
"""
struct NamedColumn{N} <: AbstractColumn
    name::N
    parent::Any
    # As in `ExprColumn`, constants stop here: `parent` holds a whole definition.
    Base.@constprop :none NamedColumn(name::N, @nospecialize(parent)) where {N} =
        new{N}(name, parent)
end

"""
    name(x::NamedColumn) -> Symbol

Return the formula-local name assigned to `x` (i.e. the LHS of the
`~` / `=` line that produced it).
"""
name(x::NamedColumn) = getfield(x, :name)
Base.parent(x::NamedColumn) = getfield(x, :parent)

# `x` itself when it is a reference to a named value, `nothing` otherwise.
_as_named_column(x::NamedColumn) = x
_as_named_column(_) = nothing

# One entry per declaration, for a walk that enters the definitions columns read.
#
# A column holds its whole definition, and every column that reads a name refers
# to the one definition. Columns are immutable, so `===` and `objectid`, and with
# them `IdDict` and `IdSet`, compare and hash a column by content: they enter a
# shared definition once per path that reaches it, as a walk without a table
# does, and that number doubles with each statement that reads the one before it
# twice (snag `builder-exponent-53370bcf`). This table identifies a declaration
# by its name and the address of its definition instead. Each entry keeps its
# definition alive, so no other value can take the address. A definition rebuilt
# elsewhere is another entry, which costs another visit and changes no answer; a
# pass that rebuilds columns therefore rebuilds each definition once and keeps
# it shared (`_brm_rebuild_declaration`).
struct _BRMDeclarationTable{V}
    entries::Dict{Tuple{Ptr{Cvoid},Symbol},Tuple{Any,V}}
end
_BRMDeclarationTable{V}() where {V} =
    _BRMDeclarationTable{V}(Dict{Tuple{Ptr{Cvoid},Symbol},Tuple{Any,V}}())
_brm_declaration_key(x::NamedColumn) =
    (ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), getfield(x, :parent)), name(x)::Symbol)
function Base.get(table::_BRMDeclarationTable, x::NamedColumn, default)
    entry = get(table.entries, _brm_declaration_key(x), nothing)
    isnothing(entry) ? default : last(entry)
end
function Base.setindex!(table::_BRMDeclarationTable{V}, value, x::NamedColumn) where {V}
    table.entries[_brm_declaration_key(x)] = (parent(x), convert(V, value))
    table
end
Base.haskey(table::_BRMDeclarationTable, x::NamedColumn) =
    haskey(table.entries, _brm_declaration_key(x))
function Base.get!(f::Base.Callable, table::_BRMDeclarationTable, x::NamedColumn)
    haskey(table, x) || (table[x] = f())
    last(table.entries[_brm_declaration_key(x)])
end

# The declarations a walk has entered; `_brm_first_visit!` enters one.
const _BRMVisitedDeclarations = _BRMDeclarationTable{Nothing}
function _brm_first_visit!(seen::_BRMVisitedDeclarations, x::NamedColumn)
    haskey(seen, x) && return false
    seen[x] = nothing
    true
end

# `x` with its definition rebuilt by `pass`, a pass of `_brm_rebind_value`.
# `rebuilt` holds the pass's results, so every read of `x` shares this one.
const _BRMRebuiltDeclarations = _BRMDeclarationTable{NamedColumn}
_brm_rebuild_declaration(x::NamedColumn, pass, rebuilt::_BRMRebuiltDeclarations) =
    get!(() -> NamedColumn(name(x), _brm_rebind_value(parent(x), pass)), rebuilt, x)

# Julia copies an immutable value again at each read of it. A copied column
# keeps its definition shared instead; `stack` holds one table per `deepcopy`.
function Base.deepcopy_internal(x::NamedColumn, stack::IdDict)
    rebuilt = get!(_BRMRebuiltDeclarations, stack, _BRMRebuiltDeclarations)
    get!(() -> NamedColumn(name(x), Base.deepcopy_internal(parent(x), stack)), rebuilt, x)
end

"""
    _check_term_kwargs(f, kwargs) -> nothing

Per-term keyword validation, run for EVERY [`ExprColumn`](@ref) as it is
constructed — i.e. while `@brm` builds the model, which is the first moment a
consumer can be told anything at all. The default method accepts everything;
a term that has retired part of its keyword surface adds a method next to the
term itself (see `kernel(...)` in `sbimpl.jl`).

Why here and not only in the backend: `@brm` is a pure parser, so a keyword it
does not recognise is captured into [`getkwargs`](@ref) unexamined and only the
backend emitter ever objects — which means a model written with retired syntax
constructs cleanly and complains solely once it is LOWERED (`SBBRMI(...)`).
A consumer whose compatibility gate stops at BRMI construction then sees
retired syntax pass silently.
"""
_check_term_kwargs(f, kwargs) = nothing

"""
    ExprColumn(f, args...; kwargs...)

Represents an `f(args...; kwargs...)` formula RHS — the leaves the
`@brm` parser builds for every `:call` Expr (e.g. `Normal(loc, err)`,
`1 + a + (1|g)`, `mo(c)`). Access via [`getf`](@ref) / [`getargs`](@ref)
/ [`getkwargs`](@ref) / [`getop`](@ref).

Construction runs `_check_term_kwargs` so a term can reject a retired
keyword at the `@brm` call site rather than in the backend.

Only the function is a type parameter, so methods dispatch on the term
(`ExprColumn{typeof(hsgp)}`). The arguments and keywords are not: as
parameters they spelled the whole expression tree below a node in its type,
and through [`NamedColumn`](@ref) references the trees of every value it
reads, so a large model's columns had types of hundreds of kilobytes and its
build and planning compiled each method that touches them once per tree
(about ten minutes on a 479-statement model, snag `rkbrmi-start-up-8ed0a306`).
"""
struct ExprColumn{F} <: AbstractColumn
    f::F
    args::Tuple
    kwargs::NamedTuple
    # The call as the model wrote it, which no backend reads. Bit 1: the call
    # is dotted, `a .+ b`, `exp.(v)`, `Normal.(mu, s)` (`_brm_is_dotted`); model
    # code follows Julia (BRM 0.3.0), so a dotted and an undotted call differ
    # wherever an operand is an array. Bit `i + 1`: argument `i` of a dotted
    # law was written `Ref(arg)`, one value shared by every entry
    # (`_brm_is_shared`).
    spelling::UInt8
    # A call nests its operands, so propagating their constants through these
    # constructors made inference explore a chain of statements as a tree.
    Base.@constprop :none ExprColumn(@nospecialize(f), @nospecialize(args...); kwargs...) =
        (kw = (;kwargs...); _check_term_kwargs(f, kw); new{typeof(f)}(f, args, kw, 0x00))
    Base.@constprop :none ExprColumn(@nospecialize(f::Type), @nospecialize(args...); kwargs...) =
        (kw = (;kwargs...); _check_term_kwargs(f, kw); new{Type{f}}(f, args, kw, 0x00))
    global _brm_spelled_column(@nospecialize(f), @nospecialize(args::Tuple),
            @nospecialize(kw::NamedTuple), spelling::UInt8) =
        (Base.@constprop :none; _check_term_kwargs(f, kw); new{typeof(f)}(f, args, kw, spelling))
    global _brm_spelled_column(@nospecialize(f::Type), @nospecialize(args::Tuple),
            @nospecialize(kw::NamedTuple), spelling::UInt8) =
        (Base.@constprop :none; _check_term_kwargs(f, kw); new{Type{f}}(f, args, kw, spelling))
end

const _BRM_DOTTED = 0x01
_brm_spelling(x::ExprColumn) = getfield(x, :spelling)

"""
    _brm_is_dotted(x) -> Bool

Whether the call `x` was written with a dot: `a .+ b`, `exp.(v)`,
`Normal.(mu, sigma)`. A dotted call broadcasts; an undotted one has the
meaning Julia gives the call for its operands (`julia_values.jl`).
"""
_brm_is_dotted(@nospecialize(_x)) = false
_brm_is_dotted(x::ExprColumn) = _brm_spelling(x) & _BRM_DOTTED != 0x00

# Whether argument `i` of the dotted law `x` was written `Ref(arg)`: Julia's
# broadcast then hands every entry the whole of `arg`, as the cutpoints of
# `OrderedLogistic.(eta, Ref(c))`.
_brm_is_shared(@nospecialize(_x), ::Int) = false
_brm_is_shared(x::ExprColumn, i::Int) =
    1 <= i <= 7 && _brm_spelling(x) & (_BRM_DOTTED << i) != 0x00

# The backends read the upper endpoint of a range and discrimination for an
# estimated-threshold ordinal as keywords. A varying value must be positional
# in the broadcast. Keep its spelling for shape checks and printing. Neither
# family has a seventh argument, so its Ref bit is free.
const _BRM_POSITIONAL_KEYWORD = 0x80
_brm_keyword_bound_wrapper(@nospecialize(f)) = f === interval_censored || f === coarsened
function _brm_positional_keyword(x::ExprColumn)
    _brm_spelling(x) & _BRM_POSITIONAL_KEYWORD == 0x00 && return nothing
    _brm_keyword_bound_wrapper(getf(x)) && return :upper
    getf(x) === Ordinal && return :discrimination
    nothing
end

# The dotted call `f.(args...; kwargs...)`, as a model writes it.
_brm_dotted(@nospecialize(f), @nospecialize(args...); kwargs...) =
    _brm_spelled_column(f, args, (; kwargs...), _BRM_DOTTED)

# The dotted law `f.(args...; kwargs...)`. An argument written `Ref(arg)` is
# the law's argument `arg`, as it is in the undotted law of one entry; the
# node keeps that it was written so.
function _brm_dotted_law(@nospecialize(f), @nospecialize(args...); kwargs...)
    spelling = _BRM_DOTTED
    unwrapped = Any[args...]
    for (i, arg) in enumerate(args)
        arg isa ExprColumn && getf(arg) === Ref && length(getargs(arg)) == 1 &&
            isempty(getkwargs(arg)) || continue
        i <= 7 || throw(ArgumentError(
            "@brm: `Ref(...)` is read in the first seven arguments of a dotted law; " *
            "`$f` has it in argument $i"))
        unwrapped[i] = only(getargs(arg))
        spelling |= _BRM_DOTTED << i
    end
    for (i, arg) in enumerate(unwrapped)
        laws = _brm_stacked_laws(arg)
        isnothing(laws) || (unwrapped[i] = laws)
    end
    if _brm_keyword_bound_wrapper(f) && length(unwrapped) == 2 && isempty(kwargs)
        return _brm_spelled_column(f, (unwrapped[1],), (; upper=unwrapped[2]),
            _BRM_DOTTED | _BRM_POSITIONAL_KEYWORD)
    end
    if f === Ordinal && length(args) == 5 && _brm_julia_is_nothing(args[4])
        haskey(kwargs, :discrimination) && throw(ArgumentError(
            "@brm: `Ordinal` got its discrimination twice, as the fifth argument and as `discrimination=`"))
        # With thresholds estimated from the response, use the same three
        # operands and fitted level table as Ordinal(structure, link, eta).
        return _brm_spelled_column(f, Tuple(unwrapped[1:3]),
            (; discrimination=unwrapped[5], kwargs...), spelling | _BRM_POSITIONAL_KEYWORD)
    end
    _brm_spelled_column(f, Tuple(unwrapped), (; kwargs...), spelling)
end

# A list of laws, as the components of a mixture are: `[Normal(m1, s), Normal(m2, s)]`.
# Every entry is a law: `[v[1], v[2]]` is a list of two numbers, which
# `Normal.([v[1], v[2]], 1.0)` takes one at a time, as Julia does.
_brm_is_law_list(@nospecialize(x)) =
    x isa AbstractVector && !isempty(x) && all(_brm_julia_is_law, x)
# `vcat.(A, B)` in a dotted law is, for each entry, the list of that entry's
# laws from `A` and `B`: the components of `MixtureModel.(vcat.(Normal.(m1, s),
# Normal.(m2, s)), Ref(w))`. The node holds the list `[A, B]` every backend
# reads, with `A` and `B` spelled as written; `nothing` for any other argument.
function _brm_stacked_laws(@nospecialize(arg))
    arg isa ExprColumn || return nothing
    f = getf(arg)
    f isa _BRMBroadcastCall && f.f === vcat && isempty(getkwargs(arg)) || return nothing
    laws = getargs(arg)
    !isempty(laws) && all(law -> law isa ExprColumn && _brm_prior_expression(law), laws) ||
        return nothing
    [laws...]
end

# `x`'s call with other operands, spelled as `x` is. Every pass that rebuilds
# a call from an existing one uses this, so that the written spelling survives
# rebinding, replay and merging.
_brm_respelled(@nospecialize(x::ExprColumn), @nospecialize(args...); kwargs...) =
    _brm_spelled_column(getf(x), args, (; kwargs...), _brm_spelling(x))
# The same, for a pass that also replaces the callable.
_brm_respelled_as(@nospecialize(x::ExprColumn), @nospecialize(f), @nospecialize(args...); kwargs...) =
    _brm_spelled_column(f, args, (; kwargs...), _brm_spelling(x))

"""
    MultiMembershipTerm

Typed internal column node produced by `mm(...)`. It deliberately does not use
the generic `ExprColumn` representation: grouping columns, optional weight
columns, and the normalization policy are structural parts of one random-effect
term and must survive preprocessing/replay together.
"""
struct MultiMembershipTerm{G<:Tuple,W} <: AbstractColumn
    groups::G
    weights::W
    normalize::Bool
end

"""
    JointResponseColumn(columns)

Internal ordered collection of the data-backed columns on a vector likelihood
LHS. It survives parsing and replay as one response node so a backend cannot
mistake the declaration for several independent scalar likelihoods.
"""
struct JointResponseColumn{C<:Tuple} <: AbstractColumn
    columns::C
    impute::Bool
    function JointResponseColumn(columns::C, impute::Bool=false) where {C<:Tuple}
        length(columns) >= 2 || throw(ArgumentError(
            "a joint response needs at least two columns"))
        all(c -> c isa NamedColumn, columns) || throw(ArgumentError(
            "every joint-response entry must be a named column"))
        names = map(name, columns)
        length(unique(names)) == length(names) || throw(ArgumentError(
            "joint-response columns must be unique"))
        new{C}(columns, impute)
    end
end

joint_response_columns(x::JointResponseColumn) = getfield(x, :columns)
joint_response_names(x::JointResponseColumn) = map(name, joint_response_columns(x))
_joint_response_operation_key(names) =
    Symbol("brm_joint_", join(string.(names), "__"))
function _joint_response_reserved_keys(names; impute=false)
    key = _joint_response_operation_key(names)
    base = (key, Symbol(key, :_observed), Symbol(key, :_n), Symbol(key, :_means))
    impute || return base
    (base..., Symbol(key, :_obs), Symbol(key, :_Jobs), Symbol(key, :_Jmis),
     Symbol(key, :_completed))
end
_joint_response_data_key(x::JointResponseColumn) =
    Symbol(_joint_response_operation_key(joint_response_names(x)), :_observed)
_joint_response_n_key(x::JointResponseColumn) =
    Symbol(_joint_response_operation_key(joint_response_names(x)), :_n)

function MultiMembershipTerm(groups...; weights=nothing, normalize=true)
    length(groups) >= 2 || throw(ArgumentError(
        "`mm(...)` requires at least two grouping columns; got $(length(groups))"))
    all(g -> g isa NamedColumn, groups) || throw(ArgumentError(
        "every positional argument to `mm(...)` must be a data-column name"))
    normalize isa Bool || throw(ArgumentError(
        "`mm(...; normalize=...)` expects `true` or `false`, got $(repr(normalize))"))
    if weights !== nothing
        weights isa Tuple || throw(ArgumentError(
            "`mm(...; weights=...)` expects a tuple with one weight column per group"))
        length(weights) == length(groups) || throw(ArgumentError(
            "`mm(...)` has $(length(groups)) groups but $(length(weights)) weight columns"))
        all(w -> w isa NamedColumn, weights) || throw(ArgumentError(
            "every entry of `mm(...; weights=(...))` must be a data-column name"))
    end
    MultiMembershipTerm(tuple(groups...), weights, normalize)
end

# Specialised outer constructor: `_x` continues to lower every call through
# `ExprColumn(...)`, while dispatch turns only `mm(...)` into the typed node.
ExprColumn(::typeof(mm), groups...; kwargs...) = MultiMembershipTerm(groups...; kwargs...)

getf(::MultiMembershipTerm) = mm
getargs(x::MultiMembershipTerm) = getfield(x, :groups)
getargs(x::MultiMembershipTerm, n) =
    (rv = getargs(x); @assert length(rv) == n; rv)
getkwargs(x::MultiMembershipTerm) =
    (; weights=getfield(x, :weights), normalize=getfield(x, :normalize))
getop(::MultiMembershipTerm) = mm

"""
    getf(x::ExprColumn) -> F

The callable head of an [`ExprColumn`](@ref) — e.g. `Normal`, `+`, `~`,
`assign`, `mo`. Sole dispatch tag for backend emitters.
"""
getf(x::ExprColumn) = getfield(x, :f)

"""
    getargs(x::ExprColumn) -> Tuple
    getargs(x::ExprColumn, n) -> Tuple

The positional args of an [`ExprColumn`](@ref). The two-arg form asserts
`length == n`. Plus helpers for `+`-flattening:
`getargs(+, x::ExprColumn{typeof(+)})` returns the summands;
`getargs(+, x)` wraps non-`+` shapes as a 1-tuple.
"""
getargs(x::ExprColumn) = getfield(x, :args)
getargs(x::ExprColumn, n) = (rv = getargs(x); @assert length(rv) == n; rv)
getargs(::typeof(+), x::ExprColumn{typeof(+)}) = getargs(x)
getargs(::typeof(+), x::ExprColumn) = (x,)
getargs(::typeof(+), x) = (x,)

"""
    getkwargs(x::ExprColumn) -> NamedTuple

The keyword args of an [`ExprColumn`](@ref). E.g. `hsgp(x; k=20, c=1.5)`
exposes `(; k=20, c=1.5)`.
"""
getkwargs(x::ExprColumn) = getfield(x, :kwargs)

# Syntax walkers visit an expression's positional, then keyword, children
# through these rather than `foreach`/`any` over its argument tuples. A node's
# type spells its whole subtree (a NamedColumn embeds its definition), so tuple
# higher-order functions and walker methods specialized on it compile again
# for every new model structure. With the walker methods themselves
# non-specializing, each walk compiles once.
Base.@nospecializeinfer function _brm_foreach_child(f, @nospecialize(node::ExprColumn))
    _brm_foreach_item(f, getargs(node))
    _brm_foreach_item(f, getkwargs(node))
end
Base.@nospecializeinfer function _brm_foreach_item(f, @nospecialize(items::Union{Tuple,NamedTuple}))
    for index in 1:nfields(items)
        f(getfield(items, index))
    end
    nothing
end
Base.@nospecializeinfer function _brm_any_child(f, @nospecialize(node::ExprColumn))
    args, kwargs = getargs(node), getkwargs(node)
    for index in 1:nfields(args)
        f(getfield(args, index)) && return true
    end
    for index in 1:nfields(kwargs)
        f(getfield(kwargs, index)) && return true
    end
    false
end

"""
    getop(x) -> Symbol_or_Function

Symbolic operator name for an [`ExprColumn`](@ref): `:||` for the
[`doublepipe`](@ref) marker, `:(=)` for [`assign`](@ref), otherwise
falls through to [`getf`](@ref). Used by the HTML renderer to print
formula RHS with the original operator surface.
"""
getop(x) = getf(x)
getop(::ExprColumn{typeof(doublepipe)}) = :||
getop(::ExprColumn{typeof(assign)}) = :(=)

# Body-level INDEX / FIELD access on a model value TRANSPILES to Stan.
#
# A body `lhs = rhs` is macro-processed, but `_x` leaves `.` / `[]` as ordinary
# runtime operations on the evaluated column object — it deliberately cannot tell
# `state.field` on a model value from `Module.func` on a module (both are
# `Expr(:., …)`); only the runtime RECEIVER type can. So the lowering lives here:
# a `getindex` / `getproperty` on a `NamedColumn` / `ExprColumn` (the two column
# types that carry model values) builds an `ExprColumn` that `_sb_scalar_expr`
# renders as Stan `x[i]` / `x.field`. StanBlocks already lowers `getindex` /
# `getproperty` on Stan values (arrays, `NamedTuple` struct returns), so this gives
# `@slic` PARITY for consuming a `@deffun` struct/array return directly —
# `state = scan(...); y ~ f(state.population_total)` — instead of hand-rolled
# accessor `@deffun`s. `getproperty` delegates the struct's OWN fields so internal
# access (which uses `getfield` / `name` / `parent` / `getf`, never dot) is
# untouched; every other name becomes a Stan field access.
Base.getindex(x::NamedColumn, i...) = ExprColumn(getindex, x, i...)
Base.getindex(x::ExprColumn, i...) = ExprColumn(getindex, x, i...)
# `x[end]` and `M[end, 1]`: a column has no length before the data are bound, so the last
# index is the count that the model computes.
Base.lastindex(x::Union{NamedColumn,ExprColumn}) = ExprColumn(length, x)
Base.lastindex(x::Union{NamedColumn,ExprColumn}, d::Integer) = ExprColumn(size, x, d)
Base.firstindex(::Union{NamedColumn,ExprColumn}) = 1
Base.firstindex(::Union{NamedColumn,ExprColumn}, ::Integer) = 1
function Base.getproperty(x::NamedColumn, f::Symbol)
    (f === :name || f === :parent) && return getfield(x, f)
    ExprColumn(getproperty, x, QuoteNode(f))
end
function Base.getproperty(x::ExprColumn, f::Symbol)
    (f === :f || f === :args || f === :kwargs) && return getfield(x, f)
    ExprColumn(getproperty, x, QuoteNode(f))
end

"""
    LikelihoodColumn(parent, rhs)

Pairs an observed-response `parent` ([`NamedColumn`](@ref) over a
[`DataColumn`](@ref)) with its distributional `rhs`.
"""
struct LikelihoodColumn{P,R} <: AbstractColumn
    parent::P
    rhs::R
end
Base.parent(d::LikelihoodColumn) = getfield(d, :parent)
rhs(d::LikelihoodColumn) = getfield(d, :rhs)

"""
    BRMI(; ops...)
    BRMI(operations::NamedTuple)

BRM Intermediate — the parsed formula. `operations` is a NamedTuple
mapping each LHS name to its [`NamedColumn`](@ref). The two backends
[`SBBRMI`](@ref) and [`RKBRMI`](@ref) walk this representation.

A `BRMI` is what [`@brm`](@ref) ultimately returns (either directly,
when `df` is baked in, or by calling the gensym'd model function on a
dataframe). Introspect via [`outcomes`](@ref) / [`linear_predictors`](@ref)
/ [`predictors`](@ref) / [`grouping_factors`](@ref) /
[`dependencies`](@ref) / [`data_columns`](@ref).
"""
struct BRMI{O<:NamedTuple}
    operations::O
    documentation::Tuple{Vararg{BRMDocumentation}}
    # What print calls the groups of the record collections whose columns this
    # fragment left out (`_select_ops`), or `nothing`.
    names::Union{Nothing,Dict{Symbol,Symbol}}
end
BRMI(operations::NamedTuple, documentation) = BRMI(operations, documentation, nothing)
BRMI(operations::NamedTuple) = BRMI(operations, ())
BRMI(;kwargs...) = BRMI((;kwargs...))
Base.@nospecializeinfer _brm_documentation(@nospecialize(brmi::BRMI)) =
    (getfield(brmi, :documentation)..., _brm_component_documentation(brmi)...)
Base.@nospecializeinfer _brm_with_documentation(@nospecialize(brmi::BRMI), @nospecialize(docs)) =
    BRMI(getfield(brmi, :operations), Tuple(docs), getfield(brmi, :names))

# Planning reads a BRMI's operations as syntax. Their NamedTuple type spells
# every formula name and expression tree, so `values`, `pairs`, `keys`,
# indexing, tuple higher-order functions and closures capturing the BRMI each
# compile again for every model of a corpus. These accessors use builtins and
# the type as a value instead, so each compiles once for all models. Leaf
# dispatch still sees every operation's own value.
Base.@nospecializeinfer _brm_operation_entries(@nospecialize(brmi::BRMI)) =
    _brm_named_entries(getfield(brmi, :operations))
Base.@nospecializeinfer function _brm_named_entries(@nospecialize(operations::NamedTuple))
    T = typeof(operations)
    entries = Vector{Pair{Symbol,Any}}(undef, nfields(operations))
    for index in eachindex(entries)
        entries[index] = Pair{Symbol,Any}(fieldname(T, index), getfield(operations, index))
    end
    entries
end
Base.@nospecializeinfer function _brm_operation_values(@nospecialize(brmi::BRMI))
    operations = getfield(brmi, :operations)
    values = Vector{Any}(undef, nfields(operations))
    for index in eachindex(values)
        values[index] = getfield(operations, index)
    end
    values
end
Base.@nospecializeinfer function _brm_operation_names(@nospecialize(brmi::BRMI))
    T = typeof(getfield(brmi, :operations))
    names = Vector{Symbol}(undef, fieldcount(T))
    for index in eachindex(names)
        names[index] = fieldname(T, index)
    end
    names
end
Base.@nospecializeinfer _brm_has_operation(@nospecialize(brmi::BRMI), key::Symbol) =
    hasfield(typeof(getfield(brmi, :operations)), key)
Base.@nospecializeinfer _brm_operation(@nospecialize(brmi::BRMI), key::Symbol) =
    getfield(getfield(brmi, :operations), key)

"""
    Base.merge(a::BRMI, b::BRMI, rest::BRMI...) -> BRMI

Compose two or more parsed models into one, later models overriding earlier
ones where they name the same operation. A `BRMI` is a formula-ordered
`NamedTuple` of operations keyed by LHS name — a linear predictor / parameter
name (`mu`, `sigma`), or a prior address such as `effect(...)` / `sd(...)` /
`cor(...)` (see [`@brm`](@ref)) — so merging is the corresponding `NamedTuple`
merge: `a`'s operations keep their order, `b`'s new operations are appended,
and any operation `b` shares with `a` (same key) takes `b`'s value.

This makes priors a first-class, separable fragment. Build the structural
model with one `@brm` block and its priors with another, then compose:

```julia
model  = @brm df begin
    log_ka ~ 1 + x + (1 | pk | subject)
    y .~ Normal.(log_ka, 0.2)
end
priors = @brm df begin
    effect(log_ka, Intercept) ~ Normal(log(1 / 8), 0.8)
    sd(:, pk) ~ Exponential(1)
end
fitted = Base.merge(model, priors)
```

Because a prior address IS its operation key, a post-hoc prior overrides an
inline one at the same address (last-wins) rather than colliding the way two
same-address statements in ONE block do. `merge` is a pure structural
combine: an address is validated against the model it configures at backend
lowering (`SBBRMI(...)`), exactly as for an inline prior — never here.

Structural fragments compose the same way, in any order. A fragment that only
READS a name another fragment declares (`y .~ Normal.(mu, sigma)` without a `mu`
formula, or `m ~ 1 + y` beside `y`'s likelihood) carries a read binding for it
(a bare placeholder, or the data column), and a read binding never overrides a
declaration: `merge(lp_fragment, obs_fragment)` and
`merge(obs_fragment, lp_fragment)` both keep `mu`'s formula and `y`'s
likelihood. The fragment's reads then refer to the declaration, as they would
in one block.
"""
Base.merge(a::BRMI, b::BRMI) = _brm_resolve_products(
    _brm_julia_values(_brm_bind_plate_products(
        _brm_refuse_observed_model_values(_brm_resolve_forward_reads(
            BRMI(Base.merge(a.operations,
                _brm_drop_shadowing_reads(b.operations, a.operations)),
                _brm_merge_documentation(a, b)),
            _brm_read_binding_names(a, b)), ()))))
Base.merge(a::BRMI, b::BRMI, rest::BRMI...) =
    foldl(Base.merge, rest; init=Base.merge(a, b))

# A builder binds every name it reads but does not declare: a data column to its
# values, any other name to a `MissingColumn` placeholder. Such an entry is a
# reference, not a declaration.
_brm_is_read_binding(op) =
    op isa NamedColumn && parent(op) isa Union{MissingColumn,DataColumn}
_brm_read_binding_names(models::BRMI...) = Tuple(unique!(Symbol[
    key for model in models for (key, op) in pairs(model.operations)
    if _brm_is_read_binding(op)]))

# `Inf` and `nothing` are Julia's values, not names a model declares. The builder
# binds each to a placeholder, as it does any name it cannot resolve, and the
# backends read it as the value: an open bound.
_brm_is_literal_name(name::Symbol) = name === :Inf || name === :nothing

# A read of a name the model declares refers to that declaration wherever the
# two statements stand. The builder body runs in source order, so a statement
# that reads a name above its declaration (or a fragment that reads what
# another fragment declares) holds a placeholder for it; the finished model
# replaces each such placeholder by the declaration, through the shared rebind
# map. `mu ~ 1 + c` above `c = log(1 + x)` is then the model with the two lines
# swapped, in every position a read can stand (snag formula-covariat-5673c470).
# A declaration slot (the left-hand side of `~` or `=`) is not a read, and a
# declaration that reads its own name keeps that read a placeholder.
#
# A read of a data column stays data, as a statement above `x = log(x)` reads
# the raw `x`, with one exception: the column a later `mi(y) ~ …` completes.
# Its raw values are the response with missing entries, which no statement can
# use, so a read above the completion reads the completion as one below does.
struct _BRMForwardReads
    declarations::Dict{Symbol,Any}
    resolved::Dict{Symbol,Any}
    active::Set{Symbol}
    # Each definition rebuilt so far, so that the statements reading it share the
    # rebuilt one too. A read kept as a placeholder because its declaration is
    # `active` depends on where the walk started: `kept` counts those, and a
    # definition holding one is rebuilt at each read instead.
    rebuilt::_BRMRebuiltDeclarations
    kept::Base.RefValue{Int}
end
_BRMForwardReads(declarations) = _BRMForwardReads(declarations, Dict{Symbol,Any}(),
    Set{Symbol}(), _BRMRebuiltDeclarations(), Ref(0))

Base.@nospecializeinfer function _brm_resolve_forward_reads(
        @nospecialize(brmi::BRMI), names::Tuple{Vararg{Symbol}})
    isempty(names) && return brmi
    entries = _brm_operation_entries(brmi)
    declarations = Dict{Symbol,Any}(key => op for (key, op) in entries
        if key in names && op isa NamedColumn && !_brm_is_read_binding(op))
    isempty(declarations) && return brmi
    reads = _BRMForwardReads(declarations)
    resolved = map(entries) do (key, op)
        haskey(declarations, key) ? _brm_forward_declaration(reads, key) :
            _brm_rebind_value(op, reads)
    end
    BRMI(NamedTuple{Tuple(first.(entries))}(Tuple(resolved)), brmi.documentation)
end

function _brm_forward_declaration(reads::_BRMForwardReads, key::Symbol)
    haskey(reads.resolved, key) && return reads.resolved[key]
    if key in reads.active
        reads.kept[] += 1
        return nothing
    end
    push!(reads.active, key)
    value = NamedColumn(key, parent(_brm_rebind_value(reads.declarations[key], reads)))
    delete!(reads.active, key)
    reads.resolved[key] = value
end

function _brm_rebind_value(x::NamedColumn, reads::_BRMForwardReads)
    payload = parent(x)
    declared = get(reads.declarations, name(x), nothing)
    if !isnothing(declared) && (payload isa MissingColumn ||
            payload isa DataColumn && _brm_is_completion(declared))
        declaration = _brm_forward_declaration(reads, name(x))
        return isnothing(declaration) ? x : declaration
    end
    payload isa Union{MissingColumn,DataColumn} && return x
    known = get(reads.rebuilt, x, nothing)
    isnothing(known) || return known
    kept = reads.kept[]
    value = NamedColumn(name(x), _brm_rebind_value(payload, reads))
    kept == reads.kept[] && (reads.rebuilt[x] = value)
    value
end
_brm_is_completion(op) = op isa NamedColumn && parent(op) isa ExprColumn{typeof(~)} &&
    first(getargs(parent(op))) isa ExprColumn{typeof(mi)}
function _brm_rebind_value(x::ExprColumn{typeof(~)}, reads::_BRMForwardReads)
    lhs, rest... = getargs(x)
    # A value observed below its assignment (`ly = log.(c)`, then `ly .~ …`) is
    # no slot: what the assignment reads resolves as in any other.
    isnothing(_brm_observed_assignment(lhs)) || (lhs = _brm_rebind_value(lhs, reads))
    ExprColumn(~, lhs, map(value -> _brm_rebind_value(value, reads), rest)...;
               _brm_rebind_value(getkwargs(x), reads)...)
end
# A constant reads data only, never a model value.
_brm_rebind_value(x::ExprColumn{typeof(constant)}, ::_BRMForwardReads) = x

# `incoming`'s operations minus the read bindings that would shadow a name
# `existing` already carries, in `incoming`'s order. A data binding counts too:
# `merge(likelihood_fragment, reader_fragment)` used to replace `y`'s likelihood
# by the reader's binding of the column and drop it from the model.
_brm_drop_shadowing_reads(incoming::NamedTuple, existing::NamedTuple) =
    (; (key => op for (key, op) in pairs(incoming)
        if !(_brm_is_read_binding(op) && haskey(existing, key)))...)

# Nested predictor formulas are normalised at builder execution time, after
# data columns have values (categorical K is therefore known) but before a BRMI
# becomes public. Downstream introspection, replay, descriptors, and both
# backends see only the existing explicit `eta ~ formula` representation.
_brm_fit_levels(raw::AbstractVector) = sort(unique(raw))

_nested_contains(@nospecialize(value)) = _nested_contains(value, _BRMVisitedDeclarations())
_nested_contains(@nospecialize(_value), _seen) = false
_nested_contains(::NestedPredictorFormula, _seen) = true
_nested_contains(@nospecialize(x::NamedColumn), seen) =
    _brm_first_visit!(seen, x) && _nested_contains(parent(x), seen)
_nested_contains(@nospecialize(x::ExprColumn), seen) =
    _brm_any_child((@nospecialize(child)) -> _nested_contains(child, seen), x)

_nested_path_token(kind::Symbol, value) = Symbol(kind, value)
_nested_predictor_name(target::Symbol, path::Tuple) =
    Symbol(target, :_nested_, join(string.(path), "_"))

function _nested_predictor!(pending, occupied, target, path, formula)
    n = _nested_predictor_name(target, path)
    n in occupied && error(
        "@brm: generated nested-predictor name `$n` collides with an existing " *
        "formula/data name. Rename that binding or write the predictor as an " *
        "explicit top-level `eta ~ ...` statement.")
    lhs = NamedColumn(n, MissingColumn())
    op = NamedColumn(n, ExprColumn(~, lhs, formula))
    push!(pending, n => op)
    push!(occupied, n)
    op
end

function _nested_rewrite!(x::NestedPredictorFormula, target, path,
                          pending, occupied)
    _nested_predictor!(pending, occupied, target, path, parent(x))
end
function _nested_rewrite!(x::ExprColumn, target, path, pending, occupied)
    args = getargs(x)
    new_args = ntuple(length(args)) do i
        token = _nested_path_token(:arg, i)
        _nested_rewrite!(args[i], target, (path..., token), pending, occupied)
    end
    kwargs = getkwargs(x)
    kw_names = keys(kwargs)
    new_kw_values = ntuple(length(kw_names)) do i
        key = kw_names[i]
        token = _nested_path_token(:kw_, key)
        _nested_rewrite!(getfield(kwargs, key), target, (path..., token),
                         pending, occupied)
    end
    new_kwargs = NamedTuple{kw_names}(new_kw_values)
    _brm_respelled(x, new_args...; new_kwargs...)
end
_nested_rewrite!(x, _target, _path, _pending, _occupied) = x

_nested_observed_values(lhs::NamedColumn) =
    parent(lhs) isa DataColumn ? parent(parent(lhs)) : nothing
function _nested_observed_values(lhs::ExprColumn)
    args = getargs(lhs)
    length(args) == 1 ? _nested_observed_values(only(args)) : nothing
end
_nested_observed_values(_) = nothing

function _nested_rewrite_categorical!(target, lhs, rhs, pending, occupied)
    args = getargs(rhs)
    kwargs = getkwargs(rhs)
    has_marker = any(_nested_contains, args) || any(_nested_contains, values(kwargs))
    has_marker || return rhs
    (length(args) == 1 && only(args) isa NestedPredictorFormula && isempty(kwargs)) ||
        error("@brm: concise `CategoricalLogit` requires exactly one direct " *
              "marker: `CategoricalLogit(@brm(formula))`. Do not mix marked " *
              "and explicit class predictors.")

    formula = _brm_resolve_formula_products(parent(only(args)), target)
    if _nested_class_block_formula(formula)
        # One predictor for every class: the class count is the response's
        # level count at binding, not a property of this declaration.
        ref = _nested_predictor!(pending, occupied, target,
                                 (_nested_path_token(:arg, 1),), formula)
        return ExprColumn(getf(rhs), ExprColumn(_brm_class_logits, ref))
    end

    raw = _nested_observed_values(lhs)
    raw isa AbstractVector || error(
        "@brm: `CategoricalLogit(@brm(...))` needs an observed outcome vector " *
        "to determine its non-reference classes; use explicit predictors when " *
        "the outcome schema is unavailable.")
    levels = _brm_fit_levels(raw)
    length(levels) >= 2 || error(
        "@brm: `CategoricalLogit(@brm(...))` needs at least two observed " *
        "outcome levels (got $(length(levels))).")

    refs = ntuple(length(levels) - 1) do j
        class_token = _nested_path_token(:class, j + 1)
        _nested_predictor!(pending, occupied, target,
                           (_nested_path_token(:arg, 1), class_token), formula)
    end
    _brm_respelled(rhs, refs...)
end

# Whether a concise categorical formula is one class block: an intercept
# (`1`/`0`) and continuous data columns, summed or interacted. Their
# coefficients form one `P x (K-1)` matrix. A formula with any other term
# (factor columns, group-level effects, smooths, Gaussian processes,
# transforms) keeps one scalar predictor per class, so its class count is
# still a program shape.
_nested_class_block_formula(@nospecialize(_)) = false
_nested_class_block_formula(::Number) = true
_nested_class_block_formula(x::NamedColumn) = parent(x) isa DataColumn &&
    _nested_class_block_column(eltype(parent(parent(x))))
_nested_class_block_column(::Type{T}) where {T} = T <: Real && !(T <: Integer)
_nested_class_block_formula(x::ExprColumn) =
    getf(x) in (+, &) && (isempty(getkwargs(x)) || _brm_is_product(x)) &&
    all(_nested_class_block_formula, getargs(x))

# The class predictors a concise `y ~ CategoricalLogit(@brm(formula))` expanded
# into, in class order (the one class-block predictor of a population-only
# formula), or `nothing` for any other statement.
function _nested_categorical_classes(@nospecialize(value), @nospecialize(new_value))
    value isa NamedColumn && new_value isa NamedColumn || return nothing
    _nested_contains(value) || return nothing
    op = parent(new_value)
    op isa ExprColumn && getf(op) === (~) || return nothing
    rhs = last(getargs(op, 2))
    isdefined(@__MODULE__, :CategoricalLogit) && rhs isa ExprColumn &&
        getf(rhs) === CategoricalLogit || return nothing
    block = _brm_class_block_ref(rhs)
    block === nothing || return Symbol[block]
    Symbol[name(arg) for arg in getargs(rhs)]
end

# `effect(y, term) ~ law` on a concise categorical response `y` sets `term`'s
# coefficient in every non-reference class: it becomes one
# `effect(<class predictor>, term) ~ law` per generated class predictor, the
# address each predictor already answers to on both backends. The law is the
# same object for every class, so a law that reads data reads it as data.
function _nested_class_priors(expanded::Vector{Pair{Symbol,Any}},
                              classes::Dict{Symbol,Vector{Symbol}})
    taken = Set{Symbol}(first.(expanded))
    rewritten = Pair{Symbol,Any}[]
    for (key, value) in expanded
        address = _nested_class_prior_address(value, classes)
        if address === nothing
            push!(rewritten, key => value)
            continue
        end
        op = parent(value)
        lhs, law = getargs(op, 2)
        target, coefficient = address
        for class in classes[target]
            class_address = Any[class, coefficient]
            class_key = _brm_prior_statement_key(class_address)
            class_key in taken && error(
                "@brm: `effect($target, $coefficient)` sets that coefficient in " *
                "every class of the concise `CategoricalLogit` response " *
                "`$target`, and `$class`'s own `effect($class, $coefficient)` " *
                "prior duplicates it. Keep only `effect($target, $coefficient)`.")
            push!(taken, class_key)
            class_lhs = ExprColumn(effect, class_address...; getkwargs(lhs)...)
            push!(rewritten, class_key =>
                NamedColumn(class_key, ExprColumn(~, class_lhs, law)))
        end
    end
    rewritten
end

function _nested_class_prior_address(@nospecialize(value),
                                     classes::Dict{Symbol,Vector{Symbol}})
    value isa NamedColumn || return nothing
    op = parent(value)
    op isa ExprColumn && getf(op) === (~) || return nothing
    lhs = first(getargs(op, 2))
    lhs isa ExprColumn && getf(lhs) === effect || return nothing
    address = getargs(lhs)
    length(address) == 2 && address[1] isa Symbol && haskey(classes, address[1]) ||
        return nothing
    (address[1], address[2])
end

function _nested_rewrite_likelihood!(target, lhs, rhs::ExprColumn,
                                     pending, occupied)
    if isdefined(@__MODULE__, :CategoricalLogit) && getf(rhs) === CategoricalLogit
        return _nested_rewrite_categorical!(target, lhs, rhs, pending, occupied)
    end
    _nested_rewrite!(rhs, target, (), pending, occupied)
end
_nested_rewrite_likelihood!(target, _lhs, rhs, pending, occupied) =
    rhs isa NestedPredictorFormula ? error(
        "@brm: nested `@brm(...)` must be an argument of the observed " *
        "family, for example `y ~ Normal(@brm(1 + x), 1)`.") : rhs

function _expand_nested_top!(key, value, pending, occupied)
    value isa NamedColumn || return value
    op = parent(value)
    op isa ExprColumn || return value
    _nested_contains(op) || return value
    getf(op) === (~) || error(
        "@brm: nested `@brm(...)` is only valid inside an observed likelihood " *
        "argument, not inside `$key = ...`.")
    lhs, rhs = getargs(op, 2)
    isnothing(_nested_observed_values(lhs)) && error(
        "@brm: nested `@brm(...)` is only valid inside an observed likelihood " *
        "argument, not the linear predictor `$key ~ ...`.")
    new_rhs = _nested_rewrite_likelihood!(key, lhs, rhs, pending, occupied)
    NamedColumn(name(value), ExprColumn(~, lhs, new_rhs; getkwargs(op)...))
end

# Builder finalization runs once per model. Merging do-block captures and
# expanding nested formulas read the operations as syntax, so only constructing
# the model's own NamedTuple and BRMI specializes on it.
Base.@nospecializeinfer function _brm_finalize_operations(
        @nospecialize(operations::NamedTuple), @nospecialize(captures::NamedTuple),
        forward::Tuple{Vararg{Symbol}}=(), locations::Tuple=())
    isempty(captures) || (operations = Base.merge(operations, captures))
    restricted = Dict{Symbol,Any}()
    operations = _brm_restricted_operations(operations, restricted)
    brmi = _brm_resolve_forward_reads(_expand_nested_predictor_formulas(operations), forward)
    _brm_refuse_observed_model_values(brmi, locations)
    _brm_resolve_products(
        _brm_julia_values(_brm_bind_plate_products(brmi); locations, restricted))
end

# `ly = log.(yp)` followed by `ly .~ Normal.(mu, s)` observes a value computed
# from data (`_brm_observes_assigned`). When the assignment reads a sampled
# value there is nothing to observe: a backend would declare a new parameter
# `ly` under that law, and the assignment would leave the model without a
# message (snag repeated-name-in-2755931b).
Base.@nospecializeinfer function _brm_refuse_observed_model_values(@nospecialize(brmi::BRMI),
        locations::Tuple)
    entries = _brm_operation_entries(brmi)
    for (key, op) in entries
        op isa NamedColumn && parent(op) isa ExprColumn{typeof(~)} || continue
        assigned = _brm_observed_assignment(first(getargs(parent(op))))
        isnothing(assigned) && continue
        read = _brm_sampled_reads!(Symbol[], last(getargs(parent(assigned), 2)),
            entries, _BRMVisitedDeclarations())
        isempty(read) && continue
        lines = [" ($(basename(string(something(file, "none")))):$line)"
            for (target, file, line) in locations if target === key && line != 0]
        above, below = length(lines) == 2 ? lines : ("", "")
        error("@brm: the `~` statement of `$key`$below observes the value `$key = …`$above " *
            "computes, but that assignment reads `$(join(unique(read), "`, `"))`, which the " *
            "model samples. Only a value computed from data alone can be observed. Give the " *
            "assignment or the sampled value another name.")
    end
    brmi
end
# The assignment a `~` statement's left-hand side observes, or `nothing`.
_brm_observed_assignment(@nospecialize(_lhs)) = nothing
_brm_observed_assignment(@nospecialize(lhs::NamedColumn)) =
    parent(lhs) isa ExprColumn{typeof(assign)} ? lhs : nothing
_brm_observed_assignment(lhs::ExprColumn{typeof(mi)}) =
    _brm_observed_assignment(first(getargs(lhs)))

# The names of the sampled values a value reads, through the assignments and
# cells it reads. An observed data column is data.
_brm_sampled_reads!(names, @nospecialize(_value), entries, seen) = names
function _brm_sampled_reads!(names, @nospecialize(x::ExprColumn), entries, seen)
    _brm_foreach_child((@nospecialize(arg)) -> _brm_sampled_reads!(names, arg, entries, seen), x)
    names
end
function _brm_sampled_reads!(names, values::Union{Tuple,NamedTuple}, entries, seen)
    foreach(value -> _brm_sampled_reads!(names, value, entries, seen), values)
    names
end
function _brm_sampled_reads!(names, body::_BRMInlineBody, entries, seen)
    read = _brm_operation_references!(Set{Symbol}(), body)
    for (key, op) in entries
        key in read && _brm_sampled_reads!(names, op, entries, seen)
    end
    names
end
function _brm_sampled_reads!(names, x::NamedColumn, entries, seen)
    _brm_first_visit!(seen, x) || return names
    payload = parent(x)
    payload isa _BRMComponentInput &&
        return _brm_sampled_reads!(names, payload.value, entries, seen)
    payload isa ExprColumn{typeof(~)} ||
        return _brm_sampled_reads!(names, payload, entries, seen)
    lhs = first(getargs(payload))
    assigned = _brm_observed_assignment(lhs)
    if lhs isa NamedColumn && !isnothing(assigned)
        _brm_sampled_reads!(names, assigned, entries, seen)
    elseif lhs isa ExprColumn{typeof(mi)} || isnothing(_brm_observation_name(lhs))
        push!(names, name(x))
    end
    names
end

# Where each statement of a `@brm` block is written, `(name, file, line)`, for
# the message that refuses one (`_brm_julia_values`).
function _brm_statement_locations(source)
    locations = Tuple{Symbol,Union{Nothing,Symbol},Int}[]
    Meta.isexpr(source, :block) || return ()
    location = LineNumberNode(0)
    for statement in source.args
        if statement isa LineNumberNode
            location = statement
            continue
        end
        targets = try
            _brm_documentation_targets(statement)
        catch
            ()
        end
        for target in targets
            target isa Symbol && push!(locations, (target, location.file, location.line))
        end
    end
    Tuple(locations)
end

# A prior `x ~ restricted(D(args...), lower, upper)` is the declaration-bound
# form `x ~ D(args...; lower, upper)`, which every backend reads: the family's
# density on the bounds, not renormalized. Those keywords written on a prior
# directly are deprecated in favour of `restricted` (decision 0q18o98).
# `written` receives each rewritten statement as the model wrote it, by name,
# for a refusal to quote (`_brm_julia_restricted_law!`).
Base.@nospecializeinfer function _brm_restricted_operations(
        @nospecialize(operations::NamedTuple), written::Dict{Symbol,Any}=Dict{Symbol,Any}())
    entries = _brm_named_entries(operations)
    rewritten = Any[_brm_restricted_operation(last(entry)) for entry in entries]
    _brm_warn_prior_bound_keywords(operations)
    for (index, (key, value)) in enumerate(entries)
        rewritten[index] === value || (written[key] = parent(value))
    end
    all(index -> rewritten[index] === last(entries[index]), eachindex(entries)) &&
        return operations
    NamedTuple{Tuple(first.(entries))}(Tuple(rewritten))
end

function _brm_restricted_operation(@nospecialize(value))
    value isa NamedColumn || return value
    op = parent(value)
    op isa ExprColumn && getf(op) === (~) || return value
    lhs, rhs = getargs(op, 2)
    rhs isa ExprColumn && getf(rhs) === restricted || return value
    # A completion's observed and missing rows share this law. Keep the
    # explicit wrapper so its lowering retains both support and kernel mass.
    lhs isa ExprColumn && getf(lhs) === mi && return value
    NamedColumn(name(value), ExprColumn(~, lhs, _brm_restricted_law(rhs)))
end

# The names a value reads, without entering the statements they name; returns
# whether it reads a non-scalar data column (a row-varying value).
function _brm_restricted_reads!(names, @nospecialize(x))
    if x isa NamedColumn
        p = parent(x)
        p isa DataColumn && return !(parent(p) isa Real)
        push!(names, name(x))
        return false
    elseif x isa ExprColumn
        varying = false
        for arg in _brm_operands(getargs(x))
            varying |= _brm_restricted_reads!(names, arg)
        end
        for arg in _brm_operands(getkwargs(x))
            varying |= _brm_restricted_reads!(names, arg)
        end
        return varying
    elseif x isa Union{Tuple,AbstractArray}
        varying = false
        foreach(arg -> (varying |= _brm_restricted_reads!(names, arg)), x)
        return varying
    end
    false
end

# `D(args...; lower, upper)` bounds the declaration of its one draw, as
# `restricted(D, lower, upper)` does once rewritten (`_brm_restricted_law`). The
# same keywords on a truncation, censoring or coarsening wrapper are that
# wrapper's own limits.
_brm_declares_bounds(@nospecialize(law::ExprColumn)) =
    any(in((:lower, :upper)), keys(getkwargs(law))) &&
    !(getf(law) in (truncated, censored, interval_censored, coarsened, restricted))

# One draw takes one bound per side. Each backend refuses a vector bound of
# `x ~ D(...; lower, upper)` with this text, naming the parameter and the bound
# as written, and points to the declaration that takes one bound per element.
_brm_vector_bound_message(target, side, written) =
    "parameter `$target` $side bound `$written` is a vector, but `$target` is one " *
    "draw, which takes one $side bound. To bound each element, declare a vector " *
    "parameter: `$target[1:n] .~ restricted.(D, lower, upper)`"

# Warn once about `lower`/`upper` keywords on a statement that is surely a
# prior. Whether an unbound `name ~ D(...)` is a prior or an omitted response
# is decided later, by the backend (brm-use "Which unbound statements are
# observations"; `_sb_plan_observation_keys`), and an omitted response's
# keywords bound its draw. So this warns only where the documented rule cannot
# make the statement an observation: a marker's prior (`sd(...)`, `effect(...)`,
# `latent(...)`), or a name with no data column that another statement reads and
# whose law reads no row-varying value. A missed warning is harmless; a
# response's bounds through `truncated`/`censored`/`interval_censored` never warn.
Base.@nospecializeinfer function _brm_warn_prior_bound_keywords(
        @nospecialize(operations::NamedTuple))
    # Which statements read each name, and which read data rows directly; the
    # row-varying statements are those reachable from the latter (one pass).
    readers = Dict{Symbol,Vector{Symbol}}()
    read_elsewhere = Set{Symbol}()
    varying = Set{Symbol}()
    entries = _brm_named_entries(operations)
    for (key, value) in entries
        names = Set{Symbol}()
        _brm_restricted_reads!(names, value isa NamedColumn ? parent(value) : value) &&
            push!(varying, key)
        for read in names
            read === key && continue
            push!(read_elsewhere, read)
            push!(get!(Vector{Symbol}, readers, read), key)
        end
    end
    frontier = collect(varying)
    while !isempty(frontier)
        for reader in get(readers, pop!(frontier), Symbol[])
            reader in varying && continue
            push!(varying, reader)
            push!(frontier, reader)
        end
    end
    for (key, value) in entries
        value isa NamedColumn || continue
        op = parent(value)
        op isa ExprColumn && getf(op) === (~) || continue
        lhs, rhs = getargs(op, 2)
        rhs isa ExprColumn && _brm_declares_bounds(rhs) || continue
        prior = (lhs isa ExprColumn && isnothing(_nested_observed_values(lhs))) ||
            (lhs isa NamedColumn &&
            !(parent(lhs) isa DataColumn) && !(key in varying) && key in read_elsewhere)
        prior || continue
        @warn("@brm: `lower`/`upper` keywords on a prior (`$key ~ " *
              "$(nameof(getf(rhs)))(...; lower, upper)`) are deprecated. Write " *
              "`restricted(D, lower, upper)` for the same law (the density on " *
              "the bounds, not renormalized, as in Stan) or " *
              "`truncated(D, lower, upper)` for the normalized law.",
              maxlog=1, _id=:brm_prior_bound_keywords)
        return
    end
end

function _brm_restricted_law(rhs::ExprColumn)
    base, bounds = _brm_restricted_parts(rhs)
    # A literal -Inf/Inf denotes an open end. Declaration keywords carry
    # only the sides that actually constrain the parameter.
    declared_bounds = (key => value for (key, value) in pairs(bounds)
                       if !_brm_open_endpoint(value, key === :lower ? -Inf : Inf))
    _brm_respelled(base, getargs(base)...; getkwargs(base)..., declared_bounds...)
end

# The law `restricted(D, lower, upper)` or `restricted(D; lower, upper)` bounds,
# and its bounds by name.
function _brm_restricted_parts(rhs::ExprColumn)
    args, kwargs = getargs(rhs), getkwargs(rhs)
    base, bounds = if length(args) == 3 && isempty(kwargs)
        args[1], (; lower=args[2], upper=args[3])
    elseif length(args) == 1 && !isempty(kwargs) &&
           all(in((:lower, :upper)), keys(kwargs))
        args[1], kwargs
    else
        error("@brm: `restricted` takes a distribution and its bounds, " *
              "`restricted(D, lower, upper)` or `restricted(D; lower, upper)`")
    end
    base isa ExprColumn && !any(in((:lower, :upper)), keys(getkwargs(base))) || error(
        "@brm: `restricted(D, ...)` needs a distribution call `D(args...)` " *
        "without `lower`/`upper` keywords of its own")
    base, bounds
end

_brm_open_endpoint(value, endpoint) = value isa Real && value == endpoint
_brm_open_endpoint(value::NamedColumn, endpoint) =
    parent(value) isa MissingColumn && name(value) === :Inf && endpoint == Inf
function _brm_open_endpoint(value::ExprColumn{F}, endpoint) where {F<:Union{typeof(+),typeof(-)}}
    args = getargs(value)
    length(args) == 1 && _brm_open_endpoint(only(args), getf(value)(endpoint))
end
# A `@plate` cell's law is syntax: `Inf` is the symbol and `-Inf` a call on it.
_brm_open_endpoint(value::Symbol, endpoint) = value === :Inf && endpoint == Inf
_brm_open_endpoint(value::Expr, endpoint) = Meta.isexpr(value, :call, 2) &&
    (first(value.args) === :- ? _brm_open_endpoint(last(value.args), -endpoint) :
     first(value.args) === :+ && _brm_open_endpoint(last(value.args), endpoint))

# A lower bound of `Inf` or an upper one of `-Inf` leaves a law no values. Only
# refuse here: a bound rewritten in a shared plan would change the RK program a
# stored fit is matched against.
function _brm_refuse_empty_bounds(lower, upper, law)
    for (side, bound, empty) in (("lower", lower, Inf), ("upper", upper, -Inf))
        _brm_open_endpoint(bound, empty) && error(
            "$law $side bound is `$empty`, which leaves no values; write `nothing` " *
            "for an open side")
    end
end

Base.@nospecializeinfer function _expand_nested_predictor_formulas(
        @nospecialize(operations::NamedTuple))
    brmi = BRMI(operations)
    entries = _brm_operation_entries(brmi)
    seen = _BRMVisitedDeclarations()
    any(entry -> _nested_contains(last(entry), seen), entries) || return brmi
    occupied = Set{Symbol}(first.(entries))
    expanded = Pair{Symbol,Any}[]
    classes = Dict{Symbol,Vector{Symbol}}()
    for (key, value) in entries
        pending = Pair{Symbol,Any}[]
        new_value = _expand_nested_top!(key, value, pending, occupied)
        class_predictors = _nested_categorical_classes(value, new_value)
        class_predictors === nothing || (classes[key] = class_predictors)
        append!(expanded, pending)
        push!(expanded, key => new_value)
    end
    isempty(classes) || (expanded = _nested_class_priors(expanded, classes))
    names = Tuple(first.(expanded))
    values_ = Tuple(last.(expanded))
    BRMI(NamedTuple{names}(values_))
end

# A `@plate for` cell as a reader sees it, from its authored statements.
function _brm_print_cell(io::IO, body::_BRMInlineBody)
    docs = get(io, :brm_cell_documentation, ())
    get(io, :brm_declaration, false) && return print(io, body.source)
    (; index, range, bindings, authored) = body.plate
    for (; name, group, cells, order) in bindings
        println(io, _brm_plate_grouping_repr(name, _BRMPlateGrouping((group, cells, order))))
    end
    plate = Expr(:macrocall, Symbol("@plate"), nothing,
        Expr(:for, Expr(:(=), index, range), Expr(:block, authored...)))
    isempty(docs) || (plate = _brm_restore_documentation(plate, docs))
    _brm_print_source(io, _brm_shown_source(plate, get(io, :brm_names, nothing)))
end

# A BRMI prints as the model source: its statements, one per line, in formula
# order and in their authored spelling. Data columns and the placeholders a
# fragment binds for names it only reads are not statements and do not print,
# so `string(structure_of(m))` and `string(priors_of(m))` are the model's two
# source cards.
# The groups of a record collection are named by their members
# (`endpoints_pd2_base`), except in the text a declaration keeps.
# It reads the operations through `_brm_operation_entries`, so it compiles
# once for every model (snag `brm-methods-spec-39436695`).
Base.@nospecializeinfer function Base.show(io::IO, @nospecialize(brmi::BRMI))
    documentation = get(io, :brm_documentation, true) ?
        _brm_documentation_owners(brmi.documentation) : Dict{Symbol,Vector{BRMDocumentation}}()
    if !get(io, :brm_declaration, false)
        names = _brm_shown_names(brmi)
        isempty(names) || (io = IOContext(io, :brm_names => names))
    end
    started = false
    for (key, value) in _brm_operation_entries(brmi)
        value = value::NamedColumn
        _brm_is_statement(parent(value)) || continue
        started && print(io, "\n")
        started = true
        owned = get(documentation, key, ())
        for doc in owned
            doc.path == (key,) && _brm_print_doc(io, doc.markdown)
        end
        docs = Tuple(d for d in owned if length(d.path) > 1)
        _show_top(IOContext(io, :brm_cell_documentation => docs), key, parent(value))
    end
end
_brm_is_statement(op) = false
_brm_is_statement(::ExprColumn{<:Union{typeof(~),typeof(assign)}}) = true
# A model-scope `@scan` block is one statement, listed with its first carried array.
_brm_is_statement(op::ExprColumn{typeof(assign)}) =
    !(last(getargs(op)) isa ExprColumn{typeof(_brm_scan_carried)})
# Top-level entries in a BRMI listing are either ExprColumns whose own show
# already names the LHS (`loc ~ ...`, `(err = ...)`) or other column types
# (DataColumn, ...) whose show prints just the value with
# no name. For the former we strip the outermost parens; for the latter we
# prefix with the operation key so the name doesn't get lost.
_show_top(io::IO, key, op) = print(io, key, ": ", op)
_show_top(io::IO, key, op::ExprColumn{<:Union{typeof(~),typeof(assign)}}) = begin
    args = getargs(op)
    # A known-value address statement prints the way it was written.
    if getf(op) === (~) && last(args) isa ExprColumn{typeof(_brm_known)}
        _show_bare(io, first(args))
        print(io, " = ")
        _show_bare(io, only(getargs(last(args))))
        return
    end
    if get(getkwargs(op), :broadcast_observation, false)
        _show_bare(io, first(args))
        print(io, " .~ ")
        _show_bare(io, last(args))
        return
    end
    # A declared vector parameter prints as written: `phi[1:n] .~ Normal.(...)`.
    if getf(op) === (~) && last(args) isa ExprColumn{typeof(_brm_vector_prior)}
        len, law = getargs(last(args))
        _show_bare(io, first(args))
        print(io, "[1:")
        _brm_show_operand(io, len, 0)
        print(io, "] .~ ")
        _brm_show_element_law(io, law)
        return
    end
    # A declared matrix prints as written: `W[1:m, 1:n] .~ Normal.(...)` or
    # `eachrow(G[1:m, 1:n]) .~ Dirichlet(n, 1)`.
    if getf(op) === (~) && last(args) isa ExprColumn{<:_BRMMatrixMarker}
        marker = getf(last(args))
        m, n, law = getargs(last(args))
        sliced = marker !== _brm_matrix_prior
        sliced && print(io, marker === _brm_matrix_rows_prior ? "eachrow(" : "eachcol(")
        _show_bare(io, first(args))
        print(io, "[1:")
        _brm_show_operand(io, m, 0)
        print(io, ", 1:")
        _brm_show_operand(io, n, 0)
        print(io, sliced ? "]) .~ " : "] .~ ")
        sliced ? _show_bare(io, law) : _brm_show_element_law(io, law)
        return
    end
    # An elementwise coefficient prior prints as written: `effect(w, g) .~ Normal.(...)`.
    if getf(op) === (~) && last(args) isa ExprColumn{typeof(_brm_elementwise)}
        _show_bare(io, first(args))
        print(io, " .~ ")
        _brm_show_dotted(io, only(getargs(last(args))))
        return
    end
    # A model-scope `@scan` block prints as written.
    if getf(op) === assign && last(args) isa ExprColumn{typeof(_brm_scan_block)}
        body = first(getargs(last(args)))
        body isa _BRMInlineBody && !isnothing(body.source) && return print(io, body.source)
    end
    # An `@plate for` cell prints as written.
    if getf(op) === (~) && last(args) isa ExprColumn{typeof(kernel)}
        body = first(getargs(last(args)))
        if body isa _BRMInlineBody && !isnothing(body.source) && !isnothing(body.plate)
            _brm_print_cell(io, body)
            return
        end
    end
    # A reader copies what a model prints, so a bounded draw prints as the
    # spelling to write, `x ~ restricted(D; lower, upper)`. The text a declaration
    # keeps names the stored form: fitted states of earlier versions hold it.
    if getf(op) === (~) && !get(io, :brm_declaration, false) &&
            _brm_prints_restricted(first(args), last(args))
        _show_bare(io, first(args))
        print(io, " ~ ")
        _show_bare(io, _brm_law_as_restricted(last(args)))
        return
    end
    _show_bare(io, first(args))
    for arg in Base.tail(args)
        print(io, " ", getop(op), " ")
        _show_bare(io, arg)
    end
end
# Whether the bounds of `lhs ~ D(args...; lower, upper)` can be written with
# `restricted` for the same operation, the inverse of `_brm_restricted_operation`,
# which leaves a completion `mi(x) ~ ...` alone. Only a distribution's keywords are
# certainly its bounds: another callable, such as `double_interval_censored`
# or a component, may take `lower` or `upper` as an argument of its own.
_brm_prints_restricted(@nospecialize(_lhs), @nospecialize(_rhs)) = false
_brm_prints_restricted(@nospecialize(lhs), @nospecialize(rhs::ExprColumn)) =
    _brm_julia_is_family(getf(rhs)) && _brm_declares_bounds(rhs) &&
    !(lhs isa ExprColumn && getf(lhs) === mi)
function _brm_law_as_restricted(@nospecialize(law::ExprColumn))
    bound = in((:lower, :upper))
    kwargs = pairs(getkwargs(law))
    base = _brm_respelled(law, getargs(law)...;
        (key => value for (key, value) in kwargs if !bound(key))...)
    ExprColumn(restricted, base; (key => value for (key, value) in kwargs if bound(key))...)
end
# Print one statement side without the outermost grouping parentheses, so a
# top-level `loc ~ (1 + x)` reads `loc ~ 1 + x` and `m = (a - b)` reads
# `m = a - b`. A random-effect bar keeps them, as written: `y ~ (1 | g)`.
# Julia parses `y ~ 1 | g` the same way (`~` binds loosest), but it reads as
# a conditioning bar (`_brm_bar_side`).
_show_bare(io::IO, x) = show(io, x)
# The name an `=` statement assigns, as written (`m = mu + b`, not `:m = …`).
_show_bare(io::IO, x::Symbol) = print(io, _brm_shown_name(io, x))
# A literal vector of model values, `v = [b, c]`, as written.
_show_bare(io::IO, x::AbstractVector) = _brm_show_operand(io, x, 0)
function _show_bare(io::IO, x::ExprColumn)
    op = _brm_infix_symbol(x)
    isnothing(op) || _brm_bar_side(op) ? show(io, x) : _brm_show_infix(io, x, op, 0)
end
_brm_bar_side(op::Symbol) = op in (:|, :||, :&&)
Base.show(io::IO, d::DataColumn) = begin
    print(io, "data (eltype=", eltype(parent(d)), ", n=", length(parent(d)), ")")
end
Base.show(io::IO, x::ExprColumn{<:Union{typeof(~),typeof(assign)}}) = begin
    print(io, "(", )
    join(io, getargs(x), " $(getop(x)) ")
    print(io, ")")
end
# Binary-operator terms print infix as written (`x & z`, `(1 + x | p | g)`),
# parenthesized only where Julia's precedence needs it: a child binding no
# tighter than its parent, except as the parent's left operand (operators
# here are left-associative). A term printed on its own is parenthesized.
_brm_infix_symbol(_) = nothing
function _brm_infix_symbol(x::ExprColumn)
    f = getf(x)
    f === doublepipe && return :||
    # A missing operand can defer shape resolution until replay. The model
    # declaration still spells the same bare product as the fitted one.
    (f isa _BRMMatrixProduct || f === _brm_pending_product) && return :*
    (f === _brm_broadcast_matvec || f === _brm_dotted_product) && return :.*
    # A dotted operator prints as written, `a .+ b`: the entrywise node of a
    # builtin, or Julia's broadcast of any other operator (`a .÷ b`).
    dotted = _brm_is_dotted(x)
    f isa _BRMBroadcastCall && ((f, dotted) = (f.f, true))
    f isa _BRMJuliaCall && (f = f.f)
    # A product `x & g` prints as written, without the coding it holds.
    f isa Function && length(getargs(x)) >= 2 &&
        (isempty(getkwargs(x)) || _brm_is_product(x)) || return nothing
    # A range `1:n` lowers to a call of `Colon()`, whose name is `Colon`.
    op = f isa Colon ? :(:) : nameof(f)
    Base.isbinaryoperator(op) || return nothing
    dotted ? Symbol(:., op) : op
end
function _brm_show_infix(io::IO, x, op::Symbol, outer::Int; left::Bool=false)
    precedence = Base.operator_precedence(op)
    parens = precedence < outer || (precedence == outer && !left)
    parens && print(io, "(")
    for (i, arg) in enumerate(getargs(x))
        # A range is written `2:T`, as Julia prints it.
        i == 1 || print(io, op === :(:) ? ":" : " $op ")
        _brm_show_operand(io, arg, precedence; left=i == 1)
    end
    parens && print(io, ")")
end
# A one-operand `-x`, `+x` or `!x` prints prefix, as written, parenthesized
# where Julia needs it (`_brm_prefix_parens`).
_brm_prefix_symbol(_) = nothing
function _brm_prefix_symbol(x::ExprColumn)
    f, dotted = getf(x), _brm_is_dotted(x)
    # Julia's broadcast of an operator with no entrywise node, `.!flag`.
    f isa _BRMBroadcastCall && ((f, dotted) = (f.f, true))
    any(op -> f === op, (-, +, !)) && length(getargs(x)) == 1 &&
        isempty(getkwargs(x)) || return nothing
    dotted ? Symbol(:., nameof(f)) : nameof(f)
end
function _brm_show_prefix(io::IO, x, op::Symbol, outer::Int; left::Bool=false)
    parens = _brm_prefix_parens(outer, left)
    parens && print(io, "(")
    print(io, op)
    _brm_show_operand(io, only(getargs(x)), typemax(Int))
    parens && print(io, ")")
end
# A prefix operator binds tighter than `*` and looser than `^`: `(-k) ^ 2` and
# `(-x)[i]` need the parentheses, `t ^ -k` and `a * -b` do not. Its own
# operand is parenthesized unless it is a name, a call or an index, as Julia
# prints `-(k ^ 2)` and `-(-k)`.
_brm_prefix_parens(outer::Int, left::Bool) =
    outer > Base.operator_precedence(:^) || (outer == Base.operator_precedence(:^) && left)
function _brm_show_operand(io::IO, x, outer::Int; left::Bool=false)
    op = _brm_infix_symbol(x)
    isnothing(op) || return _brm_show_infix(io, x, op, outer; left)
    prefix = _brm_prefix_symbol(x)
    isnothing(prefix) ? show(io, x) : _brm_show_prefix(io, x, prefix, outer; left)
end
# A bare symbol argument is a name as written (a `|ID|`, an address slot).
_brm_show_operand(io::IO, x::Symbol, _outer::Int; left::Bool=false) = print(io, x)
# The whole dimension, `state[:, 1]`, as written.
_brm_show_operand(io::IO, ::Colon, _outer::Int; left::Bool=false) = print(io, ":")
# A literal vector of model values prints as written: the components of
# `MixtureModel([Normal(mu1, s), Normal(mu2, s)], w)`.
function _brm_show_operand(io::IO, x::AbstractVector, _outer::Int; left::Bool=false)
    any(entry -> entry isa Union{ExprColumn,NamedColumn}, x) || return show(io, x)
    print(io, "[")
    for (i, entry) in enumerate(x)
        i == 1 || print(io, ", ")
        _brm_show_operand(io, entry, 0)
    end
    print(io, "]")
end
_brm_show_operand(io::IO, x::Real, outer::Int; left::Bool=false) =
    _brm_show_number(io, x, outer, left)
function _brm_show_number(io::IO, x::Real, outer::Int, left::Bool)
    parens = x < 0 && _brm_prefix_parens(outer, left)
    parens && print(io, "(")
    show(io, x)
    parens && print(io, ")")
end
# A dot call in a predictor formula would broadcast over the formula column
# itself while the builder binds the data.
Base.Broadcast.broadcastable(x::Union{NamedColumn,ExprColumn}) = error(
    "@brm: `.` broadcasting over the formula column `", x isa NamedColumn ? name(x) : x,
    "` while the model is built. A formula call already applies per row: write ",
    "`log(x)`, not `log.(x)`. A value computed once from whole columns, such as ",
    "a mean, is declared `name = constant(mean(log.(x)))`.")

# A class block's marker prints as RKPPL spells the row form: `eachrow(eta)`.
Base.show(io::IO, x::ExprColumn{typeof(_brm_class_logits)}) = begin
    print(io, "eachrow(")
    _brm_show_operand(io, only(getargs(x)), 0)
    print(io, ")")
end

# The class-block predictor a response reads, or `nothing`.
_brm_class_block_ref(@nospecialize(_)) = nothing
function _brm_class_block_ref(rhs::ExprColumn)
    isdefined(@__MODULE__, :CategoricalLogit) && getf(rhs) === CategoricalLogit ||
        return nothing
    args = getargs(rhs)
    length(args) == 1 && only(args) isa ExprColumn{typeof(_brm_class_logits)} ||
        return nothing
    ref = only(getargs(only(args)))
    ref isa NamedColumn ? name(ref) : nothing
end

"""
    _brm_class_blocks(brmi) -> Dict{Symbol,Symbol}

The class-block predictors of `brmi`, each mapped to the `CategoricalLogit`
response that reads it (`_brm_class_logits`).
"""
Base.@nospecializeinfer function _brm_class_blocks(@nospecialize(brmi::BRMI))
    blocks = Dict{Symbol,Symbol}()
    for (key, value) in pairs(brmi.operations)
        value isa NamedColumn || continue
        op = parent(value)
        op isa ExprColumn && getf(op) === (~) || continue
        predictor = _brm_class_block_ref(last(getargs(op, 2)))
        predictor === nothing || (blocks[predictor] = key)
    end
    blocks
end

# A constant prints as it was written; its bound inputs are an implementation
# detail of `constant(expr)`.
Base.show(io::IO, x::ExprColumn{typeof(constant)}) =
    print(io, "constant(", first(getargs(x)).expression, ")")
# Index and field access on a model value print as written, `field[sk]` and
# `state.total`, not as the calls they lower to (`getindex(field, sk)`).
Base.show(io::IO, x::ExprColumn{typeof(getindex)}) = begin
    value, indices... = getargs(x)
    _brm_show_operand(io, value, typemax(Int))
    print(io, "[")
    for (i, index) in enumerate(indices)
        i == 1 || print(io, ", ")
        _brm_show_operand(io, index, 0)
    end
    print(io, "]")
end
Base.show(io::IO, x::ExprColumn{typeof(getproperty)}) = begin
    value, field = getargs(x)
    _brm_show_operand(io, value, typemax(Int))
    print(io, ".", field.value)
end
Base.show(io::IO, x::ExprColumn) = begin
    op = _brm_infix_symbol(x)
    isnothing(op) || return _brm_show_infix(io, x, op, typemax(Int))
    prefix = _brm_prefix_symbol(x)
    isnothing(prefix) || return _brm_show_prefix(io, x, prefix, 0)
    _brm_is_postfix_adjoint(x) && return _brm_show_postfix_adjoint(io, x)
    _brm_show_call(io, x)
end
# `v'` is Julia's `adjoint(v)` and prints postfix, as written; its operand is
# parenthesized unless it is a name, a call or an index (`(a .* v)'`).
function _brm_is_postfix_adjoint(x::ExprColumn)
    f = getf(x)
    f isa _BRMJuliaCall && (f = f.f)
    f === adjoint && length(getargs(x)) == 1 && isempty(getkwargs(x)) && !_brm_is_dotted(x)
end
function _brm_show_postfix_adjoint(io::IO, x::ExprColumn)
    _brm_show_operand(io, only(getargs(x)), typemax(Int))
    print(io, "'")
end

function _brm_show_call(io::IO, x::ExprColumn; dotted=false)
    _show_call_head(io, getf(x))
    print(io, dotted || _brm_is_dotted(x) ? ".(" : "(")
    for (i, arg) in enumerate(getargs(x))
        i == 1 || print(io, ", ")
        shared = _brm_is_shared(x, i)
        shared && print(io, "Ref(")
        if !shared && _brm_is_dotted(x) && _brm_is_law_list(arg)
            # One list of laws per entry, as written.
            print(io, "vcat.(")
            for (j, law) in enumerate(arg)
                j == 1 || print(io, ", ")
                _brm_show_operand(io, law, 0)
            end
            print(io, ")")
        else
            _brm_show_operand(io, arg, 0)
        end
        shared && print(io, ")")
    end
    _brm_show_keywords(io, x)
    print(io, ")")
end
# Restore the positional value before any ordinary keywords.
function _brm_show_keywords(io::IO, x::ExprColumn)
    positional = _brm_positional_keyword(x)
    kwargs = getkwargs(x)
    if positional !== nothing
        print(io, positional === :discrimination ? ", nothing, " : ", ")
        shared = positional === :discrimination && _brm_is_shared(x, 5)
        shared && print(io, "Ref(")
        _brm_show_keyword_value(io, kwargs[positional])
        shared && print(io, ")")
    end
    first = true
    for (key, value) in pairs(kwargs)
        key === positional && continue
        print(io, first ? "; " : ", ", key, "=")
        _brm_show_keyword_value(io, value)
        first = false
    end
end
# A keyword's Symbol value is a literal, as in `extrapolate=:clamp`: a name
# written as a keyword value is bound like any other read and is never stored
# as a Symbol, so the value keeps its colon and re-parses to the same keyword.
_brm_show_keyword_value(io::IO, x) = _brm_show_operand(io, x, 0)
_brm_show_keyword_value(io::IO, x::Symbol) = show(io, x)
# The element law of a declared vector or matrix prints as the model wrote it,
# `Normal.(log.(m), s)`. One a program built, which records no spelling, prints
# broadcast at every depth.
_brm_show_element_law(io::IO, law) =
    _brm_is_dotted(law) ? _show_bare(io, law) : _brm_show_dotted(io, law)
# The element law of a declared vector prints broadcast, as written:
# `Normal.(0.0, w_scale; lower=0.0)`, `truncated.(Normal.(0.0, 1.0), 0.0, 2.0)`.
_brm_show_dotted(io::IO, x) = _brm_show_operand(io, x, 0)
function _brm_show_dotted(io::IO, x::ExprColumn)
    prefix = _brm_prefix_symbol(x)
    if !isnothing(prefix)
        print(io, prefix)
        arg = only(getargs(x))
        arg isa ExprColumn || return _brm_show_operand(io, arg, typemax(Int))
        print(io, "(")
        _brm_show_dotted(io, arg)
        return print(io, ")")
    end
    op = _brm_infix_symbol(x)
    if !isnothing(op)
        print(io, "(")
        for (i, arg) in enumerate(getargs(x))
            i == 1 || print(io, " .", op, " ")
            _brm_show_dotted(io, arg)
        end
        return print(io, ")")
    end
    _show_call_head(io, getf(x))
    print(io, ".(")
    for (i, arg) in enumerate(getargs(x))
        i == 1 || print(io, ", ")
        _brm_show_dotted(io, arg)
    end
    _brm_show_keywords(io, x)
    print(io, ")")
end
# A resolved call head prints as the name the user wrote. Julia prints a
# type/callable binding module-qualified unless it is visible from the
# display context, so a docs build (whose `Main` never imports
# `Distributions`) would render `Distributions.Normal` next to authoring
# surface that says `Normal`. The binding is already resolved, so the module
# prefix is noise, not information — print the bare name.
_show_call_head(io::IO, f) = print(io, f)
_show_call_head(io::IO, f::Union{Function,DataType,UnionAll}) =
    print(io, _brm_exported_name(f))
_show_call_head(io::IO, g::GlobalRef) = print(io, g.name)
_show_call_head(io::IO, call::_BRMJuliaCall) = _show_call_head(io, call.f)
function _show_call_head(io::IO, call::_BRMBroadcastCall)
    if call.head isa Union{Symbol,Expr,GlobalRef}
        Base.show_unquoted(io, call.head)
    else
        _show_call_head(io, call.f)
    end
    print(io, ".")
end
# Julia names a value by its own name, so a family BRM exports under an alias
# would print as a name the model never wrote and BRM does not export:
# `LocationScale` is Distributions' `AffineDistribution`, `Categorical` its
# `DiscreteNonParametric`. A value prints as the name BRM exports it by.
function _brm_exported_name(f)
    exports = names(@__MODULE__)
    own = Base.nameof(f)
    own in exports && return own
    for name in exports
        isdefined(@__MODULE__, name) && getfield(@__MODULE__, name) === f && return name
    end
    own
end
# A prior address prints the way it is written: the parameter head with its
# slots (`sd(:, p)`, `cor(:, p)`, `simplex(mu, mo1(x))`, `effect(mu, a & b)`),
# inverting `_prior_address`, and wrapped in `optional(...)` when marked.
Base.show(io::IO, x::ExprColumn{typeof(effect)}) = begin
    optional = get(getkwargs(x), :optional, false) === true
    optional && print(io, "optional(")
    head, slots = _prior_address_spelling(collect(Symbol, getargs(x)))
    print(io, head, "(")
    join(io, (_prior_slot_spelling(io, slot) for slot in slots), ", ")
    print(io, ")")
    optional && print(io, ")")
end
const _TERM_PRIOR_CLASS_HEAD = Dict(class => head for (head, class) in pairs(_TERM_PRIOR_HEAD_CLASS))
function _prior_address_spelling(address::Vector{Symbol})
    class = first(address)
    if class in (:sd, :ranef)
        predictor = length(address) >= 3 ? address[3] : _EFFECT_COLON
        return class, length(address) == 4 ?
            [predictor, address[2], address[4]] : [predictor, address[2]]
    elseif class === :cor
        return :cor, [length(address) >= 3 ? address[3] : _EFFECT_COLON, address[2]]
    elseif class === :term_sd
        return :sd, [address[3], address[2], address[4:end]...]
    elseif haskey(_TERM_PRIOR_CLASS_HEAD, class)
        return _TERM_PRIOR_CLASS_HEAD[class], [address[3], address[2], address[4:end]...]
    end
    :effect, address
end
_prior_slot_spelling(io::IO, slot::Symbol) =
    _is_interaction_key(slot) ?
        join((_brm_shown_name(io, operand) for operand in _interaction_key_operands(slot)), " & ") :
    _is_term_key(slot) ? replace(string(slot), "," => ", ") : string(_brm_shown_name(io, slot))

Base.show(io::IO, x::MultiMembershipTerm) = begin
    print(io, "mm(")
    join(io, getfield(x, :groups), ", ")
    weights = getfield(x, :weights)
    isnothing(weights) || (print(io, "; weights=("); join(io, weights, ", "); print(io, ")"))
    getfield(x, :normalize) || print(io, isnothing(weights) ? "; normalize=false" : ", normalize=false")
    print(io, ")")
end
Base.show(io::IO, x::NamedColumn) = print(io, _brm_shown_name(io, name(x)))
Base.show(io::IO, x::JointResponseColumn) = begin
    getfield(x, :impute) && print(io, "mi(")
    print(io, "[")
    for (i, n) in enumerate(joint_response_names(x))
        i == 1 || print(io, ", ")
        print(io, n)
    end
    print(io, "]")
    getfield(x, :impute) && print(io, ")")
end

end
