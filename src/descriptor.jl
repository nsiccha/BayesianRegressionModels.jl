# ==============================================================================
# descriptor.jl — ONE authoritative executable semantic model descriptor.
#
# A `@brm` block is already the authoritative declaration of a model. Until now
# a consumer that wanted to *mount* that model — render a form, offer
# fit/predict, address the draws, label a coefficient — had to assemble the
# answer from six different places:
#
#   * a hand-kept formula string / display name,
#   * `outcomes` / `linear_predictors` / `predictors` / `grouping_factors`
#     (introspection.jl) for the model shape,
#   * `generative_plan` (sbimpl.jl) for what BRM actually emitted,
#   * `popcoefnames` for coefficient labels,
#   * `data_columns` + `sb.preproc` for which dataframe columns are needed,
#   * and StanBlocks for the executable half.
#
# `brm_descriptor` collapses all six into one value derived from the single
# declaration. Nothing here is a second source of truth: every field is read
# off the `GenerativePlan` (which is itself read off the emitted SLIC body) or
# off StanBlocks' own `stan_descriptor`. The two compose BY NAME, and every
# place the correspondence can fail is an explicit, loud failure rather than a
# guess — see "Failing closed" below.
#
# Division of labour with StanBlocks (stanblocks-use §30):
#   StanBlocks' `ModelDescriptor` reports STAN-level structure — the data
#   block, the parameter/TP/GQ outputs, and which operations the traced program
#   supports. It deliberately does not know "this is a random effect", "this
#   column was z-scaled", "this coefficient is the slope on `x`".
#   Those are BRM concepts, and they are what this layer adds.
# ==============================================================================

# ---- inputs -----------------------------------------------------------------

"""
    BRMInput

One entry of the emitted Stan data block, with its BRM provenance attached.

The first eight fields mirror StanBlocks' `ModelInput` (stanblocks-use §30) —
`name`, `type` (the Stan center type), `size` (the declared size *expressions*,
not values), `constraints`, and the four flags:

- `observed` — the model conditions on this input (it is the LHS of a `~`).
- `held_out` — this input is cv-marked, so its likelihood contribution is
  dropped and it re-draws in generated quantities.
- `derived` — this input is another input's declared *size* (`y_n` for
  `vector[y_n] y`). Re-binding `y` re-derives it; never ask a user for it.
- `inlined` — folded into the generated source, never reaches the data JSON.

The last two are BRM's addition — the **schema link** back to the dataframe:

- `column` — the dataframe column this Stan input was built from, or `nothing`
  when it has no single raw column (a design matrix, a level count, a size).
- `transform` — the BRM preprocessing kind applied on the way (`:zscale`,
  `:center`, `:standardize`, `:factor`, `:mo`, `:spline`, `:gp`, `:hsgp`,
  `:static`, `:group_index`, `:ranef_factor_dummy`, `:multi_membership`, `:kernel_subject_count`,
  `:kernel_ragged`, `:axis_extent`, `:declared_extent`, `:prior_constant`,
  `:family_by_code`, `:protect`, `:constant`),
  or `nothing` when the column is passed through untransformed. A
  `name = constant(expr)` input has `transform = :constant` and no `column`:
  replay keeps its fitted value, so a column only `expr` reads is not part of
  the replay schema `brm_columns`.

`column`/`transform` are read from the plan's `preproc` record and the BRMI's
own data columns — they are never inferred from the input's *name*.
The fitted constants of a `center`/`zscale`/`standardize` input are
[`brm_transform_constants`](@ref)'s, which also covers `mi(...)` inputs whose
transformed value is computed inside the model.
"""
struct BRMInput
    name::Symbol
    type::Symbol
    size::Tuple
    constraints::NamedTuple
    observed::Bool
    held_out::Bool
    derived::Bool
    inlined::Bool
    column::Union{Nothing,Symbol}
    transform::Union{Nothing,Symbol}
end

# ---- outputs ----------------------------------------------------------------

"""
    BRMOutput

One thing the compiled model produces, with its BRM meaning attached.

Fields `name` … `source` mirror StanBlocks' `ModelOutput` (stanblocks-use §30):
`kind` is `:parameter` / `:transformed_parameter` / `:generated_quantity`, and
`generative` is `:posterior` / `:draw` / `:pointwise_loglik` / `:derived` with
`source` naming the observation a `:draw` or `:pointwise_loglik` belongs to.

BRM adds:

- `role` — what this output *means in the formula*:

  | role | what it is |
  | --- | --- |
  | `:population_effect` | a `popefs` block — the population-level design and its coefficients |
  | `:random_effect` | a `ranef_*` block and its internals |
  | `:group_block` | a `kernel(...)` / `plate` result and everything declared per cell |
  | `:parameter` | an ordinary declared prior (`sigma ~ Exponential(1)`) |
  | `:linear_predictor` | a formula linear predictor (`mu ~ 1 + x + (1\\|g)`) — an assignment, so no `~` declaration binds it. A linked declaration `f(x) ~ …` (`log(CL) ~ …`, `logit(p) ~ …`) gives the bare `x` on the response scale, `x = inverse(f)(η)`, not the link-scale η: apply the link to its draws (`log.(CL)`) for η |
  | `:posterior_predictive` | a predictive draw of an observation; for a response that holds observed and `missing` entries (a replay continuing an `AR1Normal` series), its completed series: the observed values, and a draw at each `missing` entry |
  | `:replicate` | the whole new draw (`<y>_gen`) of a response whose `:posterior_predictive` carrier is its completed series |
  | `:covariate_draw` | the selected modeled covariate value consumed by later operations |
  | `:pointwise_loglik` | an observation's per-element log-likelihood |
  | `:membership` | a `MixtureModel` response's `n x K` matrix of per-row component-membership probabilities (`<response>_membership`); `source` and `logical` name the response, `labels` the components, so it is addressed as `logical=<response>, role=:membership`. On an RKBRMI, `brm_output(rk, <response>; role=:membership)` describes the same matrix with `kind = :replayed`: no fit writes it, and `brm_output_draws(rk, draws, names; …)` computes it from unconstrained draws |
  | `:stan_derived` | a Stan-level output no BRM declaration owns |
  | `:component_value` | on an RKBRMI only: a value of one component call, from `brm_output(rk, <value>; submodel=…)`. `name` is the graph value that holds it and `member` the entry of a keyed record member |

- `declaration` — the `GenerativeDeclaration` this output came from, or
  `nothing` for `:linear_predictor` / `:stan_derived`. Its twelve fields
  (family, dimension, constraints, the verbatim expression, …) are documented
  on [`GenerativeDeclaration`](@ref); reach for them instead of re-parsing.
  An output whose `name` differs from `declaration.target` is one of that
  block's *internals* (`pop_mu_beta_pop` under `pop_mu`).
- `logical` — the BRM-level quantity whose value this emitted Stan output
  physically carries, or `nothing` for an internal. It is narrower than
  `declaration`: `pop_mu_beta_pop` belongs to the `pop_mu` declaration but is
  one of its internals, so it carries no logical target. For a `kernel(...)`
  cell value, `logical == :qt_loc` accompanies an emitted `name` such as
  `:pk_loc_qt_loc`; consumers keep the logical identity while addressing
  BridgeStan through the emitted name.

  **Every named value a `kernel(...)` cell assigns carries one too** — no
  annotation. The author bound the name and the value is in every posterior
  draw, so it is addressable by that name:

  ```julia
  pk_loc ~ kernel(t, dv, qt_y, log_CL, qt_base) do ts, yy, qy, lCL, qbase
      conc   = exp(-exp(lCL) .* ts)
      qt_loc = qbase .+ slope .* conc     # a cell value, not an observation
      qy ~ normal(qt_loc, qt_sigma)
      conc                                 # the RETURN
  end

  brm_output(d, :qt_loc)     # BRMOutput(name = :pk_loc_qt_loc,
                             #           logical = :qt_loc, role = :group_block, …)
  brm_output(d, :conc)       # the same cell's other named value
  brm_output(d, :pk_loc)     # the collected return
  ```

  Cell values are ordinary `:group_block` outputs of the plate declaration and
  compose with `brm_outputs` / `brm_output_coordinates` / `segments` like any
  other; their emitted `name` stays compiler-owned and unparsed. Only a
  top-level `name = ...` counts: a slice parameter is an argument (address the
  positional it came from), and an in-cell `~` is an observation (addressable
  through its own column's twins, below).

  Two consequences are deliberate. **Scratch is addressable too** — `CL =
  exp(lCL)` gives `logical == :CL` — so `brm_outputs(d)` is wider than the set
  of quantities an author would call primary. And **two cells may name a value
  the same thing**; both are claimed, `brm_output(d, :mu)` then refuses and
  names the candidates with their owners, and `brm_outputs(d; logical=:mu)`
  returns both for selection on `declaration.target`. That is the same
  one-logical-many-carriers contract an observation's two twins already use;
  the model still builds and unambiguous names still resolve directly.

  A formula-authored top-level `=` assignment is claimed the same
  unconditional way, under its own name: `qt_scale = sqrt((1 - r2_qt) * V)`
  gives `logical == :qt_scale` (role stays `:stan_derived`) whenever the
  assignment survives to a posterior-draw carrier. Data-folded assignments
  never reach the outputs so they stay unclaimed, and an emitted name an
  earlier claim already owns keeps its existing logical.

  ⚠ **A predictive twin is not a substitute for the location it was drawn
  from.** In the model above `qt_y_gen` is `normal_..._rng(qt_loc, qt_sigma)` —
  noise ADDED — so it answers a different question than `qt_loc` does.

  For a predictive or pointwise-loglik twin it is StanBlocks' `source` — the
  OBSERVED QUANTITY — which is not always a declaration target. A top-level
  `y .~ Normal.(mu, sigma)` gives `y_gen` `logical == :y`, where `:y` is also the
  declaration; a plate-nested `yy ~ normal(...)` over column `dv` gives
  `dv_gen` `logical == :dv`, where the declaration is the cell-local `yy` and
  `:dv` is a data column. Both twins of one observation share it, so
  [`brm_output`](@ref) needs `role=` to pick between them.
- `labels` — per-element labels when BRM can name them (population
  coefficients, via [`popcoefnames`](@ref)), otherwise `nothing`. A UI that
  would otherwise print `beta_pop.1`, `beta_pop.2` can print `x`, `g`.
- `segments` — group boundaries for a RAGGED quantity, carried through from
  StanBlocks' `ModelOutput.segments`, otherwise `nothing`. Group `g` occupies
  `segments[g-1]+1 : segments[g]` (with `segments[0] ≡ 0`) *within this
  output's element order*. Predictive outputs have one value per element;
  an aggregate `:pointwise_loglik` instead has one value per group, while
  its `segments` still describes the response's element grouping. The ends
  do not partition that aggregate likelihood's columns. For predictive
  draws, [`brm_output_tree`](@ref) keeps element positions aligned with
  values even when the supplied constrained names are permuted.
- `component` — which part of a random-effect block, or of a population,
  categorical or structured-term block (second table), this output is, or
  `nothing` for an output that belongs to no such block. Every
  `:random_effect` output of a StanBlocks (`SBBRMI`) descriptor has one, and
  so does a block's scale when it is its own statement (a known-value block's
  sampled scales, an exact total block's scale). A sum-to-zero block
  (`s2z_groups`, role `:s2z_effect`) carries `nothing`:

  | component | what it is |
  | --- | --- |
  | `:scale` | the per-margin between-group SDs `tau` (per stratum for a stratified `gr(g, by=b)` block), sampled or derived (R2D2) |
  | `:log_scale` | the sampled log SD of a scalar `(1 \\| g)` block, whose SD is `exp(log_scale)` |
  | `:correlation_cholesky` | the Cholesky factor `L` of the correlation matrix (`L L'`), per stratum for a stratified block |
  | `:standardized` | the standardized draw the effects are scaled from (`effects = diag(tau) L z`), including an intercept drawn conditionally in replay |
  | `:effects` | the per-level effects on the link scale — under `centered_groups` the sampled coordinate itself |
  | `:contribution` | the per-row values the block adds to its linear predictor |
  | `:mixing_weight` | a Student-t block's per-level mixing weight |
  | `:conditional_moments` | per-level conditional mean and SD of a standardized Gaussian intercept in a measurement-conditioned replay |
  | `:level_scale`, `:level_correlation_cholesky` | a stratified block's stratum `tau` and `L`, gathered per level |
  | `:auxiliary` | an intermediate of the block's construction that is none of the above: a value StanBlocks hoists out of the block's plate (a centred block's covariance factor `diag(tau) L`), the permuted factor and onion draws of an omitted response's completion |

  The block is the output's `declaration.target` — the `binding` that
  [`brm_ranef_draws`](@ref) and [`ranef_blocks`](@ref) report — and its
  margins are `brm_ranef_draws`' `margins`, so posterior coordinates group and
  label by block and component without reading an emitted name:

  ```julia
  for o in brm_outputs(d; role=:random_effect, component=:scale)
      o.declaration.target, brm_output_coordinates(o, constrained_names)
  end
  ```

  The parts of a population, categorical or structured-term block. A term
  part's name is the `parameter=` [`brm_term_coordinates`](@ref) takes for
  it:

  | component | what it is |
  | --- | --- |
  | `:coefficients` | the population coefficient vector (`labels` names its elements) |
  | `:contrasts` / `:cell_means` | a categorical predictor's K-1 treatment contrasts, or the cell means of an intercept-free predictor's first factor |
  | `:contribution` | the per-row value a population or categorical block adds to its linear predictor |
  | `:length_scale`, `:sd`, `:basis_weights`, `:simplex`, `:ar`, `:innovations`, `:mixing`, `:structured`, `:unstructured`, `:effects`, the hyper-predictor roles | the term parameter of that name (`hsgp`; `mo`/`mo1`; `dar`/`rw`/`cdar`; `car`). A grouped `hsgp(...; by=g)`'s per-group weights are `:basis_weights` too, though `brm_term_coordinates` does not address them |
  | `:value` | the term's own per-row value (`hsgp`, `mo1`, `dar`, `rw`, `cdar`, `car`) |
  | `:auxiliary` | any other internal of these blocks: an `mo` design column, a horseshoe's scales, an `hsgp` spectral density |

  `s`, `t2`, `gp`, `me`, `ar` and `interval_censored` terms have no public
  parameter roles, and neither do an R2D2 prior's `R²` and simplex: their
  outputs carry `predictors` (and `term`) but no component.
- `dims` — the shape of the output's value (`()` for a scalar): StanBlocks'
  `ModelOutput.dims`, its declared size evaluated against the bound data,
  composite sizes and transformed-data values included. `prod(dims)` is the
  number of names BridgeStan lists for the output, and a one-size square
  matrix has both axes (`cholesky_factor_corr[K]` reports `(K, K)`), so
  `dims` and `size` need not have the same length. A categorical predictor's
  contrast or cell-mean width from its frozen level set cross-checks it. It
  is `nothing` for a hand-assembled output and under a StanBlocks that
  publishes no `dims`; BRM needs StanBlocks `f175dd6` or later, where `dims`
  is the value shape. A `0` marks a carrier with no elements — a
  one-level treatment factor's contrasts, a one-level ordinal outcome's
  thresholds — which BridgeStan lists under no name, so
  [`brm_output_coordinates`](@ref) returns `Int[]` for it.
- `predictors` — the formula linear predictors whose terms own this output,
  by their public names (`:Vc` for `log(Vc) ~ …`), in formula order, or `()`
  for an output no formula term owns (an ordinary prior such as `sigma`, an
  observation's twins, a plate cell's values, a `:stan_derived`
  intermediate). It covers the population block and its prior (R2D2,
  horseshoe), every categorical and structured term, every random-effect
  block, exact-total and S2Z blocks, and the predictor's own value. A block
  that terms of several predictors own lists every one of them: a shared
  `(… | p | g)` block and a joint `sd(:, p) ~ r2d2(...)` budget, split per
  margin through [`brm_ranef_draws`](@ref)' `margins`. A `reference_scale=`
  the author declared stays the author's.
- `term` — the formula term this output belongs to, in the address the
  per-term queries take, or `nothing`. A categorical block's is its column as
  written (`:g` for `factor(g; ref=3)`, the `coefficient=` of
  [`brm_population_effect_coordinates`](@ref)); a structured term's is its
  term label (`:hsgp_t`, `:mo_dose`, `:rw_mu_t`, `Symbol("s(x)")`, the `term=`
  of [`brm_term_coordinates`](@ref)). The population coefficient vector and
  random-effect blocks carry `nothing`: their elements are addressed by
  `labels`, and by block and component.

  So every posterior coordinate groups by predictor and labels by term and
  part without reading an emitted name, and the address resolves back to the
  output:

  ```julia
  for o in brm_outputs(d; predictor=:mu, kind=:parameter)
      if o.component in (:contrasts, :cell_means)
          brm_population_effect_coordinates(d, :mu, constrained_names;
                                            coefficient=o.term)  # .output === o
      elseif !isnothing(o.term) && o.component !== :auxiliary
          brm_term_coordinates(d, :mu, constrained_names;
                               term=o.term, parameter=o.component)
      end
  end
  ```

`role` is derived from the declaration, never from the output's name — a user
variable may legitimately be called `beta_pop` or end in `_gen`.
"""
struct BRMOutput
    name::Symbol
    kind::Symbol
    type::Symbol
    size::Tuple
    constraints::NamedTuple
    generative::Symbol
    source::Union{Nothing,Symbol}
    role::Symbol
    declaration::Union{Nothing,GenerativeDeclaration}
    logical::Union{Nothing,Symbol}
    labels::Union{Nothing,Vector{Symbol}}
    segments::Union{Nothing,Vector{Int}}
    component::Union{Nothing,Symbol}
    dims::Union{Nothing,Tuple{Vararg{Int}}}
    predictors::Tuple{Vararg{Symbol}}
    term::Union{Nothing,Symbol}
    # A labelled member of a collection shares a physical carrier with its
    # peers. Select its outer plate entry, its range of nested readings, or
    # the explicit positions of an interleaved observation.
    member::Union{Nothing,Int,UnitRange{Int},Vector{Int}}
end
BRMOutput(name, kind, type, size, constraints, generative, source, role,
          declaration, logical, labels, segments, component, dims, predictors, term) =
    BRMOutput(name, kind, type, size, constraints, generative, source, role,
              declaration, logical, labels, segments, component, dims, predictors, term, nothing)

# Preserve the earlier positional constructors for downstream code that creates
# display-only BRMOutput values. `segments`, `logical`, `component`, `dims`,
# `predictors` and `term` are appended rather than inserted precisely so those
# calls keep compiling; `brm_descriptor` assigns `component`
# (`_brm_ranef_components`), then `dims` (`_brm_output_dims`), then the
# address fields and the population-level `component`s
# (`_brm_output_addresses`) in its last passes.
BRMOutput(name, kind, type, size, constraints, generative, source, role,
          declaration, logical, labels, segments, component, dims) =
    BRMOutput(name, kind, type, size, constraints, generative, source, role,
              declaration, logical, labels, segments, component, dims, (), nothing)
BRMOutput(name, kind, type, size, constraints, generative, source, role,
          declaration, logical, labels, segments, component) =
    BRMOutput(name, kind, type, size, constraints, generative, source, role,
              declaration, logical, labels, segments, component, nothing)
BRMOutput(name, kind, type, size, constraints, generative, source, role,
          declaration, logical, labels, segments) =
    BRMOutput(name, kind, type, size, constraints, generative, source, role,
              declaration, logical, labels, segments, nothing)
BRMOutput(name, kind, type, size, constraints, generative, source, role,
          declaration, logical, labels) =
    BRMOutput(name, kind, type, size, constraints, generative, source, role,
              declaration, logical, labels, nothing)
BRMOutput(name, kind, type, size, constraints, generative, source, role,
          declaration, labels) =
    BRMOutput(name, kind, type, size, constraints, generative, source, role,
              declaration, nothing, labels, nothing)

# ---- operations -------------------------------------------------------------

"""
    BRMOperation

One executable operation the declaration supports. Operations are **derived**,
never listed: each appears exactly when the model actually supports it, so a
consumer can render one button per operation without maintaining its own list
and without rendering a button that will fail.

- `name` / `title` — the identifier and a human label.
- `inputs` — the names this operation needs. **Read `origin` to know which
  namespace they live in**: `:stan` operations take Stan data keys (the
  neither-derived-nor-inlined subset), `:brm` operations take *dataframe
  columns*.
- `outputs` — the descriptor output names it produces (empty when it produces
  a new descriptor or the Stan source rather than draws).
- `origin` — `:stan` (delegated to StanBlocks' `stan_execute`), `:brm`
  (BRM-level: replay the declaration on new data), or `:override` (supplied by
  the consumer through `brm_descriptor(...; operations=…)`).
- `run` — the callable `brm_execute` invokes, `(descriptor; kwargs...) -> result`.

See [`brm_descriptor`](@ref) for the derivation table and the extension points.
"""
struct BRMOperation
    name::Symbol
    title::String
    inputs::Tuple{Vararg{Symbol}}
    outputs::Tuple{Vararg{Symbol}}
    origin::Symbol
    run::Any
end

# ---- highlighted Stan definitions ------------------------------------------

"""
    BRMHighlight

One caller-selected Stan definition to feature when presenting a
[`BRMDescriptor`](@ref).

- `name` is the stable definition name resolved by StanBlocks.
- `caption` is optional presentation text supplied by the caller.
- `definition` is StanBlocks' authoritative definition descriptor, including
  its emitted source and direct dependency links.
- `closure` is that definition plus its exact transitive included dependencies
  in StanBlocks' authoritative emission order.

BRM never copies or parses the generated Stan source to construct either.

Pass symbols, `name => caption` pairs and/or [`brm_highlight`](@ref) specs
through the ordered `highlights=` keyword of [`brm_descriptor`](@ref). The full executable definition inventory
remains available on `d.stan.definitions`; `d.highlights` is only the selected,
ordered presentation layer.
"""
struct BRMHighlight{D}
    name::Symbol
    caption::Union{Nothing,String}
    # `D` is StanBlocks' `ModelDefinition`; BRM names no StanBlocks type here,
    # so the descriptor types stay BRM's when StanBlocks is not loaded. (A
    # comment between a docstring and its definition detaches the docstring.)
    definition::D
    closure::Tuple{Vararg{D}}
end

"""
    BRMHighlightSpec

One requested highlight, before it is resolved against a model's Stan
definitions. Build one with [`brm_highlight`](@ref); `brm_descriptor`
normalizes every `highlights=` entry to this form.

- `name` / `caption` — as for [`BRMHighlight`](@ref).
- `signature` — the exact emitted Stan signature to select among overloads, or
  `nothing` for a name that must resolve uniquely.
- `optional` — when `true`, a program that defines no Stan function of this
  name skips the entry instead of raising.

`d.highlight_specs` keeps the descriptor's requests in order, with each
resolved entry's signature filled in. `:replay` and `:reprocess` re-resolve
them against the new program, so an optional entry absent from one fit is
highlighted again on a replay that defines it.
"""
struct BRMHighlightSpec
    name::Symbol
    caption::Union{Nothing,String}
    signature::Union{Nothing,String}
    optional::Bool
end

"""
    brm_highlight(name, caption=nothing; optional=false) -> BRMHighlightSpec

A `highlights=` entry for [`brm_descriptor`](@ref). It mixes freely with bare
names and `name => caption` pairs, which are required entries.

With `optional=true` the entry is skipped when the fitted program defines no
Stan function named `name`, for example a likelihood helper that only a
conditioned response emits. A required entry still raises on an absent name,
so a misspelt required name never disappears silently. A name selected twice
raises whether or not either entry is optional.

```julia
d = brm_descriptor(sb; highlights=(
    :pk_recurrence => "PK recurrence cell",
    brm_highlight(:response_category_lpmfs, "Ordinal response model"; optional=true),
))
```
"""
brm_highlight(name::Union{Symbol,AbstractString},
              caption::Union{Nothing,AbstractString}=nothing;
              optional::Bool=false) =
    BRMHighlightSpec(Symbol(name), isnothing(caption) ? nothing : String(caption),
                     nothing, optional)

# ---- consumer @slic submodels -----------------------------------------------

"""
    BRMSubmodel

One consumer-authored StanBlocks `@slic` submodel that the emitted model
inlines, such as the value a `_sb_submodel_rhs!` hook emits for
`log_F ~ bioav_emax(op_log_dose)`. `d.submodels` lists them in emission order,
including submodels called from inside another submodel or a plate cell.
BRM's own building blocks (population effects, random effects, HSGP terms,
configured prior templates) are not consumer submodels and are not listed.

- `name` — the Julia binding the submodel value is defined under
  (`:_sb_bioav_emax`), or `nothing` when the value has no module binding (an
  unnamed `Base.merge` configuration).
- `model` — the submodel value from the plan's retained snapshot: a
  `StanBlocks.SlicModel`, or a `StanBlocks.SubmodelFn` for a named
  `@slic f(args...) = body` submodel function.
- `target` — the left-hand side the submodel is called for (`:log_F`).
- `path` — the enclosing plate results and submodel targets, outermost first.
  `(path..., target)` is the call's address for `submodel=`.
- `parent` — the index in `d.submodels` of the enclosing submodel, or `nothing`
  when the model body calls it.
- `trigger` — the formula statement that produced the call, rendered from the
  parsed declaration (`"log_F ~ bioav_emax(op_log_dose)"`), or `nothing` for a
  call that no top-level formula statement names (one inside a plate cell or
  another submodel).
- `declaration` — the call site, `target ~ <submodel>(...)`, as a
  [`GenerativeDeclaration`](@ref).
- `inputs` — the call site's keyword bindings, `declaration.keywords`. A named
  submodel function takes its inputs positionally, in `declaration.arguments`.
- `declarations` — the submodel's own `~` statements, with targets and
  contexts relative to the submodel body.
- `outputs` — the [`BRMOutput`](@ref)s the call owns: its parameters and its
  deterministic internals. Outputs of a nested submodel belong to that
  submodel's own entry. The call's returned value (`target` itself) is not
  included. Their emitted names are compiler-owned; resolve one value the body
  binds with `brm_output(d, name; submodel=target)` (or
  `brm_output_coordinates` with the same keyword), never by building a name.
  A record member that observes its own field (`entry.y[s] .~ …`) also lists
  that field's predictive and log-likelihood carriers, with `logical` the
  field name and the member's own elements selected.
- `source` — the submodel body as Julia prints the value BRM lowers, one
  statement per line. It is derived from the model that runs, so it cannot
  drift from it; author comments and alignment are not kept. `nothing` for a
  named submodel function, whose body is selected by dispatch at trace time
  (its `declarations` are then empty too).

`source` is a display listing of one submodel. It is not a re-evaluable export
of the emitted model.
"""
struct BRMSubmodel
    name::Union{Nothing,Symbol}
    model::Any
    target::Union{Symbol,Int}
    path::Tuple
    parent::Union{Nothing,Int}
    trigger::Union{Nothing,String}
    declaration::GenerativeDeclaration
    inputs::NamedTuple
    declarations::Tuple{Vararg{GenerativeDeclaration}}
    outputs::Tuple{Vararg{BRMOutput}}
    source::Union{Nothing,String}
    native_path::Tuple{Vararg{Symbol}}
end
BRMSubmodel(name, model, target, path, parent, trigger, declaration, inputs,
            declarations, outputs, source) = BRMSubmodel(name, model, target, path,
    parent, trigger, declaration, inputs, declarations, outputs, source, (path..., target))

# ---- the descriptor ---------------------------------------------------------

"""
    BRMDescriptor

The one authoritative, executable, reflectable value for a `@brm` declaration.
Construct with [`brm_descriptor`](@ref).

| field | what it is |
| --- | --- |
| `id` | stable content identity — StanBlocks' descriptor id, the hash of the generated Stan source, which is also the key `instantiate` caches the compiled artifact under. Stable across processes; independent of `name` |
| `name` | informational label (`name=` at construction, else the plan's own) |
| `formula` | the canonical rendering of the parsed declaration (`show` of the `BRMI`). Not the literal characters you typed — it is *derived* from the declaration, so unlike a hand-kept `formula_src` string it cannot drift from the model that runs |
| `plan` | the [`GenerativePlan`](@ref) — every emitted `~` site, in order |
| `stan` | StanBlocks' `ModelDescriptor` for the same model, if you need the Stan-level view verbatim |
| `highlights` | ordered caller-selected [`BRMHighlight`](@ref)s, resolved by stable name against `stan.definitions`; the full included-definition inventory remains on `stan`. An optional entry ([`brm_highlight`](@ref)) the program does not define is absent here |
| `inputs` | `Tuple` of [`BRMInput`](@ref) — the data block plus its dataframe provenance |
| `outputs` | `Tuple` of [`BRMOutput`](@ref) — everything the model produces, with BRM roles |
| `operations` | `Tuple` of [`BRMOperation`](@ref) — derived, not listed |
| `columns` | the dataframe columns the declaration reads. **This is the schema** a form should collect for a replay |
| `unpredictable` | observation targets whose predictive draw the emitted Stan program does **not** produce. Empty in the ordinary case; see below |
| `submodels` | `Tuple` of [`BRMSubmodel`](@ref) — the consumer `@slic` submodels the emitted model inlines, in emission order, with their call site, own declarations and outputs, and derived source |
| `highlight_specs` | `Tuple` of [`BRMHighlightSpec`](@ref) — every requested highlight in order, resolved ones with their signature filled in; replay operations re-resolve these |

`brm_columns(d)`, `brm_operation(d, name)`, `brm_execute(d, name; …)` are the
accessors.
"""
struct BRMDescriptor{P,S}
    id::String
    name::Symbol
    formula::String
    plan::P
    stan::S
    highlights::Tuple{Vararg{BRMHighlight}}
    inputs::Tuple{Vararg{BRMInput}}
    outputs::Tuple{Vararg{BRMOutput}}
    operations::Tuple{Vararg{BRMOperation}}
    columns::Tuple{Vararg{Symbol}}
    unpredictable::Tuple{Vararg{Symbol}}
    submodels::Tuple{Vararg{BRMSubmodel}}
    highlight_specs::Tuple{Vararg{BRMHighlightSpec}}
end

# The positional constructor without the two trailing fields keeps compiling for
# code that assembles a descriptor by hand; such a descriptor lists no
# submodels and records its resolved highlights as required requests.
BRMDescriptor(id, name, formula, plan, stan, highlights, inputs, outputs,
              operations, columns, unpredictable) =
    BRMDescriptor(id, name, formula, plan, stan, highlights, inputs, outputs,
                  operations, columns, unpredictable, (),
                  Tuple(BRMHighlightSpec(h.name, h.caption, h.definition.signature, false)
                        for h in highlights))

# ---- role derivation --------------------------------------------------------

# The BRM meaning of a `:prior` declaration, from the family BRM emitted. These
# are BRM's own submodel names (sbimpl.jl) — a closed set we own, not a guess
# about user code.
_brm_declaration_role(d::GenerativeDeclaration, bindings=nothing) = begin
    if !isnothing(bindings)
        binding = get(bindings, d.target, nothing)
        isnothing(binding) || return binding.role
    end
    d.role === :observation && return :observation
    # A non-empty `context` means the declaration lives INSIDE a plate cell —
    # a per-group parameter of a `kernel(...)` block, whatever its family.
    # Formula-declared BSV is emitted by the ordinary top-level `ranef_*`
    # declarations and therefore keeps its `:random_effect` role. Only values
    # declared by the plate cell itself belong to this `:group_block` context.
    isempty(d.context) || return :group_block
    f = d.family
    f isa Symbol || return :parameter
    # `_popefs_coefs` / `_popefs_normal_coefs` are the `normal_id_glm` fusion's
    # coefficient-returning siblings (sbimpl.jl) — same block, same
    # `beta_pop`, so the same role and the same `popcoefnames` labels.
    f in (:popefs, :_popefs_normal, :_popefs_coefs, :_popefs_normal_coefs,
          :_popefs_classes, :_popefs_classes_normal) &&
        return :population_effect
    startswith(String(f), "ranef") && return :random_effect
    f === :plate && return :group_block
    :parameter
end

# The sampled correlation factor and scales of a marginalized `|ID|` block
# (src/sb_marginal_ranef.jl) are top-level statements that its carrier reads by
# keyword; the carrier, not they, holds the group index.
_brm_marginal_hyperparameter(d::GenerativeDeclaration, bindings) = begin
    binding = get(bindings, d.target, nothing)
    !isnothing(binding) && hasproperty(binding, :marginal_of) &&
        !haskey(d.keywords, :group_idx)
end

# ---- schema: which dataframe column does this Stan input come from? ---------

# A preproc record names its source either directly (a column NAME Symbol, for
# factor/mo/spline) or as an axis-name tuple (gp/hsgp), or as a column-node tree
# (zscale/center/standardize and
# the protect/implicit-fn fallback). Walk the tree to its single data leaf; a
# tree touching several columns has no single source column, and we say so
# rather than picking one.
_brm_raw_column(x::Symbol) = x
_brm_raw_column(x::NamedColumn) = _brm_raw_column_inner(x, parent(x))
_brm_raw_column_inner(x, ::DataColumn) = name(x)
_brm_raw_column_inner(_x, _) = nothing
_brm_raw_column(x::ExprColumn) = begin
    found = Symbol[]
    for a in getargs(x)
        c = _brm_raw_column(a)
        isnothing(c) || push!(found, c)
    end
    unique!(found)
    length(found) == 1 ? only(found) : nothing
end
_brm_raw_column(x::Tuple) = begin
    found = unique(Symbol[c for a in x for c in (_brm_raw_column(a),) if !isnothing(c)])
    length(found) == 1 ? only(found) : nothing
end
_brm_raw_column(_) = nothing

# Most records name their source column(s) in `raw_ref`. An exact-total basis
# (`total_A_<lp>`, and the S2Z `s2z_B_<lp>`) and its per-group design
# (`total_W_<lp>`) instead record the linear predictor they decompose — a model
# value, not a dataframe column.
_brm_preproc_column(e::PreprocEntry) = _brm_preproc_column(Val(e.kind), e.raw_ref)
_brm_preproc_column(::Val, raw_ref) = _brm_raw_column(raw_ref)
_brm_preproc_column(::Val{:total_basis}, _) = nothing
_brm_preproc_column(::Val{:total_group_design}, _) = nothing
# A replay keeps a declared length unless it refits, so its fields are optional.
_brm_preproc_column(::Val{:declared_extent}, _) = nothing
# So does it with the constants of a prior; the record names their parameter.
_brm_preproc_column(::Val{:prior_constant}, _) = nothing

# The dataframe columns an observation's `data_source` key holds. A plain
# response IS its column. A joint response names its member columns. A
# response a `kernel(...)` positional reads as `ragged(y, g, …)` (what `@plate`
# lowers a cell's `y[rows[i]]` to) is gathered from its flat column `y` into a
# derived key such as `kernel_<cell>_y_ragged`, which no dataframe has.
_brm_response_columns(source, ::Nothing) = (source,)
_brm_response_columns(source, e::PreprocEntry) =
    _brm_response_columns(source, Val(e.kind), e.raw_ref)
_brm_response_columns(source, ::Val, _) = (source,)
_brm_response_columns(_, ::Val{:joint_response}, raw_ref) = Symbol.(raw_ref)
_brm_response_columns(_, ::Val{:joint_missing_response}, raw_ref) = Symbol.(raw_ref)
_brm_response_columns(_, ::Val{:kernel_ragged}, raw_ref) = (first(raw_ref),)

function _brm_input_schema(plan, key::Symbol, df_columns)
    e = get(plan.preproc, key, nothing)
    isnothing(e) || return (_brm_preproc_column(e), e.kind)
    key in df_columns && return (key, nothing)
    (nothing, nothing)
end

# ---- construction -----------------------------------------------------------

_brm_plan_of(plan::GenerativePlan) = plan
_brm_plan_of(sb::SBBRMI) = generative_plan(sb)

# Backend-neutral identity presented by every descriptor. Concrete adapters
# add emitted coordinates, but the declaration remains the semantic source.
_brm_descriptor_formula(brmi::BRMI) = sprint(show, brmi)
function _brm_descriptor_semantics(brmi::BRMI)
    program = _brm_prepare_program(brmi)
    roles = Dict{Symbol,Symbol}()
    for operation in program.operations
        role = operation.role === :predictor ? :linear_predictor :
               operation.role === :observation ? :observation :
               operation.role === :parameter ? :parameter : operation.role
        roles[operation.name] = role
    end
    # Raw dataframe schema only. Backend context may also contain synthetic
    # dimensions and joint-response carriers; those remain backend inputs and
    # must never become columns a replay form asks the user to provide.
    (; program, roles,
       columns=Tuple(sort!(collect(Symbol, data_columns(brmi)))))
end

# The formula-owned population address space. `block` is derived FORWARDS with
# the same helper sbimpl uses to emit the design, so an inert `log_Vc` predictor
# and a linked `log(Vc)` predictor never become indistinguishable through name
# parsing. Keep this as a vector: duplicate public logical predictors must stay
# observable to the fail-closed query below rather than being overwritten by a
# Dict constructor.
_brm_population_effect_entries(brmi) = [
    (; logical=l.name,
       block=Symbol(:pop_, _brm_lp_emitted_name(l.name, l.link_lhs_fn)),
       link=l.link_lhs_fn)
    for l in linear_predictors(brmi)
    if !_brm_is_prior_declaration(brmi, l.name)
]

function _brm_is_joint_covariance_factor(brmi, name::Symbol)
    haskey(brmi.operations, name) || return false
    value = brmi.operations[name]
    value isa NamedColumn || return false
    op = parent(value)
    op isa ExprColumn && getf(op) === (~) || return false
    _, rhs = getargs(op, 2)
    rhs isa ExprColumn && getf(rhs) === LKJCovarianceFactor
end

_brm_joint_covariance_factors(brmi) = Symbol[
    l.name for l in linear_predictors(brmi)
    if _brm_is_joint_covariance_factor(brmi, l.name)]

_brm_highlight_spec(x::Union{Symbol,AbstractString}) =
    BRMHighlightSpec(Symbol(x), nothing, nothing, false)
_brm_highlight_spec(x::Pair{<:Union{Symbol,AbstractString}}) =
    BRMHighlightSpec(Symbol(first(x)), isnothing(last(x)) ? nothing : String(last(x)),
                     nothing, false)
_brm_highlight_spec(x::BRMHighlight) =
    BRMHighlightSpec(x.name, x.caption, x.definition.signature, false)
_brm_highlight_spec(x::BRMHighlightSpec) = x
_brm_highlight_spec(x) = error(
    "brm_descriptor: each `highlights` entry must be a definition name, a " *
    "`name => caption` pair, a `brm_highlight(...)` spec, or a BRMHighlight; " *
    "got $(repr(x)).")


_brm_consumer_submodel(_) = false


_brm_same_submodel(a, b) = a === b

_brm_submodel_name(head::Symbol, _value) = head
_brm_submodel_name(head::GlobalRef, _value) = head.name
_brm_submodel_name(_head, value) = _brm_bound_submodel_name(value)

_brm_bound_submodel_name(_value) = nothing


_brm_submodel_source(_) = nothing


_brm_submodel_declarations(_model, _inputs) = ()

function _brm_submodels(plan, outputs, stan)
    entries = NamedTuple[]
    components = Dict(call.path => call.definition for call in _brm_component_records(plan.parent))
    function visit!(declaration, scope, path, parent_index, root, trigger, stack)
        model = _brmd_binding(declaration.family, scope)
        _brm_consumer_submodel(model) || return nothing
        any(m -> _brm_same_submodel(m, model), stack) && error(
            "brm_descriptor: submodel `$(declaration.family)` calls itself.")
        inputs = declaration.keywords
        own = _brm_submodel_declarations(model, inputs)
        component = get(components, (path..., declaration.target), nothing)
        component_name = component === nothing ?
            _brm_submodel_name(declaration.family, model) : component.name
        push!(entries, (; name=component_name, model,
                          target=declaration.target, path, parent=parent_index, root,
                          trigger, declaration, inputs, declarations=own,
                          source=_brm_submodel_source(model)))
        index = length(entries)
        for inner in own
            visit!(inner, model.mod, (path..., declaration.target, inner.context...),
                   index, root, nothing, (stack..., model))
        end
        nothing
    end
    brmi = plan.parent
    scope = plan.model.mod
    for declaration in plan.declarations
        _brm_consumer_submodel(_brmd_binding(declaration.family, scope)) || continue
        trigger = isempty(declaration.context) &&
                  haskey(brmi.operations, declaration.target) ?
            sprint(_show_top, declaration.target,
                   parent(brmi.operations[declaration.target])) : nothing
        visit!(declaration, scope, declaration.context, nothing, declaration, trigger, ())
    end
    # `_brm_owner` already attributes every output under a call site's
    # `<target>_` prefix to that top-level declaration (exact names first, so a
    # sibling `<target>_scale ~ ...` keeps its own). Within one call chain an
    # output belongs to the entry with the longest emitted prefix it carries,
    # the same longest-prefix rule, so a nested submodel's outputs are listed
    # only on its own entry. The returned `<target>` carrier matches no
    # `<target>_` prefix, and a predictive or pointwise twin (`source` set)
    # stays with its observation.
    prefixes = [string(join((e.path..., e.target), "_"), "_") for e in entries]
    owned = [BRMOutput[] for _ in entries]
    for o in outputs
        isnothing(o.source) && !isnothing(o.declaration) || continue
        name = String(o.name)
        best = nothing
        for (i, e) in enumerate(entries)
            e.root === o.declaration && startswith(name, prefixes[i]) || continue
            (isnothing(best) || length(prefixes[i]) > length(prefixes[best])) && (best = i)
        end
        isnothing(best) || push!(owned[best], o)
    end
    native = Tuple(BRMSubmodel(e.name, e.model, e.target, Tuple(e.path), e.parent, e.trigger,
                      e.declaration, e.inputs, e.declarations, Tuple(owned[i]), e.source)
          for (i, e) in enumerate(entries))
    calls = _brm_call_parts(plan, stan)
    _brm_collection_submodels(native, _brm_collection_paths(brmi), outputs, stan,
                              calls)
end

# ---- the parts of a component call ------------------------------------------
#
# A BRM component call is a model of its own: its formula's population block,
# random-effect blocks and terms emit the same carriers as at model scope,
# inlined under the call's prefix. Each call keeps its own fitted SB plan (one
# per member of a record collection), so its parts are labelled by the passes
# that label the model's, run on that plan against the outputs the parent's
# trace emits under the prefix (snag `brm-descriptor-r-4216e0b0`). A call with
# no recorded fit (an `@slic` submodel, a component inside a `@plate` cell)
# keeps its unlabelled outputs.

# Every component call's fitted SB model, keyed by the call's native path and
# the member's position in its record collection (0 outside a collection).
function _brm_call_fits(plan)
    fits = Dict{Tuple{Tuple,Int},Any}()
    function visit!(preproc, path, member)
        for entry in values(preproc)
            entry.kind === :brm_component || continue
            record = entry.const_
            inner = (path..., record.target)
            fits[(inner, member)] = record.fitted
            visit!(record.fitted.preproc, inner, member)
        end
    end
    visit!(plan.preproc, (), 0)
    for (path, axis) in _brm_collection_paths(plan.parent)
        member_fits = _brm_member_fits(plan.preproc, axis)
        isnothing(member_fits) && continue
        for (member, fit) in enumerate(member_fits)
            fits[(path, member)] = fit
            visit!(fit.preproc, path, member)
        end
    end
    fits
end

# Each call's outputs as the model-scope passes address them in the call's own
# plan, by their emitted name in the parent.
function _brm_call_parts(plan, stan)
    parts = Dict{Tuple{Tuple,Int},Dict{Symbol,BRMOutput}}()
    traces = Dict{Tuple,Any}()
    for ((path, member), fit) in _brm_call_fits(plan)
        trace = get!(() -> _brm_call_trace(stan, path), traces, path)
        isempty(trace.outputs) && continue
        outputs = _brm_call_outputs(_brm_plan_of(fit), trace)
        prefix = string(join(path, "_"), "_")
        parts[(path, member)] = Dict(Symbol(prefix, o.name) => o for o in outputs)
    end
    parts
end

# A call's outputs in its own names, labelled by its own plan from the trace in
# which the call ran.
function _brm_call_outputs(call_plan, trace)
    semantics = _brm_descriptor_semantics(call_plan.parent)
    by_name = Dict(_brm_stan_name(d) => d for d in call_plan.declarations)
    outputs = _brm_declaration_outputs(call_plan, trace, semantics, by_name)
    outputs = _brm_ranef_components(outputs, call_plan, trace)
    outputs = _brm_output_addresses(outputs, call_plan, trace)
    _brm_cell_formula_output_addresses(outputs, call_plan, trace)
end

# An output a call owns, with the part its own plan gives it: its `component`
# and, in the call's own names, its `predictors`, `term` and coefficient
# `labels`. The role stays the one the parent gives it.
function _brm_call_part(o::BRMOutput, parts)
    p = isnothing(parts) ? nothing : get(parts, o.name, nothing)
    isnothing(p) && return o
    BRMOutput(o.name, o.kind, o.type, o.size, o.constraints, o.generative, o.source,
              o.role, o.declaration, o.logical,
              isnothing(o.labels) ? p.labels : o.labels, o.segments,
              isnothing(o.component) ? p.component : o.component, o.dims,
              isempty(o.predictors) ? p.predictors : o.predictors,
              isnothing(o.term) ? p.term : o.term, o.member)
end

# The model-wide outputs carry the component of every part a call owns. Its
# predictors, term and labels name the call's own formula, so they stay on the
# call's `d.submodels` entry, where `submodel=` reads them.
function _brm_call_components(outputs, submodels)
    found = Dict{Symbol,Symbol}()
    for s in submodels, o in s.outputs
        isnothing(o.component) && continue
        get!(found, o.name, o.component) === o.component || error(
            "brm_descriptor: carrier `$(o.name)` is a `$(found[o.name])` in one ",
            "member of its collection and a `$(o.component)` in another.")
    end
    isempty(found) && return outputs
    BRMOutput[isnothing(o.component) && haskey(found, o.name) ?
                  BRMOutput(o.name, o.kind, o.type, o.size, o.constraints, o.generative,
                      o.source, o.role, o.declaration, o.logical, o.labels, o.segments,
                      found[o.name], o.dims, o.predictors, o.term, o.member) : o
              for o in outputs]
end

# The carriers of the record fields a collection's members observe themselves,
# as in `record.y[s] .~ Normal.(loc[s], scale)` inside the member's own plate.
# Every member of one emitted collection shares the field's `_gen` and
# `_likelihood` twins. The result holds, per member, `(; port, output)` with
# `output` selecting that member's elements under the authored field name.
# `d.submodels` and `brm_description` both read members' observations here.
function _brm_member_observations(axis, outputs, stan)
    emitted = Dict(o.name => o for o in stan.outputs)
    observed = [NamedTuple[] for _ in axis.keys]
    for (field, port) in pairs(axis.ports), o in outputs
        o.logical === port.column && !isnothing(o.source) || continue
        ends = _brm_member_twin_ends(emitted[o.name])
        for j in eachindex(axis.keys)
            output = BRMOutput(o.name, o.kind, o.type, o.size, o.constraints, o.generative,
                o.source, o.role, o.declaration, field, o.labels, o.segments, o.component,
                o.dims, o.predictors, o.term,
                isnothing(ends) ? j : _brm_member_segment(ends, j))
            push!(observed[j], (; port, output))
        end
    end
    observed
end

# Each member's last element in a twin of a ragged response, or `nothing` when
# every member has one entry of its own. `groups` ends each member's vectors
# and `segments` each vector's readings; without `groups` a member is a vector.
# A draw has one element per reading. A log density has the elements its
# declaration gives it, which is one per vector for `record.y[s] .~ law`.
function _brm_member_twin_ends(o)
    isnothing(o.segments) && return nothing
    vectors = isnothing(o.groups) ? collect(eachindex(o.segments)) : o.groups
    readings = [v == 0 ? 0 : o.segments[v] for v in vectors]
    o.generative === :pointwise_loglik || return readings
    per, entries = _brm_loglik_layout(o)
    ends = entries .* (per === :reading ? readings : per === :vector ? vectors :
                       eachindex(vectors))
    last(ends) == only(o.dims) || error(
        "brm_descriptor: log-likelihood output `$(o.name)` holds $(only(o.dims)) values, but " *
        "its members' layout accounts for $(last(ends)).")
    ends
end

function _brm_collection_submodels(native, axes, all_outputs, stan, calls=Dict())
    isempty(axes) && return Tuple(BRMSubmodel(e.name, e.model, e.target, e.path, e.parent,
        e.trigger, e.declaration, e.inputs, e.declarations,
        Tuple(_brm_call_part(o, get(calls, (e.native_path, 0), nothing)) for o in e.outputs),
        e.source, e.native_path) for e in native)
    entries = BRMSubmodel[]
    indices = Dict{Tuple,Int}()
    observations = Dict(path => _brm_member_observations(axis, all_outputs, stan)
                        for (path, axis) in axes)
    # Each outer group ends at a subject index. Translate it to the number
    # of readings through that subject, including a possible empty first group.
    reading_ends = Dict(o.name => [s == 0 ? 0 : o.segments[s] for s in o.groups]
                        for o in stan.outputs if !isnothing(o.groups))
    for (i, entry) in enumerate(native)
        path = entry.native_path
        axis = length(path) < 2 ? nothing : get(axes, path[1:2], nothing)
        if isnothing(axis)
            parent = isnothing(entry.parent) ? nothing : indices[(entry.parent, nothing)]
            parts = get(calls, (path, 0), nothing)
            push!(entries, BRMSubmodel(entry.name, entry.model, entry.target, entry.path, parent,
                entry.trigger, entry.declaration, entry.inputs, entry.declarations,
                Tuple(_brm_call_part(o, parts) for o in entry.outputs), entry.source, path))
            indices[(i, nothing)] = length(entries)
        else
            for (j, key) in enumerate(axis.keys)
                address = (axis.collection, key, path[3:end]...)
                parent = isnothing(entry.parent) ? nothing : indices[(entry.parent, key)]
                parts = get(calls, (path, j), nothing)
                outputs = BRMOutput[
                    _brm_call_part(BRMOutput(o.name, o.kind, o.type, o.size, o.constraints,
                        o.generative, o.source, o.role, o.declaration, o.logical, o.labels,
                        o.segments, o.component, o.dims, o.predictors, o.term,
                        haskey(reading_ends, o.name) ? _brm_member_segment(reading_ends[o.name], j) : j),
                        parts)
                    for o in entry.outputs]
                path == axis.path && append!(outputs, (x.output for x in observations[path][j]))
                push!(entries, BRMSubmodel(entry.name, entry.model, last(address), Base.front(address),
                    parent, entry.trigger, entry.declaration, entry.inputs, entry.declarations,
                    Tuple(outputs), entry.source, path))
                indices[(i, key)] = length(entries)
            end
        end
    end
    Tuple(entries)
end

# The Stan identifier a declaration resolves to.
#
# At top level that is the target itself. Inside a plate the emitted name is
# the context joined with the target — `kernel_z` declared in the `pred` cell
# becomes the Stan parameter `pred_kernel_z`. That is the same join BRM already
# uses to build a declaration's `draw`, so it is a rule we own, not a guess.
_brm_stan_name(d::GenerativeDeclaration) =
    isempty(d.context) ? d.target : Symbol(join((d.context..., d.target), "_"))

# Which Stan output does a declaration own?
#
# StanBlocks inlines a called submodel under its binding name: `pop_mu ~
# popefs(; X=X_mu)` yields the transformed parameter `pop_mu` (the submodel's
# return) AND the submodel's own internals prefixed with it
# (`pop_mu_beta_pop`, `pop_mu_n_covariates`). So a declaration owns its exact
# resolved name plus everything under `<resolved>_`.
#
# Resolution order, most authoritative first:
#   1. StanBlocks' own `source` link (a `_gen` / `_likelihood` twin). Never
#      parse the suffix ourselves — `source` is the authoritative answer.
#   2. exact name match against a declaration target,
#   3. the LONGEST `<target>_` prefix (nested submodels then resolve to the
#      innermost declaration that owns them, not an outer one).
function _brm_owner(o, by_name, targets)
    isnothing(o.source) || return get(by_name, o.source, nothing)
    haskey(by_name, o.name) && return by_name[o.name]
    best = nothing
    s = String(o.name)
    for t in targets
        p = String(t) * "_"
        startswith(s, p) || continue
        (isnothing(best) || length(String(t)) > length(String(best))) && (best = t)
    end
    isnothing(best) ? nothing : by_name[best]
end

# Find the emitted Stan outputs referenced by a traced logical binding. This
# walks StanBlocks' traced expression graph, not rendered identifiers: a ragged
# plate result is a compile-time `RaggedVector(mem, ends)` view, and only `mem`
# is a posterior-producing descriptor output. Cell locals do not occur in that
# binding even though `_brm_owner` correctly assigns them to the same plate
# declaration.
_brm_output_leaves!(found, x::Symbol, candidates) =
    x in candidates && push!(found, x)

_brm_output_leaves!(found, x::Expr, candidates) =
    foreach(a -> _brm_output_leaves!(found, a, candidates), x.args)
_brm_output_leaves!(found, x::Tuple, candidates) =
    foreach(a -> _brm_output_leaves!(found, a, candidates), x)
_brm_output_leaves!(_found, _x, _candidates) = nothing

# Every named value a `kernel(...)` cell assigns: plate target => value names.
#
# Read from the BRM DECLARATION, not recovered from the emitted program. There
# is nothing to recover there: the emitted plate call carries only StanBlocks'
# own `outer=` keyword, and the promoted carrier's name is compiler-owned —
# exactly the name a consumer is forbidden to parse, and the reason this exists.
#
# The authored cell of every `target ~ kernel(cell, ...)` statement: the name it
# declares, the cell's statements, and the module scope they resolve in. An
# operation is a `NamedColumn` over a `~` `ExprColumn`, whose second argument is
# the RHS term.
function _brm_kernel_cell_bodies(brmi)
    cells = @NamedTuple{target::Symbol, stmts::Vector{Any}, scope::Any}[]
    for (target, op_nc) in pairs(brmi.operations)
        op = _as_expr_column(parent(op_nc)); isnothing(op) && continue
        getf(op) === (~) || continue
        _, rhs_raw = getargs(op, 2)
        rhs = _as_expr_column(rhs_raw); isnothing(rhs) && continue
        getf(rhs) === kernel || continue
        args = getargs(rhs)
        isempty(args) && continue
        lam = _brm_inline_expr(first(args))
        (lam isa Expr && length(lam.args) >= 2) || continue
        body = lam.args[2]
        stmts = Meta.isexpr(body, :block) ? body.args : Any[body]
        push!(cells, (; target, stmts, scope=_brm_inline_scope(first(args))))
    end
    cells
end

# A cell value IS a named BRM-level quantity: the author bound it, and it is
# saved in every posterior draw. Nothing extra is required to say so, which is
# why this reads the body rather than an annotation (decision `1tpze5q`).
# Top-level `name = ...` only — a slice parameter is an argument, and an in-cell
# `~` is an observation already addressable through its own column's twins.
function _brm_kernel_cell_values(brmi)
    cells = Pair{Symbol,Vector{Symbol}}[]
    for (; target, stmts, scope) in _brm_kernel_cell_bodies(brmi)
        # `unique` because a cell may rebind one name; both assignments are the
        # same binding downstream, so it is one quantity, claimed once.
        # A cell may bind the SAME name as its collected plate result. The
        # annotated `@plate for` lowering does exactly that for `loc[i] = ...`
        # when later statements in that cell read `loc[i]`: the inner `loc` is
        # the value those statements use,
        # while the outer declaration already exposes the collected `loc`.
        # Do not claim the promoted inner carrier a second time under the same
        # logical name; it would make `brm_output(d, :loc)` spuriously
        # ambiguous even though both carriers hold the same authored value.
        names = unique!(Symbol[s.args[1] for s in stmts
                               if Meta.isexpr(s, :(=)) && s.args[1] isa Symbol &&
                                  s.args[1] !== target])
        # A latent in total coordinates is a cell local bound to the mapped
        # coordinates (cell_total_coordinates.jl).
        for (name, kind) in _brm_cell_total_latents(stmts, scope)
            name in names || push!(names, name)
            # Only the stick frame emits this transformed parameter. Its
            # per-cell values let brm_start invert the map at the given start.
            _brm_is_simplex_bijection(kind) && push!(names, _brm_stick_concentration_name(name))
        end
        # The shifted geometry's excess is a sampled-value transform used by
        # the cell itself and by the inverse for `brm_start`. Its difference
        # from the completed values gives the current bounds, even when live.
        for name in keys(_brm_cell_total_latents(stmts, scope;
                lower_bounded_only=true))
            push!(names, Symbol(name, :_shares_excess))
        end
        isempty(names) || push!(cells, target => names)
    end
    cells
end

# Formula-authored top-level `lhs = rhs` bindings (`qt_scale = ...`), keyed by
# the bound name. Mirrors `_brm_kernel_cell_values`, but top-level: one formula
# namespace, so keys are already unique and no cell/target join applies.
function _brm_top_level_assignments(brmi)
    names = Symbol[]
    for (target, op_nc) in pairs(brmi.operations)
        op = _as_expr_column(parent(op_nc)); isnothing(op) && continue
        getf(op) === assign || continue
        push!(names, target)
    end
    names
end

# The emitted carriers of the program binding `resolved`, among `owned`. Two
# shapes, one rule: a scalar per-cell value is emitted under its resolved name
# directly, while a per-cell VECTOR is promoted to plate memory and only the
# traced binding names the promoted carrier. `output_names` / `model_names` are
# the program's output and binding names, passed in so a caller resolving many
# names builds them once.
function _brm_binding_carriers(stan, output_names, model_names, resolved::Symbol, owned)
    found = Set{Symbol}()
    if resolved in output_names
        push!(found, resolved)
    elseif resolved in model_names
        _brm_output_leaves!(found, stan.model[resolved], owned)
    end
    found
end

function _brm_logical_outputs(stan, by_name, targets, cell_values,
                              formula_predictors, top_assignments, preproc)
    logical = Dict{Symbol,Symbol}()
    output_names = Set{Symbol}(o.name for o in stan.outputs)
    model_names = Set{Symbol}(keys(stan.model))

    # One assignment point, so every branch below gets the same conflict check.
    # Assigning directly would let a second claim silently overwrite the first,
    # which is precisely the ambiguity this error exists to refuse.
    claim! = (emitted, target) -> begin
        if haskey(logical, emitted) && logical[emitted] !== target
            error(
                "brm_descriptor: emitted output `$emitted` carries two logical " *
                "targets (`$(logical[emitted])` and `$target`). The traced " *
                "model is ambiguous; give the declarations distinct results.")
        end
        logical[emitted] = target
    end

    # StanBlocks' `source` link IS the logical identity of a predictive or
    # pointwise-loglik twin, and it is authoritative — the same link
    # `_brm_owner` trusts first. Resolve on it DIRECTLY rather than through a
    # declaration, because the observed quantity is not always a declaration:
    #
    #   y ~ Normal(mu, sigma)            ->  `y_gen.source === :y`, and `:y` IS
    #                                        a declaration target.
    #
    #   pred ~ kernel(dose, dv, ...) do dd, yy, ls
    #       yy ~ normal(mu, sigma)       ->  `dv_gen.source === :dv`, but the
    #   end                                  declaration is the CELL-LOCAL `yy`
    #                                        (context `(:pred,)`), and `:dv` is
    #                                        a data COLUMN, not a target.
    #
    # Keying off declarations covered only the first shape, so every
    # plate-nested observation's predictive carrier had no logical target at
    # all — which is exactly why a consumer had to filter
    # `descriptor.stan.outputs` and hardcode the emitter-owned `_gen` suffix.
    #
    # Both twins of one observation share a logical target; `role`
    # (`:posterior_predictive` vs `:pointwise_loglik`) separates them, so the
    # query takes `role` to disambiguate.
    for o in stan.outputs
        isnothing(o.source) && continue
        # A ragged kernel positional is gathered into a derived data key before
        # StanBlocks sees it. Its generated twins correctly source that key,
        # while BRM's public response remains the original flat column.
        entry = get(preproc, o.source, nothing)
        decl = get(by_name, o.source, nothing)
        source = if entry isa PreprocEntry && entry.kind === :kernel_ragged &&
                    !entry.const_.is_lp
            first(entry.raw_ref)
        elseif decl isa GenerativeDeclaration && decl.role === :observation &&
               isnothing(decl.data_source) && !isempty(decl.context)
            # StanBlocks sources an omitted cell's twin at the plate-qualified
            # stem; BRM's public response is the cell declaration's target.
            decl.target
        else
            o.source
        end
        claim!(o.name, source)
    end

    # A formula-level linear predictor is not a declaration: sbimpl emits it
    # from an `=` assignment after combining the population and group blocks.
    # Its public formula name is nevertheless stable and is already the exact
    # rule used below to assign `role = :linear_predictor`. Claim that same
    # output here so role-qualified posterior lookup does not require a
    # consumer to fall back to the emitter-owned Stan name.
    for logical in formula_predictors
        logical in output_names && claim!(logical, logical)
    end

    # The outputs one declaration owns, and the emitted carriers a BRM-side name
    # resolves to within them (`_brm_binding_carriers`). The cell-value pass
    # below applies the same rule to a different name.
    owned_by = decl -> Set{Symbol}(o.name for o in stan.outputs
                                   if _brm_owner(o, by_name, targets) === decl)
    carriers = (resolved, owned) ->
        _brm_binding_carriers(stan, output_names, model_names, resolved, owned)

    # Unbound observations whose `<stem>_gen` twin the program emits resolve
    # through the twin — already claimed via its `source` link above — exactly
    # as a fitted observation does. The twin is detected WITHOUT parsing the
    # emitter-owned suffix: it is the `:draw` output StanBlocks sources at the
    # declaration's resolved name (the same `draw_sources` rule the descriptor
    # body uses). Unbound observations without a twin keep the bare-target
    # claim below.
    twin_sources = Set{Symbol}(o.source for o in stan.outputs
                               if o.generative === :draw && !isnothing(o.source))
    for (resolved, decl) in by_name
        # Bound observations resolve via their twins' `source` link above, so
        # they are skipped here. So are twinned unbound observations (response
        # omitted, twin emitted): claiming the bare forward-simulated carrier
        # too would leave `brm_output(...; role=:posterior_predictive)` spanning
        # two carriers that share a role. Twinless unbound observations claim
        # the bare `decl.target` carrier as before.
        if decl.role === :observation && !isnothing(decl.data_source)
            continue
        end
        if decl.role === :observation &&
           (decl.target in twin_sources || resolved in twin_sources)
            continue
        end
        owned = owned_by(decl)
        isempty(owned) && continue
        foreach(emitted -> claim!(emitted, decl.target), carriers(resolved, owned))
    end

    # ---- named `kernel(...)` cell values ------------------------------------
    #
    # A named deterministic cell value is OWNED by the plate declaration but
    # never occurs in its RETURN binding, so the loop above cannot reach it. It
    # has a binding of its own, though — the same context join BRM already owns
    # (`_brm_stan_name`) — so it resolves through exactly the rule above, with no
    # new naming convention and no compiler-owned suffix parsed on either side.
    #
    # Claimed unconditionally (decision `1tpze5q`). The author named the value
    # and it is saved in every draw; requiring a second annotation to say so
    # bought nothing but a keyword. Two consequences are deliberate:
    #
    #   * Scratch is addressable too. `CL = exp(lCL)` becomes `logical = :CL`.
    #     Nothing resolves to the wrong carrier; `brm_outputs(d)` is simply wider
    #     than the set of quantities an author would call primary.
    #   * Two cells may give a value the SAME name (`mu` in a PK cell and a PD
    #     cell). Both are claimed, and `brm_output(d, :mu)` then refuses and
    #     names the candidates with their owners — the descriptor's existing
    #     one-logical-many-carriers contract, the same one an observation's two
    #     twins already use. It is NOT a construction failure: the model builds,
    #     `brm_outputs(d; logical=:mu)` returns both, and every unambiguous name
    #     around them still resolves directly.
    #
    # A cell value shadowing an existing model binding cannot reach here at all:
    # StanBlocks' plate tracing refuses it (`AssertionError: name ∉ keys(info)`).
    for (target, locals) in cell_values
        decl = get(by_name, target, nothing)
        isnothing(decl) && continue
        owned = owned_by(decl)
        for lc in locals
            # An empty result is not an error: the compiler may legitimately
            # decline to promote a value (folded away, loop-invariant). Under an
            # unconditional rule that is an ordinary cell, not a failed request,
            # so it stays unclaimed rather than raising on every model.
            foreach(emitted -> claim!(emitted, lc), carriers(Symbol(target, "_", lc), owned))
        end
    end

    # ---- formula-authored top-level `=` assignments -------------------------
    #
    # A deterministic top-level assignment (`qt_scale = sqrt((1 - r2_qt) * V)`)
    # is author-named and saved in every posterior draw, exactly like a named
    # cell value — so it is claimed the same unconditional way, under its own
    # name (decision `1l2im4z`). Three guards keep the rule honest:
    #
    # * Only posterior-draw carriers (`:parameter` / `:transformed_parameter` /
    #   `:generated_quantity`): a data-folded assignment never reaches the
    #   outputs, and a transformed-data carrier must never pose as
    #   posterior-addressable.
    # * Never clobber: twins, predictors, declarations, and cells claim first,
    #   so an emitted name they already own keeps its existing logical — every
    #   previously-describing model keeps describing.
    # * An assignment the compiler declines to emit stays unclaimed rather
    #   than raising, like a folded-away cell value.
    kinds = Dict{Symbol,Symbol}(o.name => o.kind for o in stan.outputs)
    for name in top_assignments
        name in output_names || continue
        get(kinds, name, nothing) in
            (:parameter, :transformed_parameter, :generated_quantity) || continue
        haskey(logical, name) && continue
        claim!(name, name)
    end
    logical
end

# Indices of the SINGLE output that physically carries a formula quantity's
# constrained draws for a declaration, among `outputs` matching `pred`.
#
# In an ordinary fit that carrier is a sampled `:parameter`; in an unconditioned
# program (the same model with the response column omitted from the data)
# StanBlocks re-draws the same quantity from its prior into generated quantities
# under the SAME constrained name (the `_rng` companions), so its kind is
# `:generated_quantity`. Both
# physically hold the quantity's constrained draws and are addressable against
# BridgeStan's constrained names.
#
# The `:parameter` carrier is PREFERRED: the GQ carrier is used only when NO
# sampled carrier matches `pred`. So a fit is byte-for-byte unchanged (the
# sampled carrier still wins), and if a future prior-draw companion ever emits a
# GQ twin BESIDE a sampled parameter, the sampled one is still selected — the
# label attach does not strip a valid fitted carrier's labels and a fitted
# coordinate query does not start failing on the twin. A genuine `:parameter`
# ambiguity (two sampled carriers) is preserved for the caller's own
# `length(...) == 1` fail-closed check, because the GQ fallback fires only on an
# EMPTY parameter match and so cannot mask it. A `:transformed_parameter` (a
# derived value such as a fused `mu`, or an R2D2 `tau`) is deliberately NOT a
# draw carrier here — those are matched by exact carrier name where addressed —
# which keeps the population/categorical/term single-carrier guarantee intact.
function _brm_carrier_indices(outputs, pred, preferred=:parameter)
    idx = findall(o -> pred(o) && o.kind === preferred, outputs)
    isempty(idx) || return idx
    findall(o -> pred(o) && o.kind === :generated_quantity, outputs)
end

# A finished descriptor stores its outputs in a tuple. Scanning by index keeps
# the compiled lookup reusable when the next model has a different output count.
Base.@nospecializeinfer function _brm_carrier_indices(
        @nospecialize(outputs::Tuple{Vararg{BRMOutput}}), pred::F, preferred=:parameter) where {F}
    indices = Int[]
    for kind in (preferred, :generated_quantity)
        for i in eachindex(outputs)
            output = outputs[i]
            pred(output) && output.kind === kind && push!(indices, i)
        end
        isempty(indices) || break
    end
    indices
end

# Term roles that name a derived value of the term (a transformed parameter, as
# `:value` is) rather than a draw carrier, matched by exact carrier name: a
# `car` term's per-area `:effects`. A prior program re-draws it as a generated
# quantity.
_brm_term_derived_roles(_f) = ()
_brm_term_derived_roles(::typeof(car)) = (:effects,)
function _brm_term_role_indices(outputs, f, role, pred)
    preferred = role in _brm_term_derived_roles(f) ? :transformed_parameter : :parameter
    _brm_carrier_indices(outputs, pred, preferred)
end

# Attach coefficient labels to the population block's coefficient vector.
#
# `popefs` (sbimpl.jl) declares exactly ONE parameter, `beta_pop`, so within a
# population block the coefficient vector is the unique draw carrier (a sampled
# `:parameter` in a fit, its `:generated_quantity` re-draw in a prior program).
# Labelling that one is unambiguous; if a future `popefs` ever grew a second
# such carrier the uniqueness check fails and nothing is labelled, rather than
# the wrong output being labelled — a missing label is a plain UI, a wrong label
# is a lie about which covariate a posterior column belongs to.
#
# The labels are the emitted design's own: the binding `pop_<lp>` records its
# columns in `beta_pop` order. A block with no population design, such as a
# factor-only predictor, has no beta_pop labels.
_brm_population_design_columns(bindings, block::Symbol) =
    let binding = get(bindings, block, nothing)
        isnothing(binding) || !hasproperty(binding, :design_columns) ? nothing :
            binding.design_columns
    end

function _brm_population_labels(bindings, block::Symbol)
    columns = _brm_population_design_columns(bindings, block)
    isnothing(columns) ? nothing : _brm_column_labels(columns)
end

# A class block's (`_popefs_classes`) coefficients are its flat carrier
# `pop_<lp>_beta_flat`, column-major: each design column's label once per
# non-reference class, `x[3]` for column `x` in the class of level 3.
_brm_population_classes(bindings, block::Symbol) =
    let binding = get(bindings, block, nothing)
        isnothing(binding) || !hasproperty(binding, :classes) ? nothing : binding.classes
    end
_brm_class_labels(labels, classes) =
    Symbol[Symbol(label, "[", level, "]") for level in classes.levels for label in labels]

function _brm_label_population!(outputs, pop_lp, bindings)
    for (block, lp) in pop_lp
        # The coefficient vector is the block INTERNAL (`pop_<lp>_beta_pop`, whose
        # name differs from the block target); the block RESULT (`pop_<lp>`, name
        # === target) is the linear-predictor value, not a coefficient carrier.
        # `name !== block` is load-bearing for a prior program: there the block
        # result assignment is ALSO emitted as a generated quantity under the
        # same target, so filtering by target alone would match two GQ carriers.
        classes = _brm_population_classes(bindings, block)
        carrier = isnothing(classes) ? (o -> o.name !== block) :
            (o -> o.name === Symbol(block, :_beta_flat))
        idx = _brm_carrier_indices(outputs,
                  o -> o.role === :population_effect && !isnothing(o.declaration) &&
                       o.declaration.target === block && carrier(o))
        length(idx) == 1 || continue
        labels = _brm_population_labels(bindings, block)
        isnothing(labels) && error("brm_descriptor: no fitted design columns for `$lp` " *
            "in population block `$block`. Rebuild the model that produced the draws.")
        isnothing(classes) || (labels = _brm_class_labels(labels, classes))
        o = outputs[idx[1]]
        outputs[idx[1]] = BRMOutput(o.name, o.kind, o.type, o.size, o.constraints,
                                    o.generative, o.source, o.role, o.declaration,
                                    o.logical, labels, o.segments)
    end
    outputs
end

# Ragged group boundaries, read from StanBlocks' `ModelOutput.segments` when the
# pinned StanBlocks emits them. Guarded by `hasproperty` rather than a version
# check: BRM is developed against a moving StanBlocks, and a hard field access
# would turn "your pin predates segments" into a MethodError at descriptor
# construction — i.e. an unrelated model would stop reflecting at all — instead
# of the honest "this consumer has no segment metadata yet".
_brm_output_segments(o) =
    hasproperty(o, :segments) ? getproperty(o, :segments) : nothing


function brm_descriptor(builder::Function, df;
                        mod::Module=@__MODULE__, cv_groups=Set{Symbol}(),
                        centered_groups=Set{Symbol}(),
                        total_groups=(), held_out=(),
                        name::Union{Nothing,Symbol}=nothing,
                        operations=Dict{Symbol,Any}(),
                        titles=Dict{Symbol,String}(),
                        highlights=())
    brm_descriptor(generative_plan(builder, df; mod, cv_groups, centered_groups,
                                   total_groups, held_out);
                   name, operations, titles, highlights)
end

# A term that supplies its own group block may bypass the linear predictor
# emitter. Its missing factor record is intentional.
function _sb_needs_design_record(plan::GenerativePlan, logical::Symbol)
    op = _sb_population_formula(plan.parent, logical; fitted=plan)
    !isnothing(op) && !_sb_group_block_rhs(last(getargs(op, 2)))
end

# The formula with the values this fit bound: every constant and every column
# the model computes is a data field. A constant used only to compute a column
# may have no Stan data field. The formula still holds the value the builder
# recorded.
function _brm_fitted_formula(plan::GenerativePlan; prefix="brm_descriptor")
    scratch = _sb_label_scratch(plan.preproc)
    _brm_coefficient_formula(plan.parent; prefix, require_fitted=true,
        fitted=(key, source) -> _sb_fitted_constant(scratch, key, source))
end

# Older plans can have population bindings without the predictor records
# that say which direct factors they used. Restore only missing records on
# reflection. Even a plan with no bindings must take constants from the fit.
function _brm_restore_design_bindings(plan::GenerativePlan)
    entries = [e for e in _brm_population_effect_entries(plan.parent)
               if !haskey(get(plan.bindings, _brm_lp_emitted_name(e.logical, e.link), (;)),
                          :categorical) &&
                  _sb_needs_design_record(plan, e.logical)]
    isempty(entries) && return plan
    formula = _brm_fitted_formula(plan)
    bindings = Dict{Symbol,NamedTuple}(plan.bindings)
    for (; logical, link, block) in entries
        layout = _sb_coefficient_layout(formula, logical; frozen_preproc=plan.preproc)
        emitted = _brm_lp_emitted_name(logical, link)
        categorical = Tuple((; e.address, e.cellmeans) for e in layout.cats)
        predictor = get(bindings, emitted, (; role=:linear_predictor, logical, family=nothing))
        if haskey(bindings, block) && haskey(bindings[block], :population_columns)
            # A split block records only the columns it owns.
            predictor = merge((; full_design=Tuple(layout.columns)), predictor)
        elseif !haskey(bindings, block) && !isempty(layout.columns)
            bindings[block] = (; role=:population_effect, logical, family=nothing,
                                design_columns=Tuple(layout.columns))
        end
        bindings[emitted] = (; predictor..., categorical)
    end
    GenerativePlan(plan.parent, plan.model, plan.data, plan.preproc, plan.declarations,
        plan.builder, plan.cv_groups, plan.held_out, bindings)
end

function _brm_descriptor(plan, stan, operations, titles, highlight_specs)
    plan = _brm_restore_design_bindings(plan)
    brmi = plan.parent
    semantics = _brm_descriptor_semantics(brmi)
    highlights, requested_highlights = _brm_highlights(stan, highlight_specs)

    # --- the dataframe columns this declaration reads -----------------------
    # `data_columns` covers every column the formula references as a bare
    # predictor or grouping factor, but a RESPONSE is a `~` op, not a
    # DataColumn op, so it never appears there. The plan already knows every
    # response: an observation declaration's `data_source` names its dataframe
    # column (including a plate-local alias, `kernel_y => dv`), or the derived
    # key its preprocessing record maps back to one.
    df_columns = Set{Symbol}(semantics.columns)
    for d in plan.declarations
        d.role === :observation && !isnothing(d.data_source) || continue
        union!(df_columns, _brm_response_columns(
            d.data_source, get(plan.preproc, d.data_source, nothing)))
    end

    # --- inputs: the Stan data block + its dataframe provenance -------------
    inputs = BRMInput[]
    for i in stan.inputs
        col, tf = _brm_input_schema(plan, i.name, df_columns)
        push!(inputs, BRMInput(i.name, i.type, i.size, i.constraints,
                               i.observed, i.held_out, i.derived, i.inlined,
                               col, tf))
        isnothing(col) || push!(df_columns, col)   # e.g. a zscale()'d raw column
    end
    input_names = Set{Symbol}(i.name for i in stan.inputs)

    # --- declarations, indexed by the Stan name they resolve to -------------
    # Composition is BY NAME (stanblocks-use §30), through `_brm_stan_name`.
    # An observation is data, so what it *owns* among the outputs is its
    # predictive draw and its pointwise log-likelihood, not itself — and
    # StanBlocks' `source` is the authoritative link for both.
    #
    # Which observations does the traced model actually produce a draw for?
    # Read it off StanBlocks' `source` link, NOT off the declaration's `draw`
    # field: `draw` is a stable executor-facing NAME the plan assigns, not a
    # promise the program emits it (brm-use, the `generative_plan` section).
    # For a plate-nested observation the two legitimately differ.
    draw_sources = Set{Symbol}(o.source for o in stan.outputs
                               if o.generative === :draw && !isnothing(o.source))
    by_name = Dict{Symbol,GenerativeDeclaration}()
    unpredictable = Symbol[]
    for d in plan.declarations
        sname = _brm_stan_name(d)
        haskey(by_name, sname) && error(
            "brm_descriptor: ambiguous provenance — two declarations both resolve to " *
            "`$sname`. Rename one of them.")
        if d.role === :observation
            # The observation's Stan data key is its `data_source`; `target` is
            # the emitted SLIC binding, which for a plate-nested observation is
            # a plate-local alias (`kernel_y` for the column `dv`).
            # A held-out observation inside `kernel(...)` can disappear from
            # the executable data block altogether: activity analysis retains
            # only its `<source>_n` size for the generated draw. The plan's
            # held-out set is the authoritative provenance in that case.
            # Group CV can likewise eliminate the outcome input after its
            # structural predictor moves to GQ. Its declared observation stem
            # retains the predictive carrier's source even without an input.
            # An observation with no data source is UNCONDITIONED (the response
            # omitted from the data): it binds no input BY DESIGN, and its
            # forward simulation IS the predictive draw, so it is never
            # unpredictable. Both checks below are skipped for it.
            if !isnothing(d.data_source)
                (d.target in input_names ||
                 (d.data_source in input_names || d.data_source in plan.held_out ||
                  d.data_source in draw_sources)) || error(
                    "brm_descriptor: observation `$(d.target)` resolves to no data input of " *
                    "the emitted model — the plan and the traced model disagree; " *
                    "re-derive the plan.")
                (d.target in draw_sources || d.data_source in draw_sources) ||
                    push!(unpredictable, d.target)
            end
        else
            d.target in input_names && error(
                "brm_descriptor: `$(d.target)` is both a declared binding and a data input " *
                "of the emitted model. Every consumer keys on the name, so this cannot be " *
                "resolved automatically — rename one of them.")
        end
        by_name[sname] = d
    end
    outputs = _brm_declaration_outputs(plan, stan, semantics, by_name)
    outputs = _brm_ranef_components(outputs, plan, stan)
    outputs = _brm_output_dims(outputs, plan, stan)
    outputs = _brm_output_addresses(outputs, plan, stan)
    outputs = _brm_cell_formula_output_addresses(outputs, plan, stan)

    # --- schema -------------------------------------------------------------
    columns = Tuple(sort!(collect(df_columns)))

    # --- consumer submodel calls, and the parts of component calls ----------
    submodels = _brm_submodels(plan, outputs, stan)
    outputs = _brm_call_components(outputs, submodels)

    # --- operations ---------------------------------------------------------
    ops = _brm_derive_operations(plan, stan, outputs, columns)
    ops = _brm_apply_overrides(ops, operations, titles)

    BRMDescriptor(stan.id, stan.name, _brm_descriptor_formula(brmi), plan, stan, highlights,
                  Tuple(inputs), Tuple(outputs), Tuple(ops), columns,
                  Tuple(unpredictable), submodels, requested_highlights)
end

# Attribute the traced outputs to the declarations that emitted them. A
# fitted record member uses the same attribution in its enclosing trace.
function _brm_declaration_outputs(plan, stan, semantics, by_name)
    brmi = plan.parent
    targets = collect(keys(by_name))
    population_effects = _brm_population_effect_entries(brmi)
    covariance_factors = _brm_joint_covariance_factors(brmi)
    logical_outputs = _brm_logical_outputs(
        stan, by_name, targets, _brm_kernel_cell_values(brmi),
        Iterators.flatten(((e.logical for e in population_effects),
                           covariance_factors)),
        _brm_top_level_assignments(brmi), plan.preproc)

    # Linear-predictor names come from the FORMULA, not from the emitted body:
    # `mu = pop_mu + r_mu_g` is an `=`, so no declaration binds it, yet it is
    # the most meaningful output in the model. `pop_<lp>` is the population
    # block sbimpl emits for `lp` (sbimpl.jl `_sb_linear_predictor!`), which is
    # how a population declaration gets back to the LP whose coefficients it
    # holds — derived forwards from the formula, never parsed off the name.
    # `pop_<emitted>` is keyed by the name sbimpl EMITS the design under, which
    # is the LINKED spelling for an LHS link transformation (`log(Vc) ~ 1 + x`
    # emits `pop_log_Vc_beta_pop`), while the value stays the PUBLIC LP name
    # `popcoefnames` takes (`:Vc`). Deriving it as `Symbol(:pop_, l.name)`
    # matched no emitted block for a linked LHS, so the coefficient vector
    # silently lost its `labels` — the one thing a consumer mounts a descriptor
    # for — while the same model written with an inert `log_Vc` name kept them.
    lps = Set{Symbol}(name for (name, role) in semantics.roles
                      if role === :linear_predictor)
    pop_lp = Dict{Symbol,Symbol}(e.block => e.logical for e in population_effects)

    # A mixture response's membership matrix, recognized by the generated
    # membership function the emitted model assigns it from (with or without
    # a `censored` / `truncated` / `interval_censored` wrapper around the
    # mixture), never parsed off an output name.
    memberships = Dict{Symbol,NamedTuple}()
    for (output, m) in _sb_mixture_membership_outputs(plan.model)
        declaration = something(findfirst(d -> d.role === :observation &&
                                              d.target === m.response,
                                          plan.declarations), 0)
        declaration == 0 && error(
            "brm_descriptor: membership output `$output` names response " *
            "`$(m.response)`, which no observation declares; re-derive the plan.")
        memberships[output] = (; declaration=plan.declarations[declaration],
            labels=[Symbol(:component_, k) for k in 1:m.components])
    end

    # --- outputs ------------------------------------------------------------
    outputs = BRMOutput[]
    fresh_covariates = _sb_existing_covariates(plan.preproc)
    # A response that holds observed and `missing` entries (a replay that
    # continues an `AR1Normal` series from its history rows) has a completed
    # series: its observed values, and a draw at each `missing` entry
    # (StanBlocks `generative == :completed`, stanblocks-use §35). That series
    # is the response's predictive draw. Its `<y>_gen` twin, a whole new draw
    # of every entry, is the response's `:replicate`.
    completed = Set{Symbol}(o.source for o in stan.outputs
        if o.generative === :completed && !isnothing(o.source) &&
           !isnothing(get(logical_outputs, o.name, nothing)))
    for o in stan.outputs
        membership = o.kind === :generated_quantity ? get(memberships, o.name, nothing) :
            nothing
        if !isnothing(membership)
            target = membership.declaration.target
            push!(outputs, BRMOutput(o.name, o.kind, o.type, o.size, o.constraints,
                                     o.generative, target, :membership,
                                     membership.declaration, target,
                                     membership.labels, _brm_output_segments(o)))
            continue
        end
        decl = _brm_owner(o, by_name, targets)
        # An observation's generated-quantities carrier is its predictive
        # draw — whether a `y_gen` twin (fitted) or the forward-simulated `y`
        # (unconditioned program). An observation-shaped declaration that
        # StanBlocks kept SAMPLED (an unbound response read by a likelihood,
        # or a hierarchical prior) is a parameter, not a draw.
        role = if o.name in fresh_covariates && o.kind === :generated_quantity
            :covariate_draw
        elseif !isnothing(decl) && decl.role === :observation &&
                  o.kind === :generated_quantity
            o.generative === :pointwise_loglik ? :pointwise_loglik : :posterior_predictive
        elseif !isnothing(decl) && decl.role === :observation
            :parameter
        elseif !isnothing(decl)
            _brm_declaration_role(decl, plan.bindings)
        elseif o.name in covariance_factors
            :parameter
        elseif o.name in lps
            :linear_predictor
        elseif o.generative === :draw
            :posterior_predictive
        elseif o.generative === :pointwise_loglik
            :pointwise_loglik
        else
            :stan_derived
        end
        if o.source in completed
            o.generative === :completed && (role = :posterior_predictive)
            o.generative === :draw && role === :posterior_predictive && (role = :replicate)
        end
        push!(outputs, BRMOutput(o.name, o.kind, o.type, o.size, o.constraints,
                                 o.generative, o.source, role, decl,
                                 o.name in fresh_covariates ? o.name : get(logical_outputs, o.name, nothing), nothing,
                                 _brm_output_segments(o)))
    end
    outputs = _brm_label_population!(outputs, pop_lp, plan.bindings)
    for i in eachindex(outputs)
        o = outputs[i]
        isnothing(o.declaration) && continue
        binding = get(plan.bindings,o.declaration.target,nothing)
        isnothing(binding) && continue
        hasproperty(binding,:population_columns) && o.name !== o.declaration.target || continue
        outputs[i] = BRMOutput(o.name,o.kind,o.type,o.size,o.constraints,o.generative,
            o.source,o.role,o.declaration,o.logical,collect(Symbol,binding.population_columns),o.segments)
    end
    for block in total_effect_blocks(plan), i in eachindex(outputs)
        o = outputs[i]
        role,labels = if o.name === block.population
            (:population_effect,collect(Symbol,block.population_columns))
        elseif o.name === block.binding
            (:total_effect,nothing)
        elseif o.name === block.deviations
            (:random_effect,nothing)
        elseif o.name === block.scales
            (:parameter,collect(Symbol,block.columns))
        else
            continue
        end
        outputs[i] = BRMOutput(o.name,o.kind,o.type,o.size,o.constraints,o.generative,
            o.source,role,o.declaration,block.predictor,labels,o.segments)
    end
    # An S2Z block's recovered conventional coefficients `theta - B μ` are its
    # predictor's population coefficients, labelled like an exact total block's.
    for block in s2z_effect_blocks(plan), i in eachindex(outputs)
        o = outputs[i]
        o.name === block.coefficients || continue
        outputs[i] = BRMOutput(o.name,o.kind,o.type,o.size,o.constraints,o.generative,
            o.source,:population_effect,o.declaration,block.predictor,
            collect(Symbol,block.population_columns),o.segments)
    end
    outputs
end

# The block component of every random-effect carrier (`BRMOutput.component`),
# read from the emission table (`_RANEF_FAMILIES`, src/prediction.jl) per block
# declaration, plus each exact total block's recovered deviations and scale.
# A table name that is no output itself is a traced binding: its emitted
# carriers are found by walking the traced value, as for kernel cell values,
# and claimed only where no direct name already did. A value StanBlocks derives
# inside one of those carriers' plates (a hoisted loop invariant such as a
# centred block's `diag(tau) L`) is owned by it under the same longest-prefix
# rule `_brm_owner` applies, and is `:auxiliary`.
# Any other `:random_effect` output the table does not name is an error, not a
# `nothing`: a consumer grouping or labelling coordinates by component would
# otherwise drop it silently.
function _brm_ranef_components(outputs, plan, stan)
    components = Dict{Symbol,Symbol}()
    function claim!(name, component)
        get!(components, name, component) === component || error(
            "brm_descriptor: carrier `$name` is both a `$(components[name])` and a ",
            "`$component` random-effect component; `_RANEF_FAMILIES` ",
            "(src/prediction.jl) names it twice.")
    end
    output_names = Set{Symbol}(o.name for o in outputs)
    model_names = Set{Symbol}(keys(stan.model))
    # block binding => its named carriers other than the binding itself
    carriers = Dict{Symbol,Vector{Symbol}}()
    traced = Tuple{Symbol,Symbol,Symbol}[]
    for d in plan.declarations
        d.role === :prior || continue
        family = _ranef_declared_family(d, plan.bindings)
        family isa Symbol || continue
        spec = get(_RANEF_FAMILIES, family, nothing)
        isnothing(spec) && continue
        mine = get!(carriers, d.target, Symbol[])
        parts = _ranef_component_carriers(d.target, spec, d.keywords)
        # A Normal reading's conditional is Gaussian and its moments are emitted;
        # a count reading's draw has no such moments.
        if get(get(plan.bindings, d.target, (;)), :condition_reading, nothing) === :normal
            push!(parts, Symbol(d.target, :_conditional_moments) => :conditional_moments)
        end
        for (name, component) in parts
            name === d.target || push!(mine, name)
            name in output_names ? claim!(name, component) :
                                   push!(traced, (d.target, name, component))
        end
    end
    for block in total_effect_blocks(plan)
        claim!(block.deviations, :effects)
        claim!(block.scales, :scale)
    end
    for (block, name, component) in traced,
            emitted in _brm_binding_carriers(stan, output_names, model_names, name, output_names)
        get!(components, emitted, component)
        push!(carriers[block], emitted)
    end
    for o in outputs
        (o.role === :random_effect && !haskey(components, o.name) &&
         !isnothing(o.declaration)) || continue
        any(c -> startswith(String(o.name), String(c) * "_"),
            get(carriers, o.declaration.target, ())) && (components[o.name] = :auxiliary)
    end
    unnamed = [o for o in outputs if o.role === :random_effect && !haskey(components, o.name)]
    isempty(unnamed) || error(
        "brm_descriptor: random-effect output(s) ",
        join(("`$(o.name)`" * (isnothing(o.declaration) ? "" :
              " (block `$(o.declaration.target)`)") for o in unnamed), ", "),
        " have no block component. List each emitted internal under its family's ",
        "`internals` in `_RANEF_FAMILIES` (src/prediction.jl).")
    BRMOutput[BRMOutput(o.name, o.kind, o.type, o.size, o.constraints, o.generative,
                        o.source, o.role, o.declaration, o.logical, o.labels,
                        o.segments, get(components, o.name, nothing))
              for o in outputs]
end

# Each output's value shape, `BRMOutput.dims`: StanBlocks' `ModelOutput.dims`,
# evaluated against the bound data, transformed data and ragged-plate layouts
# (snags `StanBlocks/snags/stan-descriptor-aa56f7f3` and
# `StanBlocks/snags/modeloutput-dims-5ab23309`), so `prod(dims)` is the output's
# BridgeStan name count. StanBlocks is the one source. The width BRM gives a
# categorical predictor's contrast or cell-mean vector from the frozen level set
# that drove its emission (the count `brm_population_effect_coordinates`
# checks) cross-checks it. A StanBlocks that predates `dims` leaves every
# `dims === nothing` (guarded by `hasproperty`, as `_brm_output_segments` is),
# so `brm_output_coordinates` keeps reporting a carrier absent from the names as
# drift.
function _brm_output_dims(outputs, plan, stan)
    published = Dict{Symbol,Any}(o.name => _brm_published_dims(o) for o in stan.outputs)
    categorical = _brm_categorical_carrier_dims(plan)
    resolved = BRMOutput[]
    for o in outputs
        dims = get(published, o.name, nothing)
        width = get(categorical, o.name, nothing)
        isnothing(dims) || isnothing(width) || dims == width || error(
            "brm_descriptor: StanBlocks resolves output `$(o.name)` (declared ",
            "size `$(o.size)`) to dims $dims, but its categorical predictor's ",
            "frozen levels give $width. The two must agree on the element count.")
        push!(resolved, BRMOutput(o.name, o.kind, o.type, o.size, o.constraints,
                                  o.generative, o.source, o.role, o.declaration,
                                  o.logical, o.labels, o.segments, o.component, dims))
    end
    resolved
end

_brm_published_dims(o) =
    hasproperty(o, :dims) ? Tuple(Int(x) for x in getproperty(o, :dims)) : nothing

# The frozen levels a categorical carrier's elements stand for, by carrier
# name, in element order: a treatment block's non-reference levels (one per
# contrast), a cell-means block's every level. The fitted values themselves,
# as `brm_population_effect_coordinates(...).nonreference_levels` gives them.
# One source for the carrier's width (`_brm_categorical_carrier_dims`) and for
# the labels of its draws (`brm_output_tree`).
function _brm_categorical_carrier_levels(plan)
    levels = Dict{Symbol,AbstractVector}()
    for entry in _brm_population_effect_entries(plan.parent),
            categorical in _brm_categorical_effect_entries(plan, entry.logical, entry.link)
        levels[_brm_categorical_carrier(categorical.emitted)] =
            categorical.nonreference_levels
    end
    levels
end

_brm_categorical_carrier_dims(plan) =
    Dict{Symbol,Tuple{Int}}(name => (length(levels),)
                            for (name, levels) in _brm_categorical_carrier_levels(plan))

# A carrier with no elements: BridgeStan lists it under no name, so an empty
# coordinate vector is its complete answer rather than evidence of drift.
function _brm_empty_carrier(output::BRMOutput)
    !isnothing(output.dims) && any(iszero, output.dims) && return true
    m, ends = output.member, output.segments
    m isa AbstractVector && return isempty(m)
    !isnothing(m) && !isnothing(ends) && ends[m] == (m == 1 ? 0 : ends[m-1])
end

# The linear-predictor address of every output a formula term owns
# (`BRMOutput.predictors` / `term`, and `component` for the parts of
# population, categorical and structured-term blocks; design decision `0yh0jw3`).
# Nothing is read off an output name: ownership comes forwards from the formula
# through the resolvers the public coordinate queries use
# (`_brm_population_effect_entries`, `_brm_categorical_effect_entries`,
# `_brm_term_coordinate_entries` -> `_brm_term_owner_output`), the emission
# bindings of random-effect, exact-total and S2Z blocks, and the margins
# `ranefcoefnames` reports for a shared `|ID|` block. So a categorical block's
# address resolves back through `brm_population_effect_coordinates(...;
# coefficient=term)`, and a term part's through `brm_term_coordinates(...;
# term, parameter=component)` for every parameter role that query exposes. A
# block shared by several predictors lists every one of them. Ownership is
# keyed by declaration target, or by output name for outputs a block names
# without declaring.
function _brm_output_addresses(outputs, plan, stan)
    brmi = plan.parent
    view = (; plan, outputs)
    owners = Dict{Symbol,Vector{Symbol}}()
    terms = Dict{Symbol,Symbol}()
    parts = Dict{Symbol,Symbol}()
    own! = (key, lp) -> begin
        found = get!(owners, key, Symbol[])
        lp in found || push!(found, lp)
    end
    term! = (key, term) -> get!(terms, key, term) === term || error(
        "brm_descriptor: block `$key` is owned by formula terms `$(terms[key])` ",
        "and `$term`; the traced model is ambiguous.")
    # The parts of one owned block: the carriers `parts` names keep their
    # component, every other output of the block is `:auxiliary`.
    block_parts! = (block, named) -> for o in outputs
        !isnothing(o.declaration) && o.declaration.target === block || continue
        parts[o.name] = get(named, o.name, :auxiliary)
    end

    for e in _brm_population_effect_entries(brmi)
        own!(e.block, e.logical)
        block_parts!(e.block, Dict(Symbol(e.block, :_beta_pop) => :coefficients,
                                   e.block => :contribution))
        # A whole-predictor R2D2 prior's own hyperparameters.
        scheme = get(get(plan.bindings, e.block, (;)), :prior_scheme, (; kind=:ordinary))
        if scheme.kind === :r2d2
            for key in (scheme.names.r2_name, scheme.names.phi_name, scheme.names.tau_name)
                isnothing(key) || own!(key, e.logical)
            end
        end

        cats = _brm_categorical_effect_entries(plan, e.logical, e.link)
        addresses = _sb_cat_address_map(cats)
        for cat in cats
            # The column as written (`coefficient=:g` for `factor(g; ref=3)`)
            # unless another block of this predictor holds that spelling.
            term = get(addresses, cat.predictor, nothing) === cat.emitted ?
                cat.predictor : cat.address
            get(addresses, term, nothing) === cat.emitted || error(
                "brm_descriptor: categorical block `$(cat.emitted)` of `$(e.logical)` ",
                "has no public `coefficient=` address.")
            own!(cat.emitted, e.logical)
            term!(cat.emitted, term)
            block_parts!(cat.emitted, Dict(
                _brm_categorical_carrier(cat.emitted) =>
                    cat.coding === :cellmeans ? :cell_means : :contrasts,
                cat.emitted => :contribution))
        end

        for entry in _brm_term_coordinate_entries(brmi, e.logical)
            f = getf(entry.value)
            # A term that emitted nothing owns nothing.
            isempty(_brm_term_owners(view, e.logical, entry)) && continue
            owner = _brm_term_owner_output(view, e.logical, entry)
            block = owner.declaration.target
            own!(block, e.logical)
            term!(block, entry.term)
            roles = merge(_brm_term_parameter_bindings(f, entry.value),
                          _brm_hyper_role_bindings(
                              _brm_term_hyper_plans(plan, e.logical, entry.value)))
            # A term with no public parameter vocabulary (`s`, `t2`, `gp`,
            # `me`) names no parts.
            isempty(roles) && !_brm_term_has_value(f) && continue
            named = Dict{Symbol,Symbol}()
            _brm_term_has_value(f) && (named[owner.name] = :value)
            for (role, binding) in pairs(roles)
                expected = Symbol(_brm_stan_name(owner.declaration), :_, binding)
                # The carrier `brm_term_coordinates(...; parameter=role)` returns.
                idxs = _brm_term_role_indices(outputs, f, role,
                           o -> !isnothing(o.declaration) &&
                                o.declaration.target === block && o.name === expected)
                length(idxs) == 1 && (named[outputs[only(idxs)].name] = role)
            end
            block_parts!(block, named)
        end
    end

    # A grouped term's per-group latent block (`hsgp(...; by=g)`'s basis
    # weights) is allocated beside the term from the same block plan the
    # emitter reads (`_sb_group_block_plan`), as a `zflat_<suffix>` draw
    # reshaped into `b_<suffix>` (`_sb_emit_group_blocks!`).
    lp_names = Set{Symbol}(e.logical for e in _brm_population_effect_entries(brmi))
    for gb in _sb_group_block_plan(_sb_collect_group_block_terms(brmi; names_only=true))
        gb.key in lp_names || continue
        suffix = gb.suffix
        term = _brm_term_label(gb.f, gb.rhs_e)
        for key in (Symbol(:b_, suffix), Symbol(:zflat_, suffix))
            own!(key, gb.key)
            term!(key, term)
            parts[key] = _brm_group_block_part(gb.f)
        end
    end

    for o in outputs
        o.role === :linear_predictor && !isnothing(o.logical) && own!(o.name, o.logical)
    end

    # Random-effect blocks: a plain block's binding records its predictor, an
    # `|ID|` block spans its margins' predictors (`ranefcoefnames` order; the
    # bucket is matched on its grouping too, since one `|ID|` may name blocks
    # of several grouping factors).
    buckets = _sb_collect_id_buckets(brmi)
    for block in _ranef_blocks(plan, stan)
        binding = get(plan.bindings, block.binding, (;))
        if !isnothing(block.id)
            found = [b for (k, b) in pairs(buckets) if first(k) === block.id]
            length(found) > 1 && (found = [b for (k, b) in pairs(buckets)
                                           if first(k) === block.id && last(k) == block.group])
            length(found) == 1 || error(
                "brm_descriptor: random-effect block `$(block.binding)` matches ",
                "$(length(found)) `|$(block.id)|` buckets.")
            for margin in _sb_id_bucket_margins(only(found))
                own!(block.binding, margin.predictor)
            end
        elseif hasproperty(binding, :predictor)
            own!(block.binding, binding.predictor)
        end
    end
    # The sampled hyperparameters and carrier of a marginalized `|ID|` block are
    # their own statements, bound to the bucket they complete.
    for (key, binding) in plan.bindings
        hasproperty(binding, :marginal_of) || continue
        foreach(lp -> own!(key, lp), get(owners, binding.marginal_of, ()))
    end
    # A joint R2D2M2 budget over a shared block (`sd(:, p) ~ r2d2(...)`): its
    # R² and simplex span the margins it allocates, and a margin reference
    # scale BRM samples for it belongs to that margin (one the author declared,
    # `reference_scale=sigma_y`, stays the author's).
    for (_, binding) in plan.bindings
        a = get(binding, :allocation_scheme, nothing)
        isnothing(a) && continue
        _, id, group = a.block
        found = [b for (k, b) in pairs(buckets) if first(k) === id && last(k) == group]
        length(found) == 1 || error(
            "brm_descriptor: R2D2 budget `$(a.r2_name)` matches $(length(found)) ",
            "`|$id|` buckets.")
        margins = _sb_id_bucket_margins(only(found))
        for (i, index) in enumerate(a.indices)
            lp = margins[index].predictor
            own!(a.r2_name, lp)
            own!(a.phi_name, lp)
            ref = a.references[i]
            ref isa Symbol && !haskey(brmi.operations, ref) && own!(ref, lp)
        end
    end
    # Exact-total and S2Z statements record the predictor they decompose as
    # their binding's `logical` (a random-effect binding's `logical` is its
    # grouping factor instead).
    for (key, binding) in plan.bindings
        binding.role in (:population_effect, :parameter, :s2z_effect, :total_effect) &&
            binding.logical in lp_names && own!(key, binding.logical)
    end
    for block in Iterators.flatten((total_effect_blocks(plan), s2z_effect_blocks(plan)))
        keys = (block.binding, block.scales, block.population, block.deviations,
                (block isa S2ZEffectBlock ?
                     (block.recovered, block.effects, block.coefficients) : ())...)
        foreach(key -> own!(key, block.predictor), keys)
        # The statements these carriers belong to (a scale's sampled `tau`).
        for o in outputs
            o.name in keys && !isnothing(o.declaration) &&
                own!(o.declaration.target, block.predictor)
        end
    end

    order = Dict(l.name => i for (i, l) in enumerate(linear_predictors(brmi)))
    owner_keys(o) = isnothing(o.declaration) ? (o.name,) : (o.declaration.target, o.name)
    function predictors(o)
        found = Symbol[]
        for key in owner_keys(o), lp in get(owners, key, ())
            lp in found || push!(found, lp)
        end
        Tuple(sort!(found; by=lp -> get(order, lp, typemax(Int))))
    end
    function term_of(o)
        for key in owner_keys(o)
            haskey(terms, key) && return terms[key]
        end
        nothing
    end
    unowned = [o for o in outputs
               if o.role === :random_effect && isempty(predictors(o))]
    isempty(unowned) || error(
        "brm_descriptor: random-effect output(s) ",
        join(("`$(o.name)`" for o in unowned), ", "),
        " belong to no linear predictor. Record the block's predictor on its ",
        "emission binding (`_sb_record_binding!`, src/sbimpl.jl).")
    BRMOutput[BRMOutput(o.name, o.kind, o.type, o.size, o.constraints, o.generative,
                        o.source, o.role, o.declaration, o.logical, o.labels,
                        o.segments,
                        isnothing(o.component) ? get(parts, o.name, nothing) : o.component,
                        o.dims, predictors(o), term_of(o))
              for o in outputs]
end

# Cell formulas retain the actual emission bindings beside their declaration
# context. Resolve each role through the traced model so ragged promotion and
# two plates using the same term name preserve their separate owners.
function _brm_cell_formula_output_addresses(outputs, plan, stan)
    output_names = Set{Symbol}(o.name for o in outputs)
    model_names = Set{Symbol}(keys(stan.model))
    addressed = copy(outputs)
    for entry in values(plan.preproc)
        entry.kind === :cell_formulas || continue
        fit = entry.const_
        for (target, binding) in fit.bindings
            hasproperty(binding, :term_parameters) || continue
            predictors = [p.logical for p in fit.predictors
                if p.emitted === binding.term_predictor]
            length(predictors) == 1 || error(
                "brm_descriptor: scoped term `$target` has no unique predictor owner")
            indices = findall(outputs) do o
                d = o.declaration
                d !== nothing && d.context == fit.context && d.target === target
            end
            isempty(indices) && continue
            declaration = outputs[first(indices)].declaration
            owned = Set{Symbol}(outputs[i].name for i in indices)
            resolved = _brm_stan_name(declaration)
            parts = Dict{Symbol,Symbol}()
            for carrier in _brm_binding_carriers(stan, output_names, model_names, resolved, owned)
                parts[carrier] = :value
            end
            for (role, local_name) in pairs(binding.term_parameters)
                name = Symbol(resolved, :_, local_name)
                for carrier in _brm_binding_carriers(stan, output_names, model_names, name, owned)
                    haskey(parts, carrier) && parts[carrier] !== role && error(
                        "brm_descriptor: scoped term `$target` has conflicting roles for `$carrier`")
                    parts[carrier] = role
                end
            end
            for i in indices
                o = outputs[i]
                addressed[i] = BRMOutput(o.name, o.kind, o.type, o.size, o.constraints,
                    o.generative, o.source, o.role, o.declaration, o.logical, o.labels,
                    o.segments, get(parts, o.name, :auxiliary), o.dims,
                    (only(predictors),), binding.term_label)
            end
        end
    end
    addressed
end

# The component of a grouped term's per-group latent block.
_brm_group_block_part(_f) = :auxiliary
_brm_group_block_part(::typeof(hsgp)) = :basis_weights

# Every operation StanBlocks derived, delegated verbatim, plus the two BRM-level
# replay operations. Nothing is listed: `stan.operations` is itself derived from
# what the traced model supports, and the two BRM ones are gated on the
# declaration.
function _brm_reprocess_supported(plan, outputs)
    # Total blocks carry the same group-index provenance as ordinary blocks,
    # while recovered deviations are generated assignments rather than priors.
    totals = total_effect_blocks(plan)
    if !isempty(totals)
        all(b -> haskey(plan.preproc,b.group_index) &&
            plan.preproc[b.group_index].kind === :group_index,totals) || return false
        outputs = filter(o -> all(b -> o.name !== b.deviations,totals),outputs)
    end
    any(o -> o.role === :random_effect, outputs) || return true

    ranef_declarations = [d for d in plan.declarations
                          if _brm_declaration_role(d, plan.bindings) === :random_effect &&
                             !_brm_marginal_hyperparameter(d, plan.bindings)]
    isempty(ranef_declarations) && return false

    all(ranef_declarations) do d
        haskey(d.keywords, :group_idx) || return false
        idx_key = d.keywords.group_idx
        idx_key isa Symbol || return false
        entry = get(plan.preproc, idx_key, nothing)
        entry isa PreprocEntry &&
            entry.kind in (:group_index, :multi_membership)
    end
end


function _brm_apply_overrides(ops, operations, titles)
    derived = Set{Symbol}(o.name for o in ops)
    by_name = Dict{Symbol,BRMOperation}(o.name => o for o in ops)
    order = Symbol[o.name for o in ops]
    # Sorted so a `Dict` of overrides yields the same operation order every
    # time — a consumer rendering one button per operation should not see them
    # reshuffle between processes.
    for key in sort!(Symbol[Symbol(k) for k in keys(operations)])
        v = operations[key]
        if isnothing(v)
            key in derived || error(
                "brm_descriptor: cannot suppress operation `$key` — this model does not " *
                "offer it. Offered: $(sort(collect(derived))). A stale operation list is " *
                "exactly what this descriptor removes.")
            delete!(by_name, key)
            filter!(!=(key), order)
        elseif v isa BRMOperation
            haskey(by_name, key) || push!(order, key)
            by_name[key] = v
        else
            base = get(by_name, key, nothing)
            haskey(by_name, key) || push!(order, key)
            by_name[key] = BRMOperation(
                key,
                isnothing(base) ? String(key) : base.title,
                isnothing(base) ? () : base.inputs,
                isnothing(base) ? () : base.outputs,
                :override, v)
        end
    end
    for (k, t) in pairs(titles)
        key = Symbol(k)
        haskey(by_name, key) || error(
            "brm_descriptor: cannot retitle operation `$key` — not offered. " *
            "Offered: $(sort(collect(keys(by_name)))).")
        b = by_name[key]
        by_name[key] = BRMOperation(b.name, String(t), b.inputs, b.outputs, b.origin, b.run)
    end
    BRMOperation[by_name[k] for k in order]
end

# ---- accessors --------------------------------------------------------------

"""
    brm_columns(d::BRMDescriptor) -> Tuple{Vararg{Symbol}}

The dataframe columns this declaration reads — the schema a form should
collect for a `:replay` / `:reprocess`. Equivalent to `d.columns`.
"""
brm_columns(d::BRMDescriptor) = d.columns

"""
    brm_outputs(d::BRMDescriptor; logical=nothing, role=nothing, kind=nothing,
                component=nothing, predictor=nothing, term=nothing,
                submodel=nothing) -> Vector{BRMOutput}

Every emitted output matching the given semantic filters, in descriptor order.
Each filter accepts a `Symbol` or any collection of them, and an omitted filter
does not constrain. This is the **discovery** query — it can legitimately return
zero, one, or many; use [`brm_output`](@ref) when exactly one is required.

```julia
brm_outputs(d; role=:posterior_predictive)          # every predictive carrier
brm_outputs(d; logical=:pk_conc)                    # every carrier of one target
brm_outputs(d; role=(:parameter, :random_effect))   # either role
brm_outputs(d; component=:correlation_cholesky)     # every random-effect block's `L`
brm_outputs(d; predictor=:mu)                       # everything that feeds `mu`
brm_outputs(d; predictor=:mu, term=:treatment)      # one categorical block of `mu`
brm_outputs(d; submodel=:effect)                    # every output one submodel call owns
```

`component=` selects parts of random-effect blocks — scales, correlation
factors, standardized draws, effects — and of population, categorical and
structured-term blocks — coefficients, contrasts, length scales, simplexes —
by the `component` field of [`BRMOutput`](@ref), which lists them.

`predictor=` selects the outputs whose `predictors` include it, so a block
shared by several predictors is returned for each of them; `term=` selects by
the `term` field (a categorical column or a term label).

`submodel=` scopes the query to one consumer `@slic` submodel call (see
[`BRMSubmodel`](@ref)): the outputs that call owns, its `outputs` field. It
takes the call's `target`, its `(path..., target)` tuple, or an entry of
`d.submodels`, and an address that matches no call or several calls is an
error. Within that scope `logical` names values the submodel body binds — its
own `~` declarations and `=` assignments (`logical=:slope` for
`slope ~ normal(…)` in the body called for `effect`).

Filtering here is on BRM meaning (`logical` / `role` / `component` /
`predictor` / `term` / `submodel`) or Stan representation (`kind`) — never on
the emitted NAME, which the compiler owns.
"""
function brm_outputs(d::BRMDescriptor; logical=nothing, role=nothing, kind=nothing,
                     component=nothing, predictor=nothing, term=nothing,
                     submodel=nothing)
    isnothing(submodel) || return _brm_submodel_query(
        d, _brm_submodel_entry(d, submodel), logical, role, kind, component,
        predictor, term)
    BRMOutput[o for o in d.outputs
              if _brm_matches(o.logical, logical) &&
                 _brm_matches(o.role, role) &&
                 _brm_matches(o.kind, kind) &&
                 _brm_matches(o.component, component) &&
                 _brm_matches_any(o.predictors, predictor) &&
                 _brm_matches(o.term, term)]
end

_brm_matches(_value, ::Nothing) = true
_brm_matches(value, wanted::Symbol) = value === wanted
_brm_matches(value, wanted) = any(w -> value === w, wanted)
# A multi-valued field (`predictors`) matches when any of its values does.
_brm_matches_any(_values, ::Nothing) = true
_brm_matches_any(values, wanted) = any(v -> _brm_matches(v, wanted), values)

# ---- consumer submodel scope ------------------------------------------------
#
# A consumer `@slic` submodel's own values carry no `logical` (the same name may
# be declared by several submodels, and by the model body), so they are
# addressed within one `d.submodels` entry instead. The entry already owns its
# outputs (`_brm_submodels`); a name its body binds resolves among them through
# the carrier rule every other BRM-side name uses (`_brm_binding_carriers`).

_brm_submodel_address(s::BRMSubmodel) = (s.path..., s.target)

# How a caller spells this entry's address: the bare target when no other call
# shares it, otherwise the full path tuple.
_brm_submodel_spelling(d::BRMDescriptor, s::BRMSubmodel) =
    count(x -> x.target === s.target, d.submodels) == 1 ? repr(s.target) :
    repr(_brm_submodel_address(s))

_brm_submodel_entry(d::BRMDescriptor, address::Symbol) =
    _brm_submodel_pick(d, address, [s for s in d.submodels if s.target === address])
_brm_submodel_entry(d::BRMDescriptor, address::Tuple{Vararg{Union{Int,Symbol}}}) =
    _brm_submodel_pick(d, address,
                       [s for s in d.submodels if _brm_submodel_address(s) == address])
function _brm_submodel_entry(d::BRMDescriptor, address::BRMSubmodel)
    any(s -> s === address, d.submodels) && return address
    error("brm_descriptor: the `BRMSubmodel` passed as `submodel=` (called for " *
          "`$(address.target)`) is not an entry of model `$(d.name)`'s `d.submodels`; " *
          "take it from this descriptor.")
end
_brm_submodel_entry(d::BRMDescriptor, address) = error(
    "brm_descriptor: `submodel=` takes a call's target `Symbol`, its " *
    "`(path..., target)` tuple, or an entry of `d.submodels`; got `$(repr(address))`.")

function _brm_submodel_pick(d::BRMDescriptor, address, found)
    length(found) == 1 && return only(found)
    calls = Tuple(_brm_submodel_address(s) for s in d.submodels)
    isempty(found) && error(
        "brm_descriptor: model `$(d.name)` has no consumer submodel call at " *
        "`$(repr(address))`. " *
        (isempty(calls) ? "It calls none." :
         "Its calls, as (path..., target): $calls."))
    error("brm_descriptor: `submodel=$(repr(address))` matches $(length(found)) " *
          "consumer submodel calls $(Tuple(_brm_submodel_address(s) for s in found)); " *
          "pass the full `(path..., target)` tuple.")
end


# The outputs entry `s` owns that carry the value its body binds to `name`. The
# call inlines the body under its `(path..., target)` prefix, which is the rule
# `_brm_submodels` assigns outputs to entries by.
# A record field the member observes itself names that observation's carriers
# too, listed after the bound value's.
function _brm_submodel_carriers(d::BRMDescriptor, s::BRMSubmodel, name::Symbol)
    observations = BRMOutput[o for o in s.outputs if o.member isa Vector{Int} && o.logical === name]
    isempty(observations) || return observations
    observed = BRMOutput[o for o in s.outputs if !isnothing(o.source) && o.logical === name]
    bound = _brm_submodel_bound_names(s)
    # A BRM component's returned field (`return (; hi = expr)`) is carried by
    # its local result; an authored local of the same name is the same value.
    isnothing(bound) || name in bound || (name = _brm_submodel_returned_local(d, s, name))
    isnothing(bound) || name in bound || return observed
    owned = Set{Symbol}(o.name for o in s.outputs)
    resolved = Symbol(join((s.native_path..., name), "_"))
    found = _brm_binding_carriers(d.stan, Set{Symbol}(o.name for o in d.stan.outputs),
                                  Set{Symbol}(keys(d.stan.model)), resolved, owned)
    vcat(BRMOutput[o for o in s.outputs if isnothing(o.source) && o.name in found], observed)
end

function _brm_submodel_returned_local(d::BRMDescriptor, s::BRMSubmodel, name::Symbol)
    address = (s.path..., s.target)
    for call in brm_components(d.plan.parent)
        call.path == address || continue
        fields = _brm_component_fields(call.definition)
        fields !== nothing && haskey(fields, name) && return fields[name]
    end
    name
end

_brm_symbols(name::Symbol) = (name,)
_brm_symbols(names) = names

function _brm_submodel_query(d::BRMDescriptor, s::BRMSubmodel, logical, role, kind,
                             component, predictor=nothing, term=nothing)
    wanted = isnothing(logical) ? nothing :
        Set{Symbol}(o.name for name in _brm_symbols(logical)
                    for o in _brm_submodel_carriers(d, s, name))
    BRMOutput[o for o in s.outputs
              if (isnothing(wanted) || o.name in wanted) &&
                 _brm_matches(o.role, role) && _brm_matches(o.kind, kind) &&
                 _brm_matches(o.component, component) &&
                 _brm_matches_any(o.predictors, predictor) &&
                 _brm_matches(o.term, term)]
end

function _brm_submodel_output(d::BRMDescriptor, s::BRMSubmodel, name::Symbol, role)
    carriers = _brm_submodel_carriers(d, s, name)
    # Without `role=`, a name the body binds is that value, not the record field
    # of the same name that the member observes.
    bound_value = isnothing(role) && any(o -> isnothing(o.source), carriers)
    found = BRMOutput[o for o in carriers
                      if _brm_matches(o.role, role) && !(bound_value && !isnothing(o.source))]
    length(found) == 1 && return only(found)
    call = "the consumer submodel call `submodel=$(_brm_submodel_spelling(d, s))` " *
           "in model `$(d.name)`"
    if isempty(found)
        isempty(carriers) || error(
            "brm_descriptor: `$name` of $call has no carrier with role `$role`; its " *
            "carriers have role(s) $(Tuple(unique(o.role for o in carriers))).")
        bound = _brm_submodel_bound_names(s)
        isnothing(bound) && error(
            "brm_descriptor: $call emits no posterior carrier for `$name`.")
        name in bound && error(
            "brm_descriptor: $call binds `$name`, but no posterior carrier holds it " *
            "(the compiler folded it away).")
        error("brm_descriptor: $call binds no `$name`; it binds $(Tuple(bound)).")
    end
    error("brm_descriptor: `$name` of $call spans several emitted carriers " *
          "(name, role) $(Tuple((o.name, o.role) for o in found)); pass `role=` to " *
          "select one, or use `brm_outputs(d; submodel=…, logical=:$name)` to take " *
          "them all.")
end

# The `submodel=` to suggest when a bare `logical` misses but a consumer
# submodel binds that name.
function _brm_submodel_hint(d::BRMDescriptor, name::Symbol)
    calls = [s for s in d.submodels if !isempty(_brm_submodel_carriers(d, s, name))]
    isempty(calls) && return ""
    choices = join(("`submodel=$(_brm_submodel_spelling(d, s))`" for s in calls), " or ")
    length(calls) == 1 ?
        " `$name` is bound inside a consumer submodel; pass $choices to address it." :
        " `$name` is bound inside $(length(calls)) consumer submodel calls; pass " *
        "$choices to address one."
end

# The address to suggest when a bare `logical` misses but names an emitted
# carrier: `y_membership`, `pk_conc_gen` and `y_likelihood` are the names of
# carriers whose logical target is the response, selected by `role`.
function _brm_emitted_name_hint(d::BRMDescriptor, name::Symbol)
    named = [o for o in d.outputs if o.name === name && !isnothing(o.logical)]
    isempty(named) && return ""
    join((" `$name` is the emitted name of logical output `$(o.logical)`'s " *
          "`:$(o.role)` carrier; pass `logical=:$(o.logical), role=:$(o.role)`." for o in named))
end

"""
    brm_output(d::BRMDescriptor, logical::Symbol; role=nothing, submodel=nothing)
        -> BRMOutput

Return the unique emitted output that physically carries the BRM quantity
`logical`. This resolves BRM meaning to Stan representation without parsing an
emitter-owned name. For example, the cell value `qt_loc` under
`pk_loc ~ kernel(...)` resolves to an output named `pk_loc_qt_loc` while
retaining `logical == :qt_loc`.

`logical` is normally a declaration target. It is also the name of any value a
`kernel(...)` cell assigns — see the `logical` field on [`BRMOutput`](@ref) —
which is how to address a fitted noise-free in-cell location, with no
annotation on the term.

**One logical target legitimately has several carriers, and `role` is how you
pick one.** An observation `pk_conc .~ Normal.(loc, sigma)` emits a
posterior-predictive twin *and* a pointwise-log-likelihood twin, both carrying
`logical === :pk_conc`. Ask for the one you mean:

```julia
brm_output(d, :pk_conc; role=:posterior_predictive)   # the *_gen carrier
brm_output(d, :pk_conc; role=:pointwise_loglik)       # the per-element loglik
```

The emitted names (`pk_conc_gen`, …) are StanBlocks' to choose and are NOT part
of this contract; that is the whole point of asking by role. A mixture
response's membership matrix is addressed the same way,
`brm_output(d, :y; role=:membership)`, although it is emitted as `y_membership`.
Passing an emitted name as `logical` is an error that names the
`logical=`/`role=` address of that carrier.

**A consumer `@slic` submodel's own values are addressed through
`submodel=`.** A submodel called by `effect ~ saturating(dose)` whose body
declares `slope ~ normal(…)` owns that parameter, but the same name may be
declared by another submodel or by the model itself, so it carries no
model-wide `logical`. Name the call instead — its target, its
`(path..., target)` tuple, or an entry of `d.submodels` — and `logical` is then
a name the submodel body binds (a `~` declaration or an `=` assignment):

```julia
brm_output(d, :slope; submodel=:effect)
brm_output(d, :loc; submodel=(:effect, :inner))     # a call inside another submodel
```

A member of a record collection (`blocks[entry.id] ~ sensor(entry)`) that
observes a field of its record, as in `entry.y[s] .~ Normal.(loc[s], scale)`,
owns that field's carriers. `role` selects one, and the output covers only that
member's elements, in subject and reading order:

```julia
brm_output(d, :y; submodel=(:blocks, :left), role=:posterior_predictive)
brm_output(d, :y; submodel=(:blocks, :left), role=:pointwise_loglik)
```

The draws have one element per reading. `entry.y[s] .~ …` has one log density
per subject `s`, the joint density of that subject's readings. If the body also
binds a value named `y`, the call without `role` returns that value.

An address matching no call or several calls, and a name the body does not
bind, are errors that list what is available. A bare `brm_output(d, :slope)`
that misses says which `submodel=` to pass.

Fails loudly when the target has no emitted carrier or still maps to several;
the caller must never guess from descriptor order in either case. The
several-carriers message lists each candidate WITH its role, so the fix is the
`role=` to add rather than a name to hardcode.
"""
function brm_output(d::BRMDescriptor, logical::Symbol; role=nothing, submodel=nothing)
    isnothing(submodel) ||
        return _brm_submodel_output(d, _brm_submodel_entry(d, submodel), logical, role)
    found = brm_outputs(d; logical, role)
    length(found) == 1 && return only(found)
    qualifier = isnothing(role) ? "" : " with role `$role`"
    if isempty(found)
        available = unique!(Symbol[o.role for o in d.outputs if o.logical === logical])
        hint = isempty(available) ?
            _brm_emitted_name_hint(d, logical) * _brm_submodel_hint(d, logical) :
            " That target does emit carriers with role(s) $(Tuple(available))."
        error("brm_descriptor: logical output `$logical`$qualifier has no emitted " *
              "posterior carrier in model `$(d.name)`.$hint")
    end
    # Name the OWNING DECLARATION alongside the role. `role` separates an
    # observation's two twins, but it cannot separate two `kernel(...)` cells
    # that happen to give a value the same name — both are `:group_block`, and
    # the owner is the only thing that differs. Reporting only the role there
    # would name a discriminator that does not discriminate.
    owners = Tuple((o.name, o.role,
                    isnothing(o.declaration) ? nothing : o.declaration.target)
                   for o in found)
    distinct_roles = length(unique(o.role for o in found)) > 1
    error("brm_descriptor: logical output `$logical`$qualifier spans several emitted " *
          "carriers (name, role, owner) $owners; " *
          (distinct_roles ? "pass `role=` to select one, or use" : "these share a role, so " *
           "`role=` cannot separate them — use") *
          " `brm_outputs` to take them all and select on `declaration.target`.")
end

# One member's positions in a flat carrier, from its fitted cumulative ends.
_brm_member_segment(ends, member) =
    ((member == 1 ? 0 : ends[member - 1]) + 1):ends[member]

_brm_member_positions(rows::Vector{Int}, ends) = Set(rows)
_brm_member_positions(rows::UnitRange{Int}, ends) = rows
_brm_member_positions(member::Int, ends) =
    isnothing(ends) ? (member:member) : _brm_member_segment(ends, member)

function _brm_emitted_coordinates(output::BRMOutput, constrained_names)
    stem = String(output.name)
    prefix = stem * "."
    if !isnothing(output.member)
        member = output.member
        # Stan packs variable-width cells end-to-end. Fixed-width cells
        # occupy columns, and a scalar occupies its own vector entry.
        selected = _brm_member_positions(member, output.segments)
        return Int[i for (i, raw) in enumerate(constrained_names) if begin
            name = string(raw)
            startswith(name, prefix) && tryparse(Int, last(split(name, '.'))) in selected
        end]
    end
    Int[i for (i, name) in enumerate(constrained_names)
        if string(name) == stem || startswith(string(name), prefix)]
end

# Element-order coordinates for one carrier: the same stem/prefix match as
# The positions of a model's constrained (and transformed-parameter) names by
# their stem, the text before the first `.` or the whole name: one pass over
# the names, built once per `brm_start`, so each carrier lookup of its
# random-effect solve reads one key instead of scanning every name of a large
# model, as `_brm_element_coordinates(output, constrained_names)` must (snag
# brm-start-explic-aaf34bf9).
struct _BRMNameIndex
    names::Vector{String}
    stems::Dict{String,Vector{Int}}
end

function _BRMNameIndex(constrained_names)
    names = String[string(n) for n in constrained_names]
    stems = Dict{String,Vector{Int}}()
    for (i, s) in enumerate(names)
        dot = findfirst('.', s)
        push!(get!(() -> Int[], stems, isnothing(dot) ? s : s[1:prevind(s, dot)]), i)
    end
    _BRMNameIndex(names, stems)
end

Base.length(index::_BRMNameIndex) = length(index.names)

# `_brm_emitted_coordinates`, but returned in the carrier's ELEMENT order
# (column-major over the parsed `.i[.j...]` suffix) instead of the caller's
# axis order. The label- and margin-indexed resolvers
# (`brm_population_effect_coordinates`, `brm_term_coordinates`,
# `brm_ranef_sd_coordinates`, and the categorical path) index the returned
# vector by element position, so they must use this: with plain axis order a
# permuted `constrained_names` silently maps a label to the wrong element
# (snag population-coeff-80eea661). `brm_output_coordinates` keeps axis order
# by documented contract and stays on `_brm_emitted_coordinates`.
#
# Verification is fail-closed. Carrier sizes are symbolic data keys (e.g.
# `(:pop_mu_n_covariates,)`), so completeness cannot come from `output.size`;
# instead the parsed keys must form exactly the full rectangle their
# per-dimension maxima imply (`prod(maxima) == count` proves set equality
# with that rectangle), which rejects gaps, extras, substitutions,
# duplicates, mixed scalar/container matches, mixed-arity suffixes, and
# non-integer suffixes rather than guessing. An unmatched carrier returns
# empty, exactly as `_brm_emitted_coordinates` does, so callers keep their
# own absence handling (notably the exact-total fallback).
_brm_element_coordinates(output::BRMOutput, constrained_names) =
    _brm_element_coordinates_among(output, enumerate(constrained_names))

# The same coordinates through a name index: only the names whose stem is the
# output's name are candidates, so a lookup costs the output's elements, not a
# pass over every constrained and transformed-parameter name of a large model
# (`brm_start`'s random-effect solve, snag brm-start-explic-aaf34bf9).
_brm_element_coordinates(output::BRMOutput, index::_BRMNameIndex) =
    _brm_element_coordinates_among(output,
        ((i, index.names[i]) for i in get(index.stems, String(output.name), Int[])))
function _brm_emitted_coordinates(output::BRMOutput, index::_BRMNameIndex)
    candidates = get(index.stems, String(output.name), Int[])
    candidates[_brm_emitted_coordinates(output, index.names[candidates])]
end

function _brm_element_coordinates_among(output::BRMOutput, candidates)
    stem = String(output.name)
    prefix = stem * "."
    axis = Int[]
    keys = Vector{Int}[]
    for (i, name) in candidates
        s = string(name)
        if s == stem
            push!(axis, i)
            push!(keys, Int[])
            continue
        end
        startswith(s, prefix) || continue
        suffix = Int[]
        for part in split(SubString(s, sizeof(prefix) + 1), ".")
            n = tryparse(Int, part)
            if isnothing(n) || n < 1
                error("brm_descriptor: emitted output `$(output.name)` matches " *
                      "constrained name `$s`, whose container suffix is not a " *
                      "positive-integer coordinate. Re-reflect the model that " *
                      "produced the posterior draws.")
            end
            push!(suffix, n)
        end
        push!(axis, i)
        push!(keys, suffix)
    end
    isempty(axis) && return Int[]
    n_scalar = count(isempty, keys)
    if n_scalar > 0
        (n_scalar == 1 && length(axis) == 1) || error(
            "brm_descriptor: emitted output `$(output.name)` matches " *
            "$(length(axis)) constrained names including its bare scalar name; " *
            "expected exactly the bare name. Re-reflect the model that " *
            "produced the posterior draws.")
        return axis
    end
    arity = length(first(keys))
    all(k -> length(k) == arity, keys) || error(
        "brm_descriptor: emitted output `$(output.name)` matches container " *
        "names of mixed coordinate arity. Re-reflect the model that " *
        "produced the posterior draws.")
    # Column-major element order: the first index varies fastest, which is
    # lexicographic order on the reversed index tuple.
    order = sortperm(keys, by=reverse)
    sorted_keys = keys[order]
    for j in 2:length(sorted_keys)
        sorted_keys[j] == sorted_keys[j - 1] || continue
        dup = join(string.(sorted_keys[j]), ".")
        error("brm_descriptor: emitted output `$(output.name)` matches " *
              "constrained element `$(stem).$(dup)` more than once. " *
              "Re-reflect the model that produced the posterior draws.")
    end
    dims = ntuple(a -> maximum(k -> k[a], sorted_keys), arity)
    if prod(dims) != length(sorted_keys)
        matched = [string(stem, ".", join(key, ".")) for key in sorted_keys]
        error("brm_descriptor: emitted output `$(output.name)` matches " *
              "$(length(sorted_keys)) constrained elements $(Tuple(matched)), " *
              "which are not the complete element set of one carrier. " *
              "Re-reflect the model that produced the posterior draws.")
    end
    axis[order]
end

# Public term labels are derived forwards from the formula term with the same
# rules as `_sb_predictor_term!` (`sbimpl.jl`), while their configurable
# parameter vocabulary is the same closed set the term-prior emitter owns. The
# binding names below are used only to validate the declaration-owned output,
# never exposed as a consumer address.
_brm_term_label(::typeof(mo), t) =
    Symbol(:mo_, name(_sb_named_inner(:mo, only(getargs(t)))))
_brm_term_label(::typeof(mo1), t) =
    Symbol(:mo1_, name(_sb_named_inner(:mo1, only(getargs(t)))))
# `_by_<g>` for a grouped `hsgp(...; by=g)`, else empty: the fixed ending of
# its label and of its carrier, predictor-scoped or not.
function _brm_hsgp_label_tail(t)
    kw = getkwargs(t)
    haskey(kw, :by) || return ""
    group = _as_named_column(kw.by)
    isnothing(group) && error(
        "brm_descriptor: `hsgp(...; by=...)` group is not a named column.")
    string("_by_", name(group))
end
_brm_term_label(::typeof(hsgp), t) =
    Symbol(:hsgp_, _brm_hsgp_axes_suffix(t), _brm_hsgp_label_tail(t))
_brm_term_label(f, t) = _brm_prepared_term_key(t)
_brm_term_label(f, t, _target) = _brm_term_label(f, t)
_brm_term_label(::typeof(dar), t, target) =
    Symbol(:dar_, target, :_, name(_sb_named_inner(:dar, only(getargs(t)))))
_brm_term_label(::typeof(rw), t, target) =
    Symbol(:rw_, target, :_, name(_sb_named_inner(:rw, only(getargs(t)))))
_brm_term_label(::typeof(cdar), t, target) =
    Symbol(:cdar_, target, :_, name(_sb_named_inner(:cdar, only(getargs(t)))))
_brm_term_label(::typeof(car), t, target) =
    Symbol(:car_, target, :_, name(_sb_named_inner(:car, only(getargs(t)))))
function _brm_term_label(::typeof(gmrf), t, target)
    a = _brm_gmrf_arguments(t)
    columns = (a.axes..., (a.time === nothing ? () : (a.time,))...,
        (a.channel === nothing ? () : (a.channel,))...)
    Symbol(:gmrf_, target, :_, join(name.(columns), "_"))
end

_brm_term_owner_labels(f, t, target) = (_brm_term_label(f, t, target),)
# `mo`/`mo1` carriers disambiguate like `s`/`gp`/`hsgp`: the first occurrence
# keeps the historical `mo_<c>` binding and repeats take `mo_<target>_<c>`
# (+ serial), while the PUBLIC term label stays `mo_<c>`. Owner lookup tries
# the predictor-scoped carrier first and falls back to the historical one:
# each carrying predictor owns exactly one of the two (it owns the base
# carrier iff its occurrence was emitted first), so first-match resolves the
# owning predictor's own simplex and never a sibling's (snag
# mo-term-in-sever-fe459870).
_brm_term_owner_labels(::typeof(mo), t, target) =
    (Symbol(:mo_, target, :_, name(_sb_named_inner(:mo, only(getargs(t))))),
     _brm_term_label(mo, t))
_brm_term_owner_labels(::typeof(mo1), t, target) =
    (Symbol(:mo1_, target, :_, name(_sb_named_inner(:mo1, only(getargs(t))))),
     _brm_term_label(mo1, t))
function _brm_term_owner_labels(::typeof(hsgp), t, target)
    base = _brm_term_label(hsgp, t)
    scoped = Symbol(:hsgp_, target, :_, _brm_hsgp_axes_suffix(t),
                    _brm_hsgp_label_tail(t))
    scoped === base ? (base,) : (scoped, base)
end
# The other structured terms are labelled by their formula spelling
# (`_brm_prepared_term_key`), while their carriers follow the emitter's own naming:
# `s`/`gp` disambiguate like `mo`/`hsgp` (`_sb_unique_structured_term_names`),
# `t2` is always scoped to its predictor, and `me`/`interval_censored` are
# named by their columns alone.
function _brm_structured_owner_labels(family::Symbol, t, target)
    axes = join((string(name(_sb_named_inner(family, a))) for a in getargs(t)), "_")
    (Symbol(family, :_, target, :_, axes), Symbol(family, :_, axes))
end
_brm_term_owner_labels(::typeof(s), t, target) =
    _brm_structured_owner_labels(:s, t, target)
_brm_term_owner_labels(::typeof(gp), t, target) =
    _brm_structured_owner_labels(:gp, t, target)
_brm_term_owner_labels(::typeof(t2), t, target) =
    _brm_structured_owner_labels(:t2, t, target)
_brm_term_owner_labels(::typeof(ar), t, target) =
    _brm_structured_owner_labels(:ar, t, target)
_brm_term_owner_labels(::typeof(me), t, _target) =
    (Symbol(:me_, name(_sb_named_inner(:me, first(getargs(t))))),)
_brm_term_owner_labels(::typeof(interval_censored), t, _target) =
    (Symbol(:interval_censored_,
            name(_sb_named_inner(:interval_censored, only(getargs(t)))), :_,
            name(_sb_named_inner(:interval_censored, getkwargs(t).upper))),)

_brm_term_owner_matches(_plan, _f, _t, _output) = true
function _brm_term_owner_matches(plan, ::typeof(hsgp), t, output)
    owner = output.declaration
    isnothing(owner) && return false
    axes = Tuple(name(_sb_named_inner(:hsgp, a)) for a in getargs(t))
    if haskey(getkwargs(t), :periodic)
        phi_space = get(owner.keywords, :PHI_space, nothing)
        preproc = get(plan.preproc, phi_space, nothing)
        return !isnothing(preproc) &&
            preproc.kind === :space_periodic_hsgp && preproc.raw_ref == axes
    end
    phi = get(owner.keywords, :PHI, nothing)
    if phi isa Symbol
        preproc = get(plan.preproc, phi, nothing)
        return !isnothing(preproc) && preproc.kind === :hsgp &&
               preproc.raw_ref == axes
    end
    x = get(owner.keywords, :x, nothing)
    length(axes) == 1 && x === only(axes)
end

_brm_term_parameter_bindings(::typeof(mo), _t) =
    (; simplex=:simplex_incr)
_brm_term_parameter_bindings(::typeof(mo1), _t) =
    (; simplex=:simplex_incr)
function _brm_term_parameter_bindings(::typeof(hsgp), t)
    haskey(getkwargs(t), :periodic) &&
        return (; length_scale=:rho, sd=:sigma, basis_weights=:beta_raw)
    rho = _brm_gp_iso(getkwargs(t), :hsgp) ? :rho_iso : :rho
    haskey(getkwargs(t), :by) && return (; length_scale=rho, sd=:sigma)
    n_basis = _brm_term_coordinate_count(hsgp, t, Val(:basis_weights), nothing)
    partial = any(!iszero, _brm_hsgp_centeredness(getkwargs(t), n_basis))
    (; length_scale=rho, sd=:sigma,
       basis_weights=partial ? :beta_partial : :beta_raw)
end
_brm_term_parameter_bindings(::typeof(dar), _t) =
    (; ar=:beta, sd=:sigma, innovations=:z)
# Both intrinsic walks expose their parameter vector as `:structured`.
function _brm_term_parameter_bindings(::typeof(rw), t)
    (; order, sum_to_zero) = _brm_rw_options(getkwargs(t))
    sum_to_zero || return (; sd=:sigma, innovations=:z)
    (; sd=:sigma, structured=order == 2 ? :basis : :phi)
end
_brm_term_parameter_bindings(::typeof(cdar), _t) =
    (; ar=:rho, sd=:sigma, innovations=:eta)
_brm_term_parameter_bindings(::typeof(gmrf), t) = _brm_gmrf_parameter_bindings(t)
# `effects` is the per-area field in the order of the fitted graph's sorted area
# labels; `structured` / `unstructured` are BYM2's standardized `phi` / `theta`,
# and a scaled ICAR field's `phi` and its islands' `theta`.
function _brm_term_parameter_bindings(::typeof(car), t)
    _, _, _, type, scaled = _brm_car_arguments(t)
    type === :bym2 ?
        (; sd=:sigma, mixing=:rho, structured=:phi, unstructured=:theta, effects=:effects) :
    scaled ?
        (; sd=:sigma, structured=:phi, unstructured=:theta, effects=:effects) :
        (; sd=:sigma, structured=:phi, effects=:effects)
end
_brm_term_parameter_bindings(_f, _t) = NamedTuple()

# Terms whose owner output is the summand the linear predictor adds as is, so
# `parameter=:value` names the term's contribution. `mo(...)` is absent: its
# output is a design column that the magnitude in `beta_pop` scales.
_brm_term_has_value(_f) = false
_brm_term_has_value(::typeof(hsgp)) = true
_brm_term_has_value(::typeof(mo1)) = true
_brm_term_has_value(::typeof(dar)) = true
_brm_term_has_value(::typeof(rw)) = true
_brm_term_has_value(::typeof(cdar)) = true
_brm_term_has_value(::typeof(car)) = true
_brm_term_has_value(::typeof(gmrf)) = true

# ---- hyper-predictor term roles ---------------------------------------------
# A hyper-predictor statement replaces its hyper's shared sampled scalar with
# a small linear predictor over the term's grouping levels (sbimpl B2), so the
# `:length_scale` / `:sd` role no longer names a draw carrier: grouped terms
# drop `rho_iso`/`sigma` entirely, while ungrouped terms keep the name as a
# transformed-parameter deterministic (which `_brm_carrier_indices`
# deliberately never selects). The sampled hyper coefficients resolve under
# their own roles, scoped per hyper so both predictors can use the same column.
#   `:length_scale_intercept` / `:sd_intercept` (beta0; exactly 1),
#   `:length_scale_slope_z` / `:sd_slope_z` (one coefficient for column z),
#   `:length_scale_ranef_sd` / `:sd_ranef_sd` (sd; exactly 1),
#   `:length_scale_ranef_z` / `:sd_ranef_z` (z; one per term group).
# A role exists only for a hyper with a validated plan, and the intercept /
# ranef roles only for the pieces the plan's formula uses. Per-group hyper
# VALUES (`rho_vec`/`sigma_vec`) are deterministic transforms of group-level
# quantities — inputs to basis construction, not draws to slice — so they get
# no role (spelling decision `0r1uyux` §Descriptor).
function _brm_term_hyper_plans(plan, logical::Symbol, t)
    getf(t) === hsgp || return ()
    plans = _sb_collect_hyper_plans(plan.parent)
    key = _brm_prepared_term_key(t)
    Tuple(p for p in plans if p.lp === logical && p.term_key === key)
end

function _brm_hyper_role_bindings(plans)
    names = Symbol[]
    vals = Symbol[]
    for p in plans
        nm = _sb_hyper_names(p.hyper)
        prefix = p.hyper === :length_scale ? "length_scale" : "sd"
        if p.intercept
            push!(names, Symbol(prefix, "_intercept"))
            push!(vals, nm.beta)
        end
        for column in p.slopes
            push!(names, _brm_hyper_slope_role(p.hyper, column))
            push!(vals, _sb_hyper_slope(p.hyper, column))
        end
        if !isempty(p.ranefs)
            push!(names, Symbol(prefix, "_ranef_sd"))
            push!(vals, nm.sd)
            push!(names, Symbol(prefix, "_ranef_z"))
            push!(vals, nm.z)
        end
    end
    NamedTuple{Tuple(names)}(Tuple(vals))
end

function _brm_term_coordinate_entries(brmi, logical::Symbol)
    predictors = [lp for lp in linear_predictors(brmi) if lp.name === logical]
    length(predictors) == 1 || return NamedTuple[]
    link = only(predictors).link_lhs_fn
    target = _brm_lp_emitted_name(logical, link)
    entries = NamedTuple[]
    # `occurrence` ranks the term among the predictor's terms of the same full
    # key in formula order (the address map keeps that order within a key), the
    # rank its carrier records as `term_occurrence` (`_brm_term_owners`).
    entry(label, t) = (; term=label, value=t, link,
        occurrence=1 + count(e -> _brm_term_full_key(e.value) ===
                                  _brm_term_full_key(t), entries))
    for terms in values(_brm_term_address_map(brmi, logical)), t in terms
        push!(entries, entry(_brm_term_label(getf(t), t, target), t))
    end
    # `ar` has no configurable prior, so the prior address map omits it; its
    # carriers are the predictor's all the same.
    for t in _brm_additive_terms(last(getargs(linear_predictor_op(brmi, logical), 2)))
        t isa ExprColumn && getf(t) === ar || continue
        push!(entries, entry(_brm_term_label(ar, t, target), t))
    end
    entries
end

_brm_output_coordinate_count(output::BRMOutput) =
    isnothing(output.dims) ? nothing : prod(output.dims)

_brm_term_coordinate_count(_f, _t, _parameter, output) =
    _brm_output_coordinate_count(output)
_brm_term_coordinate_count(::typeof(hsgp), t, ::Val{:length_scale}, _output) =
    haskey(getkwargs(t), :periodic) ? 2 :
    (_brm_gp_iso(getkwargs(t), :hsgp) ? 1 : length(getargs(t)))
_brm_term_coordinate_count(::typeof(hsgp), _t, ::Val{:sd}, _output) = 1
function _brm_term_coordinate_count(::typeof(hsgp), t,
                                    ::Val{:basis_weights}, _output)
    kw = getkwargs(t)
    K, _ = _brm_hsgp_options(kw, length(getargs(t)))
    # The periodic basis carries a cosine AND a sine column per harmonic.
    haskey(kw, :periodic) && return 2 * prod(K)
    _brm_gp_cov(kw, :hsgp) === :periodic ? 2 * only(K) : prod(K)
end

"""
    brm_term_coordinates(d::BRMDescriptor, logical::Symbol, constrained_names;
                         term::Symbol, parameter::Symbol)

Resolve one formula term's internal sampled parameter to its exact constrained
posterior coordinates. `logical` names the linear predictor and `term` is the
public term label BRM derives from the formula term alone (for example
`:mo_op_diet` or `:hsgp_op_log_dose`; `hsgp(x, y)` is `:hsgp_x_y`). A term
repeated in several predictors — one `mo(c)` column, or `hsgp(...)` over the
same axes — keeps that one label in each, and `logical` selects whose carriers
resolve. The predictor-scoped `logical` names a repeat's outputs carry in
`brm_outputs(d)` (`:hsgp_alpha_i_x_y`) depend on declaration order and are
not term labels. Supported parameter roles are:

| term | `parameter` |
| --- | --- |
| `mo(...)` | `:simplex` |
| `mo1(...)` | `:simplex`, `:value` |
| ungrouped `hsgp(...)` | `:length_scale`, `:sd`, `:basis_weights`, `:value` |
| grouped `hsgp(...; by=...)` | `:length_scale`, `:sd`, `:value` |
| `hsgp(...)` with hyper-predictor(s) | `:length_scale_intercept`, `:length_scale_slope_z` (for column `z`), `:length_scale_ranef_sd`, `:length_scale_ranef_z`, the corresponding `:sd_…` roles, and `:value` |
| `dar(...)` | `:ar`, `:sd`, `:innovations`, `:value` |
| `rw(...)`, `rw(...; order = 2)` | `:sd`, `:innovations`, `:value` |
| `rw(...; sum_to_zero = true)` | `:sd`, `:structured`, `:value` |
| `cdar(...)` | `:ar`, `:sd`, `:innovations`, `:value` |
| `car(...; type=:bym2)` | `:sd`, `:mixing`, `:structured`, `:unstructured`, `:effects`, `:value` |
| `car(...; type=:icar, scaled=true)` | `:sd`, `:structured`, `:unstructured`, `:effects`, `:value` |
| `car(...; type=:icar)` | `:sd`, `:structured`, `:effects`, `:value` |

A `car` term's label is `:car_<logical>_<area>`. `:effects` is its per-area field
(one coordinate per area of the fitted graph, in sorted label order, islands
included) and, like `:value`, a transformed parameter; `:structured` is the
standardized ICAR field over the areas with neighbours, grouped by connected
component. `:unstructured` is BYM2's standard-normal noise per area, and a scaled
ICAR field's per island (one per island in sorted label order; empty when the
graph has none). For a sum-to-zero `rw`, `:structured` holds the standardized
values `x / sigma` at order 1. At order 2 it holds the mean in units of
`0.001 sigma`, the physical slope per sorted step, and a scale-dependent banded basis
for the second differences. Use `:value` for the field at the observed rows.

`:value` is the term's own collected contribution: the per-row vector this
predictor's occurrence of the term adds to the linear predictor. It is a
transformed parameter, so build `constrained_names` with `include_tp=true`.
For a term repeated in several predictors it is the one selector that reaches
each predictor's own value. `mo(...)` has no `:value`: its output is a design
column that the magnitude coefficient in `beta_pop` scales, so its contribution
combines `brm_population_effect_coordinates(...; coefficient=:mo_<c>)` with the
`:simplex` role.

The returned named tuple contains `logical`, `term`, `parameter`, the owning
[`BRMOutput`](@ref), `coordinates`, and the formula LHS `link` / `inverse_link`.
For example:

```julia
brm_term_coordinates(d, :log_F, constrained_names;
                     term=:mo_op_diet, parameter=:simplex)
brm_term_coordinates(d, :log_F, constrained_names;
                     term=:hsgp_op_log_dose, parameter=:basis_weights)
brm_term_coordinates(d, :log_F, constrained_names;
                     term=:hsgp_op_log_dose, parameter=:value)
```

For a repeated component, pass its logical address, for example
`brm_term_coordinates(d, :population, names; submodel=(:curves, :left),
parameter=:basis_weights)`. The result includes only that member's basis
weights in basis order. When the predictor has several addressable terms,
`term` selects among their labels.

Resolution follows the formula term to its logical term output, then selects a
parameter owned by that declaration. Consumers never construct or parse the
compiler-owned carrier name. Missing or duplicate predictors/terms/owners,
unsupported parameter roles, and descriptor/artifact coordinate drift all
error rather than selecting by descriptor order.

`coordinates` are in carrier element order regardless of the order of
`constrained_names`: each element resolves by its emitted `.i` suffix, so a
reversed or permuted axis returns the same elements a native-ordered axis
does.

On a term whose hyper is predicted (`log(length_scale(...)) ~ ...`), the
`:length_scale` / `:sd` role itself names no sampled carrier and errors,
redirecting to the hyper roles above; the per-group hyper values
(`rho_vec`/`sigma_vec`) are deterministic transforms with no role.

Generated-aware: for an unconditioned program (the same model with the
response column omitted from the data) StanBlocks re-draws every term carrier
from its prior into generated quantities under the same constrained name, so
pass `constrained_names` built with `include_gq=true`
(`BridgeStan.param_names(prob.model; include_tp=true, include_gq=true)`) and
this resolves the GQ carrier exactly as it resolves the sampled `:parameter` in
an ordinary fit; a sampled carrier is preferred when both exist.
"""
function brm_term_coordinates(d::BRMDescriptor, logical::Symbol,
                              constrained_names;
                              term::Union{Nothing,Symbol}=nothing, parameter::Symbol,
                              submodel=nothing)
    inner = d
    call = nothing
    isnothing(submodel) ||
        ((call, inner) = _brm_member_descriptor(d, submodel, "brm_term_coordinates"))
    entry = _brm_term_entry(inner, logical, e -> isnothing(term) || e.term === term,
        isnothing(term) ? "formula term" : "term `$term`")
    term = entry.term
    inner_output = _brm_term_parameter_output(inner, logical, entry, parameter)
    output = if isnothing(call)
        inner_output
    else
        emitted = Symbol(join((call.native_path..., inner_output.name), "_"))
        only(o for o in call.outputs if o.name === emitted)
    end

    coordinates = isnothing(call) ? _brm_element_coordinates(output, constrained_names) :
        _brm_member_element_coordinates(output, constrained_names)
    expected_count = _brm_term_coordinate_count(
        getf(entry.value), entry.value, Val(parameter), inner_output)
    if isnothing(expected_count)
        isempty(coordinates) && error(
            "brm_descriptor: term `$term` parameter role `$parameter` resolves " *
            "to emitted `$(output.name)`, but that carrier is absent from the " *
            "supplied constrained names. Re-reflect the model that produced " *
            "the posterior draws.")
    elseif length(coordinates) != expected_count
        error("brm_descriptor: term `$term` parameter role `$parameter` owns " *
              "$expected_count constrained coordinates but resolves to " *
              "$(length(coordinates)). Re-reflect the model that produced the " *
              "posterior draws.")
    end

    (; logical, term, parameter, output, coordinates,
       link=entry.link, inverse_link=InverseFunctions.inverse(entry.link))
end

# The SB fit of each member of a repeated formula component, in the order of
# the collection axis's keys, or `nothing` when its members fit no formula.
_brm_member_fits(d::BRMDescriptor, axis) = _brm_member_fits(d.plan.preproc, axis)
function _brm_member_fits(preproc, axis)
    recipes = [e for e in values(preproc)
               if e.kind === :collection_cells && e.raw_ref === first(axis.path)]
    isempty(recipes) ? nothing : only(recipes).const_.fits
end

# One member of a repeated formula component, addressed `(collection, key)`:
# its `d.submodels` entry and its own SB fit, whose formula addresses the
# member-scoped resolvers read before selecting the member's elements of the
# parent's stacked carrier.
function _brm_member_fit(d::BRMDescriptor, submodel, caller::AbstractString)
    call = _brm_submodel_entry(d, submodel)
    axis = get(_brm_collection_paths(d.plan.parent), call.native_path, nothing)
    isnothing(axis) && throw(ArgumentError("$caller: `$submodel` is not a repeated formula component"))
    fits = _brm_member_fits(d, axis)
    isnothing(fits) && throw(ArgumentError("$caller: member `$submodel` has no fitted formula terms"))
    call, fits[findfirst(==(call.target), axis.keys)]
end

# The same member with the descriptor of its own SB fit. A member whose program
# reads a value only the parent's call binds, such as a trajectory passed as an
# argument or a `parentblock` margin's port, cannot be traced alone. Its outputs
# then come from the parent's trace of the call, in the member's own names, as
# `_brm_call_parts` labels them (todo `01dzucr`). They carry no published
# `dims`, so a term's coordinate count is checked only where the term itself
# fixes it, as for `hsgp`.
function _brm_member_descriptor(d::BRMDescriptor, submodel, caller::AbstractString)
    call, fit = _brm_member_fit(d, submodel, caller)
    plan = _brm_plan_of(fit)
    any(formal -> !haskey(plan.data, formal), keys(call.inputs)) ||
        return call, brm_descriptor(fit)
    trace = _brm_call_trace(d.stan, call.native_path)
    outputs = _brm_call_outputs(plan, trace)
    call, BRMDescriptor(d.id, d.name, "", plan, trace, (), (), Tuple(outputs), (), (), ())
end

# The member's elements of a parent carrier, in element order: the carrier's
# element-ordered coordinates restricted to the member's own entries.
function _brm_member_element_coordinates(output::BRMOutput, constrained_names)
    selected = Set(_brm_emitted_coordinates(output, constrained_names))
    filter(in(selected), _brm_element_coordinates(output, constrained_names))
end

"""
    brm_length_scale_floor(d::BRMDescriptor, logical::Symbol; term::Symbol,
                           submodel=nothing)

The fitted length-scale validity floor of one `hsgp` term: the value
`length_scale_floor` stands for in that term's `length_scale(...)` prior and
the lower bound of its default declaration. `logical` and `term` address the
term exactly as in [`brm_term_coordinates`](@ref) (`term=:hsgp_t` for
`hsgp(t)`), but no posterior draws are needed: the floor is fitted data.

Returns a `Float64` for an isotropic term (the strictest axis's floor, which
its one length scale is bounded by) and a `Vector{Float64}` with one floor per
axis for `iso=false`. A `k = 1` basis has no usable floor and returns `0.0`.
Grouped (`by=`), periodic, model-derived-axis and hyper-predicted terms are
covered. A descriptor of `reprocess(...; freeze_constants=false)` returns the
re-derived floor. The value is the same whether or not the term's prior names
`length_scale_floor`:

```julia
d = brm_descriptor(builder, df; mod=@__MODULE__)
floor = brm_length_scale_floor(d, :mu; term=:hsgp_t)
"allowed length-scale interval [\$(round(floor; sigdigits=3)), 24.0]"
```

`submodel=(collection, key)` reads one member of a component bound over
records (`for entry in records; blocks[entry.id] ~ comp(entry); end`): the
floor of that member's own term, which `length_scale_floor` stands for in the
member's `length_scale(trend, hsgp(entry.time))` prior. Its term label spells
the record field as the member's formula reads it, `term=:hsgp_entry_time`.

A term that is not an `hsgp` term, or an address that names no unique term,
errors with the available labels.
"""
function brm_length_scale_floor(d::BRMDescriptor, logical::Symbol; term::Symbol,
                                submodel=nothing)
    # A member's own program reads ports that only the parent's call binds, so
    # it cannot be traced alone; its floor is read from that program untraced.
    plan = isnothing(submodel) ? d.plan :
        _brm_plan_of(last(_brm_member_fit(d, submodel, "brm_length_scale_floor")))
    entry = _brm_term_entry(plan.parent, logical, e -> e.term === term, "term `$term`")
    getf(entry.value) === hsgp || error(
        "brm_length_scale_floor: term `$term` on logical predictor `$logical` " *
        "is a `$(nameof(getf(entry.value)))` term; only an `hsgp` term has a " *
        "length-scale validity floor")
    floor = if isnothing(submodel)
        get(_brm_term_owner_output(d, logical, entry).declaration.keywords, :rho_lower, nothing)
    else
        _brm_term_call_keyword(plan, logical, entry, :rho_lower)
    end
    value = floor isa Symbol ? get(plan.data, floor, nothing) : floor
    value isa Union{Real,AbstractVector{<:Real}} || error(
        "brm_length_scale_floor: term `$term` on logical predictor `$logical` " *
        "has no fitted validity floor (found $(repr(floor))). Re-reflect the " *
        "model that produced this descriptor.")
    value isa Real ? Float64(value) : collect(Float64, value)
end

# The one formula term on `logical` that `select` accepts. `what` names the
# selection in the error, so a public label lookup and an internal semantic
# lookup (e.g. by HSGP axes) report the same available labels.
_brm_term_entry(d::BRMDescriptor, logical::Symbol, select, what) =
    _brm_term_entry(d.plan.parent, logical, select, what)
function _brm_term_entry(brmi, logical::Symbol, select, what)
    predictors = [lp for lp in linear_predictors(brmi)
                  if lp.name === logical]
    length(predictors) == 1 || error(
        "brm_descriptor: logical predictor `$logical` resolves to " *
        "$(length(predictors)) formula declarations; expected exactly one " *
        "public term-parameter address.")

    all_entries = _brm_term_coordinate_entries(brmi, logical)
    entries = [e for e in all_entries if select(e)]
    length(entries) == 1 || error(
        "brm_descriptor: $what occurs $(length(entries)) times on logical " *
        "predictor `$logical`; available term labels are " *
        "$(Tuple(sort!(unique(e.term for e in all_entries), by=string))).")
    only(entries)
end

# The logical output that owns one formula term on `logical`: the term's
# collected value, whose declaration carries the term's sampled parameters and
# fitted inputs. Resolved without parsing an emitted name.
function _brm_term_owner_output(d, logical::Symbol, entry)
    owners = _brm_term_owners(d, logical, entry)
    length(owners) == 1 || error(
        "brm_descriptor: term `$(entry.term)` on logical predictor `$logical` has " *
        "$(length(owners)) logical output owners across emitted candidates " *
        "$(_brm_term_owner_labels(getf(entry.value), entry.value, _brm_lp_emitted_name(logical, entry.link))); " *
        "expected exactly one.")
    only(owners)
end

# Every output that can own the term: none when the term emitted nothing (a
# single-level `mo1(c)`), several only for an ambiguous trace.
function _brm_term_owners(d, logical::Symbol, entry)
    emitted_lp = _brm_lp_emitted_name(logical, entry.link)
    # Repeated axes can belong to distinct qualified terms. The emitter
    # records the exact source key beside the carrier it actually chose, and
    # which occurrence of that key it carries (`_sb_record_term_binding!`): the
    # entry's own rank among the predictor's population terms, never a
    # repeat's carrier (`a ~ mo(g) + mo(g)`) or the same term's column inside a
    # random-effect block (`a ~ mo(g) + (mo(g) | s)`). A binding recorded
    # before those fields existed (a replayed artifact) matches as it did then.
    # Once the term recorded anything, its owners come from the records alone.
    key = _brm_term_full_key(entry.value)
    records = [(k, b) for (k, b) in d.plan.bindings if
               get(b, :term_predictor, nothing) === emitted_lp &&
               get(b, :term_key, nothing) === key]
    if !isempty(records)
        recorded = Set(k for (k, b) in records if
            get(b, :term_scope, :population) === :population &&
            get(b, :term_occurrence, entry.occurrence) == entry.occurrence)
        return BRMOutput[o for o in d.outputs if o.logical in recorded &&
            o.declaration !== nothing && o.declaration.target in recorded]
    end
    owners = BRMOutput[]
    for label in _brm_term_owner_labels(getf(entry.value), entry.value, emitted_lp)
        append!(owners, BRMOutput[
            o for o in d.outputs
            if o.logical === label && !isnothing(o.declaration) &&
               _brm_term_owner_matches(
                   d.plan, getf(entry.value), entry.value, o)
        ])
        isempty(owners) || break
    end
    owners
end

# A keyword argument of the call that binds a term's carrier in `plan`'s
# untraced program, `carrier ~ submodel(; key = value, ...)`. The carrier is the
# one the emitter recorded for this occurrence of the term, as in
# `_brm_term_owners`.
function _brm_term_call_keyword(plan, logical::Symbol, entry, key::Symbol)
    emitted_lp = _brm_lp_emitted_name(logical, entry.link)
    term_key = _brm_term_full_key(entry.value)
    carriers = Set(k for (k, b) in plan.bindings if
        get(b, :term_predictor, nothing) === emitted_lp &&
        get(b, :term_key, nothing) === term_key &&
        get(b, :term_scope, :population) === :population &&
        get(b, :term_occurrence, entry.occurrence) == entry.occurrence)
    found = Any[]
    for statement in plan.model.model.args
        Meta.isexpr(statement, :call, 3) && statement.args[1] === :~ &&
            _sb_plan_lhs_name(statement.args[2]) in carriers || continue
        call = statement.args[3]
        Meta.isexpr(call, :call) && length(call.args) >= 2 &&
            Meta.isexpr(call.args[2], :parameters) || continue
        for argument in call.args[2].args
            Meta.isexpr(argument, :kw, 2) && argument.args[1] === key &&
                push!(found, argument.args[2])
        end
    end
    length(found) == 1 || error(
        "brm_descriptor: term `$(entry.term)` on logical predictor `$logical` " *
        "binds $(length(found)) `$key` arguments in its program; expected one.")
    only(found)
end

# The term-prior class behind each public parameter role a known value can hold.
const _BRM_TERM_ROLE_CLASS = (; sd=:term_sd, length_scale=:term_length_scale,
                               spatial_length=:term_length_scale,
                               temporal_length=:term_length_scale,
                               ar=:term_ar, mixing=:term_mixing)

"""
The value `=` on its address holds one parameter role of a formula term at
(`length_scale(lp, hsgp(x)) = 150.0`), or `nothing` when the role is sampled
or the term has no such role.
"""
function _brm_term_known_value(brmi::BRMI, logical::Symbol, term, parameter::Symbol)
    assigned = _brm_term_assigned_value(brmi, logical, term, parameter)
    _brm_is_known_term_value(assigned) ? assigned.value : nothing
end

"""
The expression `=` on its address sets one parameter role of a formula term
to when it reads model values (`sd(lp, hsgp(x)) = sqrt(log1pexp(s))`), as a
`_BRMDerivedTermValue`, or `nothing`.
"""
function _brm_term_derived_value(brmi::BRMI, logical::Symbol, term, parameter::Symbol)
    assigned = _brm_term_assigned_value(brmi, logical, term, parameter)
    _brm_is_derived_term_value(assigned) ? assigned : nothing
end

# The known or derived value `=` on its address sets one parameter role of a
# formula term to, or `nothing` when the role is sampled or absent: either way
# the role is no coordinate of either backend.
function _brm_term_assigned_value(brmi::BRMI, logical::Symbol, term, parameter::Symbol)
    class = get(_BRM_TERM_ROLE_CLASS, parameter, nothing)
    isnothing(class) && return nothing
    term isa ExprColumn || return nothing
    component = parameter === :spatial_length ? :space :
                parameter === :temporal_length ? :time : nothing
    slots = [slot for slot in _brm_term_prior_slots(term)
             if slot.class === class && slot.component === component]
    length(slots) == 1 || return nothing
    per_term = _brm_term_override(
        get(_brm_resolve_term_priors(brmi), logical, Dict()), term)
    entry = isnothing(per_term) ? nothing : get(per_term, only(slots).name, nothing)
    isnothing(entry) && return nothing
    _brm_is_assigned_term_value(entry.spec.expression) ? entry.spec.expression : nothing
end

# The declaration-owned output that carries one parameter role of a formula
# term, resolved from the term to its logical owner without parsing a name.
function _brm_term_parameter_output(d::BRMDescriptor, logical::Symbol, entry,
                                    parameter::Symbol)
    term = entry.term
    known = _brm_term_known_value(d.plan.parent, logical, entry.value, parameter)
    isnothing(known) || error(
        "brm_descriptor: term `$term` on logical predictor `$logical` holds its " *
        "`$parameter` at the known value $known (`$parameter(...) = value`); it " *
        "is not a parameter and has no posterior coordinate.")
    derived = _brm_term_derived_value(d.plan.parent, logical, entry.value, parameter)
    isnothing(derived) || error(
        "brm_descriptor: term `$term` on logical predictor `$logical` sets its " *
        "`$parameter` to `$derived`, a value computed from model values; it is " *
        "not a parameter and has no posterior coordinate. Read the parameters " *
        "it is computed from.")
    value_output = _brm_term_owner_output(d, logical, entry)
    owner = value_output.declaration

    bindings = _brm_term_parameter_bindings(getf(entry.value), entry.value)
    hyper_plans = _brm_term_hyper_plans(d.plan, logical, entry.value)
    hyper_bindings = _brm_hyper_role_bindings(hyper_plans)
    bindings = merge(bindings, hyper_bindings)
    roles = _brm_term_has_value(getf(entry.value)) ?
        (keys(bindings)..., :value) : keys(bindings)
    # The term's collected value is the owner output itself: the carrier this
    # predictor's occurrence of the term emits, under the shared formula label.
    parameter === :value && :value in roles && return value_output
    if parameter in (:length_scale, :sd) &&
       any(p -> p.hyper === parameter, hyper_plans)
        roles = Tuple(k for k in keys(hyper_bindings) if
                      startswith(String(k), String(parameter)))
        error("brm_descriptor: term `$term` on logical predictor `$logical` " *
              "predicts `$parameter` with a hyper-predictor, so `$parameter` " *
              "names no sampled carrier; address the sampled hyper " *
              "coefficients under $roles instead.")
    end
    haskey(bindings, parameter) || error(
        "brm_descriptor: term `$term` on logical predictor `$logical` exposes " *
        "no parameter role `$parameter`; available roles are $(roles).")
    binding = getproperty(bindings, parameter)
    expected = Symbol(_brm_stan_name(owner), :_, binding)
    idxs = _brm_term_role_indices(d.outputs, getf(entry.value), parameter,
               o -> !isnothing(o.declaration) &&
                    o.declaration.target === owner.target && o.name === expected)
    length(idxs) == 1 || error(
        "brm_descriptor: term `$term` on logical predictor `$logical` resolves " *
        "parameter role `$parameter` to $(length(idxs)) declaration-owned " *
        "posterior carriers; expected exactly one. Re-reflect the model that " *
        "produced the posterior draws.")
    d.outputs[only(idxs)]
end

# The fitted level order, including a recoded reference, belongs to the
# preprocessing record. The predictor binding says which blocks it emitted
# and which of them (if any) owns a cell mean for every level.
function _sb_fitted_cats(plan::GenerativePlan, logical::Symbol, link)
    emitted = _brm_lp_emitted_name(logical, link)
    binding = get(plan.bindings, emitted, (;))
    if !haskey(binding, :categorical)
        _sb_needs_design_record(plan, logical) || return ()
        error("brm_descriptor: predictor `$logical` has no fitted factor record. Rebuild the model.")
    end
    map(binding.categorical) do cat
        address = cat.address
        key = Symbol(address, :_idx)
        record = get(plan.preproc, key, nothing)
        (!isnothing(record) && record.kind === :factor) || error(
            "brm_descriptor: categorical predictor `$address` resolves to no " *
            "fitted factor preprocessing record at `$key`. Re-reflect the model " *
            "that produced the posterior draws.")
        levels = record.const_
        isempty(levels) && error(
            "brm_descriptor: categorical predictor `$address` has an empty fitted level set.")
        n_levels_key = Symbol(address, :_n_levels)
        n_levels = get(plan.data, n_levels_key, nothing)
        n_levels isa Integer && n_levels == length(levels) || error(
            "brm_descriptor: categorical predictor `$address` has " *
            "$(length(levels)) frozen levels but emitted level count " *
            "$(repr(n_levels)) at `$n_levels_key`. Re-reflect the model that " *
            "produced the posterior draws.")
        (; _sb_categorical_block(emitted, address, cat.cellmeans, levels)...,
           raw_ref=record.raw_ref)
    end
end

function _sb_coefficient_layout(plan::GenerativePlan, lhs::Symbol)
    op = _sb_population_formula(plan.parent, lhs; fitted=plan)
    isnothing(op) && return nothing
    link, _ = _peel_lp_lhs(first(getargs(op, 2)))
    emitted = _brm_lp_emitted_name(lhs, link)
    binding = get(plan.bindings, emitted, (;))
    columns = haskey(binding, :full_design) ? binding.full_design :
        something(_brm_population_design_columns(plan.bindings, Symbol(:pop_, emitted)), ())
    (; columns, cats=_sb_fitted_cats(plan, lhs, link))
end

Base.@nospecializeinfer _sb_effect_prior_overrides(@nospecialize(plan::GenerativePlan); provenance=false) =
    _sb_effect_prior_overrides(plan.parent; provenance, fitted=plan)

_brm_categorical_effect_entries(d::BRMDescriptor, logical::Symbol, link) =
    _brm_categorical_effect_entries(d.plan, logical, link)

function _brm_categorical_effect_entries(plan::GenerativePlan, logical::Symbol, link)
    map(_sb_fitted_cats(plan, logical, link)) do cat
        predictor = _sb_factor_source_column(cat.raw_ref)
        decoded = cat.raw_ref isa _SBFactorSource ?
            [_sb_factor_source_level(cat.raw_ref, level) for level in cat.levels] :
            collect(cat.levels)
        (; predictor, address=cat.address, emitted=cat.emitted,
           coding=cat.cellmeans ? :cellmeans : :treatment,
           reference_level=cat.cellmeans ? nothing : first(decoded),
           nonreference_levels=cat.cellmeans ? decoded : decoded[2:end])
    end
end

# `_sb_cat` and `_sb_cat_normal` both bind the contrast vector as `beta`.
# Compose that BRM-owned binding with the formula-derived block name, just as
# `brm_term_coordinates` composes a term's declared parameter binding with its
# owner. Selecting every declaration internal is too broad: an R2D2
# categorical declaration also owns its derived scale, and future lowering may
# add further internals without changing the contrast carrier. This is a
# forward emitter rule, not parsing of a posterior name.
_brm_categorical_carrier(block::Symbol) = Symbol(block, :_beta)

function _brm_categorical_effect_coordinates(d::BRMDescriptor,
                                             logical::Symbol,
                                             coefficient::Symbol,
                                             constrained_names,
                                             entry, block::Symbol)
    entries = [e for e in _brm_categorical_effect_entries(d, logical, entry.link)
               if e.emitted === block]
    length(entries) == 1 || error(
        "brm_descriptor: categorical address `$coefficient` on logical " *
        "predictor `$logical` resolves to $(length(entries)) fitted formula " *
        "terms; expected exactly one.")
    categorical = only(entries)

    expected = _brm_categorical_carrier(block)
    idxs = _brm_carrier_indices(d.outputs,
               o -> !isnothing(o.declaration) && o.declaration.target === block &&
                    o.name === expected)
    length(idxs) == 1 || error(
        "brm_descriptor: categorical address `$coefficient` on logical " *
        "predictor `$logical` resolves to block `$block`, which owns " *
        "$(length(idxs)) parameter carriers; expected exactly one.")
    output = d.outputs[only(idxs)]

    coordinates = _brm_element_coordinates(output, constrained_names)
    expected_count = length(categorical.nonreference_levels)
    length(coordinates) == expected_count || error(
        "brm_descriptor: categorical address `$coefficient` on logical " *
        "predictor `$logical` owns $expected_count " *
        (categorical.coding === :cellmeans ? "cell means" : "treatment contrasts") *
        " but resolves to $(length(coordinates)) constrained coordinates. " *
        "Re-reflect the model that produced the posterior draws.")
    _brm_categorical_result(logical, coefficient, output, coordinates,
                            categorical, entry)
end

# A plain `String` column has no contrast block: the shared design codes it into
# level-indicator columns `<c>_lvl_<k>` of the predictor's own `beta_pop`, and
# its column name addresses them all, as `effect(lp, c)` does. Returns the
# claimed columns in carrier order, or `nothing` when `coefficient` is no such
# block address. Level indicators are never absorbed by an exact-total block
# (`_sb_total_group_level_columns` skips them, as it skips a CategoricalVector
# column's contrast block), so they always sit in the conventional carrier.
_brm_is_level_indicator(column) =
    column.preprocess isa _BRMPopulationPreprocess &&
    column.preprocess.kind === :population_factor_dummy

_brm_is_design_block_column(column) =
    column.preprocess isa _BRMPopulationPreprocess &&
    column.preprocess.kind in (:population_factor_dummy, :matrix_column)

# The block addresses of a population design: the column name of each string
# factor and numeric matrix, which claims all the columns the term emitted.
function _brm_design_block_addresses(bindings, block::Symbol)
    columns = _brm_population_design_columns(bindings, block)
    isnothing(columns) && return Symbol[]
    sort!(unique!(Symbol[a for c in columns if _brm_is_design_block_column(c)
                         for a in c.effect_addresses if a !== c.label]))
end

function _brm_design_block_columns(d::BRMDescriptor, logical::Symbol,
                                   coefficient::Symbol, entry)
    bindings = hasproperty(d.plan, :bindings) ? d.plan.bindings : Dict()
    columns = _brm_population_design_columns(bindings, entry.block)
    isnothing(columns) && return nothing
    claimed = [c for c in columns
               if c.label !== coefficient && coefficient in c.effect_addresses &&
                  _brm_is_design_block_column(c)]
    isempty(claimed) && return nothing
    blocks = unique(c.effect_block for c in claimed)
    length(blocks) == 1 || error(
        "brm_descriptor: block address `$coefficient` on logical " *
        "predictor `$logical` claims columns of $(length(blocks)) " *
        "design terms $(Tuple(blocks)); address one of them by its own name.")
    claimed
end

function _brm_design_block_coordinates(d::BRMDescriptor, logical::Symbol,
                                       coefficient::Symbol, constrained_names, entry, columns)
    idxs = _brm_carrier_indices(d.outputs,
               o -> o.role === :population_effect && !isnothing(o.declaration) &&
                    o.declaration.target === entry.block && o.name !== entry.block)
    length(idxs) == 1 || error(
        "brm_descriptor: block address `$coefficient` on logical " *
        "predictor `$logical` resolves to population block `$(entry.block)`, " *
        "which owns $(length(idxs)) parameter carriers; expected exactly one.")
    output = d.outputs[only(idxs)]
    labels = output.labels
    isnothing(labels) && error(
        "brm_descriptor: population carrier `$(output.name)` for logical " *
        "predictor `$logical` has no coefficient labels; re-reflect the model " *
        "that produced the posterior draws.")
    all_coordinates = _brm_element_coordinates(output, constrained_names)
    length(all_coordinates) == length(labels) || error(
        "brm_descriptor: population carrier `$(output.name)` has " *
        "$(length(labels)) coefficient labels but resolves to " *
        "$(length(all_coordinates)) constrained coordinates. Re-reflect the " *
        "model that produced the posterior draws.")
    positions = map(columns) do c
        p = findall(==(c.label), labels)
        length(p) == 1 || error(
            "brm_descriptor: design column `$(c.label)` of block address " *
            "`$coefficient` occurs $(length(p)) times on population carrier " *
            "`$(output.name)`; re-reflect the model.")
        only(p)
    end
    if first(columns).preprocess.kind === :matrix_column
        return (; logical, coefficient, output, coordinates=all_coordinates[positions],
                   link=entry.link, inverse_link=InverseFunctions.inverse(entry.link), recovered=false)
    end
    # Treatment coding starts at level 2; cell means keep level 1.
    cellmeans = first(columns).preprocess.const_.level == 1
    categorical = (; predictor=first(columns).source,
                     coding=cellmeans ? :cellmeans : :treatment,
                     reference_level=cellmeans ? nothing :
                         _brm_population_level_value(first(columns), 1),
                     nonreference_levels=[_brm_population_level_value(c)
                                          for c in columns])
    _brm_categorical_result(logical, coefficient, output,
                            all_coordinates[positions], categorical, entry)
end

function _brm_categorical_result(logical::Symbol, coefficient::Symbol, output,
                                 coordinates, categorical, entry)
    cellmeans = categorical.coding === :cellmeans
    # Treatment coding pairs every non-reference level with the reference;
    # cell-mean coding has no reference, so each level owns its coordinate.
    contrasts = cellmeans ? NamedTuple[] : [
        (; nonreference_level=level,
           reference_level=categorical.reference_level,
           coordinate)
        for (level, coordinate) in
            zip(categorical.nonreference_levels, coordinates)
    ]
    cells = cellmeans ? [
        (; level, coordinate)
        for (level, coordinate) in
            zip(categorical.nonreference_levels, coordinates)
    ] : NamedTuple[]

    (; logical, coefficient, predictor=categorical.predictor, output,
       coordinates, coding=categorical.coding, contrasts, cells,
       reference_level=categorical.reference_level,
       nonreference_levels=categorical.nonreference_levels,
       link=entry.link,
       inverse_link=InverseFunctions.inverse(entry.link))
end

"""
    brm_population_effect_coordinates(d::BRMDescriptor, logical::Symbol,
                                      constrained_names;
                                      coefficient=:Intercept, submodel=nothing)

Resolve one formula-level population coefficient or categorical contrast block
to its exact constrained posterior coordinates without constructing or parsing
an emitted `pop_*` / `cat_*` name. Returns a named tuple with:

- `logical` / `coefficient` — the public formula address;
- `output` — the owning coefficient or contrast [`BRMOutput`](@ref);
- `coordinates` — the matching indices in `constrained_names`;
- `link` — the function applied on the formula LHS (`identity`, `log`, …);
- `inverse_link` — the transform from the fitted linear-predictor scale back to
  the declared quantity (`identity`, `exp`, …);
- `recovered` — `true` when the coefficient was absorbed by an exact
  total-coefficient or a sum-to-zero block and the coordinates address its
  recovered generated carrier rather than a sampled parameter (`false`
  otherwise; categorical contrast blocks are never absorbed, so the categorical
  result omits it).

A categorical predictor is addressed by the formula column, just like its
`effect(logical, column)` prior. Its result additionally contains `predictor`,
`coding`, the frozen `reference_level` and ordered `nonreference_levels`, plus
`contrasts`, which pairs every non-reference level with its reference level and
exact constrained coordinate. A cell-mean coded block (`coding === :cellmeans`,
the first categorical term of a predictor without an intercept) has no
reference: `reference_level === nothing`, `nonreference_levels` lists every
level, `contrasts` is empty and `cells` pairs each level with its coordinate. For example, `coefficient=:indication` resolves
the K-1 block in `log(Vc) ~ 1 + indication`; the block's emitted spelling stays
private. A `factor(g; ref=3)` term remains addressable as `coefficient=:g` and
reports the fitted reference and contrast order after recoding. A plain
`Vector{String}` column has no contrast block of its own: its level columns sit
in the predictor's population coefficient vector, so `output` is that carrier,
but the result has the same shape and its levels are the column's strings.

For `log(Vc) ~ 1 + weight`, ask for `logical=:Vc`. The returned intercept is on
the log scale, `link === log`, and `inverse_link === exp`; the emitted
`pop_log_Vc_beta_pop` spelling remains private.

A member of a component repeated over records
(`for entry in records; blocks[entry.id] ~ component(entry); end`) is
addressed by its keyed `submodel`, as in [`brm_term_coordinates`](@ref) and
[`brm_ranef_sd_coordinates`](@ref): with `shift ~ 1 + (1 | q | entry.site)`
in the component,
`brm_population_effect_coordinates(d, :shift, names; submodel=(:blocks, :left))`
returns the left member's intercept. `logical` and `coefficient` are the
member formula's own addresses, the result also carries `submodel` (the
member's address), and `recovered` is `false`. The member's numeric
coefficients are addressed; a categorical contrast block inside a member is
not.

Resolution is fail-closed. Missing or duplicate logical predictors, missing or
duplicate population carriers, unavailable/duplicate coefficient labels, and
descriptor/artifact coordinate drift all error rather than selecting by
descriptor order.

Axis-order free: `constrained_names` may list the carrier's elements in any
order — each labelled element resolves by its emitted `.i` suffix, so a
reversed or permuted axis returns the same elements a native-ordered axis
does (a single-element carrier is trivially order-free). [`brm_output_coordinates`](@ref)
is the deliberate exception: a whole-carrier slice preserves axis order.

Generated-aware: for an unconditioned program (the same model with the
response column omitted from the data), the numeric coefficient and categorical
contrast carriers move from `parameters` into generated quantities under the
same constrained names, so pass `constrained_names` built with `include_gq=true`
(`BridgeStan.param_names(prob.model; include_tp=true, include_gq=true)`) and
this resolves the GQ carrier exactly as it resolves the sampled `:parameter` in
an ordinary fit — including the coefficient `labels`, so an unconditioned
descriptor keeps its addressable population coordinates. A sampled carrier is
preferred when both exist.

Exact-total aware: when an exact total-coefficient block absorbed the requested
coefficient, the conventional population carrier cannot address it — the
coefficient was integrated out of the sampled model, not merely moved. The
compiled model still exposes the recovered coefficient in generated quantities
(`TotalEffectBlock.population`, indexed like `population_columns`), and this
query resolves it there: the returned `output` is the recovered carrier, the
`coordinates` index it, and `recovered` is `true` (a sampled conventional
resolution carries `recovered=false`). The link pair is the predictor's either
way. A recovered draw is one exact conditional sample per posterior draw, so it
carries conditional RNG noise a sampled parameter does not; consumers that need
sampled-frame quantities must refuse `recovered=true` loudly rather than mix
the two frames silently.

Sum-to-zero aware: a sum-to-zero block (`s2z_groups`) integrates its block
means `μ` into the population coefficients it matches, so the sampled
`theta = β + B μ` is not the conventional coefficient `β`. Such a coefficient
resolves to the recovered conventional coefficients `theta - B μ` in generated
quantities, with `recovered=true`. It pairs with the recovered effects `r + μ`
that [`brm_ranef_draws`](@ref) reports for the block: both use the same `μ`
draw, so a row's `X β + Z b` equals the sampled `X theta + Z r` exactly, with
no recovery noise, and `inverse_link(population + effect)` is a level's own
value. Names without generated quantities are refused with the remedy
(`include_gq=true`).
"""
function brm_population_effect_coordinates(d::BRMDescriptor, logical::Symbol,
                                           constrained_names;
                                           coefficient::Symbol=:Intercept, submodel=nothing)
    isnothing(submodel) || return _brm_member_population_effect_coordinates(
        d, logical, constrained_names, coefficient, submodel)
    entries = [e for e in _brm_population_effect_entries(d.plan.parent)
               if e.logical === logical]
    length(entries) == 1 || error(
        "brm_descriptor: logical predictor `$logical` resolves to " *
        "$(length(entries)) formula declarations; expected exactly one public " *
        "population-effect address.")
    entry = only(entries)

    categorical = _sb_cat_address_map(_sb_fitted_cats(d.plan, logical, entry.link))
    categorical_block = get(categorical, coefficient, nothing)
    if !isnothing(categorical_block)
        numeric_labels = _brm_population_labels(d.plan.bindings, entry.block)
        coefficient in something(numeric_labels, ()) && error(
            "brm_descriptor: coefficient `$coefficient` on logical predictor " *
            "`$logical` names both a beta_pop coefficient and a categorical " *
            "contrast block; use an unambiguous formula address.")
        return _brm_categorical_effect_coordinates(
            d, logical, coefficient, constrained_names, entry,
            categorical_block)
    end
    design_block = _brm_design_block_columns(d, logical, coefficient, entry)
    isnothing(design_block) || return _brm_design_block_coordinates(
        d, logical, coefficient, constrained_names, entry, design_block)

    # The coefficient vector is the block INTERNAL (name !== target); the block
    # RESULT (name === target) is the linear-predictor value. `name !== block`
    # is load-bearing for a prior program, where the block result assignment is
    # ALSO a generated quantity under the same target (see _brm_carrier_indices).
    idxs = _brm_carrier_indices(d.outputs,
               o -> o.role === :population_effect && !isnothing(o.declaration) &&
                    o.declaration.target === entry.block && o.name !== entry.block)
    # A conventional AMBIGUITY fails closed before any fallback: the recovered
    # carrier must never mask contradictory conventional metadata. Only ABSENCE
    # (zero carriers, missing labels, or a missing label) falls through to the
    # exact-total recovery below.
    length(idxs) <= 1 || error(
        "brm_descriptor: logical predictor `$logical` resolves to population " *
        "block `$(entry.block)`, which owns $(length(idxs)) parameter " *
        "carriers; expected exactly one.")
    if length(idxs) == 1
        output = d.outputs[only(idxs)]
        labels = output.labels
        if !isnothing(labels)
            label_indices = findall(==(coefficient), labels)
            if length(label_indices) == 1
                all_coordinates = _brm_element_coordinates(output, constrained_names)
                length(all_coordinates) == length(labels) || error(
                    "brm_descriptor: population carrier `$(output.name)` has " *
                    "$(length(labels)) coefficient labels but resolves to " *
                    "$(length(all_coordinates)) constrained coordinates. Re-reflect the " *
                    "model that produced the posterior draws.")
                return (; logical, coefficient, output,
                           coordinates=all_coordinates[label_indices],
                           link=entry.link,
                           inverse_link=InverseFunctions.inverse(entry.link),
                           recovered=false)
            end
        end
    end

    # Recovered fallback: the coefficient may have been absorbed by an exact
    # total-coefficient or a sum-to-zero block, in which case the recovered
    # generated carrier addresses it. A sampled conventional resolution above
    # always wins.
    blocks = _brm_absorbing_blocks(d, logical)
    recovered = _brm_recovered_population_coordinates(
        d, logical, coefficient, constrained_names, entry, blocks)
    isnothing(recovered) || return recovered

    # Neither the conventional carrier nor any absorbing block addresses the
    # coefficient: the original failures, unchanged. A predictor whose every
    # population column an absorbing block took (`1 + (1 | g)` under S2Z) has
    # no conventional carrier, so it names the absorbed labels instead.
    isempty(idxs) && !isempty(blocks) && error(
        "brm_descriptor: coefficient `$coefficient` occurs 0 times on logical " *
        "predictor `$logical`; available labels are " *
        "$(Tuple(unique!(vcat(sort!(collect(keys(categorical))),
                              Symbol[c for b in blocks for c in b.population_columns])))).")
    length(idxs) == 1 || error(
        "brm_descriptor: logical predictor `$logical` resolves to population " *
        "block `$(entry.block)`, which owns $(length(idxs)) parameter " *
        "carriers; expected exactly one.")
    output = d.outputs[only(idxs)]

    labels = output.labels
    isnothing(labels) && error(
        "brm_descriptor: population carrier `$(output.name)` for logical " *
        "predictor `$logical` has no coefficient labels; this formula shape " *
        "does not expose a stable population-coordinate address.")
    label_indices = findall(==(coefficient), labels)
    # Absorbed labels are addressable through the recovery above, so they are
    # available labels too. Models without an absorbing block for this
    # predictor report exactly the conventional set, as before.
    recovered_labels = Symbol[c for b in blocks for c in b.population_columns]
    design_blocks = _brm_design_block_addresses(
        hasproperty(d.plan, :bindings) ? d.plan.bindings : Dict(), entry.block)
    available = unique!(vcat(copy(labels), sort!(collect(keys(categorical))),
                             design_blocks, recovered_labels))
    length(label_indices) == 1 || error(
        "brm_descriptor: coefficient `$coefficient` occurs $(length(label_indices)) " *
        "times on logical predictor `$logical`; available labels are " *
        "$(Tuple(available)).")
    # Unreachable: one carrier with present labels and exactly one match
    # returned from the conventional attempt above.
end

# One member's population block, read from the plan of the member's own SB fit:
# its formula entry, binding, prior scheme, coefficient labels and the name of
# its coefficient carrier, as `_brm_label_population!` labels it. The member's
# fit is never transpiled: a member that puts a margin in the parent's block
# reads it through inputs only the parent's call binds, so that fit alone is
# no Stan program.
function _brm_member_population_block(fit, logical::Symbol, address, caller::AbstractString)
    plan = _brm_plan_of(fit)
    entries = [e for e in _brm_population_effect_entries(plan.parent) if e.logical === logical]
    length(entries) == 1 || error(
        "$caller: logical predictor `$logical` of member `$address` resolves " *
        "to $(length(entries)) formula declarations; expected exactly one public " *
        "population-effect address.")
    entry = only(entries)
    absorbing = [b for b in Iterators.flatten((total_effect_blocks(plan), s2z_effect_blocks(plan)))
                 if b.predictor === logical]
    isempty(absorbing) || error(
        "$caller: logical predictor `$logical` of member `$address` has its " *
        "coefficients in a $(_brm_absorbing_block_kind(first(absorbing))) block, " *
        "which a member does not address yet.")
    binding = get(plan.bindings, entry.block, nothing)
    kind = !isnothing(binding) && hasproperty(binding, :prior_scheme) ?
        binding.prior_scheme.kind : :ordinary
    classes = _brm_population_classes(plan.bindings, entry.block)
    labels = _brm_population_labels(plan.bindings, entry.block)
    isnothing(labels) && error(
        "$caller: population block of logical predictor `$logical` of member " *
        "`$address` has no coefficient labels; this formula shape does not expose a " *
        "stable population-coordinate address.")
    isnothing(classes) || (labels = _brm_class_labels(labels, classes))
    carrier = Symbol(entry.block, isnothing(classes) ? :_beta_pop : :_beta_flat)
    (; entry, kind, labels, carrier)
end

# The parent's stacked carrier of one member's coefficients: the member's own
# carrier name under the call's native path, which must name exactly one
# output of the call.
function _brm_member_population_carrier(call, block, address, caller::AbstractString)
    emitted = Symbol(join((call.native_path..., block.carrier), "_"))
    outputs = [o for o in call.outputs if o.name === emitted]
    length(outputs) == 1 || error(
        "$caller: member `$address` population carrier `$(block.carrier)` " *
        "resolves to $(length(outputs)) carriers of the parent model; expected exactly one.")
    only(outputs)
end

# One member's population coefficient: the label resolves on the member's own
# fit, whose coefficient carrier the parent stacks over members, and the
# member's elements of that stacked carrier hold its coefficients in label
# order. Each mismatch between the two is refused, never guessed.
function _brm_member_population_effect_coordinates(d::BRMDescriptor, logical::Symbol,
                                                   constrained_names, coefficient::Symbol,
                                                   submodel)
    caller = "brm_population_effect_coordinates"
    call, fit = _brm_member_fit(d, submodel, caller)
    address = _brm_submodel_address(call)
    block = _brm_member_population_block(fit, logical, address, caller)
    (; entry, labels) = block
    label_indices = findall(==(coefficient), labels)
    length(label_indices) == 1 || error(
        "brm_descriptor: coefficient `$coefficient` occurs $(length(label_indices)) " *
        "times on logical predictor `$logical` of member `$address`; available " *
        "labels are $(Tuple(labels)).")
    output = _brm_member_population_carrier(call, block, address, caller)
    coordinates = _brm_member_element_coordinates(output, constrained_names)
    length(coordinates) == length(labels) || error(
        "brm_descriptor: member `$address` population carrier has $(length(labels)) " *
        "coefficient labels but resolves to $(length(coordinates)) constrained " *
        "coordinates. Re-reflect the model that produced the posterior draws.")
    (; logical, coefficient, output, coordinates=coordinates[label_indices],
       link=entry.link, inverse_link=InverseFunctions.inverse(entry.link),
       recovered=false, submodel=address)
end

# The recovered generated carrier of an absorbing block, indexed like its
# `population_columns`: an exact total block's population coefficients, and an
# S2Z block's conventional coefficients `theta - B μ` (its `population` is the
# sampled `theta`, which also carries the block means).
_brm_recovered_population(block::TotalEffectBlock) = block.population
_brm_recovered_population(block::S2ZEffectBlock) = block.coefficients
_brm_absorbing_block_kind(::TotalEffectBlock) = "exact total-coefficient"
_brm_absorbing_block_kind(::S2ZEffectBlock) = "sum-to-zero"

# The exact total-coefficient and sum-to-zero blocks of logical predictor
# `logical`, the blocks that can absorb its population columns.
_brm_absorbing_blocks(d::BRMDescriptor, logical::Symbol) =
    hasproperty(d.plan, :bindings) ?
        [b for b in Iterators.flatten((total_effect_blocks(d.plan),
                                       s2z_effect_blocks(d.plan)))
         if b.predictor === logical] : []

# Resolve a coefficient absorbed by an exact total-coefficient or sum-to-zero
# block to its recovered generated carrier. Returns `nothing` when no block of
# this predictor claims the coefficient, so the caller falls through to its
# conventional failures; every contradiction (two blocks, a duplicated absorbed
# label, a missing or ambiguous recovered carrier, labels that disagree with the
# descriptor, descriptor/artifact coordinate drift) errors rather than guessing.
# A predictor has at most one absorbing block: the emitter builds either an
# exact total block or an S2Z block for it, never both.
function _brm_recovered_population_coordinates(d::BRMDescriptor, logical::Symbol,
                                               coefficient::Symbol, constrained_names,
                                               entry, blocks)
    length(blocks) <= 1 || error(
        "brm_descriptor: logical predictor `$logical` resolves to " *
        "$(length(blocks)) exact total-coefficient or sum-to-zero blocks; " *
        "expected at most one.")
    isempty(blocks) && return nothing
    block = only(blocks)
    kind = _brm_absorbing_block_kind(block)
    carrier = _brm_recovered_population(block)
    positions = findall(==(coefficient), block.population_columns)
    isempty(positions) && return nothing
    length(positions) == 1 || error(
        "brm_descriptor: coefficient `$coefficient` occurs $(length(positions)) " *
        "times in the recovered population columns of logical predictor " *
        "`$logical`; expected exactly one.")
    ridxs = _brm_carrier_indices(d.outputs,
                o -> o.role === :population_effect && o.name === carrier)
    length(ridxs) == 1 || error(
        "brm_descriptor: logical predictor `$logical` has a $kind block " *
        "whose recovered carrier `$carrier` matches $(length(ridxs)) " *
        "draw carriers; expected exactly one.")
    routput = d.outputs[only(ridxs)]
    rlabels = routput.labels
    isnothing(rlabels) && error(
        "brm_descriptor: recovered carrier `$carrier` for logical " *
        "predictor `$logical` has no coefficient labels; re-reflect the model " *
        "that produced the posterior draws.")
    rindices = findall(==(coefficient), rlabels)
    length(rindices) == 1 || error(
        "brm_descriptor: absorbed coefficient `$coefficient` occurs " *
        "$(length(rindices)) times on recovered carrier `$carrier` " *
        "(labels are $(Tuple(rlabels))); the descriptor and the $kind block " *
        "disagree — re-reflect the model.")
    rcoordinates = _brm_element_coordinates(routput, constrained_names)
    isempty(rcoordinates) && routput.kind === :generated_quantity && error(
        "brm_descriptor: coefficient `$coefficient` of logical predictor " *
        "`$logical` was absorbed by a $kind block and is recovered in " *
        "generated quantities (`$carrier`); pass constrained names that include " *
        "them (`include_gq=true`).")
    length(rcoordinates) == length(rlabels) || error(
        "brm_descriptor: recovered carrier `$carrier` has " *
        "$(length(rlabels)) coefficient labels but resolves to " *
        "$(length(rcoordinates)) constrained coordinates. Re-reflect the " *
        "model that produced the posterior draws.")
    (; logical, coefficient, output=routput,
       coordinates=rcoordinates[rindices],
       link=entry.link,
       inverse_link=InverseFunctions.inverse(entry.link),
       recovered=true)
end

"""
    brm_ranef_sd_coordinates(d::BRMDescriptor, logical::Symbol, constrained_names;
                             id::Symbol, coefficient=:Intercept,
                             submodel=nothing, relative=false)

Resolve one margin's FITTED between-group standard deviation (`tau`) in a shared
correlated random-effect block to its exact constrained posterior coordinate,
without constructing or parsing an emitter-owned `<binding>_tau` name. This is
the random-effect-scale sibling of
[`brm_population_effect_coordinates`](@ref): that resolver gives the population
LOCATION of a margin, this one gives its group SCALE, so a consumer can form a
population-predictive quantity such as `inverse_link(intercept_draw + sd_draw *
z)` with no name interpretation.

`logical` is the margin's PUBLIC linear-predictor name — the bare inner name for
an LHS-link LP (`:Vc` for `log(Vc) ~ …`); `id` is the brms-style `|ID|` bucket
symbol (`:p` for `(1 | p | subject)`); and `coefficient` is the margin's
coefficient label (`:Intercept` for an intercept-only block, a slope column for
a correlated slope). These are exactly the ordered addresses
[`ranefcoefnames`](@ref)`(brmi, id)` reports, in the same order the emitted
`tau` vector uses.

The returned named tuple carries `logical`, `id`, `coefficient`, the owning
[`BRMOutput`](@ref), `coordinates` (the one matching index into
`constrained_names`), and the margin predictor's LHS `link` / `inverse_link` —
the SAME link the population-effect resolver returns for that predictor, so the
intercept and the scale live on one scale and compose directly:

```julia
d  = brm_descriptor(builder, df; mod=@__MODULE__)
mu  = brm_population_effect_coordinates(d, :Vc, constrained_names;
                                        coefficient=:Intercept)
tau = brm_ranef_sd_coordinates(d, :Vc, constrained_names;
                               id=:p, coefficient=:Intercept)
loc   = constrained_draws[:, only(mu.coordinates)]
scale = constrained_draws[:, only(tau.coordinates)]
Vc_upper = tau.inverse_link.(loc .+ scale .* quantile(Normal(), 0.975))
```

Both the sampled-scale families (`sd(:, id) ~ Exponential(...)` and the default
half-normal) and the derived-scale R2D2 families (`sd(:, id) ~ r2d2(...)`, whose
`tau` is a transformed parameter — so pass `constrained_names` /
`constrained_draws` that INCLUDE transformed parameters) are covered; the
resolver follows the block's emitted scale carrier either way, and centering
does not change the carrier.

It fails closed — never selecting by descriptor order or parsing a
compiler-owned name — when the `|ID|` bucket, margin, or scale carrier is
absent, ambiguous, or has drifted from the supplied constrained names. A block
whose scale is not a per-margin `tau` vector — a scalar `(1 | g)` intercept
(scale `exp(log_scale)`) or a stratified `gr(g, by=b)` block (one `tau` per
stratum) — is refused with a message naming the family, rather than returning a
coordinate of a different quantity.

Axis-order free: `constrained_names` may list the `tau` elements in any order —
the margin resolves by its emitted `.i` suffix, so a reversed or permuted axis
returns the same coordinate a native-ordered axis does.

Generated-aware: for an unconditioned program (the same model with the
response column omitted from the data) StanBlocks re-draws the shared-`|ID|`
scale from `brm_ranef_sd_rng` into generated quantities under the same
`<binding>_tau` name (the resolver already follows that name +
`:random_effect` role, so no kind branch is needed). Pass `constrained_names`
with `include_gq=true` (and, as for the R2D2 derived-scale family,
`include_tp=true`) and it resolves the GQ `tau` carrier exactly as it resolves
the sampled one in a fit.

`submodel=(:sensors, key)` addresses a record member's margin in its parent's
block by the member's own predictor: `brm_ranef_sd_coordinates(d, :base, names;
id=:p, submodel=(:sensors, :a))` for `base ~ 1 + (1 | parentblock(:p) | site)`.
`link` and `inverse_link` are that member predictor's: `logit` for
`logit(share) ~ 1 + (1 | parentblock(:p) | site)`.

A member can measure its margin in a quantity of its own,
`sd(base, parentblock(:p)) ~ r2d2(reference_scale=scale)`. The between-group SD
is then the block's `tau` times that member's `scale`: a product of two
posterior coordinates, which no single coordinate holds, so the margin is
refused. `relative=true` returns both factors: the coordinate of `tau`, and a
field `reference = (; submodel, name, output, coordinates)` (`nothing` for
every other margin). [`brm_ranef_draws`](@ref) returns the product.

Exact totals: an `|ID|` that an exact total-coefficient block absorbed (see
[`total_effect_blocks`](@ref); `total_groups=:auto` does this for
independent margins) keeps this address. Its margin's SD is that block's total
scale, the SD of each group's total around the population value `A β`, and the
returned coordinate is that scale's element. A block emitted in generated
quantities needs `constrained_names` that include them.
"""
function brm_ranef_sd_coordinates(d::BRMDescriptor, logical::Symbol,
                                  constrained_names;
                                  id::Symbol, coefficient::Symbol=:Intercept, submodel=nothing,
                                  relative::Bool=false)
    (; margin, fit) = _brm_block_ranef_sd(d, logical, constrained_names;
        id, coefficient, submodel)
    hits = [r for r in _brm_member_references(d.plan.parent, id) if r.margin == margin]
    r = isempty(hits) ? nothing : only(hits)
    relative || isnothing(r) || error(
        "brm_ranef_sd_coordinates: the SD of margin `$logical` of block `|$id|` is " *
        "the product of two posterior coordinates, the block's `tau` and " *
        "`$(r.reference)` of member `$(r.member)` (its `reference_scale`). Pass " *
        "`relative=true` for both, or read the SD from `brm_ranef_draws`.")
    relative || return fit
    isnothing(r) && return (; fit..., reference=nothing)
    (; output, coordinate) = _brm_member_reference_coordinate(d, r, constrained_names,
        "brm_ranef_sd_coordinates")
    (; fit..., reference=(; submodel=r.member, name=r.reference, output,
        coordinates=[coordinate]))
end

# `fit`, the coordinate of one margin's element of the block's scale carrier,
# and `margin`, its position in `ranefcoefnames(brmi, id)`.
function _brm_block_ranef_sd(d::BRMDescriptor, logical::Symbol, constrained_names;
                             id::Symbol, coefficient::Symbol, submodel)
    brmi = d.plan.parent
    if !isnothing(submodel)
        call = _brm_submodel_entry(d, submodel)
        address = _brm_submodel_address(call)
        for codes in _brm_member_codes(brmi)
            codes.id === id && codes.logical === logical &&
                coefficient === :Intercept && length(address) == 2 && first(address) === codes.collection || continue
            pos = findfirst(==(last(address)), codes.keys)
            isnothing(pos) && continue
            margins = filter(m -> m.predictor === codes.predictor, ranefcoefnames(brmi, id))
            (; margin, fit) = _brm_block_ranef_sd(d, codes.predictor, constrained_names;
                id, coefficient=margins[pos].coefficient, submodel=nothing)
            return (; margin, fit=(; fit..., logical, coefficient, submodel=address))
        end
        throw(ArgumentError("brm_ranef_sd_coordinates: member `$submodel` has no `$logical` margin in parent block `$id`"))
    end

    # 1. The shared block for this `|ID|` bucket.
    all_blocks = ranef_blocks(d)
    blocks = [b for b in all_blocks if b.id === id]
    if isempty(blocks)
        scales = _brm_claimed_id_scales(d, id)
        if !isempty(scales)
            matches = findall(s -> s.margin == (logical, coefficient), scales)
            length(matches) == 1 || error(
                "brm_descriptor: margin `(predictor=$logical, coefficient=$coefficient)` " *
                "occurs $(length(matches)) times in block `|$id|`; its ordered margins " *
                "are $(Tuple(s.margin for s in scales)).")
            margin = only(matches)
            s = scales[margin]
            return (; margin, fit=_brm_ranef_sd_result(d, logical, id, coefficient,
                s.output, _brm_claimed_scale_coordinate(s, constrained_names, "brm_descriptor")))
        end
        available = unique!(Symbol[b.id for b in all_blocks if !isnothing(b.id)])
        for (; ids) in _brm_claimed_id_blocks(d), cid in ids
            isnothing(cid) || cid in available || push!(available, cid)
        end
        error("brm_descriptor: no shared random-effect `|ID|` block `$id`. This " *
              "model's shared blocks are: " *
              (isempty(available) ? "(none)" : join(string.(available), ", ")) *
              ". A plain `(… | g)` block has no `|ID|` and is not addressed here.")
    end
    length(blocks) == 1 || error(
        "brm_descriptor: `|ID|` bucket `$id` identifies $(length(blocks)) " *
        "random-effect blocks with different grouping factors; the ID-only " *
        "address is ambiguous.")
    block = only(blocks)

    # 2. The margin's index in `ranefcoefnames` order, which is the `tau`-vector
    # order — never a position guess and never a parsed carrier name.
    margins = ranefcoefnames(brmi, id)
    isnothing(margins) && error(
        "brm_descriptor: `ranefcoefnames(brmi, :$id)` is `nothing`; `$id` names " *
        "no addressable shared random-effect block.")
    matches = findall(
        m -> m.predictor === logical && m.coefficient === coefficient, margins)
    length(matches) == 1 || error(
        "brm_descriptor: margin `(predictor=$logical, coefficient=$coefficient)` " *
        "occurs $(length(matches)) times in block `|$id|`; its ordered margins " *
        "are $(Tuple(margins)).")
    margin_index = only(matches)

    # 3. The block's emitted scale carrier. `_RANEF_FAMILIES` (src/prediction.jl)
    # is the ONE place coupled to the emitted names.
    spec = _RANEF_FAMILIES[block.family]
    tau_suffix = get(spec, :tau, nothing)
    isnothing(tau_suffix) && error(
        "brm_descriptor: random-effect block `$(block.binding)` (`|$id|`, family " *
        "`$(block.family)`) has no per-margin `tau` scale vector to resolve. A " *
        "scalar `(1 | g)` intercept parameterises its scale as `exp(log_scale)` " *
        "and a stratified `gr(g, by=b)` block emits one `tau` per stratum; " *
        "neither is a single per-margin coordinate.")
    tau_name = Symbol(block.binding, :_, tau_suffix)

    # A known-value block (`sd(...) = value`) passes its scales in from the
    # model body: a known margin has no posterior coordinate at all, and the
    # others are the elements of the caller-level `<binding>_tau`.
    known = get(spec, :known, false)
    if known
        record = d.plan.bindings[block.binding]
        value = record.known_scales[margin_index]
        isnothing(value) || error(
            "brm_descriptor: the SD of margin `(predictor=$logical, " *
            "coefficient=$coefficient)` of block `|$id|` is held at the known " *
            "value $value (`sd(...) = value`); it is not a parameter and has no " *
            "posterior coordinate.")
    end
    outputs = BRMOutput[
        o for o in d.outputs
        if o.name === tau_name && (known || (o.role === :random_effect &&
           !isnothing(o.declaration) && o.declaration.target === block.binding))
    ]
    length(outputs) == 1 || error(
        "brm_descriptor: random-effect block `$(block.binding)` (`|$id|`) resolves " *
        "its scale carrier to `$tau_name`, which owns $(length(outputs)) descriptor " *
        "outputs; expected exactly one. Re-reflect the model that produced the " *
        "posterior draws.")
    output = only(outputs)

    coordinates = _brm_element_coordinates(output, constrained_names)
    length(coordinates) == block.n_terms || error(
        "brm_descriptor: scale carrier `$tau_name` for block `|$id|` owns " *
        "$(block.n_terms) marginal SDs but resolves to $(length(coordinates)) " *
        "constrained coordinates. Re-reflect the model that produced the " *
        "posterior draws.")

    (; margin=margin_index, fit=_brm_ranef_sd_result(d, logical, id, coefficient,
        output, coordinates[margin_index]))
end

function _brm_ranef_sd_result(d, logical, id, coefficient, output, coordinate)
    link = _brm_margin_link(d, logical)
    (; logical, id, coefficient, output, coordinates=[coordinate],
       link, inverse_link=InverseFunctions.inverse(link))
end

# The LHS link of a random-effect margin's linear predictor: the scale its
# population location, between-group SD and per-level effects all live on. The
# parent holds a record member's `parentblock` margin as a generated identity
# predictor, which the member adds inside its own linear predictor, so that
# margin lives on the scale of the member's predictor.
function _brm_margin_link(d::BRMDescriptor, logical::Symbol)
    brmi = d.plan.parent
    for codes in _brm_member_codes(brmi)
        codes.predictor === logical && return _brm_member_margin_link(d, codes)
    end
    predictors = [lp for lp in linear_predictors(brmi) if lp.name === logical]
    length(predictors) == 1 || error(
        "brm_descriptor: margin predictor `$logical` resolves to " *
        "$(length(predictors)) linear predictors; expected exactly one.")
    only(predictors).link_lhs_fn
end

# The link of the member statement behind `codes`, read from its first member
# because they all share the statement. An unlinked predictor that is only its
# margin, `x ~ 0 + (1 | parentblock(:p) | g)`, is lowered to an assignment, so
# the member then has no linear predictor `x`, or no fitted formula at all.
function _brm_member_margin_link(d::BRMDescriptor, codes::_BRMMemberCodes)
    axis, member = _brm_collection_member(d.plan.parent,
        (codes.collection, first(codes.keys)), "brm_descriptor")
    fits = _brm_member_fits(d, axis)
    isnothing(fits) && return identity
    links = [lp.link_lhs_fn for lp in linear_predictors(fits[member].parent)
             if lp.name === codes.logical]
    isempty(links) ? identity : only(links)
end

# The exact total-coefficient and sum-to-zero (S2Z) blocks that claimed
# one-margin `|ID|` buckets, in emission order: each block with the `|ID|` of
# every column (`nothing` for a column of a plain `(… | g)` block).
function _brm_claimed_id_blocks(d::BRMDescriptor)
    blocks = Iterators.flatten((total_effect_blocks(d.plan), s2z_effect_blocks(d.plan)))
    map(collect(blocks)) do block
        binding = d.plan.bindings[block.binding]
        haskey(binding, :column_ids) || error(
            "brm_descriptor: sum-to-zero block `$(block.binding)` records no `|ID|` " *
            "of its columns; it was built before BRM recorded them. Rebuild the SBBRMI.")
        (; block, ids=binding.column_ids)
    end
end

# The columns of exact total-coefficient and S2Z blocks that claimed `|id|`,
# one per margin: the block, its column `k`, the margin `(predictor,
# coefficient)` and the descriptor output of the block's scale vector, whose
# element `k` is the margin's between-group SD. Empty when no such block
# claimed `|id|`.
function _brm_claimed_id_scales(d::BRMDescriptor, id::Symbol)
    out = NamedTuple[]
    for (; block, ids) in _brm_claimed_id_blocks(d)
        columns = findall(isequal(id), collect(ids))
        isempty(columns) && continue
        outputs = [o for o in d.outputs if o.name === block.scales]
        length(outputs) == 1 || error(
            "brm_descriptor: scale `$(block.scales)` of `|$id|` owns " *
            "$(length(outputs)) descriptor outputs; expected exactly one. " *
            "Re-reflect the model that produced the posterior draws.")
        for k in columns
            push!(out, (; block, column=k, margin=(block.predictor, block.columns[k]),
                output=only(outputs)))
        end
    end
    out
end

# The index into `names` of one claimed margin's scale.
function _brm_claimed_scale_coordinate(s, names, caller)
    coordinates = _brm_element_coordinates(s.output, names)
    K = length(s.block.columns)
    length(coordinates) == K || error(
        "$caller: scale `$(s.block.scales)` of block `$(s.block.binding)` owns $K " *
        "between-group SDs but resolves to $(length(coordinates)) of the given names" *
        (s.output.kind === :generated_quantity ? "; it is drawn in generated " *
            "quantities, so pass names that include them" :
            ". Re-reflect the model that produced the posterior draws") * ".")
    coordinates[s.column]
end

"""
    brm_output_coordinates(d::BRMDescriptor, logical::Symbol, constrained_names;
                           role=nothing, submodel=nothing) -> Vector{Int}

Resolve a logical BRM output to its columns in BridgeStan's constrained
`param_names` (or an equivalent posterior name vector). Resolution first uses
[`brm_output`](@ref) to obtain the descriptor's emitted name, then matches only
that exact name or its documented container coordinates (`name.1`,
`name.1.1`, …). It never parses a compiler-owned plate suffix.

`role` disambiguates a target with several carriers, exactly as on
[`brm_output`](@ref) — a posterior-predictive slice of an observation is

```julia
brm_output_coordinates(d, :pk_conc, param_names; role=:posterior_predictive)
```

`submodel=` addresses a consumer `@slic` submodel's own value, exactly as on
[`brm_output`](@ref):

```julia
brm_output_coordinates(d, :slope, param_names; submodel=:effect)
```

The returned integers index `constrained_names` in their existing order. For a
ragged predictive carrier in element order, group `g` is
`coordinates[segments[g-1]+1 : segments[g]]`. Under a name permutation, use
[`brm_output_tree`](@ref)'s observation coordinates to identify those element
positions. An aggregate ragged likelihood has one coordinate per group;
its `segments` describes the response elements, not likelihood columns.
This axis-order preservation is
deliberate, and is the one ordering contract that differs from the
label-indexed resolvers ([`brm_population_effect_coordinates`](@ref),
[`brm_term_coordinates`](@ref), [`brm_ranef_sd_coordinates`](@ref)), which
return carrier element order under any axis permutation.

A missing carrier is an error, which catches descriptor/artifact drift instead
of returning an empty posterior slice. The one exception is a carrier with no
elements (a `0` in its [`BRMOutput`](@ref) `dims`, such as a one-level
treatment factor's contrast vector): BridgeStan lists it under no name, so its
coordinates are `Int[]`.
"""
function brm_output_coordinates(d::BRMDescriptor, logical::Symbol,
                                constrained_names; role=nothing, submodel=nothing)
    output = brm_output(d, logical; role, submodel)
    coordinates = _brm_emitted_coordinates(output, constrained_names)
    (isempty(coordinates) && !_brm_empty_carrier(output)) || return coordinates
    scope = isnothing(submodel) ? "" :
        " of `submodel=$(_brm_submodel_spelling(d, _brm_submodel_entry(d, submodel)))`"
    error("brm_descriptor: logical output `$logical`$scope resolves to emitted " *
          "`$(output.name)`, but that carrier is absent from the supplied constrained " *
          "names. Re-reflect the model that produced the posterior draws.")
end

"""
    brm_output_coordinates(output::BRMOutput, constrained_names) -> Vector{Int}

Resolve an already-discovered emitted carrier to its columns in BridgeStan's
constrained `param_names` (or an equivalent posterior name vector). Matching is
exactly the logical resolver's: only `output.name` and its documented container
coordinates (`name.1`, `name.1.1`, …) match; compiler-owned plate suffixes are
never parsed.

This overload is for internal carriers that have no public logical target, such
as the Cholesky factor inside a correlated random-effect block. A missing
carrier remains an error rather than an empty posterior slice, except a carrier
with no elements (a `0` in `output.dims`): a one-level treatment factor's
contrast vector or a one-level ordinal outcome's thresholds resolve to `Int[]`,
so mapping every sampled output of a descriptor needs no special case.
"""
function brm_output_coordinates(output::BRMOutput, constrained_names)
    coordinates = _brm_emitted_coordinates(output, constrained_names)
    isempty(coordinates) && !_brm_empty_carrier(output) && error(
        "brm_descriptor: emitted output `$(output.name)` is absent from the " *
        "supplied constrained names. Re-reflect the model that produced the " *
        "posterior draws.")
    coordinates
end

"""
    brm_operation(d::BRMDescriptor, name::Symbol) -> BRMOperation

The named operation. **Fails closed**: an operation this model does not offer
errors and names the ones it does, so the discovery never moves into the
consumer.
"""
function brm_operation(d::BRMDescriptor, name::Symbol)
    for op in d.operations
        op.name === name && return op
    end
    error("brm_descriptor: model `$(d.name)` does not offer operation `$name`. " *
          "Offered: $([op.name for op in d.operations]).")
end

"""
    brm_execute(d::BRMDescriptor, name::Symbol, args...; kwargs...)

Run a derived operation.

```julia
brm_execute(d, :transpile)                       # the Stan source
prob = brm_execute(d, :fit)                      # a BridgeStan-backed StanBlocks.StanTarget
brm_execute(d, :predict; problem=prob, draws=theta_unc, seed=1234)
brm_execute(d, :replay, new_df)                  # a NEW BRMDescriptor
```

`:stan`-origin operations forward to StanBlocks' `stan_execute` (data keywords
re-bind inputs; `:predict` requires `draws` and `seed`). `:brm`-origin
operations take the new dataframe positionally and return a new descriptor.
For prior draws, build the descriptor with the response column omitted and
sample the `:instantiate` problem (fixed_param); there is no separate prior
operation.
Unknown names fail closed via `brm_operation`.
"""
brm_execute(d::BRMDescriptor, name::Symbol, args...; kwargs...) =
    brm_operation(d, name).run(d, args...; kwargs...)

# ---- display ----------------------------------------------------------------

Base.show(io::IO, d::BRMDescriptor) = begin
    print(io, "BRMDescriptor `", d.name, "` (id ", d.id, ")\n")
    print(io, "  formula:    ", replace(strip(d.formula), "\n" => "\n              "), "\n")
    print(io, "  columns:    ", join(d.columns, ", "), "\n")
    print(io, "  inputs:     ", join(required_brm_inputs(d), ", "), "\n")
    print(io, "  operations: ", join((op.name for op in d.operations), ", "), "\n")
    isempty(d.highlights) ||
        print(io, "  highlights: ", join((h.name for h in d.highlights), ", "), "\n")
    isempty(d.submodels) ||
        print(io, "  submodels:  ", join((string(something(s.name, "(unnamed)"), " (",
                                                 join((s.path..., s.target), "_"), ")")
                                          for s in d.submodels), ", "), "\n")
    isempty(d.unpredictable) ||
        print(io, "  no predictive draw for: ", join(d.unpredictable, ", "), "\n")
    for o in d.outputs
        print(io, "  ", o.name, " :: ", o.role, " (", o.kind, "/", o.generative, ")")
        isnothing(o.logical) || o.name === o.logical || print(io, " => ", o.logical)
        isnothing(o.labels) || print(io, " [", join(o.labels, ", "), "]")
        print(io, "\n")
    end
end

"""
    required_brm_inputs(d::BRMDescriptor) -> Vector{Symbol}

The Stan data keys a consumer must actually supply — the
neither-`derived`-nor-`inlined` subset of `d.inputs`. The BRM analogue of
StanBlocks' `required_inputs`; for the *dataframe* schema use
[`brm_columns`](@ref).
"""
required_brm_inputs(d::BRMDescriptor) =
    Symbol[i.name for i in d.inputs if !i.derived && !i.inlined]
