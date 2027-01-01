# Changelog

All notable changes to BayesianRegressionModels.jl are documented here, newest
first.

Every landing that adds or changes public API (an export, a macro, a keyword, a
method, or documented behaviour a dependant can rely on) bumps the patch digit
in `Project.toml` and adds its entry under a new heading at the top of this
file. An entry that breaks something a dependant relies on says **Breaking:**
and what to change. A package or app that relies on an entry states its version
as the floor, for example `[compat] BayesianRegressionModels = "0.2.2"`. An
environment that pins an older BRM commit is then refused when it resolves
instead of failing at run time.

## 0.3.214

- SBBRMI: `reprocess(fit, new; freeze_constants=false)` computes a number in the law of a
  parameter vector again, `z[1:3] .~ Normal.(2 * mu0, 1)`. The program kept the number of
  the old data, without a message. This held for every expression of data that gives one
  number, also `settings[2]`, and for a matrix, `W[1:3, 1:2]`. **Check replays of such a
  model that asked for new constants.** A plain `mu0` was right, as was RKBRMI. Two laws
  still keep the old number: a number of the data as the scale in `b ~ MvNormal(m, s0)`,
  also `s0 * I`, and as a bound in `family_by`. Build such a model again.
- Both backends: `end` and `begin` in an index of a model column, `x[end]`, `x[2:end]`,
  `x[end - 1]`, `x[[1, end]]`, `M[end, 1]` and `pred[end]`, at model level and in the body of a component.
  The model stopped with "no method matching lastindex". Only a cell of a `@plate` could
  read them. `end` follows the length of new data.
- RKBRMI: a range in an index of a matrix, `sum(M[2:3, 2])`, `sum(M[2, 1:2])` or
  `sum(M[2:3, j])` with `j` from the data, and a position that is counted from the length
  or comes from the data, `a * x[length(x) - 1] .+ eta` and `a * x[k[3]] .+ eta`. They
  stopped with an error. A fit that was saved with such a position replays.
- SBBRMI: `.&`, `.|`, `xor.` and `.!` of true/false data, and `&`, `|`, `xor` and `!` of
  two single values, in a formula, in a component and its arguments, and in a cell:
  `sum(x[f .& g])`. They stopped with an error. The operands are true/false data or
  comparisons. Other whole numbers are refused, because Julia combines them bit by bit,
  which Stan cannot do.
- SBBRMI: an entry-by-entry comparison of decimal numbers or of two single numbers outside
  a cell, `sum(x[x .> 0])` or `limit .>= 3`. It stopped with an error. Only a list of whole
  numbers could be compared there.
- Both backends: a field of a record of the data as the length of a parameter vector,
  `z[1:settings.n] .~ Normal.(0, 1)`. Only `settings[1]` was accepted.
- SBBRMI: a number for each cell of a `@plate` output whose cells hold vectors.
  `pred .* x` and `pred ./ x` scale cell `i` by `x[i]`, as in Julia and on
  RKBRMI, inline, under a name, on selected cells (`pred[idx] .* w`), and in a
  component's body or in what it returns. `x` is a data column or a computed
  vector. These lines were refused since 0.3.199. As the default of a component
  input the product is still refused: pass it in the call.
- SBBRMI: a component that multiplies two outputs, one with a vector and one with
  a number in each cell, `f(pred, level)` with `v .* w` in its body, and
  `reduce(vcat, r)` of what a component returned, `r` or a field `r.q`. Both
  stopped with an error of StanBlocks.
- SBBRMI: arithmetic in the caller on vector cells that a component returned,
  `r .* x`, `2 .* r` and `r .+ r`, also for cells of equal width, `sum.(r)` and
  `length.(r)`, and `sum(r)` and a selection `r[idx]` of cells of equal width.
  One cell `q = r.p[2]` of a named field, and a selection `s = r.p[idx]`, work too,
  as does `reduce(vcat, s)`.
- Both backends refuse, when the model is built, what Julia does not define on
  such cells, `r .+ a` and `r .* r`. RKBRMI stopped with Julia's error in the
  first evaluation. SBBRMI computed the entries of cells of varying width.
- SBBRMI: `sum.(pred)` and `length.(pred)` give one number for each cell, and
  `cumsum.(pred)` the running sums of each cell. So do `mean.`, `std.`, `var.`,
  `prod.`, `minimum.` and `maximum.`. Where a cell is too short for Stan's value to
  be Julia's, the model is refused: an empty cell for `mean.`, `minimum.` and
  `maximum.`, and one with a single entry for `std.` and `var.`. If new data brings
  such a cell, Stan rejects every draw and names the cell. SBBRMI also refuses these
  functions when it does not know what the cells hold, because they come from a
  function that only Stan has.
- SBBRMI: `sum.(t) .* a` in a likelihood, for a data column `t` with a vector in
  each row, and the same for `length.`, `mean.`, `std.`, `var.`, `prod.`,
  `minimum.` and `maximum.`. They were refused since 0.3.199. A row that is too
  short is refused in the same way; Julia evaluates `s = std.(t)` on a line of its
  own.
- SBBRMI: `sum(pred)`, `mean(pred)` and `reduce(vcat, pred)` of an output whose cells hold
  whole numbers of one width, `pred[i] = [i, 2]`, also of selected cells. They stopped
  with an error.
- SBBRMI: outputs whose cells hold matrices. One cell, `pred[2]` or `s = pred[end]`, `2 .* pred`,
  `pred .+ pred`, `pred .* x`, `pred ./ x`, `sum.(pred)`, `length.(pred)` and
  `vec.(pred)` run outside the plate, for cells of one size or several. They
  stopped with an error. Matrix products of two cells, `pred .* pred` and
  `pred .^ 2`, are still refused: write them in a cell.
  A component that a cell calls reads one with `f(pred, k[i])` or `f(pred[k[i]])`.
  Where BRM cannot tell whether an index is one number, as with a function that only Stan
  has, only `length`, `sum` and `mean` of the selection itself are taken. A name for it or
  a value made from it is refused, because Stan stores one matrix like a list of vectors.
- SBBRMI: a component can return cells of whole numbers, `q[i] = [i, 2]`, and the model
  selects several, `w[[1, 3]]`, or joins them, `reduce(vcat, w)`. Their numbers are
  decimal numbers there, as before, so they are no index.
- SBBRMI: a parameter with a name under which BRM stores a value of its own is refused, with
  the name. Before, a sampled parameter was replaced by that value without a message: beside
  `z[1:n] .~ ...` a parameter `z_n` was the length `n`. **Repeat such fits.** The names are
  `z_n` beside `z[1:n] .~ ...`; `W_m` and `W_n` beside `W[1:m, 1:n] .~ ...`; for both, `z_arg1`,
  `z_arg2` and so on, if the law computes an argument, `Normal.(2 .* v, 1)`; `b_mu`, `b_scale`
  and `b_n` beside `b ~ MvNormal(...)`; `w_alpha` beside `w ~ Dirichlet(...)`; `n_g` and `g_idx`
  beside `(1 | g)`; and `sd_x` beside `me(x, 0.2)`. A name that has the stored number
  itself is taken, if it is a literal or a single number of the data, `z_n = 3` beside
  `z[1:3] .~ ...`, or the declared length. A number that the rows or a record of the data
  give, `n_g = maximum(g)` beside `(1 | g)`, is refused: a replay kept the one of the fit,
  without a message. **Check replays on other data of such a model.** If a refit makes a taken name differ,
  `reprocess(fit, new; freeze_constants=false)` stops and names it. A column of the data
  named `sd_x` is still replaced beside `me(x, 0.2)`, without a message: rename the column.
- SBBRMI: `length(w)` of the matrices `w` that a component returned counts them. Where all
  had one size, it counted their entries without a message, 12 for three 2×2 matrices: at
  model level, in a cell, and for `w` passed on to another component. **Repeat such fits.**
- Both backends: a cell can give a whole output a second name, `c = pred`, whatever the
  output's cells hold, and read it as `length(c)`, `sum(c[j])` or `f(c, a)`. RKBRMI took only
  `c[j]`. SBBRMI stopped with an error for vectors and for matrices of several sizes. The
  name is no output of its own there: read `pred` from the draws. SBBRMI refuses a name that
  the cell gives a second time.
- SBBRMI: a cell can choose between outputs, `c = flag[i] ? pred : other`, and read `c[j]`,
  also where their cells hold vectors. It took entries of vectors for cells, without a
  message. **Repeat such fits.** Unless BRM knows that the cells hold one number each, other
  reads of the choice are refused, as `length(c)`, which counted entries, a second name
  `d = c`, and a choice or a condition that the cell gives twice. Choose where you read:
  `flag[i] ? length(pred) : length(other)`. With a StanBlocks before 0.2.180, Stan still stops
  in a `@scan` of the cell at a comparison that the loop does not change, as in
  `x[i] > 0 ? a : 2a`, with or without a choice between outputs.
- SBBRMI: a list of integers as an index, `pred[[1, 3]]`. It stopped with an
  error of StanBlocks, on any vector. Selected cells under a name, `s = pred[idx]`,
  can be added, joined and scaled.
- RKBRMI: `sum`, `mean`, `std`, `var`, `minimum`, `maximum` and `length` with a
  dot can stand in a likelihood on any value, `Normal.(sum.(pred .* x), sigma)`.
  Only a plain plate output worked there; other values needed a name first.
- RKBRMI: a data column `s` with a vector for each cell, in `pred .+ s`,
  `pred .- s` and a comparison such as `pred .== s`. The model was refused.
- RKBRMI: a comparison of vector cells as the condition of `ifelse.`, inline in
  a likelihood or under a name: `pick = pred .< other; ifelse.(pick, a, b)`. Only
  a named `ifelse.` with the comparison written inside it worked.
- RKBRMI: `GaussianBlockLaplace` takes a model whose location adds or scales a component
  collection or plate output, `y .~ Normal.(mu + blocks, 1)`, again. Since 0.3.199 it stopped
  with "UncertifiedMean".

## 0.3.213

- RKBRMI: `rk_draw_values(rk, draws, names; submodel)` with a batch of `rk_generated_draws`
  reads every value a component computes from a parameter that no response reads, whether
  the component returns it or not. This also holds on a `reprocess` design, for a call
  inside another component, and for a value that reads a left-out response. 0.3.207 refused
  a value that the component only computes. **Breaking:** in a model where a component
  computes a value from a left-out response, a seed of `rk_generated_draws` now gives other
  draws than in 0.3.207, because the batch keeps that response. The distribution is the same.
- Requires ReactiveKernelsPPL 0.2.196, whose generated query holds such values.

## 0.3.212

- RKBRMI now evaluates the reference row of `hsgp(t; anchor=x0, extrapolate=:clamp)`
  at `x0`, matching SBBRMI even when every observation lies on one side of it.
  Prediction rows still clamp to the fitted data range. Previously the nearest
  endpoint also replaced the anchor, shifting the whole curve for each draw.
  Stored RK fitted states retain the zero point of the program that produced
  them. Refit affected RK models to use the corrected anchor. For draws from
  Stan, rebuild the RK model and recompute the affected predictions.

## 0.3.211

- On `RKBRMI`, group-level blocks whose scales come from an R2D2 budget
  (`sd(..., ID) ~ r2d2(...)` own, joint or partial-ICC budgets, and
  whole-predictor `effect(..., :) ~ r2d2(...)`, both one-margin and correlated)
  now expose their derived scale vector at `<block>.tau` (for example
  `Symbol("b_p_subject.tau")`) in the emitted graph, matching sampled- and
  known-scale blocks. `rk_draw_values` on prior batches and fitted draws, as
  well as `ReactiveKernels.prepare`, `prepare_query` and `authored_values`, can
  therefore read `<block>.tau` without branching on the scale prior. The
  top-level `<block>_tau` port remains available, and stored fitted states and
  checkpoints from earlier versions continue to load without refitting.

## 0.3.210

- `brm_coordinate_transport` pairs random-effect blocks whose scales an
  `sd(...) ~ r2d2(...)` prior allocates, on a whole block or on one predictor's
  margins. It matches each budget's `R2`, its shares as a `:simplex` block, the
  reference scales BRM samples, the scale of a margin no statement addresses,
  the standardized draws and the correlation factor. With `include=` it also
  pairs the population coefficients and contrasts that share the budget. Such a
  model stopped with `:unsupported_coverage`. The new address kinds are
  `:ranef_r2`, `:ranef_shares` and `:ranef_reference`.

## 0.3.209

- SBBRMI: an index made by a function of yours, `x[select_rows(x, 1)]`, follows the types
  of its arguments. A Julia method can give true/false values for some types and positions
  for others, as `v isa Vector{Float64} && i isa Integer ? v .> i : [1, 2]` does. BRM tried
  one number type for all arguments at once, took such an index for positions, and read
  `x[[1, 1, 1]]` without an error. Refit a model with such an index. It now uses the type of
  each argument: of data, of a number that the model writes out, and of a call of these, in
  a cell and in a component too. Integer positions keep their meaning.
- SBBRMI: where the type of an argument is open, as for a parameter, and the function gives
  true/false values for some types and positions for others, the index is refused when the
  model is built. Before, it could be read as positions. Write `findall(mask)`, or declare
  the argument types in the Julia method.
- SBBRMI: such a function can have any number of arguments when BRM knows their types.
  Before, an index by one with six arguments was refused.

## 0.3.208

- `@brm` counts the rows of a predictor's computed data columns after selection.
  With `rows = findall(n .> 0)` and `g = group[rows]`, a predictor such as
  `logit(p) ~ 1 + (1 | g)` now lines up with trials and responses selected by
  the same indices, including when a replay selects a different number of rows.

## 0.3.207

- RKBRMI: `brm_output(rk, :trend; submodel=(:blocks, :left))` says where the graph holds a
  value of one component call, whether the component returns it or not. `name` is the graph
  value, for the `want` or `have` of your own `ReactiveKernels.prepare(rk.model.spec; …)`,
  and `member` is the entry of it that belongs to `:left`. `submodel=` takes the address it
  takes on an SBBRMI descriptor: `(collection, key)`, the target of a call, or
  `(path..., target)` for a call inside another component. Before, such a value had no
  public address.
- RKBRMI: `rk_draw_values(rk, draws, names; submodel)` reads values that the component does
  not return, and takes the same addresses. Before, it read only the returned fields of a
  keyed member. A name that the member has no value for, such as a declaration that its
  settings leave out, is refused with a list of the values it has. Of the values that read
  a parameter no likelihood reaches, a batch of `rk_generated_draws` holds those a
  component samples and those a keyed component returns. Return the others to read them.

## 0.3.206

- Export `BRMReplayError <: Exception` for stored-state (`RKBRMI(builder(design), state)`)
  and live `reprocess(rk, new_data)` compatibility refusals (unsupported format, different
  model declaration, missing component prior input, program mismatch, prior/generated input
  change, older smooth-term conversion failure, missing older-state metadata, and
  coordinate order/set mismatch). The exception separates a machine-readable `reason`
  (`:version_mismatch`, `:program_mismatch`, `:data_mismatch`, or `:model_mismatch`), a
  one-sentence plain `summary` without model or program text, the first differing `fitted`
  and `replay` lines, the full technical `detail` block for logs, `current_version`,
  `state_version`, and the full REPL `message` printed unchanged by `Base.showerror`.
- `brm_fitted_state` now records `pkgversion(BayesianRegressionModels)` inside format-2
  `BRMFittedState.fits` (`(:brm_version, :export)`) without changing the struct layout, so
  existing serialized format-2 states continue to deserialize cleanly while newly exported
  states populate `state_version` and let `BRMReplayError` distinguish version mismatches
  from design-data changes.

## 0.3.205

- `brm_coordinate_transport` pairs HSGP terms (grouped by `by = g` as well as
  ungrouped) declared inside a repeated record component member
  (`for entry in records; blocks[entry.id] ~ component(entry); end`) and inside
  a standalone `@brm function` component call (`res ~ component(...)`). Each
  member's or call's length scales, amplitudes and level × basis weights pair
  through the model-scope HSGP matcher under `scope = (:blocks, key)` or
  `scope = path`, by parameter role and level label, including unequal member
  group counts, unequal basis counts, known or computed scales, and collections
  where only some members declare the term.
  An ungrouped `hsgp` term inside a component already paired by its name. Its
  entries in `pairs` now have the address `(; kind=:hsgp, scope, predictor, term,
  parameter, index)` of a model-scope term, in place of `kind=:submodel`. The
  coordinates they pair are the same.

## 0.3.204

- On both backends, `brm_description` prints a long categorical term as one
  sum when writing out its coefficients would take more than 160 LaTeX
  characters. The predictor text lists the levels in coefficient order and
  identifies the reference level when there is one. Two terms using the same
  column with different references now show their own coefficients. Short
  factors, interactions and the prior table keep their layout. To customize the text,
  use `factor_levels` or `factor_levels_reference` in `description_texts`.

## 0.3.203

- SBBRMI: a division of two whole numbers keeps its fraction, as in Julia. In
  `y .~ Normal.(b .* (1 / 8) .* x, 1.0)`, `1 / 8` was 0 and `3 / 2` was 1, without a
  message. This was so in a likelihood, an assignment, `c = b * (1 / 8)`, an offset,
  `offset((1 / 8) .* x)`, a prior that reads a plate output, and an argument of a
  component, `f(k[i] / 2, a)`, also with whole-number data, `n / k` or `length(x) / 2`.
  A scale of `1 / 8` stopped with an error. **Repeat such fits, unless the division has no
  remainder.** Right before: a division with a decimal point, `1 / 8.0`, one with a column
  on either side, `k ./ 2`, one written in a `@plate` cell itself, and one in other priors.
  RKBRMI was not affected.
- SBBRMI: a cell of a `@plate` reads the fields of a record in the data that mixes
  numbers, vectors and other records, `num.z * sum(num.v)` with
  `num = (; z=2.0, v=[1.0, 2.0])`. It stopped with "Could not find num in model", unless
  the parts were all vectors or all numbers. The same holds for a tuple,
  `pair[1] * sum(pair[2])`.
  Of such a record, the Stan data hold the fields that the model reads. So another field can
  be a name, a text, or have a `missing`. A `missing` in a field that the model reads is
  refused by its name, `num.v`.
- RKBRMI: a model that reads a record of the data stops with a message that names the data
  field, and no longer with a `MethodError`. A tuple of numbers, `pair[1] * pair[2]`, or of
  vectors can now be read, as one that mixes them could before. **Breaking:** a record that
  mixes numbers and vectors can no longer be read by position, `num[1]`. Write a tuple.
- SBBRMI: a printed model has a ternary as it was written, `(keep[t] ? a : b)`. It was
  printed as an `if` block, which a `@slic` body refuses.
- SBBRMI: a list over true/false vectors in a cell, `sum([sum(x[m]) for m in keep])`. It
  stopped with an error, as the notes of 0.3.202 say. StanBlocks 0.2.176 repairs it.
- **Breaking:** the lowest StanBlocks version is 0.2.176, which includes the repair of divisions.

## 0.3.202

Several of these repairs change results that earlier versions gave without a message.
Look for "Check" and "Repeat".

- SBBRMI: a true/false index, `x[mask]`, selects the entries that are `true`, as in
  Julia. This also holds for the cells of a plate output, `pred[mask]`, and for one axis
  of a matrix, `D[mask, 2]`. Stan read `mask` as the positions 1 and 0. When every entry
  was `true`, it silently used the first entry, cell or row each time. With a `false`,
  `length(pred[mask])` counted every cell, `mean(pred[mask])` could be wrong too, and
  most other models stopped with an error. **Check fits of a model with such an index,
  above all when it left out no row.** `mask` needs one entry per item of what it
  indexes, also in new data. It can be a data column, also a true/false response, a
  column or row of a matrix, `x[flags[:, 1]]`, a cell's part of a ragged column,
  `t[i][keep[i]]`, or a column of a cell's own matrix, `W[i][:, 1]`. It can come from a
  field of a record, `x[nt.F[:, 1]]`, or from a list of lists, `x[pairs[i][2]]`. A
  `@plate` or a `@scan` can fill it, `on[i] = mask[i]`. It can have a name in the cell,
  be an argument, the result or a returned field of a component, also of one that is
  called for each record, or be selected itself, `x[mask[idx]]`. It can also come from a
  function of yours with a `@deffun`, when its Julia method gives true/false values.
  `getindex(x, mask)` is read in the same way. A list of positions and `a .* mask` were
  right. RKBRMI does not take most of these lines. Both backends take
  `x[findall(mask)]`.

  SBBRMI refuses true/false rows of an observation, `y[rows[i]] ~ …`, which were
  wrong in the same way: give `findall.(rows)` as data. Rows that such values select,
  `y[obs[i][keep[i]]] ~ …`, were wrong too and are now right. SBBRMI also refuses an
  index that may hold true/false values or positions, such as
  `x[k[i] > 1 ? keep[i] : obs[i]]`, and asks for positions. It stops with an error for
  a list over masks in a cell, `[sum(x[m]) for m in keep]`.
- SBBRMI: a model without its response now has the same prior as the fitted model
  when a standard deviation's prior gives probability to values below zero and
  one of its arguments is a model parameter:

  ```julia
  m ~ Normal(0, 1)
  sd(mu, g) ~ truncated(Normal(m, 1); upper=2)   # a standard deviation is above 0
  ```

  The fit gives a value of `m` less weight when `Normal(m, 1)` puts more
  probability below zero. Prior draws ignored that. Such a model now samples `m`
  and the standard deviation instead of drawing them directly.

  For a term with one standard deviation, such as `sd(mu, gp(x))`, prior draws from
  a `truncated` prior could even be negative, also when its arguments are constants
  or data. The same holds for a term with one length scale per axis (`iso=false`).
  They now stay above zero. Fits do not change. Repeat prior draws and prior
  predictive checks of a model with such a prior.
- SBBRMI: `length(pred)` and `mean(pred)` of a `@plate` output count and average
  its cells, as in Julia and RKBRMI. When the cells were vectors, SBBRMI counted
  and averaged the numbers in all of them. This also holds for `pred[idx]` with a
  list `idx`. Check fits of a model with such a line. `sum(pred)` was right.
- Both backends: the same reads inside a cell of another `@plate` use the output's
  cells, as in Julia:

  ```julia
  @plate for i in eachindex(eta)
      out[i] = length(pred) * a + eta[i]   # the number of cells of `pred`
  end
  ```

  When the cells of `pred` were vectors, both backends used the numbers in all of
  them, here and for `sum(pred)`, `mean(pred)`, `maximum(pred)` and `size(pred, 1)`
  in RKBRMI. Check fits of a model that reads a whole plate output in a cell.
  `pred[i]` and `pred[2]` were right.

  A component that the cell calls with such an output, `n ~ f(pred, a)`, or with
  `length(pred)`, now gets the cells or their number too, also through a default such
  as `w=v` or `w=2 .* v` in `@brm function f(v; w=v)`. Check these fits as well.
  SBBRMI refuses a default whose value would differ from Julia's, such as
  `n=length(2 .* v)`, and asks for an array that a `@plate` fills with these values.
- RKBRMI: `reduce(vcat, pred)[3]` reads Julia's entry when the cells of `pred` are
  matrices: in a cell, as an argument of a component, and under a name, as in
  `q = 2 .* pred; v = reduce(vcat, q)`. It took the entries of one cell after the
  other. Check fits of a model with such a line.
- SBBRMI refuses `std(pred)` and `prod(pred)` when the cells of the output are
  vectors. It applied them to the numbers of all cells together, so check fits of
  a model with such a line. For these and other Julia functions it has no code for,
  such as `maximum(pred)`, the message now says what to write instead.
- SBBRMI: one index on a matrix, `D[2]`, counts its entries by column, as in Julia
  and RKBRMI. It can also be a named list, a range or `:`. SBBRMI refused some of
  these before BRM 0.3.202. In a cell, `B[2:3]` of a matrix `B` that the model
  computes gave rows 2 and 3, so check fits of a model with such a line.
- RKBRMI and SBBRMI refuse `B[i]` in `@plate for i in …` when `B` is a matrix. In
  Julia that is one number, counted by column, and RKBRMI gave the cell row `i` of a
  matrix that the model computes, as SBBRMI did where every plate only observes.
  Write `B[i, 1]` for a number or `B[i, :]` for a row. SBBRMI also refuses it in the
  plate of a component that a cell calls, where it took a row, also when the call or
  a default computes the matrix, `f(2 .* D, x)`. Check fits of a model with such a
  line.
- RKBRMI: `rk_draw_values(rk, U, (:values,))` for `values = channels.value` gives one
  vector per keyed member again. BRM 0.3.199 to 0.3.201 returned the members' vectors
  end to end when the field was a vector for every member. Fits were right. Repeat
  what you computed from such draws. A name for another expression, such as
  `twice = 2 .* values`, still gives the numbers end to end, unless the model reads
  it by member, `twice[j]`.
- SBBRMI: a component that a cell calls takes a range beside a `:`, as in
  `f(D[:, 1:2])`. It stopped with a message about the name `:`.
- Both backends: a chain of statements that each read the one before twice, as in
  `b = a .+ 0.5 .* a`, builds quickly again when it starts from a `@plate` output.
  Since BRM 0.3.199, the build time doubled with each such statement. A chain of
  components that each read two returned fields of the one before, as in
  `s2 ~ step(s1.a, s1.b, k)`, now builds quickly too.
- The text that BRM prints for an SBBRMI model can again be pasted into a `@slic`
  model when a cell or a prior calls a function of BRM's, such as `brm_plate_cells`.
  The text now binds these functions by name above the model. It gave a module path,
  which StanBlocks refuses.
- **StanBlocks 0.2.168 is required** (from 0.2.133). StanBlocks 0.2.135 to 0.2.168
  also repair functions you write with `@deffun` that gave a wrong density without a
  message, among them functions that take or make closures and functions that write
  into an argument. If your model calls such a function, look for "Check" and
  "Recheck" in the StanBlocks changelog.

## 0.3.201

- A printed `SBBRMI` reads back as the same model when the length scale or
  standard deviation of a term has its own formula, as in
  `log(length_scale(mu, hsgp(x))) ~ 1 + z + (1 | g)`, or when a coefficient has
  a `Horseshoe` prior and another coefficient of that predictor has a different
  one. Before BRM 0.3.201 the text had `(SlicModel(untraced; ...))` in place of
  that part of the model. It is now defined under `configured submodels:`. The
  models themselves are unchanged.

## 0.3.200

- `SBBRMI(brmi; mod)` takes a custom Stan family in these priors from `mod`,
  the model's module:
  - a parameter of a `gp`, `hsgp`, `rw`, `dar`, `cdar`, `car`, `gmrf` or `me`
    term;
  - the intercept, slope and group priors of a formula for a length scale or
    standard deviation;
  - the standard deviation of a smooth inside a group, as in `(1 + s(x) | g)`;
  - a coefficient, when another coefficient of the same predictor has a
    `Horseshoe` prior;
  - a coefficient or a standard deviation of a group or smooth, when the family
    has the name of a Julia function of StanBlocks, such as `stanc_check`.

  Before BRM 0.3.200 the family was looked up in BRM and then in `Main`. If
  `Main` had a family of the same name, SBBRMI silently used that one, and the
  fit had the wrong prior. Otherwise the model failed to build. BRM 0.3.196
  fixed the same fault for `mo` and `mo1`.
  **Check past fits** that set such a prior from a module other than `Main`.
  Refit if `Main` defined a different family with the same name.
- `truncated(my_prior(...); lower, upper)` accepts a custom Stan family as the
  prior of a parameter, a term, a coefficient or a group's standard deviation.
  It stopped with `UndefVarError` before. A lower bound alone needs the
  family's `_lccdf`. An upper bound, or both, needs its `_lcdf`.
- A model without its response builds when a smooth term's or a group's
  standard deviation has a custom Stan prior from a module other than `Main`.
  It stopped with "Could not find _sb_lower_conditioning_rng". The same now
  holds for a `truncated` prior on a coefficient or on one of these standard
  deviations, whether its family is custom or one of Stan's. To draw a
  bounded prior, which every prior on a scale is, StanBlocks needs the family's
  `_lcdf`, or its `_lccdf` for a lower bound alone. If a function is missing,
  building the Stan code stops with an error that names it.

## 0.3.199

- **Breaking:** a dot on a `@plate` output whose cells hold vectors runs over
  the cells, as in Julia, inline or under a name. Before BRM 0.3.199, RKBRMI and
  SBBRMI could silently read the entries of all cells end to end. For example,
  after `pred[i] = v` in a plate, the following rules apply.
  - On RKBRMI, `pred .* x` multiplies cell `i` by `x[i]`. If another plate
    gives one number `level[i]` per cell, `pred .* level` and `pred ./ level`
    could previously give a wrong density when the total number of entries
    equalled the number of cells. **Refit those models.**
  - `pred .+ x` with one number per cell in `x` is refused when the model is
    built, because Julia adds no number to a vector. A matching vector per cell,
    as in the sum of two outputs, is added cell by cell.
  - On RKBRMI, `pred .< other`, `pred .== other` and `pred .!= other`
    compare whole cells and give one `true` or `false` for each.
  - A `@brm` component called as `f(pred)` receives the cells, so `v[1]` in
    `f(v)` is the first cell. RKBRMI passed the entries, so `v[1]` was a number.
  - A component also returns cells when it computes a new value from a plate
    output or puts it in a named field, as in `return 2 .* p`, `return p .* x`
    or `return (; p)`.
    RKBRMI returned the entries, and SBBRMI stopped with an error on cells of
    equal width. A plain `return p` gave the cells already.

  For a flat response, join the entries in order with `reduce(vcat, pred)`,
  as in `reduce(vcat, pred) .+ x` or `f(reduce(vcat, pred))`. To compute
  inside each cell, write `scaled[i] = pred[i] .* x[i]` in a plate over
  `eachindex(x)`. For one response vector per cell, observe it there with
  `y[i] .~ Normal.(pred[i] .- offset[i], s)`.

  Scalar cells, explicit concatenation and formulas keep their meaning.
- **Breaking:** on RKBRMI, a named field returned by a keyed component
  now keeps its plate cells in `rk_draw_values`. For `return (; loc)` with
  one vector `loc[s]` per subject, `v.loc[j][s]` is subject `s`'s vector
  at draw `j`, including an empty vector for a subject with no readings.
  Before BRM 0.3.199, `v.loc[j]` joined the readings. To recover that order
  even with zero subjects, use `reduce(vcat, v.loc[j]; init=Float64[])`.
  This applies to fitted and generated draws and to replay. Scalar cells
  and fields unrelated to plate outputs keep their shapes. The low-level
  graph binding for the local plate output still holds the joined entries.
- In an NLME model, `q = pred` preserves the cells and their units. With
  cell lengths 1, 2, 1 and 0, `q[3]` reads unit 3's cell. The third entry of
  `reduce(vcat, pred)` belongs to unit 2. A missing value requires a known
  unit. BRM can trace `2 .* reduce(vcat, pred)` when the cell lengths are
  known, but cannot trace `reduce(vcat, 2 .* pred)` in that law.
- **Refit** earlier models that used a vector-valued plate output in any
  of these ways.
  - A dotted operation combined it with more than a single shared number
    (`pred .* x`, `pred ./ x`, `pred .+ x`, `pred .< other`), or a dotted
    function read it (`exp.(pred)`).
  - The model scaled, negated or renamed it (`q = 2 .* pred`, `q = -pred`,
    `q = pred`) and read a cell or a sum (`q[1]`, `sum.(q)`, `sum(q)`,
    `offset(sum(q))`). This includes inline expressions.
  - On RKBRMI, a component received the output in `f(pred)`, `f(2 .* pred)`
    or `f(sum(pred))`. Both `f(pred[1])` and `f(reduce(vcat, pred))` were right.
  - On RKBRMI, the caller read by cell a component result that was scaled,
    negated or returned in a named field.

  The line may have had another value than Julia's, so the draws may be of
  another model. RKBRMI fitted states and checkpoints hold the program of their
  fit. Such a fit replays only where this version emits the same program, and is
  refused otherwise with the request to refit. A design without any cell has
  nothing to compute, and is not told apart. Where BRM cannot tell what a cell
  holds, a component call is refused for old fits even if the cells hold
  numbers. Draws of an SBBRMI model carry no program, so nothing refuses them.
- **Refit affected SBBRMI models.** Before BRM 0.3.199, Stan code could
  silently apply a dotted reduction to all of `v` together when a component
  returned vectors or a likelihood or prior read them directly. With the
  pinned StanBlocks 0.2.134, `length.(v)` gave the number of vectors for
  each one. Three vectors of lengths 2, 1 and 3 gave 3, 3 and 3.
  For two vectors of length two, `length.(v)` was right but `sum.(v)` and
  `mean.(v)` combined the vectors across cells and gave a wrong density.
  Other shapes could raise an error instead. SBBRMI now refuses these calls
  where Stan would compute them. A separate assignment `s = sum.(t)` on a
  data column was already correct.
- RKBRMI accepts `matches[2]` after `matches = pred .== other` directly in
  a likelihood. It also accepts `r[2]` there when a component returns a
  negated plate output `r`. With `q = pred`, `pick(i) = i - 1` and `j = 4`,
  `q[pick(j)]` reads cell 3. BRM fails to build the model with `q[pick(end)]`.
- Both backends still refuse some Julia expressions.
  - RKBRMI accepts `sum.(pred)` directly in a likelihood. Lowering fails
    for `sum.(pred .* x)` there. The assignments `q = pred .* x` and
    `sums = sum.(q)` give the per-cell sums. RKBRMI refuses a data column
    `s` with one vector per cell in `pred .+ s` or `pred .== s`. It also
    refuses a comparison of vector cells in an `offset` or as the condition
    of `ifelse`.
  - SBBRMI refuses scaling by a value that differs by cell (`pred .* x`), a function of whole
    cells (`sum.(pred)`), a comparison of vector cells, and matrix cells under
    `.*` or `.^`. For arithmetic and sums the message gives the spelling in a
    cell, which both backends have. Scaling by one number, negation, and adding
    another output or a data column with a matching vector for each cell work,
    and so do `sum(pred[1])` and `sum(2 .* pred)`, inline too. On what a
    component returns, `reduce(vcat, r)` is an error when the cells have equal
    width.
- RKBRMI may warn that `pred .* x` on vector cells is not type stable, because
  Julia does not infer the type of a dot over a vector of vectors. The density
  of this product agrees with Julia's. Written in a cell, the product gives no
  such warning and ran faster where it was measured.

## 0.3.198

- Both backends accept `y[i] .~ family_by.(code[i], D1.(…), D2.(…))` in
  a `@plate` cell, including nested and bounded laws. RKBRMI also accepts
  one observed number and one integer code per cell.
- RKBRMI treats `-Inf` below and `Inf` above as open sides of a selected
  law's truncation. This avoids undefined gradients, including when a
  second truncation wraps the whole response. `NegativeBinomial2` and
  `BetaBinomial2` now provide the CDF and both log tails.
- **Breaking:** RKBRMI refuses a selected law's impossible bound at build
  time. Use `-Inf` for an open lower bound and `Inf` for an open upper
  bound. A bounded law without a CDF now fails at build time as well.
  Supply a law with a CDF to compute its probabilities.
- A count bound column such as `Real[1, 1, 1]` works like `[1, 1, 1]` on
  SBBRMI. A fractional entry still fails the integer check.

## 0.3.197

- `RKBRMI` now accepts a missing response column for a series in a
  `@plate` over `groups(...)`. This works for `AR1Normal` with or without
  recorded times and for an inline `@scan`. If no measured response needs
  the series, the model draws it after fitting, once per group. A parameter
  used only by the series stays out of the fit too. For vector entries,
  write both the initial and subsequent draws with `.~` and dotted laws.
- `rk_generated_draws` now recognizes `total = sum.(z)` as a calculation
  when the grouped response `z` is absent. Previously it could reject
  `total` as an unknown sampled site. On new rows, `rk_draw_values`
  recomputes the totals from fresh response draws at the batch's parameters.
- An omitted series or an unused calculation in a plate no longer
  disqualifies an otherwise eligible Gaussian SVI block. A measured series
  that reads an integrated predictor still disqualifies it.
- **Breaking:** The RK backend requires ReactiveKernelsPPL 0.2.184 or
  later. Older versions could silently redraw a supplied series when
  a step computed the time gap before drawing the next entry.

## 0.3.196

- `RKBRMI` scores Bernoulli and Binomial responses with a probit link
  from the linear predictor. At a predictor of 9, an observed Bernoulli
  zero now contributes about −43.63 to the log density. Previously the
  probability rounded to 1 and the contribution was `-Inf`. Saved programs
  keep the same inverse-link name.
- In BRM 0.3.187 through 0.3.195, a cloglog model could lose the predictor
  through `q = p[rows]` followed by `y .~ Bernoulli.(q)`. We reproduced this
  on 0.3.187. Versions 0.3.188 through 0.3.195 kept the same scoring code
  and dependency pins for models that accept this specification. When `p`
  rounded to 1, a zero could rule out a parameter value with finite
  likelihood. At a predictor of 4 the correct contribution
  is `-exp(4)` (about −54.60) on the log scale.
  `RKBRMI` now uses the predictor for these indexed observations, as it
  already did for `Bernoulli.(p)`. Other uses of `p` keep its probability.
  After upgrading, review affected fits and refit if rounding could have
  excluded plausible parameter values.
- For a unit with one observation, `RKBRMI` could silently use the first
  entry of a `@plate` cell instead of the sum over the cell. This happened
  with `loc = sum.(pred)`, where the cells of `pred` are vectors, and another
  `@plate` that observes `y[i] ~ Normal(loc[i], sigma)`. We saw it with BRM
  0.3.195, ReactiveKernels 0.2.314 and ReactiveKernelsPPL 0.2.152. The
  pointwise values of the whole model were correct. ReactiveKernels 0.2.434
  fixed this. BRM now requires 0.2.441.
  **Check past fits** of such a model if they evaluated one unit at a time,
  for example with `brm_nlme_loglikelihood`, on ReactiveKernels before
  0.2.434. Samplers in `brm_two_stage_fit` can call it when they request a
  unit's log density. NLMEEstimation can call it for one subject or a subset
  of subjects. Refit affected models. We compared the values of single units,
  but no gradient and no fit.
- **Breaking:** `RKBRMI` now requires ReactiveKernels 0.2.441,
  ReactiveKernelsPPL 0.2.170 and ReactiveKernelsDistributionKernels 0.1.54
  or later. For JAX export, use ReactiveKernelsJAX 0.1.20 or later with
  ReactiveKernels 0.2.445 or later. ReactiveKernelsJAX 0.1.9 added
  support for the correlation factors of group effects.
  When installing ReactiveKernels from Git, use
  `subdir = "packages/ReactiveKernels"` for the core. Install the back ends
  from the same commit.
- **Check past JAX exports.** Regenerate modules written by
  ReactiveKernelsJAX 0.1.0 through 0.1.19 that use `end` in a `getindex`
  or `view` call inside the brackets of another array or tuple. In
  `w[getindex(q, end - 1)]`, `end` belongs to `w`. An exported module
  could use the last index of `q` and silently return the wrong entry
  or raise a bounds error. The nested brackets in `w[q[end - 1]]`
  already gave the right index.
- Regenerate JAX modules from before 0.1.19 that take `maximum` or
  `minimum` of signed integers over a generator with an unsigned `init`.
  A negative value could turn into a large unsigned integer. The same
  issue affects unsigned entries with a negative `init`.
- Regenerate JAX modules from before 0.1.17 that broadcast a function
  over a tuple. The module could call the function once on the tuple.
- Regenerate JAX modules from before 0.1.15 and C++ exports from before
  ReactiveKernelsCpp 0.1.20 if a cell or partition reads one row of a
  dotted call over array cells. The exported code could apply the call
  to each entry of the cell separately.
- Regenerate C++ exports from before ReactiveKernelsCpp 0.1.22 that
  sum a function over a generator, as in `sum(abs, (x for x in v))`.
  The generated code could omit the function.
- Several tasks can build `RKBRMI` models at once. With ReactiveKernels
  before 0.2.441, Julia could exit with an error such as "attempt to switch
  to exited task".
- The test and documentation environments now use ReactiveKernels 0.2.445,
  ReactiveKernelsJAX 0.1.20, ReactiveKernelsCpp 0.1.23 and
  ReactiveKernelsPPL 0.2.180. The main branch includes the data split
  fix for named tuples. For checked JAX modules, `jax_requirements` selects
  the fork that handles batched loops.
- For a `gmrf(...; multiresolution=r)` field with learned length scales,
  we tested one unit at a time with `r = 3` on ReactiveKernels 0.2.441
  and ReactiveKernelsPPL 0.2.180. With released Enzyme 0.13.239
  the log densities were correct, but the first request for a unit's
  gradient threw `EnzymeRuntimeActivityError`. With the Enzyme revision
  pinned in `test/Project.toml` (`53b9a1d3`) and its matching libEnzyme,
  the gradients agreed with finite differences.
- **New:** Write a bound `RKBRMI` model as a FlatPPL generative program or
  packed density. The optional extension translates neighbour-based
  space-time `gmrf` fields, exact `gp` terms, lognormal `censored_pmf` delays,
  negative binomial checks in `family_by`, hidden Markov emissions and
  keyed collections with both scalar and vector members. Load
  `ReactiveKernelsFlatPPL` (0.1.20 or later) and `JSON`, then use
  `write_flatppl(rk.model, rk_bound_plan(rk), destination; program=:generative)`
  or `program=:density`. Each export needs a new destination directory.
- `SBBRMI` accepts a `truncated` or `censored` law inside a response's
  `family_by`, as `RKBRMI` does. Each law has its own bounds, numbers or data
  columns, and only the rows its code selects are checked against them.
  Predictive draws stay inside the bounds of a truncated law.

  ```julia
  y .~ family_by.(code, truncated.(Normal.(mu, s), 0, nothing), Normal.(mu, s))
  ```

  A bound around the whole `family_by` reads the truncated law's CDF, and a
  censored or interval row need only be possible under its law. Around a
  `censored` law `SBBRMI` refuses such a bound. Existing Stan programs do not
  change.
- In a `@plate` cell, both backends accept a `truncated` or `censored` law
  inside `family_by`. Both refused it before.
- `RKBRMI` accepts the bounds of one law as keywords,
  `truncated.(D; lower=0)`.
- **Breaking:** A literal lower bound of `Inf` or upper bound of `-Inf` on a
  `truncated` or `censored` law is now an error that names the side, for every
  law. Some of these were errors before. `RKBRMI` built the others, such as a
  Gamma with an upper `-Inf`, and an observed response then had a density of
  `-Inf` everywhere. Write `nothing` for an open side.
- **Breaking:** Such a bound is also an error when the data do not hold the
  response. `RKBRMI` built some of these models. A missing response adds no
  density, but no prediction can lie inside such bounds either.
- A streaming window now learns the centering of a returning unit whose first
  fit ended before `LearnedCentering(; delay=true)` switched it on. The unit's
  waiting random effects and vector elements used to keep their packed
  coordinates for the rest of the stream. In one example with BRM 0.3.190
  their controls were still exactly 0 after a window of 1500 iterations. They
  now wait for the window's own exploration to read flat, or for a recovery,
  as in a first fit. New units, and controls that already learned, still
  learn from the first iteration.
- In such a window `diagnostics.centering.activation_window` is `nothing`
  until the switch and then names its window. It used to be 0. A stream whose
  windows all end before the switch never centers its waiting units, so give
  at least one window enough iterations. An interrupted window resumed with
  `brm_svi_resume` keeps the schedule it was saved with.
- **Breaking:** `LearnedCentering` now throws an `ArgumentError` if
  `start` or `step` falls outside its range after conversion to `Float64`.
  Choose a `start` that stays strictly between 0 and 1 and a `step` that stays
  finite and positive after conversion. Previously a `start` such as
  `big"1e-500"` or `1 - big"1e-30"` rounded to 0 or 1 and gave infinite logits.
  A `step` could round to 0 or infinity.
- A custom Stan family as the `simplex(lp, mo(c))` or `simplex(lp, mo1(c))`
  prior now comes from the module given as `SBBRMI(brmi; mod)`, for the density
  and for prior draws. It was found only in `Main`. A family defined in another
  module stopped `stan_code` with "Could not find ... in model, builtin, ...",
  and a family of the same name in `Main` was used in its place without a
  message. **Check past fits** of a model built for another module while `Main`
  held a family of that name. A StanBlocks builtin still comes first, and `Main`
  still serves a family the module does not define. A family may have the name of
  one of StanBlocks' Julia functions, such as `stan_code`. A missing family is
  now reported when the model is built, with the module that was searched.
- The printed `SBBRMI` writes such a prior as `($family)(...)`, which reads back
  in the model's module as the same family when the printer can verify a name or
  import alias there, or a path from the family's module or from `Main`. If it
  cannot verify a reference, it prints the family without the `$`. In that
  case reading the model back may fail.
- `brm_laplace_problem(...; integrate=...)` again accepts a measured
  `AR1Normal` series. Since 0.3.46 it could stop with "observation `z`
  has no term in the row-structured Laplace", because ReactiveKernelsPPL
  before 0.2.170 listed this observation as `z.y` in its roles. A series
  written as a `@scan` in the cell was unaffected.
- `brm_nlme_model` now uses the observed responses in the pointwise query
  to decide whether the model is Gaussian. With a measured `AR1Normal`
  series beside `Normal` responses it used to ask for the series' Normal
  parameters and stop with "`:observations` has no named distribution
  parameters for `z`".
- `brm_nlme_view` and `brm_nlme_model` now find the unit of each row of a
  `@plate` result from the random effects its cells read, such as `eta[i]`
  or `eta[k[i]]` with `k` a data column. Previously, another part of the law
  or the order of the data could decide. Where that was wrong,
  `brm_nlme_model` refused the model ("effect coordinates owned by another
  subject"), and `brm_nlme_view` silently gave missing entries of a `mi(a)`
  law to the wrong units. This could happen with equally long tables
  (`pred .+ dev[device]`), reordered rows or a plate with as many values
  as rows but several values in some cells. For example, with `loc = pred .+ x`
  and cells of lengths 2, 0, 1 and 1, only `brm_nlme_view` accepts the
  model. `brm_nlme_model` still refuses it.
  **Check past results** from 0.3.195 and earlier. Where the model might
  read rows in a different order, check each missing entry's unit in
  `view.subject`.
- **Breaking:** BRM refuses a `mi(a)` law on the grouping column's rows
  when it cannot trace the rows of the random effects in that law. The
  message names the value and suggests a rewrite. This affects even valid
  models whose helpers preserve row order.
  - A function called without a dot on a whole vector, such as
    `loc = double(eta)`, can reorder its rows. With `loc = reverse(eta)`,
    `brm_nlme_view` previously assigned missing entries by position to
    the wrong units. Write `2 .* eta` or `double.(eta)` with a function of
    numbers. For a permutation, use a data column and write `eta[k]`.
    Pass random effects as positional arguments. Even a dotted call passes
    keywords whole. `addprop` needs no edit.
  - For an index computed in a cell, such as `eta[k[i] + 1]`, prepare the
    index in the data. To pick rows of a predictor before the `@plate`,
    write `picked = eta[k]` and use `picked[i]` inside the cell.
  - Keep each cell to a single unit and compute one number in each cell.
    BRM may be unable to determine the length of a cell that contains a
    loop or draw, calls a function that may return a vector, or reads a
    component value without random effects.
  - A dotted call may read cells of several values only from the `@plate`'s
    own result, and only if Julia infers one number for each cell. BRM traces
    `sum.(pred)` but not `sum.(q)` with `q = pred .* x`. Write
    `total[i] = sum(pred[i] .* x[i])` in the cell instead. It traces
    `reduce(vcat, pred)` where the lengths of the cells are known, and no
    other `reduce`.
  - Index the cells of a `@plate` result `pred` by its own name. After
    `q = pred`, or in a component that receives `pred`, an index such as
    `q[3]` may read the third entry of all the cells joined instead of the
    third cell. This includes `q[i]` in another `@plate`. Write `pred[3]` for
    the cell, or `flat = reduce(vcat, pred)` and `flat[3]` for the entry.
    Nothing changes where each cell is one number, or where a component's own
    `@plate` reads the cells of `pred`.
  - Index before arithmetic on vector cells that a component returns from a
    `@plate` or receives as an input, even if each has length one. After
    `level ~ unit_cells(eta, t)`, the index in `q = 2 .* level` and `q[3]`
    may pick a whole cell or one entry of all the cells joined. Write
    `2 .* level[3]`, or compute in the cell. To pass entries to a component,
    pass `flat = reduce(vcat, pred)`. BRM still traces arithmetic on a
    `@plate` result of the same model by entry.
  - If a component indexes `mu[k]`, pass a data column as the index.
    Compute expressions such as `5 .- k` in the data before calling it.
  - If another package adds a submodel with `_rk_submodel_rhs!` that
    reads random effects, express it as an `@brm function`.

  For ordinary observations with uncertain row order, `brm_nlme_model`
  measures which unit each density reads. After the preparation point, a
  successful measurement uses one shifted baseline and two evaluations for
  each of ⌈log₂ n⌉ splits of the n units. All measured responses share these
  1 + 2⌈log₂ n⌉ extra evaluations. Diagnosing a refusal can take more.
  Measurement can fail to identify a unit or find several. Even after it
  succeeds, the locality check can reject a model when a unit's densities
  cannot be computed from its own rows, as with `reverse(eta)`.
- Known limit in 0.3.196, as in 0.3.195: an assignment such as
  `twice[i] = 2 * loc[i]` in a `@plate` over `eachindex(loc)` cannot be
  prepared for one unit at a time if `loc` is a dotted call over another
  `@plate`'s result, such as `loc = sum.(pred)`. It stops with "observation
  partition reads ... effect coordinates owned by another subject". In
  0.3.196, write `twice = 2 .* loc` outside a `@plate`, or loop over
  `eachindex(eta)` if `eta` has the same rows. Observing
  `y[i] ~ Normal(loc[i], sigma)` over `eachindex(loc)` works.
- `brm_nlme_view` and `brm_nlme_model` now trace a component's returned
  value in its own code. With a return such as `mu[k]`, the view could
  give missing entries of a `mi(a)` law to the wrong units and
  `brm_nlme_model` could refuse the model.
- A table `mi(t)` read at the same index as a `@plate` result without
  unit random effects stays a table. BRM previously refused the model.

## 0.3.195

- When NLMEEstimation integrates every random-effect family, a subject
  reaching the Laplace iteration limit no longer costs the other subjects
  their marginal values, modes or covariance blocks. The warning identifies
  the affected subjects. Their values are `-Inf` and the gradient of a sum
  including them is undefined. A batch of converged subjects alone still
  returns its gradient, even if a subject outside that batch failed.

## 0.3.194

- **Breaking:** `adaptive_centering_frame` now describes the separate grouping
  means by default (`block_means = true`), as `adaptive_centering_problem` has
  sampled them since 0.3.173. Called without options, the two used to give
  different coordinates for a model such as `mu ~ 1 + (1 | g)`, with the same
  number of controls and no error. For a model whose groupings get a separate
  mean, `fixed` now has `kind = :block_means` and the walks' map is in
  `fixed.inner`. On every model a random-effect `location` also has `sums`. Pass
  `block_means = false` to both functions for the previous rows.
  `adaptive_centering_problem` and `adaptive_centering_cells` are unchanged.

## 0.3.193

- A printed model writes a bounded prior as `restricted`, for example
  `sigma ~ restricted(Normal(0, 1); lower=0)`. It used to print the deprecated
  `sigma ~ Normal(0, 1; lower=0)`, also for a model written with `restricted`,
  so copying the text gave a deprecation warning. The law, the emitted
  programs and the declaration that fitted states store are unchanged. The
  text of `string(model)`, a descriptor's `formula` and `brm_model_view`'s
  `source` changes. A bounded law that is not a `Distribution` type, such as a
  custom function, still prints its keywords.

## 0.3.192

### Embedded Laplace and staged fits

- When a plan drops a random-effect term, `integrate = :auto` and
  `brm_laplace_problem(rk; integrate = plan)` keep the design columns of
  integrated coefficients. Dropping `(1 | a)` from `1 + x + (1 | a)` could
  erase the slope's covariate. In a simulation with slope 0.8, the mode
  changed from 0.0 to 0.68.
- `brm_laplace_integration(...; conditional = K)` now weights proposals with
  the prior scales at each draw's own design point. It used the last point's
  scales. In a Gaussian example the ratio of observed to exact standard
  deviation fell from 1.10–1.63 to 0.997–1.01. The standalone
  `brm_laplace_draws` already used the right scales.
- Laplace fits start at the prior medians from `brm_start`, including the
  hyperparameters of `hsgp`, `car` and `cdar` terms that used to start at one.
  An `hsgp` example reached the same mode in 92 iterations, down from 96.
- `brm_laplace_draws(...; conditional = K)` gives zero weight to a proposal
  with a failed ODE solve or a nonfinite density. A failed solve could stop
  the call and a `NaN` could select the first proposal. If a unit has no
  usable proposal, the call reports an error.
- In `saem(...; integrated = ...)`, when a subject's sampled effects cause
  its mode search to fail, BRM retries with those effects reset to zero.
  If that succeeds, only the excluded subjects get `-Inf` and the others
  keep their conditional values and gradients. The gradient of the batch
  sum is undefined. With every family integrated there are no sampled
  effects to reset. A failed search still gives every subject `-Inf`.
- Interrupting stage 1 of `brm_two_stage_fit` used to start sampling units
  at unfinished estimates. It now returns the unfinished `stage1` with a
  warning and no draws. Passing that result explicitly as `stage1=` still
  requests sampling at those estimates.

### Streaming and combining SVI fits

- A window following `sparse_globals = :collapsed` keeps the joint factor
  of the sparse globals. A correlation of −0.87 in one example used to
  become zero in the next window's prior and now stays at −0.87. Omit
  `sparse_globals` (now `nothing` by default) to keep this mode. Switching
  a joint factor to `:sites` is refused.
- `diagnostics.coupling.units[i].marginal_sd` includes those correlations.
  In a simulation the ratios of reported SDs to draw SDs changed from
  0.92–1.29 to 0.97–1.03.
- **Breaking:** a window using `:collapsed` rejects a previous
  `LowRankGlobal` fit with loadings on sparse globals. The window used an
  incorrect prior curvature in this case. Continue that stream with `:sites`.
- `brm_svi_combine` matches missing `mi(x)` entries by unit and position
  within the unit. Matching slice row numbers could swap estimates or
  reject two slices with a gap in the same row. In a two-unit example
  both estimates (1.77 and −1.42) now reach the combined start, where
  neither did before. Keep whole units in each slice, with their rows in
  the original order. Incompatible or older entries start afresh with a
  warning. An indexed table must be the same in both data sets.
- A returning unit keeps its random effects but starts new observations'
  missing entries from their prior. One new entry used to start at 1.40,
  the previous observation's estimate, and now starts at 0.0. On the
  checkpoint's own data the estimates are retained. Earlier checkpoints
  without this information give a warning and start the entries afresh.
- **Breaking:** a window on different data rejects centered missing
  `mi(x)` entries that could inherit another observation's estimate.
  Fit the stream with `RKBRMI(brmi; completions = (:x,))` from its first
  window. Entries of an unchanged indexed table can carry over.
- **Breaking:** in `brm_nlme_view`, a missing entry's `subject_margins`
  level changes from a row or group number to `(; unit, row)` or, for
  `mi(x)::shares(total, rows)`, `(; unit, group, entry)`. SVI can now
  distinguish several free entries in the same group.
- `brm_nlme_view` recognizes indexed tables such as `x[device]` even when
  their row count matches the observation count. This admits models with
  missing table entries that BRM previously assigned to observation rows.
- During exploration, `brm_svi_fit` skips the mean-point gradient when
  coupling is held at zero. This reduces `unit_gradient_calls` without
  changing estimates.

## 0.3.191

- RK adaptive centering now follows a positive scale through any acyclic
  chain of supported helper definitions. Previously a ninth helper could
  cost a population coefficient its cell. A top-level joint R2D2 budget
  now uses the same computed `reference_scale` for the population and
  group effects. Start a fresh run if the set of cells has changed.
- Adaptive centring on `reprocess(sb, new_data)` now computes each group's
  location on the new rows. The Stan backend could read the training rows
  or leave out the projection. Recreate older replays from the fit to use
  the new rows for centring.
- **Breaking:** WarmupHMC rejects older controls where this changes a
  location or the split of grouping means. Resume with the original BRM
  version or start a fresh run. The posterior draws remain valid.
- A frozen replay of an `RKBRMI` fit with a random slope over a factor, such as
  `(1 + factor(h) | a)`, now takes new rows that lack a fitted level of `h`, down
  to one row. `reprocess(rk, new_data)` and `RKBRMI(model, state)` stopped with
  "the new data changes the fitted RK program" or "has a single observed level".
  The replay keeps the fit's coordinates, and its predictions are those of the
  same rows inside a larger replay. A level the fit never saw is refused, and the
  message names it. `SBBRMI` already replayed such rows. `brm_start` on a replay
  takes the fit's block scales, also inside a component call.
- In `(1 + factor(h) | a) + (1 | h)`, `resample_groups=(:h,)` redraws the
  group effects of `h` and keeps the slope's fitted levels. Previously an
  unseen value could silently take the reference level's slope. Check past
  predictions if the new rows contained such values. A saved replay now
  records the new groups and the fitted contrasts separately.
- `rk_design_binder(rk)` now refuses a level the fit never saw in the column of a
  random factor slope, `(1 + factor(h) | a)`, or of an interaction, `x & h`, also
  inside a component call. From the second design of a kind on, it read such a
  level as the reference level without a message. Check the predictions of a
  binder that may have been given such rows.
- A saved state from an earlier version replays such rows too, except with a slope
  over a `CategoricalVector` of text: it does not say which declared levels the
  fit observed. It still replays rows that hold every level. For other rows,
  export it again from the fit (`brm_fitted_state`). The draws stay valid.
- **Breaking:** `read_rk_artifact` cannot read a file that an earlier version
  wrote, since the plan in it has one more field. Write the artifact again.

## 0.3.190

- **Breaking:** `reprocess` on `SBBRMI` now checks which rows are censored
  and their limits for `interval_censored(x; upper=u)`. Previously a new
  censored row could inherit another row's hidden value by position.
  Keep the fitted rows in order, or a prefix containing a censored row.
  Measured values above the limit may change. Fitted draws cannot predict
  new censored rows. Use `freeze_constants=false` to prepare a new fit.
- **Breaking:** A scalar law over a list of vectors now fails even when
  BRM cannot infer another argument's shape. With one vector per subject
  in `loc`, `y .~ Normal.(loc, addprop(loc, a, b))` passes a vector to
  each `Normal`. BRM already refused `y .~ Normal.(loc, 0.5)`. The same
  check now covers `LocationScale`. Write the law in the cell that
  computes `loc[i]`, or use a second cell.

  ```julia
  @plate for i in eachindex(y)
      y[i] .~ Normal.(loc[i], addprop(loc[i], a, b))
  end
  ```

  Both `RKBRMI(model)` and `SBBRMI(model)` check new fits. Open a stored
  RK fit with its original declaration using `RKBRMI(builder(design), state)`.
- **Breaking:** Inside a `@plate` cell, BRM now rejects an undotted scalar
  law over a vector even when another argument has unknown shape, a cell
  input is missing, or a bound is also a vector. Use dots for each entry
  and pass the bounds by position.

  ```julia
  y[i] ~ Normal(loc[i], addprop(loc[i], a, b))                # refused now
  y[i] .~ Normal.(loc[i], addprop(loc[i], a, b))
  y[i] ~ censored(Normal(loc[i], 0.5); lower=lloq[i])         # refused now
  y[i] .~ censored.(Normal.(loc[i], 0.5), lloq[i], nothing)
  y[p] ~ Normal(field, 0.2)       # refused now, with `field ~ 0 + gmrf(...)` in the cell
  y[p] .~ Normal.(field, 0.2)
  ```

  These edits preserve the density and coordinates. Scalar observations,
  vector-valued families, custom laws and Stan's `normal(loc[i], s)`
  keep their existing behavior. Stored fits still open and can replay
  onto new groups.
- Error messages now show positional bounds for dotted cell laws and
  identify the lists used in wrappers and computed arguments. For a flat
  response they suggest concatenating groups with `reduce(vcat, loc)`.
- **Wrong result repaired.** `RKBRMI` could silently drop an impossible
  bound on a Gaussian, Poisson or Student-t response. For example, it fitted
  `y .~ truncated.(Normal.(mu, s), Inf, nothing)` as `y .~ Normal.(mu, s)`.
  The formula check now rejects a lower `Inf` or an upper `-Inf` in
  `truncated` and `censored` and names the offending side. Rebuilding a
  stored fit with such a bound also fails. Correct the bound and refit.
- `SBBRMI` now accepts a lower `-Inf` or an upper `Inf` as an open side of
  `truncated` and `censored`, just like `nothing`. This works by position
  and by keyword, in a formula and in a `@plate` cell. `RKBRMI` now also
  accepts a literal lower `-Inf` in a formula.
- `brm_description` now states a declared parameter's truncated prior once
  on `RKBRMI`. On both backends the prior's support includes positional
  bounds and omits open sides such as `upper=Inf`. This also applies to
  `effect`, `sd` and length scale priors. A `family_by` prior's description
  no longer repeats the declaration.

## 0.3.189

- The whole-model solver in `brm_laplace_problem` can now pass a sharp
  corner that disappears as the likelihood weight increases. Previously
  one unit could stall there and make the entire point score `-Inf` even
  when every final mode was smooth. At full weight, each unit still has
  to pass the usual convergence and curvature checks.

## 0.3.188

- Stan prediction and adaptive centring now read the fitted basis size of
  `hsgp(t; by=subject, k=K)` when the model declares `K = constant(4)`.
  This also works for an ungrouped smooth. A descriptor can now read
  `factor(site)` when the model computes `site` from data, including
  predictors with random slopes for that factor.

## 0.3.187

- **Breaking:** use [nsiccha/jax commit `d9060efac`](https://github.com/nsiccha/jax/commit/d9060efacb6acdeebb650b6a57f6eb9b34c3f1e4)
  on `jax-v0.12.2-fleet-repairs` for exported models that check response
  arguments and evaluate a batched loop. For example, a truncated `family_by`
  with Normal and Gamma responses imports on `cd740566d`, but `log_density`
  raises a `ValueError` when JAX checks the batched Gamma series. If
  `jax_requirements(source)` lists an older fork commit, replace it with
  `d9060efac` when installing the requirements.
- **Breaking:** regenerate the C++ header, source and bindings together when
  upgrading an existing export. ReactiveKernelsPPL 0.2.150 derives the fields
  of the data entry from the Julia graph. The fields and their order can
  change. Stored BRM fits keep their fitted values by name.
- When a matrix computed at a trial point has no Cholesky factor, `RKBRMI`
  now rejects that point with log density `-Inf` and continues the fit, as in
  compiled Stan. Previously the fit stopped. This holds for the covariance of
  an exact `gp(x)`, for the level correlation of
  `hsgp(x; by=g, cor=multigroup(Omega, tau))`, and for the kernels of
  `multigroup((x, y), lambda; method=...)`. If the covariance depends only on
  known values, a failed factorization still raises an error. The change
  preserves the program identities used by stored fits and SVI checkpoints.
- `RKBRMI` now rejects a trial point when a sampled or computed scale, rate
  or shape underflows to zero or is `NaN`. Previously a `DomainError` ended
  the fit. ReactiveKernelsPPL 0.2.135 added this check for direct
  `BetaBinomial`, `Gumbel`, `Chi`, `Chisq`, `Rayleigh`, `InverseGamma`, `FDist`
  and `BetaPrime` responses. Version 0.2.136 extended it to the laws of a
  `family_by`. A finite negative value or invalid data still raise an error.
- **Breaking:** JAX modules for these checked responses and for
  `cor=multigroup(Omega, tau)` now return `-inf` at a failed trial point.
  They require the JAX fork above and refuse to import on a released JAX,
  as modules with `MvNormal(mu, K)` or an ODE already did. To stay on a
  released JAX, export with `jax_source(...; runtime_checks = :debug_check)`, which
  needs ReactiveKernelsPPL 0.2.152. Such a module does not reject the point.
  Its density can be `NaN`, infinite or a finite wrong number. Regressions with a
  `Normal`, `Poisson`, `NegativeBinomial2`, `Bernoulli`, `Gamma` or `LogNormal`
  response still run on a released JAX. `jax_source` still refuses a model with an
  exact `gp(x)` or with `multigroup((x, y), lambda; method=:inducing)`.
- **Breaking:** `gp_chol_latent(K, z)` throws a
  `ReactiveKernels.FactorizationFailure` for a `K` without a factor. It was an
  `ArgumentError`, and its message no longer names the pivot.
- **Breaking:** Treebars is an ordinary dependency, no longer a weak one. It is not
  in Julia's registry, so an environment that adds PowerScaling by URL for BRM must
  add Treebars in the same call.
- **Breaking:** higher version floors: ReactiveKernels 0.2.308, Treebars 0.1.18,
  ReactiveKernelsDistributionKernels 0.1.47, WarmupHMC 0.3.59, AlgebraOfVega
  0.2.210, StanBlocks 0.2.133 and HTMXObjects 0.1.337. StanBlocks now needs
  MutatingFunctions. Environments with StanBlocks and without ReactiveKernelsPPL
  must add MutatingFunctions by URL.
- C++ export works again for `Bernoulli` and `Binomial` responses with a direct
  `cloglog(p) ~ ...` link. It stopped at `_LOG_HALF_EPS` in 0.3.156.
- The compiled C++ gradient of a truncated `family_by` response is corrected.
  With a tight upper bound it could have the wrong sign on Normal rows even
  when the log density was right.
- An SVI checkpoint is replaced in one step, so a process that stops while it
  writes leaves the last complete one.
- `brm_predictive_draws` predicts all draws in one call with the native Stan
  operation. A supplied `:predict` operation still receives one vector and
  one integer seed per draw. The draws for a given `seed` are the same as before.
- The web app can again compile a model and show the default Pathfinder fit.
  The compile step still requested a source file after the app switched to
  building the library directly from Stan code.
- In the web app, a click on an example reloads the tab that is open. It always
  went back to the first tab.

## 0.3.186

- Adaptive centring now treats columns computed from data in the model body
  like supplied columns. This fixes the limitation in the earlier
  `popcoefnames` entry below. Covariates and factors enter group locations,
  and a computed grouping such as `h = copy(g)` works in `(1 | h)`. This
  also covers interactions and the inputs to `mo`, `rw` and `cdar`.
- **Breaking:** WarmupHMC rejects older controls when a computed column
  changes a centring location or the split of grouping means. For `RKBRMI`,
  this also affects controls saved since the coefficient fix for `mo(u)`
  or `factor(site)` with a computed `u` or `site`, even when the location
  stayed the same. Resume with the original BRM revision or start a fresh
  run. Posterior draws in model coordinates remain valid.

## Unreleased

- Fixed: `hsgp(x, z; domain = ((x_lo, x_hi), (z_lo, z_hi)))` accepts data fields as the
  bounds, as one axis did (`domain = (lo, hi)`). It stopped with "expects one
  `(lower, upper)` pair per axis". A frozen replay checks each bound against the fit's,
  as it does for one axis.
- Fixed: the members of a keyed collection (`name[record.key] ~ component(record)`) keep
  the docstring of their component in the emitted program and in `jax_source`. The
  densities BRM writes for a censored delay and for a `weighted` observation of a
  family with its own density now have one too. The models and their stored fits are
  unchanged.
- Fixed: `brm_svi_resume` continues a checkpoint of BRM 0.3.166 or earlier whose table
  held one array for several rows of a column, such as `x = fill(grid, n)`. Since
  0.3.167 a model copies each row, and the checkpoint was refused with "its bound data
  or frozen preprocessing (x)".
- Fixed: `brm_cut_family(inputs, downstream, data, upstream, U)` could take 25 minutes
  to compile when it was the first call of a Julia process that replays a fit. Julia
  analysed the comparison with older spellings of a stored program again for every way
  the spellings nest.
- **Breaking** for Stan models whose ordinal location predictor contains a
  bare text factor. With three levels, `eta ~ 0 + period + x` now fits two
  contrasts for `period`. The thresholds supply the intercept. The model
  loses one coefficient, so refit it before using draws with the new design.

- `popcoefnames` and `effect` priors recognize columns computed from data
  in a model body. For example, `diet = copy(code)` gives `mo(diet)` the
  label `:mo_diet`, and a computed integer factor keeps its own contrast
  block. Coefficient queries, start values and power scaling use the fitted
  columns. On text data, `effect(w, x & g)` reaches all the interaction
  columns in `w ~ 1 + x + x & factor(g)` for both `~` and `.~`.
  Adaptive centring can still miss a computed column, which can slow
  sampling without changing the model.

- Model descriptions omit unused equations for bounded vector priors.

- `brm_description` writes the domain of an `hsgp` with the page's `digits`:
  the half-width gets that many significant digits, and the center is rounded
  to the same decimal place. The text says so where the center has other digits
  than the rest of the page. Before, both had five digits whatever `digits`
  said (`c = -4.79982` where four digits give `c = -4.7998`).
- Code of `RKBRMI` that a package image holds, from the opt-in precompile
  workload or from a package's own, stays valid when StanBlocks loads and when
  a model defines `_rk_observation_source!`, `_rk_callable_source!` or
  `_rk_submodel_rhs!` for its own families and functions. BRM asked these
  functions directly, so Julia discarded the callers with each new method, the
  largest compiled function among them. StanBlocks before 0.2.137 still
  discards the same code for a reason of its own.
- The table of effective priors that `brm_description_markdown` writes has its
  third column, "Prior listing", only when `prior_anchors` gives at least one
  prior a link. Without links the table has two columns. Before, the third
  column was always there and could be empty in every row.
- When RKBRMI refuses a fitted state because this version emits the model
  differently, the message now also says when to refit instead of exporting the
  state again. An RKBRMI fit from before 0.3.106 with
  `effect(lp, :) ~ r2d2(...)` and group effects is such a case: its draws are
  of another model.
- Opening a stored fit (`RKBRMI(model, state::BRMFittedState)`) recovers its
  plan faster, above all for a state with smooth terms that BRM 0.2.440 or
  earlier exported. BRM compares the stored program with that spelling first,
  where it tried every later one before it, prints each program once per
  comparison, and copies its expressions at a fraction of the cost. Which
  states open, and what they open as, is unchanged.

## 0.3.185

- The sparse Laplace solver in `brm_laplace_problem` can now continue when
  the conditional mode sits at a sharp corner for part of the search. It
  could previously return `-Inf` even when the mode was smooth at full
  likelihood weight. The final convergence and curvature checks still apply.

## 0.3.183

- `BayesianRegressionModels.emit_rk_artifact(rk; case_id)` saves the final
  plan and source of `rk = RKBRMI(brmi)`. Use it to replay a fit or compare
  its coordinates with Stan. The existing call on `brmi` captures source
  before activity analysis, when effects shared with an absent response
  can still be in the sampled block.
- When a random-effect block has different numbers of margins in RK and
  Stan, `brm_coordinate_transport` now throws `BRMCoordinateTransportError`
  with reason `:parameterization_mismatch`. The message keeps both counts.

## 0.3.182

- `RKBRMI` now builds a model with `factor(x; ref=...)` whose contrasts share
  a budget `sd(...) ~ r2d2(...; include=(:population, :contrasts))` with the
  random effects. It stopped with "Collection is empty, must contain exactly 1
  element". Each contrast takes the share and the variance of its own level,
  as with `SBBRMI`.

## 0.3.181

- An `RKBRMI` fit whose random-effect scales share an R2D2 budget
  (`sd(...) ~ r2d2(...)`) can now be replayed on new rows, by
  `reprocess(rk, new_data)`, by `RKBRMI(model, state)` and with
  `resample_groups`. Every such replay was refused. A budget with
  `include=(:population, ...)` keeps the fit's column variances, so the prior
  of the fit's draws does not depend on the new rows. A random slope over a
  factor still needs every fitted level of that factor in the new rows.
- **Breaking:** a saved state (`brm_fitted_state`) of a fit with
  `sd(...) ~ r2d2(...; include=...)` from an earlier version is refused, since
  it holds no variances. Export it again from the fit with this version. The
  draws stay valid. In `rk_bound_data`, these variances are now named after
  their column, as for `effect(lp, :) ~ r2d2(...)`: `x_fit_var`, not
  `mu_x_r2d2_variance`.
- `RKBRMI` now builds an `effect(lp, :) ~ r2d2(...)` budget over a column that
  `standardize`, `zscale` or `center` computes. It stopped with "assignment
  references unknown name x_fit_fit".
- An `RKBRMI` replay on a single row, or on rows where `x` is constant, now
  accepts a random slope over `standardize(x)` or `zscale(x)`. It stopped with
  "requires at least two training values" or "requires nonzero sample
  variance".

## 0.3.180

- **Breaking:** adaptive centering of a replayed `RKBRMI`, from
  `reprocess(rk, new_data)` or `RKBRMI(model, state)`, now follows the
  replay's own rows, with the fit's levels, standardization and constants. It
  used to read the fitted rows, or no projection at all when the two had
  different numbers of rows. Inside a record component it read the new rows,
  but standardized them anew. Posterior draws in model coordinates are not
  affected. Where a location moved, the saved controls of a run on such a
  replay are refused: resume it with the original version, or start a fresh
  run. Controls of runs on the fitted data stay valid.
- `adaptive_centering_cells` and `rk_centering_cells` now accept a
  `reprocess` replay that leaves out a fitted group. They stopped with "has
  more rows of draws in the RK layout". The group keeps its coordinates and is
  centred on its matched population coefficients.
- `adaptive_centering_problem` of a model with a `cdar` term now accepts a
  replay with another number of rows. It stopped with "cdar level coordinates
  cannot project the population coefficient(s)".
- `rk_centering_cells` now covers a random-effect block in which one group
  cannot identify a slope, such as a group whose `x` is always 0. It used to
  list the whole block in `skipped`.

## 0.3.179

- `rk_centering_cells` now covers a record component's random effects when
  their predictor also has a population factor, as in
  `base ~ 1 + factor(config.h) + (1 | config.unit)`. It used to list them in
  `skipped`. Records may hold different levels of the factor.

## 0.3.177

- `rk_centering_cells` now covers random-effect blocks with factor slopes,
  such as `(1 + factor(h) | a)`. It used to list every cell of the grouping in
  `skipped`, the intercept's included. In `design`, `columns` names a factor
  slope as `(; column, level)`, the data column and fitted level of its
  indicator. Entries for other slopes are unchanged. Code that reads `columns`
  or `column` as names should accept this form.

## 0.3.176

- `RKBRMI` now builds a random-effect block with factor slopes and
  `sd(...) ~ r2d2(...)` scales whatever the factor's levels are. Text levels,
  integer levels other than `1:K`, a changed reference and reordered
  categorical levels stopped with "R2D2 margin order differs from the shared
  allocation". Each slope takes the share of its own fitted level, as with
  `SBBRMI`. Models that already built are unchanged.

## 0.3.175

- Adaptive centering now projects each factor slope onto the correct fitted
  level on both backends. A slope could miss its population coefficient or
  read another level's coefficient, especially after changing the reference.
  **Breaking:** If this changes a location, resume an older WarmupHMC
  checkpoint with the original BRM version or start a fresh run. The new
  wrapper rejects incompatible saved controls. Both settings of `block_means`
  use the correction. Completed model draws remain valid.
  The separate `rk_centering_cells` chart still skips groupings
  with factor slopes. Check its `skipped` rows for coverage.

## 0.3.174

- `brm_population_effect_draws` for `RKBRMI` now returns `columns[i]` with the
  coefficient name, term, fitted category (`level`) and `reference_level` for
  `draws[:, i]`, including after selection by term or name. Existing names and
  draws are unchanged. **Breaking:** Code that requires the exact five-field
  named tuple should read the fields it needs by name or accept the sixth
  field, `columns`.

## 0.3.173

- **Breaking:** `adaptive_centering_problem` samples the mean of each grouping's
  effects apart from the population coefficient it trades off with, on RKBRMI and
  SBBRMI. In `mu ~ 1 + (1 | a) + (1 | b)` a constant moves freely between the
  intercept and either grouping's effects, which no centring of a level removes.
  The sampler now moves in the intercept plus the groupings' weighted means, those
  means and the contrasts between levels; the same holds for a slope, on a
  covariate or a factor, and for a grouping beside another one compiled as
  sum-to-zero contrasts. The model, its priors and returned draws do not change.
  What changes is the sampler's own coordinates:
  - A position you pass as a sampler's `init` is read in those coordinates, and they
    now differ from the model's at the default controls too. Map a model point, such
    as one of `brm_start`, first: `last(WarmupHMC.InverseFunctions.inverse(
    WarmupHMC.reparametrizer(adaptive))(start))`. Unmapped, the chain starts at
    another point of the same model; its draws are valid.
  - The wrapper's `reparametrizer` is a WarmupHMC `ComposedReparametrization` around
    the cells, and `adaptive_centering_controls` rows of such a block have
    `level = :mean` or `(:contrast, level)`.
  - Controls or warm-up checkpoints recorded before are refused. Pass
    `block_means = false` for the previous coordinates, for example to resume such a
    checkpoint.
- `adaptive_centering_frame(...; block_means = true)` describes that map as plain
  data. Its default, and `adaptive_centering_cells`, keep describing the wrapper
  under `block_means = false`.

## 0.3.172

- In model description equations, `orthogonal_to` now keeps its literal
  underscore. Keyword names such as `domain` and `k` use the same upright
  type as function names.

## 0.3.171

- Fixed: `reprocess` to a design without the response, and `rk_prior_draws`, work for a
  `@plate` cell that reads no data column besides its response, such as
  `y[i] ~ Normal(2.0 * a[i], 0.5)` over `eachindex(a)`. Both stopped with "`new_data`
  omits response `y`, which this model also reads as `y_cell_input_y`". The fitted
  program is unchanged, so stored fits and checkpoints continue. A cell that reads the
  response's values still needs the response.
- Fixed: an SMC or SVI checkpoint could be refused, for SMC with "binding has changed",
  when two equal data columns were one array in one session and two arrays in the other.
  0.3.167 copies each column, so it refused every SMC checkpoint of an earlier fit whose
  table held one array under two names. Equal columns now read alike. A model with two
  separate equal arrays gets a new identity by this. What an older version stored for it
  continues: checkpoints, tuning schedules (`SMCOptions(; tuning)`) and stopped tuning
  runs (`resume`). `brm_smc_compare` takes a fit restored from an older checkpoint
  beside a new one.
  - A data or window update continues from the stored fit or the stored carry. If you
    build either again with this version, a tuning run or schedule from an older version
    does not match it and has to start again.
  - `brm_laplace_problem` targets have their own identity. It reads equal columns alike
    already and does not change.
- Fixed: `rk_logdensity_problem(rk; ad_backend = nothing)` returns a problem that
  offers the log density alone, and `LogDensityProblems.capabilities` now says so
  (order 0). It reported a gradient, so a caller that asked first was told to
  request one that raises an `ArgumentError`. Preparing no gradient is much
  cheaper for a check at a fixed point. The docstring describes the option.
- The counts `brm_check_coordinate_transport` returns (`factors`, `simplexes`,
  `centered`, `completions`, `fields`) are the comparisons it made. They were the
  numbers the transport declares.
- `brm_svi_checkpoint`'s documentation says which stored states continue in a later
  version: those of BRM 0.2.441 and later, and earlier ones with smooth terms.
- Since 0.3.167, `brm_coordinate_transport` and `brm_nlme_joint_map` refuse two models
  built separately from the same data ("build both backends from the same BRMI
  instance"), because each model holds its own copy of the columns. Build the model once
  and pass it to both backends: `RKBRMI(model)` and `SBBRMI(model)`.

## 0.3.170

- **Breaking:** `x * z` of two columns in a formula means `x + z + x & z`, as in R
  and as the documentation said. It was one product column with one coefficient.
  Write `x & z` or `protect(x * z)` for that model. The rule holds for factors
  (an integer column is one), for transformed and completed columns, and in a
  group block, `(1 + x * z | s)`. A term the formula has already is not added
  again, and `a * b * c` has all seven terms. A sum in the product is its terms:
  `(x + w) * z` is `x + w + z + x & z + w & z`. A column times numbers
  (`x * 2`, `slope * x`) and everything inside a call (`offset(slope * x)`,
  `log(x * z)`) stay as they were. Refused are `x * x` (write `x^2`) and a number
  beside several columns (`2 * x * z`; write `protect(2 * x * z)`).
- **Breaking:** `g & h` of two factors has as many coefficients as the formula's
  other terms leave open, as in R. `0 + g & h` has one per combination. SBBRMI
  gave it (K₁−1)·(K₂−1) and dropped the first level of each factor.
  `1 + g + h + g & h` has (K₁−1)·(K₂−1) on both back ends; RKBRMI refused it.
  `1 + g + g & h` has contrasts of `h` within each level of `g`. `1 + g & h` has
  one coefficient too many and is refused when the model is built, on SBBRMI too:
  write `0 + g & h`, or `1 + g + h + g & h` for the old SBBRMI coding with its
  main effects.
- **Breaking:** the effects of a group block follow the same rule.
  `(1 + x & g | s)` has one slope per level of `g`; SBBRMI gave contrasts with the
  first level, and RKBRMI refused factors in a block's interactions. Write
  `(1 + x + x & g | s)` for contrasts. `(1 + g & h | s)` is refused.
- `x & factor(g; cmc=false)` keeps contrasts, also without `x` in the formula.
- `popcoefnames` and prior addresses read a product of three columns, such as
  `x & g & h`.
- `RKBRMI` accepts `norminvcdf(p) ~ …`, the probit link under the name BRM
  exports. Only `SBBRMI` did.
- `effect(mu, :) ~ r2d2()` beside `ar(time)` or `me(x, sd)` on `RKBRMI` says that
  the term has no share in the allocation. It ended in a `KeyError`.
- `RKBRMI` accepts `1 + x^2 + x^3 & g`, `1 + log(x + 1) + log(x + 2) & g` and
  other products whose factors differ from a main effect by a number inside a
  power or a function. It refused them as the same column twice.
- `reprocess` replays a model with `mo1(c)` on `SBBRMI`, as it does `mo(c)`.
- `reprocess` on `SBBRMI` replays models whose priors ship constants in the data:
  `s ~ Dirichlet([1.0, 2.0])`, `MvNormal(m, S)`, `s[1:2] .~ Normal.(2 .* w, 1)` and
  `family_by` with a code or bound computed from the data. It stopped with
  `derived vector with no preprocessing record`.
- **Breaking:** `reprocess` on `SBBRMI` refuses new rows for an exact `gp(x)` and
  for `me(x, sd)`, as `RKBRMI` does. Both hold one latent value per fitted row,
  and the replay gave these values to the new rows by their position. The fitted
  rows, or the first of them, still replay. Use `hsgp(x)` to predict at new `x`,
  or `freeze_constants=false` for a new fit.
- The C++ data entry of a first fit (`replay=false`) refuses a model that
  `reprocess` made. It computed centring, scales and levels from the new rows
  without a message. Pass `replay=true`, or export from the fitted `RKBRMI`.
- `brm_conditional_draws` works for `Normal` and `NegativeBinomial2` responses
  with a predictor for the scale. It called the choice of predictor ambiguous, and
  `logical=:sigma` returned draws of `mu` labelled `sigma`; that is refused now.
- `reprocess(rk, design)` on `RKBRMI` accepts a design without the response for
  `Binomial` and `BetaBinomial2` models. A `Multinomial` response must still be
  there, since its matrix gives the number of categories.
- `brm_multigroup_field` subtracts the value at the anchor for a term with
  `anchor=`, and refuses a term with `orthogonal_to=`. It ignored both, so its
  curve differed from the fitted one without a message.
- Messages that quote a statement with a macro call, such as `@scan for …`, show
  it as it was written, without `#= file:line =#`.
- `brm_predictive_draws(d, draws; problem, seed, data)` returns column `i` for row
  `i` of `data`, also for a plate over `groups(g; order=t)`, whose draws are group
  by group. `brm_response_rows(d, :y, data)` gives the row of each predicted value.
  Without `data` the order is the program's, as before.
- On Julia 1.12 and later, a precompile workload that builds several models in one
  call keeps all of them with `--depwarn=error`, and gives no warning without it.
- `reprocess` on `SBBRMI` replays a plate that reads whole rows of a data matrix,
  `X[p, :]` with `p in groups(g)`. It asked for a vector, on the fitted data too.
- `1 + hsgp(x, z; at=pos)` works on `SBBRMI` when the numbers of rows and of
  locations differ. The intercept had one entry per location, and every evaluation
  failed.
- `population_draws(...; groups=:g)` also sets the ordinary effects of `g` to zero
  when another predictor has an exact total block of `g`. It left them at their
  fitted values without a message.
- `brm_predictive_draws(fit::SBBRMI, draws, names, rows; seed, new_levels=[:g])`
  predicts rows that name fitted and new levels of `g` together. A fitted level
  keeps its effects, a new one is drawn from the fitted population, and column `i`
  is row `i`. `reprocess` keeps the effects of all levels or redraws all of them.
- `brm_population_effect_draws(rk, draws, names, :mu)`, or with the result of
  `rk_restore_draws`, returns the population coefficients of an `RKBRMI` fit by
  name: `coefficients` as `popcoefnames` lists them and factor contrasts, `draws`,
  `link` and `inverse_link`. `coefficient=:x` reads one.
- `popcoefnames` and `ranefcoefnames` name the coefficients of `mo(c)` and
  `me(x, sd)` without StanBlocks loaded. They stopped with a `MethodError`.
- `SBBRMI` accepts a column of whole numbers as the response of `primary_censored`,
  `double_interval_censored`, `InverseGaussian`, `truncated` and `censored`
  continuous laws, such as delays in days, and as new rows of a column that held
  reals in the fit. The Stan program did not build. `RKBRMI` accepted them.
- **Breaking:** the statements of a `@plate` cell are read as Julia reads them also
  when the data lack a response of the cell. `y[i] ~ Normal(a[i], 0.5)` with
  several entries per cell was refused, but accepted when another response of the
  same cell was missing. Write `y[i] .~ Normal.(a[i], 0.5)`.

## 0.3.169

- `brm_description` states the bounds that a `@plate` cell gives by position,
  as in `y[i] .~ censored.(Normal.(mu[i], s), lo[i], nothing)`, for `censored`
  and `truncated`. It printed the density without bounds and called the
  description complete. A bound given as `nothing`, in a cell or a formula, is
  no longer printed as a limit. A call whose bounds it cannot read is now a
  coverage gap.

## 0.3.168

- A printed model names the members of a record collection. For
  `endpoints[entry.id] ~ block(entry)` it prints `endpoints_result_pd2_base`
  where it printed a code, `endpoints_result_1_base`. Members that share their
  statements print together, `endpoints_result_alt_ast_base`, and a long list as
  `endpoints_result_alt_and_3_more_base`. `structure_of`, `priors_of` and
  descriptions use the same names. The generated program, its data and its
  draws keep theirs.
- New `brm_collections(model)` lists each group of members of a record
  collection, and for each name BRM generated for it the name that print shows.
- A printed component no longer contains the path and line of the file it was
  loaded from, and a `@plate` inside it is indented like any other loop. The
  declaration that a fitted state stores keeps its text, so states exported
  before still replay.
- `brm_description` rounds the numbers in its sentences and equations to four
  significant digits and keeps all digits before the decimal point; its
  Markdown says so. **Breaking** for a reader of the full numbers in that
  text: pass `digits=nothing`. The priors, components and notation records
  hold the numbers unrounded, as before.
- `brm_description_markdown` leaves out notation entries without a symbol,
  meaning, unit or axis, and the line `` Axis: `declared` ``. A part of a long
  equation is listed as a part of its quantity, no longer by its place in the
  model's code. `description.notation` still holds every quantity.
- `brm_description_markdown` and `brm_documentation_markdown` take
  `heading_level`, the level of their first heading.

## 0.3.167

- A model holds its own copy of the data columns it reads. `builder(data)` and
  `@brm data begin … end` copy each column once, and `reprocess` copies the
  columns it reads from the new data, on `RKBRMI` and `SBBRMI`. A column changed
  in place afterwards (`df.x ./= 10`) no longer reaches the model, its queries,
  its Stan data, its replays, the targets of `brm_smc_update` or a plan rebuilt
  with `generative_plan(plan, new_df)`. Before, a query prepared ahead of such a
  change read the new `x` beside the old `y`, a likelihood of no data set there
  ever was, and `brm_smc_fit` refused to continue a fit after one. To use
  changed data, build the model again. A model's columns are no longer the
  caller's arrays (`===`), and a view becomes an array. A model built on views,
  such as a `SubDataFrame`, therefore has another checkpoint identity: continue
  its saved SVI and SMC checkpoints with the version that wrote them. Ordinary
  columns and ranges keep theirs.

## 0.3.166

- **Results change:** draws of the group means that a Stan program recovers for
  a sum-to-zero block (`brm_s2z_recover_rng`) came from the wrong law when the
  block's columns stand in another order than the population's. Example: with
  `1 + x + (0 + x | a | g) + (1 | b | g)` at one fixed point, the two means were
  drawn around -0.02 and 0.22 instead of -0.75 and 0.01. With a standardized
  population predictor beside a raw random slope the program stopped instead
  ("Covariance matrix is not symmetric"). The Julia recovery was right, and so
  were the sampled parameters. Recover the means of such a Stan fit again.
- **Breaking:** `adaptive_centering_cells` has new names in its rows: a spatial
  × periodic HSGP cell has `spectrum = :space_periodic` instead of `:periodic`,
  with the spatial `omega2` and both length scales, and a level hyperparameter
  whose predictor has covariates has `kind = :log_linear_predictor` instead of
  `:log_predictor`, with the new field `slopes`. The rows left these parts out,
  so a map rebuilt from them was wrong. A reader of the rows must learn the two
  names or call `adaptive_centering_log_scale` (below). BRM's own wrapper was
  right.
- New: `adaptive_centering_scale_table(scales)` and
  `adaptive_centering_log_scale(x, table, p)` give an HSGP cell's floored log
  scale from its row, the number the wrapper maps the cell with. `jax_source`
  and `cpp_source` translate them, so a consumer needs no copy of the spectra.
- **Breaking:** the default `fixed=` of `brm_fixed_hyper_problem` holds more
  coordinates. `brm_hyperparameters` also returns the scales, length scales and
  persistences of `s`, `t2`, `gp`, `dar`, `ar`, multi-membership and `R2D2`
  blocks, `Horseshoe` and `LKJCovarianceFactor`. They were left out and sampled,
  without a message: for `mu ~ 1 + s(x) + gp(w) + ar(t)` it returned `sigma`
  alone, and now returns the smoothing scale, both `gp` parameters and the
  persistence too. Name the coordinates in `fixed=` to keep the old set. A
  coordinate BRM cannot describe is now an `ArgumentError`.
- `adaptive_centering_problem(...; s2z_rule = :fisher)` works with a computed
  Gaussian scale (`Normal.(mu, exp.(lsig))`). The lookup failed at every draw
  and the weights stayed at their start. A name without a value in the compiled
  model is refused before sampling.
- A stratified block inside a coarser grouping, `(1 | gr(unit, by=b)) + (1 | band)`,
  is centred on 0 on `RKBRMI` too, as on `SBBRMI`. `RKBRMI` took the population
  coefficient. The posterior is the same; the sampling coordinates change.
- Adaptive centering no longer refuses these models:
  - a block with one bounded and one unbounded scale (`SBBRMI`);
  - an `rw` walk with a fixed or computed scale (`SBBRMI`), which keeps its
    emitted frame, as on `RKBRMI`;
  - a `cdar` walk with a fixed persistence, whose cells read the value;
  - a `cdar` walk with a computed scale or persistence, which keeps its emitted
    frame;
  - a `car` field with a fixed or computed scale or mixing share, which keeps
    its emitted frame;
  - `centeredness = :midpoint` in a sum-to-zero model without any other cell.

## 0.3.165

- New opt-in precompile workload for `RKBRMI`. An environment that sets
  `precompile_workload = true` for BayesianRegressionModels builds one small
  model while the package's ReactiveKernels extension is precompiled, so that
  a fresh process compiles less of the code that plans and lowers a model. On
  one CPU a large model built in about 180 instead of 275 CPU seconds, and the
  extension's image took nearly five minutes longer. It is off by default: that
  image is built again after every change to the package or a dependency, so
  the workload pays from the fourth process per build, where packages are
  pinned. To switch it on, list the package under `[deps]` or `[extras]` and
  put this into `LocalPreferences.toml` beside the environment's
  `Project.toml`:

  ```toml
  [BayesianRegressionModels]
  precompile_workload = true
  ```

- Code of `RKBRMI` that a package image holds, from this workload or from a
  package's own, stays valid when LLVM.jl and JSON.jl load. Loading them used
  to drop the largest compiled function. ReactiveKernels had a cause of its own
  up to 0.2.235, so this needs ReactiveKernels 0.2.236 or later. The large
  model above did not build faster for it, because that function is dropped
  again later, while the model is built.

- The package depends directly on PrecompileTools and Preferences. An
  environment with a stored manifest that develops this package by path needs
  one `Pkg.resolve()` before it loads this version.

## 0.3.164

- `brm_description(rk::RKBRMI)` describes a model whose formula uses `nothing`,
  `Inf` or `length_scale_floor`, for example the open bound in
  `censored.(Normal.(mu, 1.0), lo, nothing)` or the prior
  `truncated(Normal(0, 1), 0, Inf)`. It raised `unsupported RK declaration
  nothing`, because it took the name for something the model declares.

## 0.3.163

- **Breaking:** `factor(x; ref=k)` on integer codes takes the level whose value
  is `k` as the reference, whatever codes the column holds. It swapped `k` with
  code 1, which is the reference only when the codes start at 1. On codes 0
  and 1, `factor(sex; ref=1)` compared with 0; it now compares with 1, so the
  coefficient changes its sign and the intercept is the mean of the other
  group. A `k` that no fitted row has is refused; on codes 1, 2 and 4,
  `ref=3` silently compared with 2. Models whose codes start at 1 and contain
  `k`, and `factor(x)` without `ref`, are unchanged. If a fit relied on the old
  reference, name that level: `ref=0` in the first example. On `RKBRMI`, `k`
  is looked up among the fitted levels, so new rows without that level replay.
- **Breaking:** `generative_plan(plan, new_df)` keeps the fitted preprocessing:
  factor levels, scaling, and the domains and projections of a basis. Only the
  grouping levels come from `new_df`. It refitted all of them on the new rows,
  so draws moved with `transport_draws` met another design. With `zscale(x)`
  fitted on 0, 10 and 20, the new rows 20 and 30 read `x = 20` as -0.71
  instead of 1. A factor level the fit has never seen is refused. For a new fit
  on other data use `generative_plan(builder, new_df; mod=@__MODULE__)`.
- **Breaking:** `x & g` with a categorical `g` gives one slope per level when
  the formula does not contain `x`, on both backends and as in R. `SBBRMI` gave
  K-1 slopes, which left the first level without one: with levels a, b and c,
  `mu ~ 1 + x & g` had slopes for b and c, and the rows of a got none. It now
  has three. `RKBRMI` had three already. A prior stated for `x & g` applies to
  all of them. In `x & g + x & h` only the first product has a slope per level.
  Formulas that contain `x` are unchanged on `SBBRMI`, and `RKBRMI` now accepts
  `x + x & g` as well.
- **Breaking:** `ar(t)` refuses unsorted or repeated times, as `dar(t)` does.
  The path has one step per row, so on times 1, 3, 2 the value at time 2
  followed that of time 3. Sort the rows by `t`. For several series use
  `cdar(t; by=series)`, and for rows that share a time `rw(t)`. To keep the old
  meaning, one step per row in the order of the rows, use a row number.
- **Breaking:** On `RKBRMI`, `reprocess` refuses new data in which an `mi(x)`
  covariate is missing in other rows than in the fit, as `SBBRMI` does. The
  fit's draws hold one value per missing row, and with as many missing entries
  in other rows each value went to another row. Predict on such data with
  `reprocess(rk, new_data; resample_covariates=[:x], keep_observed=true)`. The
  same holds for `RKBRMI(brmi, state)` and `rk_design_binder`. A fitted state
  stored by an earlier version does not record the rows and warns.
- With `resample_groups`, `RKBRMI(brmi, state)` still accepts an `mi(x)`
  covariate that is missing in other rows than in the fit. It is a model of its
  own rows, and draws of the fit do not apply to it. `brm_svi_fit` goes on to a
  window of new units this way. `brm_smc_update` also takes data in which the
  missing entries have moved to other rows, because it weighs the draws by the
  density of the new data. The update of a Laplace fit starts from `reprocess`
  and refuses them.
- `RKBRMI` refuses a `CategoricalVector` inside `&` and asks for its integer
  codes. It stopped with an internal error that did not name the cause.
- `transport_draws` gives each predictor its own random effects when two of
  them have a plain `(1 | g)` on the same grouping. Both got those of one
  predictor.
- On `SBBRMI`, `reprocess` refuses other times for `ar(t)` and `dar(t)` than
  the fitted ones or a leading part of them. It gave the new rows the fitted
  path by their position, whatever their times were. `RKBRMI` refused already.
- A space by period `hsgp(x, y, time; period=P, domain=…)` refuses locations
  outside its domain, when the model is built and on replay, on both backends.
  It evaluated the basis there without a message.
- On `RKBRMI`, a replayed space by period `hsgp` with
  `orthogonal_to=:intercept` keeps the centring of the fitted locations. It
  centred again over the new ones, so a prediction depended on which locations
  were asked for together.
- On `RKBRMI`, `hsgp(x; domain=…, extrapolate=:clamp)` holds the curve at the
  edge of the fitted data range, as it does without `domain=` and as `SBBRMI`
  does. The option had no effect.
- A fitted state (`brm_fitted_state`) stored by an earlier version for a model
  with one of these last two terms lacks the values they now keep, and is
  refused with a message. Export it again from the fit.

## 0.3.162

- A `BRMNLMEModel` can be fitted with `WarmupHMCNUTS(threads = true)` while it
  integrates covariance families itself (`saem(...; integrated)`). Concurrent
  `laplace_conditionals_and_gradients`, `laplace_conditional_moments` and
  `laplace_conditionals_and_population_gradient` calls wrote to one shared
  Laplace problem. On several threads such a fit stopped with
  `ContractValidationError: [query] cell pullbacks cannot be nested`, and a call
  could also return a gradient taken at another subject's mode without an error.
  Each overlapping call now takes its own problem, at most one per Julia thread,
  and a seeded fit is the same bit for bit at any thread count. Calls that never
  overlap still use one problem. Repeat such a fit if it did finish on several
  threads with an earlier version. `threads = false` is still the faster choice
  here: every call searches the modes of all subjects.

## 0.3.161

- `brm_description` states an `hsgp` term as the model computes it, on both
  backends. For each axis it gives the centre and the fitted half-width of the
  domain and the number of basis functions, and with `cov_by` the covariance
  of the kernel the data value selects. The options `periodic`, `multiply`, `anchor`,
  `rows`, `at` and `extrapolate=:clamp` now appear in the definition. Before,
  the text named the approximation without its range or size and printed a
  field with such an option like one without it.
- The predictor equation of a description contains a `gmrf(...)` term, without
  a coefficient. The term was missing, or had a coefficient the model does not
  have.
- An interaction with `factor(g; ref="b")` names the level its coefficient
  belongs to. It named the level at that position before the reference moved.
- `predictors(brmi, lp)` classifies every data column. A column of text, a
  categorical vector and an integer or Boolean column are categorical, a real
  column is continuous, and a column with missing values counts as the type of
  its other values. One such column made the call return nothing for the whole
  formula.
- `predictors` reports an intercept only where the formula has one: `0 + x` and
  `(0 + x | g)` have none.
- `outcomes(brmi)` adds `expr` to each `:linear_predictor` argument: the whole
  argument as written. In `Poisson.(exp.(eta + log.(exposure)))` the existing
  `link_fn` and `link_lp` do not contain the exposure.
- `brm_predictionsplot`, `brm_slopesplot` and `brm_comparisonsplot` draw one
  curve and ribbon for each combination of the other grid columns that vary,
  with a legend. They drew a single ribbon through all rows at the same x.
- Help texts that a comment or blank line separated from their function are
  attached again, and the help of `s(x)` says that both backends implement it.
- The web app's predictive panels show outcomes simulated by the model next to
  the observed ones, so ordinal, Bernoulli, zero-inflated and offset models have
  a real check. They showed draws of the linear predictor. For outcomes that
  name a category the panel compares shares of rows. A panel for a second
  parameter, such as `sigma`, evaluates the whole argument. Each element of a
  matrix parameter has its own row in the draw tables, and the example list
  sorts by the tier number. The points of the Pathfinder fit lie around the
  centre of the fit; they lay around one random draw from it. The web app needs
  WarmupHMC 0.3.59 or newer.
- `brm_formula_violation(source; calls)` checks a model that somebody typed
  before it is built, and `brm_formula_calls()` gives the names such a model may
  call. The web app had both to itself, and its list refused 50 functions BRM
  exports for formulas, such as `rw`, `car`, `gmrf`, `r2d2` and `restricted`. An
  application adds its own functions with `calls`, and a `BRMFormulaViolation`
  carries a `kind` for the application's own wording. `constant`, `ode_rk45`,
  `ode_bdf` and `kernel` stay refused: they do more than calculate from their
  arguments.
- Posterior and effect plots name the interval they draw on the axis, for
  example `Response (95/80/50% HDI)`, and in the tooltip.
- `docs/examples/model_comparison.jl` smooths the importance weights of each
  observation over the draws. It smoothed over the observations, so its scores
  were wrong. The three leave-one-out examples share one function, and
  `alternative_samplers.jl` and `kulprit.jl` run again.
- The plotting extension needs AlgebraOfVega 0.2.207 or newer (before, 0.2.108).
  An environment that plots BRM results raises its own `[compat]` entry.

## 0.3.160

- Removed: the exports `_sb_mi_normal`, `_sb_s`, `_sb_t2`, `brm_ranef_sd` and
  `brm_ranef_sd_lpdf`. None of them had a definition, so any use was already an
  error.

## 0.3.159

- New: `brm_backend_agreement(transport, rk_problem, stan_model, points)` reports
  whether an `RKBRMI` and an `SBBRMI` of the same model give the same log density
  and gradient. It moves Stan's values into RK's coordinates, so it also covers
  centered blocks, standardized completions and separated `car` fields. The
  report has `agree`, the largest errors and a `detail` text; a disagreement
  does not throw. A point where only one backend is finite is a disagreement, and
  so is a call without any comparable point. RK must also answer as before after
  an evaluation at a far point. The tolerances are keywords.
- `brm_rk_point_to_stan` and `brm_stan_point_to_rk` also take a matrix of draws
  (coordinates × draws) and move it column by column.
- Fixed: on Stan, probit `Ordinal` responses with a cumulative or stopping-ratio
  structure have an accurate gradient. Stan's own `normal_lcdf` gives the log
  probability to rounding, but its gradient was off by up to about 2e-5
  (relative) between 1 and 40 standard deviations. `SBBRMI` now emits
  StanBlocks' `normal_lcdf_stable` and `normal_lccdf_stable`.

## 0.3.158

- `term_draws` on a Stan descriptor finds a predictor's coefficients when the
  model computes its columns. With `diet = f(code)` in the model,
  `mu ~ 0 + mo(diet) + x` left `mu` without any coefficient label, so every
  coefficient was refused with "population coefficient labels are ()". The
  labels now come from the emitted design.
- `term_draws` also takes a string factor or a numeric matrix by its column
  name and removes the whole term, as `brm_population_effect_coordinates`
  addresses it. Before, it knew only the single columns, such as `site_lvl_2`.

## 0.3.157

- A runtime that implements `brm_svi_device_runner` reads and writes a run's
  state by public names instead of BRM's internal types and fields. The new
  functions are not exported; call them with the module name.
  - `brm_svi_state(run; groups, whiten)` returns the state as named tuples of
    new arrays, one entry per group of equally shaped units, and
    `brm_svi_set_state!(run, state; groups)` writes it back into the arrays of
    the run.
  - `brm_svi_unit_factor(q, i)` returns one unit's factor, dense or structured,
    for a run, a streaming prior or a view of some units.
  - `brm_svi_record_iterate!(history, record)` adds a record to an iterate
    history.
- The problem given to the runner has the new fields `unit_curvature`,
  `unit_reoptimize`, `coupling` (its rows, columns and step) and `adam` (its two
  decay rates). `problem.centering` is a named tuple with the fields it had and
  the two bounds of the HSGP scale rule, `log_scale_floor` and
  `log_scale_exact`.
- `BRMBoundRecord` is the type of the records among a model's bound data, such
  as a `gmrf` term's fitted support. The order of their fields is part of the
  interface from now on, because generated code reads them by position.

## 0.3.156

- RKBRMI scores a `Bernoulli` or `Binomial` whose probability has a cloglog
  link (`cloglog(p) ~ ...`) from the linear predictor, as it already did for
  logit. It used the rounded probability: with a predictor of 3.7 or more, an
  observed 0 had log density `-Inf` instead of `-exp(3.7) = -40.4`, and digits
  were lost from about 3.5. Densities elsewhere agree up to rounding. The
  emitted programs are unchanged, so saved fits and checkpoints still load.
  A probability read through an index first (`q = p[rows]`) is still scored
  from its rounded value, and so is any probability under a probit link, for
  which ReactiveKernels has no density in the predictor.
  **Breaking:** C++ export of these cloglog models now raises
  `CppEmissionError` (`global numerical value _LOG_HALF_EPS`), because the
  exporter of ReactiveKernels does not accept a constant its own cloglog
  density reads. It used to write a program with the wrong `-Inf`. JAX export
  works.

## 0.3.155

- `brm_description(rk::RKBRMI)` describes the structured terms `car`, `s`,
  `t2`, `gp`, `hsgp`, `dar`, `rw`, `cdar` and `mo1`, with the priors of all
  their parameters, stated or default. It gives the text, equations and prior
  ids of the Stan reference, for example `(:parameter, :car_mu_area, :sigma)`.
  Before, any such term raised `unsupported RK term`. The error remains for
  terms whose parameters it cannot list yet: `mo`, `me`, `ar`, `gmrf`, a
  sum-to-zero `rw`, and an `hsgp` with `by=`, partial centering, a
  hyper-predictor or a space × period field (`periodic=`; `cov=:periodic` is
  described).
- The predictor equation of an `RKBRMI` description writes each level of a
  factor once. It wrote every level twice, so the equation was wrong for any
  model with a factor.
- The prior table of a description names an improper flat prior `Flat`, on both
  backends. It printed the name of an internal type.

## 0.3.154

- Building and replaying an `s(x)` term now costs time and memory in the number
  of distinct values of `x`, not in the number of rows. The fit decomposed a
  rows-by-rows matrix, once or more per build and per `reprocess`: minutes for
  a column of 3,082 rows with 132 distinct values, which now takes
  milliseconds. The basis is the same, with the same signs, up to rounding, and
  bit for bit when no value repeats. A column whose values are mostly distinct
  costs what it did. The fitted basis (`brm_tps_fit`) holds one knot per
  distinct value instead of one per row.

## 0.3.153

- The adaptive-centring cells `rk_centering_cells` gives an HSGP term no longer
  allocate their log scale on every chart evaluation. The program computed it
  with a function of the whole vector of spectral scales, whose result and
  intermediate vectors ReactiveKernels cannot reuse. It now broadcasts
  `brm_centering_log_scale` over them, which writes into a reused buffer in the
  value and in the gradient, for ungrouped, grouped and record-member terms.
  Values are unchanged. The helper takes one scale instead of a vector:
  `brm_centering_log_scale.(scales)`.

## 0.3.152

- BRM's own test, example, plot and web environments take SciMLBase from the
  registry (3.60 or later) instead of our fork at 3.59.1, and use WarmupHMC
  0.3.54. The version bounds BRM sets for your environment are unchanged. If
  your environment pins `nsiccha/SciMLBase.jl`, drop that pin when you move to
  WarmupHMC 0.3.53 or later, which excludes the fork's version.

## 0.3.151

- BRM accepts ReparametrizableDistributions 0.4 as well as 0.3.2 and later 0.3
  versions. 0.4 removes `lkj_cholesky!`, `simplex!` and `advance!!`, which BRM
  does not call. An environment that also contains WarmupHMC needs WarmupHMC
  0.3.51 to select 0.4, because earlier versions admit only 0.3. BRM's own
  sources now name ReparametrizableDistributions 0.4.0 and WarmupHMC 0.3.51.

## 0.3.150

- `brm_svi_fit` no longer reads rounding error as drift. A parameter that had
  settled exactly and only changed in its last digits could fail the iterate
  check (`stationarity=true`, the default), so the fit ran to `max_iterations`
  and reported `converged = false`. Such a parameter now counts as settled, and
  the fit can stop earlier. Fits whose parameters move by more than rounding
  error are unchanged.

## 0.3.149

- `rk_centering_cells(rk; population=true)` also gives chart cells to the
  population coefficients whose prior scale is a parameter, such as R2D2 and
  Horseshoe slopes. A random effect whose prior location reads one of them
  receives that location as a centre feature, listed in
  `c.design[key].location_features`. This option needs PreWarmupHMC 0.1.58 or
  later. The default cells are unchanged and leave these coefficients out.
- The docstring of `rk_centering_cells` names the `adaptive_centering_cells`
  call whose ids `c.design[key].rows` holds.

## 0.3.148

- `brm_smc_update` compiles the SMC bridge and its NUTS moves once per process.
  Before, they compiled again for every pair of density types, so an update
  whose data gave a new density paid for the sampler too, and so did the next
  one. A new density still compiles itself and its gradient. Results are
  unchanged. Requires ReactiveKernelsPPL 0.2.130 at `c92b375f` or later.
- With `[ReactiveKernels] branch_arms = "all"`, a model whose outcome tables
  grow keeps one density type and one gradient type: a frozen `reprocess`, and
  so each `brm_smc_update`, compiles neither again when a table goes from no
  rows to one and on to several, or when its rows reach other ordinal
  categories or ranges. Before, a table of exactly one row, a table's first
  row, a newly reached category, and a `coarsened` ordinal row whose range
  starts at the lowest category each gave another type. Requires
  ReactiveKernels 0.2.235. The setting stays opt-in.

## 0.3.147

- `RKBRMI` computes a formula term from a column the model also observes,
  with the law above the formula as well as below it. With
  `raw .~ LogNormal.(0, 1)` above `mu ~ 1 + standardize(raw)` it failed with
  "`standardize()` needs a raw data column or data expression"; `center`,
  `zscale`, `log(raw)`, `raw * z`, `raw & z`, `factor(raw)`, `standardize(raw)[g]`
  and a grouping by `raw` were refused too, also on a component's argument.
  Each is now the term a column without a law gives, with the same fitted
  anchors as `SBBRMI`.
- **Changed fit:** on `RKBRMI` an integer response read bare is a factor in
  either order, as any integer column is. With `n .~ Poisson.(2.0)` above
  `mu ~ 1 + n` the model got one slope on the count, without a warning; with the
  law below it already got the K−1 contrasts. Write `mu ~ 1 + protect(1.0 * n)`
  for the slope. A fitted state saved from the slope model does not fit the
  factor model.

## 0.3.146

- The kernels a GPU runtime gets for `brm_svi_fit(...; device=:gpu)` now carry
  BRM's own slopes where automatic differentiation gives other numbers.
  - A derivative through `centering_control(x)` is `c * (1 - c)` in its value
    `c`. It is exactly zero at a logit of ±Inf, which fixes a cell.
  - New `carried_density(point, coupled, prior)`: the log density of a returning
    unit's carried prior, whose reverse-mode slopes in the unit's point and in
    the coupled globals are the gradients the CPU fit adds. `carried_term`
    returns the density with both slopes. The provider contract is in the
    docstring of `brm_svi_device_runner`.

## 0.3.145

- RKBRMI accepts a cumulative sum, cumulative product or joined slices of
  an imputed covariate as a predictor. For example, after `mi(lx) .~ ...`,
  write `x = cumsum(lx)` or `x = vcat(lx[1:3], w[4:6])`, then
  `mu ~ 1 + x` or `mu ~ 1 + standardize(x)`. The fixed constants for
  `center`, `zscale` and `standardize` use the known outputs of the
  assignment with training gaps still in place. Each draw uses the full
  result with the imputed values. For a custom function, declare the
  predictor rows with an index, as in `a = f(lx)` followed by `x = a[pos]`.

## 0.3.144

- SBBRMI again accepts a prior bound that calls a function written as a
  StanBlocks `@deffun`, such as
  `restricted(Uniform(0.0, 1.0); lower=(adult_floor(n) - 0.8) / 0.2)`. In 0.3.142
  and 0.3.143, building such a model stopped with a `MethodError`.

## 0.3.143

- RKBRMI now fits a `MixtureModel` whose components share one of five more
  families (`LogNormal`, `Exponential`, `Weibull`, `Cauchy` or `TDist`).
  Component parameters can be shared across rows or vary by row.
- RKBRMI accepts `censored`, `truncated`, `interval_censored` and
  `weighted(..., fweights(n))` around these mixtures and around `Gamma` or
  `Beta` mixtures written in terms of their means.

## 0.3.142

- RKBRMI fits a formula term computed from a completed `mi(...)` covariate, as
  SBBRMI does. With `mi(lx) .~ …` and `x = exp.(lx)`, the terms
  `standardize(x)`, `standardize(log(lx + 2))` and `exp(lx)` stopped with "needs
  a raw data column or data expression" or "is not a raw data column". Only a
  transform of the `mi()` column itself was accepted.
  - The mean and SD of `center`, `zscale` and `standardize` are fitted to the
    rows where every completed covariate the term reads is observed, never to an
    imputed value. The transform then applies to the completed column. A frozen
    `reprocess` and a data-free replay keep the fitted values, and
    `freeze_constants=false` refits them.
  - The same terms work as random slopes (`(1 + standardize(x) | g)`), in `&`
    interactions (`lx & z`, `center(x) & z`), read by an index
    (`standardize(lx)[r]`) and in `offset(standardize(x))`.
  - An assignment may call any function on data alone: `x = lx .* dot(w, w)`,
    `x = (M * w) .* lx`, `x = lx .+ cumsum(w)`, `x = M[:, 1] .* lx`,
    `s = f(w; by=2)` with `x = lx .+ s`. The plain term `mu ~ 1 + x` was refused
    with `x = lx .* dot(w, w)` too.
  - A transform without fixed anchors is refused with the reason: one that reads
    a sampled value (`x = b .* lx`), a call on a whole completed covariate
    (`x = M * lx`) or another transform of one.
- `mu ~ 1 + lx + z & g`, a completed covariate beside a categorical interaction,
  no longer stops RKBRMI with an internal error.
- `brm_transform_constants` reads the fit of a transform of a completed
  covariate from a data-free RKBRMI replay, and of a data-only assignment that
  calls a function on a whole column (`c = z ./ maximum(z)`).

## 0.3.141

- A model with several outcome tables keeps the fit's graph when only the
  tables' row counts change, the first rows of empty tables included:
  `reprocess` on an `RKBRMI`, `brm_smc_update` and a replay from
  `brm_fitted_state` return `replay.model === rk.model`. Since 0.3.132 a
  change between equal and unequal row counts built a second graph. Requires
  ReactiveKernelsPPL 0.2.127, which generates one program for all row counts.

## 0.3.140

- For a predictor such as `logit(w) ~ 1 + z`, RKBRMI now uses the built-in
  ReactiveKernelsPPL `logistic` in the bound program, just as in the printed
  `w = logistic.(logit_w)`. This also applies when `w` supplies mixture weights.
  Explicit calls still use the caller's function. If a data column or model
  value occupies `logistic`, the link keeps a separate name. Fitted states
  saved with the old inverse-link binding replay with the built-in link.

## 0.3.139

- A `coarsened` response can be left out of the data for prior draws. Write
  `lo .~ coarsened.(Ordinal.(structure, link, eta, Ref(thresholds)), hi)` and
  omit `lo`. The statement is then an omitted response, as its base `Ordinal`
  is: it draws single categories from the uncoarsened `Ordinal` and is
  conditioned on neither endpoint, so `hi` is not read and may be omitted too.
  The prior draws are the same whatever `hi` holds. In a `@plate` cell the
  response may be omitted, but `hi` must still be bound. Before, both backends
  read the statement as a formula predictor. RKBRMI stopped with "… which is
  not a raw data column; slice 1 data expressions take raw data columns only"
  and SBBRMI with "unsupported predictor-term function `coarsened`".
- RKBRMI needs ReactiveKernelsPPL 0.2.123 or later for these draws, which
  BRM's compat floor (0.2.124) already requires. 0.2.123 draws an omitted
  explicit-threshold `Ordinal`, coarsened or not. With RKPPL 0.2.122 or
  earlier, RKBRMI refused such a model with "generated quantity `lo` … reads
  `Cumulative` and `LogitLink`".
- With the response bound, each row still adds the log of the base law's mass
  over `lo[i]:hi[i]`.

## 0.3.138

- RKBRMI fits a `MixtureModel` whose components share the `Gamma` or `Beta`
  family and state their own shape and scale, such as
  `v .~ MixtureModel([Gamma(1.0, s), Gamma(1.0, 0.25)], w)`, a scale per row
  in `MixtureModel.(vcat.(Gamma.(2.0, scale), Gamma.(2.0, 0.25)), Ref(w))`, or
  `MixtureModel([Beta(a, 2.0), Beta(5.0, 1.0)], w)`. Before, RKBRMI read these
  components only as `Gamma(alpha, mu / alpha)` and
  `Beta(mu * kappa, (1 - mu) * kappa)`, and refused any other spelling.
  Mixtures written in those mean spellings are unchanged. This needs
  ReactiveKernelsPPL 0.2.122.
- On RKBRMI, `censored`, `truncated`, `interval_censored` and
  `weighted(…, fweights(n))` also work around these mixtures, with fixed or
  simplex component weights. Around the mean spellings they are still refused.

## 0.3.137

- A graph built from one data set evaluates another data set of the same
  `@brm` body again: `prepare_sampler(retained.model,
  rk_translate_artifact(artifact), u; backend)`. Since 0.3.107 this failed for
  a model whose program calls a kernel, with "this binding generates a
  different program than the one this graph was built from", because every
  translation built its own copy of that kernel. Translations of one source
  with identical bindings now share their kernels and helpers. For the same
  reason, `reprocess` on `RKBRMI(brmi, artifact.plan, built)` keeps `built`
  for such a model and no longer builds the graph again.

## 0.3.136

- `RKBRMI` accepts `-Inf` as an `interval_censored` response: the row is open
  below and contributes `P(Y <= upper)`. One response can mix rows open below,
  closed intervals and rows open above (`Inf` upper end), as SBBRMI does.
  `Inf` and `NaN` responses stay refused, as do `-Inf` responses without
  interval evidence. Requires ReactiveKernelsPPL 0.2.124.

## 0.3.135

- **Breaking:** SBBRMI fits `standardize(x)`, `zscale(x)` and `center(x)` of an
  assignment that reads a completed `mi(...)` covariate to the values that
  assignment computes in the model. It read each whole-array call in the
  assignment entry by entry, and fitted a wrong mean and SD without a message.
  Below, `lx` is the completed covariate, and `M` and `w` are data. Refit a
  model with one of these forms.
  - `x = (M * w) .* lx`, `x = lx .* dot(w, w)` and `x = lx .* (w' * w)` now get
    the mean and SD of `x` over the rows where `lx` is observed.
  - `x = M * lx`, `x = M^2 * lx` and `x = M \ lx` are refused when `lx` has a
    missing entry, as `x = lx .- sum(lx)` always was. Every row of `x` reads that
    entry, so there is no observed value to fit to. Transform the covariate
    itself (`standardize(lx)`), or use `x` in the formula as it is.
  - `x = cumsum(lx)`, `x = vcat(lx[1:3], w[4:6])` and `x = M[:, 1] .* lx` stopped
    with a `MethodError` and now fit to the values that read observed entries
    alone.
  - The refusal names the transformed value and says how many of its values read
    observed entries alone.

## 0.3.134

- **Breaking:** on SBBRMI, two or more `effect(mu, x) ~ Horseshoe(...)`
  coefficients of one predictor now share one global scale `tau`, as on RKBRMI.
  Before, each had its own, so the two backends fitted different priors. The
  posterior of such a model changes, and its Stan parameters
  `pop_mu_hs_<j>_<x>_tau` become one `pop_mu_hs_tau`: refit it. Different
  `global_scale`s multiply a shared scale of one. To keep a separate global
  scale per coefficient, declare each one as a parameter (`b ~ Horseshoe()`)
  and use it in an assignment. A predictor with one such coefficient, and a
  scalar `b ~ Horseshoe()`, are unchanged.
- `brm_coordinate_transport` pairs a predictor's `effect(mu, x) ~
  Horseshoe(...)` coefficients at model scope, which 0.3.130 refused.
- `reprocess(sb, new; freeze_constants = false)` computes a declared length
  again from the new data: `loc[1:n_groups] .~ Normal.(0.0, 1.0)`, a declared
  matrix, and either one in a component the model calls. Before, an SBBRMI kept
  the fitted length, so rows of a new group read past the end of the vector. A
  frozen replay still keeps it, and so does a refit whose data omit the field.

## 0.3.133

- `rk_centering_cells(rk; cross_terms=true)` supplies the contribution of
  earlier columns to each correlated random effect as a centre feature.
  Inspect `c.design[key].cross_terms` for the feature names. This option
  needs PreWarmupHMC 0.1.58 or later. The default cells are unchanged.

## 0.3.132

- `reprocess` on an `RKBRMI`, `brm_smc_update` and a replay from
  `brm_fitted_state` now work when a model's outcome tables go from equal to
  unequal row counts, or back. An example is a model with several outcome
  tables fitted while all of them are empty, whose first update fills one.
  Before, `reprocess` returned a backend, but its first density failed with
  "this binding generates a different program than the one this graph was built
  from".
  - Such a replay now builds a graph of its own (`replay.model !== rk.model`).
    Its coordinates are the fit's, in the same order, so the fit's draws still
    apply. A replay that generates the fit's program still shares the fit's
    graph.
  - To tell the two apart, `reprocess` generates the replay's program once.

## 0.3.131

- SBBRMI compiles a component that declares a vector or a matrix
  (`loc[1:m] .~ Normal.(0.0, 1.0)`) when a `@plate` cell calls it, as RKBRMI
  already did. The size can come from a literal argument (`z ~ effects(3)`), a
  scalar field of the data (`z ~ effects(n_groups)`) or a `constant(...)`.
  Every cell draws its own vectors, and `brm_coordinate_transport` pairs them
  with RKBRMI's. Before, a size from data stopped with "needs a nonnegative
  integer length" and a literal one with StanBlocks' "inferred cell size
  references local".
- A component call's argument written as an expression over literals and data
  sizes the component's vectors, matrices and Dirichlets, on both backends, in a
  plate cell and outside one: `z ~ effects(n_groups - 1)`. Before, both stopped
  with "needs a nonnegative integer length". A model value is still refused as
  a length.
- The data such a component needs, for example a declared length, is now a
  data field of the whole Stan program named
  `<plate>_<call>_component_<name>`, as for a component called outside a
  plate. A frozen `reprocess` keeps its fitted value, and one with
  `freeze_constants = false` computes it again from the scalar data the new
  frame gives.

## 0.3.130

- `brm_coordinate_transport` now stops with a `BRMCoordinateTransportError`
  (`reason == :unsupported_coverage`) when a predictor has a Horseshoe prior on
  one coefficient, `effect(mu, x) ~ Horseshoe(...)`, beside ordinary ones.
  Before, it stopped with a plain error about "coefficient carriers". Its
  message for unpaired coordinates now says that a scalar `x ~ Horseshoe(...)`
  is paired and that the `effect(...)` form is not.

## 0.3.129

- On RKBRMI, a cell latent written in StanBlocks' language is now refused with
  the Julia declaration that gives the same latent and priors. Before, both
  forms stopped with "needs a univariate Distributions family … got
  `std_normal`" (or the submodel's name). A cell body is Julia on RKBRMI.
  - `z ~ std_normal(; n = K)`, or another SLIC token sized by `n`, is refused
    with the declared cell vector: `z[1:K] .~ Normal.(0.0, 1.0)` for
    `std_normal`, `z[1:K] .~ Normal.(a, b)` for `normal(a, b; n = K)`, and the
    shape `z[1:K] .~ F.(…)` for any other token.
  - An `@slic` submodel called in the cell is refused with its Julia
    equivalent. That is a BRM component, `@brm function f(m) … end`, whose
    body declares its parameters (`loc[1:m] .~ Normal.(0.0, 1.0)`), called in
    the cell as `z ~ f(n_groups)`. RKBRMI gives each cell the component's own
    coordinates (`z.loc.<cell>.<k>`).

## 0.3.128

RKBRMI now builds five kinds of model it used to refuse. Each one's log density
and gradient equal SBBRMI's.

- A LogNormal scale or a Weibull shape can have its own log-link formula,
  `log(sigma) ~ ...` or `log(shape) ~ ...`. Before, RKBRMI stopped with
  "scale cannot be the linear predictor" or "shape cannot be the linear
  predictor". A formula with an identity link is still refused, because the
  scale could become negative.
- A Normal response can be weighted with `weighted(Normal(m, s), aweights(k))`,
  observed or not. Each row is read as `Normal(m, s / sqrt(k))`, as in SBBRMI.
  Before, RKBRMI stopped with "weights are analytic". `aweights` on any other
  family is still refused, as SBBRMI refuses it.
- A random slope can be written as `factor(x; ref=k)`. Its levels, their order
  and its coordinates follow SBBRMI's coding. Before, RKBRMI stopped with
  "`factor(...)` slopes are not in the draws regime".
- A parameter can have its own `Horseshoe(; local_scale, global_scale)` prior.
  It is sampled as `raw * lambda * tau`, with its own `tau`, as in SBBRMI.
  `brm_coordinate_transport` pairs these three coordinates with SBBRMI's. RK's
  half-Cauchy scales are normalized, so `logdensity_offset` gains `2 log(2)`
  for each such parameter. Before, RKBRMI stopped with "prior `Horseshoe` is
  out of slice 1".

## 0.3.127

- A frozen `reprocess` of an `RKBRMI` with a `cdar(step; by = g)` or `rw(t)`
  walk keeps the fitted grid and path. Each row reads the walk at its own step
  and group, so a design on the fitted calendar may change responses, repeat,
  reorder or omit cells. A `brm_smc_update` can reveal evidence in order this
  way. A fitted state records the grid (fits `(:walk_grid, <column>)`), so a
  data-free replay `RKBRMI(model, state)` also reads the stored walk. A step
  or level the fit lacked is refused, naming the column. Forecasting past
  the last fitted step and `resample_groups` over a walk's `by` column remain
  SBBRMI-only. An exact `gp`, `ar`/`dar` path, `me` term or structured field
  is still refused on a frozen RK replay.

## 0.3.126

- RKBRMI fits `weighted(law, fweights(n))` and `weighted(law, weights(w))`
  when `law` is an `Ordinal`, `OrderedLogistic` or `CategoricalLogit` whose
  location is a model value, including an `Ordinal` with the thresholds the
  model gives and one inside `coarsened`. Each row's log probability is
  multiplied by its weight, zero included, and the thresholds and levels are
  those of the unweighted law. These models previously stopped with
  "ordinal keywords () are not a prepared ordinal record".

## 0.3.125

- `tools/syntax_harvest.jl` builds models again. From 0.3.59 to 0.3.124 every
  model a harvested file built failed with `MethodError: no method matching
  _brm_julia_values(...)`, so the report stayed empty and every `@brm` block
  was named as not built. Harvest again with this version.

## 0.3.124

- SVI device runners receive the learned field map, padded owner visits,
  selected rows and saved sources for `field_states=:units`. Julia and RK
  share the map, the conditional density and their first derivatives.
  A streaming window can keep the fitted field geometry while the saved
  Gaussian replaces its prior. Check the installed runtime's support for
  field sweeps and streaming before using `device=:gpu`.

## 0.3.123

- For packed `field_states=:units` fits, SVI device runners can read each
  owner's conditional terms, compact parent and channel indices and masks
  from `problem.fields`. The native evaluator and the exported RK kernels
  share the reader draw and the value and gradient calculations. External
  conditionals contribute only to the owner's local gradient. A sampled
  channel factor uses the compact LKJ transform from ReactiveKernelsPPL
  0.2.118.

## 0.3.122

- SVI device providers can now use `global_mean_projection` and
  `global_mean_displacement` from `problem.kernels` to match Julia's
  low-rank mean update in settling and polishing. Each loading column
  has one extra pair of Adam moments to preserve on resume.

## 0.3.121

- `rk_centering_cells` now includes the innovations of a zero-start random
  walk whose standard deviation is assigned from shared model values, as in
  `sd(mu, rw(t)) = exp(a)`. The coupled cell reads the log of that scale at
  each draw. Its `design.rows` entries are `nothing` because the native
  wrapper has no controls for these innovations. A one-step walk adds no
  cell. A scale that reads a charted effect puts the innovations in `skipped`.

## 0.3.120

- SVI device runtimes can use the native Newton step and acceptance
  test for re-optimizing dense unit copies. A tie keeps the proposed
  step. Older checkpoints using in-place re-optimization resume on CPU.

## 0.3.119

- SVI device runtimes receive the previous window's Gaussian factors,
  geometry, centering controls and coupling in `problem.prior`. Shared
  kernels evaluate their log densities and gradients. Authored prior
  selections retain only the new units' events on streaming windows.

## 0.3.118

- `@observe` component clauses and their `observe(collection, s, trajectory)`
  call are removed. A model that defines either is refused, at the clause's
  or the call's line, with the explicit spelling that BRM 0.3.113's
  deprecation warning showed: pass the trajectory to the component as an
  ordinary argument and score the readings in the component's own subject
  plate.

## 0.3.117

- When a trial gives BRM's `NegativeBinomial2` graph a nonpositive or
  nonfinite mean or shape, the native RKBRMI sampler returns `-Inf` and
  a gradient of `NaN`s. It can evaluate the next point. Direct construction
  keeps its argument checks. Errors in model code still propagate.

## 0.3.116

- `adaptive_centering_frame` describes the sampler's starting map on RKBRMI
  and SBBRMI, including the default `cdar` level coordinates. It reports the
  pair cells, ordered chain states, fixed transformation and execution order.
  `adaptive_centering_cells` keeps its two-table result for pair maps.

## 0.3.115

- SVI device runtimes can use the native reader-site update, gradient and
  entropy kernels. The runner receives the sparse layout in `problem.sites`
  and synchronizes the per-reader state and accumulated totals in `run.sites`.
  GPU fitting with sites requires a runtime that implements these updates.

## 0.3.114

- `cpp_entry` exports RKBRMI's completions, `mi(x) .~ …` and
  `mi(x)::shares(total, rows) .~ …`, with or without a lower bound per row
  and in both completion modes. BRM now requires ReactiveKernelsPPL 0.2.112,
  whose C++ entries bind the functions a model captures. BRM's models have
  captured theirs since 0.3.107. A data entry returns a nonzero status for
  totals that do not fit their groups, which native binding refuses. Before,
  the data entries, and the sampler of a centered lower-bounded grouped
  completion, stopped with a `CppEmissionError`.
- In the RK program of a non-centered grouped completion, each part of the
  entries' index layout has a definition of its own, such as
  `brm_grouped_shares_entry_coords(ends, residuals)`, in place of
  `brm_grouped_shares_layout(ends, residuals, part)`. Its density is the same.

## 0.3.113

- `@observe` component clauses and their `observe(collection, s, trajectory)`
  call are deprecated. Defining either now warns once per source line; the
  models still fit as before. Pass the trajectory to the component as an
  ordinary argument and score the readings in the component's own subject
  plate, with `@plate for s in eachindex(entry.y)` and
  `entry.y[s] .~ Normal.(loc[s], scale)` or the actual law. Where the clause
  read `member`, use the component's own value. Choose a family with an
  ordinary `if` on the record. The guide's sensor example shows the
  rewritten form. A later release will remove the clause.
- `brm_term_coordinates(...; submodel=(collection, key))` now resolves a
  member whose program reads a value that only the parent's call binds, such
  as a trajectory passed as an argument. The member's carriers are read from
  the parent's program, because the member alone is not a complete model.

## 0.3.112

- Read power-scaling inputs, scientific descriptions, conditional predictions,
  contrasts, slopes and random effects directly from `RKBRMI`. Use
  `term_draws` and `parameter_draws` on named RK draws to evaluate a changed
  predictor without refitting. These readers require no StanBlocks installation.

## 0.3.111

- `rk_new_population_query` prepares one draw of fully redrawn Gaussian
  group effects from the fit's unconstrained vector. Use `entry_kernel`
  to compose the draw with another reader, or `cpp_entry` for C++ and
  WebAssembly. `rk_new_population_keys` gives the same keys as
  `rk_new_population_effects`. Counts and draw positions can change
  between calls to one compiled entry. This requires ReactiveKernels
  0.2.187 and ReactiveKernelsPPL 0.2.110 or later.

## 0.3.110

- On RKBRMI, random-effect cells now use their predictor's unbounded
  coefficients under joint R2D2 budgets, as on SBBRMI.
  For `1 + x + (1 + x | p | g)` the fully centred slope is the group's total
  slope. Other numeric columns and factor contrasts contribute their usual
  within-group projections. `adaptive_centering_cells`,
  `adaptive_centering_controls` and `rk_centering_cells` use these locations
  even with population adaptation off. The cell order is unchanged.
  **Breaking:** start a fresh run for affected models because earlier
  checkpoints use different centred coordinates.

## 0.3.109

- `brm_start(rk, inits; base=:prior_median)` now leaves coefficients that
  share a whole-predictor R2D2 budget at zero unless you initialize them.
  Intercepts and coefficients with individual Normal priors still start
  at their prior medians.

## 0.3.108

- `rk_centering_cells(rk)` now reports `coverage.total`, `coverage.in_cells`
  and `coverage.outside_cells` so you can size a chart fit before building
  the target. An empty `skipped` can still leave many coordinates outside
  the cells. **Breaking:** callers that require the exact five-field result
  should allow the new sixth field or select the fields they use by name.

## 0.3.107

- RKBRMI builds its model, submodels, kernels and helpers as values, with
  no generated module, global definition or `Core.eval`. A function compiled
  before the model exists can now build it, prepare a query, call the
  prepared kernel and differentiate it, all in one call. Before, that call
  failed in the newer world of the model's definitions, or BRM wrapped it in
  `Base.invokelatest`. BRM's own query, likelihood, pointwise, centering,
  Laplace, NLME and SVI readers now call their prepared kernels directly.
  Two models whose providers emit a helper of the same name with different
  captured values stay separate. Printed source, replay, fitted reopens and
  package images use the same emitted program as before.
- `rkppl_model(rk)` returns a model built from that program with
  `RKPPLModel(main; mod, bindings)`. Its submodels keep their documentation,
  as before. A statistical model of `rkppl_model(name)` is built on its first
  lookup.
- **Breaking:** an ordinary provider helper is built with
  `ReactiveKernels.compile_helper`. It is one named function with positional
  arguments, keywords and simple type annotations. Macros, varargs, `where`
  clauses and closures that assign captured variables are not supported in
  such a definition. Bind any other function as a separately named leaf.
- `rk_bound_data(rk)` now includes captured functions after the data, under
  internal names. Pass the whole record to `ReactiveKernels.prepare`.
  `brm_descriptor(rk).inputs` lists only the data. Checkpoints still identify
  functions by their callable definitions.
- Provider kernels with named endpoints such as `child(x).locations()` use
  `ReactiveKernels.kernel_from_expr`.
- **Breaking:** RKBRMI requires ReactiveKernels 0.2.178 or later for type
  bindings in plate calls, nested helpers, row selection through captured
  functions and JAX export of bound functions such as `mean` and `std`.
  A helper that only calls a bound kernel keeps the version it was built
  with. Rebuild the model after changing that kernel's graph. RKBRMI requires
  ReactiveKernelsPPL 0.2.101 or later for captured functions and graph laws,
  filtering, SMC resume with rebuilt kernels and captured laws, reuse of
  construction instructions from a package image and JAX preparation of
  data with bound helpers. Update both packages with BRM.

## 0.3.106

- **Breaking:** Refit RKBRMI models that combine `effect(lp, :) ~ r2d2(...)`
  with group effects. RK previously sampled a separate group scale. Each
  predictor now supplies `tau_bsv * sqrt(1 - R2)` to its group margin,
  matching SBBRMI. The population intercept stays outside the allocation.
  Give every predictor sharing a block its own budget or leave the block
  unbudgeted. A flat budget allows one residual margin per predictor in the
  block and cannot also have a direct `sd(...)` prior.
- `brm_coordinate_transport` pairs the whole-predictor budget, coefficients,
  standardized group draws and correlation factor. Each sampled total scale
  contributes `log(2)` to the density conversion. Adaptive and chart
  centring read the derived group scales.

## 0.3.105

- `ReactiveKernelsPPL.sampler_value_and_gradient!(problem, g, u)` writes
  directly into the caller's gradient vector for an `rk_logdensity_problem`.
  `LogDensityProblems.logdensity_and_gradient` still returns a fresh vector.
  `rk_sampler_query(problem)` exposes the same prepared sampler for inspection.

## 0.3.104

- On RKBRMI, an observation named `zero` or `sum` now gives the same log
  density and gradient as one named `target`. Generated code could try to
  call the observed value when summing a vector likelihood. This requires
  ReactiveKernels 0.2.166 and ReactiveKernelsPPL 0.2.96.

## 0.3.103

- `adaptive_centering_problem` adapts population coefficients whose prior
  scale is a parameter, on SBBRMI and RKBRMI (snag adaptive-centrin-fe1c24fa,
  decision `0ff037u`). Each coefficient is one cell, centred on its prior
  location at its prior scale: an R2D2 coefficient (whole-predictor, or under
  a joint `include = (:population, :contrasts)` budget), a `Normal(m, s)`
  coefficient whose `s` is sampled or a product, quotient or power of sampled
  positives (SBBRMI; RKBRMI takes only a literal or data scale there), and a
  Horseshoe coefficient (its standardized draw, target 0). Numeric slopes,
  factor levels and categorical contrasts are covered. A coefficient with a
  constant or data scale has no cell; one whose prior does not compile keeps
  its frame and is named in one warning, as does the R2D2 coefficient of a
  model-valued column (a gathered latent field), whose scale divides by that
  column's variance per draw, and a predictor whose coefficients' prior
  families differ (a bounded prior beside `Normal` ones), which SBBRMI emits
  as one prior model. Before, these coefficients stayed in their emitted frame
  whatever the posterior geometry.
- Population cells come first in the wrapper's pair order, so
  `centeredness` vectors, `adaptive_centering_controls` rows
  (`family = :pop`, with `margin`, `term` and the prior `location`) and
  checkpoints of a model with such coefficients gain these cells in front.
  **Breaking:** a checkpoint or `centeredness` vector written for such a model
  by an earlier BRM no longer matches; pass `population = false` (new keyword,
  both backends) to keep the earlier cells and order. A random-effect cell
  centred on a coefficient reads that coefficient's model value.
  `:midpoint` leaves population cells at their compiled frame.
- `adaptive_centering_cells` lists the population cells first
  (`family = :pop`, their log scale as atoms and `location = (; constant)`),
  and takes `population` too; its docstring states their map.
  `rk_centering_cells` (RKPPL's charted cells) keeps population coefficients
  in their emitted frame and charts the rows of
  `adaptive_centering_cells(rk; population = false)`.

## 0.3.102

- `rk_logdensity_problem` accepts a model whose component has an `hsgp` term,
  also one inside a nested component or with `by=`. It stopped with
  `MethodError: no method matching _brm_rk_scoped_name(::Tuple{Symbol}, ::Bool)`,
  so such a model could not be sampled (`test/component_plain_hsgp.jl`).
- `brm_descriptor(rk::RKBRMI)` labels the inputs a component binds for itself as
  it labels the same values in the model: `transform = :constant` for a
  `c = constant(...)`, `:levels` and `:level_count` for a factor, and so on, also
  for a nested component and for record members. They had no label
  (`test/rk_descriptor.jl`).

## 0.3.101

- A component may assign to its own argument (`v = log.(v)`), as in Julia. The
  statements below read the assigned value, on both backends and for an argument
  that is a data column, a number, a model value or passed to a record member
  (`test/component_reassigned_inputs.jl`).
  - **`SBBRMI` gave such a model the wrong density, without an error**, in most
    cases: its program read the argument where the component reads the result.
    Refit a Stan model with such a component. The same component with a new name
    for the result (`u = log.(v)`) was right.
  - `RKBRMI` did not build it: it stopped with a `StackOverflowError` for a data
    column, and otherwise with "is both an argument and a local".
- **Breaking:** `c = constant(...)` refuses to read a name that the model assigns
  above it. In `x = log.(x); c = constant(mean(x))` both backends silently took
  the mean of the data's `x`, not of the assigned one. Write
  `c = constant(mean(log.(x)))`, or declare the constant above the assignment to
  read the data's `x`.
- On new data, `reprocess` of an `RKBRMI` model fits a term over a column that a
  component computes (`zscale(u)` with `u = log.(v)`) to the training values, as
  for the same term in the model itself. Before, `zscale(u)` stopped with
  `KeyError: key :u not found`, and `hsgp(u)` accepted values outside its fitted
  range.

## 0.3.100

- Give each `brm_model_view` on a page a distinct `id` to keep HTML links
  to documentation headings inside their own docstring. Two views using
  `censored` previously repeated the IDs for Usage and Implementation.
  Authored docstrings and callable documentation now have separate heading
  IDs even within a view. This requires HTMXObjects 0.1.311 or later.
  View IDs containing NUL are rejected because HTML cannot preserve them.

## 0.3.99

- `brm_descriptor(rk::RKBRMI)` labels four kinds of input as its documentation
  says, and `columns` lists only fields of the data
  (`test/rk_descriptor.jl`):
  - A response that a replay leaves out keeps `transform = nothing`, as in the
    fit. It was `:computed`.
  - A `c = constant(...)` has `column = nothing` and `transform = :constant`, as
    in the Stan descriptor. It was `:computed` or `nothing`, and a number was
    listed as a dataframe column `c`.
  - A data field whose name the model assigns again, such as `x` in
    `x = log.(yp) .+ x`, is the input `x_raw` with `column = :x`, and `columns`
    lists `x`. The input had no column, and a number `s` was listed as a
    dataframe column `s_raw`.
  - An observed value the model computes or states (`ybar = mean(y)`,
    `target = 0.5`) has `column = nothing`. It was listed as a dataframe column.
    A stated one is `:constant`.

  Code that finds a constant by `transform === :computed` looks for `:constant`
  now. Input names, ids, densities and draws are unchanged. A constant inside a
  component still has no label.

## 0.3.98

- On Julia 1.11, rebuilding an anonymous function after looking up an
  imported name such as `exp` now preserves the function's identity.
  Previously, comparing the first function could change how Julia lowered
  the next one and prevent the same model from resuming.
  **Breaking** for some saved identities on Julia 1.11. When the digest
  changes, a checkpoint, streaming carry or filter export can fail the
  identity check. To continue that run, use the BRM version and driver
  environment that wrote it. Check any explicit references to generated
  `function_…` column names, which use the same digest. Other Julia
  versions keep their existing identities (`test/nlme_svi_optimizer.jl`).

## 0.3.97

- On Julia 1.12 and later, model identity checks for streaming, sequential
  Monte Carlo, variational inference, filtering and Laplace approximation
  can again compare anonymous functions and closures. Rebuilding the same
  function preserves its identity. Changing a method body or captured value
  changes it. Previously these checks tried to read the removed
  `Core.TypeName.mt` field (`test/smc_window_identity.jl`,
  `test/nlme_svi_optimizer.jl`).

## 0.3.96

- `rk_new_population_effects` can again draw new groups from a saved fit
  when the model fits a transformation of a computed column, such as
  `standardize(squared)` after `squared = x .* x`. It uses the saved
  summaries without trying to recover the intermediate training rows.
  Existing saved fits work without refitting.

## 0.3.95

- `cpp_source` and `cpp_entry` no longer refuse a grouped read's row
  partition with a `CppEmissionError` saying that "the selected method of
  `brm_ragged_rows` differs from its recorded source" (or the same for
  `brm_ragged_rows_ordered` or `brm_ragged_rows_shared`). A grouped read is
  `x[rows[i]]` with `rows = groups(group => cells)`, with or without
  `order=`; RKBRMI computes its partition in the RK program. The same holds
  for the other BRM helpers an RK program calls that met this refusal: a cell
  vector argument, the centering cells, the `constant(...)` finiteness check
  and the `rw(…; order = 2, sum_to_zero = true)` walk (0.3.69 did the same for
  the `shares(total)` and cell `Dirichlet` helpers). Each of these now records
  the source of the one method Julia calls, and BRM's ReactiveKernels
  extension hands it to `jax_source` and `cpp_source` for that method. Before,
  the recorded source was that of a second, untyped copy of each, defined in
  the extension, which `cpp_source` does not read. Native results, refusals
  and messages are unchanged.
- Compiled, the `want = :data` entry of a model with grouped reads over integer
  labels returns the partitions native binding computes
  (`test/rk_cpp_cells.jl`). With text labels it still stops, in
  ReactiveKernels, whose C++ returns no vector of strings.

## 0.3.94

- `brm_descriptor(rk::RKBRMI)` lists a number the model reads from the data
  once, under its own name, with its `column` and `transform = nothing`. Before,
  `inputs` and `required_brm_inputs` named ReactiveKernelsPPL's internal copy
  of it (`_rkppl_value_tau` for `cor = multigroup(Omega, tau)`, with
  `column = nothing` and `transform = :computed`), or listed both the number
  and the copy (`lam` in `multigroup((sx, sy), lam)`, `s` in
  `sigma ~ Exponential(s)`). The same holds for a factor's level count. A
  number only a `constant(...)` reads is its column's fit-role input, such as
  `scale_fit` with `transform = :fit`. An input bound without a value, such as
  the response of a prediction, is listed as before. `rk_bound_data(rk)` still
  returns the native binding, copies included. Densities and draws are
  unchanged (`test/rk_descriptor.jl`, `test/rk_design_binder.jl`).

## 0.3.93

- The R2D2 check now catches a population column whose entries all equal
  the same floating-point value even when rounding gives it a tiny positive
  sample variance. For example, a column of repeated `0.1` values could pass
  the check introduced in 0.3.88. The check uses exact equality, so it
  preserves small differences between values.

## 0.3.92

- **Breaking:** In a `@plate` that defines `w[j]`, both backends now reject
  a bare read of `w` in the same cell. Write `w[j]` for that cell's value.
  To use all cells, compute `sum(w)` or `length(w)` after the plate.
  **Check earlier fits** that used such a reduction inside the defining
  cell. BRM silently used `w[j]` in place of `w`, which could change the
  log density. Refit if you intended a reduction across cells.

## 0.3.91

- **Breaking:** Each seed's new-level Gaussian draws change once on
  upgrading. The probability law stays the same. Rebuild cached predictions
  together to keep them paired, or save the effect arrays for exact replay.
  `rk_new_population_effects` now draws Gaussian effects and grouped HSGP
  innovations with ReactiveKernels' counter-based random numbers. RKPPL's
  keyed `prepare_generated` query can also draw them in a C++ entry.
  Student-t blocks and draws conditional on readings (`condition_groups`)
  keep their previous streams. RKBRMI needs ReactiveKernelsPPL 0.2.94 or later
  for keyed Normal vectors and matrices per plate member.

## 0.3.90

- `brm_coordinate_transport` now matches categorical random slopes by
  predictor, column and fitted level. String labels, nonconsecutive integers
  and custom categorical orders work even when their values differ from
  Stan's indicator indices. Shared-block starts follow `ranefcoefnames`
  order on both backends, including stratified and partially observed blocks.

## 0.3.89

- **Breaking:** `@brm`, `brm(source)`, `merge` of builders and a component's
  body refuse a name that two statements declare, when the block is parsed. The
  message shows both statements with their files and lines. Before, the first
  statement left the model without a message: with `m = 2 * a` and later
  `m = 3 * b`, the parameter `a` was gone, and a statement that read the first
  `m` read the second. Give each value a name of its own. A second law for the
  same response observes a copy of it (`y_copy = copy(y)`).
- Observing a value computed from data stays one declaration: `ly = log.(yp)`
  followed by `ly .~ Normal.(mu, sigma)`. The value may now also be a number
  (`ybar = mean(y)`, or a literal) or computed from a response with a law of
  its own. Both used to sample the name as if it had no data. A value computed
  from parameters (`total = 2 * a`, then `total ~ Normal(0, 0.1)`) is refused
  when the model is built; it used to become a new parameter.
- `merge` of built `BRMI`s still replaces a statement by name.

## 0.3.88

- An R2D2 budget refuses a population column that takes one value on every row
  of the data the model is built on. The budget divides each allocated
  column's prior variance by its sample variance, so such a column (an
  indicator that is 0 throughout, a single dose level) had an infinite prior
  scale, and the log density was -Inf at every point. Before, `SBBRMI` and
  `RKBRMI` built that model silently, and every sampler initialization failed
  without naming a column. Now `SBBRMI`, `RKBRMI` and
  `generative_plan(builder, data)` fail at construction and name the predictor
  and the columns. This holds for `effect(lp, :) ~ r2d2(...)` and for the joint
  `sd(:, ID) ~ r2d2(...; include=(:population, ...))` budget. Replays of a fit
  are not checked against their rows: a frozen `reprocess` (plain or
  `resample_groups`) and `generative_plan(plan, new_data)`.
  `reprocess(...; freeze_constants=false)` rebuilds on the new rows, so it is
  checked against them (`test/r2d2_constant_columns.jl`). Only a column of
  present numbers is judged: a model-valued column (a covariate computed from
  parameters, a gathered latent field) or a partly observed `mi(...)`
  covariate keeps its per-draw variance and is not checked.
  **Breaking:** a model built fresh on data where an R2D2-scoped column is
  constant no longer constructs. In the whole-predictor form, give the column
  its own prior, `effect(lp, col) ~ Normal(0, s)`, or drop it. In the joint
  form, drop it or leave `:population` out of `include=`. To evaluate fitted
  draws on a prediction schedule, replay the fit with `reprocess(fit, schedule)`
  or `generative_plan(plan, schedule)`, instead of building a new model of the
  schedule.

## 0.3.87

- `RKBRMI(source, state)` can reopen a BRM 0.2 fit whose `@plate` used
  `stan_add` or `stan_sub` and left out statements for an unobserved
  response. Replay checks the arithmetic of the retained statements and
  still requires every omitted statement to be irrelevant to the fit.

## 0.3.86

- `RKBRMI` fits a response declared with `mi(v) .~ Normal.(a, 1)` inside a
  component. A single call used to reject missing entries. A record member
  with `mi(entry.v)` raised a `KeyError` even for a complete vector. Members
  can have different numbers of readings and missing entries.

## 0.3.85

- On RKBRMI and SBBRMI, `cor(mu, group)` and `cor(:, group)` now accept
  fitted constants for either argument of `LKJCholesky(K, eta)`. For example,
  `K = constant(length(unique(category)))` can set the width of a
  `(0 + category | group)` block with one coefficient per category.

## 0.3.84

- On RKBRMI, a `truncated`, `censored` or `interval_censored` `family_by`
  response is scored by the same density graph as one without bounds, when
  every law is continuous and has log tail functions. It used Distributions'
  constructors before, and the reverse gradient of a truncated or
  interval-censored one was `NaN` where a bound met the end of the law's
  support: `truncated.(family_by.(code, Normal(mu, 1), Gamma(2, mu)), 0.0,
  5.0)`, no upper bound, or an interval that starts at 0 or ends at `Inf`.
  Discrete laws keep the constructors. A truncated response whose single upper
  bound, shared by all rows, is `Inf` in the data also needs Enzyme's
  `bypassed_use_adjoints` repair (Enzyme.jl `dogfood` `6b5f5724` or later). On
  an older build its gradient is still `NaN`; write `nothing` for the bound
  there.

## 0.3.83

`RKBRMI` now accepts assignments such as `x = log.(yp) .+ x` and
`yp = log.(yp)` followed by an observation of `yp`. The right-hand side
reads the original column and `reprocess` recomputes the result on new rows.

## 0.3.82

- The local factors of an RKBRMI `@plate` response again list the sum over an
  array computed in an earlier `@plate`, for example `signal[p] = exp(a[p]) .*
  paths[p] .+ b[p]` read as `signal[reader[i]][positions[i]]`. With
  ReactiveKernelsPPL before 0.2.83 they could list no sum, so sparse Laplace
  coupled every entry the sum reads. Densities and gradients were right
  (`test/rk_producer_plate_locality.jl`).
- **Breaking:** RKBRMI needs ReactiveKernelsPPL 0.2.83 or later. Move its pin
  with the BRM pin. That release also changes how hand-written `@rkppl` models
  read plates over a range and scans to the length of a drawn vector; its
  changelog lists the models to check.

## 0.3.81

- `rk_centering_cells(rk)` charts an `|ID|` block shared by predictors on
  different row sets, each reading its levels through its own grouping column
  with the same labels: `a ~ 1 + x + (1 | p | a_g)` beside
  `b ~ 0 + x + (1 | p | b_g)`, one block over the columns' joint labels, at
  top level and in record members. Before, every cell of such a block was in
  `c.skipped` ("its terms read different level indices"), so a chart route
  charted none of its effects. The native rows (`adaptive_centering_cells`)
  project nothing on a joined block's levels, so each term is centred on its
  matched population coefficient alone, at every level, or on 0 without one,
  and the chart reads that same location; the endpoints equal the rows' map,
  natively and in the emitted Python/JAX module
  (`test/rk_centering_cells.jl`, `test/rk_member_centering.jl`).
- A random-effect block's `c.design[key]` gains `level_indices`, the per-row
  level index of each term. A joined block's terms read one per predictor,
  each into the joint level table; its `level_index` is then `nothing`.
  Otherwise `level_index` is the one index every term reads, as before.

## 0.3.80

- `RKBRMI(builder(design), state)` again opens fits saved before 0.2.441
  that combine smooth terms with a `constant(...)` reading a numeric scalar
  field. Since 0.3.74, converting the smooth terms required fitted values
  and inputs that those versions stored as numbers in the program. Replay
  uses the saved scalars even when the design omits them.

## 0.3.79

- `RKBRMI(brmi, state)` and the data-free replay read a fitted state stored
  before BRM 0.3.46 from a fit with an omitted response, when a predictor only
  that response reads shares a factor with a fitted one. RKBRMI numbers the
  inputs it generates for a factor by predictor (`g_levels`, `g_levels_2`,
  `g_n`, `g_n_2`). That BRM left the unfitted predictor out, so a fitted
  statement read its levels or coefficient count under another number, and the
  state was refused. A stored statement is now this BRM's statement when they
  differ only in the number of such an input and both inputs hold the same
  value. The fit's coordinates and density are unchanged, and the replay stores
  this BRM's program. A state whose statement read another value is still
  refused.

## 0.3.78

- **Breaking:** RKBRMI needs ReactiveKernels 0.2.80 or later. Move its pin
  with the BRM pin. Before that version, the C++ `:data` entry of a model
  with an anchored `hsgp` term stops with a `CppEmissionError` about a
  transposed vector.
- **Breaking:** On RK, the same seed can give different new-group effects
  after upgrading. `rk_new_population_effects` now uses RKPPL's
  `prepare_generated` for `resample_groups`. To reproduce earlier values
  exactly, keep the generated arrays or rerun with the original package
  versions, seed and draw positions. Give cached predictions a new
  version or rebuild each paired set together. Mixing old and new
  predictions can break the pairing even at the same seed.
- Group effects retain their fitted population laws. At known labels, a
  partially redrawn correlated block keeps the fitted effects in the other
  columns and the Student-t row's mixing weight. At new labels it draws
  the row jointly. Matching seeds and absolute draw positions still pair
  draws across schedules and chunks, including reordered draws. Each record
  member keeps its own stream when another member's level count changes.
- For multiple membership terms such as `mm(g1, g2; weights=(w1, w2))`,
  new-group draws now accept missing member labels even when the training
  labels were complete. Only present labels contribute effects. Two
  fitted blocks that use the same membership columns each get their
  own effect array. Live and reopened fits accept renamed labels when
  the opening rows preserve the fitted coordinate layout. Select all
  member columns in `resample_groups`. Later designs can then draw
  effects for a different number of membership levels.
- For a joined block with a shared random-effect R2D2M2 budget, asking
  `rk_new_population_effects` to redraw one margin now keeps the other
  fitted effects at known labels. Full replay of such budgets remains
  unsupported.
- When a response was omitted during fitting, a generated completion
  can share a grouping column with a fitted effect. The binder now
  uses RKPPL's fitted layout to request only the effects that have
  fitted coordinates. Selecting only generated effects returns an
  empty named tuple.
- Saved fits with grouped HSGP curves in repeated components now keep
  the fitted level count for each member when reading posterior draws.
  Each member can have a different number of levels in the new design.
- For repeated components with a shared R2D2 budget per record,
  `rk_new_population_effects` uses each record's fitted scale when drawing
  intercepts for new levels, including after reopening the fit.
- Missing from the 0.3.59 notes: since that release, which requires
  ReactiveKernelsPPL 0.2.70, the C++ `:data` entry of a model with an `hsgp`
  term also returns the term's basis matrix (`rk_<term>_PHI`, with `data`,
  `rows` and `cols`), and the `:sampler` entry takes it as an input instead of
  computing it on every call. A hand-written host must allocate that buffer
  and pass it on. Regenerate the header, source and bindings of both entries
  together.

## 0.3.77

- A component (`@brm function f(entry) ... end`) can write `nothing` for an
  omitted bound, as a model can: `double_interval_censored.(law, primary,
  nothing, entry.obs_time, entry.swindow)`, or
  `truncated.(Normal(a, 1), nothing, entry.hi)`. Both backends refused it with
  "component `f` reads undeclared input `nothing`".
- `SBBRMI` reads `nothing` as an open bound in a group SD's prior,
  `sd(mu, g) ~ truncated(Normal(0, 1), 0, nothing)`, as `RKBRMI` does. It
  refused it with "model-level prior references `nothing`".

## 0.3.76

- A record component can observe its record's fields outside a guard:
  `entry.y .~ Normal.(mu, entry.sd)` as a statement of the component's body, as
  it already could inside `if entry.on … end`. The definition stopped with "a
  vector parameter is declared `name[1:n] .~ Family.(args...)`". The same holds
  for a scalar field (`entry.y ~ Normal(mu, 1)`).
- Passing such a component one record directly, `path ~ component(entry)`
  instead of a loop over records, now says that the observation needs a record
  collection. It gave the same message about a vector parameter.

## 0.3.75

- Per-group fields shared, and correlated, across predictors of different
  families (a linear model of coregionalisation) are written as latent fields
  with loadings: `f ~ 0 + hsgp(day; by=person)` with no likelihood of its own,
  gathered onto each predictor's rows (`f_on = f[pos_on]`) and read there as a
  term whose population coefficient is that predictor's loading
  (`test/shared_latent_fields.jl`). Both backends give one density, and these
  fixes make the route complete:
  - Adaptive centring keeps a predictor's data columns' projection beside a
    model-valued column (a gathered field, or a covariate computed from
    parameters), in `adaptive_centering_cells` on both backends and in
    `rk_centering_cells`. Before, such a column left the native rows without
    any projection, and `rk_centering_cells` threw (it froze the design, which
    reads a parameter).
  - A bound on some of a predictor's coefficients (a positive loading) leaves
    the others in the cells' locations: SBBRMI's rows read each coefficient's
    own bound, and `rk_centering_cells` reads the split scalar coefficients
    (`pop_<lp>.beta_pop_<j>`). Before, SBBRMI's random-effect cells of that
    predictor had no location, and the chart skipped them.
  - A whole-predictor `r2d2` budget over a model-valued column divides its
    scale by that column's variance per draw on RKBRMI too, as SBBRMI does.
    Before, RKBRMI refused to build it (`Cannot convert Missing to Float64`).
- A tuple `by=(a, b)` on `hsgp` or another structured term is refused with its
  reason (`by=` takes one grouping column) and, for `hsgp`, the shared-field
  route. Before, it failed with "expects a data-column argument" or a
  `MethodError`.

## 0.3.74

- A numeric scalar field that a `constant(...)` reads is now data of the
  ReactiveKernels program instead of a number written into it. Fits whose
  scalars differ share one program, so reopening a saved fit
  (`RKBRMI(builder(design), state)`) reuses the prepared build, also the one a
  package image stores. Before, each new value built the model again. Fits saved
  by earlier versions open as before, and checkpoints stay valid.
  `rk_bound_data(rk)` holds such a field `scale` as `scale_fit`. A `constant(...)`
  inside a component still writes its scalars into the program, unless
  members of one collection read different numbers.
- A collection whose members' `constant(...)` read different numbers, such as
  `c = constant(entry.scale)` in `blocks[entry.id] ~ f(entry)` with a `scale`
  per record, now fits on RK. It stopped with "has different programs within a
  collection variant". Those numbers are then data of one program, and fitted
  values of the fit, as a centering mean is: fits with other numbers share the
  program, but not their checkpoints. A number a member's prior also reads is
  a prior input of its record as well, which the fitted state keeps and a
  replay checks (see 0.3.66).
- `brm_fitted_state(rk)` exports a fit whose transform reads such a constant,
  such as `z = x .* c; mu ~ 1 + center(z)`. It stopped with "reads the training
  data beside other values".

## 0.3.73

- Reopening a saved RK fit (`RKBRMI(builder(design), state)`) no longer
  confuses a data field with a value of the same name in the model's module. A
  `constant(...)` input is a field of the data or else a value in scope. When
  the design left out a field the fit had read, such as `scale` beside
  `using Distributions` or `time`, which Base defines, the model took the value
  in scope instead of the fitted one. It now uses the fitted value, as it does
  for every other omitted field. The same holds for `reprocess` and
  `rk_design_binder` on a reopened fit.

## 0.3.72

- **Breaking:** RK no longer accepts `held_out`, even `held_out=()`. Remove
  the keyword from `RKBRMI` (including when opening a saved fit),
  `emit_rk_artifact`, `reprocess` and `rk_design_binder`. To fit without
  a response, omit its column from the fitting data. To redraw it at draws
  of a full fit, call `reprocess(rk, design)` with that column omitted from
  the design. This keeps the fit's coordinates. The StanBlocks backend
  (`SBBRMI`) still accepts `held_out` for cross-validation.
- RK still reads format-2 `BRMFittedState` records and checks the saved
  program and coordinates as before. If a saved fit marked a response with
  `held_out`, omit that column on every replay. Supplying it raises an
  error so the response cannot be scored by mistake. Re-export preserves
  the mark. New fits store `()` in the legacy field.
- An omitted scalar response now stays unbound, even when an older state
  included its training value in `scalars`. New exports exclude scalar
  outcomes from the defaults used on replay.

## 0.3.71

- FOCE and FOCEI fit a `@plate` model whose Gaussian scale varies by subject,
  such as `log(sigma) ~ 1 + (1 | subject)` with
  `y[i] ~ normal(mu[i], sigma[i])` in the cell. Before, the observation moments
  stopped with "`y.scale` has 3 entries for a plate cell with 2 observations":
  each cell's scale was the whole `sigma` vector instead of `sigma[i]`.
- **Breaking:** RKBRMI and the NLMEEstimation extension need
  ReactiveKernelsPPL 0.2.76 or later, which reads a linked scale per cell in a
  plate cell's observation record. Move its pin with the BRM pin.

## 0.3.70

- `cpp_entry`, `cpp_source`, `entry_kernel` and the R and WebAssembly bindings
  of an `RKBRMI` translate more models' entries. Compiled, each entry gives
  the native tables and log density (`test/rk_cpp_cells.jl`):
  - A `factor(f)` column of text, categorical or integer labels: both
    entries through the bound plan, `(rk.model, rk_bound_plan(rk))` or
    `replay = true` for the data entry. The first-fit
    `cpp_entry(rk; want = :data)` still refuses a text or categorical column.
    A fit's data-free replay (`brm_fitted_state`) and its data-bound replay
    (`reprocess`) code new rows against the fit's levels.
    The data entry codes rows with `findfirst(isequal(label),
    levels)`, which ReactiveKernels 0.2.135 and later translates. The compiled
    sampler needs Eigen's headers for the design matrix's product.
  - A `T::shares(total[i]) .~ Law.(…)` cell latent read by one response per
    cell: the sampler, which stopped at `_brm_density_indices`. That method
    now takes the law arguments' extents as one tuple, and has a recorded
    source. A cell whose law argument's length differs from the latent's
    still throws `DimensionMismatch` natively, and the compiled sampler
    returns status 1.
  - Lower-bounded shares cells, `T::shares(total[i]) .~ truncated.(…, lo[i],
    nothing)`: both entries with a bound per entry, in both completion modes.
    With one bound per cell, the sampler translates.
- The geometries of `mi(x)::shares(total, rows)`, its lower-bounded form,
  lower-bounded shares cells, and a lower-bounded completion's scalar and
  matrix shapes now give their maps and log-Jacobians as `@kernel` graphs. A
  non-centered completion's group term now has a density graph.
- These entries still stop outside BRM, each reported upstream:
  - A partly missing column's data entry stops at ReactiveKernels' C++
    `findall`.
  - The sampler of a lower-bounded completion (`mi(x) .~ truncated.(…)`, and
    `mi(x)::shares(total, rows)` under one) scores an entry at a time. So does
    the data entry of a shares cell with one bound per cell. Both take
    `length` of a number, which ReactiveKernels' C++ emits as code that does
    not compile.
  - `mi(x)::shares(total, rows)` stops at its `Base.OneTo` row index input,
    which ReactiveKernels' C++ interface refuses. BRM's density plate range
    is now `1:n`, since `Base.OneTo(n)` is not translated either.
  - The centered lower-bounded grouped completion stops at `similar`, as the
    stick frame does.
- Native and JAX results are unchanged.

## 0.3.69

- `cpp_entry`, `cpp_source`, `entry_kernel` and the R and WebAssembly bindings
  of an `RKBRMI` whose `@plate` cells hold a simplex with a given
  concentration, `theta ~ Dirichlet(K, a)` or `theta ~ Dirichlet(alpha)`,
  translate both the `want = :data` and the `want = :sampler` entry. Compiled,
  they give the native tables and log density
  (`test/rk_cpp_cells.jl`). Before, the sampler entry refused the latent ("has
  a Julia callback as its `constrain` or `logjac` endpoint"). The cell
  latent's geometry now gives its map and log-Jacobian as `@kernel` graphs,
  which ReactiveKernelsPPL 0.2.78 and later composes into the C++ program. The
  compiled sampler needs Boost.Math headers for `loggamma`.
- The geometries of `T::shares(total) .~ Law.(…)` cell latents and of a
  Dirichlet cell latent whose concentration the model samples (the stick
  frame) now give `@kernel` graphs too. Their C++ entries still stop at
  statements outside this change: a cell observing a vector of its own length
  (`y[i] .~ …`) at ReactiveKernelsPPL's ragged response ranges, a shares
  sampler at `_brm_density_indices`, and the stick frame at
  ReactiveKernels' `similar` and `logbeta`. Native and JAX results are
  unchanged for all three.

## 0.3.68

- RKBRMI hands ReactiveKernelsPPL a model's comprehensions and generators as
  the model writes them, instead of respelling them around refusals of the
  ReactiveKernelsPPL 0.1 line.
  - A model-scope `[…]` or `T[…]` is no longer emitted as
    `Base.collect(generator)` or `Base.collect(T, generator)`, and a call that
    consumes a generator (`sum(exp(d[k]) for k in 1:n)`) no longer has its
    callee replaced by a `GlobalRef`. ReactiveKernelsPPL and ReactiveKernels
    lower the expression as they lower it in a hand-written `@rkppl` model.
  - A generator in an `@plate` cell stays in the cell instead of moving into a
    separate `brm_generator` kernel.
  - Values and gradients are unchanged. The emitted program text changes for
    models that use these forms, so fitted-state replay refuses a state saved
    by an earlier BRM from such a model, as it refuses any change to the
    program text.

## 0.3.67

- A keyed collection whose member draws `w ~ Dirichlet(entry.n, a)` from its
  own record (`a[entry.id] ~ member(entry)`) gets a separate simplex for each
  record on RKBRMI and in its JAX export: `entry.n - 1` coordinates each, none
  for `n = 1`, whose simplex is `[1.0]`. Each simplex stays with its key when
  the records are reordered. `test/rk_collection_dirichlet.jl` now checks this
  against separate single-simplex models. With ReactiveKernelsPPL before
  0.1.419, RKBRMI refused the draw ("unknown distribution `:Dirichlet`").

## 0.3.66

- **Breaking:** a frozen replay checks the prior inputs of every component
  call and of every record in a collection, as it already did for priors in the
  main program. If `sd(effect, entry.group) ~ Normal(0, entry.width)`, then
  `reprocess(rk, data)`, `RKBRMI(model, state)` and a reused
  `rk_design_binder` now refuse another `width` for a fitted record. Such a
  change was accepted silently and moved the log density. The check follows
  the record keys, so records can be reordered, and it follows a scalar or an
  array through a component's return. A field that only shifts the
  observations can still change.
- **Breaking:** `RKBRMI(model, state)` refuses an older fitted state that kept
  a component call but not the prior inputs of that call, because the file
  cannot establish the values the fit used. Export the state again from the
  original fit with `brm_fitted_state`, or refit. A state that omitted a whole
  generated call still opens, and so does one with the computed number in its
  program (see 0.3.54), because that number is the fit's. A design with another
  number is refused as changed data, not as a file to export again.
- A column can supply a predictor and a prior at the same time. With
  `mu ~ 0 + x` and `z ~ MvNormal(x, 0.8)`, a frozen replay reads the new rows
  of `x` for `mu` and keeps the fitted mean of `z`, also when the new design
  has another number of rows. This holds for vectors of standard deviations,
  for `MvNormal(Diagonal(x))`, for a covariance matrix, for a prior on
  `mean(t)` when the predictor reads `tt = t .+ t2`, and for each call of a
  component. A state from `brm_fitted_state` can therefore contain a whole
  training vector or matrix that a prior uses.
- A `MvNormal` parameter whose mean, scale or covariance is a data array can be
  read in a `@plate` whose rows come from another column. Planning it on RKBRMI
  failed before.
- `reprocess(rk, data; freeze_constants=false)` evaluates each
  `constant(...)` once on the new data. `brm_source` and `parent` of the result
  now share those values.
- RKBRMI recognises the mean and concentration of a Beta response in both
  Julia spellings, `Beta.(mu * kappa, (1 .- mu) * kappa)` for one shared
  concentration and `Beta.(mu .* kappa, (1 .- mu) .* kappa)` for one per row,
  in either order of the factors and inside a mixture.
- `y .~ CategoricalLogit.(@brm(1 + x + g))` with a factor `g` keeps its
  broadcast when BRM expands it into one predictor per class. The expanded
  law received whole predictor vectors before.
- A vector whose length comes from a data array, such as
  `z[1:length(axis) / 2] .~ Normal.(0, 1)`, can grow with the array in a
  growing SMC window. If a prior also reads the array, the replay still refuses
  other values.

## 0.3.65

- `RKBRMI` builds a grouped HSGP, `hsgp(record.x; by = record.g)`, inside a
  record member whose length scale or amplitude the member computes, written
  inline (`length_scale(f, hsgp(record.x)) = exp(w)`) or through a named local
  (`rho = exp(w)`). Each member reads its own scales, and
  `rk_centering_cells` couples all members' weights in one chart cell.
  `test/component_member_grouped_hsgp_scales.jl` now covers this. With
  ReactiveKernelsPPL before 0.1.420, construction failed with `array plate
  column reads unknown name w`; 0.1.420 resolves a nested submodel's free names
  in the calls around it, and BRM's `[compat]` floor is already above it.

## 0.3.64

- A declared matrix's law `W[1:m, 1:n] .~ restricted.(D, lo, hi)` builds on
  SBBRMI and RKBRMI, as a declared vector's does: each entry is bounded,
  without renormalizing `D`, by bounds broadcast against the declaration, a
  number, a column (`m` entries), a 1×n row or an m×n matrix. Before, both
  refused it, even with a literal bound ("prior `restricted` is out of slice
  1", "the element law `restricted` has no Stan translation").
- SBBRMI builds a declared matrix whose element law reads a column or a 1×n
  row, as Julia's broadcast repeats it against the declaration:
  `W[1:n, 1:2] .~ Normal.(m .* x, 1.0)` draws `W[i, j]` from
  `Normal(m * x[i], 1.0)`, and `Normal.(m .* r, 1.0)` with a 1×2 row `r` from
  `Normal(m * r[j], 1.0)`. Before, SBBRMI refused both (a StanBlocks transpile
  error, or "a matrix argument of an elementwise family must have the
  variate's own shape"), while RKBRMI built them.
- RKBRMI takes a declared array's data bound as a column or row that
  broadcasts against the declaration, not only one bound per element, and as
  a data-only expression of data arrays, `lo .+ 2.0`, as SBBRMI does. An
  element-law argument or bound that does not broadcast is refused with its
  size and the declared one on both backends.

## 0.3.63

- RKBRMI builds a declared vector or matrix whose element law reads a data
  array beside a parameter, as Julia's broadcast reads it against the
  declaration: `z[1:n] .~ Normal.(m .* x, 1.0)` draws `z[i]` from
  `Normal(m * x[i], 1.0)`, and so does
  `z[1:n] .~ restricted.(Normal.(m .* x, 1.0), lo, nothing)`;
  `W[1:n, 1:2] .~ Normal.(m .* X, 1.0)` draws `W[i, j]` from
  `Normal(m * X[i, j], 1.0)`, and a column or a 1×2 row repeats along the
  other axis. A law of data matrices alone, `W[1:n, 1:2] .~ Normal.(X, 2 .* X)`,
  builds too. Before, RKBRMI refused these ("references data column `x` outside
  a reduction", or an unknown name `X`), while SBBRMI built the vector forms
  and the full-size matrix ones.
- A data vector as the `lower` or `upper` bound of one draw,
  `scale ~ Normal(0, 1; lower=lo)`, is refused with the same text by SBBRMI and
  RKBRMI: it names the parameter and the bound, and points to the declared
  vector `scale[1:n] .~ restricted.(D, lower, upper)` for one bound per
  element. Before, SBBRMI took `scale` for a response with its column omitted
  and refused it as an observation through `restricted`.
- The refusal of `z .~ restricted.(D.(…), lo, hi)` quotes the statement as
  written. It names spellings `@brm` builds: `truncated.(D, lo, hi)` for a
  response, and `z[1:n] .~ restricted.(D, lo, hi)` for a vector parameter.
  Before, it quoted BRM's rewrite and suggested a dotted spelling the same
  check refuses.

## 0.3.62

- The RK backend reads an indexed value written inside an `mi()` law at the
  rows of its index, for example `mi(v) .~ Normal.(mu[pos], sigma)` where `mu`
  belongs to another response's rows. It gathered `mu` itself at the rows of
  `v` before indexing (`mu[rows][pos[rows]]`). A partly measured `v` got a
  wrong log density or a `BoundsError`, and a fully measured `v`, or an
  all-missing one that another statement reads, a `BoundsError`. The density
  is now that of the measured entries at `mu[pos]`, as when the gather is
  named first (`mu_pub = mu[pos]`), which was and is correct. `brm_nlme_view`
  traces such a law to the subjects of its index's rows.

## 0.3.61

- `brm_nlme_view`, and with it every NLME route (FOCE, SAEM, Laplace, SVI),
  accepts a model whose response the data leave out compares rows of
  different subjects, for example `contrast .~ Normal.(mu[a] .- mu[b], sigma)`
  without data for `contrast`. It failed with "the law of `contrast` combines
  rows of different subjects", although RKPPL draws such a response after the
  fit and it ties no subjects together there. The same holds for a completion
  `mi(contrast)` that nothing reads. The model now has the view, likelihoods
  and gradients of the model without that response. A measured response that
  compares subjects is refused as before.

## 0.3.60

- `brm_nlme_model` decides from the observed responses alone whether a model
  offers the Gaussian observation model that FOCE and FOCEI linearize. A
  response the data omit is a generated quantity and takes no part in the fit,
  but a non-Gaussian one, such as `future .~ Poisson.(rate)` beside a measured
  Normal `y`, still ruled FOCE out. Such a model now has the same observations,
  moments and η Jacobians as the model without that response. Measuring the
  response rules FOCE out as before.

## 0.3.59

- RKBRMI builds a model whose response negates a model value inline, such as
  `t .~ Exponential.(w .* exp.(-eta))` with `eta ~ 1 + x`. Since 0.3.17 it
  refused these with "calls `-.`, which is neither a built-in value function
  nor defined in the model module", unless a definition named the negated value
  first. The same holds inside `interval_censored` and for
  `Bernoulli.(-expm1.(-exp.(eta)))`.
- **Breaking:** RKBRMI needs ReactiveKernelsPPL 0.2.70 or later, which reads
  the negation. Move its pin with the BRM pin.

## 0.3.58

**Do not use BRM 0.3.46 to 0.3.57.** Every ReactiveKernels version they accept
has at least one of two errors, which this release repairs. Before
ReactiveKernels 0.2.59, `brm_laplace_problem` fails for some models. From
ReactiveKernels 0.2.51 on, the Python/JAX export of models with record members
fails.

- **Breaking:** RKBRMI needs ReactiveKernels 0.2.73 or later. Move its pin
  with the BRM pin; ReactiveKernelsPPL stays at 0.2.52 or later. With
  ReactiveKernels 0.2.63 to 0.2.72, a model whose group-level scale prior is
  computed from data, such as `sd(:, p) ~ Exponential(maximum(rates))`, can
  stop with `MethodError: objects of type Nothing are not callable`.
- `brm_laplace_problem` works again for a model whose observation reads values
  computed from data alone. With ReactiveKernels 0.2.44 to 0.2.58 it stopped
  with a `MethodError` about `_data_prefix!`.
- The Python/JAX module of a model with record members (`for e in records`)
  takes plain arrays again. From ReactiveKernels 0.2.51 on, its `prepare_data`
  expected some integer columns, such as `curves_axis_all`, as the tuple of an
  internal BRM type's fields, and stopped with an `IndexError` on the array.
  `rk_bound_data` now returns these columns as ordinary vectors.
- An SVI optimizer or SMC checkpoint of a model with record members that an
  earlier version saved is refused on resume: start that run again. 0.3.48
  already refused those of 0.3.47 and earlier. The checkpoint's identity
  included the fields of internal BRM types, and 0.3.48 added one to two of
  them. It now includes only the numbers the model binds, so a later change to
  those types keeps checkpoints valid.
- A record member with a grouped HSGP (`hsgp(x; by=g)`) exports to Python/JAX,
  with and without adaptive centering charts. ReactiveKernels before 0.2.67
  could not read the rows of its weights (`non-integer index into a packed
  matrix`), and the module with charts used a broadcast that ReactiveKernels
  refuses from 0.2.56 on.

## 0.3.57

- RKBRMI refuses a data vector as a setting of one scalar prior by the
  parameter's name again. `scale ~ Normal(0, 1; lower=lo)` with a vector `lo`
  says that the lower bound of `scale` must be a number, and
  `L ~ LKJCholesky(K, eta)` with a vector `K` or `eta` names the argument it
  refuses. From 0.3.46 the bound was accepted: `scale` was taken for a
  response whose column the data omit, with one value per entry of `lo`. For
  one bound per element, declare the vector and pass the bounds as arguments:
  `scale[1:n] .~ restricted.(Normal(0, 1), lo, hi)`. A broadcast response
  (`z .~ restricted.(Normal.(mu, 1), lo, nothing)`) keeps a bound per row.

## 0.3.56

- `RKBRMI(brmi, state)` and the data-free replay read a fitted state stored
  before BRM 0.3.46 from a fit with an omitted response whose statements share
  a `@plate` cell with an observed one. That BRM left the omitted response's
  cell statements out of the cell (a local such as `q = b[i] .+ m`, a write
  `shifted[i] = q`, the observation `z[i] .~ law`); this one keeps every cell
  statement, so the state was refused, naming the first difference of the two
  programs. A stored cell is now read as this BRM's cell without such
  statements: each one left out writes only values RKPPL's roles do not fit, or
  is a local no kept statement reads, and the kept statements are the same and
  in the same order. The fit's coordinates and density are unchanged, and the
  replay stores this BRM's program. A cell that lacks any other statement is
  still refused. A component definition that lost statements is still refused.

## 0.3.55

- `brm_description` describes a model that reads a data column named like a
  keyword of a prior BRM generates, for example `n` beside a grouped HSGP
  (`hsgp(x; by = g)`). It failed with a `MethodError` converting the column's
  value to a `Symbol`.

## 0.3.54

- RKBRMI builds a record collection whose member prior computes an argument from
  a record field, `scale ~ LogNormal(log(entry.guess), 1)`, when the records hold
  different values. It failed with "component has different programs within a
  collection variant", because the computed number was written into each member's
  program. The prior now reads the field, so the members share one program. The
  same holds for the limits of a `Uniform`, for an elementwise prior
  (`z[1:2] .~ Normal.(log(entry.guess), 1)`), and for an argument or a bound that
  also reads a parameter, `LogNormal(a + log(entry.guess), 1)`.
  - A component called on its own, `s ~ component(guess)`, also reads a scalar
    data input in such a prior instead of holding its number. Another value runs
    the same program. Densities are unchanged.
  - A fitted state saved by an earlier version, with the number in its program,
    still replays.

## 0.3.53

- The evaluation of large `hsgp(x)` terms on evenly spaced data by a fast
  Fourier transform (0.3.50) is removed, and with it the FourierTools
  dependency. No known model reached the size at which it helped. Every HSGP
  term is evaluated through its basis matrix again; models and their
  coordinates do not change. An environment that added the FourierTools source
  for 0.3.50 can drop it.
- `StatisticalPreparation.hsgp_uniform_basis` and
  `hsgp_uniform_periodic_basis` (0.3.50) are removed. Use `hsgp_basis` and
  `hsgp_periodic_basis`.

## 0.3.52

- A record member's margin in the parent's correlation block reports the link
  of the member's own predictor: `logit` for
  `logit(share) ~ 1 + (1 | parentblock(:p) | entry.site)`. Until now
  `brm_ranef_sd_coordinates(d, :share, names; id=:p, submodel=(:panels, key))`
  and the member margins of `brm_ranef_draws` returned `identity` for it, so
  `inverse_link.(population .+ effect)` stayed on the link scale without an
  error. Coordinates, SDs and effects are unchanged, as are the links of
  unlinked members and of margins outside record components. Code that worked
  around this by taking the link from `brm_population_effect_coordinates` gets
  the same link from both.

## 0.3.51

- A record member's own observations are addressed by its key.
  `brm_output(d, :y; submodel=(:blocks, :left), role=:posterior_predictive)`
  returns the simulated readings of a member that observes
  `entry.y[s] .~ Normal.(loc[s], scale)` in its own plate, with only that
  member's elements selected. Before, only a member with an `@observe` clause
  had this output. `role=:pointwise_loglik` selects the member's log
  densities, one per subject vector.
  `brm_outputs(d; submodel=...)` and `d.submodels` list both. Without `role=`,
  a component's own value named like the field is still the one returned.
- `brm_description` gives a member's log-likelihood output the elements that
  hold that member's densities. It gave the positions of the member's
  readings, which differ when a subject has several readings or none.

## 0.3.50

- A large `hsgp(x)` term over one axis of evenly spaced points now evaluates in
  `O((n + M) log(n + M))` time for `n` rows and `M` basis functions, and keeps
  `O(n + M)` numbers instead of an `n × M` matrix. With `k` equal to the number
  of rows it switches from about 1400 rows (950 for a periodic term); a gradient
  at 3200 rows took 0.5 ms instead of 8 ms. RKBRMI decides by itself when it
  builds the model, and a replay keeps the fit's choice. Smaller terms, and long
  ones with `k` up to about 200 (100 for a periodic term), keep the matrix and
  the program they had. So does a term in an unusually tight `domain=` with many
  more rows than `k`, where RK's reduction of a normal response is expected to
  be faster. The transform covers squared-exponential, Matérn and periodic
  terms, `by=` groups whose rows share one grid, `anchor=`, `rows=`, `at=`,
  `multiply=`, `extrapolate=:clamp` and the projections of `orthogonal_to=`. The
  model, its coordinates and their order do not change, and nothing is rounded
  onto a grid. Irregular axes, terms over several axes and axes the model
  computes evaluate as before. A fitted state stored by an earlier version
  replays by its matrix.
- New `StatisticalPreparation.hsgp_uniform_basis(x; k, c, domain)` and
  `hsgp_uniform_periodic_basis(x; k, period)` give hand-written kernels the same
  evaluation: `PHI * b`, `transpose(PHI) * v` and `mul!` use it under the same
  rule, also in the kernel's C++ and JAX exports. `hsgp_basis` and
  `hsgp_periodic_basis` are unchanged, still return a `Matrix{Float64}`, and
  remain the faster choice at smaller sizes.
- **Breaking:** BRM depends on FourierTools 0.5.2 from `nsiccha/FourierTools.jl`
  (`88464d6c`), which is not in the General registry: add it to your
  environment's `[sources]` with the BRM pin. Native Enzyme gradients through
  the fast evaluation need Enzyme's `dogfood` line at `6652f6a4` or later.
  `Enzyme.require_dogfood_repairs(:fftw_complex_transforms,
  :complex_power_derivatives)` fails early on an older build.
- RKBRMI needs ReactiveKernels 0.2.59 or later.

## 0.3.49

- **Breaking:** on RKBRMI, an `mi()` response whose completed column no other
  statement reads states its completion like every other `mi()` response, and
  ReactiveKernelsPPL's roles decide what the fit samples of it. Before, BRM
  looked for a reader itself and stated only the observed rows when it found
  none. The fit does not change: its coordinates, density and gradient are
  those of the model on the observed rows, as before. What does change:
  - The missing entries are generated quantities of the model.
    `rk_generated_draws(rk, U; seed)` draws them from their law at each fitted
    draw, and `rk_draw_values(rk, batch, (:y,)).y[k].y_mis` holds the entries
    of draw `k`, one per missing row in row order. ReactiveKernelsPPL returns a
    generated call that samples as the record of its draws, so this read gives
    the entries and not the completed column. Before, nothing drew them.
  - The program (`rkppl_source`, an exported artifact, a stored state) names
    the observed rows `y_obs` and states `y ~ brm_missing_covariate(...)`, and
    the backend's plan is the value plan every other completion has. Code that
    read the emitted text or `rk.plan.responses` of such a model reads the new
    shape.
  - With `RKBRMI(brmi; completions = :noncentered)`, such a completion whose
    law is no location-scale family keeps its law. Non-centered, its entries
    observe a density remainder, which is a likelihood term and would make
    them parameters of the fit.
- A state stored before BRM 0.3.49 for such a fit is still
  recognised by `RKBRMI(brmi, state)` and `reprocess`: its program is this one
  without the completion, with the observed rows under the response's own name.
- A named transform of a completed column can supply a second `mi()`
  response. For example, with `lv = log.(v)` and `mi(w) .~ Normal.(lv, 0.5)`,
  RKBRMI now selects the entries of `lv` for the observed and missing rows
  of `w` separately, even when `v` and `w` have different missing rows.

## 0.3.48

- A record component sets the SD prior of its own margin in the parent's
  correlation block: `sd(base, parentblock(:p)) ~ r2d2(reference_scale=scale)`
  beside `base ~ 1 + (1 | parentblock(:p) | entry.site)`. `scale` can be a
  parameter or an assignment of the member, a record field, a component input
  or a number. Every member shares the `R2` and simplex of the parent's
  `sd(:, p) ~ r2d2(...)`, with its own reference; a member without a statement,
  or whose statement is under an `if entry.flag` it does not take, keeps the
  parent's. Without a block-wide statement the same address takes a full
  `r2d2(...)` for that margin, a direct law
  (`sd(base, parentblock(:p)) ~ Exponential(entry.rate)`) or a known value
  (`= entry.sd`); these are sampled by the parent, so they cannot read a
  parameter of the member. `sd(...)` on a `parentblock` was refused before.
  SBBRMI and RKBRMI.
- `brm_ranef_sd_coordinates(...; relative=true)` returns a margin's SD as its
  two factors when a member measures it against its own parameter: the
  coordinate of the block's `tau` and `reference=(; submodel, name, output,
  coordinates)`. Without `relative=true` such a margin is refused, since no
  single coordinate holds its SD. `brm_ranef_draws` returns the SD and effects
  with the reference included.
- On SBBRMI, `r2d2(reference_scale=...)` reads a data scalar or a computed model
  value (`total = sqrt(sigma_a^2 + sigma_b^2)`), as on RKBRMI. It accepted only
  a number or a sampled scalar.
- `sd(:, p) ~ r2d2(...; include=...)` accepts record components in block `p`
  whose predictors have no population coefficients to allocate. A member
  predictor that has some is refused by name, because the member samples them
  itself.

## 0.3.47

- The embedded Laplace's mode search follows each unit's mode from the prior's
  in steps the unit chooses for itself. Until now it raised the likelihood's
  weight in 10 equal stages. Far from the data the first stage could already
  lose the mode, and the search then ended at one local mode or another from one
  population point to the next: the marginal jumped although no mode had ceased
  to exist, and `folds` did not count it. A unit whose plain Newton steps would
  leave its mode now goes back and takes a shorter step.
  - **Log densities can change** at population points where a unit's conditional
    has several modes, for `brm_laplace_problem` (every `structured`, `integrate`
    and `solver` choice) and for the NLMEEstimation hook behind `check_protocol`,
    `covariance_step` and SAEM with integrated families. Where the 10 stages
    followed the mode, the value is the same to rounding. Units known to have one
    mode are searched as before.
  - `problem.folds` now counts evaluations in which a followed mode ceased to
    exist, at any weight. It counted modified Newton steps after the first stage.
  - A sparse problem's `search` also records `weights`, the likelihood weights
    each component tried, and `folds`, the modes that ended on its path.
  - `maxiter` bounds the Newton steps at one weight, as it did for one stage.
  - Units no longer wait for each other between stages.

## 0.3.46

- **Breaking:** RKBRMI needs ReactiveKernels 0.2.47 or later and
  ReactiveKernelsPPL 0.2.52 or later. Move both pins with the BRM pin.
  Both forms of a non-centered HSGP use the same Gaussian design statistics.
  JAX export supports row and column sums of packed matrices in member models.
  On replay, a prior can keep its training values while its predictor
  reads new rows. Omitted nested responses take their sizes from the design.
  ReactiveKernelsPPL 0.2.22 keeps nested observation projections local to
  their plate so an input may be named `subject`. ReactiveKernelsPPL
  0.2.25 restores filtered and nested comprehensions in model values
  and keeps generator arguments lazy.
  ReactiveKernelsPPL 0.2 reads a model's code
  as Julia does, so `@rkppl` code of your own, and a program a custom RK hook
  emits, must define each name before its first read (ReactiveKernelsPPL's
  changelog, 0.2.0).
- **Breaking:** two library submodels of `rkppl_model` take as an argument what
  ReactiveKernelsPPL 0.1 inferred from the response:
  `rkppl_model(:differenced_ar1)(beta, sigma, T)` the number of steps `T`, and
  `rkppl_model(:ordered_logistic)(eta, K)` the number of categories `K`. Add
  the argument at each call (`length(y)` works for `T`). With the old calls
  ReactiveKernelsPPL 0.2 refuses the model when it lowers.
- **Breaking:** RKBRMI no longer decides which declarations a fit samples.
  It emits the whole model, and ReactiveKernelsPPL's activity analysis gives
  each unobserved site its role, as StanBlocks does for SBBRMI: a parameter
  when a likelihood term reads it, a generated quantity otherwise. BRM emits
  no `@generate` block. The density and gradient the sampler evaluates hold
  nothing of a generated quantity, as before.
- `brm_nlme_view` uses the fitted layout when assigning coordinates. A
  collection that ReactiveKernelsPPL draws after fitting owns no NLME
  coordinates. Fitted terms with zero coefficients, such as a factor
  with one level, still appear in `brm_nlme_estimates` with empty values.
- `GaussianBlockLaplace` uses ReactiveKernelsPPL's activity analysis when
  checking the fitted model. Adding a vector draw, a derived value or a
  log-linked predictor just for prediction leaves the Gaussian block
  unchanged. A fitted predictor still needs an identity link.
- A model can keep an independent predictor alongside the means of a
  `MvNormalCholesky` response. That predictor, an unused `Dirichlet` simplex
  or an unused `LKJCovarianceFactor` is available through
  `rk_generated_draws` without adding fitted coordinates. The independent
  predictor may use a different number of rows. Each joint mean still
  needs one entry per joint observation. A covariance factor keeps its
  scale when the prior reads a named scalar such as `width = 2.0` in
  `scale_prior=Exponential(width)`.
- On RKBRMI, `brm_start(rk, (;); base=:prior_median)` skips generated
  local parameters inside fitted components and hyperparameters of
  generated HSGP terms. An explicit start for either is rejected because
  the fit has no corresponding coordinate.
- A program states each name above its first read, so the statement of a
  sampled value that a block above it reads moves up to that block: a sampled
  `scale` in `sd(mu, g) ~ Exponential(scale)`, the `nu` of a Student-t block,
  an R2D2 term's allocation, the assignment that computes a prior's argument.
  An AR(1) block states `phi = tanh(phi_raw)` above its `@scan`. The
  coordinates keep their names and, with the two exceptions below, their
  order; the density is unchanged.
- **Breaking:** two kinds of coordinates change place, because the term that
  reads them stood first before BRM 0.3.46:
  - a sampled value that the prior of an `hsgp` or `gmrf` term reads stands
    before that term's hyperparameters, with the sampled parameters declared
    above it: `s0` in `sd(mu, hsgp(x)) ~ Exponential(s0)`, or in the scale or
    length-scale prior of a `gmrf` field. Before BRM 0.3.46 the term's
    hyperparameters came first. `brm_laplace_problem` names its population
    coordinates in the same order;
  - the correlation factor `Omega` of `hsgp(x; by=g, cor=Omega)` stands
    before the coefficients of the term that reads it. Before BRM 0.3.46 it came
    after every block.

  Read draws by coordinate name (`rk_draw_values`, the names of
  `rk_logdensity_problem`), not by a column position kept from an earlier
  version. A fitted state of such a model stored by an earlier version is
  refused with the row order that carries its draws over.
- A model with an omitted response is the same program as the fit of every
  response, with that response not conditioned. `rk_generated_draws`,
  `rk_generated_replay`, `rk_prior_draws` and `rk_draw_values` keep their
  signatures, and the replay target of `rk_generated_replay` keeps the layout of
  the fully observed model. Editing the matrix returned by
  `rk_generated_replay` or an array returned by `rk_draw_values` leaves
  the batch unchanged.
- Both `brm_output` and `brm_output_draws` require measured values to
  report mixture membership. Supply the observed response column when
  reprocessing a fit to compute membership probabilities.
- To read an assignment such as `total = sum(yb)` when the fit omitted
  `yb`, use `rk_draw_values(rk, batch, (:total,))`. The assignments in
  a batch share the same response draw on each design. On a new design
  the model draws the response using the retained parameters.
- When the data omit a Normal response with `aweights(k)`, RKBRMI now
  uses the predictive scale `sigma ./ sqrt.(k)`. Replaying a draw batch
  reads the new positive precisions, even if the new design also supplies
  that response. For observed formula-level responses, RKBRMI
  still accepts only frequency or power weights.
- `brm_fitted_state` records which responses were absent at fit time.
  Reopening a saved fit keeps those responses out of the likelihood even
  if the new data supply them. If a design omits a response the fit did
  observe, providing that column again restores its likelihood.
  **Breaking:** for a partial fit exported before omissions were recorded,
  first reopen it with the original response columns and export it again.
  Opening that older state directly with additional responses now raises
  an error because it could silently change the likelihood.
- **Breaking:** the draws of `rk_generated_draws` and `rk_prior_draws` for a
  given seed change, because RKPPL's generated-quantity query draws them now.
  Their joint law is the same.
- **Breaking:** When a generated draw fails, `rk_generated_draws` and
  `rk_prior_draws` now report an `ArgumentError` with the quantity's name
  and Julia's original message. If you caught a `DomainError` for an invalid
  scale, handle the `ArgumentError` at the draw call instead.
- `rk_prior_draws` still refuses a prior with a `family_by` law whose
  restriction keeps a mass that moves with a sampled value, and now names
  every declaration the fit keeps: for
  `q ~ family_by(k, restricted(Normal(m, 1.0), 0.5, Inf), Gamma(2.0, 1.0))` it
  lists `m, q` (before, `q`). Such a law states a density and no draw, so the
  sampler fits `q` and the `m` its law reads.
- **Breaking:** a value that reads a generated parameter is a generated
  quantity. `rk_draw_values(rk, U, names)` on a matrix of fitted draws refuses
  it and names `rk_generated_draws`; before, the fitted program did not
  contain it and the read failed with `kernel has no port`. Read it from the
  batch: `rk_draw_values(rk, rk_generated_draws(rk, U; seed), names)`.
- **Breaking:** a shared `|ID|` block with margins only an omitted response
  reads is two statements: the block of the read margins, with its exact
  marginal law as before, and `b_<id>_<g>_rest`, the completion of the other
  margins, which RKPPL draws after the fit. A `@plate` cell keeps every
  statement; before, a cell lost the statements only an omitted response reads.
- **Breaking:** a fitted state stored before BRM 0.3.46 from a fit with
  an omitted response, or with a declaration no response reads, holds the
  program BRM cut down then. `RKBRMI(source, state)` recognises it when that
  program is this BRM's without the statements no likelihood reads, in either
  order of the statements. It refuses the state, naming the first difference,
  when the two programs differ inside a `@plate` cell or a component
  definition, which held only the statements a fitted response reads: replay
  such a state with the version that stored it, or store the state again from
  the fit. A state with every response observed is read as before.
- **Breaking:** a checkpoint, a carried posterior and a filter name their model
  by its program (`brm_smc`, the streaming and filter extensions, an NLME SVI
  state). One written before BRM 0.3.46 is not resumed where the program changed: a
  fit with an omitted response or a declaration no response reads, an
  `ar(...)` term, or a block that reads a value sampled below it. Other models
  keep their identity.
- **Breaking:** `RKBRMI(brmi; held_out=:y)` is the given-a-fit program and is
  no longer sampled. It is the full fit's program with `y` conditioned on and
  no value bound: it keeps the full fit's coordinates, reads values and priors
  from that fit's draws and redraws `y`
  (`prepare_predictive(rk.model, rk_bound_plan(rk))`).
  `rk_logdensity_problem` and the pointwise and likelihood readers refuse it;
  to fit without a response, omit its column. Before BRM 0.3.46 the program
  dropped the held-out observation statement and could be sampled, with a
  parameter only the held-out response reads drawn from its prior by the
  sampler. ReactiveKernelsPPL does not sample a parameter no likelihood reads.
  `SBBRMI(...; held_out)` is unchanged.
- A latent with one of BRM's own laws that no likelihood reads is a generated
  quantity where the law has a generator: a cell simplex is drawn from its
  Dirichlet law, a normalized lower-bounded value from its truncated law. A
  `shares(total)` latent and an unnormalized `restricted` value stay
  parameters, because their density is evidence about their arguments. A
  `gmrf` or `car_units` field that no likelihood reads has a density and no
  generator: drawing it is refused by name.
- The data RKBRMI binds holds every input of the whole program. A first-fit
  data entry (`entry_kernel(rk; want=:data)`, `cpp_entry`) therefore also
  prepares an input that only a generated quantity or an unread definition
  takes, such as BRM's copy of a data array that only a declaration's extent
  reads.
- An assignment no response reads is a graph value also when it reads data
  (`w = sigma .* elapsed`): `rk_draw_values` reads it at fitted draws, on the
  fit's rows and on a replay's. It failed with `kernel has no port` before.

## 0.3.45

- `adaptive_centering_problem(...; cdar_coordinates = :level)` now keeps each
  `cdar` walk in deviations from its baseline inside the fixed map
  (`brm_cdar_deviations_v2`) and passes the baseline as the `MarkovChain`
  offset, preserving tiny innovations near the innovation endpoint instead of
  cancelling them against a nonzero level in floating-point arithmetic.
  Checkpoints written under the earlier `brm_cdar_levels_v1` map migrate on
  resume when the frame matches.
- Raised the `WarmupHMC` compat floor and pin to `0.3.47` (whole-chain
  innovation comparison in default warm-up and opt-in `scale_centering = true`
  on `cdar` level chains; test environment Enzyme dogfood pin updated to
  `5296a321` with `:boxed_constant_argument_slot`).

## 0.3.44

- EpiRenewal (example package): `renewal` and `redistributed_renewal` take
  `infect = (x, used, day) -> …`, the model's own rule for a day's infections
  from that day's pressure `x`, the infections so far `used` (the seeded past
  included) and the day. With several patches the patch number comes fourth.
  It states depletions `pop = N` cannot, such as EpiNow2's, which divides by
  the susceptibles left, has a floor, and starts on a day chosen by data, in
  one program per backend. The operator adds no clamp to the rule's value.
  Passing `pop` and `infect` together is refused. Calls without `infect` are
  unchanged. It needs StanBlocks 0.2.108 or later, which the example package
  already requires.

## 0.3.43

- Grouped HSGP hyper-predictors (`log(length_scale(mu, hsgp(x)))` and
  `log(sd(mu, hsgp(x)))` on `hsgp(x; by=g)`) now support raw finite group-level
  population slopes (`1 + z + (1 | g)`) and nested prior addresses for slopes
  (`effect(length_scale(mu, hsgp(x)), z)`, `effect(sd(mu, hsgp(x)), z)`) and
  random-intercept SDs (`sd(length_scale(mu, hsgp(x)), g)`,
  `sd(sd(mu, hsgp(x)), g)`) on both `SBBRMI` and `RKBRMI`, including frozen
  replay by group label, `brm_fitted_state` export, `rk_design_binder`,
  `brm_coordinate_transport`, `brm_start`, `hsgp_boundary_check`, and adaptive
  HSGP level centering.

## 0.3.42

- `family_by` scalar priors whose lower bound depends on the integer code
  (for example `family_by(k, LogNormal(…), Normal(…))`) are now verified on
  both `SBBRMI` and `RKBRMI` across both support assignments with one shared
  Stan program, lifting the 0.2.520 test caveat once StanBlocks 0.2.94 or
  later is installed.

## 0.3.41

- `brm_description` now produces complete English and German scientific
  descriptions when a `@plate` cell uses its loop ordinal as a value, such as
  indexing a local matrix (`N[i, 1]`) or multiplying by the index (`a * step`),
  rendering the ordinal with the plate's loop index symbol.

## 0.3.40

- **Breaking:** Frozen SBBRMI replay now refuses a changed data scalar used
  as the upper bound of a length-scale prior with `length_scale_floor`.
  Previously the check read the new value while Stan kept the fitted one.
  Omit the field to keep the fitted prior or use `freeze_constants=false`
  to fit with the new bound.

## 0.3.39

- BRM now accepts ReactiveKernels 0.2 alongside 0.1.704 and later 0.1
  releases. For `RKBRMI` on ReactiveKernels 0.2, use ReactiveKernelsPPL
  0.1.414 or later in the 0.1 series. BRM still excludes ReactiveKernelsPPL
  0.2.
- On ReactiveKernels 0.2, a record member with an `hsgp` term that uses
  the default length-scale prior still fails to build. ReactiveKernelsPPL
  0.1 emits the prior bound before the value it reads. ReactiveKernelsPPL
  0.2.2 fixes that ordering.

## 0.3.38

- `adaptive_centering_cells` and `rk_centering_cells` now include random
  effects with R2D2 scales inside record components. Each member uses its
  own fitted levels, reference scale, R² and variance shares. Building a
  per-member Dirichlet draw requires ReactiveKernelsPPL 0.1.419 or later.
  Exporting the joint population and random-effect chart to Python/JAX
  requires ReactiveKernelsPPL 0.2.41 or later.

## 0.3.37

- A component now uses the supplied argument even when only `constant(...)`
  reads it. Previously, `fixed = constant(t)` could report a missing `t` or
  silently use a global named `t` from the component's module.

## 0.3.36

- **Breaking change.** In deprecated `kernel(...) do` cells, BRM now checks
  `+`, `-`, `*`, `/`, `\` and `^` when building the model. If Julia has no
  method for the operands, BRM suggests the dotted spelling. For a number
  `b` and a vector `base`, write `b .+ base`. SBBRMI previously applied
  `b + base` per entry and RKBRMI failed during evaluation. Undotted laws
  still apply to each entry.
- A bare index in `state[:, 1]` now means Julia's `Colon()`. A range such
  as `x[1:3]` in the same block used to call a missing column named `:`.
  That name no longer appears in `brm_columns`.
- A dotted law now takes computed numbers one at a time in expressions
  such as `y .~ Normal.([v[1] * 2, v[2] * 3], 1.0)`. BRM previously
  treated this list as mixture components.
- SBBRMI now rejects a list of arrays inside a `@plate` cell at build time,
  just as it does at model scope. For vectors `a` and `b`, write `a .+ b`
  for `sum([a, b])`. RKBRMI runs either form.
- SBBRMI now computes StatsFuns' `normcdf(mu, sigma, x)` and
  `norminvcdf(mu, sigma, p)`, including the point mass at `mu` for zero
  scale. It previously passed all three arguments to Stan's one-argument
  `Phi` and `inv_Phi`. Model descriptions now show the location and scale.

## 0.3.35

An intercept with a multiple-membership effect such as
`1 + (1 | mm(g1, g2))` can now take its row count from the membership
columns when the response is omitted. Existing replay rules still apply.
Use `resample_groups=(:g1, :g2)` to take membership levels from the new data.

## 0.3.34

- A named component's `constant(expr)` is now evaluated once per call.
  StanBlocks and ReactiveKernels share the value when built from the same
  model. Frozen replay and fitted-state export keep it, while
  `freeze_constants=false` evaluates the expression on the new inputs.

## 0.3.33

- `reprocess(fit, design)` and `RKBRMI(model(design), state)` now accept a
  design without `y` when an unused assignment such as `difference = y .- x`
  reads it. A predictor that needs the difference to build its design still
  requires `y`, and a likelihood query still requires the observations.

## 0.3.32

- `brm_coordinate_transport` now pairs categorical coefficients in components
  repeated over records by member and fitted level. This includes a single
  member with one free contrast on each of several predictors.

## 0.3.31

- In non-centered imputation with lower bounds, each free entry's density
  correction now reads only its own row and shared inputs. When a predictor
  gathers rows from different subjects, `brm_nlme_model` can assign each
  entry to its source subject. A total that couples subjects is still
  rejected. Saved fits and checkpoint identities keep their meaning.

## 0.3.30

- The per-unit Laplace mode search now backtracks when a kernel cell raises
  `ReactiveKernels.NumericalFailure`, including a failed ODE solve. If the
  initial evaluation fails or backtracking cannot find a valid step, the
  population point scores `-Inf` with a `NaN` gradient. Other errors still
  propagate.

## 0.3.29

- **Breaking:** The Stan backend now requires StanBlocks 0.2.112. Rebinding
  a raw input such as `age` without its precomputed `zscale_age` now raises
  an error even when Stan reads `age` for the row count. Use
  `reprocess(sb, new_df)` or `restan_data(sb, new_df)` to apply the fitted
  transforms. Direct replacements must include all affected outputs.

## 0.3.28

- Sparse Laplace and minibatch SVI now prepare their observation queries at
  the population prior medians, as `brm_nlme_model` does. A model whose two
  rates coincide at the zero population point can now pass the sparse
  width check and the connected SVI derivative checks. The integrated draws
  and their covariance coordinates keep their unit-point values.

## 0.3.27

- `RKBRMI(model, state)` now replays `offset(slope * x)` when the design
  omits the scalar `slope`. The fitted value supplies the missing operand,
  including when the product is assigned a name or written `x * slope`.
  Supplying a new design value still overrides the fitted one.

## 0.3.26

- `rk_design_binder` now accepts an HSGP axis with missing values outside
  its `rows=` mask on the graph of a fit with a complete axis. It checks
  the raw axis and supplies the numeric axis to the graph, omitting the
  redundant raw input for both complete and incomplete designs. A missing
  value in a row the mask selects is still an error.

## 0.3.25

- When you omit the response data, the `SBBRMI` warning names only the
  `restricted` priors Stan keeps as sampled parameters. A half-normal prior
  that Stan draws directly no longer triggers a sampler warning.

## 0.3.24

- `adaptive_centering_problem` now accepts a fixed marginal SD such as
  `sd(mu, cdar(t)) = 0.5` in both the default level frame and
  `cdar_coordinates = :innovations`. This works on SBBRMI and on RKBRMI
  with `fields = true`. The SD has no sampler coordinate. The innovation
  scale still depends on persistence.

## 0.3.23

- `cpp_entry(rk; want=:data)` now computes group indices from numeric labels
  for ordinary and multi-membership (`mm`) group effects. One compiled entry
  can prepare different row counts and sets of group labels.

## 0.3.22

- On RKBRMI, `brm_start` can now use a data start for a weighted
  `family_by` response that selects `NegativeBinomial2`. This requires
  Enzyme's `logbeta_mixed_type_partials` repair, included in the test pin.

## 0.3.21

- In native minibatch SVI, `LowRankGlobal` means keep moving during settling
  and polishing when the loading columns carry most of a coordinate's
  variance. Adam now steps along those columns as well as on the diagonal
  scales. A single bound on the shared step prevents large jumps on restart.
  Exploration, loading updates and `MeanFieldGlobal` are unchanged. Older
  optimizer checkpoints start the extra moments at zero on continuation.

## 0.3.20

- **Wrong results, fixed: refit a model where the law of a declared parameter
  has a dotted call of matrices, such as `T[1:2, 1:2] .~ Normal.(p .* A, 1)`
  or `b ~ Normal(sum(A .* B), 1)`.** The backends dropped the dot there and
  computed Julia's undotted call, without a message. The laws of observations,
  assignments and dotted calls with a number on one side were right.
  - SBBRMI emitted Stan's matrix product `p * A` for `p .* A`. This needs two
    matrices whose matrix product has the shape of the product per entry, such
    as two square ones, or any two that fit inside a `sum`.
  - RKBRMI did so for `p .* r` of two declared matrices, and computed `p .^ 2`
    of a declared square matrix as the matrix power `p ^ 2`.
- Such laws of vectors and matrices that failed now run: `q .* x` and `q ./ w`
  on SBBRMI, `exp.(p)` of a declared matrix and `q .^ 2` of a declared vector on
  RKBRMI, and `x .* w` of two data vectors on both. RKBRMI still refuses a law
  that combines a data array with a declared parameter.
- RKBRMI builds a declared matrix whose law has the matrix power `p ^ 2`. It
  failed with an internal `UndefVarError`.

## 0.3.19

- **Breaking**, for code written on a generated `_N` name: an `@plate` cell
  that slices a column, `time[p]`, and names the same column bare in a prior
  address, such as the component selector in `length_scale(field, gmrf(…,
  time[p], …), time) ~ …`, keeps the column's name again. Since 0.2.567 the
  slice was bound as `time_3`, so a cell field was called
  `gmrf_field_east_north_time_3_channel` instead of
  `gmrf_field_east_north_time_channel`, and `integrate=`, coordinate names and
  fitted states used that name (snag `gmrf-cell-field-0112d4b3`).
  - Write `integrate=` and priors on the authored name. A fitted state saved
    from such a model by 0.2.567 to 0.3.18 holds the `_3` name, which the
    model no longer has: refit it.
  - A prior address now reads no value: it names a target, a term and a
    component. Its law or the value it is set to is still a read, so a cell
    whose law reads the whole column, `LogNormal(log(maximum(time)), 0.6)`,
    keeps the slice apart from the column, as `v[i] + sum(v)` does. Such a
    cell's field is still named after the slice, `…_time_3_channel`.

## 0.3.18

- `@plate` cell syntax probing no longer treats a vacuous zero-length broadcast
  (where Julia returns an empty array such as `Union{}[]` or `Any[]` without
  invoking the callee) as proof that the dotted call exists, and
  `_brm_cell_laws` no longer matches `Union{}[]` as an array of distributions.
  Whole-vector calls such as `addprop(loc[i], sigma_add, sigma_prop)` and
  methodless StanBlocks `@deffun` helpers inside `@plate` cells are now
  accepted when the first cell has an empty slice, while missing dots on
  genuine scalar operations and laws on empty slices are still refused with
  their dotted spellings.

## 0.3.17

- RKBRMI writes a model value's unary negation as the broadcast `(-).(x)`, so
  it fuses with the dotted calls around it. A model-scope
  `prediction = exp.(-exp.(eta))` now computes `exp(-exp(eta[i]))` per entry,
  and Enzyme's stable derivative of that composition applies. Before 0.3.17
  the negation was a separate array, and the gradient (with the sparse
  Laplace's curvature and marginal gradient) was `NaN` wherever `exp(eta)`
  overflowed, though the density was finite there. Values are unchanged.
  An offset's negation of a model value is written the same way.
- `rkppl_source` prints an operator broadcast as `(-).(x)`; it printed
  `-.(x)`, which does not parse.
- A fitted state exported by an earlier version with such a negation replays
  and re-exports the fused program. An SMC or SVI checkpoint of such a model
  taken before 0.3.17 identifies another program and is refused on resume.

## 0.3.16

- **Breaking:** a formula term over an expression is named after the
  expression, in words: `zscale(log(w))` is `zscale_log_w`, `log(w)` is `log_w`,
  `w / 10` is `w_div_10`, `x * z` is `x_times_z`. The name was a hash
  (`zscale_expr_beb3cbf7`) that changed with the Julia build, when a package was
  recompiled and, for a function of a module defined at run time, in every
  process. A prior written on it (`effect(mu, zscale_expr_beb3cbf7)`) then no
  longer built, and a saved fitted state was refused.
  - Write such priors on the new name; `popcoefnames` lists it. Export a fitted
    state that holds such a term again: one saved by an earlier version is
    refused.
  - Terms over one column (`zscale(age)`, `standardize(age)[subject]`) keep
    their names.
  - SBBRMI compiles a term whose outer call is an operator other than `*`,
    such as `w / 10`, `w^2` or `w - v`. Its name held the operator
    (`/_expr_6ebfa5a0`), which Stan refuses.
- `sum(x)`, `mean(x)`, `std(x)`, `var(x)`, `minimum(x)`, `maximum(x)` and
  `length(x)` in a formula term are one number over the column, as in Julia and
  in the rest of a model. **Refit** an SBBRMI model with one in a formula term.
  SBBRMI applied them to each row with no error: `exp(w - mean(w))` was a column
  of ones, `w * sum(v)` was `w .* v`, and `mu ~ 1 + sum(w)` fitted `w`. The
  fitted mean and scale of a transform over an `mi(x)` column, such as
  `zscale(x / sum(z))`, were wrong in the same way. RKBRMI stopped with
  "internal: derived column … disagrees with shared lowering values" and now
  builds these models. A formula term that is one number alone is refused.
  `reprocess` takes the reduction of the new data; `center(w)` and `zscale(w)`
  keep the fitted constants.
- SBBRMI refuses a model in which a formula term's name already means something
  else, as RKBRMI does. **Check fits made on SBBRMI** whose data has a column
  named like a term of the same model, such as `zscale_w` beside `zscale(w)`:
  the model read one of the two columns twice and never the other, with no
  error. Two terms that share a spelling, such as `log(w / 10 + 1)` and
  `log(w) / 10 + 1`, are refused on both backends.
- RKBRMI builds a model that writes one term with an intermediate value in two
  predictors, such as `zscale(log(w))` or `zscale(w) & v` in both `mu` and
  `log(sigma)`. It stopped with "internal: derived column … has conflicting
  definitions".

## 0.3.15

- `brm_description` writes the product of each entry of two arrays, `M .* B`,
  as `M ⊙ B` (`\odot`). A matrix product `M * B` keeps its dot, so the two
  models no longer have the same formula. A product with a number, where both
  spellings mean the same, and a product inside a sum over a plate's rows, whose
  factors are numbers, keep their dot too. The component of a product of each
  entry has `entrywise=true` among its `keywords`, for a hook for `*`. The prior
  of a declared vector or matrix whose law has such a product is written with
  the names of its data, not their values. No model, code or fit changes.

## 0.3.14

- **Wrong results on SBBRMI, fixed: refit a model whose `@plate for` cell has
  an undotted power or math function of a matrix, such as `M ^ 2`, `exp(M)`,
  `sqrt(M)` or `log(M)`.** SBBRMI computed the function of each entry there, as
  for `M .^ 2` and `exp.(M)`, without a message. It now emits Stan's
  `matrix_power` and `matrix_exp`, as it does outside a cell since 0.3.0, and
  refuses the model where Stan has no such function: `sqrt(M)`, `log(M)`,
  `M ^ 0.5`, `M ^ -1`. Write the dotted call for one value per entry. RKBRMI
  never read these calls per entry. Dotted calls are unchanged.
- SBBRMI names the call when it refuses a cell's `M / N`, `v / w` or `v == w`
  of arrays. The message was an internal StanBlocks error.
- SBBRMI also refuses a negative power of a matrix outside a cell when it is
  built. Stan's `matrix_power` rejects it at every evaluation.
- RKBRMI refuses, when it is built, a cell's whole-array call that has no
  derivative for a sampled matrix (`exp(M)`, `sqrt(M)`, `M / N`), as it does
  outside a cell. Such a model was built and failed at its first gradient. It
  also refuses a negative power of a sampled matrix, in a cell and outside one.
- `brm_description` writes a cell's matrix power and matrix exponential as it
  does outside a cell.

## 0.3.13

- `name = constant(expr)` is evaluated once, when the data is bound
  (`builder(df)`), and the model and every backend built from it hold that
  value. Before, binding and each backend evaluated `expr` again, so an `expr`
  that is random or reads changing state gave `SBBRMI` and `RKBRMI` other values
  than the model, and an expensive one ran several times (snag
  `constant-expr-is-6beda64b`).
  - A frozen `reprocess` and `brm_fitted_state` evaluate nothing and keep the
    fitted value. `reprocess(...; freeze_constants=false)` evaluates `expr` once
    on the new data; it used to evaluate it twice.
  - A change made to a data column in place, or to a function `expr` calls,
    after `builder(df)` no longer reaches the constant: bind the data again. An
    `expr` that fails is still reported by the backend, with the same message.
  - Two places still compute `expr` themselves, so it must depend on its inputs
    alone there: `RKBRMI`'s graph, where a data-only assignment reads the
    constant, and each backend for a constant declared inside a component.

## 0.3.12

- Both backends now use non-centred, log-space stick breaking for a simplex
  such as `theta ~ Dirichlet(K, a)` inside an `@plate` when the model samples
  `a`. Computing the density and Jacobian together keeps the target finite
  even when a tiny weight rounds to zero. SBBRMI also handles a sampled
  vector concentration such as `alpha .* beta`. RKBRMI still needs the
  simplex width to follow from data.
- Cells, draws and `brm_start` still use simplex weights. Data-only
  concentrations keep their existing coordinates.
- RKBRMI exports cells with a learned scalar concentration to JAX, including
  gradients with respect to the concentration and stick coordinates. BRM now
  requires ReparametrizableDistributions 0.3.2 for its JAX translation of
  `dirichlet_log_simplex!`.
- **Breaking:** The unconstrained coordinates change for cells with sampled
  concentrations. Use the version that made the fit to resume checkpoints
  or replay stored unconstrained draws and fitted states.

## 0.3.11

- Data-free replay (`RKBRMI(brmi, state)`) now recognizes 0.2.x → 0.3 explicit
  Julia-syntax declarations for models containing inline component calls
  printed without parentheses (`lhs ~ function name(...) ... end(args...)`),
  such as component collections (`for record in records`).
  `_rk_parse_declaration` wraps unparenthesized `function ... end(...)` calls
  for parsing without changing `_brm_declaration_text` or existing declaration
  digests, and `_rk_explicit_call_match` compares inline `function` callees
  directionally so explicit 0.3 updates inside component bodies also replay
  while keeping signature, argument, and directionality refusals intact.

## 0.3.10

- `cpp_entry(rk; want=:data, ...)`, `cpp_source(rk; want=:data, ...)`,
  `cpp_r_bindings(rk; ...)`, `cpp_wasm_bindings(rk; ...)` and
  `entry_kernel(rk; want=:data, ...)` on an `RKBRMI` now treat RKPPL's default
  empty `gradient=()` (as well as `gradient=nothing`) and empty `have=()` (or
  `have=nothing`) as no-ops and drop them before forwarding to
  `ReactiveKernels`, while continuing to refuse non-empty `gradient=` or
  `have=` cuts on the first-fit data entry.

## 0.3.9

- **Breaking:** `primary_censored` and `double_interval_censored` now declare
  `brm_distribution_type` (`PrimaryCensored` and `DoubleIntervalCensored`) and
  follow BRM 0.3's dotted law syntax. Write one law per row with `.~` and
  dotted constructors, passing row-varying `double_interval_censored` slots
  positionally in keyword order `(dist, primary_event, lower, upper, interval)`
  with `nothing` for omitted slots (`primary_event = nothing` defaults to
  `Uniform(0, 1)`) and trailing scalar slots kept as keywords, e.g.
  `delay .~ primary_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow))`,
  `delay .~ double_interval_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow), nothing, obs_time; interval=1.0)`,
  or `delay .~ double_interval_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow), nothing, obs_time, swindow)`.
  Undotted vector observations and row-varying keywords under broadcast are
  refused at build time with the explicit spelling named.
- `double_interval_censored` gains plain Julia positional methods matching
  `(dist, primary_event[, lower[, upper[, interval]]]; ...)` so broadcast calls
  run directly in Julia as well as inside `@brm`, with identical log densities
  and gradients on both SBBRMI and RKBRMI.
- `tools/explicit_syntax.jl` rewrites undotted/keyword `primary_censored` and
  `double_interval_censored` statements (promoting row-varying keywords to
  positional slots while preserving trailing scalar keywords), and
  `RKBRMI(brmi, state)` data-free replay accepts explicit dotted/positional
  reporting-delay declarations against fitted states exported under the earlier
  undotted/keyword spelling.

## 0.3.8

- `brm_description` describes the matrix power `M ^ 2`, the matrix exponential
  `exp(M)` and a product of three or more matrices, `A * B * C`, in a
  model-scope value. Each was a coverage gap named `_BRMJuliaCall`, which no
  hook could fill. The power and the exponential are written
  `\operatorname{pow}_{\mathrm{matrix}}` and `\operatorname{exp}_{\mathrm{matrix}}`,
  apart from `M .^ 2` and `exp.(M)`, and a sentence, in English and German, says
  what each of the three is. The component's `callable` is the function and its
  `keywords` hold `whole_array=true`, so a hook for `exp` can tell the two calls
  apart.

## 0.3.7

- `entry_data(rk; derived=false)`, `entry_kernel(rk; want=:data)`,
  `cpp_entry(rk; want=:data)`, `cpp_source(rk; want=:data)`,
  `cpp_r_bindings(rk; ...)` and `cpp_wasm_bindings(rk; ...)` on an `RKBRMI`
  provide first-fit C++ data preparation from the `@brm` declaration's own data
  fields. The combined `:data` entry derives BRM's internal lowered inputs
  (declared vector/matrix extents, HSGP modes, `cov_by` codes and kernel
  tables, fixed domains, anchors, `rows=` masks, fit-role twins, prior arrays
  and linear-predictor design matrices) together with ReactiveKernelsPPL's
  `:data` outputs in one call, returning a named record that feeds the
  unchanged `:sampler` and quantity entries directly in Julia, R and
  WebAssembly. Pass `replay=true` (or call RKPPL's `(rk.model, rk_bound_plan(rk))`
  methods directly) for frozen-setting replay. Models whose first-fit
  preparation depends on host-only constructs (such as Julia-fitted factor or
  monotonic level tables) refuse loudly at export time.

## 0.3.6

- `WarmupHMC.adaptive_warmup_mcmc` and `completion_warmup_mcmc` with
  `scale_centering = true` now run on the problem `adaptive_centering_problem`
  returns. Before, WarmupHMC refused it before any chain started, because the
  problem carries BRM's own candidate scoring. Requires WarmupHMC 0.3.43 or
  later, which is now the compat floor. The scoring plan accepts a cell source
  that is a `ScaleCentered` midpoint and scores `ScaleCentered` candidates. It
  evaluates each at the cell's own log-scale with `WarmupHMC.centering_at`,
  the formula the map applies. For a cell that reads no other cell and that no
  other cell reads, such as a level of a one-term block without nested terms,
  the score equals WarmupHMC's own score. In a correlated block, a cell's score
  still uses no other cell's control.
  This holds for random-effect, R2D2, HSGP basis and level, car, cdar
  innovation and scalar cells. BRM scores runs without `scale_centering` as
  before.
  Window-selection wrappers (`ranef_order = :learned` with a correlated block,
  sampled totals, `s2z_rule = :fisher`) are still refused by WarmupHMC. Their
  rule chooses every cell's control itself, so no per-cell midpoint reaches
  it.
- The raised WarmupHMC floor changes seeded runs. Since WarmupHMC 0.3.42, a
  random start runs four Pathfinder paths per chain and keeps the best;
  `pathfinder_paths = 1` restores one path. Since 0.3.40,
  `centering_schedule = :continuous` estimates its controls differently.

## 0.3.5

- A list of vectors in a model-scope value, `[a, b]`, holds those vectors on
  RKBRMI, as in Julia. RKBRMI wrote it as `vcat.(a, b)`, one short vector per
  row, when an entry read a data column. `reduce(vcat, [a, b])`,
  `reduce(hcat, [a, b])` and `stack([a, b])` then had the entries in another
  order, so the log density and its gradient were wrong with no error;
  `sum([a, b])` and `parts = [a, b]` with `parts[1]` failed when evaluated.
  **Refit** a model on RKBRMI that computes with such a list. `vcat(a, b)`, a
  comprehension and a list of numbers were right and are unchanged.
- SBBRMI refuses a list of vectors when the model is built, and names the list.
  Stan's `[a, b]` holds numbers, so such a model failed later, in StanBlocks or
  the C++ compiler.
- The law alone says whether the rows of a mixture share its weights on RKBRMI:
  `MixtureModel(laws, [1 - w, w])` and `Ref([1 - w, w])` are one list for all
  rows, and `vcat.(1 .- w, w)` is one per row. This makes four cases run that
  failed or gave `-Inf`: one number `w` computed from a data column
  (`w = 1 / (1 + exp(-b * sum(x)))`), an intercept-only predictor
  (`logit(w) ~ 1`), per-row weights computed from a declared vector alone, and
  per-row weights of a mixture inside `censored.(...)`. Row-varying weights
  that ran before give the same densities.
- A fitted state saved by an earlier version still replays when its list holds
  numbers. One whose list holds vectors is refused, because it was fitted to
  the other order: refit and export it again.

## 0.3.4

- `tools/syntax_harvest.jl` names every `@brm` block the harvested files write
  but never build, with file and line, and counts the built ones. Such a model
  cannot be in the report: a file that only defines `model(data) = @brm data
  begin ... end` builds nothing. Harvest a small file that includes it and
  calls `model` with its data.

## 0.3.3

- A deprecated `kernel(...) do` cell takes the dotted laws a `@plate for` cell
  takes. `yy .~ Normal.(mu, sigma)` is one law per entry of `yy`, on SBBRMI and
  RKBRMI, and gives the model `yy ~ Normal(mu, sigma)` gives there. The dots
  also work for a cell's latents, its declared vectors (`z[1:n] .~ …`) and its
  `@scan` statements, and in `kernel(slices -> …, args...)`.
  - **Check fits made on RKBRMI from such a cell.** 0.3.0 did not read the
    dotted statement as an observation. SBBRMI stopped with "this `@brm`
    declares no observation". RKBRMI built the prior program without a warning,
    although the response was bound: its log density had no coordinates and no
    likelihood.
  - `yy .~ Normal(mu, sigma)`, a keyword in a dotted law and a joint family
    (`yy .~ MvNormal.(…)`) are refused with the message a plate gives.
  - An undotted law keeps applying to each entry in this deprecated spelling.
    `@plate for` stays the spelling to write; its cells follow Julia.

## 0.3.2

- `brm_description` describes a dotted call at model scope, `g = f.(a .* x)`, as
  the function `f` it applies to each entry, as it already did in a `@plate`
  cell. Only functions BRM gives its own entrywise node by their plain name,
  such as `exp.(v)` and `logistic.(v)`, were described. StanBlocks' `inv_logit`,
  a qualified name (`LogExpFunctions.logistic.(v)`), an alias and a model's own
  function were a coverage gap named `_BRMBroadcastCall`, which no hook for `f`
  could fill. The component's `callable` is now `f` and its `keywords` hold
  `broadcast=true`; a function without a description is a gap named `f`.
- A dotted function of a whole array, such as `sum.(v)`, is a coverage gap
  written with its dot, at model scope and in a cell. A cell's was reported as
  described by the undotted function's description, which is of another value.
- A cell's dotted call of a model's own function no longer shows
  `broadcast=true` as a keyword in its equation.

## 0.3.1

- Data-free replay (`RKBRMI(brmi, state)`) now recognizes full 0.2.x → 0.3.0
  explicit-syntax declarations and emitted programs (snag
  `explicit-declara-abf5ea13`):
  - `_rk_explicit_declaration` compares parsed ASTs directionally instead of
    walking raw tokens, recognizing left-nested `+`/`*` chains (including
    parenthesized and mixed dotted/undotted forms), positional per-entry
    bounds (`censored`, `truncated`, `restricted`, `interval_censored`,
    `coarsened`, and `Ordinal` `discrimination` in 3- and 4-argument forms),
    `Ref(...)` shared arguments, `MixtureModel` `vcat.(...)` / typed column
    vectors / tuples, postfix `'` for `adjoint(...)`, resugared `@plate` cell
    bijections (`shares` and `simplex`), declared vector priors, and
    `#generated` callable placeholders, while continuing to refuse reversed dot
    removal, arbitrary user-helper broadcasts, changed bounds, and literal or
    callee changes.
  - Emitted program comparison recognizes 0.2.x n-ary `.+(...)` / `.*(...)`
    against 0.3 left-nested `(a .+ b) .+ c` / `(a .* b) .* c` (in model-scope
    statements and component definitions) and BRM's exact 0.2.x
    `stan_add`/`stan_sub` cell kernels against `+`/`-` and `.+`/`.-` (including
    mixed cells containing both already-dotted and newly-dotted operators),
    while refusing tampered kernel bodies, unused definitions, or altered
    associativity.
  - Broadcast `vcat.(...)` with no keywords emits bare `vcat.` instead of
    binding a fresh `vcat_` callable, matching 0.2.x mixture-weight programs.

## 0.3.0

- **Breaking:** model code follows Julia, and nothing else (user decisions
  `0qvzfus` and `020nslb`). Outside a predictor formula, an undotted operator
  or function call means what Julia makes of it for its operands, a dotted one
  broadcasts as in Julia, and a law is one law with one draw. A form Julia
  rejects is refused when the model is built, with a message that names each
  statement, its line and its explicit spelling. Nothing is reinterpreted, and
  there is no warning phase. Predictor formulas (`mu ~ 1 + x * z + (1 | g)`,
  `log(sigma) ~ 1 + x`) keep their formula meaning.
  - One law per entry is `y .~ Normal.(mu, sigma)`. `y ~ Normal(mu, sigma)`
    with a vector `y` or `mu` is refused: Julia has no `Normal` of a vector,
    and one draw of a `Normal` is a number. This holds for every univariate
    family and for the wrappers `truncated`, `censored`, `weighted`,
    `interval_censored` and `coarsened`
    (`y .~ truncated.(Normal.(mu, sigma); lower=0.0)`), for a response with
    missing entries (`mi(y) .~ Normal.(mu, sigma)`), and for several responses
    at once (`(y, z) .~ Normal.(mu, 1)`). A bound that differs by entry is an
    argument, because Julia's broadcast passes a keyword whole:
    `y .~ censored.(Normal.(mu, sigma), lloq, nothing)`, the same for
    `truncated`, `y .~ interval_censored.(Normal.(mu, sigma), upper)` and
    `y_min .~ coarsened.(Ordinal.(Cumulative(), ProbitLink(), eta), y_max)`.
    When BRM estimates ordinal thresholds and discrimination varies by row,
    replace `discrimination=disc` with a fifth argument
    (`y .~ Ordinal.(Cumulative(), ProbitLink(), eta, nothing, disc)`).
    The fourth argument `nothing` requests estimated thresholds. Use
    `Ref(cuts)` there for a shared vector of supplied thresholds.
    A shared scalar can stay a keyword.
    `Ref(arg)` passes an argument whole to every entry's law
    (`b .~ Categorical.(Ref(p))`), and an undotted law under `.~` is one law
    every entry is drawn from (`b .~ Categorical(p)`). For a probability
    vector `p`, BRM refuses `b .~ Categorical.(p)` even when the number of
    observations equals the number of categories. That broadcast passes
    just one probability to each call. A mixture whose
    components differ by entry lists each entry's laws with `vcat.`:
    `y .~ MixtureModel.(vcat.(Normal.(mu1, s), Normal.(mu2, s)), Ref(w))`; one
    whose components are the same for every entry is
    `y .~ MixtureModel([Normal(0, 1), Normal(3, 1)], w)`. Weights that
    differ by entry are each entry's list, `vcat.`, and the components every
    entry shares are passed whole:
    `y .~ MixtureModel.(Ref([Normal(0, 1), Normal(2, 1)]), vcat.(1 .- w, w))`,
    or `probabilities = vcat.(1 .- w, w)` and then
    `y .~ MixtureModel.(Ref([...]), probabilities)`. Julia's `MixtureModel`
    takes a vector of components and one number per component as its weights,
    so the 0.2.x per-row weights `MixtureModel(comps, [1 - w, w])` and a
    mixture of tuples, `MixtureModel((A, B), (1 - w, w))`, are refused with
    that spelling. SBBRMI reads `vcat.(...)` weights written in the law; a
    named list per entry is RKBRMI's only (StanBlocks has no per-entry list as
    a value). A law of no arguments is the one law every entry is drawn from:
    `y .~ Arcsine()`.
  - A call Julia has no method for is refused, naming its dotted spelling:
    `v + 1`, `v * w`, `v ^ 2`, `exp(v)`, `abs(v)` on vectors become
    `v .+ 1`, `v .* w`, `v .^ 2`, `exp.(v)`, `abs.(v)`. 0.2.x applied these to
    each entry.
  - A call Julia defines on whole arrays is that call: `M ^ 2` and `exp(M)` of
    a square matrix, `v / w` of two vectors and `v == w` (one `Bool`). 0.2.x
    applied these to each entry. RKBRMI refuses such a call over a sampled
    value that it has no derivative for (`exp(M)`, `sqrt(M)`, `M / N`).
  - Generator ranges separated by commas all read the enclosing scope.
    In `[i + j for i in 1:2, j in 1:i]` with data `i = 3`, the result is
    a 2 × 3 matrix. A second `for` introduces a nested scope, so
    `[i + j for i in 1:2 for j in 1:i]` reads the loop variable in `1:i`.
  - `@plate for` cells follow the same rule, evaluated on the first cell when
    the model is built: `cells[i] = a + paths[i]` with a vector `paths[i]` is
    refused (`a .+ paths[i]`), and so is `obs[i] ~ Normal(mu, sigma)` over a
    vector `obs[i]` (`obs[i] .~ Normal.(mu, sigma)`). A cell's `+` and `-` are
    Julia's: RKBRMI no longer emits Stan's scalar-with-array `stan_add` and
    `stan_sub` for them. Per-entry bounds in a plate take the same positional
    form as in the model, for example
    `y[i] .~ censored.(Normal.(pred[i], 0.8), lo[i], hi[i])`.
    Dot a nested law when it varies within the cell, as in
    `y[i] .~ LocationScale.(loc, scale, TDist.(nu .* w[i]))` or
    `y[i] .~ weighted.(Normal.(loc, scale), fweights(n[i]))`.
    A shared Student-t base stays `TDist(nu)` for scalar `nu`.
  - If each plate cell writes a vector `loc[i]`, then `Normal.(loc, sigma)`
    passes a vector to each constructor. For grouped observations, put
    `y[i] .~ Normal.(loc[i], sigma)` in the same plate or a second plate
    over the groups. For a flat response in group order, use
    `y .~ Normal.(reduce(vcat, loc), sigma)`. Empty groups keep their
    place in the grouped response and contribute no entries to the flat one.
  - To replay a 0.2.x fitted state, add the required broadcast dots to the
    original declaration. BRM checks the entire emitted program, including
    older spellings of cell addition and subtraction, before accepting it.
    A new export records the explicit declaration and the current program.
  - Binding a declaration for inspection defers calls to user helpers in
    the syntax check. The backend checks the surrounding expression when
    the helper's result is available.
  - A latent through `shares` has an entry per entry of its law's arguments,
    so its law is one law per entry, written dotted, with the typed left-hand
    side as before: `T::shares(total[i]) .~ LogNormal.(log.(mu[i]), 0.5)`.
    The same holds for a completion with group totals,
    `mi(v)::shares(tot, rows) .~ LogNormal.(mu, sigma)`. The undotted `~` of
    either is refused with that spelling. For a varying lower bound, write
    `T::shares(total[i]) .~ truncated.(LogNormal.(loc[i], s), lo[i], nothing)`.
    The last argument leaves the upper end open. Use `restricted.` in place
    of `truncated.` to omit the truncation normalizer. In 0.2.x the dotted spellings
    stopped when the model or its RKBRMI backend was built, and the syntax
    pass did not read the rest of a cell with a `shares` latent. A model and
    its messages print both forms as written, not as BRM's internal
    keywords. A message of `brm_nlme_view` that suggests moving a cell's
    location out of its law now writes the rewrite as
    `d .~ Normal.(loc[i], s)`.
  - A value read from `constant(expr)` is read with the constant's value, so
    `t_loc = constant(median(y))` then `t_loc + mu` is refused
    (`t_loc .+ mu`).
  - The statements of a component, `@brm function f(x) ... return value
    end`, follow the same rule when a backend expands the component. A
    message about one of them, or about the value returned, names its file
    and line. A call written twice in one statement is listed once.
  - A product in a dotted law, `m .~ Normal.(b * x, 1)`, is described as a
    product: `brm_description` is complete for it.
  - The one-time warning of 0.2.556 for a bare `*` whose meaning changed is
    removed.
- A matrix and a vector broadcast against one another as in Julia on SBBRMI
  too: `X .* v'` repeats the row `v'` for each row of `X`, and `X .+ v` repeats
  the column `v` for each column. SBBRMI hands StanBlocks a dotted `+`, `-` or
  `^` as written, and BRM requires StanBlocks 0.2.101, which writes the
  repetition out (`rep_matrix`). Before, both stopped when the Stan program
  was traced ("tracetype not defined for (::matrix .* ::row_vector)"). A
  dotted power is Stan's `.^`. A model prints `v'` and a literal of model
  values, `[b, c]`, as they were written.
- A single number in a dotted law, such as the shared lower bound `lo` in
  `mi(x)::shares(total, rows) .~ truncated.(LogNormal.(mu, sigma), lo, nothing)`,
  is one input for every entry. The backends no longer gather it by row.
- A frozen `reprocess` keeps a shared scalar prior input such as that `lo`
  whether the new data repeat or omit it, and refuses a changed value (rebuild
  with `freeze_constants=false`). With `completions = :noncentered`, RKBRMI
  previously accepted the changed value silently. The completion's density
  terms, like a `car_units` field's unit terms, are observed through
  placeholder data, and the frozen check counted those placeholders as
  responses, also inside the submodel they are passed to. A checkpoint of such
  a model now also records the prior inputs those terms read.
- Every dotted operator broadcasts the operator it dots: `.%`, `.==`, `.!=`,
  `.<`, `.<=`, `.>`, `.>=` and `.!` join `.*`, `./`, `.+`, `.-` and `.^`. A
  model prints its dotted operators, calls and laws as they were written.
- The web formula editor accepts per-entry statements such as
  `y1 .~ Normal.(loc, err)` and nested broadcasts such as `exp.(log_rate)`.
  Calls still require a bare, approved function name. Model statements
  belong at the top level of the formula.
- Migrating 0.2.x model code: `BRM_SYNTAX_REPORT=<file>` makes every model
  built in the process append one tab-separated line per statement to
  `<file>`: the kind (`refused`, `law`, `meaning` for a whole-array call 0.2.x
  read by entry, `unread` for a call whose operand shapes could not be
  learned), the source file and line, the statement's name, the call or
  statement as written, its explicit spelling and the reason; a refused model
  is still refused. `julia tools/syntax_harvest.jl FILES...` reports the
  models it reaches. Rerun after correcting an error that prevented a later
  model in the same function from running. The command
  `julia tools/explicit_syntax.jl <file>` writes the explicit spellings into
  the sources (`--dry-run` lists the changes) and names the statements it
  could not place. The header of `tools/explicit_syntax.jl` has the commands.

## 0.2.590

- A `@plate` cell's `inv_logit`, the Stan spelling RKBRMI accepts, now runs
  as the logistic on RKBRMI also when the cell's module binds StanBlocks' own
  `inv_logit` (`using StanBlocks: inv_logit`, or a qualified
  `StanBlocks.inv_logit`). Before, RKBRMI built a program calling StanBlocks'
  builtin, which has no Julia method, and its first density evaluation threw
  `MethodError: no method matching inv_logit(::Float64)`. An unbound
  `inv_logit` and a caller's own function named `inv_logit` are unchanged, and
  so is SBBRMI's Stan program.

## 0.2.589

- `hsgp(x...; cov = cov_by(code, K1, K2, …))` chooses the term's kernel from
  data: the integer `code` (a data field, or `constant(expr)`) in `1:K`
  selects one of the listed literal kernels (`:exp_quad`, `:matern12`,
  `:matern32`, `:matern52`, `:periodic`; `:exponential` names `:matern12`).
  One RKBRMI program and one Stan program serve every code, and at each code
  the term has the literal kernel's density, gradient and length-scale floor.
  Without `:periodic` in the list the term takes every Matérn option except
  `centeredness=` and `cor = multigroup(...)`. With `:periodic` it needs one
  raw-data isotropic axis and `period=` (plus `c=`, default 1.5, or
  `domain=`, for the sine kernels), and refuses `by=`, `orthogonal_to=`,
  `extrapolate=`, hyper-predictors and `centeredness=`. A frozen replay keeps
  the fitted code. `cov_by` is exported.
- `hsgp(...; k = 0)` (on any axis) leaves the basis empty: the term adds zero,
  its length-scale floor is 0, and its `sd(...)` and `length_scale(...)` stay
  in the model, informed by their priors alone. A `k` read from data emits one
  program for every value, `0` and `1` included, so it switches the term off
  without another program. A term whose `k` is a literal positive number
  emits the program it did before.

## 0.2.588

- Bare `*` between a value built from `@plate` outputs (or declared below the
  product) and a vector is now decided once the model is finished, as for
  any other operand: Julia's matrix product when that value is a matrix,
  for example `stack(cells) * exp.(w)` (3 × 2 times 2 entries gives 3
  entries). Up to 0.2.587 the builder made it the entrywise `*` before the
  shape was known, so a non-square matrix failed at the first evaluation with
  `DimensionMismatch` and a square one silently broadcast; the square case
  now warns once that earlier releases broadcast it. A product with a scalar
  that only a call reveals (`sum(w) * M`) scales the matrix instead of being
  refused.

## 0.2.587

- `rk_centering_cells` now exports random-effect blocks whose `r2d2` prior
  also covers population coefficients, with or without categorical contrasts.
  The chart uses the same coefficients as `adaptive_centering_cells` even
  when they occupy only part of the sampled vector, including designs of
  matrix columns. Record-member blocks read the same coefficients, but an
  `r2d2` prior inside a record member does not lower to ReactiveKernels yet.

## 0.2.586

- `rk_centering_cells(rk)` now supports end-to-end Python/JAX export
  (`jax_source(c.model, c.plan; cells = c.cells)`) for record-member HSGP
  basis-weight chart cells (ungrouped and grouped `by = g`, shared basis count
  across members, including `extrapolate = :clamp`, `anchor`, and bounded
  length-scales) and record-member random-effect chart cells (Gaussian
  intercept, uncorrelated `||` blocks with per-member joint population
  projections, zero-location correlated LKJ blocks, Student-t mixing weights,
  known constant scales, bounded scales, and coexistence with top-level chart
  cells). Per-member level-table zero templates are hoisted into data-only
  definitions with explicit `(G, K)` shapes and row-broadcast endpoints use
  `transpose(...)` instead of `reshape(..., 1, :)` so string-valued level
  tables stay in `prepare_data` and JAX receives unpacked `(N, max_G, K)`
  plate endpoints. Requires ReactiveKernels 0.1.704 or later.

## 0.2.585

- `rk_centering_cells(rk)` now charts HSGP basis weights whose amplitude or
  length scale is a model value, including record members and groups sharing
  a scale. It reads the model's spectral scales and lists unsafe dependencies
  in `skipped`. Native adaptive centering and its checkpoint order are unchanged.
- **Breaking:** Use `design[key].effects` for packed model coordinate indices.
  Each entry of `design[key].rows` is a native cell number or `nothing` when
  only the chart has this weight. A skipped entry has an `effect` coordinate
  and uses `nothing` for `cell` and `block` when it has no native row.

## 0.2.584

- `rk_bound_data(rk, source)` now supplies the correct values when JAX
  renames a submodel field or a generated input. This includes data-only
  vectors returned by collection members on a fit or replay. The native
  binding keeps its Julia names. Requires ReactiveKernels 0.1.691 or later.

## 0.2.583

- `rk_centering_cells(rk)` now charts record-member HSGP basis weights
  (ungrouped and grouped `by = g`, with `coupled = true`) and record-member
  random-effect blocks (Gaussian or Student-t, single-term or correlated,
  with member-local population projections and scale expressions) inside a
  component plate (`curves[e.id] ~ component(e)`), emitting one plate-scoped
  chart cell per member latent over its packed draws in plate-then-column
  order. Requires ReactiveKernelsPPL 0.1.411 or later.

## 0.2.582

- RKBRMI's JAX modules compute each `car` row's position from its area
  label and the fitted graph's node labels in `prepare_data`. The BYM2
  mixing weight now has a finite gradient on graphs with islands. Each
  island keeps only its unstructured effect. The statistical model and
  coordinates are unchanged. The emitted program has changed, so regenerate
  older modules and start a fresh fit when changing versions. Resume existing
  checkpoints with their original version.

## 0.2.581

- For `rw(week)` with numeric labels, the RKBRMI C++ data entry now
  computes the fitted step count, nested innovation indices, observation
  positions and sorted labels from the raw inputs. R and WebAssembly can
  pass the results directly to the sampler. One fitted week gives one
  empty row of indices. This requires ReactiveKernels 0.1.689 or later.

## 0.2.580

- **Breaking (wrapper default):** `adaptive_centering_problem` samples each
  `cdar` walk in level-path coordinates (`cdar_coordinates = :level`, the new
  default; decision `08pzxwi`). In a panel the data pin the sum of the
  intercept, the groups' common effect and the walk, not each piece; per-group
  innovation cells could not follow that shared level as persistence and scale
  moved. A fixed map now samples, per path group, the absolute level
  `m + state[t]` (`m` the predictor's population and common group effects,
  projected on the group's rows), reflects each random-effect block with an
  intercept margin on the walk's predictor into one fixed common coordinate and
  adapted standardized contrasts, and shifts the walk's scale coordinate to the
  innovation SD `sigma * sqrt(1 - rho^2)`. WarmupHMC's own `MarkovChain`
  adaptation then moves each state between the level path (`c = 1`, the start)
  and its standardized innovations (`c = 0`), behind
  `WarmupHMC.ComposedReparametrization`. The model, its authored priors (on the
  marginal `sigma`) and the returned draws' coordinates are unchanged. On RKBRMI
  `fields = true` still activates field centering.
  - `centeredness` takes the pair cells' values, then one per walk state (path,
    group, step); `:midpoint` starts only the random-effect pairs halfway.
    `adaptive_centering_controls` reports the pair rows (a common block's
    contrasts as `level = (:contrast, i)`, target 0), then one `:cdar` row per
    walk state (target 1).
  - A zero-start `rw` walk on the walk's predictor, and `ranef_order = :learned`
    with a correlated block, adapt in an earlier stage of a
    `WarmupHMC.OrderedReparametrization` that the level chains read at model
    values (the learned order as a `WarmupHMC.AdaptiveStage`).
  - Warm-up also refits each state's `MarkovChain` regression weight `phi`
    (starting at `1 - c`). Checkpoints carry it; the controls report and
    `centeredness` carry `c`.
  - `cdar_coordinates = :innovations` keeps the previous per-innovation cells,
    their controls and their checkpoints. A checkpoint resumes only under the
    frame that wrote it; the other frame raises an `ArgumentError` before
    sampling, so resume a checkpoint written before this release with
    `cdar_coordinates = :innovations`.
  - A population coefficient of the walk's predictor that the level location
    cannot project raises, naming `cdar_coordinates = :innovations`. A
    predictor read only inside a `@plate` likelihood is projected on the
    walk's rows. A known marginal SD (`sd(mu, cdar(t)) = value`) is still
    refused under either frame.
  - `adaptive_centering_cells` takes the same `cdar_coordinates` keyword. The
    level frame has no plain-data description, so a model with `cdar` walks
    (an RKBRMI's under `fields = true`) raises under the default and names
    `cdar_coordinates = :innovations`; pass it to both functions to describe and
    build the per-innovation map, as callers that rebuild the wrapper's map
    from these rows (ReactiveKernelMethods' BRM export) must. Models without
    `cdar` walks are unaffected. `rk_centering_cells` reads the per-innovation
    rows.
  - Requires WarmupHMC 0.3.39 (ordered adaptive stages).

## 0.2.579

- On RKBRMI a sampled parameter's prior argument or `truncated` bound may call
  any function, as Julia reads it: `z[1:n] .~ Normal.(0.0, tau + eps())`,
  `LogNormal(log(f(tau)), 0.5)` with a caller's own `f`. A live argument (one
  reading a sampled value, an assignment or a data scalar) keeps the call in
  the program as written, which binds the function as it binds a value-route
  call; an argument of literals only is still its number. Earlier a call to
  anything but the arithmetic and elementwise math functions was refused
  ("parameter `y` prior calls `eps`; slice 1 admits {…} only"). A prior-median
  start (`brm_start(rk, inits; base=:prior_median)`) evaluates the same calls.
  Checked against plain-Julia densities and finite-difference gradients by
  `test/rk_prior_spellings.jl`.

## 0.2.578

- `rk_centering_cells(rk::RKBRMI)` now covers random slopes on named model
  values. For example, with `w = exp.(a)`, the intercept and slope in
  `mu ~ 1 + w + (1 + w | g)` centre on their population coefficients at
  every level. A term without a matching unbounded coefficient centres on
  zero. The chart keeps the model value out of its endpoints, so `a` can
  have charted effects of its own.

## 0.2.577

- When you omit a response, RKBRMI now accepts scale and correlation priors
  for random-effect blocks used only by that response. Those blocks add no
  fitted parameters. Unknown block names still raise an error.

## 0.2.576

- On RKBRMI, `adaptive_centering_cells` now includes grouped and ungrouped
  HSGP basis weights and random effects in a record component such as
  `curves[e.id] ~ trend(e)`. Each member uses its own fitted basis, scale
  coordinates, grouping levels and population coefficients. The RK chart
  bridge lists each of these rows in `rk_centering_cells(rk).skipped` with
  the plate restriction in ReactiveKernelsPPL instead of omitting them.

## 0.2.575

- RKBRMI now reads all comma-separated generator ranges in their enclosing
  scope. In `[i+j for i in 1:2, j in 1:i]` with data `i=3`, the result is
  a 2 × 3 matrix. In a plate, a later range could silently read a single
  entry of a vector and change the likelihood. Refit affected models.
- EpiRenewal on RKBRMI now checks the patch count before flattening a
  matrix, as Stan already does. Supply one history column or seed per patch.
  A matrix of redistribution shares also needs one column per patch. For a
  delay with no history, omit `past` or pass a `0 × P` matrix.

## 0.2.574

- EpiRenewal's `convolve_delays(a, b)` returns the daily distribution of the
  sum of two independent delays. The first lags add. A positive `D` keeps
  the first `D` entries and renormalises them. The default returns all
  `length(a) + length(b) - 1` masses. Both SBBRMI and RKBRMI differentiate
  through both inputs.
- A model that names `convolve_delays`' result needs StanBlocks 0.2.102, which
  evaluates its size `D > 0 ? D : A + B - 1` in `stan_descriptor`. The
  EpiRenewal project and the test environment raise their StanBlocks floor to
  0.2.102 and pin its `devibe` merge `e8750dd23b1d`.

## 0.2.573

- In an `@plate` cell, SBBRMI now reads `M[idx[i], :]` as a vector when
  `idx[i]` is an integer from data. This matches Julia and RKBRMI even
  when the indices repeat or reorder rows. A literal row such as `M[2, :]`
  also gives a vector. Selecting rows with an index vector keeps a matrix.

## 0.2.572

- `rk_centering_cells(rk::RKBRMI)` covers the basis weights of a grouped HSGP
  term, `hsgp(x; by = g)` whose levels share its `sd` and length scale. The
  term's weights are one latent, levels × basis functions (`hsgp_x.z`),
  and become one cell over it: location 0, a levels × basis-functions log
  scale whose every level row is the log of the term's spectral scales (with
  the map's smooth floor), target 0 and `coupled=true`, as an ungrouped term's.
  Earlier releases listed every such row in `skipped` ("a grouped (`by`) term:
  one latent holds every level's basis weights"). The term's `design` entry
  gains `group` (its `by` column) and `levels` (its fitted level table, the
  value that sizes the log scale); both are `nothing` for an ungrouped term.
  Grouped terms whose levels are correlated (`cor =`) or scaled per level (a
  hyper-predictor) have level cells under `hsgp_levels = true`, which are still
  skipped. HSGP terms inside a record member's component (`curves[e.id] ~ f(e)`)
  have no rows in `adaptive_centering_cells`, so they still get no cell and no
  `skipped` entry.

## 0.2.571

- A `@scan begin … end` block can be a statement of the `@brm` block itself,
  for a model with one series: seeds fill the first entries by literal index
  (`stock[1] = mu[1]`), one `for t in …` loop steps the rest, and every array
  the block writes at an index is afterwards a model value of that name,
  read like an assignment's (`y ~ Poisson(stock)`). Its seeds and steps
  assign with `=`; bare `=` locals of the loop stay step locals. Both
  backends emit the block as written, once: SBBRMI as a SLIC `@scan` (the
  carried arrays become transformed parameters or generated quantities),
  RKBRMI as an RKPPL `@scan` at model scope. `show` prints it as written.
  Before, the statement failed with `Don't know how to handle parse!(@scan …)`.
- A model-scope `@scan` with a `~` seed or step is refused with its reason (a
  sampled state or observed series at model scope has no BRM declaration and
  coordinate bookkeeping yet); a `@plate for` cell's `@scan` takes `~`.
- On RKBRMI, a Poisson, Bernoulli or Binomial response reads the carried
  array on its value scale. This relies on the fix in ReactiveKernelsPPL
  0.1.401 (snag `rkppl-linked-fam-7ae83008`), included in BRM's floor of
  0.1.402.
- On SBBRMI a block seeded from literals or data whose steps read parameters
  is a transformed parameter (StanBlocks 0.2.98, within BRM's 0.2.100 floor).

## 0.2.570

- On RKBRMI, a response can use `sum(series)` across `@plate` cells when
  each series starts from a cell latent with a sampled scale. The scale can
  enter the latent's prior or multiply the latent in the `@scan` seed.
  This requires ReactiveKernelsPPL 0.1.404 or later.

## 0.2.569

- On SBBRMI and RKBRMI, `@plate for i in axes(M, 1)` runs once per row
  of a data or model matrix. The cell can read `M[i, :]` as a vector.

## 0.2.568

- RKBRMI now requires ReactiveKernels 0.1.672. Its C++ entries accept nested
  numerical inputs and ranges, including the row indices of an `rw(week)`
  term and a range-valued response. The same compiled library works for
  one week (no innovations) and multiple weeks without changing the model.
  Static gradients through these inputs require an LLVM 21 Enzyme plugin
  built from libEnzyme `f9225657` or later. The test environment pins
  ReactiveKernels `306f13e34` and its dependency Treebars 0.1.14 (`36a24268`).

## 0.2.567

- An `@plate` cell can read both `v[i]` and the whole vector `v`. In
  `v[i] + sum(v)`, RKBRMI previously summed just the current entry and
  SBBRMI failed to compile. Both now sum the full vector. Reading
  `mu[other[i]]` alongside `mu[i]` also indexes the full predictor.

## 0.2.566

- On RKBRMI, an `@plate for i in eachindex(x)` cell that reads one entry of a
  matrix at the cell's position alone, such as `y[i] ~ Normal(c[i] *
  log(M[i, 2]), 1.0)`, now builds; 0.2.562 needed a row read or a reduction
  such as `sum(M[i, :])` beside it. Requires ReactiveKernelsPPL 0.1.402
  (`[compat]` floor raised from 0.1.400; snag `plate-cell-entry-0ee25c6b`).

## 0.2.565

- `rk_centering_cells(rk::RKBRMI)` covers a random-effect term whose predictor
  shares its population design with other predictors. Since decision
  `1pj2p5j` such predictors' coefficients are one joint block,
  `pop_<columns>.beta_pop` (coefficients × predictors), and each predictor
  reads its column; the term's cell location is now that column projected on
  each level's design, as for a predictor with coefficients of its own.
  Before, every cell of such a block was in `skipped` with "its location reads
  `pop_<columns>.beta_pop.1.1`, which is not a population coefficient the
  bridge expresses". This covers an `|ID|` block shared by predictors with one
  covariate design, as in a joint PK model.

## 0.2.564

- The EpiRenewal example package's patch forms also take the series as a
  `T × P` matrix (days by patches, patch `g` in column `g`) and then return a
  `T × P` matrix: `R` in `seeded_history(seeds, R, gen_pmf, H)`, in
  independent or coupled `renewal(gen_pmf, R, past[, K]; pop)` and in
  `redistributed_renewal(gen_pmf, R, past, flows, share; pop)` (its `share` a
  long vector or `T × P`), and `I` in `delay(pmf, I, past)` and its `do` form.
  A model whose per-patch series are matrices no longer wraps each call in
  `vec` and `reshape` with extra data constants for the shapes. Each matrix
  form is the long-vector form read back `T × P`, which stays for rows that
  come from a formula. Stan and RKBRMI (Enzyme reverse mode) are one
  posterior, and the JAX module equals the RK program.
- With nothing before day 1, a `T × P` series needs no past: `delay(pmf, I)`
  and `delay(I, D) do d … end` delay each patch from its own day 1, the same
  as the patch form with a `0 × P` past. Until now these forms took one
  population only.
- A `T × P` series beside one population's past vector (`renewal`, `delay`,
  with or without a pool or a `do` body) or one seed number
  (`seeded_history`) is refused on RKBRMI with the argument to change, as Stan
  has no such overload. RK used to read the matrix as one long series, which
  carries each patch's last days into the next patch's first.

## 0.2.563

- A comprehension or generator in a model-scope value expression (an
  assignment, a likelihood argument or an offset) is Julia over model values,
  as an `@plate` cell body is: `A = [i == j ? exp(dg[i]) : 0.0 for i in 1:n,
  j in 1:n]` with declared `dg` and data `n` builds the model-valued matrix.
  RKBRMI evaluates it in the model's program and differentiates it with the
  rest of the model; the length probe evaluates it, so a data matrix contracts
  with its value (`X * v`). Its iteration names are its own: a data column or
  model value of the same name is hidden inside it. Before, the builder
  iterated the formula columns of its ranges and failed with
  `MethodError: no method matching length(::ExprColumn{Colon})`.
- A call that consumes a generator, `s = sum(exp(dg[k]) for k in 1:n)` or a
  caller-defined function of one, is Julia the same way.
- A nested `for` comprehension (`[a[i] * a[j] for i in 1:n for j in 1:i]`)
  evaluates on RKBRMI. Its reverse gradient failed with the Enzyme pin used
  for 0.2.563. Enzyme dogfood's `reverse_phi_anything_bytes` repair lets
  reverse mode differentiate `collect` of the flattened generator.
- SBBRMI refuses such a comprehension at construction, naming it: a Stan model
  block has no comprehension.

## 0.2.562

- In an `@plate for i in eachindex(x)` or `axes(x, 1)` cell, a read with the
  cell index as one of an array's own axes reads the array whole at the cell's
  position, as the Julia loop does: `M[i, :]` is row `i` of a model-scope or
  data matrix, `M[:, i]` its column `i` and `M[i, j]` an entry, on SBBRMI and
  RKBRMI. No grouping column or identity index is needed. `M[i, :]` is a
  vector on both backends, as in Julia: SBBRMI reads Stan's `row_vector` row
  transposed. On RKBRMI an entry `M[i, j]` builds in a cell that keeps
  per-cell values (beside a row read or a reduction such as
  `sum(M[i, :])`); alone it waits on ReactiveKernelsPPL snag
  `plate-cell-entry-0ee25c6b`, as `M[idx[i], j]` already did. A cell slice of the same name (`M[i]`) takes its own cell name,
  so it does not shadow the array. `@brm` refused these reads before.
- Still refused, by name: a plate output (one value per cell) or a `groups`
  binding (a cell's indices) read along an axis; `G[:, p]` in a `groups(g)`
  plate, whose cells are groups rather than positions; and an axis read of the
  plate's own range array (`@plate for i in axes(M, 1)` reading `M[i, :]`),
  whose cells are that array's entries `M[i]`, not its rows.

## 0.2.561

- RKBRMI builds a literal range slice in a model-scope assignment, such as
  `s = sum(M[2:3, :])`, `s = sum(M[:, 2:3])` or `s = sum(v[2:3])` for a model
  matrix `M` or a declared vector `v`. It reads the rows, columns or entries
  Julia's slice reads. Earlier releases refused it at construction with a
  `ContractValidationError` naming the read; writing the endpoints as data
  (`M[a:b, :]` with `a = 2, b = 3`) worked and still does.
- ReactiveKernelsPPL compatibility starts at 0.1.400, which reads a literal
  range as a slice of the array it indexes. The test environment pins its
  master merge `48c5761cff9e`.

## 0.2.560

- `rk_centering_cells(rk::RKBRMI)` marks an HSGP term's basis-weight cell
  `coupled=true`, as it already marked an `rw` walk's innovations. The data
  hold a Gaussian process's basis weights only in combination. PreWarmupHMC,
  given these `cells`, now defaults a target with an HSGP term to its
  few-directions chart and target acceptance 0.95 instead of the per-effect
  chart and 0.8 (it chooses both per target, when any cell is coupled).
  Random-effect cells still carry no `coupled` entry. The emitted JAX and the
  cells' affine maps are unchanged.

## 0.2.559

- RKBRMI admits `Chi(nu)` and `Chisq(nu)` as sampled-parameter priors: on a
  scalar (`s ~ Chisq(nu)`), on each element of a declared vector
  (`bd[1:n] .~ Chi.(df)`, with one `nu` per element from a data vector) and
  under `truncated`. Both take the log transform of the other positive
  families, and `nu` stays a runtime input: a literal, scalar data or a data
  vector. A random-effect scale prior `sd(...) ~ Chi(nu)` is emitted as
  written, without a `restricted(..., 0, Inf)` wrapper. `Chi` is now exported,
  so a model module needs only `using BayesianRegressionModels`. Requires
  ReactiveKernelsPPL 0.1.399, which admits both families as built-in priors.

## 0.2.558

- RKBRMI `@plate` cells reading a model-valued vector at a position computed
  from the loop variable and data — an offset (`mu[k + 1]`), a clamp
  (`mu[min(k + 1, n)]`), a range (`mu[k:(k + 3)]`), a broadcast over data
  offsets (`mu[min.(k .+ lags, n)]`), and inside a cell `@scan` a position
  combining the cell index with the scan step (`h[min(t + d - 2, n)]`) — are
  now regression-gated (`test/rk_plate_computed_reads.jl`), relying on
  ReactiveKernelsPPL 0.1.398 (already BRM's `[compat]` floor).
- In RKBRMI nested (`Vector{Vector}`) in-cell observations, an argument, bound
  or weight that reads the plate's loop variable directly
  (`y[k] .~ Poisson.(mu[k:(k + 3)])`) now routes inside the plate instead of
  leaking an unbound plate index outside it.
- BRM's plate shape probe (`_brm_plate_cell_values`) binds the plate's cell
  index per cell when deciding a model-scope matrix product with a `@plate`
  output (`X * reduce(vcat, traj)`, `X * out`), so plates reading the loop
  variable contract as matrix products without warning or failing to learn the
  output shape.

## 0.2.557

- On RKBRMI, a declared cell vector `z[1:K] .~ F.(args...)` in a `@plate` cell
  takes its width from its declared range, so its law may read sampled values,
  as brm-use says it may. `z[1:nk] .~ Normal.(0.0, sl)` with a sampled scale
  `sl`, `Normal.(b, s)` with a sampled location and scale, and
  `Normal.(mu[i], exp(b))` used to be refused with `SurfaceLoweringError: …
  computes from sampled values, and its shape is not known before sampling`;
  they now build with the same coordinates, density and gradient as the same
  law written with a data vector of the width. The cell is emitted as RKPPL's
  sized cell array, `z[i][1:K] .~ F.(args...)`: a literal or a model scalar
  parameter is shared by every entry, and any other argument is still broadcast
  into the width by `_brm_cell_vector_arg`, which refuses one that does not fit.
  SBBRMI is unchanged.

## 0.2.556

- Fixed a 0.2.550 regression: a scalar declared below its product with a
  vector, such as `value = a + b * x` followed by `b ~ Normal(1, 0.2)`, at
  model scope or in a component, failed to build with `TypeError:
  non-boolean (Missing) used in boolean context`.
- **Breaking:** in a model-scope value (an assignment, a law or prior
  argument), bare `*` with a matrix operand is Julia's `*` for every shape.
  Earlier releases still broadcast shapes that also broadcast elementwise;
  Julia does not, and neither does BRM now.
  - Where Julia defines the product, it is that product, square and same-size
    shapes included: `K * outer` for two 3 × 3 matrices,
    `transpose(A) * A`, and a square `X * v` with `v` as long as `X` is wide.
    Earlier releases multiplied entries or scaled rows. The build warns once
    per product where the value changed, naming `.*` for the old meaning.
  - Where Julia's `*` has no product, the build refuses it, naming both
    shapes. For shapes that broadcast it also names `.*`: a 3 × 2 `X` times a
    vector of 3, which 0.2.x read as row scaling, is now written `X .* b`.
  - An operand whose shape BRM cannot learn when the model is built keeps
    Julia's `*`, which checks the shapes when the model runs. Its 0.2.x
    warning about keeping row scaling is gone.
  - Write `.*` wherever the elementwise product is meant. Predictor formulas
    (`mu ~ 1 + x * z`) keep their formula meaning.
- This is the first step of making Julia syntax in model code mean exactly
  what it means in Julia (decision `0qvzfus`). The remaining forms that BRM
  still reads elementwise follow in 0.3.0.

## 0.2.555

- `rk_centering_cells(rk)` gives chart cells to correlated random-effect
  blocks, including an `|ID|` block shared across predictors and `(1 + x | g)`.
  It also covers Student-t blocks (`ranef(:, g) ~ TDist(nu)`), known scales and
  correlations, and R2D2-derived scales (`sd(:, g) ~ r2d2(...)`). Each block is
  one cell over its standardized draws, levels × terms. Cell `(g, k)`'s log
  scale is `log C[k, k] = log τ_k + log L[k, k] + log(w_g) / 2` from the rows of
  `adaptive_centering_cells`. Its location is the population location from
  the same rows. The chart does not add the native map's conditional mean
  `Σ_{l<k} C[k, l] z[g, l]`, which reads the cell's own latent. So each charted
  coordinate has the exact prior `N(location, C[k, k]^2)` given the shared
  parameters. A one-term Gaussian block's cell is unchanged.
- Several random-effect columns of one grouping on one predictor (`(1 + x | g)`
  and `||` blocks) are now covered. Each term's location is the least-squares
  fit on the level's joint design. It is computed in the program by the
  data-only helpers `brm_level_joint_projection` and
  `brm_level_joint_share_weights`, which follow adaptive centring's
  rank-revealing projection.
- A covered block's `design` record adds `n_terms`, `columns`, `margins`,
  `mixing` and `correlation`. `column` remains for one-term blocks. Its `rows`
  follow the latent's packed order.
- Fix: an RKBRMI with random-effect R2D2 scales (`sd(...) ~ r2d2(...)`) builds
  again. Since 0.2.543 the R2D2 allocation's margins also carry a factor
  column's fitted `level`. The RK backend compared those margins whole against
  the block's `(predictor, coefficient)` addresses, so every such model failed
  with "R2D2 margin order differs from the shared allocation". The addresses
  are now compared by predictor and coefficient.

## 0.2.554

- The EpiRenewal example package's `delay` takes a series with nothing before
  its first day: `delay(pmf, I)` and `delay(I, D) do d … end` are the
  three- and four-argument forms with an empty past, on both backends (Stan
  functions, and RK graphs through a two-argument provider and an integer arm
  of the three-argument one). The series may be data or a model value.
  Several patches keep their `past` argument, which says how many patches a
  long vector holds; with no history it is a `0 × P` matrix.

## 0.2.553

- A `@scan` in a `@plate` cell may compute its carried arrays with `=`
  instead of drawing or observing them: a stock advanced day by day from an
  inflow and an outflow, several coupled arrays, vector entries, step locals,
  `min`/`max` and value conditionals, with the loop bound a literal, a
  supplied integer or a per-cell length. Computed entries add no coordinates
  or density terms; observations then read them, also at gathered times. A
  seed may read a seed written above it, including another array's seed.
  This holds on RKBRMI and SBBRMI, checked against plain-Julia densities and
  finite-difference gradients by `test/scan_deterministic.jl`.
- StanBlocks compatibility starts at 0.2.100: 0.2.98 makes a data-seeded scan
  whose steps read a parameter a transformed parameter (earlier versions put
  it in `transformed data`, which stanc refuses), and 0.2.100 accepts a value
  conditional `c ? a : b` in a step. ReactiveKernelsPPL compatibility starts
  at 0.1.398, which lets a cell observe a response named `total` (earlier
  versions collided with a generated name). ReactiveKernels 0.1.665, already
  required, runs seeds in the order written (0.1.661). The test environment
  pins StanBlocks `7298bc97` and ReactiveKernelsPPL `master` `0845fb80`.

## 0.2.552

- RKBRMI reads a range of rows or columns of a model value, `M[a:b, :]` or
  `M[:, a:b]` with `a` and `b` numbers bound as data or literals, as Julia
  does, in a block that also indexes with a bare `:`. The macro binds that `:`
  as a column, so the range was a call of it and construction failed with
  "objects of type NamedColumn{Symbol} are not callable". Preparation now
  reads the call as Julia's `Colon()`, and the model prints the range as
  written (`M[a:b, :]`, not `M[:(a, b), :]`). A literal range slice in a
  model-scope assignment (`s = sum(M[2:3, :])`, `s = sum(v[2:3])`) is still
  refused by ReactiveKernelsPPL's array-read check; a range of numbers bound
  as data (`M[a:b, :]`) and a literal range in a likelihood argument read.

## 0.2.551

- The EpiRenewal example package adds `redistributed_renewal(gen_pmf, R,
  past, flows, share; pop = N)`, on both backends: coupled patches in which
  each patch generates transmission with its own `R` and exports a share of
  it that changes by day. On day `t`, with `G[q] = R[t, q] * F[q]` and
  `o[q] = Σ_p flows[p, q]`, patch `p`'s pressure is `(1 - share[t, p] o[p])
  G[p] + Σ_q flows[p, q] share[t, q] G[q]`. Transmission is moved, not
  created, the diagonal of `flows` cancels, and each patch then draws from its
  own pool as `renewal(...; pop)` does. `share` is a row vector in the frame's
  row order or a `T × P` matrix. The operator is differentiable in `R`, the
  past, `flows` and `share`, and its result contracts (`X * I`) like the other
  forms. `renewal(gen_pmf, R, past, mixing)`, where the infected patch's `R`
  acts on mixed forces, is unchanged.

## 0.2.550

- In a model-scope value, bare `*` with a matrix on either side follows the
  rule that `X * b` already follows for a vector: where Julia's product is
  defined and the shapes cannot broadcast, it is Julia's matrix product on
  both backends. A data matrix times a model-valued matrix
  (`sel * outer`), a model matrix times a data matrix
  (`transpose(outer) * transpose(sel)`), a square data matrix times a
  non-square model matrix (`K * series`), a model matrix times a model vector
  (`M * w`), two matrices returned by caller-defined functions (`A * E`) and
  products with a declared matrix parameter (`interp * transpose(knots)`) now
  contract. Before, they kept the elementwise spelling and RKBRMI failed at
  the first evaluation with a `DimensionMismatch`. Such a product also broke
  the construction-time length probe of every later contraction that read its
  result, which then kept row scaling with a warning; those contractions now
  resolve as written. Shapes that broadcast keep the 0.2.x elementwise
  meaning, as before; shapes that neither contract nor broadcast are refused
  at construction, naming both shapes.
- A declared matrix parameter, `name[1:m, 1:n] .~ law`, reports its `m × n`
  shape to these products and to the construction-time shape probe.

## 0.2.549

- RKBRMI exposes `family_by` prior densities and bound transforms as graphs,
  allowing JAX and C++ export of scalar and declared-vector priors whose
  component laws provide distribution graphs. Codes, lengths, law parameters
  and bounds remain runtime data, including empty vectors. Restrictions keep
  the base density; truncations retain their probability normalization.
- Unmodified and weighted `family_by` responses use graph densities for mapped
  component laws, including Poisson/`NegativeBinomial2` counts. BRM's
  `NegativeBinomial2` constructor now maps to RK's mean/dispersion law graph.
- ReactiveKernels compatibility starts at 0.1.665 and
  ReactiveKernelsDistributionKernels at 0.1.28. The test environment pins
  their published `main` at `39c2355c8`, which emits in C++ the chained
  comparisons of the prior support guard (RK 0.1.649), the one-operand `*` of
  a one-axis vector's shape product (RK 0.1.659) and the `erfcx` of the
  normal log-CDF tail (RK 0.1.665).

## 0.2.548

- RKBRMI requires ReactiveKernels 0.1.644, whose general C++ lowering supports
  nonperiodic HSGPs with fitted or fixed domains, including cumulative paths.
  The test and documentation environments select the repaired compiler. The
  C++ acceptance test compares compiled densities and static-Enzyme gradients
  with native execution across covariance families, domain forms and runtime
  sizes without changing the model declarations.

## 0.2.547

- A data matrix times a value that reads a `@plate` output contracts as Julia
  does, on SBBRMI and RKBRMI. At model scope an output holds one value per cell
  (decision `09e0gc5`), so:
  - `X * reduce(vcat, cnt)` contracts with the cells laid end to end;
  - `X * reduce(vcat, cnt[k])` contracts with the cells `k`;
  - `X * cnt[g]` contracts with one cell;
  - `X * cnt` contracts when each cell holds a number.

  This also holds through an assignment (`flat = reduce(vcat, cnt)`), for a
  cell that reads a value declared below its plate, for a `@scan` recurrence
  per cell, for cells over a grouping's rows (`v[rows[i]]`), for an earlier
  output of the cell (RKBRMI), and for fragments bound by `merge`. Once the
  model is bound, BRM evaluates the cells once in Julia to learn the length,
  with data as bound and each sampled value at 0.5. Before this, every such
  product warned that the length was unknown and kept row scaling, and RKBRMI
  then failed at the first density evaluation with a `DimensionMismatch`.
- `X * cnt` with a vector in each cell is a shape error in Julia. It is now
  refused at construction with an `ArgumentError` that names the read that
  contracts (`X * reduce(vcat, cnt)` or `X * cnt[c]`). Before, it warned and
  then failed at the first evaluation.
- SBBRMI reads `reduce(vcat, cnt)` and `reduce(vcat, cnt[k])` of a plate
  output anywhere at model scope, for every shape StanBlocks stores the cells
  in (`test/plate_output_matrix_products.jl`, snag `matrix-times-a-p-874d60b8`).

## 0.2.546

- SBBRMI's Stan target rejects a proposal the way Stan's own samplers do.
  BRM now requires StanBlocks 0.2.97, whose `stan_instantiate` (also through
  `stan_instantiate(sb::SBBRMI)` and `brm_execute(d, :fit)`) returns a
  `StanBlocks.StanTarget`. Where an evaluation raises a `std::domain_error`
  it answers `-Inf` with a `NaN`-filled gradient. For example, a sampler's
  far leapfrog point puts a positive scale's unconstrained coordinate so
  high that `exp` overflows to `Inf` before its Gamma prior or the likelihood
  checks it. That point used to answer `NaN` with every derivative
  non-finite, which a sampler counts as a defect in the target. Other
  failures (an out-of-range index) keep `nan_on_error`'s `NaN`, and values
  and gradients at points Stan evaluates are unchanged. The target keeps
  `.model` (the `BridgeStan.StanModel`) and the `LogDensityProblems`
  interface, so BRM's adaptive-centering wrapper also answers `-Inf` there.
  Telling a rejection apart needs BridgeStan.jl from BridgeStan's dogfood line
  (`nsiccha/bridgestan`, subdirectory `julia`), which raises it as
  `BridgeStan.StanDomainError`. The test environment pins it; with another
  BridgeStan.jl every failure follows `nan_on_error` as before
  (`test/stan_rejection_scale_overflow.jl`).
- **Breaking:** under `nan_on_error=false`, a rejection now answers `-Inf`
  instead of being thrown. BridgeStan called directly on `target.model` still
  raises it.

## 0.2.545

- Refresh the sampler and reactive-backend dependency set: WarmupHMC 0.3.36,
  ReactiveKernels 0.1.648 and ReactiveKernelsPPL 0.1.396. Compatibility starts
  at WarmupHMC 0.3.36 and ReactiveKernels 0.1.628, allowing consumers to add
  samplers that use those packages' current extension interfaces. Test and
  documentation environments select the same published revisions.

## 0.2.544

- RKBRMI lowers bounded scalar observation families inside `@plate` cells
  through the same response composition as model-scope observations. In-cell
  `censored` supports Poisson, NegativeBinomial and NegativeBinomial2 counts,
  including per-entry lower and upper bounds, cell-computed arguments and
  weights. At an integer upper limit the likelihood includes the probability
  mass at that limit. The previous Normal/`family_by`-only parser restriction
  is removed for `truncated` and `interval_censored` as well; the backend's
  family implementation supplies the required CDF and CCDF.

## 0.2.543

- **Breaking:** Random-effect margin records returned by `ranefcoefnames`,
  `brm_ranef_draws`, descriptor-backed descriptions and TreeArrays margin axes
  now include `level`. For categorical dummy columns it is the fitted category
  value, preserving its type and fitted order, including replay with missing
  categories. Other columns have `level=nothing`. Group labels remain in the
  block's `levels`. Existing `predictor` and `coefficient` addresses and numerical
  draws are unchanged; callers comparing whole records must include the new
  field or compare the address fields explicitly.

## 0.2.542

- RKBRMI accepts a scalar formula offset obtained by reducing an operator's
  numeric vector, including a named or inline level added to an interpolated
  random walk. Whole-value `sum`, `mean`, `std`, `var`, `minimum`, `maximum`
  and `length` need no row axis for their input. When the result's scalar
  shape is not already established, the emitted graph checks for one real
  scalar at the reduction before composing the offset. Vector-valued
  reductions still need explicit row selection; dotted and `dims=` reductions
  retain their array semantics. Matrix row alignment and bounded covariate
  coefficient addresses are preserved (`test/rk_offset_reductions.jl`).

## 0.2.541

- `rk_centering_cells` exports zero-start random-walk innovations of order 1
  or 2 with an ordinary shared SD, including walks read through interpolation.
  Their affine endpoints are location zero and `log(SD)`, with target zero
  and `coupled=true` because data read their partial sums. Walk design records
  expose the term, time column, steps and order.
- One-term random-effect cells also accept directly sampled positive scales
  with nonzero lower or finite upper bounds. Their log scale reads the
  constrained SD rather than its unconstrained coordinate. Known and R2D2
  scales remain outside this bridge's coverage.
- ReactiveKernelsPPL compatibility starts at 0.1.396, which accepts Boolean
  `coupled` cell metadata without changing affine maps or generated JAX.
  The test environment pins its published landing `4e69399a1177`.

## 0.2.540

- RKBRMI preserves bounded scale priors on `rw`, `cdar` and `car` terms.
  `sd(mu, rw(week)) ~ restricted(Normal(0, 0.5); lower=0.0)` now uses the
  common positive-scale emitter instead of the old literal-only GP parser.
  Declaration bounds restrict the original density and intersect the positive
  support; explicit `truncated` priors retain their normalizing constant.
  Bounds and prior arguments supplied as scalar data remain program inputs.

## 0.2.539

- Matrix operands can come from Stan-only operator calls with explicit or
  default keywords, including EpiRenewal's finite-pool `renewal(...; pop=N)`.
  The shape query preserves keywords, computed vector literals such as
  `[seed]` supply numeric probe values, and function-kernel `do` arguments
  retain their authored bodies for signature typing. Products through
  concatenation, scaling, nested delays and independent or coupled patches
  follow the same shape rule. Replay retains the fitted product; the existing
  row-scaling meaning for already-broadcastable operands is unchanged.
- StanBlocks compatibility now starts at 0.2.96, whose public return-type
  query handles keyword defaults, supplied keywords and integer-sized results.
  The test environment pins its published landing `fde9e7d0199b5`.

## 0.2.538

- An unbound statement whose law is a caller's observation family written as a
  function, an `@lpxf` family such as EpiRenewal's `nb_cases` or a family token
  with an `_rk_observation_source!` law, is an omitted response on both
  backends, as an unbound `y ~ Poisson(mu)` is. Before, BRM read
  `y ~ nb_cases(mu, cluster, observed)` with `y` omitted as a formula predictor
  whose term is the family call: SBBRMI recovered when it emitted the
  statement, but RKBRMI's `rk_prior_draws` failed with "predictor `y` term
  `nb_cases(mu, cluster, observed)` references `mu`, which is not a raw data
  column". RKBRMI now draws the parameters and replays them like the
  Distributions family's model, and keeps a bound response's fit beside an
  omitted one. SBBRMI's programs are unchanged, and it now also lowers such a
  family when `brm_distribution_type` declares its shape, which failed with
  "distribution `nb_cases` has no Stan translation"
  (`test/omitted_custom_family.jl`).

## 0.2.537

- Formula offsets accept a numeric data matrix contracted with a model vector:
  `mu ~ 0 + offset(a .+ X * b) + x`, or a named assignment containing that
  product. RKBRMI places the result on the matrix's rows and checks them
  against the predictor. Inline products use the same contraction and explicit
  row-scaling rules as model-scope assignments; an offset adds no coefficient.

## 0.2.536

- Julia and RK censored-delay kernels return nonfinite values when sampled
  parameters overflow or underflow outside the numerical domain, allowing
  inference to reject the evaluation instead of throwing from a special
  function. `censored_pmf` also rejects cancellation that makes a computed
  log probability positive before calling `log1mexp`. No probabilities or
  parameters are clamped; valid branches retain their values and derivatives.
  Regression coverage includes Gamma, LogNormal and Weibull kernels, native
  Enzyme gradients, and an overflowing RK trajectory.
- The test environment pins the maintained SpecialFunctions fork's
  near-mean incomplete-Gamma repair (`51941d72276a`), also carried by the
  package's existing `dogfood` source. Huge finite shapes no longer throw
  from that special function; censored-PMF value and Enzyme evaluation are
  covered end to end. This does not promise finite gradients at huge shapes.

## 0.2.535

- Matrix products also recognise vectors computed through a distribution
  constructor: for example, `q = censored_pmf(Gamma(exp(a), 1.0); D=4)`,
  `v = delay(q, I, past)` and `mu = X * v`, including scalar scaling and
  background addition around the delay. The construction-time shape probe
  now evaluates distribution constructors in these nested calls; sampled
  values still use placeholders at their declared shapes. Previously it
  silently lost the shape at the constructor and emitted row scaling, which
  failed when the matrix's row count differed from the series length. A
  probe that produces no numeric scalar or array shape now warns, just as a
  call that throws does (`test/matrix_call_products.jl`).

## 0.2.534

- RKBRMI accepts bounded formula coefficients: for example,
  `effect(mu, ramp) ~ truncated(Normal(0, 0.4); upper=0)` with
  `mu ~ 0 + ramp` keeps the `ramp` address and constrains its coefficient
  below zero. `truncated` includes its normalizer; `restricted` and legacy
  `lower`/`upper` constructor keywords retain the original density kernel.
  Both include the coordinate Jacobian. `Uniform` coefficients also use
  their interval transform. Bounds constrain each addressed column while
  unstated columns keep their default prior; literals and numeric data use
  the existing population-prior input rules. Elementwise `restricted.(...)`
  selects each coefficient's arguments before lowering its declaration bounds,
  on both backends. `test/rk_bounded_effect_priors.jl` covers direct density
  and gradient oracles, compiled Stan comparisons, formula labels, printed
  source and replay.

## 0.2.533

- A call with keyword arguments reaches an RK callable-source provider of its
  own: `_rk_callable_source!(definitions, bindings, entry, f, ::Val{N},
  ::Val{K})`, `N` the positional arguments and `K` the sorted keyword names
  (`Val((:pop,))`). An RK graph's nested call takes positional arguments only,
  so the entry it emits takes the keywords' values as its last ports, in the
  order of `K`, and BRM rewrites the calls to pass them so. Each set of keyword
  names is its own signature with its own entry, as an argument count is. A
  callable without such a method is asked as before, by argument count with
  its keywords kept (`test/rk_callable_source_arity.jl`).
- The EpiRenewal example package's `renewal` takes a finite susceptible pool,
  `renewal(...; pop = N)`, in every form, on both backends: one population
  (a vector of masses or a `do` body), independent patches (a new form,
  `renewal(gen_pmf, R, past)` with a `H × P` past) and coupled patches. A day
  of pressure `x = R * force` infects `S * (1 - exp(-x / pop))` of the `S`
  susceptibles left (mass action), starting from `pop` less the seeded past;
  `expm1` keeps a small share exact. Without `pop` it is the plain renewal.
  Patches take one pool each or one size for all, and a pool of `Inf` is no
  pool. Stan, RKBRMI (Enzyme reverse mode), its JAX module and the C++ chain
  agree with each other and with the process written out in BigFloat.

## 0.2.532

- A numeric data matrix times a vector that a call computed contracts, as
  `eta = X * b` does for a declared vector: `v = twice(exp.(a .+ x))` with a
  caller-defined Julia function, or a library operator such as EpiRenewal's
  `delay(pmf, I, past)`, then `mu = X * v` or `y ~ Normal(X * v, 1)`, on RKBRMI
  and, for a call Stan can emit (a `@deffun` operator), on SBBRMI. BRM could
  not tell a call result's length, so bare `*` kept its row-scaling meaning
  and RKBRMI failed at its first evaluation with `DimensionMismatch`
  (`test/matrix_call_products.jl`). Where the design's shape
  makes the length decide the product (more than one row and column, not
  square), the builder now evaluates the operand once, with the data as bound
  and 0.5 for every model value, and uses only the result's size. A StanBlocks
  `@deffun` operator has no Julia method, so StanBlocks types it from its
  signature instead (`return_type_of`). A call that fails on those values
  keeps row scaling, with a warning that names the operand and the error.
  Square, one-row and one-column designs and explicit `X .* v` are unchanged.

## 0.2.531

- `StatisticalPreparation`'s one-axis HSGP helpers translate through
  ReactiveKernels' `cpp_source` and `jax_source` (ReactiveKernels 0.1.605 and
  later): `hsgp_basis(x; k, c, domain)`, `hsgp_periodic_basis(x; k, period)`,
  `hsgp_sqrt_spd`, `hsgp_matern_sqrt_spd` and `hsgp_periodic_sqrt_spd`, whose
  `log(besselix)` translates as RK's `rk_logbesselix` (finite, with
  derivatives, where `besselix` underflows; JAX's reverse mode included). A
  hand-written `@kernel` or `@rkppl` program calling them emits C++ that
  compiles and agrees with native evaluation, its argument errors included as
  portable statuses, and a JAX module. Bind a helper's result before using it
  (`PHI = hsgp_basis(x; k, domain)[1]`, then `PHI * beta`): RK's portable C++
  returns status 1 for an element of a returned tuple of arrays used in place
  (ReactiveKernels snag `portable-c-eleme-62626b3e`). Not translated yet:
  several axes, and a grouped basis (`by`).
- Native values are unchanged bit for bit; the error messages too.

## 0.2.530

- SBBRMI's `double_interval_censored` and `primary_censored` with a `Gamma` or
  `Weibull` delay no longer call Stan Math's `gamma_p`. Its shape derivative is
  exactly zero over part of the upper tail (shape 0.85 at x = 9) and 1.7% off
  in the lower tail of a peaked delay (shape 20 at x = 2). 0.2.522's log-space
  evaluation still called it for exact-time rows and for interval rows between
  its deep-tail switches. The Stan family now writes the regularized incomplete
  gamma out: the power series below `shape + 1`, Legendre's continued fraction
  above, converged in value and shape derivative. 0.2.522's deep-tail series and
  continued fractions keep their places. Against BigFloat, for shapes 0.1–60
  and x up to 150, the written-out functions are right in log value to 2e-14
  and in shape derivative to 1e-9 relative. RKBRMI is unchanged.
- The censored-delay family's parameters can vary by group on both backends,
  for example `mu ~ 1 + (1 | zone)` and `log(sigma) ~ 1 + (1 | zone)` for a
  LogNormal, or `log(shape) ~ 1 + (1 | zone)` for a Gamma
  (`test/censored_delays.jl`). epidist's own grouped model
  (`bf(mu ~ 1 + (1 | zone), sigma ~ 1 + (1 | zone))`) has the same likelihood
  in BRM and gives the same fit (`research/epidist/`).
- RKBRMI programs that observe `double_interval_censored` or `primary_censored`
  translate to JAX: `jax_source` emits the family's LogNormal, Gamma and
  Weibull laws, and `test/rk_jax_models.jl` checks the module's log density and
  `jax.grad` against the native program and Enzyme, with delay parameters by
  group and an exact-time row.
- The EpiRenewal example package has a model in which one sampled delay serves
  a line list and case counts in four zones (`epirenewal_shared_delay_model`,
  `examples/EpiRenewal/shared_delay.jl`): the line list observes it through
  `double_interval_censored` and its `censored_pmf` masses convolve each zone's
  infections, with reproduction numbers pooled across zones. It is one
  posterior on SBBRMI and RKBRMI and translates to JAX. A fit on RKBRMI of its
  simulation, 56 days and a 300-case line list, recovers the delay: both
  parameters lie inside their 90% bands. Its R(t, zone) bands cover 82% of the
  224 zone-days (`examples/EpiRenewal/results/shared_delay.json`).

## 0.2.529

- An SBBRMI `reprocess` (and `restan_data`, `generative_plan` replay) reads
  every `name = constant(expr)` by name from its replay data, as the value the
  constant's own record binds: the fitted value on a frozen replay, evaluated
  again on the new rows with `freeze_constants=false` (snag
  `hsgp-floor-upper-ee87bb0c`). An HSGP length-scale prior whose upper bound is
  a constant, `length_scale(f, hsgp(x)) ~ Uniform(length_scale_floor, span)`
  with `span = constant(...)`, therefore replays frozen on data without a
  `span` column, including with `resample_groups`, where every earlier BRM
  from 0.2.490 refused it with `BRM replay: new data has no column span, which
  was data-backed in the fitted BRMI`; a fresh replay checks the re-derived
  floor against the re-evaluated constant.

## 0.2.528

- RKBRMI periodic and space-by-periodic HSGP graphs now emit
  `ReactiveKernels.rk_logbesselix` in log space instead of `log(besselix(...))`
  and `sqrt(2 * besselix(...))`, keeping `d/drho` finite (matching central
  differences) and avoiding premature underflow of `sqrt(besselix)` where
  `besselix` underflows to zero at high harmonics and long length scales (for
  example `k = 128` at `rho = 20` and `rho = 58`) across native Enzyme and
  `jax_source` (using ReactiveKernels 0.1.613's `rk_logbesselix`, which also
  translates to `cpp_source`).
- Raised `[compat]` floor to `ReactiveKernels = "0.1.613"` and updated the test
  and docs pins to match.
- With that floor `jax_source` also translates a `do` body passed to a call
  (ReactiveKernels 0.1.611), whether it reads only data (`s -> gen_pmf[s]`) or
  parameters (`d -> censored_lognormal_mass(d, mu_delay, sigma_delay, 15)`):
  examples/EpiRenewal's two `do`-form models have a JAX module equal to the
  native RK program.

## 0.2.527

- `censored_pmf` now accepts ReactiveKernels' own `KernelObjectValue` delay
  laws for `lognormal` (`location`, `scale`), `gamma` (`(shape, scale)` and
  `(shape, rate)`), and `weibull` (`k`, `theta`) — with the same keywords
  (`D`, `primary_window`, `drop_zero`, `normalise`, `shift`) — and registers
  their source with keyword formals in `BayesianRegressionModelsReactiveKernelsExt`
  (`TraceableSource(..., keywords = …)`). A hand-written `@rkppl` model writing
  `censored_pmf(LogNormal(mu, sigma); D = 15)` (or `Gamma`, `Weibull`) now runs
  natively (values and Enzyme Reverse) and translates through both `jax_source`
  and `cpp_source`.
- Raised `[compat]` floors to `ReactiveKernels = "0.1.610"`,
  `ReactiveKernelsDistributionKernels = "0.1.27"`, and
  `ReactiveKernelsPPL = "0.1.393"`, and updated the test and docs pins to match.
  In `@brm` assignments, `D = delay_max + 1` stays a static integer length in
  `jax_source` from ReactiveKernels 0.1.604 on.
- On RKBRMI a `do` body passed to a call (`delay(I, past, 15) do d ... end`)
  builds: ReactiveKernelsPPL 0.1.392 (within the 0.1.393 floor above) binds
  the lambda's own parameter instead of refusing it as an unknown model name.
  examples/EpiRenewal's two `do`-form models (generation interval and delay
  as functions of the lag, and the delay estimated inside the renewal model)
  have the Stan program's log density and gradient.

## 0.2.526

- Generated-callable identities (`_brm_stable_value`) now resolve imported
  `GlobalRef`s in lowered code to their defining module (`which(mod, name)`
  when the defining module holds the same binding under the same name), and
  fold `Base.getproperty` on a constant module binding (`Base.exp` lowered in
  a non-`Main` module) to `GlobalRef(mod, name)` (snag
  `nlme-svi-optimiz-0f8c28ec`). Identical anonymous functions and closures now
  produce the same identity across `Main` and separate modules (such as
  `test/run.jl`'s per-file modules or consumer driver modules), while shadowed
  bindings and aliased imports (`import Base: sin as cos`) remain distinct.
  Models with no generated callable keep byte-identical digests; an earlier
  SVI/SMC carry, checkpoint or filter export whose model holds an anonymous
  callable referencing an imported binding differs once in its callable digest.

## 0.2.525

- `censored_pmf` accepts `family_by(code, D1, …, DK)` of `LogNormal`, `Gamma`
  and `Weibull` delays, choosing the delay family by integer data so one
  compiled program serves every family choice on both backends (todo
  `0zs9a7j`).
  - Natively in Julia, `censored_pmf(::FamilyBy; D, primary_window, drop_zero,
    normalise, shift)` dispatches type-stably over any `K >= 1` laws and
    differentiates only the selected branch under Enzyme Reverse.
  - In a `@brm` assignment, `code` may be an integer literal, integer data, or
    an integer expression over data only (such as EpiNow2's `delay_dist + 1`,
    with `Gamma(shape, inv(rate))` or `Gamma(shape, 1 / rate)` for its rate
    parameterisation); codes outside `1:K`, non-integers, vectors and model
    parameters are refused at binding.
  - SBBRMI calls the Stan function `brm_censored_pmf_by` (one function for any
    `K >= 1`, indexing only the selected law's family id and parameters).
  - RKBRMI lowers the selection to a nested lazy conditional over only the `K`
    authored `_cd_pmf_<family>` calls, so `jax_source` and `cpp_source` emit
    only those families and evaluate only the selected branch (including when a
    shared parameter is negative for `LogNormal` while an unselected `Gamma`
    branch requires positive shape).
- `censored_pmf` takes `shift`, a whole number of days added to the delay:
  entry `k` is `P(k - 1 <= U + X + shift < k)`. A generation time fitted as
  "serial interval + 6 days" is
  `censored_pmf(Gamma(shape, 1 / rate); D = 52, drop_zero = true, shift = -6)`,
  the unshifted law's masses at lags 7:57, renormalised in log space, as lags
  1:51. `D` and `drop_zero` count the shifted lags, so `shift < D`; masses
  below a positive shift are zero. It defaults to 0, which leaves every mass
  unchanged. Both backends take it in a `@brm` assignment, as an integer
  literal or integer data: SBBRMI's Stan function `brm_censored_pmf` gains a
  trailing `shift` argument, and RKBRMI's positional `_cd_pmf_lognormal`,
  `_cd_pmf_gamma` and `_cd_pmf_weibull` take it after `normalise`.
- An observed `@scan` in a `@plate for` cell may observe a response whose
  entries are vectors, one law per margin:
  `y[i][1] .~ Normal.(mu .+ shift[i], 1)`, then
  `y[i][t] .~ Normal.(mu .+ 0.2 .* y[i][t - 1], 1)`, with
  `y::Vector{Vector{Vector{Float64}}}` (subjects, times, margins). Both
  backends give the analytic density and gradient. SBBRMI's `y_likelihood`
  holds one term per subject and time, its margins summed, and `y_gen`
  replays every observed value. RKBRMI's pointwise `y` nests subject, time and
  margin. RKBRMI emits every seed and step of such a response dotted, which
  ReactiveKernelsPPL needs to observe each margin, and refuses a joint law per
  step (`MvNormal`), which SBBRMI takes.
- A cell may observe one entry of its response outside a `@scan`,
  `y[i][1] .~ Normal.(mu .+ shift[i], 1)` or `y[i][1] ~ Normal(mu, 1)`, and
  leave the other entries unread. Both backends give the analytic density and
  gradient. SBBRMI's `y_likelihood` holds one term per subject, a vector
  entry's margins summed (StanBlocks 0.2.92); RKBRMI's pointwise `y` holds one
  entry per subject (ReactiveKernelsPPL 0.1.391). RKBRMI used to misread the
  entry as a cell latent and refuse the model.
- With the response omitted, SBBRMI draws each subject's whole trajectory,
  each entry a vector sized like its law's arguments (StanBlocks 0.2.93).
  RKBRMI does not yet replay an absent observed scan, for number entries too.
- Floors: StanBlocks 0.2.93 and ReactiveKernelsPPL 0.1.391. The test and docs
  environments pin StanBlocks `373fc627` and ReactiveKernels `d6e42ccd0`
  (RK 0.1.601).

## 0.2.524

- The periodic HSGP spectral weights keep a finite gradient at long length
  scales (snag `hsgp-periodic-sq-692127c8`). `besselix(j, 1/rho^2)` underflows
  to zero at a high harmonic and a long length scale (from harmonic 71 at
  `rho = 20`, 59 at `rho = 58`), and the weights took `log` of it, whose
  derivative there is 0/0: the value stayed right, but every gradient
  coordinate the weights depend on was NaN. They are now computed in log space,
  as Stan's `log_modified_bessel_first_kind` does: `log(besselix)` where
  `besselix` is a normal float (unchanged values and derivatives), and the
  Bessel power series with its leading factor in log space where it
  underflows. An underflowed harmonic's weight is now its tiny value (below
  1e-150, and 0 only once it is below the smallest double) with a finite
  derivative, where it was 0 with a NaN one. This covers
  `StatisticalPreparation.hsgp_periodic_sqrt_spd` (vector and matrix
  harmonics), `hsgp_periodic_grouped_sqrt_spd` (both),
  `brm_hsgp_periodic_sqrt_spd` and the periodic log scale that adaptive
  centering reads. RKBRMI's emitted RK graphs for `hsgp(x; cov=:periodic)` and
  the space-by-periodic field still take `log`/`sqrt` of RK's `besselix`
  there.

## 0.2.523

- Multi-threaded `brm_svi_fit` and `brm_svi_resume` (`threads > 1`) retain the
  partition's `prepared` point on the SVI target alongside `context`, so
  `_brm_svi_with_workers` prepares worker partition samplers without erroring
  `type NamedTuple has no field prepared` (regression introduced by prior-median
  NLME preparation in 0.2.511 / `7ee1a469`; snag `brm-svi-workers-680ec8d1`).

## 0.2.522

- `censored_pmf` and `double_interval_censored` (for `interval > 0`) now
  evaluate primary-censored CDFs, survivals and interval probabilities in log
  space with cancellation-free tail forms (`erfcx` Laplace continued fraction
  and factored asymptotic difference for `LogNormal`, positive power series
  and Legendre continued fraction for `Gamma`, small-argument series and upper
  incomplete-gamma continued fraction for `Weibull`) and normalise
  `censored_pmf` via shifted softmax over the lag log-masses (snag
  `evaluated-brm-0-9fc6c0dd`). Previously, deep-tail parameters whose
  cumulative mass `P(U + X < D)` underflowed `Float64` produced `0 / 0 = NaN`
  in `censored_pmf` and `-Inf` in `double_interval_censored`. Values and
  gradients stay finite and accurate across native Julia / Enzyme Reverse,
  SBBRMI (Stan / BridgeStan), and RKBRMI (`jax_source` and `cpp_source`).
  `logcdf` and `logccdf` on `PrimaryCensored` now also evaluate in log space.

## 0.2.521

- `brm_svi_fit` settles in a step ladder (`settle_ladder`, on whenever
  `stationarity=true`). A constant step is stationary around a point the step
  itself biases. The whole unit natural-gradient step is the main case: on a
  synthetic panel it left `log τ` 0.10 low at `converged=true`.
  - Each stage ends where settling's tests pass on its own windows. After the
    first stage the iterate check reads the globals alone.
  - The next stage halves the unit-side steps (unit, sites, structured,
    coupling); the global step stays at `polish_lr`.
  - Settling ends when two successive stages' averages of every global mean and
    marginal log sd agree. No coordinate may differ by more than 0.2 of its sd
    beyond a multiplicity-aware t allowance. The mean square, beyond its noise,
    must be at most 0.01, and half the previous stage's difference counts too.
  - Polishing decays from the last stage's steps.
  - On that panel's mean-field fits at default controls, the largest mean error
    fell from 0.12–0.14 to 0.009–0.020 and the ELBO shortfall from 0.085 to
    0.0007–0.0032 nats, at 13,800–23,200 iterations instead of about 9,000.
  - In stages after the first, a global that fails split-Rhat over the last half
    of the stage still passes when every iterate there stays within 0.2 of its
    factor's sd (`reason = :within_tolerance`, its range as `band`). Rhat weighs
    a drift against a global's own jitter, and one that barely moves has none.
    That is the case for a `LowRankGlobal` mean whose diagonal scale has
    collapsed into the rank part.
  - `diagnostics.stationarity.ladder` reports the stages and comparisons. A
    budget that ends first returns `converged=false`, and its warning says the
    ladder had not agreed.
  - `settle_ladder=false`, `settle_windows=0`, `stationarity=false` and earlier
    checkpoints keep one constant-step settling stage.
  - **Behaviour change:** default fits can take more iterations, and a fit whose
    budget runs out during the ladder now returns `converged=false` where it used
    to converge.
- The parameter-iterate check passes units together when split-Rhat fails some
  of them, none reads a steady drift (split-Rhat above 1.5), and their drift is
  negligible on the factor's scale.
  - The drift is read as the difference between the halves of each unit's last
    half history, pooled over all units.
  - Before, every unit had to pass split-Rhat, and a stationary exact-Gaussian
    fit of 1,000 units was held to its budget.
  - Such units report `reason = :negligible_drift`; the pooled comparison is
    the check's `unit_drift`.

## 0.2.520

- `family_by(code, D1, …, DK)` chooses a law by integer data (snag
  `prior-family-cho-6d86788a`, user pick `0isrc0g`): `code` in `1:K` selects
  `Dk`, one code per entry or one integer for all of them. The program reads
  the code as data, so one compiled program serves every assignment of
  codes on SBBRMI and RKBRMI. It is a declared vector's or a scalar
  parameter's prior (`p[1:n] .~ family_by.(code, LogNormal.(m, s), Gamma.(m, s))`)
  and a response's family (`y ~ family_by(model_type, Poisson(mu),
  NegativeBinomial2(mu, phi))`), also in a `@plate` cell. Each entry keeps
  its selected law's support, met with `restricted`/`truncated` bounds, per
  coordinate; bounds apply to the whole `family_by` law or to each of its
  laws (`family_by(k, restricted(Normal(m, s), 0, Inf), Gamma(a, b))`). A
  response's `weighted`, `truncated`, `censored` and `interval_censored`
  apply to the selected law. A cell latent's law is one family per cell, so
  a cell latent chosen by `family_by` is refused, naming the same model's
  spelling: the latents as one vector outside the cell, read per cell. A
  code outside `1:K`, a non-integer code, one of the wrong length or one
  that is not data is refused when the model is bound. In plain Julia `family_by` returns a
  `FamilyBy` distribution that delegates to the selected law.
- On SBBRMI, a scalar parameter whose bound the code chooses
  (`family_by(k, LogNormal(…), Normal(…))`) is declared through StanBlocks'
  `restricted` over the generated value family, which StanBlocks 0.2.94
  accepts (snag StanBlocks `restricted-over-6703b50a`); an older StanBlocks,
  including the 0.2.84 BRM's tests pin, refuses it, and BRM tests this case
  on RKBRMI only until that pin moves. Scalars whose laws share their bounds
  work on every supported StanBlocks.
- RKBRMI declares a `family_by` parameter by its law: one statement whose
  law builds and scores only each entry's selected law on that entry's
  support, so `rk_prior_draws` draws it forward. A law restricted to bounds
  whose mass moves with a sampled argument keeps the parameter sampled, as
  for any `restricted` prior.

## 0.2.519

- `hsgp(...; cov=:matern12 | :matern32 | :matern52)` approximates the Matérn
  kernels of smoothness 1/2, 3/2 and 5/2 on SBBRMI and RKBRMI (decision
  `0l5dowx`; `:exponential`, brms's other name, is `:matern12`). The term keeps
  the squared-exponential sine basis and every option of it (anisotropic axes,
  `domain`, `by=` with `cor=Omega` or a known correlation, hyper-predictors,
  model-derived axes, `orthogonal_to`, `at`, `multiply`, `rows`, `anchor`).
  Each basis function's weight is the square root of the Matérn spectral
  density at its frequency, `StatisticalPreparation.hsgp_matern_sqrt_spd`; in
  one dimension these are Stan's `diagSPD_Matern12/32/52`. The smoothness is a
  data input, so the three kernels share one Stan program and one RK program.
  The default length-scale floor is the squared-exponential floor times the
  ratio of the kernels' basis-size constants in Riutort-Mayol et al. (2023):
  2.65/1.75 (Matérn 5/2), 3.42/1.75 (Matérn 3/2) and 8.88/1.75 (Matérn 1/2,
  whose constant BRM derives by the paper's criterion; `test/hsgp_matern.jl`
  re-derives all four). Adaptive centering reads the Matérn spectrum, and its
  cell rows report `spectrum = :matern` with `nu` and `matern_log_constant`;
  ReactiveKernelMethods' centring kernels raise on that spectrum until they
  support it. `hsgp_population_curve` weights a Matérn term by its own
  spectrum. A Matérn kernel refuses partial centering (`centeredness=`) and
  `cor=multigroup(...)`, and the exact `gp(...)` refuses the Matérn kernels with
  an error naming `hsgp`. RKBRMI's descriptor reports a Matérn term's constants
  as a generated input of kind `:kernel_constant`.

## 0.2.518

- RKBRMI places a model-scope reduction and a dotted call on rows as SBBRMI
  does, so a value that subtracts a reduction from a value on data rows, such
  as `gp_rt = gp_path .- sum(window .* gp_path)`, can be an `offset(...)` or a
  formula term. A whole-value `sum`, `mean`, `std`, `var`, `minimum`, `maximum`
  or `length` of a value whose rows RKBRMI knows is one scalar, and a dotted
  call `f.(x, y)` lies on its arguments' rows whatever `f` is, as in
  `gp_level[min.(day, n_gp + 1)]`. Before, RKBRMI refused both as "neither a
  scalar nor a value on data rows". A reduction of a value whose rows it cannot
  place, such as a `vcat`, is still refused: its entries could be vectors.
  With it, EpiNow2's non-stationary GP, an `hsgp` on a series' daily changes
  cumulated from zero, held after the last change and centred over a window,
  is four model-scope lines on both backends (`test/cumulated_hsgp.jl`).

## 0.2.517

- `censored_pmf(dist; D, primary_window = 1, drop_zero = false, normalise = true)`
  (exported) returns the daily probability masses of a `LogNormal`, `Gamma` or
  `Weibull` delay whose primary event is uniform within a window of width
  `primary_window`: the masses of lags `0:D-1`, divided by their total
  `P(delay < D)`. They are R primarycensored's
  `dpcens(0:(D - 1), …, pwindow = primary_window, swindow = 1, D = D)` and the
  masses `double_interval_censored(dist; upper = D, interval = 1)` observes,
  from the same closed forms, so a renewal model convolves with the same delay
  law a line list observes. `drop_zero = true` leaves out lag 0 and
  renormalises (a generation interval); `normalise = false` returns the
  unconditional masses. The parameters may be sampled values: it is
  differentiable with Enzyme, and it runs in a `@brm` assignment on both
  backends. SBBRMI emits the Stan function `brm_censored_pmf`. RKBRMI calls
  the family's daily masses (`_cd_pmf_lognormal`, `_cd_pmf_gamma`,
  `_cd_pmf_weibull`), whose source BRM's ReactiveKernels extension hands to
  `jax_source` and, from ReactiveKernels 0.1.601, to `cpp_source` through a
  source provider, so the program's JAX module and C++ entries translate it.
  For JAX, `D` is a literal, a data integer (`D = nlags`), or (from
  ReactiveKernels 0.1.604) arithmetic on a data integer such as
  `D = delay_max + 1` (on ReactiveKernels < 0.1.604, pass `nlags = delay_max + 1`
  as data). In a hand-written `@rkppl` model the call runs natively; from BRM
  0.2.527 (ReactiveKernels ≥ 0.1.610, RKPPL ≥ 0.1.393) it also translates
  through `jax_source` and `cpp_source`.
- EpiRenewal's `censored_pmf` is now this function, re-exported; its
  quadrature remains as the method for delays without a closed form. Its
  LogNormal and Gamma masses therefore change by the quadrature's error (below
  1e-6).
- The censored-delay law computes the normal CDF as `erfc(-z / √2) / 2` and
  Γ(a) as `exp(loggamma(a))`, which RK's emitters translate; values are
  unchanged up to rounding. Its functions (`_cd_*`) are recorded with the new
  internal `@_brm_source`, whose source BRM's ReactiveKernels extension serves
  through `register_source_provider!` for the method a call selects; unlike
  `@_brm_traceable` it adds no untyped method, which `cpp_source` refuses.
## 0.2.516

- `StatisticalPreparation.hsgp_periodic_basis` infers a concrete result:
  `(Matrix{Float64}, Vector{Int})` for one axis and
  `(Matrix{Float64}, Matrix{Int})` for several, with or without `by`. A
  `ReactiveKernels` kernel that calls it now prepares under RK's strictest
  type-stability check (`type_stability = :error`, `type_stability_level = :all`).
  Before, the one-axis basis was `hcat` over splatted generators, which inferred
  `Any`, and the several-axis products indexed a `CartesianIndices` of a run-time
  tuple; RK warned that a kernel calling either was not type stable, and native
  Enzyme reverse mode through the splat failed with `MethodError: no method
  matching getindex(::Base.Generator, ::Int64)` in Enzyme's run-time `iterate`
  rule. It now differentiates, also for `hsgp_periodic_basis(zeros(0); k,
  period)[2]`, the harmonic indices alone. The values are unchanged bit for bit. The one-axis basis is now the formula term's own
  (`hsgp(x; cov = :periodic)`), which evaluates a repeated value once.

## 0.2.515

- A callable-source provider can serve an operator with Stan overloads of
  several argument counts. RKBRMI asks `_rk_callable_source!(definitions,
  bindings, entry, f, ::Val{N})` when the program calls `f` with `N` positional
  arguments; its default forwards to the four-argument form, so existing
  providers are unchanged. An RK graph entry takes exactly the arguments its
  call passes, so a provider defines one `::Val{N}` method per count. A program
  calling `f` with several counts, one of them with its own method, gets one
  entry per count: `f` for the first, a fresh name (`f_3`) for each other, and
  each call site calls the entry of its count. A function with no such method
  keeps its one binding.
- On RKBRMI a `do` body passed to a call (`delay(I, past, 15) do d ... end`) is a
  lambda in the emitted program, its calls bound as in a `kernel(...) do` cell,
  instead of an object RKPPL refused. RKPPL does not yet accept a lambda
  argument; examples/EpiRenewal records it as `@test_broken`.
- examples/EpiRenewal runs on RKBRMI: each operator and family is also a
  ReactiveKernels graph (`examples/EpiRenewal/src/rk.jl`), with the Stan
  program's log density and gradient, a JAX module equal to the RK program,
  and a one-population chain that translates to C++.
- examples/EpiRenewal and the renewal page's patch model divide sizes with `÷`:
  StanBlocks reads `/` on two integers as real division (its decision
  `12ehvh9`), so `T = N / P` no longer typed as an index.

## 0.2.514

- RKBRMI mixture membership (`brm_output_draws(rk, draws, names; logical=:y,
  role=:membership)`) now covers mixtures under `censored`, `truncated`,
  `interval_censored` and `weighted(…, fweights)`, which ReactiveKernelsPPL
  refused before 0.1.386. A censored row weighs each component by its CDF at
  or below the lower limit, or by `P(Y >= upper)` at or above the upper one;
  an interval-censored row by its interval mass. Truncation and frequency
  weights leave the membership unchanged. The values match SBBRMI's
  `<response>_membership`.
- Requires ReactiveKernelsPPL 0.1.386 (`[compat]` floor raised from 0.1.377);
  the test and docs environments pin ReactiveKernels main `47591a0f4`
  (RK 0.1.590).

## 0.2.513

- `brm_check_coordinate_transport` accepts a model with no unconstrained
  coordinate, such as one whose only parameter is a one-element simplex
  (`week_simplex ~ Dirichlet(week_effect, 1.0)` with `week_effect = 1`).
  BridgeStan names such a model's coordinates `[""]`. `brm_coordinate_transport`
  already read that as no coordinate, but the check compared the raw names and
  refused the transport it had just built.

## 0.2.512

- `brm_nlme_model` runs the model, while it prepares it, at the unit point with
  the population coefficients and sampled scalars at their prior medians. That
  is where a fit started from `brm_nlme_start(m)` first evaluates the model.
  Before, it ran the model at the zero unconstrained point, so a model with no
  density there could not be prepared: a closed form with two rates is 0 / 0
  where they are equal (a 70 kg subject of an allometric PK model whose
  coefficients are all zero), and an ODE can be unstable at unit rates. The
  model's new `prepared` field holds the point; `unit` is unchanged, and no
  prepared value depends on the point. A coordinate whose prior has no median
  stays at zero. `brm_svi_fit`'s target and the sparse Laplace problems still
  prepare their own queries at the unit point.
- With NLMEEstimation loaded, a point where a numerical method cannot evaluate
  the model (`ReactiveKernels.NumericalFailure`, for example an ODE solve that
  exceeds `maxsteps`) reaches an estimator as a `DomainError` from the
  conditional log-likelihood, gradient, Hessian, Gaussian-moment and Laplace
  protocol methods, with RK's message. `saem`, `focei` and `empirical_bayes`
  then reject that trial point like one with a non-finite density, as compiled
  Stan rejects it and RKBRMI's sampler density is `-Inf` there. Before, the
  failure ended the fit. At the point a search starts from it is still an
  error. BRM's own Laplace mode search still raises the failure.

## 0.2.511

- RKBRMI reads a `MixtureModel` response's per-row component membership, the
  RK form of SBBRMI's `<response>_membership`, at the same address.
  `brm_output(rk, :y; role=:membership)` describes it: name `y_membership`,
  `dims` `(n, K)`, labels `component_1 … component_K`, and `kind = :replayed`,
  because an RK fit writes only its unconstrained draws.
  `brm_output_draws(rk, draws, names; logical=:y, role=:membership)` returns
  draws × n·K from those draws, in SBBRMI's column order (row `i`, component
  `k`, column-major). Rows of `draws` are draws, and `names` are the backend's
  unconstrained coordinate names, in any order. ReactiveKernelsPPL computes
  each row's `w_k f_k(y) / sum_j w_j f_j(y)` in the RK graph as the
  discrete-latent posterior of the row's component.
- Covered: literal, simplex, complementary, expression and per-row weights,
  and heterogeneous components. ReactiveKernelsPPL still refuses a mixture
  under `censored`, `truncated`, `interval_censored` or `weighted`, with an
  error naming the response (ReactiveKernels snag
  `discrete-latents-65a2747e`).

## 0.2.510

- **Breaking:** on RKBRMI, every simplex (an authored `Dirichlet` parameter,
  `mo`/`mo1` increments, R2D2 allocation shares) samples Stan's simplex
  coordinates, because ReactiveKernelsPPL 0.1.377 replaced its stick-breaking
  simplex with Stan's transform (Stan 2.37 and later): the softmax of the
  isometric sum-to-zero map of the `K - 1` free coordinates, with log-Jacobian
  `sum(log, p) + log(K) / 2`. Physical values and densities are unchanged, but
  an RKBRMI unconstrained point, draw or checkpoint saved before this version
  names a different simplex: unconstrain it again from its constrained values,
  for example with `ReactiveKernelsPPL.simplex_unconstrain`.
- `brm_coordinate_transport` pairs RK and Stan simplex coordinates by name. A
  `:simplex` pair's unconstrained values are equal on both backends, so a
  simplex block moves by the transport's permutation like every other paired
  coordinate: `logdensity_offset` no longer includes `-log(K) / 2` per simplex,
  and `brm_rk_to_stan` / `brm_stan_to_rk` accept a transport with simplex
  blocks instead of refusing it. `transport.simplexes` still lists each block
  for the whole-simplex comparison of `brm_check_coordinate_transport`.
- RKBRMI adaptive centring reads an R2D2 share through Stan's simplex, as
  SBBRMI's does, and `adaptive_centering_cells` names `transform = :stan` for
  every simplex atom; `:stick_breaking` is no longer emitted.
- The compat floor is raised to `ReactiveKernelsPPL = "0.1.377"`, so this
  version refuses a ReactiveKernelsPPL with the old simplex transform.

## 0.2.509

- **Collection-cell blocks are stated as their law** (decision `16n6qjf`,
  law era 7). A component called once per record now exposes its Gaussian or
  Student-t group-level blocks and independent HSGP weights in the model
  returned by `rkppl_model`. The standard `rkppl_overlay` reaches each cell
  through its indexed call path, such as `member[i].b_g.z` and
  `member[i].b_g.b = …`, including nested component calls. The sampled
  coordinates, prior, likelihood, density and gradient equal the former
  non-centred program exactly. Earlier program spellings remain recognizable;
  replay on a training backend still uses `reprocess`.
- **Separated CAR fields are stated as their law** (law era 8).
  `RKBRMI(model; car_units=...)` exposes the ICAR field and its component
  sum-to-zero factors in `rkppl_model`. The overlay supplies the separated
  shared and unit coordinates, reconstructs the field, and removes the sum
  factor already included in their density. This covers ICAR, scaled ICAR
  and BYM2 fields while preserving their sampled coordinates and exact target.
- **Stratified group-level blocks are stated as their law** (law era 9).
  `gr(g, by=st)` exposes each level's row `c[j, :]`, drawn with its stratum's
  scales (and Cholesky factor), in `rkppl_model`. The overlay draws the
  standardized `z`, defines `c` from them and writes each observation's row in
  a scoped `@plate` edit, with the non-centred body's arithmetic, so the
  sampled coordinates, density, native gradient and strict per-level
  partitions are unchanged. This covers one-margin and correlated blocks,
  distinct margin priors and blocks inside a component's submodel; stratified
  blocks inside collection cells keep their non-centred body. Earlier programs,
  fitted states and checkpoints remain recognizable as their era. Each level's
  stratum is `sg = s[something.(indexin(levels(g), g))]`, integer positions,
  so a stratum column the model computes (`side = f(h)`) is gathered too
  (`test/derived_columns.jl`): the RK emission module now
  imports `levels` (`DataAPI.levels`, the level source of a `levels(g)` axis)
  for such value calls; before ReactiveKernelsPPL 0.1.339, RKPPL's own
  lowering of a row-by-level definition also called it. A component's body stated as its law now follows the law era
  being emitted, so an earlier era's spelling of a component (a fitted state's
  or checkpoint's) keeps a later era's block, such as a stratified one,
  non-centred, as that era wrote it.
- **A GaussianBlockLaplace carry no longer depends on the CPU's BLAS
  kernels.** Converting, projecting or narrowing a carry rebuilds each small
  block's covariance from its Cholesky factor as `F.L*F.L'`, a triangular
  product that some OpenBLAS kernels round asymmetrically, and the carry
  refused it: "covariance must be finite and symmetric" (a correlated
  Student-t collection fit on one fleet host, `test/rk_law_cell_carries.jl`).
  The rebuilt covariance is now its upper triangle mirrored, the triangle the
  factorization reads, so a host whose product was already symmetric computes
  every carry exactly as before.
- **Compat floors unchanged.** ReactiveKernelsPPL 0.1.334 routes a scoped
  `@plate` row edit into its owning submodel, besides the per-cell LKJ
  factors, joint normal/Student-t slice laws and scoped overlays on submodels
  called inside plate cells these laws also use. 0.2.505's floors,
  ReactiveKernels 0.1.547 and ReactiveKernelsPPL 0.1.354, and its
  ReactiveKernels test pin `4f23b536c` contain them. The test environment
  pins Enzyme dogfood `8d569e33` (0.13.223, libEnzyme `9b12ed29`). It
  carries the `union_payload_loads` repair, which the correlated stratified
  law's gradients need, and `dynamic_entry_reserve_split`, which lets the
  gradient of a row gather `M[idx, :]`, as in grouped `hsgp(x; by=g)` terms,
  compile.

## 0.2.508

- Fixed: on RKBRMI, a mixture whose components have different families
  (`MixtureModel` responses with a shared mixing weight) again computes each
  component's row-invariant work, such as a shared shape or scale, once per
  evaluation, not once per row. Values and gradients are unchanged. The repair
  is in ReactiveKernelsPPL 0.1.356, which now checks a computed probability
  vector shared by every row once, before the rows.
- Fixed: on RKBRMI, predictive laws and draws on a replay whose design omits
  the response work when the response's law reads a matrix product, such as
  `y ~ Normal(X * b, 1)` with a declared `b[1:K]`. For example,
  `reprocess(rk, (; X, K))` followed by `ReactiveKernelsPPL.prepare_predictive`
  now gives one predictive law per row of the design's `X`. Before, preparing
  it raised a `ContractValidationError` ("this binding generates a different
  program"), or for `eta = X * b; y .~ Normal.(eta, 1)` a `DimensionMismatch`,
  because the absent `y` was sized as one entry. The repair is in
  ReactiveKernelsPPL 0.1.358. A literal number beside the product, as in
  `Normal(0.5 .+ X * b, 1)`, is still refused on such a design (an open
  ReactiveKernels todo).
- The compat floor is raised to `ReactiveKernelsPPL = "0.1.358"`.

## 0.2.507

- SBBRMI sum-to-zero blocks (`s2z_groups`) now take a scale prior bounded at
  zero: `sd(...) ~ restricted(F; lower = 0)`, `restricted(F, 0, Inf)` and
  `truncated(F; lower = 0)` (or `truncated(F, 0, Inf)`), for `F` one of Normal,
  LogNormal, Cauchy, Exponential, TDist, LocationScale or Gamma. Before, S2Z
  refused them with "unsupported scale prior" although the conventional block
  took them. The `restricted` forms are `F`'s own law on the positive scale, so
  they emit the same program as plain `F`; the truncated forms differ from it
  by a constant. Exact totals (`total_groups`) follow the same rule and now take
  the `restricted` forms too. A refused scale prior now names its address and
  the supported laws.

## 0.2.506

- A data matrix now contracts with a formula predictor in model-scope
  assignments and likelihood arguments on both backends, including
  `A * exp.(g)` and `A * exp.(g .+ b)`. The predictor's terms supply its
  row count; repeated grouping labels still produce one value per row.
  Builtin dotted scalar calls retain their operand shape for declared
  vectors too, so `A * exp.(z)` contracts when `z` is a declared vector.
  Formula random-effect parametrizations, including SBBRMI sum-to-zero
  blocks, remain available. As for declared vectors, a fresh shape that
  already broadcasts keeps its 0.2.x row-scaling meaning, `.*` explicitly
  scales rows, and replay preserves the fitted choice.

## 0.2.505

- Fixed: on RKBRMI, `mm(g1, g2, ...; normalize=false)` without `weights` gave
  each member weight 1 instead of the documented equal `1/M`. SBBRMI, the
  `mm` docstring and brms (`weights = NULL` gives `1/M` whatever `scale`
  says) all use `1/M`. An RK fit of that spelling now matches SBBRMI: the
  block's contribution per row is divided by `M`, so a fitted scale of such a
  block was `M` times smaller than its SBBRMI counterpart. `brm_description`
  now also states `1/M` there, not `1`. Supplied weights and the default
  `normalize=true` are unchanged.
- Added: a `missing` group label in `mm(g1, g2, ...)` marks an absent member,
  on SBBRMI and RKBRMI, at fit and on replay (`reprocess`, new data). A row
  then belongs to fewer than `M` members, such as a patient seen by two
  physicians in a model that allows three. An absent member has weight 0
  under every weight form, and `missing` is never a level. With supplied
  `weights`, an absent member's weight must be 0 or `missing`. A `missing`
  weight on a present member is refused, and so is a positive weight on an
  absent one. With omitted weights, the members present in a row share it
  equally under the default `normalize=true` (`1/M_j` for `M_j` members) and
  each keep `1/M` under `normalize=false`. A row without any member gets no
  contribution under `normalize=false` and is refused under `normalize=true`,
  which has no total to divide it by. A design bound through
  `rk_design_binder` is refused there in the same way. Before, every `missing`
  group label was refused. Data without `missing` fit as before.
- Changed: `rk_design_binder(rk)(design)` no longer returns an `mm(...)`
  block's raw member columns (its labels, and its supplied weights) when the
  fit's graph reads them only through the members' level positions and
  weights, which the inputs hold. A design with absent members, whose
  member columns hold `missing`, then binds to the fit's graph, which declares
  them without `missing`, under the same input names as a design without. A
  cut that takes `keys(binder(design))` as its inputs needs no change.
- Fixed: a `reprocess` replay whose array columns have other element types
  or ranks than the fit's (member columns holding `missing`, say) builds its
  own kernel instead of sharing the fit's, which ReactiveKernels refused at
  every density or value query as "a different program". A replay with the
  fit's column types still shares the fit's kernel.
- Requires ReactiveKernels 0.1.547 (`[compat]` floor raised from 0.1.517).
  Its JAX host code translates `unique` of a column holding `missing` and
  `nonmissingtype`, so a `jax_source` module of an `mm(...)` block with absent
  members codes the block's levels in its `prepare_data` from the raw labels
  alone, as for any other grouping.
- Requires ReactiveKernelsPPL 0.1.354 (`[compat]` floor raised from 0.1.347).
  From RKPPL 0.1.291 to 0.1.349, every RK binding whose data held a real
  scalar, such as a prior argument read from data, built the model anew, so
  each binding prepared another query type. RKPPL 0.1.350 reuses the retained
  model's construction again: a prior's data scalars give one program and one
  query type, as `test/runtime_numeric_settings.jl` checks.
- Fixed: a design that omits a kernel cell's response observed through a
  caller-owned law (0.2.504) binds one stand-in cell per subject of the
  design, as a built-in family's does, in `reprocess` and
  `rk_design_binder`. Before, the stand-in had one cell whatever the subject
  count. This closes 0.2.504's known gap and comes from ReactiveKernelsPPL
  0.1.354 (RK snag `rkppl-caller-law-f0096ff4`); BRM's code is unchanged.
- `brm_description` of an `mm(...)` term states that a missing label marks an
  absent member. With omitted weights and `normalize=true` it writes the
  weight as `1/M_j`, the share of the row's `M_j` present members. Under
  `normalize=false` it calls the omitted weights unscaled (`1/M`), because a
  row with an absent member no longer sums to one.
- **Breaking:** the RK program of every `mm(...)` block changes. Each member's
  level positions, weights and, when normalized, the row totals are now
  computed by statements that read absent members (`brm_member_level_indices`,
  `brm_member_weights` or `brm_member_presence`, `brm_member_total`). Such a
  model's program identity (SVI and SMC checkpoint and streaming-carry tags)
  therefore changes. Finish existing checkpointed runs of such models on their
  original BRM version, or start fresh checkpoints. Densities are unchanged
  for data without `missing` labels.

## 0.2.504

- Fixed: `reprocess(fit, design)` and `rk_design_binder(fit)(design)` accept
  a design that omits a response observed per index through a caller-owned
  law, such as a `kernel(...)` cell whose response follows an
  `_rk_observation_source!` family (`y[i] .~ LogDensity.(f, ...)`). The
  omitted response binds as arrays per index (an absent stand-in of the
  fit's cell type), so the graph values of new subjects, such as a kernel's
  returned `locations`, evaluate from such a fit. Before this, both refused
  the design with `response_cell_ranks key y must name a dotted plate
  likelihood`. The fix is in ReactiveKernelsPPL 0.1.347, which is now the
  `[compat]` floor; BRM's own code is unchanged. Known gap: the stand-in
  has one cell whatever the design's subject count, where a built-in
  family's has one per subject (RK snag `rkppl-caller-law-f0096ff4`). A
  graph value that does not read the response is unaffected.

## 0.2.503

- Added: an `mm(...)` multi-membership block takes an `|ID|`,
  `(effects | ID | mm(g1, g2; ...))`, on SBBRMI and RKBRMI. The ID is how
  `sd(...)` and `cor(...)` statements address the block: `sd(eta, ID) ~ …`,
  `sd(eta, ID, x) ~ …` and `cor(:, ID) ~ LKJCholesky(K, eta)`. Several
  predictors that name one ID share one correlated block, as with any `|ID|`,
  and each predictor reads it as the weighted sum over its rows' members.
  One ID names one `mm(...)` call: the same members, weights and
  `normalize`. An `|ID|` block takes the shared-block default priors
  (half-normal scales, `LKJ(1)`), as `(1 | ID | g)` does for an ordinary
  grouping. So an intercept-only `(1 | ID | mm(...))` block has a
  half-normal scale where `(1 | mm(...))` keeps its `LogNormal(0, 1)` scale.
  Known values (`sd(...) = value`), Student-t laws, `r2d2` decompositions,
  `cv_groups` and `centered_groups` are refused for such a block, each by
  name.
- Changed: a statement whose address names only a membership column of an
  ID-less `mm(...)` block, such as `sd(eta, g1)` for
  `(1 | mm(g1, g2))`, now errors with that column's block and how to give it
  an ID. Before, the error said only that no `|g1|` block matched. A member
  column does not name the block, which spans all of its member columns.

## 0.2.502

- Changed: `mm(...; weights=(...), normalize=false)` accepts a row whose
  weights are all zero, on SBBRMI and RKBRMI, at fit and on replay
  (`reprocess`, new data). The weights are used as given, so that row gets no
  contribution from the block. This is the exposure form of multiple
  membership, where most rows belong to no level, such as cells that no rule
  change touched. Before, every row needed a positive total under both
  settings, although only `normalize=true` divides by it. The default
  `normalize=true` still refuses a zero total, and its error now names
  `normalize=false`. Negative, missing and non-finite weights are refused as
  before.

## 0.2.501

- Fixed: `RKBRMI(brmi, state)` refused a fitted state (`brm_fitted_state`) as
  "exported from another model" when the model was loaded from another file
  path than the one that exported it, if a function cell (`@brm function`)
  holds a macro call such as `@plate for …`. The state's declaration printed
  that call's `#= file:line =#`, and the replay compared it literally. A
  declaration now reads every such place as `#= line 0 =#`, as a model's
  program has since 0.2.228, so a state exported in one checkout replays in
  another, a moved repository or a deployed app. A state exported earlier,
  with the places, replays too. A model without such a call keeps its
  declaration unchanged.
- An SVI or SMC streaming carry, slice or checkpoint of such a model holds a
  digest of the declaration with its places. It differs from what this version
  computes, as it already did from any other path.

## 0.2.500

- A `Beta` prior on `dar`'s persistence, `ar(:, dar(t)) ~ Beta(2, 2)`, works
  again. StanBlocks 0.2.83 refused it as a "Cyclic parameter dependency while
  resolving `beta`". `dar`'s persistence is named `beta`, like the `Beta`
  family, and 0.2.83 resolved the family to the parameter itself. StanBlocks
  0.2.84 resolves a call head and a distribution's family slot to the function,
  so BRM now requires `StanBlocks = "0.2.84"`. This also fixes the
  "Differenced AR(1)" row of the terms reference, which stopped the docs build.

## 0.2.499

- SBBRMI's `reprocess(sb, design; condition_groups, resample_groups)` accepts a
  reading taken somewhere else than its level, such as last year's count from
  the nearest trip or a coarser one, spelled as deviation terms on the
  reading's location: `log(m_prev) ~ 0 + offset(level) + offset(log_n_prev) +
  (0 + near | reading) + (0 + coarse | reading)`, with `reading` in
  `resample_groups`. The level is drawn from its conditional given its readings
  with their deviations integrated out. Each deviation is then drawn given the
  level: the joint draw is exact for Normal readings and exact up to 24-node
  Gauss–Hermite quadrature for Poisson and NegativeBinomial2 counts.
  A level may have several readings, deviated or not, and each deviation level
  belongs to one reading. With a redrawn grouping that nests the level (a new
  profile), a level with a deviated count reading must have no other reading,
  and the replay refuses it when drawing otherwise. Earlier versions
  refused these readings.

## 0.2.498

- A package or app that depends on BRM resolves again with the KB resolver.
  Since 0.2.490, BRM's `[sources]` pinned SpecialFunctions and StatsFuns at
  exact commits, while the Distributions fork commit it pins declares both at
  their `dogfood` branch. A consumer's resolver reads both tables, and stopped
  with `[sources] conflict for 'SpecialFunctions'` before compiling anything.
  BRM now declares `rev = "dogfood"` for both, as Distributions does. Today
  both branches are at the commits BRM pinned before, so the code a consumer
  loads is unchanged. BRM's test environment, the docs build and
  `docs/start/setup.jl` keep those exact commits.

## 0.2.497

- `rk_design_binder`, `reprocess` and a data-free replay
  (`RKBRMI(brmi, state)`) accept `resample_groups` naming a record field
  (a field a collection member reads, such as `entry.subject` under
  `parentblock(:p)`) on a model that also carries an `optional(...)` prior
  whose address it lacks. Projecting the field previously prepared the
  authored model with that prior still in place and raised "matches no
  `hsgp(...)` term in any linear predictor". The projection now reads the
  model the backend lowers, where the prior is dropped.

## 0.2.496

- `brm_output_tree` labels the vector and matrix parameters of formula terms,
  which previously raised "descriptor cannot name the element axis". Each axis
  says what an element is, labelled with the fitted values the model recorded
  for the term (the `brm_output_tree` docstring has the full table):
  - `mo`/`mo1` increments on `:step`, the fitted level each moves into.
  - `hsgp` weights and spectral densities on `:basis`, per-axis length scales
    on `:input` (the axis columns; a spatial × periodic term's spatial and
    periodic length scales on `:kernel`, `[:space, :period]`); grouped
    `hsgp(...; by = g)` weights, scaled weights and per-level spectral
    densities on `:level × :basis`,
    `cor = multigroup(...)` inducing-grid weights on `:point × :basis`, and
    hyper-predictor level effects and values on `:level`.
  - `s`/`t2` coefficient blocks on `:basis` and their penalty scales on
    `:penalty` (`[:rr, :rn, :nr]` for `t2`).
  - `dar`/`rw` innovations and order-1 sum-to-zero `rw` values on `:step`, the
    fitted times (an order-2 sum-to-zero basis on `:basis`), and `cdar`
    innovations on `:level × :step`.
  - `car` fields on `:level`, the areas: the per-area field and BYM2 noise in
    sorted order, the ICAR field in its component order, scaled-ICAR islands.
  - A term's per-row value (`s_x`, `hsgp_t`, a `mo` design column, …) on
    `:observation`, as per-row block contributions are.

## 0.2.495

- `brm_output_tree` labels a categorical block's coefficient draws. A
  treatment-contrast output (component `:contrasts`, for example from
  `factor(g; ref = "a")`) and a cell-means output (`:cell_means`) are
  `:draw × :coefficient` trees whose coordinates are the fitted levels:
  each contrast's non-reference level, or each cell mean's level, in the
  values and element type `brm_population_effect_coordinates(...).nonreference_levels`
  returns. They previously raised "descriptor cannot name the element axis".
  Labels follow a permuted constrained-name order with the values.

## 0.2.494

- `rk_design_binder(rk; condition_groups=(g=:reading,))`: with it,
  `rk_new_population_effects` draws the new levels of `g` from their
  conditional given the design's readings at each fitted draw, as SBBRMI's
  `reprocess(sb, design; condition_groups)` does. It supports a Normal
  reading, and a Poisson or NegativeBinomial2 count with a log link: closed
  form for a Normal reading, exact rejection for counts. Conditioning reads
  the design, so this draw also binds and checks it. A reading may also read
  one grouping of `resample_groups` that nests `g`, as an intercept with unit
  loading. Its new levels are then drawn jointly with those of `g`, from the
  exact joint conditional.
- SBBRMI's `reprocess(sb, design; condition_groups, resample_groups)` draws the
  same joint conditional when a conditioned reading also reads a grouping of
  `resample_groups` that nests the conditioned one (a new profile shared by
  new slots), where 0.2.490 refused it. Each new level of that grouping is
  drawn from its marginal given the readings of the conditioned levels in it:
  closed form for Normal readings, Gauss–Hermite quadrature of each
  conditioned level for counts. Then each conditioned level is drawn given it.
  This needs StanBlocks 0.2.83 (compat floor raised), whose statements read a
  later submodel's parameter, the conditioned block's fitted scale.

## 0.2.493

- RKBRMI builds a group scale prior whose `restricted` bounds are scalar data,
  `sd(mu, g) ~ restricted(D; lower=lo, upper=hi)` (tested with Normal and
  Student-t laws). The bounds are read from the data when they are bound, and
  a `lo` below 0 is raised to the positive floor there. Before, RKPPL refused
  the emitted `restricted.(D, max(0.0, lo), hi)` with "truncation bounds must
  be literals". Requires `ReactiveKernelsPPL = "0.1.335"`. A finite `hi` and
  `hi = Inf` still select different transforms, so switching between them
  builds another program.

## 0.2.492

- `brm_description` describes the `logit` and `logistic` link functions as the
  fitted model evaluates them. `logit(p) ~ 1 + x` and a cell's `logit(w[i])`
  render as the log-odds `\operatorname{logit}`, whether spelled through
  LogExpFunctions or StanBlocks. A cell's value-position `logistic(eta[i])`,
  or `logistic.(u)`, is LogExpFunctions' sigmoid, which the Stan program
  evaluates as `inv_logit`, and renders as `\operatorname{logit}^{-1}`.
  Before, both were reported as coverage gaps, and the cell's `logistic` was
  identified as Stan's two-parameter logistic distribution. A cell's
  `y[i] ~ logistic(location, scale)` keeps that distribution meaning and stays
  a reported gap. Stan code, descriptors and priors are unchanged.

## 0.2.491

- Refresh maintained source dependencies and app registry locks, including the
  published OrderedCollections 2 and DocStringExtensions 0.10 compatibility
  repairs. Test setup selects OptimizationBase and OptimizationOptimJL from
  one pinned repository alongside the matching Enzyme and EnzymeCore sources.

- Example cards use HTMXObjects' Julia Markdown adapter, retaining their
  Markdown dialect, table spans, sorting and companion rows.
- Runtime `brm` builders preserve Julia's evaluation order for positional and
  keyword arguments, including splats, matching `@brm` for observable effects
  and errors in user callables.
- `dependencies` follows keyword values as well as positional arguments,
  including grouping columns and intermediate predictors used only in keywords.
  It preserves first-visit ordering and deduplicates repeated references.
- `grouping_factors` retains grouped HSGP terms inside nested sums, and
  `hierarchical_outcomes` includes outcomes with those grouped predictors.
- `rk_draw_tree` accepts ordinary matrix-valued draws on `:row` and `:column`
  axes, preserving their backing arrays and views. Matrix plate cells retain
  their existing `:cell` axis.
- Prior-only `RKBRMI` targets retain a restricted prior and its sampled
  dependencies when its probability inside fixed bounds varies with a sampled
  argument. Their density, gradients and coordinate transport agree with Stan.
  Constant-mass restrictions and normalized `truncated` laws still support
  native forward draws; sampled declaration bounds remain unsupported.
- Qualified `BayesianRegressionModels.@brm` works in modules that only import
  BRM. Generated helper macros resolve in BRM, while caller-defined families
  and macros inside constant expressions retain their caller bindings.
- Model descriptions decompose bounded native vector-prior blocks into their
  scalar families and retain each coordinate's lower and upper limits.
- Grouping introspection follows named formula terms and their indexed or
  scaled reads, retaining ordinary random-effect and grouped-HSGP metadata.
- HSGP priors that keep `length_scale_floor` reject data-supplied upper bounds
  at or below the fitted floor, including record-member fields. Replay checks
  the new bound against its fitted or freshly recomputed floor, and member
  failures identify the record key.
- Unread `shares(total)` cell latents retain the exact total's evidence on
  both backends, including one-entry cells. RK resolves their data-sized
  broadcasts with scalar parameters; ordinary normalized unread priors are
  still generated draws.
- Staged `&` interaction operands keep the shared coefficient labels, so
  wildcard and named priors reach their RK coefficients and coordinate
  transport agrees with Stan. `brm_transform_constants` lists fitted
  transforms used only by those interaction operands on RK too.

## 0.2.490

- `reprocess(sb, future; condition_groups = (slot = :prev_total,))` reads a
  count. The reading may be a Poisson or NegativeBinomial2 response with a
  log link. Its predictor must include the conditioned intercept with
  coefficient one, either directly or through one unit `offset(theta)` of a
  predictor that includes it:

  ```julia
  theta ~ 0 + factor(day_type) + (1 | slot)
  log(m_prev) ~ 0 + offset(theta) + offset(log_n_prev)
  prev_total ~ Poisson(m_prev)        # or NegativeBinomial2(m_prev, shape)
  ```

  Each new level's standardized intercept is drawn from its exact conditional
  given all of that level's readings, at each transported draw. The
  conditional is log-concave but not Gaussian. The draw finds the mode by
  Newton steps, bounds the density by an exponential hull from three
  tangents and accepts by rejection. A zero count needs no continuity
  correction. Against the posterior by quadrature
  (`research/condition_groups_count/exp1.jl`, 20,000 draws each), the draws'
  means are within 0.003 and their SDs within 1%: Poisson at counts 0, 3
  and 40, NegativeBinomial2 with shape 2 at counts 0 and 3.
  A Normal reading is conditioned as before; only it emits
  `conditional_moments`.
- A reading whose location, SD or shape reads a grouping named in
  `resample_groups` is refused. Before, a Normal reading's intercept was drawn
  given that grouping's prior draw, which is not their joint conditional.
- `brm_laplace_problem(rk; integrate = …)` makes a Poisson reading like
  `prev_total` above into sparse regression rows, as it already did for a
  NegativeBinomial2 or Normal reading. This covers a Poisson observation whose
  mean is a log-link predictor that reads another predictor. Before, each one
  was a generic per-observation factor. Values and gradients are unchanged,
  but in a 300-row fit (`research/condition_groups_count/fit_probe.jl`) one
  gradient took 0.08–0.11 s and now takes 0.002 s.

## 0.2.489

- Require ReactiveKernels 0.1.517 for correct RK density values and gradients
  when keyed members return nested arrays, including a member whose own
  formula reads a shared site margin. Earlier RK versions could reuse an
  inner output buffer across members, overwriting an earlier member's values.

## 0.2.488

- RK replay accepts authored record-field group selectors through joined
  `parentblock` margins, member-own random effects and grouped HSGPs. Design
  binders expose inputs for RE=0 and new-population effects while preserving
  fitted coordinates and preprocessing, including saved fitted states.
- Partial selections of joined blocks redraw conditionally on retained
  margins at the fitted scales and correlation; Student-t rows preserve their
  fitted mixing weight at retained labels. Record-member population draws
  support unequal and empty level sets and stable draw-position streams.
- Named record-member returns remain public RK graph ports when the parent
  does not consume them. Earlier collection fitted-state programs are
  recognized without changing their fitted coordinates.
- Require ReactiveKernels 0.1.504 and ReactiveKernelsPPL 0.1.332 for nested
  member batches, public per-cell HAVE inputs, independent plate axes and
  frozen nested inputs that replay without their training arrays.

## 0.2.487

- The parts of a component call now carry the same descriptor labels as the
  same statements at model scope. This covers plain calls (`left ~ f(x)`) and
  each member of a record collection (`blocks[entry.id] ~ f(entry)`). For
  example, a member's own `(1 | g)` block, with or without an `sd(...)` prior,
  now has an output with `component=:scale` or `:log_scale`. So
  `brm_outputs(d; submodel=(:blocks, :a), component=(:scale, :log_scale))`
  finds it, and `predictor=` tells several blocks of one member apart.
  Population blocks inside a call get `:coefficients` (with their labels) and
  `:contribution` the same way.
  - On `d.submodels`, these outputs also get the call's own `predictors`,
    `term` and coefficient `labels`. These name the call's formula, so on
    the model-wide `d.outputs` only `component` is filled in.
  - `role` does not change: it still says where the output lives in the
    parent (for example `:group_block` for a collection member).
  - Calls with no fitted model of their own keep their outputs unlabelled.
    These are `@slic` submodels and components inside a `@plate` cell.

## 0.2.486

- `population_draws` and `transport_draws` accept `BRMDescriptor` inputs,
  reusing their stored Stan trace. Model and plan inputs share one lazy
  output-placement lookup per argument within each call, eliminating repeated
  full-model tracing across ordinary effects, grouped smooths, record members
  and total-coefficient blocks, including centered resampling's scale bounds.
  Coordinate mapping and seeded randomness are
  unchanged; descriptors can be mixed with model or plan transport inputs.

## 0.2.485

- `GaussianBlockLaplace()` automatically certifies Gaussian outer coefficients
  and unit effects conditional on collection members, including correlated
  Student-t members. A shared HSGP field is optional. Prepared dependencies must
  establish that member laws and returns are independent of the integrated block;
  unknown or nonlinear outer dependence remains refused.
- The conditional Gaussian engine uses first derivatives: observation
  pushforwards/pullbacks apply exact likelihood precision, and antithetic joint
  scores estimate the marginal gradient through Fisher's identity. Method and
  saved-state layouts are retained; numerical trajectories change from the earlier
  estimator. `trace_krylovdim` now caps the score covariance root, and
  `correction_krylovdim` its inner precision solves.
- **Breaking:** `diagnostics.laplace.calls` reports `likelihood_precision` and
  `score_pairs` in place of `likelihood_hvp` and `likelihood_third`. Projection counters
  likewise use `likelihood_precision`.
- Active carry projection forms transformed reference covariances as Gram
  products, preserving symmetry through rounding for multivariate blocks.

## 0.2.484

- `SBBRMI` covariate population replay preserves fitted preprocessing inside
  record collection members. With `freeze_constants=true`, resampling modeled
  covariates keeps each member's transform anchors, HSGP basis domain and
  length-scale floor while evaluating the new rows. Previously this path
  refitted member constants, changing predictions and potentially making a
  bounded length-scale prior invalid on a wider replay grid.

## 0.2.483

- `rk_new_population_effects` supports saved fitted backends opened without
  resampling when `resample_groups` is enabled later on `rk_design_binder`.
  New group levels are computed from the reporting design's grouping columns,
  including for archived grouped HSGP fits, without requiring training rows.

## 0.2.482

- **Breaking:** `brm_summarize_draws` and the conditional prediction,
  comparison and slope plots now require `using TreeArrays` (0.2.5 or later).
  Summaries delegate to its named-axis reductions. Shortest intervals contain
  `ceil(p * n)` draws instead of `floor(p * n) + 1`; for `1:100` at mass 0.9,
  the interval is `(1, 90)` instead of `(1, 91)`. Row fields, corrected standard
  deviations and equal-tailed quantiles are unchanged.
- Adaptive centering uses the existing `LogExpFunctions.log1pexp` dependency
  for softplus, including the smooth coordinate-only HSGP scale floor.

## 0.2.481

- `brm_fitted_state` exports fitted preprocessing inside record collection
  members, including local grouping levels and centered covariates. Their
  summaries are retained independently for each keyed member, so serialized
  states reopen with changed rows and record order without training columns.

## 0.2.480

- Reopening `RKBRMI(brmi, state)` from a `BRMFittedState` preserves record
  collection and observed-member metadata. Record components whose formulas
  read their own covariates now reopen as they do through live `reprocess`,
  including observations that select rows of a returned member vector.
  Previously reconstruction could discard that metadata and reject a member
  covariate as not being a data column.

## 0.2.479

- `rk_centering_cells` exports random-effect cells whose population location
  includes a lone scalar intercept, such as `mu ~ 1 + (1 | g)`. The intercept
  uses the same level projection as numeric population columns, including for
  random slopes, so native and emitted JAX cell endpoints agree.

## 0.2.478

- **Requires ReactiveKernelsPPL 0.1.311.** JAX emission from a fresh `RKBRMI`
  binding exports opaque data-only definitions as module inputs without
  requiring a native query first. `rk_bound_data(rk, source)` supplies their
  values; translatable design matrices remain computed in the graph.

## 0.2.477

- Require ReactiveKernels 0.1.474 for flat-row grouped observations in
  minibatch SVI. This release evaluates undotted elementwise array arithmetic,
  including unary `-CL`, at a cell's selected rows instead of rejecting the
  partition as nonlocal. The existing test pin contains the repair;
  the ReactiveKernelsPPL floor remains 0.1.304.

## 0.2.476

- `RKBRMI` accepts Student-t scale priors written as
  `LocationScale(location, scale, TDist(df))` on addressed HSGP and group
  terms, including `truncated` and `restricted` wrappers. These priors use
  the same native Student-t translation as declared scalar parameters,
  preserving their bounds and the normalization of explicit truncation.
  Previously bounded addressed Student-t priors failed during construction
  with an unknown `brm_value_function` distribution.

## 0.2.475

- `brm_coordinate_transport` pairs a record component member's own
  random-effect block by member key, grouping level and predictor/coefficient
  margin. Scales, standardized draws and Student-t
  mixing weights use the same semantic matching as model-scope blocks,
  including known scales, known correlations and unequal member group counts.
  Population coefficients and local random effects can occur together in the
  same member. Stratified member blocks and sampled member correlation factors
  still require backend lowering support.

## 0.2.474

- `rk_generated_draws` applies the standard non-centred overlay to
  omitted-response law blocks inside `@generate`, including Hilbert-space
  Gaussian process (HSGP) terms, group effects and components. This preserves
  the completed replay's parameter coordinates. Previously these calls failed
  with "where no standard overlay reaches". As before, each omitted law needs
  a normalized generator.

## 0.2.473

- **Requires ReactiveKernelsPPL 0.1.304.** A model with a group-level block
  (`z[levels(g), 1:K]`, an elementwise two-axis array prior) refused every
  per-unit density-factor query on earlier RKPPL (`plate_partition: a
  partition runs over a one-dimensional plate domain; this plate's domain has
  2 dimensions`), so `brm_svi_fit` could not minibatch such a model when its
  units also own an authored vector. 0.1.304 runs that plate over the
  entries' column-major positions; each unit reads its level's whole row.
  BRM's emission is unchanged. The test environment pins ReactiveKernels
  `743c08b2e` (RK 0.1.474, RKPPL 0.1.304).

## 0.2.472

- **Non-centred completions with known group totals are stated as their law**
  (decision `16n6qjf`, law era 6). With `RKBRMI(brmi; completions =
  :noncentered)`, a `mi(x)::shares(total, rows)` completion's call in the
  emitted RKPPL program (`rkppl_model(rk)`) now holds the centred law: its free
  entries under the covariate's law and its grouped entries as one joint
  latent of shares. `rkppl_overlay(rk)` re-spells it non-centred: standardized
  `x.z_free`, the grouped entries' `x.z_shares`, their share values and each
  group's term, observed through the placeholder the call passes
  (`x_shares_weights .~ …`). The call keeps passing that placeholder and the
  share coordinates' axis, which only the overlay reads. Coordinates and the
  prior, likelihood and sampler densities and gradient are exactly those of
  the release before (`test/rk_law_overlay.jl`). A completion whose free
  entries' law is not location-scale (a Gamma, a bounded law) keeps its
  non-centred body.
- A checkpoint an earlier BRM wrote for such a model is recognised as the
  non-centred spelling it is (`_rk_older_spellings`).
- **A fitted state of a fit with non-centred completions replays.**
  `RKBRMI(brmi, brm_fitted_state(rk))` for a fit
  `rk = RKBRMI(brmi; completions = :noncentered)` (or a collection of `mi`
  sources) was refused as a model "this version emits differently": the
  data-free replay planned centred completions. It now reads the
  parametrization from the state's program (the sources whose standardized
  draws it declares) and replays as `reprocess(rk, design)` does: the same
  completions, program and density (`test/rk_fitted_state.jl`). States of
  earlier law eras replay as this BRM's (`test/rk_law_checkpoints.jl`). The
  state's format is unchanged.

## 0.2.471

- New-population level sets are computed directly by a cut of the built
  RKPPL model. The duplicate level-set kernel and its statement walker are
  removed. The draw still reads only the grouping columns and leaves design
  validation to `binder(design)`. Requires ReactiveKernelsPPL 0.1.302, which
  retains data-only definitions as graph producers.

## 0.2.470

- `rk_new_population_effects` reads a design only through its columns of the
  resampled groupings. A cut of the model computes their level sets from those
  columns, and the level counts size the new levels' draws. A design that
  differs only in other values (amounts, times, covariates, the number of rows)
  now costs what a repeated design costs and draws the same effects, however
  many such designs a caller cycles through. The binder's cache of its eight
  most recent designs (0.2.460) is gone, and with it the full binding of every
  other design.
- The draw no longer binds or checks the rest of the design. `binder(design)`
  still refuses a design exactly as before, for example one with an unseen
  level of a grouping that is not resampled; a draw for such a design now
  returns its effects. A design without a resampled grouping's column is an
  `ArgumentError` naming the column.

## 0.2.469

- **A plain component's `hsgp` term over a data column builds on RKBRMI.** A
  component (`@brm function`) called once, as `mu ~ f(x)`, whose body holds
  `hsgp(x; …)` over one of its inputs failed with an internal
  `KeyError: key :hsgp_x_modes not found`. The term's mode counts and boundary
  are settings with no data column in the calling program; the call now names
  them as fit-role inputs of their own, as a collection member's are. The
  model is exactly the term written inline, its coordinates under `mu.`: log
  density, replay on new rows, and a data-free backend from its fitted state
  (`test/component_plain_hsgp.jl`). Its weights are stated as their law inside
  the component (law era 5), checked exact in `test/rk_law_overlay.jl`.

## 0.2.468

- **Blocks inside a component's submodel are stated as their law** (decision
  `16n6qjf`, law era 5). A component (`@brm function`) called as
  `mu ~ f(...)` becomes its own submodel in the RKPPL program RKBRMI emits.
  Its group-level blocks, and any other block the top level states as its
  law, are now stated as their law there too. `rkppl_overlay(rk)` reaches them
  through the call: `mu.b_g.z`, `mu.b_g.b = …`, or `mu.inner.b_g.z` for a
  component nested in another. Coordinates, log density and gradient are
  exactly those of the release before (`test/rk_law_overlay.jl`). A
  collection cell's blocks keep the non-centred body.
- A fitted state an earlier BRM wrote for a model with such a component
  replays as this BRM's (`test/rk_law_checkpoints.jl`): BRM emits the
  program again in the spelling that wrote it, where the component's blocks
  are non-centred.

## 0.2.467

- **`rk_centering_cells` gathers a factor's level shares as `V[index]`** and
  requires ReactiveKernels 0.1.463, whose `jax_source` translates a gather by
  an integer index array of any rank (RK snag `jax-source-refus-1545eea9`). The
  merged program's location definition reads
  `vec(sum(weights .* V[index]; dims = 2))` in place of the equivalent
  `reshape(V[vec(index)], size(index, 1), :)` of 0.2.466; values, the module's
  inputs and the program without the call are unchanged. BRM's tests pin
  ReactiveKernels `d9f3be8b1` (RK 0.1.463, RKPPL 0.1.298).

## 0.2.466

- **`rk_centering_cells(rk)`: an RKBRMI's adaptive-centring cells as the
  `cells` of ReactiveKernelsPPL's `jax_source`** (decision `14cvta4`).
  `c = rk_centering_cells(rk)` returns `(; model, plan, cells, design,
  skipped)`, and `jax_source(c.model, c.plan; cells = c.cells)` emits the
  program with those cells as a runtime chart: the module's `endpoints`
  realize the map `adaptive_centering_cells` states for the covered rows, and
  `rk_bound_data(rk, src)` gives its inputs as before. `model` and `plan` are
  `rk`'s program with each cell's location and log scale appended as
  definitions that read the program's own values: a random-effect cell's
  location projects the predictor's population coefficients (the matched
  coefficient, numeric columns and factor levels) on its level's design
  with least-squares weights that data-only definitions compute from the
  program's level index, design column and population design; its log scale
  is the log of the block's scale; an HSGP cell's log scale is the log of the
  program's spectral scales with the map's smooth floor. `design` names the
  program values holding each latent's level index and levels, or its axes,
  fitted basis and spectral scales; `skipped` lists every row not covered,
  with its reason. Covered: one-term random-effect blocks with an ordinary
  scale (centred on 0 or on their predictor's population coefficients,
  through a grouping with one random-effect column on that predictor) and the
  basis weights of ungrouped HSGP terms. Nothing changes without the call:
  `rk` is not modified and `jax_source(rk.model, rk_bound_plan(rk))` emits the
  same text. Adds the program helpers `brm_level_projection`,
  `brm_level_share_index`, `brm_level_share_weights` and
  `brm_centering_log_scale` (`test/rk_centering_cells.jl`).

## 0.2.465

- BRM requires ReactiveKernelsPPL 0.1.297 (was 0.1.291), the release its
  tests already pin. With 0.1.291, `brm_svi_fit` could not minibatch a
  per-subject model: preparing its partition threw `PartitionLocalityError`
  (`_ppl_range_values(…) has no row form`) for the per-subject `@plate` cell
  BRM emits, and a nested-units model threw `PlanningError: authored call
  argument dependencies are cyclic`. With 0.1.291, the explicit joint-response
  rows of 0.2.458 also took the general density path, which made a joint
  model's density and gradient about 75 times (5 rows) to 2000 times
  (400 rows) slower than the bracketed form. 0.1.297 lowers those rows to the
  same structural joint response as the bracketed form. BRM's code is
  unchanged.

## 0.2.464

- `jax_source(rk.model, rk_bound_plan(rk))` emits a working module for a keyed
  component collection (`for entry in records; coll[entry.id] ~
  component(entry); end`) whose members return a number for some records and
  a vector for others, or vectors of different lengths, as when a parent
  `@plate` reads them with `brm_subject_value(values[j], i)`. Before, the
  emitter refused the member join (`JAXEmissionError: the function
  `_brm_member_vectors` has loops or branches`), and with that fixed the
  module failed in Python on the join of rows of different lengths. BRM's
  join no longer loops, and ReactiveKernels 0.1.455 joins vectors of vectors
  row by row, so the `[compat]` floor is now `ReactiveKernels = "0.1.455"`.
  Native values are unchanged. `test/rk_jax_models.jl`, "keyed members of
  mixed shape", checks both member orders, every member a vector, every
  member a number, and two variants returning vectors of lengths 3 and 4
  against native RK in value and gradient (snag `jax-source-membe-a8a378ae`).
  Since ReactiveKernels 0.1.447, `jax_source` refuses a model with an
  `interval_censored(Normal(...))` response (`a throw that depends on data has
  no JAX translation`) until RK masks its declared rules' input checks to the
  lanes that take them (RK todo `17a1mb4`); `test/rk_jax_models.jl` marks that
  case broken. Its native fit is unaffected.

## 0.2.463

- **Correlated Student-t group-level blocks are stated as their law**
  (decision `16n6qjf`, law era 4). In the RKPPL program RKBRMI emits, a block
  `(1 + x | p | g)` with `ranef(:, p) ~ TDist(nu)` states its level rows as
  `eachrow(b[1:length(levels(g)), 1:K]) .~ MvTDistCholesky(nu, zeros(K), tau .* L)`:
  each row is multivariate Student-t with `nu` degrees of freedom and scale
  `Diagonal(tau) * L * L' * Diagonal(tau)`, with a sampled or known
  correlation and sampled or known scales. The backend samples the block as
  before, through BRM's standard overlay: the standardized `z`, one mixing
  weight per level `w ~ InverseGamma(nu / 2, nu / 2)`, and
  `b = sqrt.(w) .* (z * transpose(tau .* L))`. Coordinates, log density and
  gradient are exactly those of the release before (`test/rk_law_overlay.jl`).
  A collection cell's block keeps the non-centred body. Requires
  ReactiveKernelsPPL 0.1.290 for `MvTDistCholesky`; BRM's floor is already
  above it.
- A fitted state an earlier BRM wrote for a model with such a block replays
  as this BRM's (`test/rk_law_checkpoints.jl`): BRM emits the program again in
  the spelling that wrote it, where the block is non-centred.

## 0.2.462

- A `reprocess` design, or a data-free replay of a fitted state, that omits a
  response the fit observed with one array per plate index (`ya[i] ~
  Normal(loc[i], s)` over `ya = [[0.3, 0.9], [-0.2], …]`) binds that response
  absent in the fit's cells. The replay prepares on the fit's graph, whose
  input for the response holds one vector per index, and ReactiveKernels
  0.1.443 and later check every bound value against that input: the flat
  placeholder bound before was refused with a `MethodError` from
  `_AuthoredInputCheck`, so no value of the design could be read
  (`rk_draw_values`, `rk_generated_replay`, `rk_design_binder` on such a
  design). `rk_generated_replay` supplies that cell rank too; its
  `response_cell_ranks` is needed only for a response the fit did not observe.

## 0.2.461

- **HSGP basis weights are stated as their law** (decision `16n6qjf`, law era
  3). In the RKPPL program RKBRMI emits, an HSGP term's submodel states its
  basis coefficients as `beta[…] .~ Normal.(0, spectral_scale)`: each basis
  function's coefficient has the square root of the covariance's spectral
  density at its frequency as its scale. The backend samples them as before,
  through BRM's standard overlay: `hsgp_x.beta_raw` (an ungrouped term) or
  `hsgp_x.z` (`by=`, one row per level) `~ Normal(0, 1)`, and `beta` their
  product with the spectral scales. This covers ungrouped, grouped, periodic
  and anisotropic terms and scales a hyper-predictor sets by level.
  Coordinates, log density and gradient are exactly those of the release
  before (`test/rk_law_overlay.jl`). Level-correlated (`cor=`) and multigroup
  weights, a spatial × periodic term, an HSGP field of a value model and a
  term in a collection cell keep the non-centred body.
- A fitted state, SVI optimizer checkpoint, streaming carry or
  GaussianBlockLaplace carry an earlier BRM wrote for a model with such a term
  replays or continues: BRM emits the program again in the spelling that wrote
  it. Where the two spellings differ only in an HSGP term, an SVI continuation
  agrees with the older spelling's own to rounding (one ulp of the variational
  mean in `test/rk_law_checkpoints.jl`), not bit for bit.

## 0.2.460

- `rk_new_population_effects` prepares its two ReactiveKernels readers once
  per design binder, at the first call, instead of binding the design and
  preparing both again on every call. The seed's streams and the new levels'
  shapes are now inputs of the prepared draw, so a later call with another
  seed, draw count or draw positions only draws and transforms the effects. A
  design equal to one of the binder's eight most recent designs also skips
  binding and layout; any other design is bound and checked as before. Values
  are unchanged. On test models drawing 100 new subjects, a repeated warm call
  went from 6-23 ms, mostly fixed whatever the number of draws, to the draw
  itself: 0.3-0.5 ms for one draw, 3-10 ms for 400. A design the binder has
  not seen recently still costs about what a call did before, most of it
  binding the design.

## 0.2.459

- A record member's own grouping is reachable by the population routes on
  SBBRMI. A component repeated over records can group a smooth by a record
  field of its own, `hsgp(entry.time; by = entry.time_subject)`, or carry a
  member-local `(1 | q | entry.site)` block, so each member has its own fitted
  levels. That grouping is now selected by its record field, as a
  `parentblock` margin is (0.2.373):

  ```julia
  replay = reprocess(fit, rows; resample_groups = [:subject, :time_subject])
  population_draws(fit, draws, unc; groups = :time_subject)       # RE = 0
  population_model(replay; groups = [:subject, :time_subject])    # RE = 0, new levels
  ```

  `resample_groups` draws every level the member's replay rows name, levels
  the member was not fitted on included, in generated quantities from the
  member's fitted amplitude and length scale (or fitted covariance). Before,
  member replay was always frozen: a level the member had not seen was refused,
  and a population replay kept each fitted level's own member curve.
  `population_draws` and `population_model` zero every member's term. Naming
  `:subject` alone still leaves a member grouped by `entry.time_subject`
  fitted. Together with `resample_covariates`, a member field is refused for
  now; RKBRMI does not reach member groupings yet.
- A frozen replay that meets a level a member was not fitted on names the
  member, `(collection, key)`, and the `resample_groups` selector that draws it.
- `population_model` resolves a random-effect submodel the fitted body names
  through a `GlobalRef`, as every SBBRMI built with `mod =` a caller module does
  since 0.2.443. It used to stop with "emitted by an unrecognized callee".

## 0.2.458

- Joint-response formulas keep their BRM spelling, for example
  `[y1, y2] ~ MvNormalCholesky([mu1, mu2], L)`, and emit explicit Julia
  row draws on RK:
  `eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))`.
  An intercept-only mean retains its row-aligned vector beside a varying
  mean. This requires ReactiveKernelsPPL 0.1.291.
- Joint-response fitted states retain the outcome column metadata needed
  for replay and recognize the former joint-observation spelling.
  Checkpoint program fingerprints retain that spelling without executing
  it; the change to printed source alone does not change model identity.

## 0.2.457

- **More RKBRMI blocks are stated as their law** (decision `16n6qjf`, "the
  model is the model"; 0.2.451 converted the first ones). The RKPPL program
  BRM emits now also states these group-level blocks as their law, and the
  backend samples them through BRM's standard overlay as before:
  - a block whose scales an R2D2M2 budget supplies (`sd(:, ID) ~ r2d2(…)`),
    and a block with a known correlation (`cor(:, ID) = R`): the same
    `b[…] .~ Normal.(0, tau[1])` or `eachrow(b[…]) .~
    MvNormalCholesky(zeros(K), tau .* L)` as a block with sampled scales,
    with `tau` or `L` an input of the definition;
  - a one-margin Student-t block (`ranef(:, ID) ~ TDist(nu)` on a `(1 | ID | g)`
    block): `b[1:length(levels(g)), 1:1] .~ StudentT.(nu, 0, tau[1])`. Its
    overlay is the scale mixture the block was sampled as: `b_g.z` as
    before, one mixing weight per level `b_g.w[…] .~ InverseGamma.(nu / 2,
    nu / 2)`, and `b_g.b = sqrt.(b_g.w) .* (b_g.z .* b_g.tau[1])`.

  Coordinates, log density and gradient are exactly those of the release before
  (`test/rk_law_overlay.jl`), so draws, starts, transport and replays are
  unchanged. A correlated Student-t block keeps its non-centred body for now:
  its law, `MvTDistCholesky`, arrived in ReactiveKernelsPPL 0.1.290, which BRM
  does not test against yet. Stratified blocks, a block inside a
  component's submodel or a collection cell, HSGP weights, `mi` shares and
  totals and `car` units are still non-centred in the model itself.
- A fitted state, SVI optimizer checkpoint, streaming carry or
  GaussianBlockLaplace carry that BRM 0.2.451 or a later release before this
  one wrote for a model with such a block replays or continues, as one of the
  non-centred spelling through 0.2.450 does: BRM emits the program again in the
  spelling that wrote it and continues on the current backend. Still refused across
  0.2.457 for such a model, as across 0.2.451: an SMC checkpoint, a carried
  posterior, a filter state, and an SVI slice state or start.

## 0.2.456

- A block whose data-only assignment indexes with a bare colon can use a range
  in the same block again. For example, `z = d[:, 2]` beside
  `u = d[1:length(t), 1]`:

  ```julia
  @brm data begin
      d = derived_design(t)
      z = d[:, 2]
      u = d[1:length(t), 1]
      mu ~ 1 + z + u
      y ~ Normal(mu, sigma)
  end
  ```

  `@brm` refused such a block at expansion. A bare `:` reads as a column
  (0.2.83), so the range's `:` looked like a call of that column, which the
  formula-callee check (0.2.301) refuses. The check now lets the colon
  through, and both backends read it as `Colon()`.

## 0.2.455

- `rk_design_binder` keeps the first replay's input names and order on later
  designs of the same kind. Caching an HSGP's fitted basis no longer adds an
  input on the second call, so a reader prepared once accepts every design.
  Fitted bases remain cached internally; data-free fitted-state bindings
  retain their existing frozen inputs, and resampled groups retain the fit's
  coordinates.
- Cached designs also retain the replay's response cell ranks: an omitted
  gathered response stays an array-of-cells placeholder on later designs.

## 0.2.454

- **Breaking:** Separate plain random-effect terms on the same predictor and
  grouping now define independent covariance blocks on both SB and RK, with
  or without grouping-column priors. For example, `(1 + x | g) + (0 + z | g)`
  has a correlated intercept/slope block independent of the `z` slope.
  To retain joint correlation, write `(1 + x + z | g)` or give both terms
  the same explicit `|ID|`. Previously SB coalesced plain terms; addressing
  repeated terms with `sd(lp, g)` could fail with an internal column mismatch.
- Grouping-column `sd` and `ranef` statements reach every matching independent
  block. `cor(lp, g)` must select exactly one correlated block; an ambiguous
  address asks for distinct explicit IDs. Repeated scalar intercepts retain
  the ordinary lognormal scale default when no scale statement reaches them.
- Repeated explicit-ID declarations now share all their columns correctly,
  including categorical coding, predictor gathers and noncontiguous slices.

## 0.2.453

- Two Stan-backend (`SBBRMI`) features work again. Both had thrown
  `UndefVarError` since 0.2.443, when StanBlocks became a weak dependency:
  - `reprocess(sb, data; resample_groups=...)` over a joined `|ID|`
    group-level block;
  - building an `SBBRMI` whose group-level term correlates the levels of
    its grouping, `(0 + t | gr(g; cor=Omega))`.

  Since 0.2.443, BRM's SLIC submodels (`_sb_joint_level_redraw`,
  `ranef_correlated_draws`, …) are defined in the StanBlocks extension, but
  these two emitters looked them up in BRM's own module. They now read them
  through `brm_stan_submodel`.

## 0.2.452

- The ReactiveKernels compat floor is 0.1.436 and the ReactiveKernelsPPL
  floor 0.1.281 (test pin `c749c6a5b`). In a cell factor, ReactiveKernels
  0.1.436 reads the length of a gather by an integer index array from the
  index. An `AR1Normal` plate cell's per-entry summand
  therefore no longer copies its series' `time` column on each call to read
  its scan bound `length(t[rows[g]])` (ReactiveKernels snag
  `per-entry-scan-t-6139072c`). One summand call allocates about 139 KB
  however long its series is; at 0.1.433 it was about 145 KB plus 8 bytes per
  row of its series. Values and gradients are unchanged.
- On the toy of 0.2.450 (4 series, 84 hourly rows per week, one weekly
  `cdar` walk each), one sparse Laplace gradient now allocates 0.56 / 1.11 /
  2.23 / 4.46 / 8.92 GB at 2 / 4 / 8 / 16 / 32 weeks. That is exactly 2.00×
  per doubling, against 2.16× from 16 to 32 weeks before. It takes 1.74 /
  3.22 / 6.29 s at 8 / 16 / 32 weeks (median of 7 warm gradients, one CPU,
  loaded host), where 0.2.450 took 1.74 / 3.59 / 8.55 s (single readings).
  Both memory and
  time are now linear in the weeks, at about 280 MB and 0.2 s per week of
  these four series.

## 0.2.451

- **The model is the model on RKBRMI.** The RKPPL program BRM emits states
  each Gaussian group-level block and each non-centred `mi(x)` completion as
  its law, and the parametrization the backend samples is applied afterwards
  as BRM's standard overlay, with RKPPL's `merge`. A `(1 | g)` block reads
  `b[1:length(levels(g)), 1:1] .~ Normal.(0, tau[1])`, a correlated
  `(1 + x | g)` block `eachrow(b[1:length(levels(g)), 1:K]) .~
  MvNormalCholesky(zeros(K), tau .* L)`, and under `completions =
  :noncentered` a missing covariate's entries `y_mis[axes(rows, 1)] .~
  Normal.(mu, sigma)`, the program `completions = :centered` emits. The
  backend lowers that program merged with the overlay `b_g.z[…] .~
  Normal.(0, 1)`, `b_g.b = b_g.z .* b_g.tau[1]` (`b_g.z * transpose(b_g.tau
  .* b_g.L)`; `xm.z_mis`, `xm.y_mis = …` for a completion). Its coordinates,
  log density and gradient are exactly those of the former non-centred
  program, so draws, starts, the coordinate transport, NLME unit draws,
  adaptive centring and replays are unchanged.
  - `rkppl_model(rk)` and `rkppl_source(rk)` return the model as written.
    A consumer that pairs a model with `rk_bound_plan(rk)` (the SMC filter
    extension does) needs the sampled one, model plus overlay.
  - New: `rkppl_overlay(rk)` returns the overlay as an `Expr` (`nothing`
    when no block is stated as its law), so `merge(rkppl_model(rk),
    rkppl_overlay(rk))` is the program the backend samples, and
    `rkppl_source(rk; part = :overlay)` prints it.
  - Student-t, known-correlation, supplied-scale (R2D2M2) and stratified
    blocks, a block inside a component's submodel or a collection cell,
    HSGP weights, `mi` shares and totals and `car` units keep their
    non-centred bodies for now.
  - The program a fitted state, a checkpoint or a carried posterior stores
    holds the overlay too, as `overlay:` statements after the main ones: it
    fixes the parametrization their coordinates are in.
  - A fitted state saved by an earlier BRM still replays: its program is
    compared with the non-centred spelling as an earlier era.
  - An SVI checkpoint that BRM 0.2.441 to 0.2.450 wrote for a model with
    such a block continues, as 0.2.443 continues one of the smooth-term
    spelling: an optimizer checkpoint (`brm_svi_resume`), a streaming carry
    (`brm_svi_fit(carry, window)`, a GaussianBlockLaplace carry too) and a
    window's optimizer checkpoint. BRM builds the same backend in the
    non-centred spelling, checks the checkpoint against it and continues on
    the current backend; no coordinate is renamed, and the continuation is
    the earlier version's own. A checkpoint of the smooth-term spelling
    through 0.2.440 still continues: that spelling is non-centred too.
  - Still refused across 0.2.451, for a model with such a block: an SMC
    checkpoint, a carried posterior and a filter state, which
    ReactiveKernelsPPL binds to the program that wrote them, and an SVI
    slice state or start (`brm_svi_combine`, `start=`). Finish such a run on
    the version that started it, or start it again.
  - `emit_rk_artifact` writes v5 artifacts, which add `laws` (the
    standard overlay) to v4's keys; `rk_translate_artifact` applies it.
  - Needs ReactiveKernelsPPL 0.1.280 (a merged model lowers with `frozen`
    and `cache`; 0.1.278: a scoped `merge` appends a local to a submodel
    call; 0.1.277: a definition as a slice declaration's axis) and
    ReactiveKernels 0.1.428 (a HAVE port batched by the name of a submodel
    call that returns a local, as a law block's call does), within the
    0.1.433 floor.

## 0.2.450

- The ReactiveKernels compat floor is 0.1.433 and the ReactiveKernelsPPL
  floor 0.1.274. With them, the sparse Laplace of an `AR1Normal` plate cell
  over a walk its `mu` reads (`brm_laplace_problem(rk; integrate = (:serie_w,))`
  for `level ~ 0 + serie_w + cdar(woche_w; by = serie_w)`, `mu ~ 0 +
  offset(level[pos_w]) + x`) separates by series and by row. ReactiveKernelsPPL
  0.1.274 makes each entry of an observed `@scan` whose bound is data one
  summand, so the cell takes the sum route. ReactiveKernels 0.1.419 keeps a
  cell's `mu[rows[g]]` at its own series' states through `X * beta`. From
  `322a674fb` (0.1.433) a summand reading the cdar state frame's `vec(eta)`
  reads only its own and its lag's weekly states. `max_cell_width` therefore
  counts at most two states per summand, not the whole series. Values and
  gradients are unchanged. ReactiveKernels `main` already read 0.1.433 one
  commit before `322a674fb`, so only `322a674fb` or later carries the last fix.
- On a toy of 4 series with 84 hourly rows per week and one weekly `cdar` walk
  each, one gradient allocates 0.57 / 1.16 / 2.36 / 4.92 / 10.6 GB and takes
  0.60 / 0.59 / 1.74 / 3.59 / 8.55 s at 2 / 4 / 8 / 16 / 32 weeks. The
  problem has one component of W states per series. At ReactiveKernels 0.1.407
  it had one component of all states, and a gradient allocated 0.45 / 3.1 /
  23.6 GB at 2 / 4 / 8 weeks. The bytes still grow slightly faster than the
  rows (2.16× from 16 to 32 weeks): each summand call allocates about 145 KB
  plus one copy of its series' `time` column (ReactiveKernels snag
  `per-entry-scan-t-6139072c`).
- `test/ar1_normal_laplace.jl` also checks that there is one summand per row
  and that each reads at most two weekly states. At 4 weeks, every summand
  read all four before `322a674fb`.

## 0.2.449

- An RK program that binds no observation (a prior-only program) plans its
  prior from BRM's own program, so it builds, draws (`rk_prior_draws`) and
  replays (`reprocess`) without StanBlocks loaded. On 0.2.444–0.2.448 it
  raised an error naming `using StanBlocks`. The same holds for the omitted
  responses that `rk_generated_draws` completes on a bound program. With
  StanBlocks loaded, the classification is unchanged: the omitted responses
  are the observations the Stan backend's declaration plan names, and a
  restricted prior whose mass moves with a sampled value still refuses
  prior draws ("keeps sampled parameters"; it now names only the restricted
  declaration, not its ancestors), as does a measured covariate (`me(x, sd)`,
  named by its latent `me_x`).
- `RKBRMI(...).plan` of such a program no longer carries the Stan backend's
  `GenerativePlan`: its `responses` field names the omitted top-level
  responses. `show_rk_plan` lists them in place of the generative snapshot.

## 0.2.448

- Adds `hsgp(...; orthogonal_to=(year, cell))`: a single field projected off
  the joint span of grouping indicators, so it sums to zero within every
  fitted level of every factor, including on an unbalanced table. An optional
  `:intercept` in the tuple is redundant; a single factor may be given directly.
  RK and Stan share a matrix-free FixedEffects fit, evaluated once and frozen
  for prediction. The factors align with basis rows before any gather. Raw
  exp-quad axes support fixed/fitted domains, anisotropy, masks and named-field
  gathers; latent axes, `by=`, periodic kernels and `anchor=` are refused.
  Prediction requires known factor levels and does not re-center a subset.
  These constraints remove prior directions and therefore change the model.

## 0.2.447

- The sparse Laplace mode search of `brm_laplace_problem` (exact algebra)
  costs far less where a component's full Newton step is refused, with the
  same step rule. Its block Gauss–Seidel sweep steps every step block of one
  colour together, each with its own step length and halving: blocks of one
  colour share no term, cell, prior coupling or soft sum (a greedy colouring
  of the blocks' conflicts, `target.sblock_colours`), so this is the
  block-by-block sweep exactly, at one assembly of the problem per halving
  round instead of one per block trial. All components that need a sweep in
  one Newton step take it in the same assemblies. Before, a sweep cost its
  component's blocks times the whole problem. A step block now halves its
  share of a refused Newton step at most 16 times, not 60, before its
  component falls back to the sweep; a block still refused at 2⁻¹⁶ of its
  step had moved nothing the sweep did not. On a 27,024-row
  negative-binomial model with 12 components of 24 crossed step blocks, one
  value and gradient at a far-tail point took 96 s instead of 731 s (both
  with `maxiter = 1000`). The sweep's colour order changes the path, 115–225
  Newton steps per component instead of 114–218, but not the mode: the
  marginal agrees up to rounding (−4.2e10, Δ 8e-6; gradient 9e-14 relative).
  Points whose full Newton steps are taken are unaffected.
## 0.2.446

- RKBRMI's gradient keeps the likelihood part of a matrix parameter that a
  `@plate` cell reads to compute an array, such as a hidden Markov cell's
  per-individual transition matrix built from `eta[:, j]`. Under RKPPL's
  default sampler preparation (`nonallocating = :auto`), that part was exactly
  zero, so gradient-based samplers and optimizers followed only the prior in
  those coordinates.
  The density was always right. ReactiveKernels 0.1.429 fixes the gradient,
  so the `ReactiveKernels` compat floor is now 0.1.429.

## 0.2.445

- Requires StanBlocks 0.2.72. In a model built for the caller's module
  (`SBBRMI(brmi; mod=@__MODULE__)`), the raw SLIC body (`sb.model.model`)
  names BRM's submodels by a qualified name,
  `BayesianRegressionModelsStanBlocksExt.popefs(; X = X_mu)`. On 0.2.444 it
  held the submodel value itself, which prints as
  `(SlicModel(untraced; inputs=0, statements=3))(; X = X_mu)`. The emitted
  Stan program, its data, `show(::SBBRMI)` and the generative plan are
  unchanged.

## 0.2.444

- **Breaking:** StanBlocks is a weak dependency, and BridgeStan is no longer a
  dependency. The Stan backend (SBBRMI) is the extension
  `BayesianRegressionModelsStanBlocksExt`, which loads with StanBlocks, so an
  environment that only uses RKBRMI resolves, installs and loads neither
  StanBlocks nor BridgeStan nor StanLogDensityProblems. Code that uses the
  Stan backend adds StanBlocks to its environment and writes
  `using BayesianRegressionModels, StanBlocks`. Without it, `SBBRMI(brmi)`
  raises an error that says so.
  - `stan_code`, `stan_model` and `stan_instantiate` are StanBlocks' functions
    and come with `using StanBlocks`; BRM no longer re-exports them.
  - BRM no longer exports its SLIC submodels (`popefs`, the `ranef_*` family,
    `cdirichlet`, `c0dirichlet`, `c01dirichlet`, the `_sb_*` term
    submodels, …); they are values of the extension. A consumer that builds
    its own `StanBlocks.SlicModel` with one reads it with the new
    `brm_stan_submodel(name)`, for example `brm_stan_submodel(:popefs)`.
    SBBRMI still resolves them in a model built for the caller's module
    (`SBBRMI(brmi; mod=@__MODULE__)`). `show(::SBBRMI)` binds the ones a
    model's body names in a new `BRM submodels:` section
    (`popefs = BayesianRegressionModels.brm_stan_submodel(:popefs)`), so the
    printed program still evaluates under `using BayesianRegressionModels,
    StanBlocks`.
  - An RK `@plate` cell's lowercase Stan family token (`normal(…)`,
    `censored(normal, …)`, `to_vector`, Stan's ODE builtins) resolves only
    with StanBlocks loaded; an RK-only environment writes the Julia form,
    for example `Normal(…)`.
  - Until BRM has an RK-native plan for them, an RK program that binds no
    observation (a prior-only program) still reads the Stan backend's
    declaration plan and needs StanBlocks loaded.

## 0.2.443

- An SVI checkpoint that BRM 0.2.440 or earlier wrote for a model with smooth
  terms (`hsgp`, `s`, `t2`) continues on this version, where 0.2.441 refused it
  because its identity holds the older program: an optimizer checkpoint
  (`brm_svi_resume`), a streaming carry (`brm_svi_fit(carry, window)`, a
  GaussianBlockLaplace carry too) and a window's optimizer checkpoint. BRM
  builds the same backend in the older spelling, checks the checkpoint against
  it, and continues on the current backend under the current names: the
  requested global coordinates, the fixed coordinates, a carry's frozen
  preprocessing, coordinate names and unit keys follow. A run continued this
  way agrees with its continuation on the older version to rounding; the two
  programs' gradients differ in the last bits. A checkpoint of another model or
  other data is refused as before.
- Still refused across 0.2.441: an SMC checkpoint, a carried posterior and a
  filter state of a model with smooth terms, which ReactiveKernelsPPL binds to
  the program and coordinate frame that wrote them, and an SVI slice state or
  start (`brm_svi_combine`, `start=`). Finish such a run on the version that
  started it, or start it again.

## 0.2.442

- A fitted RK open, `RKBRMI(template, state)`, reuses the structural lowering
  of its declaration's earlier opens, including one a package image's workload
  made. BRM keeps ReactiveKernelsPPL's `LoweringCache` beside the declaration's
  emitted definitions and kernel-construction cache, and every lowering of a
  fitted program (opens, design binders, replays) passes it.
  ReactiveKernelsPPL still reads the current design and frozen fit values on
  every call, and the stored lowering holds no fit data. While a package image
  is generated an open lowers once more, so a workload that opens a fit once
  also compiles the code a later hit runs. A program the cache does not
  recognise lowers as before; at ReactiveKernelsPPL 0.1.275 that includes
  every model with a `constant(...)` statement. On public synthetic
  regressions with 58, 85 and 432 coordinates, a warm hit lowers in 0.4–0.6 ms
  instead of 1.7–4.5 ms and allocates 0.2–0.3 MB instead of 1.0–1.5 MB; whole
  opens of those models, first or repeated, are not measurably faster.

## 0.2.441

- **Breaking:** the ReactiveKernelsPPL program `RKBRMI` emits for smooth terms
  (`hsgp`, `s`, `t2`) is restructured (read it with `rkppl_source(rk)`). The
  numbers it computes are unchanged. Names change as follows; code that reads
  RK draws, starts, `rk_bound_data` fields or fitted values by one of the older
  names changes to the new one. Names on SBBRMI are unchanged. A spatial ×
  periodic term (`hsgp(...; cov=:space_periodic)`, 0.2.430) is not part of
  this: its statements and its names stay as 0.2.430 writes them.
  - **A predictor that is exactly one smooth term gives the term its name.**
    `season_cos ~ 0 + hsgp(east, north; ...)` emits
    `season_cos ~ brm_hsgp_effect(...)` and no `season_cos = hsgp_east_north_2`
    statement. Its coordinates are `season_cos.rho_iso`, `season_cos.sigma` and
    `season_cos.beta_raw[b]`, where they were `hsgp_east_north.…` (for a second
    term over the same axes `hsgp_east_north_2.…`); a grouped term's
    `mu.z[g, b]` where it was `hsgp_t.z[g, b]`. The names the planner mints for
    the term follow: `mu_group_index`, `mu_rows`, `mu_coordinate_grid`,
    `mu_coordinate_prior`, and the coordinate-field fit under
    `fits[(:multigroup, :mu)]`. The same holds for a one-term `s(...)` or
    `t2(...)` predictor (`surface_fit`, `surface.fixed[1]`). The predictor's
    name is then the draw, not a definition beside it: native
    `constrain(layout, u).season_cos` holds the term's parameters, and a
    `jax_source(...; values=(:season_cos,))` module returns the predictor's
    value under `constrain(u, **p)["season_cos"]["return"]`, where it was
    `constrain(u, **p)["season_cos"]`. A value query by name
    (`prepare_query(model, plan, (:season_cos,))`) is unchanged. A member of a
    component repeated over records (`channels[c.id] ~ component(c)` in a
    `for c in records` loop) is the exception: its smooth terms keep the names
    of their axes (`channels_member_1.hsgp_config_time.rho_iso`), the spelling
    by which a member's coordinates pair with SBBRMI's in
    `brm_coordinate_transport`.
  - **A smooth term inside a sum keeps its name** (`hsgp_t`, `s_x`, `t2_x_z`). A
    further term over the same axes in another predictor's sum is named for
    that predictor, as on SBBRMI: `hsgp_log_err_t` where it was `hsgp_t_2`.
  - **An `hsgp` term is two statements**: `<id>_basis = <fit>(...)`, the one
    value it fits from its fit-role inputs, and `<id> ~ <effect>(X, <id>_basis)`.
    `<id>_basis` is a tuple that opens with the basis counts, centers and
    half-widths per axis, then holds what else the term fits (a clamped term's
    observed range, an anchor, the projection of `orthogonal_to`); a periodic
    term's holds its harmonics, period and anchor. A fitted state holds it in
    place of `<id>_modes`, `<id>_settings`, `<id>_fit` and `<id>_rho_floor`.
    The basis counts and the length-scale floor are values of the term's
    submodel (`<id>.modes`, `<id>.rho_floor`), and so are a periodic term's
    basis and harmonics (`<id>.PHI`, `<id>.omega2`); the main-block values
    `<id>_rho_floor`, `<id>_PHI` and `<id>_omega2` are gone. A
    squared-exponential term's basis at the rows is composed inside its value
    graph, as before.
  - **The settings are inputs of their own**: `<id>_boundary_fit` (an automatic
    domain's boundary factors), `<id>_center_fit` and `<id>_width_fit` (a fixed
    domain), `<id>_anchor_fit` and `<id>_period_fit` replace the packed
    `<id>_settings_fit`. `<id>_modes_fit` is unchanged.
  - **Each graph is written once for any number of axes.** A term's axes arrive
    as one matrix (`hcat(east, north)`; a one-axis term passes its axis), and a
    variant is named for what it does: `brm_hsgp_eigenfunctions`,
    `brm_hsgp_basis_fit`, `brm_hsgp_fixed_centered_basis_fit`,
    `brm_hsgp_centered_basis_matrix`, `brm_hsgp_rho_floor`,
    `brm_hsgp_axis_rho_floors`, `brm_hsgp_spectral_scales`,
    `brm_hsgp_axis_spectral_scales`, `brm_hsgp_value`, `brm_hsgp_centered_value`,
    `brm_hsgp_level_value`, `brm_hsgp_periodic_value`,
    `brm_hsgp_centered_anisotropic_effect`, `brm_hsgp_effect_at_rows` (with
    `at=`), `brm_grouped_hsgp_centered_by_level`.
    The graphs named `…_graph` and the copies with a serial
    (`brm_hsgp_basis_graph_2`, `brm_hsgp_effect_`) are gone. Two terms of one
    kind with different priors still take a serial on the second definition.
- A fitted state exported by an earlier version from a model with smooth terms
  replays on this version (`RKBRMI(brmi, state)`): BRM plans and emits the
  older spelling again, compares it whole with the stored program, and
  converts the state, so its fitted values, fit-role records, planner-side fits
  and coordinates are the ones this version exports from the same fit. A state
  that does not convert exactly is refused with the export-again message.
  Exports from before 0.2.363 and 0.2.359 are recognised in both spellings.
- **Breaking:** an SVI or SMC checkpoint, a carried posterior or a filter state
  of a model with smooth terms that an earlier version wrote is refused on
  resume, because its identity holds the older program. Finish such a run on
  the version that started it, or start it again. A model without smooth terms
  keeps its program and its checkpoints.

## 0.2.440

- RKBRMI takes an `offset(...)` of a model value that reads an assignment
  written with a dotted call or one of Base's constants, such as
  `wave_cos = cos.(2π .* month ./ months)` read by
  `offset(season_cos[cell_pos] .* wave_cos)`, and so a named term's
  `multiply = wave_cos`. Before, it refused them as reading "a model value that
  is neither a scalar nor a value on data rows": the row check of an offset
  did not read `cos.(…)` as the elementwise `cos(…)` or `π` as a scalar, although
  the program computes both. Such an assignment now lies on its data's rows.

## 0.2.439

- The Laplace mode searches of `brm_laplace_problem` (whole-model,
  structured, sparse and matrix-free) no longer refuse a Newton step whose
  gain is smaller than the density's rounding. A trial that fails Armijo's
  test but lowers the density by no more than 1e-12 of its size is judged by
  the density's slope along the step at the trial instead (Hager and Zhang's
  approximate Wolfe condition, which is Armijo's test on a quadratic). The
  exact sparse path now sums component densities with compensation, as the
  operator path already did. Before, a component whose decrement sat just
  above 1e-8 could repeat one refused step for all `maxiter` Newton
  iterations, and the point scored `-Inf` with the "modes did not converge"
  warning. On a 27,024-row model with an 8,124-effect component of density
  -1.8e7, such an evaluation took 112–146 s; it now takes 0.3 s and is
  finite. Points that converged before keep their mode and marginal up to
  rounding.

## 0.2.438

- A term inside a formula can carry a name: `(name = terms)` as a summand of
  the formula's `+`. The name holds the terms' value on their own rows, the
  distinct axis rows of an `hsgp(...; at = position)` field or the rows of a
  grouping's own table, and is a model value like a formula's:
  `rk_draw_values(rk, U, (:place,))` reads it per draw, other statements read
  it, and its priors are addressed through it (`sd(place, hsgp(east, north))`).
  The formula adds the value on its own rows: a lone `hsgp` term's `at =` and
  `multiply =` read and scale it as they do the unnamed term, and
  `(name = terms)[positions]` reads a named sum of terms at the given positions.
  So `when ~ 1 + hsgp(month) + (place = hsgp(east, north) + (1 | cell))[cell_pos]`
  is the model of `place ~ 0 + hsgp(east, north) + (1 | cell)` with
  `when ~ 1 + hsgp(month)` and `when + place[cell_pos]`, written as one formula.
  Both backends take it; the source a builder prints keeps the formula as
  written.

## 0.2.437

- RKBRMI keeps a beta-binomial or beta whose mean is the logistic of a
  predictor `x` exact at large `|x|`, for every way BRM writes it: an
  intercept-only (scalar) mean, a mean with covariates, and a predictor that
  adds a group effect gathered per row, such as `logistic(a + z[pos])`. Such a
  mean is the `p` of `logit(p) ~ ...`, an assignment `p = logistic(x)` or an
  inline `logistic(x)`, and the law is `BetaBinomial2(n, p, phi)` or a written
  `Beta(mu * k, (1 - mu) * k)`. Before, their densities lost accuracy from
  `x ≈ 20` and were `-Inf` from `x ≈ 37`, where `1 - logistic(x)` rounds to
  zero. BRM still writes `1 - p`; ReactiveKernels 0.1.414 computes it from
  `x`, so the `ReactiveKernels` compat floor is now 0.1.414. Shapes are exact
  through `|x| = 700` and still underflow from about `|x| = 745`, as on SBBRMI
  (0.2.425).

## 0.2.436

- SBBRMI spells `logit(x)` (LogExpFunctions' function, which BRM exports) as
  Stan's `logit` in a component member's body and in a model-scope
  expression, as it spells `logistic` as `inv_logit`. Before, such a model
  stopped in the StanBlocks transpile with "`tracetype` not defined for
  logit(::real)", for example `p = logistic.(logit(share) .+ b .* x)`.

## 0.2.435

- A record member's linked predictor can put its margin in the parent's
  correlation block: `logit(share) ~ 1 + (1 | parentblock(:p) | entry.subject)`
  builds in SBBRMI and RKBRMI and binds `share` on the response scale, as the
  identity spelling `logit_share ~ ...` followed by
  `share = logistic.(logit_share)` does. It failed with
  `UndefVarError: parentblock not defined` before. A linked predictor that is
  only its margin, `log(rate) ~ 0 + (1 | parentblock(:p) | entry.subject)`,
  works too.

## 0.2.434

- On SBBRMI, a `@plate for` cell's `Binomial(n[i], p)` whose `p` is the
  logistic of a predictor `x` (an inline `logistic(x)`) lowers to Stan's
  `binomial_logit(n[i], x)`, as the cell's Bernoulli and a model-scope binomial
  already do (0.2.425). Its density and gradient are now exact at every finite
  `x`; before, they were `-Inf` from `x = 37` and at `x = -745`. Its
  predictive draw is StanBlocks' scalar `binomial_logit_rng`, so the StanBlocks
  compat floor is now 0.2.71.

## 0.2.433

- The ReactiveKernels compat floor is 0.1.410. From it on, one RKBRMI value
  and gradient of an `AR1Normal` plate cell cost memory and time in proportion
  to the group's rows. The same holds for a `@scan` written in the cell that
  reads `mu[p][t]`. ReactiveKernels up to 0.1.409 repeated each series' gathers
  (`mu[p]`, `t[p]`, a shared argument filled to the series' length) at every
  scan step, so the cost grew with the square of the rows. For example, one
  value of `y[p] ~ AR1Normal(mu[p], sigma, phi; time = t[p])` with 2 series
  allocated 12.6 / 49.9 / 195 MB at 250 / 500 / 1,000 rows per series. At
  0.1.410 it allocates 72 / 141 / 276 KB, and one Enzyme gradient takes
  111 / 217 / 424 KB and 72 / 150 / 270 µs. The fix leaves values and
  gradients unchanged. `test/ar1_normal_cost.jl` checks that the bytes of one value
  double with the rows, for `AR1Normal` with shared and row-varying arguments,
  with and without `time`, and for the recurrence written in the cell.
- The whole-model Laplace of such a cell is not changed by this. At
  ReactiveKernels 0.1.407, every cell of a 4-series toy integrated all series'
  states as one block, and memory per gradient grew about 7× per doubling of
  the window: 0.45 / 3.1 / 23.6 GB at 2 / 4 / 8 weeks of hourly rows. Its
  causes are reported to ReactiveKernels (snag `ar1normal-plate-a2960527`).

## 0.2.432

- A keyed collection whose members return one value for some records and a
  vector for others (`if entry.re ... (1 | parentblock(:p) | entry.subject)`
  beside a scalar `Normal` branch) now prepares on RKBRMI under
  `type_stability = :error`. Joining the members' fields widened to
  `Vector{Any}` before; each one-value member now becomes a length-one vector,
  as SBBRMI already stores it, so the gathered field has one concrete element
  type. **Breaking (RKBRMI, mixed collections only):** reading such a gathered
  field directly (`rk_draw_values(rk, U, (:values,))`) gives that member a
  one-element vector instead of a number. Read it with
  `brm_subject_value(values[j], i)`, which takes either shape, or `only`.
  Collections whose members all return one shape, and per-member reads with
  `submodel=(collection, key)`, are unchanged.

## 0.2.431

- `RKBRMI(builder(design), state)` replays a fitted state exported before
  0.2.416 for a model whose `@plate` observes one response array per cell
  (`y[i] ~ normal(loc[i], sigma)`) and has labelled cells, for example
  because it reads a per-subject predictor or a `groups(...)` join. 0.2.416
  and every later version before this one refused such a state: 0.2.416 made
  that observation loop over the column that labels the cells
  (`eachindex(subject)`) where it looped over the response (`eachindex(y)`),
  and the replay compares the stored program text. Both loops visit the same
  cells of a fit, so the stored statement is now read in the current form. A
  state those versions exported replays as before.
- A fitted state that is refused names its first statement that differs in
  the spelling its program was exported in. Before, the message named a
  definition this BRM writes differently, whatever statement differed: the
  `stan_add` definition for a state that binds the cell arithmetic helpers of
  0.2.358 and earlier, and the `brm_grouped_hsgp` definition for a state with
  a grouped HSGP (`hsgp(x; by=g)`) exported before 0.2.363.

## 0.2.430

- `hsgp(east, north, month; periodic=:month, period=12, k=(kx, ky, kh),
  domain=box, at=cell_pos)` adds a separable spatial squared-exponential ×
  periodic-season prior. The spatial basis and optional intercept projection
  are evaluated on distinct locations; observation rows read those fields
  through `at=` and combine them with a small Fourier basis. This avoids an
  observation-sized tensor-product basis. The term has separate spatial and
  periodic length scales, supports adaptive centring of its basis weights,
  and works in the RK and Stan backends. It is a new prior, so it does not
  reproduce two independent first-harmonic spatial fields.

## 0.2.429

- `rkppl_source(rk)` returns the ReactiveKernelsPPL program an `RKBRMI` runs as
  source text: each definition under its docstring (a submodel as `@rkppl
  name(args...) = begin … end`, a numerical graph as `ReactiveKernels.@kernel`),
  then the model as `@rkppl begin … end` with each authored docstring above its
  statement. `part = :main` returns the main block's statements alone and
  `part = :definitions` the definitions alone. The text has four columns per
  level, no `Core.@doc` call and no line marker, writes a conditional value as
  `a ? b : c` and a sum of several terms as `a .+ b .+ c`. It replaces printing
  the internal `_rk_emit_ast(rk.plan)` by hand. The emitted program itself is
  unchanged, so fitted states and checkpoints are not affected.

## 0.2.428

- A fitted `RKBRMI`'s per-design entry points compile once per process for
  every model instead of once per model: `rk_bound_data`, `rk_bound_plan`, a
  data-free open `RKBRMI(brmi, state)`, `rk_design_binder` with its first and
  later designs, `reprocess` and `brm_fitted_state`. A process that opens fits
  of models it has not compiled, as a simulator does, pays only for each
  model's own program. Their methods no longer specialize on the backend,
  whose type spells the model's columns, and no closure on that path captures
  the model or the design. Results, printed models and declaration text are
  unchanged. `RKDesignBinder` is no longer parametric: code that names
  `RKDesignBinder{B}` names `RKDesignBinder`.

## 0.2.427

- A fitted SBBRMI forecast of a grouped `AR1Normal` response can continue each
  series from its last observed value. Pass the history rows with their
  response and the rows to forecast with `missing` in one frame:
  `reprocess(fit, vcat(history, future))`. Observed entries keep their
  densities, so the replay keeps the fit's coordinates and the fit's draws feed
  `:predict`. The first `missing` entry `k` steps after a series' last observed
  one is drawn from `Normal(mu + phi^k * (y_last - mu_last), sigma * sqrt((1 -
  phi^(2k)) / (1 - phi^2)))`, and later ones continue the recurrence. The
  response's predictive output then holds one value per passed row: the
  observed value on a history row, the draw on a `missing` row. A series with
  no observed row starts from the stationary law, as before.
- Descriptor: for a response that holds observed and `missing` entries,
  `brm_output(d, :y; role=:posterior_predictive)` is its completed series
  (StanBlocks `generative == :completed`), and the new role `:replicate` names
  its `<y>_gen` twin, a whole new draw of every entry. Other programs have no
  `:replicate` output and are unchanged.
- A frame without the response column, or with a response column that holds
  no values, forecasts as in 0.2.421: each series starts from the stationary
  law. A complete response column replays as before.
- A `missing` response before a series' last observed row is refused, naming
  the series, the row and the reason: it would be a parameter the fit does not
  have. Leave an unrecorded step out of the rows.
- Requires StanBlocks 0.2.70, which forecasts the missing tail of a series an
  observed `@scan` reads.

## 0.2.426

- `hsgp(...; at=position)` evaluates its basis and centring projection on a
  distinct field table, then reads the finished field at observation rows.
  `multiply=column` scales those output rows by a numeric varying coefficient.
  Both options work in RKBRMI and SBBRMI, including the periodic one-axis HSGP;
  they keep the field's basis size and centring measure independent of repeated
  observations.

## 0.2.425

- SBBRMI reads a probability the model gives as the logistic of a predictor
  `x` on the logit scale, so its densities and gradients stay exact at large
  `|x|`. Such a probability is the `p` of `logit(p) ~ ...`, an inline
  `logistic(x)` or `logistic.(x)`, or an assignment `p = logistic(x)`.
  `Bernoulli(p)` and `Binomial(n, p)` lower to Stan's `bernoulli_logit(x)` and
  `binomial_logit(n, x)`, a `BetaBinomial2(n, p, phi)` gives its second shape
  as `inv_logit(-x) .* phi`, and a written `1 - p` (or `1 .- p`) lowers to
  `inv_logit(-x)`. The beta-binomial shape and `1 - logistic(x)` take the same
  form in `@plate for` cells and omitted responses, and a cell's
  `Bernoulli(logistic(x))` lowers to `bernoulli_logit(x)`. Before,
  these programs were `-Inf` or `NaN` from `x = 37`, where `1 - inv_logit(x)`
  rounds to zero, and at `x = -745`. Bernoulli and binomial densities are now
  exact at every finite `x`; beta-binomial and beta shapes are exact through
  `|x| = 700` and still underflow from about `|x| = 745`. Laws that need a
  CDF (mixture components), an omitted response's Bernoulli or binomial
  (only drawn, never scored) and a cell's binomial keep the probability scale.

## 0.2.424

- Keyed components can return scalar or per-subject vector values for a parent
  `@plate` to gather in record order. `brm_subject_value(value, i)` reads either
  shape at subject `i` on SBBRMI and RKBRMI. Plate cells preserve lexical
  comprehension bindings and expose the ordinal loop index as a cell value.

## 0.2.423

- `rkppl_model(name)` returns its body on the first call of a session on
  Julia 1.12 and later. That call builds the module BRM's statistical bodies
  are defined in and then read the body in the world the call started in,
  where Julia 1.12 and later do not show a binding defined afterwards. It
  raised ``UndefVarError: `<name>` not defined … The binding may be too new``,
  and only a second call returned the body. The call now reads the body in
  the latest world. Julia 1.10 was not affected.

## 0.2.422

- `brm_description` describes `BetaBinomial2(trials, mean, precision)` in
  English and German, including its beta mixing shapes and count moments.
  Formula responses and plate-cell observations retain the declared argument
  order and no longer report this family as a scientific-description gap.

## 0.2.421

- Fitted `SBBRMI` models with grouped `AR1Normal` responses can replay onto
  new rows without response values. Forecasts retain fitted parameter
  coordinates and draw each group's whole trajectory from its stationary
  first row, including unequal group lengths and integer time gaps. This
  requires StanBlocks 0.2.68, now the dependency floor and test pin.

## 0.2.420

- `reprocess(::SBBRMI, new_data)` can forecast an `Ordinal` response with
  automatically allocated thresholds when its response column is absent.
  Replay keeps the fitted category levels and thresholds, sizes predictions
  from the new predictors, and omits the response data and likelihood. A later
  replay can restore response labels using the fitted category vocabulary.

## 0.2.419

- Sparse Laplace integration of independent `cdar` walks uses local AR(1)
  states and a tridiagonal prior, removing the all-step innovation cliques
  from row assembly and gradient contractions. The proper prior normalizer
  and moving-precision derivatives preserve the exact marginal. Public outer
  coordinates, joint draws and latent innovation summaries retain their
  meanings, including when a plan releases a walk back to sampling.

## 0.2.418

- The Stan backend accepts plain String categorical random slopes, including
  `(0 + c | g)` with one effect per level and `(1 + c | g)` with treatment
  contrasts. Shared group-effect blocks, coefficient names and frozen replay
  use the same fitted level coding as explicitly declared categorical columns.

## 0.2.417

- The sparse Laplace solver recognizes a row-aligned identity-link predictor
  used as an offset. Gaussian measurements and negative-binomial counts with
  a positive scale or shape held fixed during the conditional solve can use
  regression rows, including a measurement SD computed from baseline variance
  and nonnegative contributions with sampled scales.

## 0.2.416

- After fitting a model with an omitted response, `rk_generated_draws(rk, U; seed)`
  completes each posterior draw with the parameters needed to read that response’s
  predictors and plate outputs. The conditional draw of a shared Gaussian block
  preserves its fitted margins, including when they are interleaved with omitted
  margins. Reuse a batch with `rk_draw_values` on frozen designs, or take
  `(; backend, points) = rk_generated_replay(rk, batch)` for an RK graph query.
  RKPPL's predictive queries can simulate a gathered response on each design,
  including subjects with zero rows. For an opaque array-valued location,
  `rk_generated_replay` accepts RKPPL's `response_cell_ranks` declaration.

## 0.2.415

- `rk_draw_values(rk, U, names; submodel=(collection, key))` reads a skipped
  member's returns that depend only on fitted coordinates and record data.
  For a stochastic return, `draws = rk_generated_draws(rk, U; seed=42)` samples
  the missing parameters once per posterior column. Use `draws` in place of
  `U` to share the same physical values across fields and frozen designs.

## 0.2.414

- Stan replay accepts `condition_groups=(site=:reading,)` to draw a fresh
  Gaussian group intercept conditional on a measured Normal response. Readings
  of the same level inform a shared draw. The response can use fitted
  predictors and row-specific sampling errors. Adaptive centring also accepts
  a latent predictor used as an offset when projecting population coefficients.
  The ReactiveKernelsPPL backend requires 0.1.268 for per-chain copies of
  bound plans in WarmupHMC.

## 0.2.413

- On RKBRMI, a record component can use a caller's scalar data or fitted
  `constant(...)` as the location or scale of a population-effect prior.
  Frozen replay keeps the fitted constant. A fresh replay recalculates it.

## 0.2.412

- On Stan, a record component can return a scalar for some members and a
  vector for others in the same field. Each scalar occupies one element in
  its own member's segment, in the supplied record order.

## 0.2.411

- `brm_description` describes fitted record members that read a parent
  parameter or a shared `parentblock` effect. Their outputs refer to the
  enclosing model's draws and retain the selection for each member key.

## 0.2.410

- `brm_nlme_model` supplies per-subject likelihoods and gradients for scalar
  responses observed in a plate over repeated subject rows. Louis information
  can use each subject's population score when another grouping is shared.

## 0.2.409

- Gaussian NLME models prepare the forward-mode observation derivative on the
  first `observation_moments_and_jacobians` call and reuse it on later calls.
  Fits that use only the conditional likelihood and ordinary moment reads
  skip that preparation.

## 0.2.408

- `brm_nlme_start(m)` now uses the prior median for random-effect scales
  whose authored truncation bound is `Inf`. For a standard half-normal prior,
  the scale starts at `0.67448975`.

## 0.2.407

- `rk_prior_draws(rk, n; seed)` generates a reusable joint batch from an RK
  fit with omitted responses. Pass it to `rk_draw_values` on the fit or its
  frozen design replays to evaluate the same parameters at each design.

## 0.2.406

- `rk_new_population_effects(binder, design, U; seed, draw_positions)` draws
  Gaussian or Student-t group effects and grouped HSGP level inputs for a
  batched replay reader. Reuse the returned arrays to pair new subjects across
  designs, or reproduce them by seed and posterior draw position.

## 0.2.405

- `RKBRMI` keeps a component's named return fields available to its caller
  when the component has its own observations. A field computed from record
  data can be queried alongside fitted fields and follows the data on replay.

## 0.2.404

- `brm_svi_fit` uses the ordinary global update whenever a minibatch expects
  exactly one reader of a coordinate. This includes a batch of one when every
  unit reads the coordinate, for both uniform and work-weighted sampling.
  Such ties no longer trigger the GPU runner's sparse-site restriction.

## 0.2.403

- `brm_description` describes observations inside repeated record components.
  Shared observation equations list their member keys. Each member retains its
  own effective priors, outputs, callable hooks and coverage diagnostics.

## 0.2.402

- Independent `RKBRMI(template, state)` opens reuse eligible fitted-model
  definitions and graph construction from a package workload or the 16 most
  recently used runtime definitions. Each open binds its current fit and
  design and owns its graph and coordinate layout. Reopening after a provider
  edits a package-owned child kernel observes the edit.

## 0.2.401

- `adaptive_centering_problem(rk, target, ad_backend)` supports sparse Laplace
  targets. Retained random effects, including Student-t blocks, adapt in the
  outer coordinate order. WarmupHMC returns draws in the frame accepted by
  `brm_laplace_draws`.

## 0.2.400

- An adaptive-centering target returns `-Inf` when a finite proposal for a
  `cdar` walk gives a zero or infinite marginal standard deviation. Warm-up
  can reject that proposal and continue from the previous position.

## 0.2.399

- Sparse Laplace evaluation can use analytic negative-binomial rows when
  the log mean contains ordinary group effects or an independent grouped
  `cdar` and the shape uses positive arithmetic on data and sampled scalars.
  When all rows have fixed conditional scales, the mode search can take one
  full-likelihood Newton stage at each new population point.

## 0.2.398

- On the ReactiveKernels backend, a likelihood can read a named expression
  that combines a data column with sampled parameters. For example,
  `scale = sigma .* exposure` can supply the scale in `y ~ Normal(mu, scale)`.
  The fitted model exposes `scale` to draw queries and recomputes it on new rows.

## 0.2.397

- Stan replay with `resample_groups` now supports a record member that
  observes readings inside its own plate. StanBlocks 0.2.66 keeps the readings
  as data while redrawing the selected group effects.

## 0.2.396

- The ReactiveKernels backend now requires ReactiveKernelsPPL 0.1.259 or
  later. A record component can score each subject's readings with a broadcast
  likelihood alongside a second ragged response that uses a fitted predictor.

## 0.2.395

- A plate cell can call `ode_rk45(rhs, y0, t0, ts, args...)` or `ode_bdf`
  with Julia vectors and optional `reltol`, `abstol` and `maxsteps` keywords.
  Both backends return a matrix with one row per output time. The same
  functions run directly in Julia with the ReactiveKernels ODE solvers loaded.

## 0.2.394

- On the ReactiveKernels backend, omitting a response keeps the likelihoods
  and fitted parameters of record members that observe their own data, even
  when the parent model does not read their returns.

## 0.2.393

- Minibatch SVI keeps the best factor of exploration and of settling and can
  return to it when the objective falls. A comparison on fresh paired draws
  checks the loss first. After a loss in exploration, settling starts from the
  saved factor; after one in settling, averaging starts from it and the fit
  ends unconverged with status `:settle_limit`. A restore warns, and each
  comparison records its phase, the two iterations, the scores and the Monte
  Carlo standard error. `brm_svi_fit(...; restore_best=false)` keeps the live
  factor, as before.

## 0.2.392

- `brm_svi_fit` and `brm_svi_resume` accept `device=:gpu` with a loaded
  minibatch SVI runtime. BRM supplies its observation partition and authored
  prior and Jacobian buckets, schedules optimizer windows and checkpoints,
  and records the executor in `diagnostics.execution`. Julia on the CPU
  remains the default. A GPU fit stops with an error when a low-rank
  factor's diagonal scale becomes so small that the CPU fit switches to its
  QR geometry (0.2.382). Continue from its last checkpoint with `device=:cpu`.
  JAX fitting needs ReactiveKernels 0.1.369 and ReactiveKernelsPPL 0.1.256
  or later.
- `brm_fixed_hyper_fit(...; device=:gpu)` dispatches to the supplied
  sampler's GPU method with the same free coordinates and fixed values used
  by the CPU fit. The result includes the accelerator name in `execution`.

## 0.2.391

- `brm_laplace_mode` accepts an L-BFGS step on Hager and Zhang's approximate
  Wolfe conditions (Optim's default line search for L-BFGS) instead of a
  backtracking test on the value alone. On a large problem, such as a mesh
  field with thousands of integrated effects, the marginal's value carries
  more rounding than a step near the mode gains. The old search then stalled
  above `g_abstol` after many null steps and still reported `converged`.
- `diagnostics.converged` is now true only when `gradient_norm <= g_abstol`.
  The new `diagnostics.stop` names what ended the search: `:tol`,
  `:iterations` or `:stalled`. `brm_ladder_fit` records it for rung 2. A
  returned mode can move, within the tolerance, from the one 0.2.385 found.

## 0.2.390

- A keyed component can return multiple variable-length reading vectors from
  its subject plate on Stan. With the new StanBlocks 0.2.65 minimum,
  `brm_output_coordinates` selects each field for the requested member,
  including after replay on reordered or empty reading schedules.

## 0.2.389

- On Stan, `y ~ NegativeBinomial2(mu, phi)` uses the log mean directly
  when the model declares `log(mu) ~ ...`. Sampling and pointwise
  log probabilities can then handle predictors whose exponential overflows
  or rounds to zero. Other expressions that read `mu` receive the mean
  on its original scale. Requesting all generated quantities at an extreme
  predictor can still fail when Stan cannot draw a predictive count.

## 0.2.388

- A function component recognizes every indexed output of its selected
  `@plate` as a local declaration. When `picked[s]` feeds `loc[s]`,
  `return (; picked, loc)` can refer to both outputs.

## 0.2.387

- `adaptive_centering_problem` (SBBRMI and RKBRMI) centres each random-effect
  cell on everything else in its predictor that the level's own rows pin, so
  a cell's `c = 1` coordinate is the level's total as the data see it. Every
  categorical level, numeric population column and `rw(...)` walk level enters
  by its least-squares fit on the level's own random-effect design (its `1`,
  `x`, … columns, `||` blocks included): whole when constant within the level,
  by its projection when it varies. The matched coefficient and the
  constant-factor rule are its special cases and are unchanged. A model whose
  levels read nothing else keeps its exact map; one with group-level or
  within-level-varying covariates, factors or a walk gains those terms
  (`adaptive_centering_controls` shows each weight, `0.31*pop_mu_beta_pop.2`).
  The compiled start (`c = 0`) is unchanged, and so are the model, its priors
  and its draws; only the sampler's coordinates at `c > 0` move. On the
  3,940-row bus-load split that prompted it (4 chains of 250 draws, the same
  sampler and seeds), max R-hat went from 1.60 to 1.03, the minimum bulk ESS
  from 7 to 98, and the gradient evaluations per chain from 21,000-51,000 to
  12,000-13,000.
- A zero-start `rw(...)` walk's innovations are adaptive cells of their own
  (`family = :rw` in `adaptive_centering_controls` and `adaptive_centering_cells`),
  centred on 0 at the walk's SD and mapped before the random-effect cells, which
  read them at their model values. A sum-to-zero walk's level is read through its
  SD and gets no cells. `centeredness = :midpoint` leaves walk cells at their
  compiled start, and a model whose only cells are a walk's builds its wrapper
  (it raised before).
- **Checkpoints.** Models with `rw(...)` have more cells and a new pair order:
  warm-up checkpoints written by earlier versions for them do not resume. For
  any other model whose locations gain terms, an earlier checkpoint's
  working-frame position and metric belong to the earlier map. Finish such
  runs on their original BRM version, or start fresh.
- **Breaking:** `adaptive_centering_cells` rows' `location` is now
  `(; coefficient, terms, containers, walks)`. `terms` replaces `factors`: each
  entry is `(; coordinate, weight, log_scale)` and adds
  `weight * x[coordinate]`, times `exp(x[log_scale])` when `log_scale` is not 0
  (a sum-to-zero walk's level). `walks` lists the walk cells the cell reads,
  each `(; cell, weight)`, adding `weight` times that cell's effect `s * y`.
  A reader that rebuilt the map from `factors` with weight 1 fails on the
  missing field instead of rebuilding a different map; it must apply the
  weights, the scales and the walk entries (the docstring's map states them).

## 0.2.386

- `rk_draw_values(rk, U, (:loc,); submodel=(:sensors, key))` reads a named
  return from one record component at each draw. The member keeps its own
  shape when the supplied records are reordered or its reading schedule changes.
- A repeated component can take subject trajectories from its parent, score
  its own readings in a subject plate, and return their fitted locations.
  On Stan, `brm_output_coordinates(d, :loc, names; submodel=(:sensors, key))`
  selects that member’s readings in subject order, including on replay.

## 0.2.385

- `brm_laplace_integration` accepts `latent_marginals=:gaussian` or
  `:mean_corrected` to return a weighted Normal mixture for each integrated
  coordinate. Use `draws=0` for deterministic summaries without joint draws.
  The result includes each design point’s conditional means and standard
  deviations, and its packed coordinates for `rk_restore_draws` and
  `rk_draw_values`, for transformations to physical units.

## 0.2.384

- The sparse and per-unit regression Laplace solvers accept
  `y ~ Gamma(shape, mu / shape)` with a `log(mu)` predictor. The shape can
  be fixed, sampled, or modeled with its own log-link predictor. Automatic
  integration checks the importance diagnostic for effects on the mean
  when the shape is conditionally fixed.

## 0.2.383

- **Breaking:** For `rw(t; order=2, sum_to_zero=true)`, the `:structured`
  coordinates are now named `basis` on both backends. In sorted step order
  they hold the standardized mean, the physical slope per step, and the
  coefficients of a scale-dependent banded basis for the second differences.
  Convert an old standardized field draw with `brm_rw2_coordinates(sigma, phi)`,
  using the walk scale from that draw. Use `:value` to read the physical field.
  The formula, innovation-scale prior, fitted field and forecast law are
  preserved. Sparse Laplace integrates in field values and returns draws in
  the new coordinates.

## 0.2.382

- `brm_svi_fit` with `LowRankGlobal` can continue when a global's diagonal
  scale becomes small compared with its rank loadings. In this regime the
  fit uses QR to compute the Gaussian entropy and its gradients for the
  same covariance.

## 0.2.381

- In model-scope assignments and likelihoods, `X * b` can contract a data
  matrix with coefficients computed by elementwise arithmetic, such as
  `b = z .* tau`. Both backends use the same dimension and row-broadcast
  rules as for a declared vector. Replay keeps the fitted operation.

## 0.2.380

- RKBRMI's JAX export supports a Dirichlet simplex inside a `@plate`,
  with scalar or vector concentrations. It uses the same isometric
  coordinates, log Jacobian and normalized density as native RKBRMI.
  Cells can have different sizes. A one-component cell has weight one
  and uses no free coordinates.

## 0.2.379

- `jax_source` can emit a grouped `hsgp(...; by=g, cor=multigroup(Omega, tau))`
  and differentiate its log density through the level correlations, length
  scales and basis weights. **Breaking:** This term's RK program identity
  changes. Finish checkpointed runs using it on their original BRM version.

## 0.2.378

- Model-scope assignments and likelihood arguments accept explicit elementwise
  calls such as `eta = Base.exp.(b)` and `y .~ Normal.(sin.(eta), 1)`.
  Dotted calls resolve Julia functions in the builder's scope and retain the
  authored name when the bound model is printed.

## 0.2.377

- `RKBRMI(builder(design), state)` can open format-2 fits that stored a grouped
  `hsgp(x; by=g)` with literal group labels and a literal weight-row count
  before 0.2.363. Frozen replay retains the labels in fitted order, including
  when the design contains only some groups. The same state supports new
  groups through `resample_groups` and `rk_design_binder`. Replay also
  recognizes the equivalent pre-0.2.359 spelling of undotted `+` and `-` in
  `@plate` cells, including fits that used both older spellings.

## 0.2.376

- The sparse `brm_laplace_problem` scores a population point `-Inf` and
  counts it in `nonfinite` when the final conditional precision cannot be
  factored as positive definite. This lets a sampler reject the proposal
  and `brm_laplace_mode` backtrack, including for a sum-to-zero second-order
  walk whose linear trend loses curvature at an extreme scale.

## 0.2.375

- Declared vectors accept `z[1:n] .~ restricted.(Normal.(0, 1), 0, Inf)`
  on SBBRMI and RKBRMI. Each margin keeps the Normal density on its declared
  support. Use `truncated.(...)` to normalize each margin. In a restricted
  prior, `-Inf` and `Inf` denote open ends. Printed vector declarations
  preserve the explicit wrapper and signed bounds for replay.

## 0.2.374

- Model-scope `gmrf(...; neighbors=m)` terms on RKBRMI expose
  `<id>.conditional_mean` and `<id>.conditional_scale` in packed field order.
  Each pair gives the Gaussian prior for that standardized field coordinate
  given its earlier states and the earlier channels at the same state.
  `<id>.conditional_factor` holds those parents' coefficients in
  `<id>.conditional_layout.inputs` order, followed by the conditional SD.
  **Breaking:** These ports change the emitted program identity. Finish any
  existing SVI or SMC run on its original version or start a fresh checkpoint.
- With `field_states=:units`, `LearnedCentering(; fields=true)` maps each
  unit-owned GMRF state through its conditional scale and direct Vecchia
  parents, so neighbouring states can covary. The fit reports one `kind=:gmrf`
  control per such state. Each update reads the selected owner's term and
  samples up to two other owners for its local gradient. `fields` defaults to
  `false`: the states keep their packed coordinates and existing fits keep
  their results. On a six-station synthetic field the map more than halved
  the covariance error of within-station changes against NUTS; one iteration
  at batch 8 took 0.22 s against 0.02 s packed on 256 states and 3.4 s against
  0.025 s on 4,096. The fit reads each coefficient row through
  ReactiveKernelsPPL's `indexed_value` query (ReactiveKernelsPPL 0.1.244),
  which raises the ReactiveKernels floor to 0.1.347. A spatial field with no time axis
  (`gmrf((east, north); neighbors=m)`) keeps its states in the units' factors
  and takes the same map.
- `brm_svi_fit(checkpoint, model)` accepts disjoint observation windows for
  `field_states=:units` on the same fitted read-pair GMRF support with the
  same coordinate ownership, with packed or learned field coordinates. The
  checkpoint carries any field controls and draws an absent owner from its
  saved Gaussian conditional on the globals.
- For subject-partitioned fits, `brm_svi_combine(...; field_states=:units)`
  assembles the GMRF states in their owners' factors. The start uses each
  owner's packed field mean and covariance at the checkpoint's global mean.

## 0.2.373

- On SBBRMI, `reprocess(fit, rows; resample_groups=[:site])` jointly
  redraws effects grouped by `site` in the parent and by `entry.site` in
  record components sharing its block through `parentblock`. A shared
  margin grouped by `entry.reader` can be selected separately with `:reader`.

## 0.2.372

- A rectangular matrix product can supply a likelihood argument directly.
  With three rows in `X` and two coefficients in `b`, both
  `y ~ Normal(X * b, 1)` and `y .~ Normal.(X * b, 1)` give one Normal
  observation per row. The dotted observation uses ordinary multiplication
  even for a square design. Existing undotted likelihoods keep the 0.2.x
  row-scaling interpretation wherever their inputs already broadcast.

## 0.2.371

- `brm_start(sb, stan_model)` now names the imports needed to compute a
  data-based Stan start when the ReactiveKernels extension is missing.

## 0.2.370

- In a model-scope assignment, `eta = X * b` now contracts a rectangular
  data matrix with a coefficient vector when their inner dimensions match
  and their row axes cannot broadcast. For example, a 3-by-2 matrix times
  two coefficients gives three means on both backends. Existing
  broadcastable products retain their 0.2.x meaning, including square
  matrices. `X .* b` explicitly scales the rows.

## 0.2.369

- A numeric matrix in `eta ~ 1 + offset(log_area) + X` contributes one slope
  per column. Set a prior across the block with `effect(eta, X)`, or address
  slope `j` by its label, such as `X_col_2`. New rows use the fitted width
  and column order on both backends.

## 0.2.368

- On RKBRMI, `theta ~ Dirichlet(alpha)` in an `@plate` cell accepts a shared
  data vector. Each cell uses the whole vector, including when the number of
  cells equals the number of concentrations.
- In `brm_svi_fit`, each unit's variational factor holds its own Dirichlet
  simplex coordinates when only that unit reads them. These changes require
  ReactiveKernelsPPL 0.1.249 or later.

## 0.2.367

- An `@plate` cell can declare independent draws as `z[1:K] .~ Normal.(0, 1)`
  or take its width from a cell input with `z .~ Normal.(mu[i], s)`. Observe a
  response slice with the same broadcast syntax. Both backends preserve the
  existing parameter names, order and density.

## 0.2.366

- RKBRMI resamples the grouping of a grouped `hsgp(x...; by = g)`, with or
  without a per-level hyper-predictor (`log(sd(hsgp(x))) ~ 1 + (1 | g)`, or the
  length-scale form), as SBBRMI does since 0.2.12. The term's per-level rows
  (its standardized basis weights and the hyper-predictor's per-level effects)
  are sized by the in-graph level set `g_fit_levels = brm_fit_levels(g_fit)`,
  as a `(… | g)` block's are, so `reprocess(rk, design; resample_groups = [:g])`
  and `RKBRMI(builder(design), state; resample_groups = [:g])` keep the fit's
  program for any design (new labels, any level count): the replay's
  coordinates hold the new levels' standardized draws, whose law is the fitted
  levels'. Before, these were refused (BRM 0.2.13), and a design reusing the
  fitted labels had read the fitted levels' weights (todo `10h1myt`; snag
  `rk-design-binder-45d0b445`).
- `rk_design_binder(rk; resample_groups = [:g])` keeps the fit's level set of a
  grouped HSGP's grouping, so `u` stays a draw of the fit, and takes the new
  levels' standardized weights (`<term>.z`, levels × basis functions) and
  per-level hyper effects (`<term>.sigma_z`, `<term>.rho_z`) in HAVE, beside a
  `(… | g)` block's effects (`b_g`). The graph scales them at the draw's fitted
  length scale and amplitude: zeros give the typical level, standard normal
  draws a new level of the fitted population, and the fitted levels' rows of
  `constrain(layout, u)` those levels. `binder.level_inputs` names every value
  the new levels take, as `(; columns, kind)` by name.
- Resampling the grouping of a grouped `hsgp(...; by = g, orthogonal_to = ...)`
  stays refused on RKBRMI, now with SBBRMI's reason: each level's projection is
  fitted on that level's training rows, which a new level does not have.

## 0.2.365

- A repeated component can use `rhs(entry.formula)` to select fixed effects
  separately for each member and predictor. Only selected columns are read.
- `brm_transform_constants(fit; submodel=(collection, key))` returns that
  member's fitted transforms on Stan and ReactiveKernels, including on replay.

## 0.2.364

- `brm_coordinate_transport` pairs the basis weights of ungrouped
  `hsgp` curves in a repeated component, including curves with different
  basis counts. Each weight maps to its position within its own member's
  segment of the fitted Stan vector.

## 0.2.363

- SBBRMI accepts `logexpm1(x)` in likelihoods and `logexpm1.(xs)` in
  plate cells. It emits Stan's `log_diff_exp(x, 0.0)`, which stays finite
  for large positive inputs. At model scope, `logexpm1(exp(eta))` applies
  the transform per row.

## 0.2.362

- SBBRMI lowers a record component whose member returns its record's own data
  as a vector, such as a disabled member's `curve = entry.no_curve` beside an
  enabled member's fitted curve, as RKBRMI did. `stan_code` stopped with
  `Could not find component_result_curve in model`: the vector is data of each
  member, and since only the member's `return` read it, it was not passed to
  the plate's shared submodel (snag `component-data-o-a8b79baf`).
- Stan compiles a record component whose members are split across two or more
  plates by their guards and return a vector, such as a `parentblock` margin.
  `stanc` refused the program with "Non-data variables are not allowed in top
  level size declarations": joining the plates' vectors took the first plate's
  length from its fitted values instead of its data ends.
- A generated name never ends in `__`: a second collision is numbered (`x`,
  `x_`, then `x_2`, `x_3`), and so is a first collision of a name that already
  ends in `_` (`y_1`). `stanc` refuses an identifier that ends in `__`, which a
  member's `@observe` clause produced when it indexed two returned vectors and
  its record had a field named `subject_rows`, or indexed three. RK programs
  with such a name use the numbered one.

## 0.2.361

- `brm_nlme_view`, `brm_nlme_model` and `brm_svi_fit` read a model with no
  random-effect block over its units: `subject_group` names them, a grouping
  column the model reads, such as the `g` of a `@plate for p in groups(g)`.
  Each unit holds the draws of the terms grouped by `g` (a grouped
  `hsgp(x; by = g)`), or none, and `brm_svi_fit` gives it the latents its cells
  declare (`m ~ Normal(0, 1)` in the cell), as it does with a block. Before,
  every such model was refused: "the model has no subject-level random effects;
  an NLME reading needs at least one `(... | group)` block" (snag
  `brm-svi-fit-refu-d79b878a`). Without `subject_group` the refusal now says how
  to name the units, and a `subject_group` the model does not read is refused by
  name. NLMEEstimation's estimators (`brm_nlme_fit`'s FOCE(I), SAEM and
  empirical Bayes) need at least one random effect and refuse units with none
  ("NLMELayout: eta_blocks is empty").
- Units that own no coordinate are declared to ReactiveKernelsPPL as
  `partitioned = :none`, so a shared value with no row form that every cell
  reads, such as the weights of a `cor = multigroup(Omega, tau)` HSGP, is
  computed once. Before, the empty declaration left it undeclared and the
  cells' strict queries refused it (`PartitionLocalityError`). With
  NLMEEstimation loaded, `brm_nlme_model` leaves out the Gaussian observations'
  η pushforward for such units, which have no direction to push.

## 0.2.360

- A record component's own HSGP prior can name its validity floor:
  `length_scale(trend, hsgp(entry.time)) ~ Uniform(length_scale_floor, entry.span)`
  inside `@brm function comp(entry)`, bound as
  `for entry in records; blocks[entry.id] ~ comp(entry); end`, builds on
  SBBRMI and RKBRMI. Before, both refused it with ``component `comp` reads
  undeclared input `length_scale_floor` `` (snag `component-length-32f07da1`).
  Each member's prior reads that member's own floor, as the model-scope
  prior does. The name stays refused anywhere else in a component.
- A component's prior address can spell its term with a record field,
  `sd(trend, hsgp(entry.time))`, outside a declaration guard too. Before,
  the `@brm function` definition failed with ``hsgp(...) in a prior address
  takes plain column names``, while the same address inside
  `if entry.flag ... end` was accepted.
- `brm_length_scale_floor(d, logical; term, submodel=(collection, key))` reads
  one member's floor, e.g.
  `brm_length_scale_floor(d, :trend; term=:hsgp_entry_time, submodel=(:blocks, :left))`.
  It works for a member whose formula reads a margin of the parent's block
  (`parentblock`), which `brm_term_coordinates(...; submodel)` cannot trace
  yet.

## 0.2.359

- On RKBRMI, a kernel cell's undotted Stan-spelled `x + y` / `x - y` with two
  or more operands calls the program's `stan_add` / `stan_sub` definition,
  one documented `ReactiveKernels.@kernel` each, which RKPPL splices into the
  cell. Previously it called an opaque bound helper. The meaning is unchanged:
  a scalar and an array combine entrywise, any other operands as Julia's
  operator, and `a + b + c` is `stan_add(stan_add(a, b), c)`. A broadcast
  `(+).(x, y)` / `(-).(x, y)` now keeps its authored spelling instead of
  calling the helper on every entry. A splatted operand list still calls the
  helper. Printed RK programs show the new definitions. Native Enzyme Reverse
  gradient allocations of a toy cell, per gradient, the same at 100 and 400
  cells (gordito, one CPU):
  - `b + v`, 560 B before, 544 B now;
  - `b + v + 0.5`, 960 B before, 752 B now;
  - `(+).(b, v)`, 320 B before, 112 B now, the same as a cell without the sum.

  `b + v` costs no more than `b .+ v` (112 B) once ReactiveKernels gives a
  branch that concrete types decide its selected arm's lowering (snag
  `type-decided-bra-2686ef6f`). Until then, `b .+ v` is the non-allocating
  spelling (snag `rk-kernel-stan-a-cf3a16d7`).

## 0.2.358

- `brm_laplace_integration` is about six times faster on a sparse Laplace
  target with the formula's coefficients integrated (the Latte-home-turf epil
  model, 301 integrated effects and 236 Poisson rows: 490 ms before, 71–76 ms
  now, one CPU on gordito; Crowder seeds 5.5–6.3 ms before, 4.0–4.7 ms now;
  snag `brm-laplace-inte-e0991a0f`). Its results are unchanged up to rounding
  (draws within 1e-11):
  - the design's mode searches start from the centre's modes where the
    conditional density is log-concave, which halves their Newton steps;
  - its draws reuse the design's mode searches instead of searching each
    drawn point again.
- `brm_laplace_mode`'s first L-BFGS trial step is at most of unit length. A
  first step as long as the gradient (65 on epil's log scales) went where the
  conditional curvature is lost to rounding and a mode search ran to its
  iteration limit, which took most of the mode's 250 ms. The mode found is
  the same (to 2e-8 there), in 7 iterations instead of 12 and 11 ms.
- Every sparse Laplace evaluation with `integrate = (..., :coefficients)` is
  cheaper, with values and gradients unchanged to the bit: a coefficient's
  map to the rows is read once instead of probed through the model at every
  population point, and h's assembly indexes a coefficient's dense column
  directly.

## 0.2.357

- SBBRMI takes `Dirichlet(K, a)` with both `K` and `a` read from data fields,
  as RKBRMI already did, also as slices (`eachrow(theta[1:S, 1:n]) .~
  Dirichlet(n, alpha)`). It refused that as "Dirichlet dimension ... must be a
  positive integer". A data-field concentration is now a constant read when
  the model is built, like a literal one; a concentration the model samples
  keeps a data-field dimension too (snag `mixed-membership-1a1930a6`).
- `brm_hyperparameters(rk)`, `brm_fixed_hyper_problem(rk, start; ad_backend,
  fixed)`, `brm_fixed_hyper_point` and `brm_fixed_hyper_fit(sampler, rk, start;
  ad_backend, fixed)`: MCMC over every latent of an RKBRMI model with only its
  hyperparameters held at a point, such as a `brm_svi_fit` result (read as the
  mean of its draws). The hyperparameters are read from the RK coordinate
  records: random-effect scales and correlation factors, a structured term's
  own parameters (an `hsgp`'s amplitude and length scales, a `cdar`'s scale
  and AR coefficient, an `rw`'s or `car`'s scale, a `gmrf`'s scale and
  lengths), LKJ factors and constrained declared scalars. Random-effect
  draws, basis weights (shared ones included), innovations, fields,
  coefficients, declared vectors and matrices and real-line scalars stay free.
  `fixed=` edits the set; `fixed = ()` samples the full model from the start.
  The draws are complete packed RK points (snag `mixed-membership-1a1930a6`,
  design decision `0b9jgl5`).
- A simplex per `@plate` cell: `theta ~ Dirichlet(K, a)` or `theta ~
  Dirichlet(alpha)` on a bare cell name, on SBBRMI and RKBRMI. It is sampled in
  K − 1 coordinates per cell, `theta = softmax(sum_to_zero_constrain(y))` (the
  coordinates of `shares(total)` with the total 1), with the Dirichlet density
  at `theta` plus the change of variables; `brm_coordinate_transport`,
  `brm_start` (one vector per cell or one flat vector), `rk_restore_draws` and
  the model description read it by its name. `K` is a literal or a data field;
  the concentration may be sampled. RKBRMI refuses a concentration vector
  shared by every cell (ReactiveKernels snag `rkppl-joint-cell-c8a61b47`), and
  SVI keeps the simplexes global (ReactiveKernels snag
  `joint-cell-laten-9a3ad461`). Snag `mixed-membership-1a1930a6`.
- The model description shows a `T::shares(total)` cell latent's law as written
  with its sum as an equation, and describes `shares` and Dirichlet cell
  coordinates; before, it printed internal law keywords and listed `brm_shares`
  as a coverage gap.
- `brm_start(sb, model, (; x = …))` takes one vector per cell for a cell latent
  of one length in every cell too, as RKBRMI does.
- A `@plate` cell reads whole rows of a matrix: `G[p, :]` in a `groups(g)`
  plate, `G[rows[i], :]` through a binding `rows = groups(g => labels)`, on
  SBBRMI and RKBRMI. `G` is a model-scope matrix (an assignment such as
  `reshape(g, N, n)`, the n curves of a grouped HSGP side by side) or a data
  matrix with one row per entry of `g`. With a Dirichlet cell latent this
  spells a per-unit mixture of n curves for any n,
  `y[p] ~ Normal(mu[p] .+ G[p, :] * theta, sigma)` (snag
  `mixed-membership-1a1930a6`). Before, `@brm` refused it ("kernel `@plate`
  inputs use one cell slice").

## 0.2.356

- The sparse embedded Laplace (`brm_laplace_problem(rk; integrate = (...))`)
  stays finite and exact where a `car` field's or a sum-to-zero `rw` walk's
  level is held only by its soft sum-to-zero: at a vanishing field scale, or
  with `integrate = (..., :coefficients)` integrating an intercept beside the
  field. Before, the factor of the conditional curvature failed there and
  `brm_laplace_problem: the integrated effects' density has a stationary point
  that is not a maximum` stopped `brm_laplace_mode`, `brm_laplace_integration`
  and sampler chains (snag `brm-laplace-coef-2aea38ff`: the Scottish lip cancer
  ICAR model with its coefficients integrated, at log scale below about -15).
  The message now names the population point. Values elsewhere are unchanged
  to rounding; draws from the conditional Gaussians follow a different random
  stream.
- A `car` field's Newton search no longer throws `ArgumentError: invalid
  index: 2.0 of type Float64` when a step falls back to its blocks, a
  regression from the second-order and sum-to-zero `rw` walks.

## 0.2.355

- **Breaking:** SelectedInversion is a weak dependency too (decision
  `0mdvrl1`). Building a model with a `car` term needs it, since every `car`
  term computes its scaling factor with it at preparation, and so do the
  sparse Laplace, GMRF and collapsed-SVI variances. Add it to the environment
  and `import SelectedInversion` first, beside the seven fitting packages of
  0.2.353; without it, preparation or a fit stops with an error that names it.
  A consumer that builds no `car` model and does not fit installs none of the
  eight.

## 0.2.354

- `brm_laplace_problem(rk; integrate = (..., :coefficients))`, `brm_laplace_plan`
  and rung 5c of `brm_ladder_fit` integrate a formula coefficient whose Normal
  prior reads its mean or scale from a scalar data field
  (`effect(p, :) ~ Normal(0.0, fixed_sd)`) or a `name = constant(expr)`, as
  they integrate its literal twin. Earlier only literal numbers were admitted,
  and such a prior was refused as "not a Normal of constant mean and scale".
- `:coefficients` now also integrates a factor block with per-level priors
  (`effect(lp, g) .~ Normal.(0.0, w_scale)`), one block per level. Earlier
  such a block stayed a population coordinate without notice, although the
  name promises every population coefficient. **Breaking:** a per-level prior
  of another family (`.~ Cauchy.(…)`) under `:coefficients` is now refused by
  name, as any coefficient's is; such a model previously built with the block
  sampled. Leave `:coefficients` out to sample it.

## 0.2.353

- **Breaking:** KLU, Krylov, KrylovKit, LimitedLDLFactorizations,
  MCMCDiagnosticTools, MUMPS and SparseMatrixColorings are weak dependencies
  (decision `0ilan3m`); 0.2.349 loaded them on first use. A consumer that fits
  adds them to its environment and loads them before fitting, for example
  `import KLU, Krylov, KrylovKit, LimitedLDLFactorizations, MCMCDiagnosticTools,
  MUMPS, SparseMatrixColorings`; each loads BRM's extension for it. Fitting
  code that needs one that is not loaded stops with an error naming it and the
  line that loads every one the session lacks. A consumer that only builds
  models and simulates installs none of them. SelectedInversion stays a hard
  dependency loaded with BRM, because every `car` term computes its scaling
  factor with it at preparation.

## 0.2.352

- `rw(time; order = 2)` is a second-order random walk, and
  `rw(time; order = 1 | 2, sum_to_zero = true)` the intrinsic walk of either
  order identified by a soft sum-to-zero (R-INLA's `rw1` / `rw2` with
  `constr = TRUE`): its values have log density
  `-(n - order) log(sigma) - sum(d.^2) / (2 sigma^2)` over their `order`-th
  differences `d`, with `sum(x) ~ Normal(0, 0.001 n sigma)`, and a
  second-order walk's linear trend has a flat prior. `rw(time)` is unchanged
  (`order = 1`, zero start). `sd(lp, rw(time))` addresses every law's scale.
  A sum-to-zero walk samples its standardized values (descriptor component
  `:structured`); SBBRMI forecasts of every law continue its recurrence.
- RKBRMI lowers `rw(time; ...)` (before, it refused `rw` entirely), with
  SBBRMI's law at the same coordinates (`brm_coordinate_transport`).
- `brm_laplace_problem(rk; integrate = (:time,))` integrates an `rw` walk whole
  by its time column: a sum-to-zero walk as one sparse block whose precision is
  its difference precision plus the soft sum, at any length; a zero-start walk
  by its innovations, one dense block like a `cdar` walk's. The sparse
  Laplace's field blocks take weighted edges for this.

## 0.2.351

- `brm_population_effect_coordinates(d, logical, names; coefficient, submodel)`
  addresses a population coefficient of one member of a component repeated
  over records, by the member's key, as `brm_term_coordinates` and
  `brm_ranef_sd_coordinates` do. For a member formula
  `shift ~ 1 + settings.dose`,
  `brm_population_effect_coordinates(d, :shift, names; submodel=(:blocks, :left))`
  returns the left member's intercept. This includes a member whose formula
  also puts a margin in the parent's block, such as
  `base ~ 1 + (1 | parentblock(:p) | entry.site)`. The result also carries
  `submodel`.
- `brm_coordinate_transport` pairs a member's population coefficients by the
  member and the coefficient label. Earlier an intercept-only member's
  coefficients did not pair. A member whose formula has a covariate paired
  completely but exchanged the coefficients of different members, so RK and
  Stan densities disagreed through the transport. Such transports are now
  correct. A member's own random-effect block still does not pair.

## 0.2.350

- A component repeated over records can return a per-member vector beside
  other named values, such as `return (; curve, scale)`, read in its
  `@observe` clause as `member.curve[entry.read_index[s]]` and `member.scale`.
  SBBRMI now lowers it; before, `stan_code` refused the member's returned
  values. This needs StanBlocks 0.2.57.
- A member that returns its `parentblock` margin as a vector prepares under
  the ReactiveKernels preference `type_stability = "error"` with
  MutatingFunctions 0.1.2 or later. BRM's test environment pins it.

## 0.2.349

- `using BayesianRegressionModels` no longer loads the packages only fitting
  reaches: KLU, Krylov, KrylovKit, LimitedLDLFactorizations, MCMCDiagnosticTools,
  MUMPS (and with it MPI), SelectedInversion and SparseMatrixColorings. Each
  loads the first time BRM calls it, through BRM's extension for it: a sparse
  or matrix-free Laplace, `brm_laplace_draws`, GaussianBlockLaplace, collapsed
  SVI sites, SVI's stationarity check, or a `car` term's BYM2 scaling at
  preparation (SelectedInversion). A consumer that builds models and simulates
  without these never loads them. They stay hard dependencies, so nothing
  changes in a consumer's code or `[deps]`; an environment resolved before this
  version must be resolved again so its manifest records the new extensions.

## 0.2.348

- A record-component member formula can carry its own terms beside a margin
  in the parent's correlated block, for example
  `shift ~ 1 + (1 | parentblock(:p) | setting.site)`. The member keeps its
  predictor, so `effect(shift, Intercept) ~ Normal(0, 1)` sets that member's
  intercept prior. Earlier such a model built, but neither backend lowered it
  when the member had only an intercept or stated an `effect` prior.
  **Breaking:** A member formula that combined a covariate or a smooth with a
  `parentblock` margin already lowered. Its parameters were named after a
  generated `..._local` predictor and are now named after the authored one.
  The density is unchanged; refit such a model to read its draws by name.
- RKBRMI accepts an offset that gathers a model value at data rows, such as
  `offset(level[pick])`, as SBBRMI does. A predictor with no data column,
  group or response of its own takes its rows from that offset.

## 0.2.347

- `car(area; edges=(from, to), type=:icar, scaled=true)` is the variance-scaled
  ICAR (Besag) field, R-INLA's `besag` with `scale.model = TRUE`: each area's
  ICAR value is divided by `sqrt(s_c)`, the scaling factor of its connected
  component, so `sd(lp, car(area))` is the field's marginal SD, and each island
  has its own `Normal(0, sigma)` effect. It is the BYM2 field with its mixing
  share held at 1. It works on SBBRMI, RKBRMI, adaptive centering and
  `brm_laplace_problem(rk; integrate = (:area,))`. `scaled` defaults to `false`
  for `:icar`, so existing models keep their meaning; `:bym2` is always scaled
  and refuses `scaled=false`. The `rkppl_model(:car_icar_scaled)` body and
  `StatisticalPreparation.car_graph`'s new `n_island` and `island_pos` fields
  serve hand-written `@rkppl` models.

## 0.2.346

- `brm_laplace_integration(problem)` integrates a sparse Laplace problem's
  marginal over its population coordinates deterministically, as R-INLA
  does. It evaluates the marginal on a design around the mode, standardized
  by the curvature there: a grid for up to two coordinates, a central
  composite design for three or more. It weights each point by the Laplace
  marginal and returns the weighted points and each coordinate's marginal
  density table. On a grid it also returns the log evidence. Its packed draws
  resample the design points by weight and draw the integrated effects
  jointly at each point through the factor. It refuses above
  `max_dimension = 10` coordinates.
- `brm_laplace_problem(rk; integrate = (..., :coefficients))` and
  `brm_laplace_plan` integrate the formula's population coefficients with the
  effects, as INLA keeps fixed effects in the latent field. Each coefficient
  becomes its own block. Every coefficient must have a Normal prior of
  constant mean and scale. Automatic plans never integrate coefficients.
- `brm_ladder_fit(...; upto = 5)` runs it as rung 5c after the curvature
  diagnostic. When every coefficient has such a prior, the rung integrates the
  coefficients too and starts from that target's own marginal mode. Its
  design then spans only the remaining coordinates (scales, correlations,
  dispersions). It runs when at most 10 coordinates remain. Pass keywords
  through `integration = (; ...)`, including `coefficients = false`. Rung 5b's
  comparison adds `integration_mean_shift` and `integration_sd_ratio`.
  **Breaking:** without a `sampler`, `fit.draws` at `upto = 5` are rung 5c's
  draws instead of rung 4's. Pass `integration = nothing` for the previous
  result.

## 0.2.345

- `gmrf((east, north); mesh=…)` is a purely spatial Matérn (ν = 1) field: it
  takes no time column, so it has no temporal length, and its hyperparameters
  are `sd(lp, gmrf((east, north)))` and `length_scale(lp, gmrf((east, north)))`
  (`, space` is accepted). It has one state per mesh vertex and one channel, so
  it takes no `cor=`. It also takes `neighbors=m` and `multiresolution=m`, works
  in `@plate` cells, on SBBRMI and RKBRMI, under `reprocess`, `brm_fitted_state`,
  `brm_start` and the sparse embedded Laplace, and its descriptions say it has
  no time axis. Its law is the space-time field's on one time with any temporal
  length, which one time never reads. `brm_gmrf_predict` takes no `time` for
  such a field.
- A term-prior address names a term's only parameter of its class without a
  component.

## 0.2.344

- RKBRMI uses one emitted and lowered program across category counts for
  cumulative ordinal, stopping-ratio ordinal and ordered logistic responses.
  The fitted count sizes the thresholds and any per-threshold coefficients.
  **Breaking:** For these implicit-threshold models, re-export older
  `BRMFittedState` objects from their training fits to replay the new program.

## 0.2.343

- A model can call a component for each selected data record with
  `for entry in records; channels[entry.id] ~ instrument(entry); end`.
  Data-known guards select each member's declarations. Fitted members have
  keyed `submodel` paths and keep their coordinates when records are reordered.
- Each member can fit population, periodic and subject-specific HSGP terms
  on its own time grid. A component can share an intercept correlation block
  with its parent using `parentblock(:p)`. An `@observe` clause reads
  the member's fitted return and the trajectory in a parent subject plate.
  These forms use StanBlocks 0.2.53 and ReactiveKernelsPPL 0.1.240.

## 0.2.342

- `brm_description` uses the prepared model's population coefficient labels
  when applying effect priors. It can now describe a predictor containing
  `mo(x)` when `x` is a data-only assignment, including when a single fitted
  level removes the monotonic coefficient.

## 0.2.341

- The batched SAEM population gradient of a `brm_nlme_model` now uses plain
  updates for its private gradient buffers when its reverse-mode Enzyme backend
  leaves the choice open. Previously Enzyme used atomic updates in a process
  with multiple threads. On builds that fuse derivative arithmetic, this could
  change the last bits of the gradient and the result of a seeded SAEM fit.
  For models evaluated through dynamic dispatch, the setting reaches the
  model body with Enzyme dogfood `157b971e` or a later build carrying
  `Enzyme.has_dogfood_repair(:atomic_add_dynamic_callees)`.
  Explicit backend settings still take precedence.

## 0.2.340

- `prune_responses` skips an `optional(...)` prior when its address is
  absent from the input model or disappears with the responses being pruned.
  Matching priors and the model values they use stay with the kept responses.

## 0.2.339

- `brm_svi_fit(...; unit_reoptimize = k)` re-optimizes a copy of each batch
  unit's factor at the iteration's draw of the globals, with `k` Newton steps to
  its conditional optimum, and the globals step on the copy's terms. The precision
  lands on the orthogonal design's curvature estimate (each direction within a
  factor of 100 per step) and the mean on the optimum it puts it at (within four
  sds of the factor before the step). A step stands only where it raises the
  unit's objective at that draw (its expected log density plus entropy); otherwise
  the globals read the factor before it, at first the unit's own. On a unit
  Gaussian given the globals every step stands; on `test/nlme_svi_trend.jl`'s
  ridge, whose units pin `exp(m + s z_i)`, half the unchecked copies early on were
  worse than the unit's own factor and pulled the noise scale up until most seeds
  stopped far from the posterior. The units' own factors, their coupling and
  their centering controls now step as at `k = 0`, and the ELBO trace reads them.
  Until now each unit's own factor took its square-root natural-gradient step in
  place, which at step 1 lands the precision above the curvature by
  (λ - Λ)²/(2Λ) and is bounded to a 2.5-fold change and a one-sd move. Wherever
  the drawn scales move a unit's curvature between visits that biased the
  globals' gradient towards the joint mode: on
  `test/nlme_svi_default_centering.jl`'s weak random intercept (32 groups of one
  row) `k = 1` walked the residual sd's log to -29 and returned a population sd
  0.20 of NUTS's while reporting convergence (todo `12maq21`). It also left the
  coupling and the controls nothing to learn from. `brm_svi_resume` of a
  checkpoint written before this release keeps the step it ran.
  `unit_reoptimize = 0`, the default, is unchanged to the bit.

## 0.2.338

- Tasks may replay one read-only fitted `SBBRMI` or `GenerativePlan` on
  separate frames with `freeze_constants=true` and read each result with
  `stan_data` concurrently. Custom preprocessing and tracing hooks must
  support concurrent calls.

## 0.2.337

- A fresh `brm_svi_fit`'s `LinearCoupling` divides each coupled row's step by
  the mean square of that row's updates so far, in its conditional sds, wherever
  it exceeds one, and a coupling step moves a unit's conditional mean by at most
  a quarter of its factor's sd (it was one sd). At the constant settling step a
  row's coupling wanders around its optimum by about `step × m / 4` squared
  conditional sds, `m` that mean square. On a funnel row the data barely inform,
  such as a population spread that one unit alone reads beside its non-centred
  event step, `m` reached 16 to 25 and grew with the wander, and rare draws deep
  in the funnel moved the row by up to a sd at once. That unit's rows then
  reached 2 to 4.5 conditional sds, its over-dispersed draws pulled a 32-unit
  event panel's population AR(1) from 0.67 (`coupling = nothing`) to 0.95, and
  the ELBO fell 70 to 250 nats below the independent fit's. The scale is read
  before a visit's own update joins it, so every fixed point is unchanged; rows
  whose updates stay within one conditional sd step as before unless a step would
  move the mean by more than the quarter sd. **Breaking (results):** a fresh
  default fit with such a row differs from earlier versions'. Optimizer
  checkpoints keep their saved step (unscaled, one-sd bound).

## 0.2.336

- `jax_source(rk.model, rk_bound_plan(rk))` translates a `name = constant(expr)`
  that a data-only assignment reads (`xs = (x - loc) / scale` with
  `loc = constant(x_loc)`), for `@brm` and `brm(source; mod)` models: the
  module's `prepare_data` computes it from the fit-role copies of its inputs
  and refuses a non-finite value as the native graph does, so it is no longer a
  module input. Before, each such constant was listed in `m.UNTRANSLATED` and
  `rk_bound_data(rk, src)` supplied it from Julia; read inside a `@plate` cell,
  it made `jax_source` raise `JAXEmissionError: isa cannot be decided`. An
  `expr` RK cannot translate still stays an input, with its reason. Native
  values are unchanged. The emitted RK program of a `@brm` model with such a
  constant now defines one function per constant that calls the compiled
  expression, as a `brm(source; mod)` model's already did. The native error for
  a non-finite constant in the graph now says so ("evaluated to … in the graph;
  a constant is one finite real number or an array of them") instead of
  reporting a type mismatch.

## 0.2.335

- `adaptive_centering_cells(rk::RKBRMI)` and `adaptive_centering_problem(rk::RKBRMI,
  ...)` build HSGP cells (0.2.330, and `hsgp_levels = true`'s level cells) and
  `fields = true`'s `car` cells for a model whose value statements combine its
  formulas (`level = f[site] + g`, `mu = level + course`), which RKBRMI plans as
  values. Such a model raised `type _RKValuePlan has no field predictors` once
  either reached a term: the term lookup read only a formula-only model's plan.
  Formula-only models are unchanged.

## 0.2.334

- `StatisticalPreparation.hsgp_basis` is type-stable for every argument shape:
  one or more axes, `k` an integer, vector or tuple, a fixed `domain` or a
  data-derived `c`, with or without `by`. Its results are unchanged bit for bit.
  It now builds the basis from one flat matrix of per-axis sines, with no
  `CartesianIndices` of a runtime tuple.
- A `ReactiveKernels` kernel that calls `hsgp_basis(x...; k, domain)`,
  `hsgp_sqrt_spd` and `hsgp_rho_floors` now translates through
  `ReactiveKernels.js_source` (ReactiveKernels 0.1.289 or later), errors
  included, so a page can recompute the basis when a slider moves the domain.
- Its argument errors name the axis and the count instead of printing the
  arguments: `axes have different lengths (axis 1 has 30 values, axis 2 has
  29)`, ``` `k` must be positive, got 0 for axis 2 ```.
- A bare `domain = (lo, hi)` with two or more axes now raises an
  `ArgumentError` ("takes one (lo, hi) pair per axis") instead of a
  `BoundsError`.
- The ReactiveKernels compatibility floor is 0.1.289 and the test environment
  pins its landed commit `239c484a`. This includes JavaScript tuple length,
  nested tuple literals, numeric vector `fill!`, keyword-local snapshots and
  Julia's Float64 spelling in error messages;
  the nested ReactiveKernelsPPL package is 0.1.204.

## 0.2.333

- `brm_svi_fit(...; sparse_globals = :collapsed)` updates the sparse globals (the
  globals few units read: a window's boundary state, a read-pair `gmrf` field
  state, a separator; `diagnostics.sparse_globals` lists them) with their
  readers' own coordinates integrated out. Each reader keeps one joint Gaussian
  site over the sparse globals it reads: the Schur complement of its curvature,
  which the orthogonal design already estimates, plus 2k unit evaluations for
  its k sparse globals. The sparse globals then take a joint factor
  `N(m, P⁻¹)`, with `P` the global term's curvature over them plus the summed
  sites. That curvature comes from Hessian-vector products on the structural
  pattern of the model's density factors, where a read-pair field contributes
  its conditioning sets. Each iteration takes one sparse-Cholesky Newton step
  for `m`, draws from `P`'s factor, and gets the marginal sds by selected
  inversion. Readers stay coupled to their sparse globals, with the slope from
  the same curvature. Polished results average the means and marginal log
  scales, retaining the last joint factor's correlations; their draws use
  those averaged scales.

  The default `:sites` is unchanged, and its fits are bit-identical. Where the
  data pin a sparse global only together with its readers' coordinates (a slow
  field beside fast window states, a boundary beside a window's path), the
  default crawls along that ridge.

  Measured on `test/nlme_svi_collapsed.jl`'s exactly Gaussian toy (32 window
  units, 8 field states and 28 boundaries, all sparse at batch 2), after 20
  passes over the data:

  - sparse globals' means: 1.8e-8 exact posterior sds from the exact means,
    against 0.47 under `:sites`;
  - unit means: 1.0e-5 sds, against 0.16;
  - sparse globals' sds: 1.000 of their exact marginal sds, against 0.21-0.43
    under `:sites`.

  On the larger 2,048-window Gaussian probe, field / fast-state mean errors
  were 0.04 / 0.35 posterior sds after 10 passes and 0.02 / 0.04 after 20
  (the final means estimated from 1,000 draws). The readers' own factors
  retain their bounded local updates; solving their collapsed sites does not
  solve those factors in one visit. The run stopped at its iteration budget
  with `converged = false`.

  `diagnostics.sparse_globals` adds `mode`, `units_seen`, `solves`,
  `prior_colors`, `prior_assemblies`, `precision_nonzeros`, `fallbacks`,
  `skipped_steps` and `global_term_calls`. `:collapsed` refuses
  `laplace = GaussianBlockLaplace()`, and learned centering whose cells read a
  sparse global as a location or scale.

## 0.2.332

- `adaptive_centering_cells` now describes grouped HSGP level cells on both
  backends: an SBBRMI's always, an RKBRMI's under `hsgp_levels = true`. HSGP
  blocks distinguish `kind = :basis` and `:levels`; level rows carry their
  spectral hyperparameters, level correlation and earlier conditioning cells.
- SBBRMI exact-total and S2Z cells are described as `family = :scalar` in the
  wrapper's order. A `kind = :total` block supplies the design columns and
  cell ids for its coupled least-squares location and Jacobian. A `kind = :s2z`
  block supplies independent zero-location cells with their own compiled
  targets, including the existing deprecated group-coordinate form.
- The accessor docstring documents each map. The independent row-only map in
  `test/adaptive_centering_cells.jl` checks maps, Jacobians, densities and
  gradients against the wrapper on both backends, including mixed families.
  The wrapper's inference behavior and defaults are unchanged.

## 0.2.331

- `adaptive_centering_problem(rk::RKBRMI, ...; hsgp_levels = true)` maps a
  grouped squared-exponential HSGP term across its levels, as the SBBRMI wrapper
  does. It applies to terms whose levels are correlated (`cor = Omega`, a
  sampled `LKJCholesky` or a known matrix) or scaled per level (a hyper-predictor
  such as `log(sd(hsgp(x))) ~ 1 + (1 | g)`, or the same for `length_scale`).
  Basis column `b`'s level weights form one correlated block with factor
  `diag(s_b) * L`, read from RK's own coordinates, and each level is centred on
  its conditional mean given the earlier levels. These cells come after the
  basis-weight cells (pair order: term, basis, level).

  The new keyword is **off by default**, so such a term keeps its emitted frame,
  as in 0.2.330. Measured with 6 seeds each
  (`research/adaptive_centering/rk_families.jl`, families `hsgp_cor` and
  `hsgp_hyper`) on data-rich panels of 4 related curves, where the plain RK
  density already mixed (minimum bulk ESS 114-258): the level cells lowered the
  minimum bulk ESS in 12 of 12 seeds, to 43-143. In 11 of 12 the slowest
  coordinate was the intercept or a level's first basis weight.

  Under `hsgp_levels = true`, a `cor = multigroup(...)` coherence and a periodic
  term with correlated or predicted levels raise. Under the default they pass
  through.
- `adaptive_centering_cells(rk; hsgp_levels = false)` takes the same keyword.
  Under `hsgp_levels = true`, a model with level-mapped terms raises, naming
  "grouped HSGP level cells", as an SBBRMI model does: their rows are not
  described yet.

## 0.2.330

- `adaptive_centering_problem(rk::RKBRMI, ...)` adapts HSGP basis weights, as
  the SBBRMI wrapper does, after the random-effect cells. This is on by default;
  the new keyword `hsgp = false` leaves every weight in its emitted frame. Each
  weight is one cell, `c = 0` being its standardized draw, at the spectral scale
  RK's program computes (`<declaration>.spectral_scale`). Covered:
  - squared-exponential terms, isotropic or not, with a fitted or fixed domain;
  - periodic terms;
  - grouped `by = g` terms, one block per level;
  - known or bounded hyperparameters.

  A grouped term whose levels are correlated (`cor =`) or scaled per level (a
  hyper-predictor), and a term whose SD or length scale is a model value, keep
  their emitted frame. A model with an HSGP and no random-effect block now
  adapts instead of raising. Measured with 6 seeds each
  (`research/adaptive_centering/rk_families.jl`):
  - motorcycle data, `hsgp(times; k=20)`: minimum bulk ESS 77-175 → 314-502,
    with no divergences, in 6 of 6 seeds;
  - a panel of 4 group curves, `hsgp(x; k=10, by=g)`: higher in 4 of 6 seeds,
    lower in 2.

  **Breaking (results):** a default RKBRMI fit of a model with such an HSGP
  term now samples in different coordinates. Pass `hsgp = false` for the
  0.2.328 wrapper.
- `adaptive_centering_cells` describes HSGP basis-weight cells (`family = :hsgp`)
  on both backends: an RKBRMI's unless `hsgp = false` (the new keyword), and an
  SBBRMI's, which raised before. Each cell has its own compiled `target` and
  `scale = (; spectrum, sigma, length_scales, omega2, harmonic)`; the docstring
  states the map. An SBBRMI whose wrapper also adapts grouped HSGP level cells
  still raises.
- The RK `:hsgp` coordinate record names the term's fitted interval (`fit`),
  from which the cells read the basis frequencies.

## 0.2.329

- Model views place a callable's documentation in the report's outline (snag
  `brm-model-view-c-623a1e28`). The "Callable documentation" disclosures embed
  docstrings whose own headings start at `#`, such as
  `Distributions.censored`'s `# Usage` and `# Implementation`. Under nested
  `SemanticSection`s those headings stayed at level 1, so `pdf_report` failed
  PDF/UA-1 ("skipped from heading level 1 to 4"). With HTMXObjects 0.1.135 a
  docstring's headings open one level below the disclosure that holds them, a
  level the docstring skips is closed up, and nothing goes deeper than
  `######`, in Markdown and HTML. The `[compat]` floor is now
  `HTMXObjects = "0.1.135"`. The test pins move to HTMXObjects 0.1.135, HTMX
  1.3.1 and DynamicObjects 0.5.21, which it requires, and to Treebars 0.1.7,
  which DynamicObjects 0.5.21 requires. The docstrings themselves are
  unchanged.

## 0.2.328

- **A fresh `brm_svi_fit` now learns its centering once exploration's opening
  transient has passed** (snag `brm-svi-fit-stop-517ddc65`, decision `1j8dh1w`).
  `LearnedCentering(; delay=true)`, the new default:
  - explores with its cells in their packed coordinates, the plain
    factorization, until exploration's ELBO test first reads flat (the trend
    test that ends exploration, without waiting for its drift gate);
  - then starts each control at `start` and carries each unit's factor into its
    learned coordinates at the global factor's mean, so q's density over the
    packed coordinates is unchanged;
  - then explores on, with the stopping test reading only the windows since.

  Grouped HSGP weights are not deferred. `delay=false` keeps the earlier
  behaviour. `diagnostics.centering.activation_window` names the window: `0`
  when nothing was deferred, `nothing` when the fit ended first. Optimizer
  checkpoints and streaming states keep the behaviour they were saved with.

  **Why.** At fixed learned coordinates, a cell's coefficient on its location
  is `1 - c s^(1 - c)`, which is negative for a scale above e (4.4 at
  `c = 0.43`). Exploration's opening transient can carry a block's sd that far
  while the units' other effects are still unfitted, and a centred cell there
  can be trapped. On a public 32-unit AR(1) panel (`atanh(phi) ~ 1 + (1 | unit)`,
  every unit's true phi 0.6), data seed 2 took `sd(phi, unit)` to 6.7. The
  default fit then sent `phi_Intercept` to -7.8 and later -12, and the sd to
  48-157. Its ELBO stayed about 600 nats below the plain fit's, and it stopped
  at iteration 22,335 with `BRMSVINonfiniteError`: a draw put `atanh(phi)` past
  19, where `tanh` rounds to 1. With the delay the same fit runs on: at 40,000
  iterations, phi 0.600 and sd 0.017.

  **Calibration of the 0.2.282 fixtures** (`test/nlme_svi_default_centering.jl`),
  population sd as a ratio to NUTS's: strong 0.864 (immediate centring 0.96),
  weak 0.975 (0.88), unbalanced 0.913 (0.91); the plain fit's strong ratio is
  0.113.

  **Behaviour change.** A fresh default fit's draws differ from 0.2.324's.
  Exploration runs at least one more stopping test after it centres, so it
  explores for longer.

## 0.2.327

- `brm_descriptor(rk::RKBRMI)` classifies a fit-role input (snag
  `brm-descriptor-r-809e9042`). A grouping or a `center`/`zscale`/`standardize`
  term fits its preprocessing from a bound copy of its column (`site_fit` for
  `(1 | site)`): the column's values on a first build, the training column on a
  frozen `reprocess` replay. Its `BRMInput` had `column = nothing` and
  `transform = nothing`; it now has `column` = the column it copies and the new
  `transform = :fit`. So every input of an RK descriptor has a `column` or a
  `transform`. A grouping's level table (`<g>_fit_levels`) and row levels
  (`<g>_level`) stay `:computed`: they are program definitions RK preparation
  evaluates, while `:levels` names a factor's or `mo()` term's level table BRM
  binds as an input.

## 0.2.326

- `brm_svi_fit(...; unit_reoptimize = k)` (default 0, off): each dense batch
  unit takes `k` whole natural-gradient steps at the iteration's draw of the
  globals before the global gradient is formed (structured stochastic VI), so a
  ridge between a global and every unit (an intercept beside per-unit effects the
  data pin only in `a + u[g]`) no longer holds the global means back (todo
  `122p9l3`, design decision `093fulx`). On an exactly Gaussian intercept toy of
  1,000 units (`research/svi_reoptimize/intercept_ridge.jl`, 20,000 iterations),
  the intercept's mean went from 10.3 exact posterior sds off (its sd 0.14 of the
  exact one) to 0.08 (sd ratio 0.94). Each step costs the unit's evaluations
  again, counted in `unit_gradient_calls`. It needs `unit_curvature = :orthogonal`;
  the Laplace route (`laplace = GaussianBlockLaplace()`) refuses it.

## 0.2.325

- RKBRMI: the `jax_source` module of a stopping-ratio
  `coarsened(Ordinal(StoppingRatio(), …, thresholds); upper)` range whose
  thresholds a `@plate` cell computes now has a `jax.grad`; native values and
  gradients were already exact. The compat floor is ReactiveKernels 0.1.263
  (RK snag `jax-source-of-an-6bfaf24a`), and the test environment pins
  ReactiveKernels `95d9b7a5a`. Follow-up of snag `ordinal-explicit-149b4a5f`.

## 0.2.324

- `BRMSVINonfiniteError` says where a failing point left the model's finite
  region (snag `brm-svi-fit-stop-517ddc65`). Each term gains:
  - `furthest`: the failing point's globals furthest from their own priors, at
    most three, each `(; coordinate, value, prior_sds)`, in sds of the prior's
    Gaussian projection (the sd the SVI sd bound multiplies; a fit's target now
    keeps that projection's `prior_mean` beside `sd_prior`);
  - `probe`: one-coordinate swaps between the failing point and a finite
    reference (the pair's other draw, or the pair's mean; for the global term,
    the global factor's mean), `(; reference, repairs, breaks)`, naming the
    coordinates whose reference value alone repairs the point and those whose
    failing value alone breaks the reference. `nothing` when the reference
    fails too.

  The message prints both. `largest` is unchanged, but magnitude alone misled:
  on a reporter's AR(1) panel the message named `level_Intercept = 80.16`, a
  level at its prior mean, while the cause was `phi_Intercept` about ten prior
  sds out with `sd(phi, unit)` at 157, which put a draw of
  `atanh(phi) = 20.8` where `tanh` rounds to 1. Fits, draws and checkpoints are
  unchanged: the swaps run only after a term has failed.

## 0.2.323

- `brm_descriptor(rk::RKBRMI; name)` returns a `BRMRKDescriptor`: the content
  identity and input inventory of the program an `RKBRMI` runs, read from the
  backend itself (its `held_out`, `completions` and `car_units`), with no Stan
  program. A model whose law has no Stan form, such as a whole-vector
  `_rk_observation_source!` family without an `@lpxf` twin, is now described
  too; `brm_descriptor` on its builder or `SBBRMI` still fails at transpile.
  `id` (`"rk:<sha256>"`) hashes the emitted program and its callables, so it is
  the same for other data values of the same model. `inputs` are `BRMInput`
  records, one per `rk_bound_data(rk)` field, with the dataframe `column` each
  one is (a plate cell's port of a response included) and, for a value BRM
  generates or the program computes from its data, its kind in `transform`
  (`:levels`, `:level_count`, `:prior_constant`, `:known_correlation`,
  `:computed`). `columns`, `formula`, `held_out` and the emitted `program`
  complete it; `brm_columns` and `required_brm_inputs` take it. Snag
  `rkbrmi-has-no-de-65a4d1fc`, design decision `0c2ol3s`.

## 0.2.322

- `brm_svi_fit`'s learned centering (`LearnedCentering()`, the default) no
  longer makes cells of an authored Gaussian vector whose law reads no
  estimated coordinate, such as `e[1:n] .~ Normal(0, 1)` or
  `x[1:n] .~ Normal(0, 30)`. With a constant mean and scale, centring is a
  fixed rescale the unit's Gaussian factor already spans (the identity for
  `Normal(0, 1)`, whose control's gradient is exactly zero), so the control had
  nothing to learn. Such elements are now listed in
  `diagnostics.centering.uncentered`, and the default `LinearCoupling`
  conditions them on the globals. Before, a unit whose coordinates were all such
  elements and centred random effects had no row to couple: on a non-centred
  OU window toy (snag `learned-centerin-1fc668a4`; 512 window units, each
  owning 63 `Normal(0, 1)` innovations and one `Normal(0, 30)` boundary) the
  default fit coupled 0 of 512 units, and now couples all 512 on 64 rows each.
  Streams and optimizer checkpoints saved by earlier versions keep centring
  such vectors, so their controls and carried frames stay valid; a fresh fit
  or a factor-level start from them uses the new rule. **Breaking (results):**
  a fresh default fit of a model with such a vector differs from 0.2.313's.
- A fresh `LinearCoupling` leaves a unit's sparse globals (the globals a few
  units read, stepped on their readers' sites) out of the globals it couples
  the unit to; the unit stays coupled to the globals stepped on the minibatch
  estimate. A site estimates its readers' curvature along that global's own
  draw, so a reader coupled to the same draw made the site learn the marginal
  curvature and pull the mean back too weakly. With the rule above, the window
  toy of `test/nlme_svi_sparse_globals.jl` (64 windows whose `e .~ Normal(0, 1)`
  innovations are now coupled, boundaries read by two windows each, batch 2)
  drifted its boundaries' means 60 to 220 conditional sds off through settling
  and hit its iteration cap; with the guard it converges, means 0.48 of their
  own sds off (0.58 with `coupling = nothing`). The cost is width: a sparse
  global keeps about its sd given its readers, where the exact marginal sd of
  those boundaries is 2.16 times that, which the coupled fit reaches at batch
  32 (no sparse global): 2.13. Before, only a fit that coupled a sparse
  global's reader (`centering = nothing` on such a model) reached this.
- Learned centering's chain terms (the gradient through each cell's location
  and scale) cost one map per unit and iteration instead of one per draw: a
  unit's draws now sum their per-cell adjoints before the batch maps them to
  the globals and law arguments. Under `unit_curvature = :orthogonal` a dense
  unit of `d` coordinates brings `2d` draws, and the per-draw terms of 64
  vector cells took most of the iteration: on the toy above the default fit
  took 128.7 ms per iteration against 30.9 with `centering = nothing`, and
  40.8 against 34.0 with these changes (one CPU, host load about 45, compiled
  before timing). Where the vector cells are genuine (the same toy with
  `e .~ Normal(0, se)`, 63 cells per unit), 119.5 against 24.1 became 44.2
  against 31.3. Results change only in floating-point rounding.
- Every row of `diagnostics.centering.cells` and `.uncentered` carries `kind`,
  `block`, `declaration` and `level`, `nothing` where a row has none (a
  vector's rows have no block, a random effect's no declaration). Before, a
  vector's cell rows had neither `block` nor `level`, so reading one of them
  from every row raised.

## 0.2.321

- `coarsened(Ordinal(structure, link, eta, thresholds[, discrimination]);
  upper)`: range evidence over thresholds the model gives, at model scope and
  in a `@plate` cell, on SBBRMI and on RKBRMI natively and in `jax_source`
  (snag `ordinal-explicit-149b4a5f`). A cell can compute each examiner's own
  thresholds, as for the exact `Ordinal`, and observe "rated 2 to 3" records
  beside exact ones under them.
  - Both columns hold the category codes `1:(length(thresholds) + 1)`, as the
    explicit form's response does; equal codes are an exact observation, and a
    category nobody used stays in the model. A row whose upper code is below
    its lower one is refused, naming the row: at build at model scope and in an
    RKBRMI cell, by the Stan program's data check in an SBBRMI cell (which also
    checks every code against the thresholds' length).
  - SBBRMI: new Stan family `brm_ordinal_explicit_range` (likelihood,
    pointwise log likelihood, predictive draws of single categories from the
    uncoarsened law). RKBRMI: RKPPL's `interval_censored` of the explicit
    `Ordinal`, with the response bound as its code minus one.
- RKBRMI: an `Ordinal` response with explicit thresholds at model scope binds
  its category codes as they stand. Before, the codes were renumbered by the
  observed levels, so a dataset that never observed the lowest category was
  scored one category too low.
- The compat floors are ReactiveKernels 0.1.262 and ReactiveKernelsPPL 0.1.201
  (RK snag `rkppl-sampled-pe-bc377786`: a vector computed in a cell as
  `Ordinal` thresholds), and the test environment pins ReactiveKernels
  `912fbdba8`.

## 0.2.320

- RKBRMI builds an `Ordinal(structure, link, eta, thresholds[, discrimination])`
  whose thresholds a `@plate` cell computes, one vector per group, such as each
  examiner's ordered thresholds partially pooled around population gaps and
  centred. It evaluates natively, with Enzyme Reverse gradients and in its
  `jax_source` module, for cumulative and stopping-ratio structures; a
  cumulative vector that is not strictly increasing gives `-Inf`, as on
  SBBRMI. The compat floors are ReactiveKernels 0.1.262 and ReactiveKernelsPPL
  0.1.201 (RK snag `rkppl-sampled-pe-bc377786`), and the test environment pins
  ReactiveKernels `912fbdba8`. Follow-up `15mg0cw` of snag
  `ordinal-varying-36cc2a82`.

## 0.2.319

- RKBRMI `coarsened(Ordinal(...); upper)` ranges keep a finite, precise log
  mass and gradient far from every threshold (tested to 400 standard
  deviations), and the `jax_source` module of a stopping-ratio range has a
  `jax.grad`. The compat floors are ReactiveKernelsPPL 0.1.198 and
  ReactiveKernelsDistributionKernels 0.1.12 (RK snag `rkppl-ordinal-in-553ce5b3`),
  and the test environment pins ReactiveKernels `4950e55bd`. Snag
  `ordinal-interval-0a6d9172` follow-up `1so3vmg`.

## 0.2.318

- `Ordinal(structure, link, eta, thresholds[, discrimination])` with
  thresholds the model gives is now a response inside `@brm`, in a `@plate`
  cell and at model scope (snag `ordinal-varying-36cc2a82`, design decision
  `1e7y0ls`). A cell can compute one threshold vector per group, such as each
  examiner's ordered thresholds partially pooled around population gaps and
  centred so they do not duplicate an examiner shift of `eta`; at model scope
  the thresholds are a declared vector with its own prior, or data.
  - The response holds the category codes `1:(length(thresholds) + 1)`: the
    thresholds fix the categories, so one nobody used stays in the model. A
    value that is not a code is refused when the backend is built (in an
    SBBRMI cell, by the Stan program's data check when it first evaluates).
  - A cumulative threshold vector that is not strictly increasing gives the
    point log density `-Inf` on both backends; stopping-ratio thresholds need
    not be ordered. Discrimination is the fifth argument or `discrimination=`.
  - `per_threshold=` stays an option of BRM's implicit thresholds; with
    explicit thresholds, write the effects into the vector you pass.
  - SBBRMI: cells and model scope, with pointwise log likelihood, predictive
    draws and an omitted response (prior draws), through the new Stan triad
    `brm_ordinal_explicit`. A draw from cumulative thresholds that are not
    strictly increasing (a prior that does not order them) is refused. RKBRMI: model-scope thresholds and a cell reading a
    declared model vector, natively and in the JAX module. A threshold vector
    computed in the cell waits on ReactiveKernels snag
    `rkppl-sampled-pe-bc377786` and is refused at lowering until then.
  - Before, SBBRMI refused an in-cell `Ordinal` with "derives outcome structure
    from observed response values … (response omitted from the data)" although
    the response was bound, and both backends refused four arguments at model
    scope.

## 0.2.317

- `coarsened(Ordinal(...); upper)`: coarsened ordinal evidence, a row that
  says only that the category lies in an inclusive range of the response's
  ordered levels. `y_min ~ coarsened(Ordinal(Cumulative(), ProbitLink(), eta);
  upper = y_max)` contributes `log P(y_min ≤ Y ≤ y_max)`; equal labels are an
  exact category, so exact and range rows share one statement, one threshold
  vector and one level table. The response column defines the levels as for
  `Ordinal` (a `CategoricalVector` keeps declared, unobserved levels); every
  `upper` label must be one of them and must not precede its row's lower label,
  or the backend is refused naming the row. Every `Ordinal` structure, link,
  `discrimination=` (modelled too) and `per_threshold=` composes inside it.
  SBBRMI emits the Stan family `brm_ordinal_range` (pointwise log likelihood;
  predictive draws are single categories of the uncoarsened law); RKBRMI, on
  the formula and the authored-location route, codes both label columns in the
  graph and observes RKPPL's `interval_censored.(Ordinal.(…), upper)`, with
  native gradients and `jax_source`. RKPPL's ordinal evidence underflows in
  extreme probit tails, and its stopping-ratio evidence has no `jax.grad`
  (ReactiveKernels snag `rkppl-ordinal-in-553ce5b3`, RKPPL 0.1.197), so RKBRMI
  ranges far beyond every threshold, and the JAX gradient of a stopping-ratio
  range, wait on that fix (snag `ordinal-interval-0a6d9172`, design decision
  `1cxobqy`).
- The executable `Ordinal`'s `logpdf`, and SBBRMI's cumulative probit and
  cloglog `brm_ordinal_lpmf`, keep an interior category whose thresholds both
  lie far below `eta`: its mass is now the difference of the upper tails.
  Before, both cdfs rounded to one and the log mass was `-Inf` (for example
  probit, `eta` sixty standard deviations above the thresholds). SBBRMI's
  probit upper tail (`brm_ordinal_logccdf`) is now `normal_lcdf(-z)`: Stan's
  `normal_lccdf` is `-inf` beyond about 8.25 standard deviations, which also
  made a cumulative probit top category and a stopping-ratio probit stage
  `-Inf` there.

## 0.2.316

- `adaptive_centering_problem(rk::RKBRMI, problem, backend; fields=true)` also
  adapts the cells of areal `car` fields and `cdar` walks, as the SBBRMI wrapper
  does: a BYM2 area's `theta` centred on the area's total, an ICAR area's `phi`,
  and each walk innovation at its marginal spread. They come after the
  random-effect cells, `car` then `cdar`. `fields` defaults to `false`, so they
  still pass through by default. On data-rich synthetic fields (a 6 x 6 BYM2
  grid, a 6-group 20-step walk) adapting them mixed worse than the plain RK
  density in 5 of 6 seeds each (`research/adaptive_centering/rk_families.jl`).
  A model with nothing else to adapt raises and names `fields = true`.
- `adaptive_centering_cells` describes `car` and `cdar` cells
  (`family = :car` / `:cdar`, each with its `scale` and `location` inputs), on
  an SBBRMI always and on an RKBRMI under `fields = true`. An SBBRMI with such
  cells no longer raises there. Every block row now names its `family`.

## 0.2.315

- `brm_columns(builder::BRMBuilder)` no longer lists a `@plate` cell latent,
  `z ~ Law(…)` or `T::shares(total) ~ …` on a bare cell name, as a data
  column. A cell latent is a local of its cell, like the cell's `=` names, so
  the builder's inventory now equals `brm_columns(brm_descriptor(builder, df))`
  for such models, and a consumer that reads exactly the builder's columns from
  its data (BayesianRegressionReports' `run_data`) no longer asks for a column
  the model never reads (snag `brm-columns-buil-80d22ab1`). Building and the
  emitted programs are unchanged.

## 0.2.314

- A name BRM exports means BRM's binding inside a `@brm` block, or a
  `brm(source; mod)` source, when the block's module has no binding for it:
  a formula call head (`Ordinal(Cumulative(), ProbitLink(), eta)`) and a name
  a `@plate` cell reads. Julia gives a module no binding for a name that two
  packages it `using`s both export. `ReactiveKernelsPPL` exports `LogitLink`,
  `ProbitLink` and `CloglogLink` (values of its `LinkFunction` enum), and
  GLM.jl exports link types of the same names, so with brm-use's RK setup,
  `using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL`, an
  ordinal model failed with `UndefVarError: ProbitLink not defined`, or for an
  in-cell observation `RK backend: ProbitLink names nothing in module Main`
  (snag `brm-ordinal-link-ca8cd39c`). The same holds in a module that only
  `import`s BRM. A local of the block or a global of the module still takes
  precedence, and a name BRM does not export stays undefined. Plain Julia
  outside a block (`Ordinal(Cumulative(), ProbitLink(), eta, cuts)`) resolves
  as Julia does, so a name two loaded packages export is undefined there
  (ReactiveKernels snag `rkppl-exports-lo-be4414db` tracks RKPPL's export).

## 0.2.313

- `adaptive_centering_problem(rk::RKBRMI, problem, backend)` and
  `adaptive_centering_blocks(rk)` cover two more block families (todo
  `0nsdowt`); both passed through unadapted before:
  - multi-membership blocks (`(1 | mm(a, b))`, slopes included): one cell per
    joint level of the member columns, centred on 0 as on SBBRMI;
  - R2D2-scaled blocks (`sd(...) ~ r2d2(...)`): an `R2D2AdaptiveCenteringBlock`
    whose margin `k` has log scale `log(reference) + (log R2 - log(1 - R2)) / 2 +
    log(phi[j]) / 2`, read from RK's `R2`, its shares and the reference (a
    constant, a data scalar or a sampled positive scale); a margin outside a
    partial ICC statement reads its own sampled scale.
- `adaptive_centering_cells` describes those blocks too. A simplex scale atom
  now names its transform: `transform = :stan` (an SBBRMI's R2D2 shares, as
  before) or `:stick_breaking` (an RKBRMI's, ReactiveKernelsPPL's simplex).

## 0.2.312

- `adaptive_centering_cells(model[, unc_names]) -> (; blocks, cells)` describes
  the random-effect cells `adaptive_centering_problem` adapts as plain data
  (numbers, symbols, strings, `nothing`, vectors and named tuples), in the
  wrapper's cell order: per cell its compiled coordinate, the same level's
  earlier terms, and its location (population coefficient, `factor(f)` level
  coordinates, containing cells); per block its target frame, each term's log
  scale as atoms, its correlation factor's free coordinates or known partial
  correlations, and a Student-t level's mixing coordinate. Its docstring states
  the map those rows define, so a caller outside BRM can rebuild the wrapper's
  exact map, Jacobian and density without BRM internals (snag
  `public-rkbrmi-ad-4eeb6b28`, for ReactiveKernelMethods' JAX emission). It
  takes an `RKBRMI` (default `unc_names`: its layout) or an `SBBRMI` /
  `GenerativePlan` (BridgeStan's `param_unc_names`); an SBBRMI whose wrapper
  also adapts HSGP, `car`, `cdar`, exact-total or S2Z cells raises, naming
  them. The wrapper and these rows share one containers-first ordering rule.

## 0.2.311

- `adaptive_centering_problem(rk::RKBRMI, problem, backend)` and
  `adaptive_centering_blocks(rk)` cover more random-effect blocks, with the
  map, Jacobian and locations of the SBBRMI wrapper (todo `0nsdowt`). Before,
  each of these raised:
  - Student-t blocks (`ranef(:, g) ~ TDist(nu)`): level `g`'s factor carries
    its mixing weight, `sqrt(w[g]) * diag(tau) * L`, read from `<draws>.w.<g>`.
  - Known values (`sd(lp, g[, coefficient]) = value`, `cor(:, g) = R`): a known
    scale is a constant, a known correlation a constant factor.
  - Bounded scales (`Uniform(a, b)`, `truncated(...; lower, upper)`): the log of
    RK's constrained value of the scale's coordinate.
  - Stratified `gr(g, by=b)` blocks: one block per stratum of `b`.

  These blocks are `R2D2AdaptiveCenteringBlock`s (stratum blocks with plain
  scales stay `AdaptiveCenteringBlock`s) and take the SBBRMI method's joint
  wrapper. An intercept cell is now also centred on the coefficient of each
  `factor(f)` level holding its level, as on SBBRMI. Level-correlated
  `gr(g; cor=...)` blocks still raise; multi-membership and R2D2-scaled blocks,
  HSGP weights and `car`/`cdar`/`gmrf` fields still pass through.

## 0.2.310

- A point where a kernel cell's ODE solve fails is outside the model's support
  on RKBRMI, as it is on SBBRMI, where Stan rejects it. `rk_logdensity_problem`
  answers `-Inf` there from both `logdensity` and `logdensity_and_gradient`
  (the gradient is filled with `NaN`), so WarmupHMC scores the point as a
  divergence and Pathfinder's line search backs off it. The cut-posterior
  targets (`brm_cut_family`) behave the same way. Before, the failure raised
  `native DP5 failed: Unstable` out of the sampler (snag
  `brm-ode-target-p-485c5e70`). Only ReactiveKernels' typed solver failure
  (`ReactiveKernels.NumericalFailure`, thrown as `ODESolveFailure` when the
  solver cannot integrate from valid inputs) is rejected; every other
  exception still propagates. Requires ReactiveKernels 0.1.251 and
  ReactiveKernelsPPL 0.1.195, which are the new `[compat]` floors.

## 0.2.309

- An RK density is prepared at the prior medians unless its caller names a
  point. `rk_logdensity_problem(rk; ad_backend)` defaults `u0` to
  `brm_start(rk, (;); base = :prior_median)`, except that a coordinate whose
  prior has no finite median keeps its zero-point value instead of being
  refused. Preparing the native gradient runs the model once at that point, so
  the zero point, the earlier default, failed on a model that cannot be
  evaluated there: on an ODE PK/PD model, `native DP5 failed: Unstable` before
  any caller point was evaluated (snag `construct-rk-log-1c0faf16`). Pass
  `u0 = <a packed point>` to choose the point yourself. Densities and gradients
  do not depend on it. BRM's own preparations without a caller point use the
  same point: the NLME model's pointwise sampler (`brm_nlme_model`), the
  cut-posterior targets (`brm_cut_family`), the SMC targets and windows, and
  the SVI Gaussian-block Laplace's whole-model target.

## 0.2.308

- `brm_model_view(model; id)` names the view's elements, so one page can show
  several views, including two of the same model, without repeating an id. The
  view's tab set takes `id` and the Source tab's nested definition tabs take
  `<id>-source`, so the tabs' `aria-controls` and `aria-labelledby` and a
  `#<id>` link reach exactly that view. Every input kind takes it (`BRMBuilder`,
  `BRMComponent`, `BRMI`, `BRMDescriptor`, `RKBRMI`). Before, the view passed no
  id, so each tab set took HTMXObjects' default, which is derived from what its
  tabs show: two cards showing one model, even under different titles, shared
  every tab-set, tab and panel id. Omitting `id` keeps that default. An empty
  `id`, one with whitespace or a non-string one is refused with an
  `ArgumentError`. The nested definition tab bar's accessible name now carries
  the view's title (`"<title> source"`, was `"Model and component source"`),
  like the details tab bar's `"<title> details"`.

## 0.2.307

- **Breaking:** BRM requires WarmupHMC 0.3 (`[compat] WarmupHMC = "0.3"`, was
  `"0.2.11"`). From WarmupHMC 0.3.0 a reparametrization accessor reads every
  earlier pair's coordinate at its model value, no longer at its sampler value.
  `adaptive_centering_problem`'s location accessors now read them that way: a
  correlated block's later margins, a cell centred on a containing grouping's
  effect, and a correlated grouped HSGP's later levels read the earlier cells'
  compiled coordinates directly and no longer re-apply those cells' maps with
  controls kept in shared state. The map, its Jacobian, the draws and the
  controls report are unchanged up to rounding; on WarmupHMC 0.2 these
  accessors would apply the earlier maps twice, hence the compat bound. An
  environment that also loads ReactiveKernelsPPL needs a ReactiveKernelsPPL
  whose compat admits WarmupHMC 0.3. To upgrade, move WarmupHMC to 0.3
  (`68a6cc24` or later on its `dev` branch).
- The window-end transport keeps every cell's model point by construction:
  the accessors read no control, so a snapshot of the pairs is the old map.
  BRM 0.2.298's rebinding of the pairs to a private copy of the controls is
  gone, and the accessors keep the state they were built with.

## 0.2.306

- A plate cell observes Julia's Student-t,
  `y[s] ~ LocationScale(location, scale, TDist(nu))`, on both backends, as a
  top-level response does: location, scale and degrees of freedom may each be
  a scalar or one value per entry, and the cell's response may be one array
  per cell or one value per cell. Before, RKBRMI refused every such cell with
  `RK backend: a LocationScale response must wrap TDist(nu)` (the cell stored
  `TDist(nu)` as a computed value instead of reading it as the law), and
  SBBRMI failed in StanBlocks with ``Found `LocationScale` … of type
  UnionAll`` (the cell's Stan spelling skipped `LocationScale`, for which
  Julia answers `LocationScale <: Distribution` false). SBBRMI now spells it
  `student_t(nu, location, scale)`, as at the top level. On RKBRMI, a cell
  `LocationScale` over a base other than `TDist(nu)` is refused, as at the
  top level, and the refusal names the supported spelling.

## 0.2.305

- `brm_predictive_draws` and `brm_predictive_tree` draw from a prior program
  (the response column omitted, zero sampler dimensions):
  `brm_predictive_draws(d, zeros(n, 0); problem, seed)` returns `n`
  prior-predictive draws of each omitted response. Before, every such program
  refused with `BRM prediction has ambiguous logical response names`: the
  program emits the forward-simulated `y` and its `y_gen` twin, both labelled
  `:posterior_predictive`, and the readers keyed the bare `y` by its name
  beside the twin's response `y`. The readers now take exactly the outputs the
  `:predict` operation returns, one per response, and refuse a response it
  does not return instead of dropping it. A program with an omitted response
  beside a fitted one (`y` bound, `z` omitted) draws both. `brm_conditional_draws`
  with `target = :predictive` selects its response through the same rule.

## 0.2.304

- `reprocess(rk::RKBRMI, design)` and `rk_design_binder(rk)(design)` accept a
  design that omits the response of a bounded likelihood (`censored`,
  `truncated`, `interval_censored`) on RKBRMI's value route: a response whose
  location is an `=` assignment (`mu = level[series_row] + slope[series_row] *
  t`), or a formula location whose scale is an expression (`sigma * noise`).
  The same holds for an `interval_censored` response with a formula location.
  Planning compared the omitted response with its bounds and refused the
  design with "`new_data` omits response `y`, which this model reads while
  planning the replay", so a prediction design needed a placeholder `y`. Both
  checks now skip an omitted response, as the formula route's `censored` and
  `truncated` responses and `@plate` cells already did. The program is
  unchanged, and every value that does not read `y` equals the placeholder
  replay's. The design's bound columns stay required, and ReactiveKernelsPPL
  still refuses a bound column of the wrong length or with NaN entries.

## 0.2.303

- A Laplace problem (`brm_laplace_problem`: whole-model, row-structured and
  sparse) now keeps its last mode search with the population point it was made
  at, and a call at that same point reuses it instead of searching again. An
  optimizer asks for the value and then the gradient at one point in separate
  calls: on a two-unit Kalman-filter model `brm_start`'s Pathfinder evaluated
  441 marginals at 310 distinct points. Values, gradients and starts are
  unchanged; `nonfinite`, `unconverged` and `folds` count a repeated point
  once. A `deepcopy` (one per chain) starts without it.
- The whole-model Laplace (`BRMLaplaceProblem`) reuses the units' Hessian
  blocks at each continuation stage boundary, where the last stage stopped
  without a step, instead of assembling them again at the same point: about a
  fifth of its Hessian assemblies. Values are unchanged.

## 0.2.302

- A formula call whose head is bound to a value that cannot be called is
  refused when the model is built, by `@brm` and `brm(source; mod)` alike. A
  call's head resolves where the block is written, a local first and then a
  global of the module, so a script variable named like a wrapper or a family
  (`censored = value .< limit`) shadows the binding `using
  BayesianRegressionModels` brings in. The builder used to carry the
  variable's value as the call's function, and each backend then refused it
  with a message about its own lowering: RKBRMI `response `y` distribution
  keywords are unsupported`, SBBRMI `distribution `Bool[1, 0, 0]` needs a Stan
  translation for constructor keywords (:lower,)`. The message now names the
  call, where its head is bound and what it holds and, when BRM binds the same
  name, says that the variable shadows it and to rename the variable or write
  the call qualified:

  ```
  @brm: the formula calls `censored(...)`, but module `Main.Shadowed` binds
  `censored` to a 3-element Vector{Bool}, which cannot be called. This
  binding shadows `BayesianRegressionModels.censored`, the function the
  formula means: rename the variable, or write the call as
  `BayesianRegressionModels.censored(...)`.
  ```

  A head that is a function, a type or a value with a call method builds as
  before, and a value spliced into a `brm` source with `$` is not checked.
  **Breaking** only for a block that built a model whose call head could not
  be called: such a model failed in every backend. `test/shadowed_call_head.jl`.

## 0.2.301

- `RKBRMI` accepts an infinite entry in a per-row response bound column on a
  formula response, as `SBBRMI` and the RK value route already did: `-Inf` in a
  `lower` column and `Inf` in an `upper` column (also an `interval_censored`
  upper end) mark a row without that bound. Before, a formula response such as
  `mu ~ 1 + x; y ~ censored(Normal(mu, 1); lower = lo)` with `lo = [0.1, -Inf]`
  raised `RK backend: column `lo` must be finite`, while declarations that
  route through value assignments built. ReactiveKernelsPPL (0.1.134 and
  later) drops that side of the row's evidence in both the value and the
  gradient. NaN and the opposite side's infinity are still refused, now with a
  message naming the bound. A column the model also reads elsewhere (a
  covariate, say), or reads as both a lower and an upper bound, must stay
  finite, because an infinity there is not an absent bound.
  `test/rk_infinite_censoring_bounds.jl` checks censored, two-sided,
  truncated, interval-censored and Student-t responses against independent
  oracles and SBBRMI's Stan density (snag `rkbrmi-censored-995e238d`).

## 0.2.300

- `brm_svi_fit`'s cost per iteration no longer grows with the number of units
  when the units' `@plate` cells declare latents. A target over a model's units
  (`unit_partition = :subjects`, the default) evaluated each unit on the NLME
  model's observation partition. That partition declares to ReactiveKernelsPPL
  the NLME view's owners, and the view leaves cell latents shared, while SVI
  gives each to the unit whose cells read it. RKPPL computes shared values once
  into a prefix that each unit's call reuses while the coordinates it reads
  stay put. A unit's draws move its own latents on every call, so every call
  recomputed that prefix over all units' latents, copied it and pulled its
  gradient back. When SVI's ownership gives units coordinates the view leaves
  shared, the target now prepares its own partition with that ownership
  declared, as a connected target already did. Values, gradients and fits are
  unchanged. On the public event toy of `test/nlme_svi_events_fixture.jl` (365
  days per unit, batch 4, `coupling = nothing`, ReactiveKernels 0.1.239):
  - one unit's partition gradient, timed in one process: 84.5 against 82.4 µs
    at 64 units, 98.7 against 62.4 µs at 1,024;
  - per iteration over 2,000 iterations, the three sizes run side by side:
    11.7 / 12.1 / 14.0 ms at 64 / 256 / 1,024 units before, 13.1 / 12.4 /
    12.2 ms after. At 64 units that is within this host's spread between runs
    (9.3 to 12.3 ms before, 11.5 to 13.1 after);
  - the first fit on a model prepares the extra partition once: 16 s at 64
    units, 21 s at 1,024.
- The steeper growth reported on BRM 0.2.286 with ReactiveKernels 0.1.223 (22
  to 94 ms per iteration from 64 to 1,024 units on that toy) came from
  ReactiveKernels up to 0.1.228. Every partition gradient call there re-ran the
  row calculations that size a cell's `@scan` outputs, over every row.
  ReactiveKernels 0.1.229 removed that (`1a737a3c7`), and BRM's floor of
  0.1.231 already requires it. An environment that pins an older
  ReactiveKernels with an older BRM still pays it.

## 0.2.299

- Default `brm_svi_fit` exploration no longer ends while a global still drifts
  steadily. When the ELBO test passes, exploration goes on unless some recent
  window of the globals' mean and marginal log sd iterates reads split-Rhat at
  most 1.5 (a steady drift reads about 2), up to half of `max_iterations`.
  Settling's scale-relative step cannot finish such a move: on a public
  256-unit toy with a data-pinned non-centred per-unit step (batch 4) the ELBO
  test ended exploration with the step's log spread at -1.40 of -4.7, and the
  fit returned a gain ratio of 0.963 against the generating 1.18. Holding
  exploration completes the descent. `diagnostics.stationarity.exploration.drift`
  reports the gate's last reading, the windows it held and whether its cap ended
  it. The gate is off with `stationarity=false` or `settle_windows=0`, and in
  optimizer checkpoints written before it existed, which keep their switch.
- A `brm_svi_fit` or `brm_svi_resume` that ends without converging (status
  `:max_iterations` or `:settle_limit`) now warns, naming the globals whose
  iterates still move.

## 0.2.298

- Adaptive centering's window-end transport now keeps every cell's model
  point. A correlated block's later margins, a nested grouping's cells and a
  correlated grouped HSGP's later levels are centred on values computed with
  earlier cells' controls. At a restarting window WarmupHMC moves the retained
  pool and the active point through a snapshot of the old map, taken before
  the scoring plan synchronizes the new controls. The snapshot read the new
  controls, so these cells moved to other model points whenever an earlier
  cell's control changed. Measured: up to 0.31 on a three-term block, 0.35 on
  a nested grouping. The map's accessors now keep their own copy of the
  controls, so the snapshot stays the old map. Internally, a synchronization
  that changes a control now replaces the accessors' state object
  (`ir.pairs[k][2].args[1].state`) instead of writing it in place. Code that
  reaches into the wrapper must read the state from the pairs again rather
  than keep an earlier reference. Only warm-up was affected:
  draws after warm-up were exact before and are unchanged. This covers the
  default `ranef_order = :declared` wrappers, RKBRMI included. The
  `:learned`, exact-totals and S2Z wrappers already copied their controls in
  the snapshot.

## 0.2.297

- Fresh `brm_svi_fit` runs establish independent factors during exploration
  before learning `LinearCoupling` in settling and polishing. A mean-point
  unit-gradient baseline reduces spurious dependence from unsettled unit
  means. Together these changes prevent the default coupling's collapse on
  the public 32-unit event/Kalman regression within its original iteration
  budget; reaching the budget still does not certify convergence. Optimizer
  checkpoints keep their saved activation and baseline policies. Diagnostics
  include auxiliary baseline attempts in `unit_gradient_calls`.
- `LinearCoupling` scales its natural-gradient estimate by the number of
  coupled globals, rather than the norm of the same random draw used to
  estimate the gradient. The former draw-dependent normalization changed
  the optimum on nonlinear conditional targets, despite preserving exact
  Gaussian fixed points. The conditional-mean trust bound still limits
  large steps.

## 0.2.296

- RKBRMI's JAX module can return retained vector outputs from a `@plate`
  through `jax_source(...; values=(:name,))`, including when the visit lengths
  come from a different input than the plate iterator. Author `name[i] = ...`
  in the cell; `constrain` returns the vectors concatenated in cell order.
  Bare local assignments remain scratch. Requires ReactiveKernels 0.1.231;
  the test environment pins its published repair `0a9ca6bb`.

## 0.2.295

- RKBRMI predictive replays size an omitted scalar response in a `@plate`
  from the new design's subjects, including cells that also emit vector
  responses. Requires ReactiveKernelsPPL 0.1.176; the test environment pins
  RK `87f5bc58`, which retains plate extents through scalar helpers without
  executing cells for shape inference. The test environment also pins
  WarmupHMC 0.2.21 to satisfy RKPPL's companion dependency floor.

## 0.2.294

- RKBRMI `HiddenMarkov` emissions from `Categorical`, `Poisson`, `Binomial`
  and `Bernoulli` compose RK's native density graphs. The emission plate
  retains its per-state law reuse and ordinary Enzyme reverse gradients.
  Requires ReactiveKernelsPPL 0.1.174 and DistributionKernels 0.1.10; the
  test environment pins RK `93e326d2` with those mappings.

## 0.2.293

- A `@plate` cell latent with no entry in any cell (`z ~ Normal(loc[i], 1)`
  with every `loc[i]` empty, such as optional per-unit steps that no unit
  has) owns no coordinate on RKBRMI, as a zero-length declaration does since
  0.2.157. `brm_nlme_view`, `brm_nlme_model`, `brm_start(rk)` and SVI's
  split into unit terms read it as the same model without the latent. Before,
  they raised ``internal: declaration `z` owns no packed coordinate``, because
  the layout holds a cell latent under RKPPL's entry name
  (`_rkppl_latent_z`) while BRM reads it by its authored name.

## 0.2.292

- Changed: a concise `y ~ CategoricalLogit(@brm(formula))` whose formula is an
  intercept and continuous data columns (summed, or interacted with `&`) is
  one predictor with a coefficient column per non-reference class, and its
  class count K is the response's level count when the data are bound, not a
  property of the declaration. Data with 3 and with 4 classes build one RK
  program, one lowered program and one Stan program. On RKBRMI the
  coefficients are `beta_pop[1:P, 1:K-1]` and the response reads their logits
  row by row (`CategoricalLogit.(eachrow(...))`); on SBBRMI they are a
  `matrix[P, K-1]` sampled flat (`pop_<lp>_beta_flat`, column-major, labelled
  `x[level]` by the descriptor) and K−1 is the Stan data `<y>_nonreference`. A
  data-free replay through `brm_fitted_state` of a design missing a fitted
  class now scores the fitted model, as a `reprocess` already did.
  `effect(y, term) ~ law` still sets `term` in every class. The generated
  predictor is one name, `y_nested_arg1`, printed
  `y ~ CategoricalLogit(eachrow(y_nested_arg1))`, where it was one
  `y_nested_arg1_class<k>` per class. A formula with any other term (factor
  columns, group-level effects, smooths, Gaussian processes, transforms) keeps
  one predictor per class. On SBBRMI a class block takes Normal coefficient
  priors.
- Requires ReactiveKernelsPPL 0.1.172 (new floor): 0.1.170's row form
  `CategoricalLogit.(eachrow(E))`, and 0.1.172 no longer exports its own
  `adaptive_centering_problem`, so BRM's export is the only unqualified one
  again when both packages are loaded.

## 0.2.291

- Faster: RKBRMI builds a `HiddenMarkov` state's emission law once per
  sequence, not once per (step, state), when the law's arguments are read whole
  per state (`Categorical.(eachcol(Phi))`, `eachrow`, `Ref`, a listed law). The
  log-emission matrix is now a plate over the steps per state whose cell
  evaluates that state's law, so the law (for `Categorical`, a column slice and
  its simplex check) is a plate-invariant value RK evaluates once per state.
  On the learnbayes.se notebook's categorical models (K = 2, value and Enzyme
  reverse gradient, RKPPL 0.1.174) this is 2.3–2.6 times as fast and costs what
  a hand-written RKPPL program over `hmm_logdensity` costs: switching 85 → 37
  µs (hand-written 34), softmax emissions 84 → 32 µs (37), hierarchical with 96
  sequences 2,255 → 980 µs (a hand-written program of the same cell algebra
  955). Listed laws take one step plate each, with no per-cell branch on the
  state. A law with an argument read per entry (`Normal.(mu, sigma)`) still
  takes one plate cell per (step, state), as RK's own `normal_hmm_logdensity`
  does, which costs less there than nesting. Densities and gradients are
  unchanged. Before RKPPL 0.1.174, `Categorical` is one Distributions `logpdf`
  call per cell, which RK cannot evaluate once per state, so those models gain
  only 1.3–1.4 times (RKPPL 0.1.168: switching 132 → 98 µs, hierarchical
  3,384 → 2,394 µs).

## 0.2.290

- `y[s] ~ HiddenMarkov(initial, transition, emissions)` in a `@plate` cell
  observes the cell's sequence through a hidden state that moves as a Markov
  chain over K states (new export `HiddenMarkov`, HiddenMarkovModels.jl's
  argument order). `initial` is the first state's law, `transition[i, j]`
  the probability of a move from `i` to `j` (rows sum to one), and
  `emissions` one law per state: a broadcast `Normal.(mu, sigma)` or
  `Categorical.(eachrow(Phi))` (`eachrow`, `eachcol`, `Ref` and listed
  `[p1, p2]` arguments), a vector of laws whose families may differ, or a
  comprehension `[Normal(mu[k], s) for k in 1:K]`; a broadcast argument with
  a step axis (`Normal.(mu .+ beta .* transpose(x[s]), sigma)`) gives laws
  that change with the step. `log_weights = true` takes `initial` and
  `transition` on the log scale. The density sums over every state path
  (forward algorithm): SBBRMI through BRM's `brm_hidden_markov` StanBlocks
  family, with one pointwise value and one forward-simulated sequence per
  cell; RKBRMI through a native graph over RK's `hmm_logdensity`. K comes
  from the data. As a Julia law, `logpdf(HiddenMarkov(...), y)` is the
  same sum.
- Declared matrix parameters on both backends: `W[1:m, 1:n] .~ Family.(args...)`
  draws each entry from a scalar law; `eachrow(G[1:m, 1:n]) .~ Dirichlet(n, a)`
  and `eachcol(G[1:m, 1:n]) .~ Dirichlet(m, a)` declare a matrix whose rows
  (columns) are simplexes, such as a transition matrix. Extents are literals
  or computed from data and stay runtime inputs. SBBRMI declares simplex
  slices as an array of simplexes `G_rows` and reads the matrix `G`.
- `Dirichlet(K, a)` takes `K` from a data field on both backends (it needed a
  literal), and SBBRMI spells `permutedims(M)` as Stan's `transpose`.
## 0.2.289

- **Breaking:** minibatch `brm_svi_fit` now requires stable global and unit
  means and marginal scales, learned centering controls and linear coupling
  coefficients, alongside its ELBO checks before certifying convergence. Exploration can
  switch to its scale-adjusted settling step while moments still move. The bounded
  histories use each unit's actual update clock and split-Rhat; bulk ESS is
  reported separately.
  `diagnostics.stationarity` and snapshots report the checks. Passing is an
  optimization diagnostic, not a guarantee of global optimality or posterior
  accuracy. Pass `stationarity=false` for the previous ELBO-only rule.
- Changed: when settling reaches its cap without passing, completed polishing
  returns `finished=true`, `converged=false` and snapshot status `:settle_limit`.
  Default `settle_windows=nothing` lets the guard use the remaining iteration
  budget; explicit limits are honored, and the ELBO-only policy retains its
  old 100-window default. `settle_windows=0` skips settling and applies the
  iterate check before leaving exploration. Once settling has begun, the final
  polishing steps are reserved inside `max_iterations` even if the guard has
  not passed; this returns an average with `converged=false` and
  `:max_iterations`, rather than a noisy last iterate. Old optimizer
  checkpoints retain their stopping policy and exact continuation; new ones
  preserve bounded iterate histories across interruption and serialization.

## 0.2.288

- Changed: on RKBRMI a `CategoricalLogit`, `Ordinal` or `Categorical`
  response binds rows holding any of its fitted classes `1..K`, not only all
  of them. A `reprocess` of a design holding only some classes is scored as
  the fitted K-class model, so setting every held-out row to class k and
  reading the pointwise likelihood gives that class's held-out probabilities.
  A data-free replay through `brm_fitted_state` does the same when the class
  predictors are named (`CategoricalLogit(eta2, eta3)`). A concise
  `CategoricalLogit(@brm(...))` takes its class count from the data its
  builder sees, so its data-free replay on such a design is still refused as
  another model. A `CategoricalVector` response with a declared level no row
  holds fits as a model of all its declared levels. A code outside `1..K` is
  still refused, naming K. Requires ReactiveKernelsPPL 0.1.168 (new floor),
  whose own floor needs WarmupHMC 0.2.19.

## 0.2.287

- `=` on a term's own parameter address may read declared parameters and
  other model values: `sd(lp, hsgp(x)) = sqrt(log1pexp(sf))` with
  `sf ~ Normal(0, 1)` sets the amplitude to that value, computed where the term
  would have sampled it, and `sf` carries the prior. So a hyperprior whose
  induced law is no named family is the prior of the raw parameter it
  transforms. It works on the `sd`, `length_scale`, `ar` and `mixing`
  addresses of `hsgp` (isotropic, anisotropic, periodic and grouped with
  shared scales), `gp`, `dar`, `cdar` and `car` terms on SBBRMI and RKBRMI,
  and on `rw` on SBBRMI. One scalar expression sets an anisotropic term's every
  length scale. Such a value has no posterior coordinate:
  `brm_term_coordinates`, `hsgp_coordinate_draws`, `hsgp_boundary_check`,
  `hsgp_population_curve`, an
  HSGP's adaptive centering and `brm_start`'s `term_inits=` refuse it by name,
  and `brm_coordinate_transport` pairs the parameters it reads. A
  `length_scale = <sampled name>` that used to be refused as "needs a known
  value" now builds.

## 0.2.286

- **Breaking:** fresh `brm_svi_fit` calls and streaming updates condition every
  unit's variational factor on the globals by default (`LinearCoupling()`, new
  export): on the unit coordinates learned centering does not centre, a unit's
  mean is linear in the global factor's standard-normal draw,
  `z_i = M_i + V_i ζ + U_i⁻ᵀ ε_i`, with `V_i` learned with the fit. A
  population value the data pin only together with the units (a population
  step mean beside per-unit `@plate` cell latent steps) keeps its posterior
  spread instead of the noise-level width independent factors give it. Pass
  `coupling=nothing` for independent global and unit factors.
  `diagnostics.coupling` reports each unit's coupled rows and globals, `V` and
  its conditional and marginal sds; `diagnostics.q`'s unit factors are the
  conditionals at the global mean, which factor starts and `brm_svi_combine`
  read. A streaming checkpoint saves each coupled unit's regression on its
  coupled globals, and the next window's prior for that unit is conditional on
  them. Optimizer resume keeps the saved policy. Not with
  `laplace=GaussianBlockLaplace()`.
- `diagnostics.centering.uncentered` lists `@plate` cell latents and the
  sampled locals of components called in cells, with the reason.
- `brm_nlme_view`'s refusal of a cell latent whose law argument is computed per
  cell from a sampled value names that condition (also `m .+ loc[i]`, a sampled
  scalar combined with the cell's data), not only a per-cell model value.

## 0.2.285

- Added: `effect(y, term) ~ law` on a concise
  `y ~ CategoricalLogit(@brm(formula))` response sets `term`'s coefficient in
  every non-reference class, on both backends; `effect(y, Intercept)` and
  `effect(y, :)` work the same way. A law that reads data reads it as data, so
  one program serves every value of a data-valued scale. A per-class address
  of a generated class predictor beside it is refused by name.
- Changed: on RKBRMI the level table of a `CategoricalLogit`, `Ordinal` or
  `Categorical` response is the fitted value `y_fit_levels =
  brm_fit_levels(y_fit)` of a fit-role copy of the response, not a literal
  `Base.vect(...)` of its labels. Models that differ only in the labels of
  the response emit one program. A frozen `reprocess` and a data-free replay
  (`brm_fitted_state`) code the design's rows against the fit's levels and
  refuse a label the fit never saw ("not a training level"); before, a frozen
  replay took the design's own levels. The class count is still a program
  shape (one predictor per non-reference class).
- Changed: a replay keeps a leveled response's fitted class count. A design
  that holds only some of the fitted classes, or a `CategoricalVector`
  response with a declared level no row holds, is refused by name, because
  ReactiveKernelsPPL binds a leveled response only when it holds every level
  (ReactiveKernels snag `rkppl-leveled-re-328038d0`). Before, such a replay
  was planned with the design's own level count and refused by arity.
- An emitted JAX module computes that level table from the `y_fit` input in
  `prepare_data` and codes `y_raw` against it there, where it inlined the
  labels before. For a `CategoricalVector` response the module now takes the
  levels as an input (`UNTRANSLATED`), as it does for a categorical grouping;
  `rk_bound_data` supplies them.
- **Breaking:** the emitted program of an RKBRMI model with such a response
  changes. Re-export fitted states of these models with this version.
  Existing SVI/SMC optimizer checkpoints and streaming states are refused by
  the program-identity check; finish those runs on their original version or
  restart them.

## 0.2.284

- Changed: RKBRMI models with `hsgp(x; cov=:periodic, period=P)`, including
  `anchor=` and `rows=`, emit the Fourier basis, length-scale-floor bisection
  and Bessel spectral weights as explicit ReactiveKernels graphs. Harmonic
  count, period, anchor and row count remain inputs to one program. The native
  model, priors and coordinate order are unchanged.
- The ReactiveKernels compat floor and test pin are 0.1.198, which includes
  positional kernels, captured group-label predicates and callable arguments
  in JAX data-preparation helpers. The bundled RKPPL 0.1.162 requires the
  test environment's WarmupHMC pin to move to 0.2.18.
- The emitted JAX module prepares the periodic basis and floor from its data
  inputs. Its eager and jitted densities and gradients match native Enzyme,
  including when prepared data are passed as JIT arguments and for a single
  harmonic.
- **Breaking:** the emitted periodic-HSGP program changes. Re-export fitted
  states of these models with this version. Existing SVI/SMC optimizer
  checkpoints and streaming states are refused by the program-identity
  check; finish those runs on their original version or restart them.

## 0.2.283

- Added: `rk_bound_data(rk, source)` collects exactly the `prepare_data`
  inputs of an emitted `JAXSource`, under their authored names. Scalar data
  and constants used in a plate could previously be available only under
  internal native names, so looking up the module's input names in
  `rk_bound_data(rk)` failed. The new method obtains missing values through
  RKPPL's public `frozen_values`, preserving frozen and fresh replay behavior.
  The one-argument native binding and its checkpoint identities are unchanged.
  JAX callers should pass their emitted source to the new method.

## 0.2.282

- **Breaking:** fresh `brm_svi_fit` calls learn partial centering by default,
  over every cell supported by `LearnedCentering()` (unit-owned Gaussian
  random effects, Gaussian vector elements and grouped HSGP weights). Pass
  `centering=nothing` to retain the plain factorization. Unsupported cells
  stay in their packed coordinates; `diagnostics.centering.uncentered` lists
  eligibility exclusions, not authored `@plate` cell latents. Streaming updates and optimizer resume
  keep the saved policy, including plain checkpoints from earlier releases.
  `laplace=GaussianBlockLaplace()` keeps its separate integration path.
- Fixed: `brm_svi_combine` and factor-level `start=` accept centered fits and
  checkpoints. Each unit saves a small affine map at its last fitted global
  mean; combination uses it to project the unit Gaussian to packed coordinates
  before the existing slice carry. This is a conditional Gaussian start,
  not the full marginal over global uncertainty; `receipt.centering` names
  the projection and centered slices. An older centered checkpoint without
  maps must be checkpointed again from its original live fresh fit, or updated
  with a window covering the units with missing maps, before combination;
  streaming and optimizer resume still accept it. Dense unit factors retain covariance
  through correlated maps. Structured centering initialization retains the transformed
  rank part and residual marginal variances, projecting residual correlations.
- Clarified: `converged` reports optimizer completion, not calibrated
  uncertainty. Previously measured SVI/NUTS SD ratios of 0.25–0.85 were examples,
  not bounds; the plain population factor can be substantially narrower.

## 0.2.281

- Fixed: `RKBRMI(brmi, state)` resolves `optional(...)` priors before
  preparing replay data, as the training constructor does. A fitted model
  whose prior block includes an absent term now replays from its saved state;
  priors for present terms still apply and unmarked missing addresses still
  error. The fitted-state format and original model provenance are unchanged.

## 0.2.280

- Changed: on RKBRMI, `mean` and `var` of `LogNormal(mu, sigma)` and of its
  one-sided truncations `truncated(LogNormal(mu, sigma); lower=lo)` and
  `truncated(LogNormal(mu, sigma); upper=hi)`, and `logcdf` and `logccdf` of
  `LogNormal(mu, sigma)`, now call ReactiveKernels' own distribution arithmetic
  (`ReactiveKernelsDistributionKernels`) instead of an opaque Distributions.jl
  call. BRM recognizes the constructor and the statistic by identity, so
  qualified names and aliases mean the same, and a caller-defined function of
  the same name, a two-sided wrapper (including an explicit infinite second
  bound) and array statistics keep their existing meaning. Values and Enzyme
  Reverse gradients agree with the Distributions route to about 1e-10 on a
  1024-row model; one-sided moments and tails are within 1e-13 relative of
  512-bit references over the deep-tail grid of the bounded-moment fork. The
  RK route no longer needs the nsiccha Distributions moment fork; SBBRMI (Stan)
  and plain Julia still do. `mean(...)` of these laws now translates through
  `jax_source`; `var(...)` does not yet (ReactiveKernels todos `0apz4d2`,
  `02uc1p5`). Moments shared across a plate are computed once outside the row
  loop, as they were before. In the retained 1024-row benchmark, both routes
  allocate zero bytes for values and 80 bytes for gradients, with no per-row
  temporaries. Native gradients take 0.90–1.03 times the opaque route's time
  with shared parameters and 1.09–1.31 times with row-varying bounds; this is
  not a uniform speedup.
- Changed: on RKBRMI, the densities of missing-value completions and shares
  (`_BRMShares`, grouped shares, lower-bounded laws and shares, and the
  non-centred entry and group-share weights) take their base law from
  ReactiveKernelsPPL's public `sampling_distribution_graph` for every family
  it maps (Normal, LogNormal, Gamma, Exponential, Cauchy, Laplace, Logistic,
  TDist, Gumbel, Weibull, InverseGamma, InverseGaussian, Rayleigh, Chi, Chisq,
  FDist, BetaPrime), instead of a numerical Distributions callback. Authored
  normalization, support, exact totals and Jacobians are unchanged; any other
  law keeps its numerical adapter. Lower-bounded completion weights are now an
  explicit plate over the free entries; support-bounded weights keep their
  dotted call, which strict per-unit NLME partitions need.
- RKBRMI now requires ReactiveKernels 0.1.161 and
  ReactiveKernelsDistributionKernels 0.1.3 (a new weak dependency of the
  ReactiveKernels extension).

## 0.2.279

- Added `brm_smc_rescore` for initial and cumulative RKBRMI checkpoints,
  carried-window checkpoints, and prepared embedded-Laplace checkpoints.
  It explicitly recomputes endpoint scores after moving between CPU code
  generation targets, accepting only drift within the supplied `rtol`
  (default `1e-10`). It returns a new checkpoint with an audit record;
  `brm_smc_resume` retains exact score checks and all model/data guards.
- The ReactiveKernelsPPL compat floor and test pin now include 0.1.156,
  which provides `rescore_smc_checkpoint`. This does not migrate checkpoints
  written with older package versions or rescore unfinished tuning pilots.

## 0.2.278

- Changed: an RKBRMI `car(area; edges = (from, to), type = :icar | :bym2)`
  field is one program for every graph of its declaration. The number of
  structured areas, each connected component's start and size, and the
  components' soft sum-to-zero scales `0.001 n_c` were literals of the emitted
  program, so a graph of another size (another station network) compiled its
  own RKPPL program and JAX module. They are now bound graph columns
  (`car_<lp>_<area>_comp_start`, `car_<lp>_<area>_comp_size`, beside
  `node1`, `node2`, `struct_pos`, `inv_scale` and `is_struct`): the block
  declares `phi[1:sum(comp_size)] ~ ICAR(node1, node2)` and the components'
  sums are one vector factor `phi_sums .~ Normal.(0, 0.001 .* comp_size)`,
  as `rkppl_model(:car_bym2)` spells it. Coordinates, densities and gradients
  are unchanged. A frozen `reprocess` keeps the fitted graph as before. The
  `car_units` separated lowering is unchanged. (Snag
  `rkbrmi-car-term-878e3dbd`; user principle `0ikeidi`, sizes are runtime
  inputs.)
- The `ReactiveKernelsPPL` compat floor is now 0.1.145, the first release
  that admits a density factor on a parameter-derived vector definition
  (the components' sums).

## 0.2.277

- Fixed: `brm_svi_fit`'s exploration ended at the `min_windows` floor whenever
  the two-window test passed while the trend's last `trend_windows` windows
  still reached back to the first window, and that window sat far below the
  rest. A start that climbs from far below is no line: its residual swamped the
  slope's error, so the trend test could not read a rise however plain it was.
  On a downstream model with a non-centred step `m + s z_i` at 32 units (batch
  4, seed 1) the first window's trimmed ELBO sat about 46,000 nats below the
  next 39, the slope over windows 1 to 40 read t = 1.9 (7.2 without the first
  10), and exploration stopped at window 40 with the step at 0.84 against a
  truth of 1.18, exactly where the two-window test alone stopped it (snag
  `brm-svi-fit-stop-4840e476`). While the last `trend_windows` windows reach
  back into the first `patience`, the slope is now read both through them and
  without them, and exploration goes on while either rises. There exploration
  now runs 207 windows and ends at 1.180, 162 nats higher on shared draws; at 8
  and 16 units it stops at the same windows as before (157 and 208). A fit never
  explores less than on 0.2.264 to 0.2.276: on stationary window noise the stop
  moves later in about 2.5% of runs (1% before), by a few windows. An optimizer
  checkpoint written by BRM 0.2.264 to 0.2.276 records no `trend_skip` and
  continues on the line through the first windows alone, as it ran.

## 0.2.276

- Changed: the `jax_source(rk.model, rk_bound_plan(rk))` module of an RKBRMI
  computes each grouping's level coding in its `prepare_data`, from the raw
  labels: the fitted levels (`g_fit_levels = brm_fit_levels(g_fit)`) and each
  row's position among them (`g_level = brm_level_indices(g, g_fit_levels)`).
  `prepare_data` takes `g` and `g_fit` (and no longer `g_fit_levels` or
  `g_level`), and `m.UNTRANSLATED` no longer lists them, so the module of a
  model with `(1 | g)`, `(1 + x | g)`, several groupings or a multi-membership
  block runs on new raw data without Julia. Before, both came from
  `rk_bound_data(rk)`. Both functions are now one source for Julia and the
  module (`@_brm_traceable`, as the ragged-join partition is since 0.2.270).
  Native values are unchanged: the fitted levels are the labels' distinct
  non-missing values sorted by `isless`, as `CategoricalArrays.levels` gives
  them. A categorical grouping column keeps its declared level order and
  unobserved levels, which its labels do not carry, so its levels and
  positions stay module inputs; a data-free replay's fitted levels come from
  its fitted state, as before. The module's `sort` and `unique` need
  ReactiveKernels 0.1.144 or later (measured on 0.1.154). (Snag
  `rkbrmi-grouping-589e4a34`.)
- Changed: `brm_fit_levels` of labels that `isless` cannot order (`Any[1, "a"]`)
  raises that `MethodError`, as SBBRMI's level fit does; it returned them
  unsorted before.

## 0.2.275

- Fixed: a fitted state (`brm_fitted_state`) exported by BRM 0.2.228 to 0.2.269
  replays again on this version (`RKBRMI(builder(design), state)`, and
  `reprocess` / `rk_design_binder` on that backend) when its model reads columns
  through a ragged join (`groups(g => cells)`). Since 0.2.270 the partition
  passes the join's columns as one tuple, `brm_ragged_rows(names, group, cell,
  (a,))`, and the replay compared the state's stored program with this
  version's text verbatim, so every such state was refused with "the new data
  changes the fitted RK program" although neither the data nor the model had
  changed. A stored statement is now read in this version's form before the
  comparison, one rewrite per emission change that alters only how a statement
  reads (macro-call places since 0.2.228, the ragged tuple since 0.2.270). The
  comparison itself stays exact: a state whose program changed otherwise, in
  what it computes or by an emission change without a rewrite (a `gmrf` field
  without `cor` exported before 0.2.230), is still refused.
- Changed: that refusal, on a data-free replay, now says that the state may have
  been exported by a version that emits the model differently, names this
  version, and says to export the state again from the fit. `reprocess` on a
  training fit keeps its message.
- Tests: `test/rk_fitted_state_versions.jl` replays the fitted-state programs
  that released versions exported (`test/fitted_state_programs/`, 0.2.264 and
  0.2.272) against this version's. An emission change that fails it either adds
  its rewrite, so earlier states keep replaying, or requires earlier states to
  be exported again and says so here.

## 0.2.274

- Fixed: on RKBRMI, the log density of a `gmrf` field is `-Inf` outside its
  support instead of an error, for the `neighbors=` form and the `mesh=` form.
  That covers a zero or infinite length (an `exp` overflow or underflow of the
  unconstrained coordinate) and lengths so far beyond the read domain that the
  field's conditioning systems (`neighbors=`) or its sparse factor (`mesh=`)
  are numerically singular. Before, `rk_logdensity_problem` raised `DomainError`
  at those long lengths ("gmrf conditional variance is not positive", or `log`
  of a negative pivot) and answered `NaN` for a `mesh=` field at a zero or
  infinite one. The error ended Pathfinder's line search during initialization,
  which an `-Inf` answer makes back off: a `neighbors=8` field started at
  `brm_start(rk, (;); base=:prior_median)`, whose zero field favours ever longer
  lengths, failed every chain and now fits. A negative or NaN length is still an
  error. Prediction (`brm_gmrf_predict`) and the `multiresolution=` form are
  unchanged.

## 0.2.273

- Changed: an RKBRMI `cdar(step; by = group, cor = C)` walk is one program for
  every dataset of its declaration, and costs `O(P W)` per evaluation (`P`
  groups, `W` steps) instead of `O(P W²)`. The program computes the walk's
  groups and steps from fit-role inputs (`brm_fit_levels(<column>_fit)`), so
  `P` and `W` are inputs, not literals: networks of 2, 6 and 12 stations, or
  other day grids, share one RKPPL program and one JAX module. The walk is one
  recurrence per group, `d[1] = sigma e[1]`,
  `d[w] = rho d[w - 1] + sigma sqrt(1 - rho^2) e[w]`, in the RK kernel
  `brm_cdar_walk`, replacing the closed form `sigma * (L * eta) * T` with
  its `W × W` decay matrix (and the bound `lag`, `mask` and `first` columns,
  `W²` numbers each). Coordinates, densities and gradients are unchanged, and
  a cell still reads only its own group's innovations (or the groups a
  correlated `C` couples to it), so `brm_nlme_view` and per-unit Laplace and
  SVI read the walk as before: each group's innovations are gathered at its
  positions in the grid, bound as data (`brm_walk_rows`). Rows find their
  group and step by binary search (`brm_walk_positions`). (Todo `0vwe5uy`;
  user principles `0ikeidi`, sizes are runtime inputs, and `0v0xrxl`, never
  quadratic.)

## 0.2.272

- Fixed: `rk_design_binder(rk; resample_groups=[:g])` gives the inputs of a cut
  at a draw `u` of the fit again, for any number of new levels of `g`.
  Since ReactiveKernelsPPL 0.1.108 a query unpacks `u` with its binding's
  layout. The design's binding sized `g`'s standardized draws by the design's
  levels, so every coordinate after the block was read at a shifted position,
  with no error: with 2 new subjects on a 12-subject fit, the intercept came
  from a subject's standardized draw. `binder(design)` and `binder.fitted` now
  hold the fit's level set of `g` (`g_fit_levels`, or a multi-membership
  block's `b_mm_..._groups`), which sizes the block as in the fit, while the
  rows read the design's own levels by position (`g_level`). The new levels'
  effects come in HAVE as before. A data-free fit takes the level set from its
  fitted state.
- Changed: `binder(design)` with `resample_groups` no longer equals
  `rk_bound_data(reprocess(rk, design; resample_groups))`. That replay is a model
  of its own rows, whose coordinates hold the new levels' standardized draws,
  which SVI windows and slices (`RKBRMI(builder(slice), state;
  resample_groups)`) fit. A draw of the fit does not apply to it: its density
  refuses one by length, and RKPPL's whole-model queries over `rk_bound_plan`
  read the replay's own coordinates. **Breaking:** a caller that evaluated a fit
  draw with `rk_bound_data(reprocess(rk, d; resample_groups))` (brm-use's
  earlier recipe) takes its inputs from `rk_design_binder(rk; resample_groups)(d)`
  instead. The earlier recipe has misread the draw since RKPPL 0.1.108.
- Refused: on a binder design that gives a `gr(g, by = s)` block, or a data-free
  fit's multi-membership block, other levels than the fit's. Those blocks size
  their draws by the design's own columns, which no fitted level set replaces,
  so a draw of the fit does not apply. With the fit's level counts they bind as
  before.
- Tests: `test/rk_resample_binder.jl` checks fewer, as many and more new levels
  than the fit, a correlated block shared by two predictors, a multi-membership
  block, a data-free fit and the `gr` refusal, against the fit's own values and
  closed forms at a draw whose coordinates all differ. The resampled-replay
  checks in `rk_reprocess.jl`, `rk_predictive.jl` and `rk_multigroup_replay.jl`
  read the binder's inputs. `rk_design_binder.jl` and `rk_fitted_state.jl` compare
  a resampling binder's inputs with the replay's plus the fit's level set, and
  `rk_design_binder.jl` checks the binder's value at a draw of the fit against
  the replay's value at that draw carried onto its own coordinates by name.

## 0.2.271

- Added: `rkppl_model(:car_icar)` and `rkppl_model(:car_bym2)`, the areal field
  of the `car(area; edges=(from, to), type=:icar | :bym2)` term as BRM-owned
  `@rkppl` bodies over raw labels, `r ~ body(area, from, to)`. Each prepares
  its graph in the model with `StatisticalPreparation.car_graph`, gives
  `phi ~ ICAR(node1, node2)` one soft sum-to-zero `Normal(0, 0.001 n_c)` per
  connected component (one vector density factor, so the body does not depend
  on the graph), reads 0 on an island under ICAR and `sigma * theta` under
  BYM2, and returns each row's effect. Priors: `sigma ~ HalfNormal(1)`,
  `rho ~ Beta(0.5, 0.5)`. The BYM2 body spells the structured scale
  `sqrt(rho) .* sqrt.(inv_scale)`, finite in its derivative on an island.
  Lowering them needs ReactiveKernelsPPL 0.1.145, which admits a density
  factor on a parameter-derived vector definition; on older RKPPL they are
  refused when lowered and the other bodies are unaffected. `jax_source`
  does not translate a model calling them yet (ReactiveKernels snag
  `jax-source-refus-8c6ed1ec`); the same statements over `car_graph`'s
  fields bound as data give the same densities and translate. The test
  environment pins RK main `1701fb2e` (RK 0.1.143 / RKPPL 0.1.145).
  (Todo `067oh9l`, from snag `rkppl-model-cata-3a839597`.)

## 0.2.270

- Changed: an RKBRMI's ragged-join row partition — `brm_ragged_rows`,
  `brm_ragged_rows_ordered` and `brm_ragged_rows_shared`, emitted for a grouped
  read `x[rows[i]]` with `rows = groups(group => cells)` — takes the columns
  read through the join as one tuple, `brm_ragged_rows(names, group, cell,
  (a, b))`, instead of trailing arguments. The partition, its refusals and the
  ordered join's sort are one source (`src/ragged_rows.jl`) shared by
  planning, `rk_design_binder` and the RK graph, which BRM's ReactiveKernels
  extension registers as RK `@traceable` source: `jax_source(rk.model,
  rk_bound_plan(rk))` translates the partition into the module's
  `prepare_data` instead of raising `JAXEmissionError: eachindex of
  IndexLinear` at it. Partitions, refusals and messages are unchanged, and a
  partition still allocates only its cells; the ordered join now sorts with
  its own stable merge sort, which orders as Base's stable sort by `isless`
  does except that a -0.0 and a 0.0 tie. (Snag `jax-source-brm-r-f6503407`,
  decision `1fg2s0z`.)

## 0.2.269

- Added: an RKBRMI fit with an `mi(x)` covariate forecasts new rows.
  `reprocess(rk, design; resample_covariates=[:x], keep_observed=true)`
  uses the design's observed `x` values as given and makes its missing
  entries coordinates of the replay, in place of the fit's training gaps;
  every other coordinate is the fit's. The new RKBRMI method
  `transport_draws(rk, replay, draws; resample_covariates=[:x], rng)` maps the
  fit's posterior draws onto the replay. It copies shared coordinates by name
  and draws the design's missing entries from their law, which is exact for a
  non-centered `Normal` or `LogNormal` completion without group totals
  (`RKBRMI(model; completions=[:x])`). The replay builds its own kernel for
  its coordinates and evaluates natively and through `jax_source`. Other completions, `keep_observed=false` (SBBRMI's
  population prediction, which draws every row) and data-free replays of a
  fitted state are refused by name. Before, `reprocess` refused any design
  whose missing entries differed from the fit's.
- Tests: the test environment pins ReactiveKernels `main` `88813eb3` (RK
  0.1.132 / RKPPL 0.1.141). `test/rk_jax_models.jl` now requires the
  multi-axis and level-correlated HSGP terms, which RK 0.1.132 translates,
  and checks a forecast replay's module. `test/rk_mi_forecast.jl` checks
  the forecast natively.

## 0.2.268

- Fixed: `adaptive_centering_problem` is the wrapped density exactly at its
  compiled centring (the default start) wherever that density is finite, also
  where a random-effect block's scale leaves `Float64`'s range. A cell's log
  scale was `log(tau * stick)` with `tau = exp(coordinate)`; below a log scale
  of about -745 `tau` is `0.0`, its log `-Inf`, and `-Inf` times the zero
  exponent `t - c` made the map, log density and gradient `NaN` where the model
  is finite. Pathfinder's line searches reach such points from a random start,
  so WarmupHMC's initialization ran differently through the wrapper than
  through the model it wraps. A cell's log scale is now its coordinate (plus
  the correlation factor's and a Student-t level's log) wherever the product is
  not a normal number (a log scale below about -708, subnormal or zero, or
  above 709), and unchanged, bit for bit, everywhere else. This
  covers the ordinary, R2D2 and joint accessors, a nested cell's containing
  location, the `K <= 2` reverse pass and the blockwise pass. On a downstream
  model with six `||` margins, two `cdar` fields and plate cell latents (12
  groups, dimension 560), the RKBRMI wrapper under `completion_warmup_mcmc`
  (4 chains, quorum 3, seeds 301-304) missed its quorum before: through the
  wrapper, the Pathfinder starts of chains 2 and 3 differed from the plain
  density's and landed with log scales near -36 to -66, where chain 3 froze
  and chain 2 kept 12 % divergent draws. Now its starts are the plain
  density's, chains 1-3 complete with no divergent draw, and the largest R-hat
  is 1.016 (minimum ESS 138) where the plain RK density's is 1.883 (ESS 4, the
  intercept block). Chain 4's random start (seed 304) freezes the plain density
  as well; a start from `brm_start` avoids it. Not covered yet: a
  correlated block's later terms divide by an earlier term's `tau^c`, which is
  `0^c` off the compiled frame once that `tau` underflows, and the
  `ranef_order = :learned` maps (snag `rkbrmi-adaptive-326587b2`).

## 0.2.267

- Added: `StatisticalPreparation.car_graph(area, from, to; nodes = nothing)`
  returns the adjacency graph of an areal field as the `car(area; edges=(from,
  to), nodes)` term prepares it: the areas' sorted labels, each row's area,
  the ICAR edge positions on the areas with neighbours, the connected
  components, each area's field position (`n_struct + 1` on an island) and
  the exact BYM2 scaling factors. A hand-written `@rkppl` model binds these as
  data and writes its own `ICAR` and BYM2 statements; that model translates
  through `jax_source` and matches the native density and gradient (brm-use
  `references/rkppl-bodies.md`).
- The `rkppl_model(name)` docstring names every available body.

## 0.2.266

- Added: a data-only assignment, a formula column and a model-scope
  expression apply the smooth Base functions `sin`, `cos`, `tan`, `sinpi`,
  `cospi`, `sinh`, `cosh`, `tanh`, `asin`, `acos`, `atan`, `log2`, `exp2`,
  `cbrt` and `abs2` per element, as they already did `log`, `exp`, `sqrt` and
  `abs`. A cyclic covariate from a period held as data,
  `cycle = sinpi(2 * day / period)`, is now a data column at every site that
  takes one, on RKBRMI as on SBBRMI. Before, RKBRMI refused it as "not a data
  column". RKBRMI computes it in its graph, so `jax_source` puts it in the
  module's `prepare_data`.
- Fixed: RKBRMI writes a negated data-only expression (`exp2(-abs(t))`) as
  `-x`. Before, it wrote the dotted `.-x`, which ReactiveKernelsPPL refuses
  ("function (.-) not in the slice-1 assignment allowlist").
- Changed: an `mi()` column without missing entries emits the same RK program
  as one with gaps, its missing block over an empty row axis, so its missing
  count is data (user principle `0ikeidi`). A fit with gaps and a design
  without them now share one program and one `jax_source` module. Densities,
  gradients and coordinates are unchanged: the empty block adds no coordinate
  and contributes 0.
- Added: every definition RKBRMI emits into its RKPPL program carries a
  docstring that says what it computes. This covers component submodels
  (`brm_population_effects`, `brm_group_effects`, `brm_hsgp_effect`, …),
  blocks (`brm_cdar`, `brm_differenced_ar1`, `brm_gmrf`, `brm_car_icar`,
  `brm_missing_covariate`, …) and statistical helpers (`brm_prepared_indices`,
  `brm_covariate_mean`, the HSGP basis graphs, …). The text is written where
  BRM builds the definition's body, and the record names that line of BRM's
  source. `ReactiveKernelsPPL.rkppl_documentation(rk_bound_plan(backend))`
  now holds an `owner = :definition` record for each instantiated submodel,
  at its instance path (`(:pop_mu,)`), beside the authored declarations'
  records. ReactiveKernels' JAX export renders these records as the
  docstrings of the module's functions. The printed program shows the
  docstrings. Program identities (`_rk_program_statements`, fitted-state
  replay, SVI and SMC checkpoints) read the program without them, so they
  are unchanged, as are densities, gradients and coordinates.
- Tests: `test/rk_jax_models.jl` and `test/rk_jax_inference.jl` check RKBRMI's
  `jax_source` modules in a real Python process against the native model.
  The test environment pins ReactiveKernels `main` `ddc30859` (RK 0.1.130 /
  RKPPL 0.1.140), which carries RK's JAX lowering.

## 0.2.265

- Added: an entry of `linear_predictors(brmi)`, the `(; name, link_lhs_fn)`
  record, is a predictor address. `popcoefnames`, `predictors`,
  `grouping_factors`, `dependencies` and `linear_predictor_op` each take it and
  read it as its `name`, so a scan passes every entry on as it comes:
  `Dict(lp.name => popcoefnames(brmi, lp) for lp in linear_predictors(brmi))`
  answers `nothing` for a declared parameter or a `kernel(...)` binding. Before,
  each helper took only a `Symbol`, and passing an entry raised a `MethodError`.
  Calls with a `Symbol` are unchanged.

## 0.2.264

- Changed: `brm_svi_fit`'s exploration ends only where the trimmed ELBO's
  least-squares slope over the last `trend_windows` windows (new keyword,
  default `4 patience + 1`, 41 at the defaults) is not above twice its standard
  error, as well as where the two-window test has passed. The error is read from
  the residuals about that line, each window one batch. Two windows `patience`
  apart cannot see a rise below about twice their noise, and a global that meets
  every unit on a ridge climbs that slowly: a non-centred step `m + s z_i` that
  each unit's data pin only in sum lets the spread `s` fall only as fast as every
  `z_i` grows. On such a toy (8 and 16 units of 100 rows, batch 4, 5 seeds each)
  the two-window test ended exploration at the 40-window floor every time, with
  `exp(m)` at 0.90 to 0.98 where 400 windows put it at 1.17 to 1.19. The trend
  test explored 112 to 136 windows, its factor was 14.6 to 36.2 nats better on
  shared draws and within 0.5 nats of the 400-window run's, at about 2.1 times
  the iterations. A downstream model of that shape gave a step 0.95 against
  NUTS's 1.19 under the two-window test and NUTS's value under this one (snag
  `brm-svi-fit-rkbr-f41cb255`). On 400-unit synthetic models (batch 8, seeds
  1-3, paired draws) the returned factor's ELBO rose by 5.0 to 7.8 nats with
  correlated Gaussian random effects, 26.9 to 37.8 with a weakly read log-scale
  field and -0.03 to +0.10 with Poisson random intercepts, at 1.05 to 2.0 times
  the iterations; on an exactly Gaussian model with tight globals the gap to the
  family's optimum fell from 61.6 to 56.3 nats (32 coefficients) and 56.0 to 54.9
  (8). On stationary window noise the trend test delays the stop in about 1% of
  runs. `trend_windows=0` restores the earlier rule. A
  fit on a fixed seed explores identically until the earlier rule's stop and may
  run longer from there. An optimizer checkpoint from BRM 0.2.263 or earlier
  records no `trend_windows` and continues on the two-window test it ran with.
  `laplace=GaussianBlockLaplace()` is unchanged and refuses the keyword.

## 0.2.263

- Added: `adaptive_centering_problem(rk::RKBRMI, problem, ad_backend;
  centeredness, ranef_order)` wraps `rk_logdensity_problem(rk; ad_backend)` in
  WarmupHMC's adaptive partial centring of random effects, as the SBBRMI method
  does for a compiled Stan problem. Every ordinary Gaussian random-effect block
  with sampled scales (scalar, correlated, `||`, `|ID|`) gets one control per
  level and term, `c = 0` being RK's standardized draw and `c = 1` the level's
  total: a cell is centred on its predictor's population coefficient, and a
  grouping nested in a coarser one also on that grouping's effect. The map,
  Jacobian and gradients are exact; draws stay in the RK layout's frame.
  `adaptive_centering_blocks(rk)` lists the blocks by RK layout position, and
  `adaptive_centering_controls(adaptive, rk)` reports the cells. Student-t,
  known-value, stratified and level-correlated blocks and bounded scales raise
  on RKBRMI; multi-membership and R2D2-scaled blocks and HSGP, `car`, `cdar`
  and `gmrf` coordinates keep the emitted frame. Before, an RKBRMI could only
  be sampled non-centred under NUTS.

## 0.2.262

- `cdar(step; by = group)` without `cor` is now the walk with independent
  levels, and so is `cor = I_g` with a data field holding `LinearAlgebra.I`.
  Neither forms a `P × P` matrix: SBBRMI emits `_sb_cdar_iid` (Stan function
  `independent_damped_walk`), which ships no `L`, `A_new` or `L_new` data and
  multiplies by no factor, so the data and the work per evaluation are linear
  in the number of levels, `O(P W)`. Before, `cor` was required and independent
  levels needed a dense identity: for 1,700 levels, 2.9 M entries (23 MB) of
  data, an `O(P³)` Cholesky factorization at build and `O(P² W)` work per
  evaluation. The law, the coordinates (`sigma`, `rho`, `eta`), forecasts and
  `resample_groups` redraws are those of a dense `cor = I`; a redraw of levels
  the fit did not see reads no `cor`. RKBRMI, adaptive centring and
  `brm_nlme_view` take the term the same way. A scaled identity `c * I` is
  refused, since `sd(lp, cdar(step))` is the scale. Snag
  `independent-per-e13d14f0`.
- Fixed: preparing a `cdar` term looked each row's level up with a scan over
  the levels, `O(N P)` for `N` rows; it is now a hash lookup, `O(N + P)`.

## 0.2.261

- Fixed: two bindings of one program now give `brm_nlme_model` the same subject
  cell groups in the same order, so a later binding reuses the code an earlier
  one compiled. Before, the groups followed the data. A plate observation whose
  density count equalled the subject grouping's row count was read by those rows
  and joined the plate group, which went first; in a binding where the counts
  differed it was measured and became a group of its own, after the observations
  before it. The groups' order set the partition keys' order (`brm_nlme_unit_<g>`
  and the partition's `by`), so the model's type changed and the later binding
  compiled its NLME model and first SVI fit again. On the test's toy, in one
  process, the second binding compiled 2.7 s preparing the model and 8.0 s in its
  first `brm_svi_fit`; it now compiles 0.01 s in each. A downstream report, on
  BRM 0.2.242, measured 118.9 s of compilation for such a second binding (76.7 s
  with a pending ReactiveKernels fix for the same order on its side), against
  1.1 s for one whose plates were empty in the same places.
- The groups are now the program's: the observations of one authored
  `@plate for` cell (with the series its `@scan`s observe, and the formula
  observations of its output observed per subject) share one group, measured or
  not; every other observation is a group of its own; the groups follow the
  program's pointwise order. A group whose observations attribute their cells
  differently is split into one group per observation. Two `@plate for` cells
  over the subjects are now two groups (before, every plate observation read by
  rows shared one), so a nested model's structural reads prepare one cell query
  per plate, and its η Hessian patterns are those of each plate's own cells.
  Values, gradients and attribution are unchanged.
- `test/nlme_binding_cell_groups.jl` covers both bindings: the same groups,
  order, partition keys and model type, and lockstep, per-subject and unit
  values against the full density.

## 0.2.260

- New, **a stopgap**: in minibatch SVI (`brm_svi_fit` and its resume), a global
  whose prior reads no other coordinate no longer drifts far wider than that
  prior. Adam steps a coordinate by about its step size whatever its gradient
  noise, so where the noise dwarfs the prior's pull the factor's scale and rank
  row random-walk, and where the gradient grows with the draw (a log length
  inside a random-feature phase) a wider factor meets larger noise: one such log
  length under a N(-1.386, 0.5) prior reached a marginal sd of 378 in
  exploration and overflowed the density. Its marginal sd under q, `√(exp(2ρ_k)
  + |Β_k|²)`, is now held at most `sd_bound` (a new keyword, default `2`) times
  the sd of the Gaussian closest to its prior (the factor a fit on no data would
  reach). This treats the symptom: the optimizer still does not see the prior
  through that noise, the mean can still wander, and where a posterior is wider
  than the bound (a heavy-tailed prior under prior-data conflict, a periodic or
  multimodal likelihood) q is held too narrow. So a fit that ends with a global
  at its bound warns and names it, `diagnostics.sd_bound` reports the `factor`,
  each global's `bound` and those `at_bound` (with `stopgap = true`), and
  `sd_bound=nothing` turns the bound off. Globals whose prior reads others
  (centered field states, their lengths) and flat priors have no bound. A fit
  whose factor stays inside the bound is unchanged to the last bit, checkpoints
  keep their layout, and a checkpoint written before this version resumes with
  the default bound. A global whose prior sd is below half of `global_scale`
  (0.1 by default), where every global starts, is at its bound from the first
  step on instead of shrinking there over hundreds of iterations, so such a fit
  differs from its first step: on one model a coordinate with prior sd 1e-6
  still had sd 0.008 after 2,000 iterations.
- Fixed: every `GaussianBlockLaplace` fit failed while building its optimizer
  state, with `MethodError: no method matching get(::_BRMSVILaplaceTarget,
  ...)`, since the unit-owned field states of `field_states=:units` (BRM
  0.2.237).

## 0.2.259

- Changed: `brm_svi_fit` gives a `@plate` cell latent's entries
  (`x ~ Normal(loc[i], s)` in a cell, one draw per cell or per entry) to the
  unit whose cells read them, as it already did a cell component's locals.
  Before, every unit's footprint read every cell's latent block, so the latents
  were globals of the fit (exact, but not per unit). This needs
  ReactiveKernelsPPL 0.1.127 (ReactiveKernels snags `rkppl-dotted-pla-1629a747`
  and `dotted-cell-late-3789b8ea`) and, beside a `gmrf(...; neighbors=)` field,
  ReactiveKernels 0.1.120 (snag `derivativerule-r-0d7e245c`), so the floors rise
  to ReactiveKernels 0.1.120 and ReactiveKernelsPPL 0.1.128. On Julia 1.10 these
  need Enzyme dogfood `bcefef27` or later, without which `brm_svi_fit` can abort
  the process (`LLVM ERROR: function failed verification`, Enzyme snag
  `native-reverse-p-1a4ac06d`); the test environment pins dogfood `9b573c63`,
  whose libEnzyme `48fe7ef5` is built for Linux x86_64 only. A cell latent under a transformed law
  (`LogNormal` and other positive or bounded families) still stays global, since
  ReactiveKernels reads its constrained block whole. A cell latent whose law
  reads a value the model computes per cell is still refused by name with its
  rewrite.

## 0.2.258

- New: `brm_svi_fit(x; centering=LearnedCentering())` also centres the weights of
  a grouped HSGP whose levels are the units (`hsgp(t; by=subject)`): each level's
  standardized weights are cells located at 0 and scaled by the term's spectral
  scales, per level when a hyper-predictor scales `sd` or `length_scale` by
  level. `fit.diagnostics.centering.cells` lists them with `kind=:hsgp`. A mode
  whose scale underflows is floored in log scale, as WarmupHMC's adaptive HSGP
  centering floors it, so its frame stays finite; the floor moves coordinates,
  not the target.
- An HSGP cell's control starts from `min(start, 0.1)`; other cells keep
  `LearnedCentering(; start)`. A high mode's log scale moves steeply with the
  length scale, so from 0.5 a centred weight swings with every draw of it and
  the ELBO answers by collapsing q(length scale). On a 12-unit toy (6 units with
  40 rows, 6 with 3, against 4×1000 NUTS draws) that left the length scale 1.7
  NUTS sds off with 0.02 of NUTS's sd, 5–6 nats below the plain fit. From 0.1,
  over three seeds and against centring the `(1 | subject)` cells alone, the
  length scale's mean moves from 0.52–0.58 NUTS sds low to 0.14–0.25, the HSGP
  `sd`'s from 0.83–0.86 to 0.54–0.69, the weights' rms error from 0.16–0.17 to
  0.10–0.13 NUTS sds, and the ELBO rises by 0.2–0.4 nats. The length scale's sd
  narrows, from 0.31–0.33 of NUTS's to 0.22–0.25.
- Still uncentred, and listed in `uncentered` with the reason: levels correlated
  by `cor=` (`cor=Omega`, `multigroup`) and an HSGP's weights shared by the units,
  which are global coordinates. `brm_svi_centeredness` hands WarmupHMC random-effect
  cells only; its HSGP rows keep their current values.
- **Breaking:** every HSGP term's emitted program changes, because its spectral
  scales are now a value of the program, `<id>.spectral_scale`. Values and
  gradients are unchanged, but an existing SVI or SMC optimizer checkpoint or
  streaming state of an HSGP model is refused, as for any changed program, whether
  or not it uses centering. Finish such a run on its own version or restart it.

## 0.2.257

- Added: `brm_svi_combine(x, slices; exclude)` leaves named global coordinates out
  of the product of the slices' sites. Each starts as a coordinate no slice
  informs, at the full model's default start (the prior-median point with the
  fit's `global_scale`), exactly as if every slice had marked it uninformed, its
  joint sites included, and draws are carried to that default where it is one of
  their scales. It is for a coordinate whose meaning depends on the slice's
  domain: a spatial field's amplitude fitted on one region measures the field's
  variation inside that region, so regional slices all put it low, and the
  between-slice variance and `spread`, which compare the slices with each other,
  cannot see a bias they share. On a downstream
  all-Germany model the 16 regional slices put such an amplitude at log −7.6
  against a prior projection of −1.2, and the full fit from that start climbed
  back only to −3.9 against −2.4 and −2.1 cold, with a higher ELBO but worse
  held-out prediction at new stations. A name selects that coordinate and every
  coordinate under it (`exclude=[:natural_field]` selects `natural_field.amplitude`
  and `natural_field.z.3`); a function of a name selects where it returns `true`.
  A name of no global coordinate, or a selection of nothing, is refused.
  `receipt.globals.excluded` marks them; `informed` still counts their slices'
  sites. Without `exclude` the start is unchanged.

## 0.2.256

- Added: `brm_nlme_view`, and so `brm_nlme_model`, `brm_nlme_fit`,
  `brm_two_stage_fit`, `brm_svi_fit` and `brm_nlme_joint_map`, reads a subject
  block that holds only some of its values known. They refused it before, naming
  BRM todo `0840h34`.
  - **Known scales under a sampled correlation** (`sd(a, p) = input` next to
    `sd(b, p) ~ Exponential(...)` and `cor(:, p) ~ LKJCholesky(...)`) are one
    covariance family that holds those margins' SDs, NLMEEstimation's
    `FixedOmega(sd = [1, nothing])`. The free SDs and the correlation are estimated,
    and SVI keeps them as globals and centres the block as it does an estimated one.
    A known margin's η, in `H`, `omega_matrix` and the EBEs, is its effect over its
    known SD, so its variance there is 1. Population coefficients stay mu-referenced
    through it. `population_logprior` is the authored prior over the free coordinates
    `(log sd, m)` that the estimators search.
  - **A known correlation next to sampled scales** is one family held at the
    identity, whose standardized draws are η. The sampled scales are
    `:shared_latent`, so θ in NLMEEstimation and globals in SVI; they stay fixed when
    the model gets a `shared_point`. No population coefficient is mu-referenced
    through it, and SVI leaves its draws uncentred. SAEM moves those scales by its
    numerical M-step alone. On a 30-subject linear Gaussian model at the default
    options its estimate's log marginal likelihood ended 0.10 to 0.97 units below
    that of FOCE(I)'s estimate, which sits at the exact log posterior's maximum, over
    four seeds (0.006 to 0.43 at 1600 iterations over three), against 0.01 to 0.12
    for known scales under a sampled correlation.
  - `brm_nlme_estimates` names such a block in natural units with `known_sd` (each
    margin's known SD, `nothing` at a sampled one) and `known_cor = true`, as they
    apply. Its `sd` and `cor` go back through `brm_start`.
  - A Student-t block holding known values stays refused: `brm_nlme_model` covers no
    Student-t block.
- Fixed: on RKBRMI, a known scale (`sd(...) = value`) is a generated input of the
  program instead of a literal in its source (user principle `0ikeidi`), as a known
  correlation's factor already was. Another value is the same emitted and lowered
  program, on subject blocks and on `shared_groups` blocks. A frozen replay with
  another value is refused as another fit.

## 0.2.255

- Fixed: under `unit_curvature = :orthogonal`, a dense unit's step takes the
  positive part of its curvature estimate. On a saturating or redescending term the
  estimate is mostly noise with nearly symmetric eigenvalues until the unit's stiff
  directions are resolved: the trust region shortened the step from their size, and
  the negative part halved the precision along a new direction each visit. A unit's
  factor could become far wider than its target in a direction, and its stiff
  directions came slowly. A saturating toy whose precision off its stiff subspace is
  exactly 1 fell to 3e-4 and stayed there, with a top eigenvalue of 75 against the
  target's 1.65e8; now it stays at 1 and reaches 1.65e8. On a downstream target of 67
  stiff units of up to 17 coordinates, a unit's smallest precision eigenvalue at
  update 60 was 0.013 where the estimate read 223 along that direction on average;
  now it is 0.6, and the largest eigenvalue at update 100 is 26,670 against 3,045.
  The estimate is exact on a quadratic term and has no negative part there, so such
  a unit's step is unchanged to the last bit. A direction whose curvature really lies
  below the factor's still widens, by up to half per visit. Against Gaussian optima
  known exactly, at 17 coordinates, no visit's estimate had a negative eigenvalue on
  Student-t (3 and 5 degrees of freedom), logistic or Poisson terms, so those steps
  are unchanged; a Cauchy term, negative on 45% of visits, moved the rms sd ratio
  from 0.951 to 0.950. The step adds one eigendecomposition per visit beside its 2d
  unit gradients. A fit with dense units whose estimate goes indefinite differs from
  earlier versions from that visit on. A checkpoint written before this resumes at
  the step it ran with.
## 0.2.254

- Fixed: `brm_svi_combine` no longer turns slices that contradict each other into a
  start the full fit cannot run from. The joint product put means far outside anything
  the slices or the prior support, and both products held a contradicted coordinate as
  narrow as the narrowest slice, where few slices put it. Ridges still cross where they
  did, and slices that do not contradict each other and hold no rank part give the
  start they gave.
  - A coordinate's sites widen by the slices' between-slice variance, as in a
    random-effects meta-analysis, in the joint and the coordinate-by-coordinate product
    alike, so the coordinate sits among the slices, and it starts no wider than a cold
    fit's default 0.1. It is a Paule-Mandel
    estimate over the slices that pin the coordinate by themselves, where Cochran's Q
    says they contradict (at 0.999, allowing for sds a quarter of the posterior's, as
    SVI's can be), and `receipt.globals.heterogeneity` reports it. A
    slice pins a coordinate if it narrows it (marginal variance below 0.8 of the prior
    projection's) and the rank part does not carry it (below 0.8 of that variance), or
    if its marginal variance is below 0.01 of the prior projection's.
  - A slice's joint site holds only the coordinates it narrows, or carries along a
    ridge (below 1.2 of the prior's variance, with at least 0.8 of it in the rank part).
    Other coordinates have a marginal site where they are narrower than the prior and
    none otherwise.
  - A joint mean outside the range that supports it (from the lowest to the highest
    of 3 sds around each counted site's mean and the prior's) makes the
    coordinate-by-coordinate product stand, with `receipt.globals.joint === :outlying`
    and `receipt.globals.outlying` marking the coordinates.
  - A unit starts from its carried draws unless its own density at the combined globals
    is clearly better (by over half a nat per draw) with its slice's draws as they
    were, and `receipt.units.uncarried` lists those. Carrying keeps a unit's totals, which
    can take draws no prior allows: a block whose scale a model pins at 1e-6 would need
    a draw of 1,000 for a location change of 0.001.
- Changed: `globals.correlated` holds only the coordinates in joint sites, so
  `joint_limit` now bounds those and not every informed global, and `joint_limit=0`
  still asks for the coordinate-by-coordinate product. A site's directions wider than
  the prior are now those of the prior-relative eigenproblem, which a rescaling of the
  coordinates leaves alone, and `clamped` follows them and the marginal sites.

## 0.2.253

- Fixed: `brm_svi_fit`'s structured units (above `unit_dense_limit`) default to
  `unit_step = 0.1` under either `unit_curvature`. BRM 0.2.248 through 0.2.252 gave them
  the dense units' default of 1 under `:orthogonal`, though the entry for 0.2.248
  called them unchanged: their step is Adam's step size, not a natural-gradient step
  to take whole. A step you pass still applies to both families.
- Changed: a structured unit's rank part steps a tenth as far as its mean and log
  scales, the rate of the global factor's rows at the default steps. At the unit's
  whole step Β's rows walk past the marginal the target wants, ρ falls below them
  to make up for it, and the rows' own step, in units of exp(ρ), falls with it, so
  they cannot come back. A rank-8 factor then ended below the diagonal it contains.
- Measured on one station's unit of 295-304 coordinates under a known population
  law, a whole series under a Julia leaf, three stations, ELBO of the returned factor
  over 1,000 draws. Before, rank 8 stopped with `BRMSVINonfiniteError` at iterations
  569, 802 and 2,128 on draws 571, 599 and 2,683 prior sds out, and mean-field
  converged. At `unit_step = 0.1` alone rank 8 converged at 343, -204 and 425 with
  marginal sds of 8, 31 and 4 under an N(0, 1) prior, against mean-field's 481, 455
  and 470. With both changes rank 8 reads 486, 466 and 476 with every sd near 1. On
  exact Gaussian units with a low-rank covariance the rank part at this rate beat
  the best diagonal in all 7 settings measured (500 to 8,000 visits per unit), and
  at the whole step lost to it in 6 of them.
- Changed: a fit of a model with a structured unit differs from its first visit of
  such a unit, its rank part from then on in every version, its mean and scales
  against 0.2.248 through 0.2.252. Mean-field fits read higher ELBOs too (one station's
  trimmed window 62-68 against 20-34). Dense units and checkpoints are unchanged: a
  checkpoint written before this version resumes at the steps it ran with.
- Added: `BRMSVINonfiniteError`'s `terms` carry the evaluated points. Each term has
  `points`, packed as a fit's `draws` (`plus` and `minus` for a unit, `draw` for the
  global term), so `LogDensityProblems.logdensity_and_gradient(problem, term.points.minus)`
  replays the evaluation in the model, and `largest`, its largest coordinate as
  `(; coordinate, value)`, which the message prints. Under `centering=LearnedCentering()`
  the points are the packed coordinates, not the factor's learned ones.

## 0.2.252

- Fixed: `brm_nlme_view`, and so `brm_nlme_model`, `brm_nlme_fit`,
  `brm_two_stage_fit`, `brm_svi_fit` and `brm_nlme_joint_map`, reads a
  random-effect block declared inside a function-style component call
  (`kin ~ kinetics(subject)` with `(1 | pk | subject)` in its body) as the same
  block at model scope, over the column the call passes for the grouping
  input. That column is one of the model's groupings: name it as
  `subject_group`, in `nested_groups` or in `shared_groups` like any other.
  The block's `|ID|` and margins carry the call's path (`kin.pk`, predictor
  `kin.CL`), as its coordinates already did (`kin.b_pk_subject.z`); nested
  calls compose their paths, and an input named otherwise than the model's
  column is followed to it. Every coordinate of a component call was a
  `:shared_latent` before, so such a grouping was no grouping of the model
  (naming it in `shared_groups` was refused: "no random-effect block ...
  groups by") and a model scoping its subject effects in a component had no
  subjects. The
  call's other sampled locals, its population coefficients included, stay
  `:shared_latent`; so does a block whose grouping input is passed an
  expression, or whose call reads other levels of the column than the model.
  Prior-median starts read the blocks' scale laws with the call's own data.
  **Breaking:** a component grouping other than the subject grouping must now
  be named in `nested_groups` or `shared_groups`; `shared_groups = (:g,)`
  restores the former, all-shared reading of its block.
- Fixed: `brm_coordinate_transport` and `brm_start(...; component_inits)` with a
  formula key read a random-effect block declared inside a component again.
  Both died with `type NamedTuple has no field fitted`.

## 0.2.251

- Changed: an `RKBRMI` keeps the `BRMNLMEModel` that `brm_svi_fit`,
  `brm_svi_resume` and their slice and Laplace forms prepared from it, the last
  one. A later call on the same backend with the same `ad_backend`,
  `shared_point`, groupings and `unit_partition` takes that model, and with it
  the target and worker samplers it holds, as a call on `diagnostics.model`
  does: `diagnostics.target.reused` is `true` and nothing is prepared
  (`laplace=GaussianBlockLaplace()` reuses the model and still prepares its
  target on every call). Before,
  each call on an `RKBRMI` prepared the model and its target again: on a
  downstream 33-unit target a repeated 20-update call took 58 s, and takes
  0.18 s now.
  Results are unchanged: a reused model's run equals a fresh model's to the
  last bit. Other options prepare another model, which the backend then keeps
  instead. A copy or a serialized backend keeps none. A `BRMI` is still
  lowered, and so prepared, on every call.
- Changed: an `RKBRMI` builds its authored density-factor catalogue (RKPPL
  `density_factors`) once, on first use, for every reader: `brm_nlme_view`'s
  scan of shared factors that read a unit and each minibatch SVI target's
  ownership. Each built it again before, planning the whole program each time
  (about 5 s warm on a 33-unit model).
- Changed: `brm_nlme_model` prepares the whole-model sampler that retains the
  pointwise densities, and each subject-cell group's cell query, the first time
  something reads them, instead of while preparing the model. The lockstep
  gradients (`brm_nlme_loglikelihoods_and_gradients`) and the per-unit Laplace
  read the sampler; a nested model's η sparsity and a refused partition's
  diagnosis read the cell queries. A unit's values and gradients, minibatch
  SVI's included, come from the observation partition, so a fit that reads
  neither prepares neither. On a downstream 33-unit, 890-coordinate model the
  two steps took 75 s and 84 s of a 413 s cold preparation, but most of that
  was compiling planner code the partition steps then compile instead: the
  cold `brm_nlme_model` fell from 471 s to 440 s, a warm rebuild by about 10 s
  of 23 s, and its allocation from 16.1 GB to 12.5 GB. The progress tree no
  longer has a `Cell queries` counter. Values, gradients and refusals are unchanged; an
  `ad_backend` the sampler cannot use is refused when the sampler is first
  read.

## 0.2.250

- New: a subject block whose every scale and whose correlation are known
  (`sd(...) = value` on every margin, and `cor(:, ID) = R` or one margin) has
  an NLME reading. `brm_nlme_view` reads it as one covariance family held at
  the identity (NLMEEstimation's `FixedOmega`): its standardized draws are η
  and the model maps them to the effects with the known `diag(sd) L`. So
  `brm_svi_fit` and NLMEEstimation's estimators fit a unit under a known
  population law (known means through `offset(...)`), and
  `brm_nlme_estimates` names the block with `known = true` and its known
  `covariance`, `sd` and `cor`. Before, the view refused every known-value
  block. A block that mixes known and sampled values (or a Student-t block
  with known values) is still refused, now naming what is sampled (todo
  `0840h34`).
- Tested: a unit's whole series under one consumer-written law, a filter's
  log likelihood bound as a leaf of a whole-event observation provider, is
  one observation of its unit under `brm_nlme_view` and `brm_svi_fit`
  (`test/nlme_svi_series_law.jl`).

## 0.2.249

- Fixed: `brm_svi_fit(...; centering=LearnedCentering())` centres the levels of a
  random-effect block over a `shared_groups` grouping whose draws one unit owns,
  as it does a unit's own block, and lists the others in
  `fit.diagnostics.centering.uncentered` with the reason. Such a block was in
  neither `cells` nor `uncentered` before. A level's cells are located at the
  population coefficients its margins absorb (`(1 | device)` takes the
  intercept unless a units' block already does), at 0 without one. A level two
  units read is global (`"its draws are not one unit's"`), and Student-t,
  level-correlated (`gr(g; cor=...)`) and known-scale shared blocks are listed
  with their own reasons. A streaming window maps an absent carried unit's
  centred level through that unit's controls. A centred fit of a model with such
  a block differs from its first step on; models without one are unchanged.

## 0.2.248

- Changed: `brm_svi_fit`'s dense units (at most `unit_dense_limit` coordinates)
  estimate their whole curvature on every visit. A visit used to evaluate the
  unit at one antithetic pair of draws, whose Stein estimate is a rank-one
  product, and move the precision a tenth of the way (`unit_step = 0.1`) along
  that one direction; a unit of tens of coordinates then stopped unsettled after
  the visits a minibatch run gives it, and the hyperparameters followed its
  factor. Now a visit evaluates d mutually orthogonal antithetic pairs (2d unit
  gradients for d coordinates; a randomly rotated spherical-radial cubature
  rule), whose Stein estimate is the unit's expected curvature, exact when its
  term is quadratic in its coordinates, and takes the whole natural-gradient
  step (`unit_step` now defaults to 1), inside the same trust regions.
  Structured units (above `unit_dense_limit`) are unchanged.
- Measured on an OU chain cut into window units, with exact oracles. 128 units
  of 66 coordinates (about 500 visits each): the length scale ℓ came out 48.0
  (states as latents) and 65.6 (states from innovations), against 1.4 and 11.4
  before and about 61 at the family's optimum. 2,048 units of 64-65 coordinates
  (about 72 visits each): 18.2 and 20.5 against 0.6 and 18.1 before, 802 and 227
  nats below the family's optimum against 24,756 and 1,440; the rest of that gap
  is a ridge between the hyperparameters and the windows' states, which a unit's
  step does not cross. A pure test with 32 units of 48 coordinates whose prior
  scale is the one global: log σ 0.0345 against the optimum 0.0334, the units'
  factors 0.002 nats from their optimum in all, where the single pair ended at
  0.507 and 100.6 nats.
- Added: `unit_curvature`, `:orthogonal` (default) or `:pair`. `unit_curvature =
  :pair` with `unit_step = 0.1` is the earlier single-pair step exactly, and `unit_step`'s
  default follows `unit_curvature`.
- Changed: a dense unit's visit costs 2d unit gradient evaluations instead of 2,
  and `diagnostics.unit_gradient_calls` counts them. On the toys above a fit took
  4 to 13 times as long. A fit on a fixed seed differs from the single pair's
  from its first dense unit visit. A checkpoint written before this version
  still resumes, with the single pair: it records no `unit_curvature`.
- Unchanged: a sparse global's reader sites keep their precision step 0.1 under
  `:orthogonal` (their curvature still comes from the one global draw; the unit
  step 1 put a window toy's boundaries 88 optimal sds off). With
  `centering=LearnedCentering()`, each of a dense unit's 2d draws is the centered
  term and the controls' gradient and the location and scale adjoints are averaged
  over them.

## 0.2.247

- Fixed: a `LowRankGlobal(r)` fit's rank part steps no faster in settling and
  polishing than in exploration. Both phases step at `polish_lr` (by default five
  times `lr_global`), settling at that size for up to `settle_windows` windows,
  and Β's gradient is minibatch noise in every phase, so its rows random-walked
  again: on a model with 1,094 globals 4 of 10 low-rank fits evaluated non-finite
  draws while settling (three within its first five windows) and a fifth while
  polishing, and with `settle_windows=0` one did in polishing. Β's rows now step `min(1, lr_global / polish_lr)` times as far as μ
  in units of their coordinates' scales. μ, ρ and `MeanFieldGlobal` fits are
  unchanged; a `LowRankGlobal` fit on a fixed seed differs from its first
  settling step on.

## 0.2.246

- New: learned partial centering in minibatch SVI,
  `brm_svi_fit(x; centering=LearnedCentering())` (Gorinova, Moore and Hoffman
  2020's VIP). Each eligible cell gets a control `c ∈ (0, 1)`, optimized with
  the variational factors by the ELBO: `c = 0` is the non-centred coordinate,
  `c = 1` the centred one. Cells are the standardized draws of estimated
  random-effect blocks a unit owns (located at the unit's mu-referenced
  population coefficients; a correlated block is centred margin by margin on
  its conditional mean) and authored Gaussian vector elements a unit owns
  (`z[1:n] .~ Normal(m, tau)`, located at the law's mean). The map is
  ReparametrizableDistributions' `reparam`; scales, correlation factors and
  law arguments stay RK graph values, read once and pulled back once per
  iteration. Each unit's controls take an Adam step (`LearnedCentering(;
  start=0.5, step=0.05)`) whenever the unit is in the batch, while SVI
  explores, and stay fixed while it settles and polishes. Draws stay packed RK points. `fit.diagnostics.centering` reports
  every cell's `c` and what stays uncentred, with the reason: Student-t,
  fixed-covariance and field families (HSGP weights, `cdar`, `car`,
  completions) and shared field weights. Omitting `centering` keeps the
  existing fit.
- New: `brm_svi_centeredness(fit, adaptive_centering_controls(adaptive, sb))`
  returns a centered fit's controls as `adaptive_centering_problem`'s
  `centeredness` vector, a start for WarmupHMC's own adaptation.
- A centered fit's `brm_svi_checkpoint` stores each unit's controls, and a
  streaming update inherits the centering (pass no `centering`). A carried
  unit's prior is its factor through the old controls' map, so relearned
  controls do not reinterpret old factors; `brm_svi_resume` continues a
  centered optimizer checkpoint.
- `brm_svi_combine`, and a factor-level `start=`, refuse a centered fit or
  checkpoint: its unit factors are over the learned coordinates, whose map to
  the packed draws moves with the globals, so they are no site of those draws.
  Fit slices to be combined without centering.
- Compatibility: depends on ReparametrizableDistributions 0.3 (git source).
- Learned centering and reader sites (0.2.240) compose: a sparse global's
  site stands for its reader's whole centered term, so the reader's gradient
  there includes the chain through its cells' locations and scales (the sd of a
  `gr(g, by=b)` stratum few units belong to, say). That chain term reaches every
  other global through the batch's one pullback, as before.

## 0.2.245

- Fixed: a `LowRankGlobal(r)` fit's rank part no longer random-walks during
  exploration. Its rows took constant Adam steps of `lr_global` in absolute
  units, the same for every coordinate, while their gradient is mostly
  minibatch noise, so over a long exploration (a large `min_windows`) they grew
  to several times their coordinates' own sds: the factor came out wider than
  the posterior, its trimmed ELBO fell, and on a model whose log-scale
  hyperparameters overflow a few sds out, typical draws reached a non-finite
  density and the fit stopped with `BRMSVINonfiniteError`. Each Β row now steps
  in units of its coordinate's scale `exp(ρ_k)` in exploration too, as it
  already did in polishing. A ridge a slice's data leave to the prior therefore
  grows over more iterations: fit `LowRankGlobal` slices for `brm_svi_combine`
  with a longer exploration (a larger `min_windows`) than the default 40 windows.
- Fixed: a `LowRankGlobal(r)` fit no longer breaks down when its
  scale-relative steps start (settling, then polishing). They moved μ in units of
  a square root of the whole global covariance, and the restarted Adam's first
  steps, each about its step size in every whitened coordinate, added up along
  the rank part's directions. On a model with 1,094 globals the trimmed ELBO fell
  by two thirds within a few hundred iterations of the switch (measured on 0.2.241's
  schedule, where polishing restarted Adam), and draws went non-finite. μ now moves
  in units of its diagonal scale `exp(ρ_k)` when settling or polishing a low-rank
  factor.
- Unchanged: `MeanFieldGlobal` fits, to the last bit, and μ and ρ in a
  `LowRankGlobal` exploration. A `LowRankGlobal` fit on a fixed seed differs from
  its first exploration step on. A low-rank optimizer checkpoint written by an
  earlier version resumes and continues under the new steps.

## 0.2.244

- Added: the NLME paths take a model whose `@plate` cell declares a latent
  (`x ~ Normal(loc[i], s)`, one draw per cell or per entry) or calls a
  function-style component, whose sampled locals are per cell. `brm_nlme_view`
  reads those coordinates as `:shared_latent`, the reading a top-level vector's
  entries get (`x[1:n] .~ Law`, read at the cell as `x[ids[i]]`): their law stays
  in the population prior, they enter θ (or are fixed by `shared_point`), and
  each unit's conditional likelihood reads its own cells' latents. Before,
  `brm_nlme_view` refused with "coordinate record kind `cell_latent` has no NLME
  role". `brm_svi_fit` gives a cell component's locals, with their prior
  factors, to the unit whose cells read them. A dotted cell latent stays a global
  of the fit for now: ReactiveKernels reports each unit's footprint as reading
  every cell's latent block (ReactiveKernels snag `rkppl-dotted-pla-1629a747`); the
  split is exact either way, and the same model with a top-level vector read as
  `x[ids[i]]` is owned per unit already. A cell latent whose law reads a value the
  model computes per cell (`x ~ Normal(m[i] .+ loc[i], s)`) is refused by name,
  since that law's reads cannot be localized yet; the message names the same
  model written without the read (`d ~ Normal(loc[i], s)`, then `x = m[i] .+ d`)
  (snag `brm-nlme-view-re-ed98959b`).

## 0.2.243

- Fixed: a model reading `hsgp(t; cov=:periodic)` in a plate cell stopped with
  `ArgumentError: Tuple contains 2 elements` when NLMEEstimation's
  `check_protocol` prepared its sparse Laplace, and `prepare_cell_factors` raised
  the same error. The repair is in ReactiveKernels 0.1.96. ReactiveKernelsPPL
  0.1.106 alone, the first with that repair, raises a `BoundsError` in
  `_refresh_cell_shared!` on the second call of a partitioned cell whose shared
  prefix reads only some shared coordinates, which NLMEEstimation's
  `check_protocol` reaches with integrated families; 0.1.107 repairs it. 0.2.239's
  floors (ReactiveKernels 0.1.104, ReactiveKernelsPPL 0.1.114) carry both, and
  `test/runtime_numeric_settings.jl` now checks that model's cell factors against
  its whole likelihood in the test environment.
- **Breaking**, from 0.2.239's ReactiveKernels 0.1.104 floor and in any
  environment on ReactiveKernels 0.1.96 or later: a compact cell's Laplace
  Hessian-vector product (Forward over Reverse) differentiates a matrix product
  that reaches BLAS `gemm!`. On an Enzyme before dogfood `0cdbe188` (libEnzyme
  `3a825a54`) it raises `EnzymeRuntimeException` ("The original primal code hits
  this error condition"), which stops `check_protocol` on a cell that sorts its
  data and on a censored ragged join beside an in-cell observation. Use Enzyme
  dogfood `0cdbe188` or later, as BRM's test environment now does (0.2.239 pinned
  `cecb571a`). That libEnzyme build is for Linux x86_64 only.
- Changed: 0.2.239's floors also guarantee the reuse 0.2.227 left to the
  environment. One lowered program serves every size and support bound
  (ReactiveKernelsPPL 0.1.108), and one gradient query type every value of a
  bound number (0.1.106), so an RK fit no longer recompiles when only such a value
  changes. The `hsgp` docstring and the support-bound comment in
  `src/rk_backend.jl` now say so.

## 0.2.242

- Added: `brm_svi_fit` settles before it polishes. Exploration's stop test finds
  the ELBO flat at exploration's own step, and that step moves a global mean by
  `lr_global` in the coordinate's units whatever its posterior sd, so a tight
  global (sd 7e-4 on a synthetic model) jitters by tens of sds and the ELBO sits on
  that noise floor. Polishing's first windows then climbed from it, and the
  returned Polyak average included the climb. Settling runs the scale-relative step
  `polish_lr` at a constant size, without averaging, until the same trimmed-ELBO
  test passes on its own windows, for at most `settle_windows` windows (new keyword,
  default 100). Polishing then continues that step and its Adam moments. On an
  exactly Gaussian model with 32 tight globals the returned factor came 62 nats
  from the family's optimum instead of 111, at 16% more iterations; with 8, 56
  instead of 75. On 400-unit synthetic models (3 seeds each) the returned
  factor's ELBO rose by 4.4 to 5.6 nats (Gaussian random effects), 0.3 to 1.2
  (Poisson) and 1.4 to 2.3 (a weakly read log-scale field), at 18% more
  iterations. `settle_windows=0` restores the earlier schedule exactly.
- Added: `diagnostics.stages` (and in snapshots): the iterations spent exploring,
  settling and polishing, and `settled`, whether settling ended on its test rather
  than its cap. `converged` with `settled = false` means polishing averaged
  iterates that were still rising. A snapshot's `phase` can read `:settling`.
- Changed: a fit on a fixed seed differs from 0.2.241's from the window at which
  exploration stops. A checkpoint of 0.2.240 or 0.2.241 still resumes, with its
  own schedule (no settling): it records no `settle_windows`.

## 0.2.241

- Changed: `brm_svi_combine` multiplies the slices' global sites jointly. A
  slice's site is the inverse of its global factor's covariance over the
  coordinates its data reaches, `diag(s²) + ΒΒᵀ`, less the prior's projection, so
  a `LowRankGlobal` slice's rank part enters as correlation, where it used to
  enter only through the marginal variances. A ridge in a slice (a direction its
  data leaves to the prior, such as a level two coefficients share) keeps a small
  precision along it, and the product lands where the slices' ridges cross. A
  site's negative part is dropped by eigen-direction, the joint form of the
  dropped coordinate site. `MeanFieldGlobal` slices hold no correlation and give
  the same start as before. Above the new `joint_limit` (default 4096) informed
  globals the product stays coordinate by coordinate.
- Added: a `BRMSVIStart` keeps the product's precision where it is correlated
  (`globals.correlated`: `positions` into `globals.keys` and a dense
  `precision`), and `globals.σ` is its mean-field part `1/√P_kk`. A
  `LowRankGlobal(r)` fit from it starts its rank part on the `r` directions in
  which that precision is widest relative to `σ`, where it used to start at zero.
  A shared level's carried draws keep their level's product precision too; their
  `σ` is now `1/√P_kk` as well, which is unchanged for one-margin blocks. A start
  combined by an earlier BRM still starts a fit, with a zero rank part.
- Added: `receipt.globals.joint` (`:joint`, `:diagonal` when no slice has a rank
  part, `:limit`, `:indefinite` when the joint product was not positive definite
  and the coordinate-by-coordinate one was used) and `receipt.slice_rank`;
  `clamped` counts dropped site directions, each at the coordinate it weighs most.

## 0.2.240

- Fixed: `brm_svi_fit` left globals that few units read far from the family's
  optimum: a time window's boundary states, a read-pair field's states, a
  separator. Such a coordinate has a likelihood gradient only when one of its
  readers is in the batch, then N/B times the reader's own, and Adam gave it a
  noise-driven walk; restarting Adam for polishing widened its sd and pulled its
  mean towards the prior until a reader came round. On window units of OU chains
  whose boundary states two units read (1,024 units, batch 8) the fit ended
  229,317 nats below the family's optimum, the boundaries' sds 4.1 times the
  optimal (median; up to 39) and their means 15 optimal sds off (rms). Each
  reader of such a coordinate now keeps a Gaussian site for it (its curvature and
  pull, refreshed when the reader is visited, its precision bounded per visit as a
  unit's own step is), and the coordinate steps on its prior plus the sum of its readers'
  sites. On that toy the fit ends 941 nats below the optimum, 718 of them the
  units' own widths; the boundaries' sds are 1.01 times the optimal (5-95%:
  0.84-1.24) and their means 1.2 optimal sds off (rms), 0.53 after a later stop
  (`min_windows=120`). On the snag's own case (2,048 window units with learned OU
  and field hyperparameters and a read-pair `gmrf` field whose states 16 units
  read; batch 8) the fit ends 17,645 nats below the family's best factor at its
  own hyperparameters, against 268,852: boundary sds 1.06 times the optimal
  (6.27 before), boundary means 1.14 optimal sds off (11.3), field states 0.98
  and 1.94 (1.47 and 4.26). Most of what remains is the units' own widths. The
  fitted OU length is 17.7 against 13.6 before (family optimum 40.9), but its
  hyperparameters cost 1,595 nats against the optimum's, 856 before. A later
  stop (`min_windows=200`) lowered that fit's ELBO by 88,477 nats; it now costs
  769, from the units' widths alone, while its states and hyperparameters improve.
- A global is stepped this way when its readers are drawn less than once per
  batch on average (`batch_size` times the sum of its readers' sampling
  probabilities below one). Population coefficients and hyperparameters that
  every unit reads keep the minibatch estimate. The objective, the ELBO trace,
  the units' steps and `laplace=GaussianBlockLaplace()` are unchanged.
- Added: `diagnostics.sparse_globals`, the packed positions of the globals
  stepped on reader sites, their reader counts and expected reader draws per
  batch.
- **Breaking:** an optimizer checkpoint (`BRMSVIOptimizerState`) written by an
  earlier version does not load, since the run's fields changed; finish such a
  run on its own version or restart it. A fit with sparse globals on a fixed
  seed differs from an earlier version's from its first iteration.

## 0.2.239

- Added: `brm_svi_fit(...; cell_units)` for connected units. Likelihood cells that
  read no subject's effect used to land in the first unit, with every ordinary
  coordinate only they read, so that unit was evaluated on almost every update
  whatever the batch size. `:components`, the new default under
  `unit_partition=:connected`, gives them inference units of their own, appended
  after the subjects' units: cells reading a common ordinary coordinate no
  subject's cell reads share a unit, and cells with no such coordinate form about
  √m units of √m cells. A coordinate that joins nearly all of them joins them into
  one unit until it is promoted. Scientific roles and the density are unchanged.
  A prepared model's retained SVI target (0.2.226) is also keyed by `cell_units`.
- Changed: under `:components`, unit `work` also counts the rows of a vector-valued
  cell, so `unit_sampling=:work` visits data-rich units more. It is a sampling
  weight, not a time estimate.
- **Breaking:** a fresh connected SVI fit has a different layout, factorization and
  sampling law, so its results differ. `cell_units=:first_unit` restores the earlier
  layout and work. Checkpoints keep the layout they were made with, and earlier
  checkpoints continue on `:first_unit` without being told.
- Changed: the ReactiveKernels and ReactiveKernelsPPL floors rise to 0.1.104 and
  0.1.114. From those versions a response that reads a `@plate`-computed vector
  whole, such as `y ~ Normal(mu, sigma)` with `mu[i]` set in a `@plate`, splits
  into cell units as its indexed form does. Earlier versions prepared its partition
  without the unit's point and refused it under `:components` (ReactiveKernels snag
  `whole-vector-res-64373f39`).
- Measured on a synthetic model, in `research/svi_cell_units/`: 2.5-2.8× the gradient
  variance per update, far less time per update, and a higher ELBO after 20,000
  updates. Its sensors are nearly independent given the globals, so this does not
  show the cost of dropping a real correlation between them.

## 0.2.238

- `brm_svi_fit` polishing averages a dense unit factor's covariance instead
  of its precision. A visit changes a dense unit's precision by up to 2.5-fold
  along one drawn direction, so the mean of those precisions lies far above a
  typical iterate, and the returned factor was narrow, the more so the more
  polishing visits a unit had. On exact Gaussian units under the default
  schedule, with the unit in every step, its sds were 0.86, 0.76 and 0.76 times
  the truth at 13, 40 and 66 coordinates. They are now 0.99 to 1.02, as the raw
  iterate's are; at 66 coordinates the width part of the gap to the optimal
  factor fell from 5.5 to 0.9 nats per unit. A unit with a few hundred visits
  in all has not yet settled from its start and changes little. Units above
  `unit_dense_limit` (diagonal plus low rank) are unchanged. A seeded fit
  explores bit-identically; its `q` and draws differ from polishing on.
- Optimizer checkpoints (`BRMSVIOptimizerState`) are format 2. A checkpoint
  from 0.2.237 or earlier still resumes; one taken while polishing keeps, for
  the iterates it had averaged, their precision average.

## 0.2.237

- `brm_svi_fit(...; field_states=:units)` holds a read-pair field's states
  (`gmrf(...; neighbors=m)`) in units' own Gaussian factors. A state read by one
  unit joins that unit's block, next to its effects; one read by several units
  stays global, and a read's channels stay together. The field's joint prior is
  replaced by one conditional per state, owned by the state's owner, so the
  objective is unchanged and a batch of units estimates it without bias. A step
  costs what its units read: 0.034 to 0.046 s per step from 256 to 16,384
  states on a synthetic station field, where `:global` (the default, unchanged)
  rose to 0.60 s. With ReactiveKernelsPPL 0.1.116 or later, the prepared target
  holds 22.7 KB per unit on that toy beyond the model's own (15.5 KB under
  `:global`), counting each heap object once; 9.6 KB of it is BRM's own
  records, 6.5 KB of those the field's conditionals. Earlier RKPPL copied the
  model's graph into every unit's prior query, about 0.8 MB per unit.
  `:units` is refused for streaming windows, `multiresolution=` fields, and
  fields whose lengths or correlation factor are not global coordinates.
  Checkpoints carry `field_states`; a resume keeps it. A model's held SVI target
  is reused only for the same `field_states`.
- A unit's SVI evaluation writes and reads only its footprint at the plan's
  point and keeps its global gradient as a compact list over the globals it
  touched. Two globals-long buffers per unit per step, and the write and
  restore over every global, are gone, so a step no longer grows with the
  number of globals. Results are unchanged: seeded fits are bit-identical to
  0.2.217's.

## 0.2.236

- Added: a factor-level SVI start from fits of the same declaration on slices of
  the data. `brm_svi_combine(x, slices)` returns a `BRMSVIStart` for the full
  model `x`, and `brm_svi_fit(x; start)` takes it, or the slices' fits or
  `BRMSVIState`s directly. Global coordinates combine as a product of Gaussian
  sites with the prior counted once (`P = P₀ + Σ_s (P_s − P₀)`, one sweep of
  expectation propagation on partitioned data), where `(m₀, P₀)` is the
  diagonal Gaussian projection of the global prior. Only slices whose data
  reaches a coordinate contribute; a negative site precision is dropped and
  counted. Random-effect draws are standardized, so each slice's factor over a
  level's draws is carried from the slice's scales, correlation factor and
  absorbed population coefficients (mu-referenced into the units' block, or
  repeated by a shared grouping's block) to the combined ones by the map that
  keeps the level's effects and totals (`z_s = A_s⁻¹(A_c z_c + δ)`): a unit
  takes its slice's mean and precision carried as a site, with its `N(0, I)`
  prior applied once, so a data-rich unit keeps its totals, and carries the
  shared levels only it reads with it; a global shared level's sites are
  carried before they multiply. A slice unit's diagonal-plus-low-rank factor
  enters through its precision; a full-model unit above `unit_dense_limit`
  starts from the start's marginal sds with its rank part at zero. Connected
  units (`unit_partition=:connected`) are refused. Coordinates match by semantic
  identity: a random-effect draw of the units, a nested or a shared grouping by
  block, margin and level label, any other coordinate by its packed name. A
  slice's preprocessing must equal the full model's except those groupings'
  level tables. `receipt` reports per global coordinate how many slices
  informed it, how many sites were dropped, whether they were carried and the
  slices' standardized spread, and per unit which were carried;
  `diagnostics.start` carries it with the counts applied. The start is not a
  prior; Adam's moments and the global rank part start fresh. `GaussianBlockLaplace`
  refuses a factor-level start. Snag `partitioned-svi-9ced532c`.
- Fixed: on a frozen replay (`RKBRMI(brmi, state)`, `reprocess`, a streaming
  window) whose rows lack some levels of a grouping it does not resample, the
  rows of that grouping's random-effect draws were read from the replayed
  column while the layout keeps the training's level table. `brm_start` then
  wrote a level's effect into another level's draw (`effects=["k3" => v]` into
  the training's `k2`), and coordinate transport, `brm_nlme_fit`'s level names
  and the sparse Laplace level count read the same wrong table. They now read
  the training's table; a fresh binding, or a block that resamples any of its
  columns, is unchanged.
- Changed: `brm_svi_checkpoint` states record, inside `q`, each global's
  semantic key (`keys`) and whether the binding's data reached it (`informed`),
  and each unit's `semantic` keys. The struct and the streaming carry are
  unchanged; a state from an earlier version still carries, but
  `brm_svi_combine` refuses it.

## 0.2.235

- Faster: the whole-model embedded Laplace (`BRMLaplaceProblem`, from
  `brm_laplace_problem`) on connected units (`unit_partition = :connected`) no
  longer costs one η Hessian-vector product and one third-order contraction per
  coordinate of its largest unit. A connected unit joins every subject a
  likelihood cell couples, so where a few effects are read with many subjects
  (one site effect read with each path through the site) the largest unit grew
  with the data, and with it the cost of every evaluation, contrary to "units do
  not change the ratio" in brm-use's Laplace guide. The units' Hessian blocks now
  come from one product per color of a star coloring of the cells' structural
  supports (SparseMatrixColorings.jl, a new dependency), and the gradient's
  third-order sum from two contractions per color; the position coloring stays
  where it needs fewer passes, as for strict subject units. Values and gradients
  are unchanged up to rounding. The first assembly checks the pattern against
  one more product; curvature outside it warns and falls back to positions.

## 0.2.234

- Fixed: `brm_svi_resume` of a `@brm` model read the grouping options before it
  compared the model with the checkpoint. Since 0.2.229 the `@brm` entry of the
  NLME fits chooses which `mi(...)` completions to lower non-centered from the
  groupings, and it built the subject view to choose even for a model without
  a centred completion. So resuming a different model with a wrong grouping
  option failed on the grouping (`brm_nlme_view: subject_group ... is not ...`)
  instead of naming the difference, contrary to resume's contract of comparing
  the model right after lowering. An SVI checkpoint now records which
  completions its model lowered non-centered (`identity.completions`, the
  mode `RKBRMI(brmi; completions)` takes), and resume lowers a `@brm` model
  that way, as `reprocess` keeps a backend's parametrization, so the comparison
  reads no grouping option; preparation then checks the groupings. A model
  without a centred completion is lowered without reading the groupings in
  every fit. A checkpoint written before this records no parametrization and
  is lowered from the grouping options as before. Snag
  `resume-identity-90a2f094`.

## 0.2.233

- Changed: a monotonic term's level count is an input of the program on both
  backends (user principle `0ikeidi`). `mo(x)` and `mo1(x)` wrote their fitted
  levels and the increment simplex's Dirichlet concentration into the program
  (`brm_prepared_indices(x, [1, 2, 3])`, `Dirichlet([1.0, 1.0])`,
  `simplex[2]`), so a column with another number of levels was another program.
  `RKBRMI` now reads them from generated inputs, as a factor's levels are; `SBBRMI`
  reads the concentration as Stan data named after the term (`mo_x_alpha`) and sizes
  the simplex by it. Densities are unchanged.
- Changed: on `SBBRMI`, an ordinal response's threshold count is Stan data,
  `<response>_thresholds_length` (`<response>_cutpoints_length` for
  `OrderedLogistic`), not a literal `ordered[K-1]`.
- Unchanged: `RKBRMI` still writes an ordinal response's threshold count into the
  program. RKPPL's ordinal lowering does not yet take a bound name for that size
  (ReactiveKernels snag `rkppl-threshold-932a2e27`).
- A fit or checkpoint of a model whose program text changes here is refused by a
  frozen replay and needs a fresh fit.

## 0.2.232

- Fixed: on `SBBRMI`, `brm_descriptor` refused a predictor that repeats one
  structured term (`a ~ 0 + mo(g) + mo(g)`, `mu ~ 1 + hsgp(t) + hsgp(t)`) or
  carries the same term both as a summand and inside a random effect
  (`a ~ 0 + mo(g) + (mo(g) | subject)`), with "term `mo_g` on logical predictor
  `a` has 2 logical output owners". Structured carriers (`mo`, `mo1`, `s`,
  `gp`, `hsgp`, `gmrf`) record their predictor and term (since 0.2.103), and
  those two fields did not tell such carriers apart. Each carrier now also records
  whether it is the predictor's own summand or a column inside a random-effect
  block, and which repeat of the term it is, so every formula occurrence owns
  exactly its own carrier. The label of a repeated term still names no single
  carrier (`brm_term_coordinates(d, :a, names; term=:mo_g, ...)` refuses with
  "occurs 2 times"), and beside a random effect `term=:mo_g` names the
  population term's simplex. Emitted programs are unchanged. Snag
  `brm-descriptor-r-2331ddd1`.

## 0.2.231

- Fixed: partition declarations for wholly unit-owned compressed transforms
  use the constrained first-axis label count. A local 2×2 Cholesky factor
  with one packed coordinate no longer fails the BRM ownership adapter.
- Compatibility: require ReactiveKernels 0.1.94 / ReactiveKernelsPPL 0.1.105.
  A tuple plate's statements run only at rows that read their entries, so
  automatic connected units read no other unit's coordinates. Selected-unit
  gradients and shared-row storage stay compact: warm unit-call allocations
  no longer grow with unrelated units in the fixed-footprint scaling checks.
  From ReactiveKernels 0.1.92, native Reverse on a unit problem can raise
  `EnzymeRuntimeActivityError` on Enzyme dogfood before `cecb571a` (libEnzyme
  `7f23cb72`); the test bootstrap pins that commit. Runtime activity is not needed.
- Explicitly connected SVI defaults to bounded automatic separator selection
  and work-weighted unit batches. `separator=:none`, `global_coordinates`,
  `max_unit_coordinates`, `max_unit_work` and `max_promoted_coordinates`
  control promotion. The final partition is rebuilt from structural supports;
  scientific subject identity stays intact. Diagnostics report actual unit
  ownership, promotion reasons and unmet budgets. All authored density factors
  remain exact; the global/local split changes the variational approximation.
- Streaming format 3 retains final inference-unit membership, separator controls
  and promoted global identities alongside dense or structured local factors.
  Later windows retain the saved global set without spending another automatic
  promotion allowance; an unmet structural budget is reported as `:carried`.
  Changed retained membership or global scientific identity is refused.
- `brm_svi_fit` accepts `unit_sampling=:work` for positive work-weighted
  sampling with replacement and inverse-probability objective/global-gradient
  weights. Repeated draws share one local update. Diagnostics distinguish
  draws, visits, selection probabilities and actual gradient calls;
  `:uniform` retains distinct-unit batches and remains the subject-mode default.
- **Breaking:** local SVI factors larger than 64 coordinates now use a
  diagonal-plus-low-rank covariance instead of dense precision matrices.
  `unit_dense_limit` (0:256) and `unit_rank` (0:32, default 8) control the
  approximation. Small dense units retain their natural-gradient updates;
  larger units use posterior-scaled path-gradient Adam updates. For those
  units, diagnostic `q.Λ` and `q.U` are matrix operators and `q.U` is no
  longer triangular: use multiplication rather than triangular indexing or
  solves. Materializing an operator still requires a dense matrix.
- Format-3 SVI checkpoints combine connected membership with structured local factors without optimizer
  moments. Resume preserves their distribution and family under coordinate
  reordering, accepts format-1 checkpoints, and retains carried dense factors.
- SVI targets reuse one global-plus-local workspace per worker and store only local
  ordering metadata per unit. Cached entropy and lazy local polishing avoid
  visiting all local factors on every iteration. The underlying cell plan
  still determines structural-selection storage; full returned draws still
  scale with the complete parameter dimension.
- Weighted batches, visit counts, cached entropy and lazy local polishing now
  participate in optimizer checkpoints, preserving continuation across thread
  counts. Structured local factors retain their Adam state on same-target resume.
- `BRMSVINonfiniteError` (0.2.209) also covers structured local factors and
  work-weighted batches: the iteration is named before it changes `q` or the
  optimizer, whichever local family or sampler the unit uses.
- The 0.2.223 gradient bound covers work-weighted batches and structured local
  factors. Under `unit_sampling=:work` it is `10 √w` times a global's running rms,
  with `w` the batch's largest unit weight (`N / B` for a uniform batch, as
  before), because a unit drawn with chance π carries weight about 1 / π. A local
  factor above `unit_dense_limit` steps with its own Adam only when its unit is
  drawn, so its gradient is limited to `10` times its own running rms.
- A prepared model's retained SVI target (0.2.226) is keyed by the separator policy
  and budgets as well as the requested globals and streaming carry, so a connected
  fit never reuses a partition built under another policy. Snapshots report a
  connected fit's inference units in `levels`, as `diagnostics.unit_levels` does.
  A snapshot's `q.Λ` and `q.U` are plain data: a dense unit's matrix, or a
  structured unit's `(; family=:diagonal_lowrank, ρ, Β)`, so a saved snapshot
  still loads without BRM.
  `diagnostics.unit_gradient_calls` counts actual evaluations: a unit drawn twice
  in one work-weighted batch is evaluated once.
## 0.2.230

- Fixed: on `RKBRMI`, a `gmrf((east, north), time, channel)` field without `cor`
  spelled its identity channel factor as a literal sized by the channel count
  (`hcat(vect(1.0, 0.0), vect(0.0, 1.0))` for two channels), so fields that
  differ only in their number of channels emitted different programs. The
  program now reads the identity from the fitted support
  (`brm_gmrf_identity_factor(support.geometry)`, as per-cell fields already did),
  so one program serves every channel count on the mesh, `neighbors=` and
  `multiresolution=` forms (user principle `0ikeidi`). From ReactiveKernelsPPL
  0.1.113 they also lower to one program. Densities and gradients are
  unchanged; `SBBRMI` already read the identity from its data. Snag
  `gmrf-channel-ide-f3e0758e`.
- Changed: **a model with such a field emits a different program**, a field
  without a `channel` column included (its one-channel factor was
  `hcat(vect(1.0))`), and its SMC and SVI checkpoint tags change. A fitted state
  an earlier version wrote for it is refused at replay ("changes the fitted RK
  program") and needs a fresh fit.

## 0.2.229

- Fixed: on the NLME paths, an `mi(x)` completion whose law reads the units'
  draws (`mi(x1) ~ LogNormal(mu_x, sigma_x)` with `mu_x ~ ... + (1 | region)` and
  `region` the subjects) gave routes that silently disagreed under the default
  centred lowering. The missing entries were shared coordinates in θ, so their
  law was a prior term: each unit's values and one-unit gradient
  (`brm_nlme_loglikelihood(_and_gradient)`) omitted it, the population prior
  evaluated it with every unit draw at zero, and the lockstep gradient
  (`brm_nlme_loglikelihoods_and_gradients`) and the η Hessian carried it. On the
  regional panel the lockstep gradient differed from the gradient of the values
  by up to 4.6, so an NLMEEstimation fit saw a subject's gradient change with its
  batch. Snag `brm-nlme-loglike-7c4b209b`.
- Changed: `brm_nlme_fit`, `brm_two_stage_fit` and `brm_svi_fit` given a `@brm`
  model lower exactly the completions whose law reads the units' draws
  non-centered. Their missing entries are then unit draws, integrated with their
  unit, whose law's density joins the unit's conditional. They also lower the
  grouped entries of `mi(x)::shares(total, rows)` non-centered, whose centred
  reading `brm_nlme_view` has always refused. Every other completion keeps the
  centred reading.
- **Breaking:** `brm_nlme_view` (and so `brm_nlme_model`, `brm_laplace_problem`
  and the fits given an `RKBRMI`) refuses a centred completion whose law reads
  the units' draws, naming `RKBRMI(brmi; completions = :noncentered)` or
  `completions = (:x,)`. Lower the backend that way, or pass the `@brm` model to
  the fit. A submodel's sampled declaration whose law reads the units' draws is
  refused by name too. A fit that lowered such a model from its `@brm` model
  now samples `x.z_mis` where it sampled `x.y_mis`, and θ no longer holds the
  missing entries.
- Added: `RKBRMI(brmi; completions = :noncentered)` takes every continuous
  univariate law. A law without a location and scale keeps its support transform
  on the standard-normal draw (`lower + exp(z)`, `upper - exp(z)`, a scaled
  logistic on an interval, `z` on the real line: the coordinate the centred
  lowering samples) and observes its exact density remainder in `:pointwise`;
  it used to be refused ("needs a location-scale law"). `completions` also takes
  a collection of `mi` sources, `completions = (:x,)`, to non-center those
  completions only. A regression-plan `mi(y)` response, which samples none of its
  missing entries, accepts every spelling instead of refusing `:noncentered`.

## 0.2.228

- Fixed: `brm_svi_resume` refused a checkpoint as "the model differs from the
  checkpoint's in its emitted program" when the same model was loaded from
  another checkout, depot, host or BRM release. A model's program identity
  printed every macro call with the file and line it was written at, and an
  emitted `ReactiveKernels.@kernel` definition is one: BRM's own (with the depot
  slug of this BRM installation and the line in its source) or a source
  provider's (with the consumer's checkout directory). Every identity that
  compares the program now reads it without those places: SVI optimizer
  checkpoints, the SVI and SMC streaming carries, SMC and SMC Laplace
  checkpoints, filter exports, and a fitted state's export and replay. A program
  without such a macro call keeps its identity, so its checkpoints are
  unchanged.
- An SVI optimizer checkpoint written before 0.2.228 holds the digest with
  those places. As before, a checkpoint resumes on the version that wrote it
  (since 0.2.223 a later one does not load an earlier one). Where a later
  version does load it, it resumes when its program has no such call;
  otherwise the refusal says that its digest predates the place-free program
  identity and that only the installation that wrote it reproduces it. An
  older SMC checkpoint, streaming carry or filter export of such a model
  differs from what this version computes, as it already did from any other
  installation. A fitted state exported earlier replays, because it holds the
  text itself.

## 0.2.227

More numbers are inputs of the program instead of text in it (user principle
`0ikeidi`). Densities are unchanged: each form is checked against its literal twin.

- Changed: `multigroup` reads its numbers from data on both backends.
  `multigroup((x, y), lambda; k = kk, c = cc)` accepts data fields for `k` and `c`,
  which used to be refused. `lambda`, and `tau` in `multigroup(Omega, tau)`, were
  accepted from data but written into the program, and are now read by name. A
  literal `k` or `c` also gives one program across values.
- **Breaking:** `SBBRMI` names a coordinate `multigroup` grid after its term, not its
  numbers: `multigroup_x_y_hsgp20_c1p5_center` is now `hsgp_t_by_g_grid_center`,
  and likewise for `_scale`, `_lambda_lower` and the new `_k`. Code that reads these
  from `stan_data` by name must change. Two terms no longer share one grid.
- Changed: on `RKBRMI`, what a prior reads from a data array is an input, and the
  program computes the prior's value from it. A reduction (`Normal(sum(m), 1)`), an
  `MvNormal` mean, covariance or vector scale were written into the program, and a
  size taken from such an array now reads as one program too. `Dirichlet(a)` with a
  data vector and `Normal(m[1], 1)` used to be refused on `RKBRMI`. They now match
  `SBBRMI`.
- Changed: a prior computed from a design column, such as `Normal(mean(x), 1)` or
  `Normal(x[2], 1)`, is a number of the fit, as `standardize(x)` is: the program
  computes it from the column's fit-role copy. A frozen replay on other rows and a
  prediction design keep it, where a replay used to be refused, and a fitted state
  holds the computed mean, not the rows. An array only a prior reads travels with
  the fitted state; a frozen replay refuses another value of it.
- Changed: `effect(m, x) ~ Horseshoe(local_scale = l, global_scale = g)` accepts data
  fields on both backends, read by name. `RKBRMI` shares one global scale per
  predictor, so it refuses by name a predictor whose terms read different global
  scale fields.
- A fit or checkpoint from a model whose program text changes here is refused and
  needs a fresh fit, as a frozen replay refuses any changed program.
- Limits: `mo` and ordinal level counts are still spelled in the program on both
  backends, and a categorical response's count is a true shape change, with one
  predictor per class. One lowered program across sizes and bounds needs RKPPL
  0.1.108 and one query type across values RKPPL 0.1.106. BRM's compat floors do not
  require them: an older RK is correct but recompiles for each value.

## 0.2.226

- Added: `brm_svi_fit` and `brm_svi_resume` hand out snapshots of a running fit
  without returning: `snapshot` (a function, or a file path the run rewrites
  atomically, so it always holds the latest complete snapshot), `snapshot_every`
  (default once per window, or every 50 updates with `GaussianBlockLaplace`) and
  `snapshot_draws` (default none). A snapshot is one named tuple of plain arrays
  that loads without BRM or the model: `q`, what `q` is (`q_kind`:
  `:raw_iterate`, `:polished_average` or `:window_average`), the coordinates,
  units and levels that name it, `iteration`, `phase`, the window ELBOs and, outside
  `GaussianBlockLaplace`, `elbo_windows_trimmed` and `clipped_steps`, `draws`,
  and a `status` that stays `:running` until the boundary where the call ends. An
  observed run is the same to the last bit as an unobserved one, and a snapshot's
  `q` and `draws` equal those of a result stopped at its iteration. BRM keeps none,
  so a long run's memory and files do not grow with snapshots.
- Changed: a prepared `BRMNLMEModel` keeps its minibatch target and worker samplers
  for its next `brm_svi_fit` or `brm_svi_resume` in this process, so a continuation
  on `fit.diagnostics.model` no longer prepares them again. `diagnostics.target`
  reports it: `reused`, `workers_built` and the phase's `seconds`. Results and
  checkpoints are unchanged, and a changed model is still refused by resume's
  identity check. The model retains the target for as long as it lives; a copy or a
  serialized model holds none. `GaussianBlockLaplace` still prepares its target on
  every call.

## 0.2.225

- Fixed: on `RKBRMI`, a data expression can read a numeric scalar data field, as
  on `SBBRMI`. `mu ~ 1 + offset(slope * x)` with `slope` a scalar field was refused
  ("column `slope` must be a plain numeric vector for arithmetic"). It now builds,
  and so do a coefficient's column (`mu ~ 1 + slope * x`), a fitted transform
  (`standardize(slope * x)`), an interaction operand, a random slope, a data call's
  argument, a scalar alone (`offset(slope)`, `offset(2 * slope)`, one value on every
  row) and a model-value offset (`offset(theta * slope * x)`, which brm-use told
  consumers to spell with a literal). A product or sum of three or more,
  `offset(a * b * c)`, was refused as "`*` takes exactly two arguments" and now
  builds on `RKBRMI` too.
- Fixed: on `SBBRMI`, a coefficient's column or a fitted transform that multiplies
  a column by a scalar field (`mu ~ 1 + slope * x`, `center(slope * x)`,
  `(slope * x) & factor(g)`) was refused ("mixes row axes of lengths 1 and 4"): the
  scalar was taken for the row axis. It now builds.
- Changed: the program reads such a scalar by name as a runtime input, so two data
  sets that differ only in its value emit the same program, and the density follows
  the bound value. That includes the data-only assignment `sx = slope * x`, which
  used to fold the number into the program, so **a model of that spelling emits a
  different program** and its SMC and SVI checkpoint tags change. On a frozen
  `reprocess` a scalar read only by a data expression is a design input: omitted,
  it keeps the fitted value; supplied, the design's. The anchors of a fitted
  transform keep the fit's value either way, and a scalar a prior also reads still
  refuses a new value.
- Unchanged: `RKBRMI` refuses a `Bool` field inside a data expression, as it refuses
  a `Bool` column. `SBBRMI` accepts one.

## 0.2.224

- `SBBRMI` builds a `gmrf(...)` field in a `@plate for` cell again. From 0.2.172
  every such model stopped at transpilation with `plate: N do-block params vs M
  positional iterables`, because the plate's iterables left out the inputs the
  field prepares. Model declarations need no changes, and `RKBRMI` was not
  affected. A cell can also read another plate's complete cells beside its field.

## 0.2.223

- Fixed: one extreme draw could stop `brm_svi_fit`'s optimization of the globals
  without any sign of it. A draw that reaches a steep part of the density gives
  a finite ELBO estimate of, say, -1e21, so `nonfinite=:error` never fires, and
  its gradient stays in Adam's second moment for tens of thousands of iterations.
  On one real fit of 7,379 globals, the draws of a single run left 95% of the
  global means with a step more than 10 times too small when polishing ended, 85%
  more than 1,000 times too small and 22% more than a million times too small, so
  they had barely moved during polishing, and the ELBO looked flat as for a
  converged fit. Each coordinate's gradient now enters Adam's moments limited to
  `10 √(N / B)` times that coordinate's running rms. The bound is that wide
  because a coordinate read by few subjects has a zero gradient in most batches;
  a tighter one shrinks its scale without end. `laplace=GaussianBlockLaplace()`
  is unchanged.
- Changed: the stopping rule reads the 10% trimmed mean of each window and its
  standard error (Yuen), not the mean and variance. One draw could decide the
  test: its window's variance swamped every gap, whichever way the ELBO was moving.
  Fits with no extreme draws can stop at a different window than before.
- Added: `diagnostics.elbo_windows_trimmed`, what the stopping rule now reads, and
  `diagnostics.clipped_steps`, how many global steps had a gradient limited.
  `diagnostics.elbo_windows` stays the plain mean of each window, which a single
  draw can dominate, and now includes the last polishing window, which it used to
  omit. The progress message reports the trimmed mean.
- **Breaking:** an optimizer checkpoint (`BRMSVIOptimizerState`) written by an
  earlier version does not load, since the run's fields changed. As before, a
  checkpoint needs the same package version; finish such a run on its own version
  or restart it. A fit on a fixed seed differs from an earlier version's from the
  first clipped step and from the stopping decision on.

## 0.2.222

- Fixed: `brm_svi_fit(...; laplace=GaussianBlockLaplace())` could stop with
  `inconsistent quadrature bounds` on valid input, depending on the seed and the
  host. On a 12-coordinate toy model at 8 updates, 6 of 17 seeds stopped this way.
  The upper and lower bound of each log-determinant probe came from two separate
  `eigen` calls, and near convergence their rounding, about `1e-12` there, exceeded
  the true gap between the bounds. Both bounds now read one Cholesky factorization,
  on which their order holds for the computed numbers. The 11 of those seeds that
  already fitted move by at most `2e-13` in ELBO and take the same Krylov steps.
  A precision too ill-conditioned to factor now always raises `ArgumentError`,
  where it could also raise `nonpositive Radau node`. This fix does not make a
  badly conditioned log determinant more accurate: `GaussianBlockLaplace` now
  documents that rounding, which `logdet_quadrature_width` does not include.

## 0.2.221

- Added: `brm_gmrf_predict(rk, draws, field; east, north, time)` gives a read-pair
  field (`gmrf(...; neighbors=m)`) at positions and times the fit need not have read:
  conditional means, or conditional draws with `rng`. Marginals are the law's; points are
  conditionally independent given the states, so a joint quantity over several new
  points, such as an areal total, is not.
- Added: `brm_nlme_view`, `brm_nlme_model` and `brm_svi_fit` accept a model-scope `gmrf`
  term. Its states and hyperparameters are shared latents. `brm_svi_fit` refuses the mesh
  form by name: one independent factor per mesh state collapses the learned lengths on
  toys. A read-pair field's states are one global factor each under `brm_svi_fit`.

## 0.2.220

- Changed: on `RKBRMI`, a data scalar a prior reads is a runtime input of the
  program instead of a number folded into it (user principle `0ikeidi`). That
  covers `sigma ~ Exponential(s)`, a declared vector `z[1:n] .~ LogNormal.(mu, sd)`,
  an expression over scalars (`LogNormal(log(s), 0.3)`), a scalar an assignment
  reads, population-effect priors, and the hyperparameter priors of `gp`, `hsgp`,
  `car`, `cdar` and `dar` terms. Two data sets that differ only in such a value
  emit the same program, lower to the same program and prepare the same
  `prepare_query` type, and the densities are unchanged. `rk_bound_data` now holds
  these names, and the emitted source spells them instead of their numbers.
- Changed: a stated `cor(:, ID) ~ LKJCholesky(K, eta)` no longer spells `eta` in
  the program on either backend. RKBRMI reads a data field by name and a literal
  through a generated input; SBBRMI reads a generated data field,
  `<block>_lkj_eta`. A frozen RK replay still refuses data holding another value
  of a prior's scalar, `eta` included, and a fresh replay
  (`freeze_constants=false`) takes it. A Stan replay keeps the fit's `eta`.
- Changed: a factor's fitted levels and coefficient count, a known correlation's
  factor (`cor(:, ID) = C`, `gr(g; cor = R)`), a scalar `MvNormal` scale and the
  concentration of `Dirichlet(K, a)` are inputs of the RK program too. A factor
  with other labels but the same count lowers to the same program.
- Changed: a data scalar in a `truncated` or `restricted` bound or a `Uniform` is
  spelled by name in the emitted RK program. ReactiveKernelsPPL still reads such a
  bound into its constrain transform, so the lowered program and query type follow
  the value until ReactiveKernels snag `rkppl-sized-vect-69604d32` lands.
- Changed: what identifies a fit for an SVI source, an SMC frame or carried source
  and a filter now states the numbers its priors read, because the program text no
  longer does. A resume with another prior value is still refused.
- Added: `t2(x, z; k = kk)` takes its basis sizes from a data field on both
  backends. RKBRMI reads them from the fit-role input `<id>_k_fit`, so one emitted
  program serves every size; the coordinates follow the sizes, and RKPPL's layout
  follows them too (`rkppl-sized-vect-69604d32`). A frozen replay refuses another
  size.
- Not changed: a literal an author writes in a prior (`Exponential(1.7)`) stays in
  that author's source. `multigroup` `k` is still a literal, a data vector or matrix
  a prior reads is still spelled in the program, and `Horseshoe` scales still refuse
  data on RKBRMI. ReactiveKernels' `prepare_sampler` still specializes
  on a bound scalar's value (ReactiveKernels snag `prepare-sampler-e69f1b38`), and
  changed extents still change the lowered program
  (`rkppl-sized-vect-69604d32`).

## 0.2.219

- The sparse Laplace marginal gradient is correct at a stiff observation on the
  factor route. Its augmented system lost accuracy as the square of the outer
  curvature, and the gradient keeps that residual on any population coordinate
  aliased with an integrated effect. The system now keeps its outer
  inputs and their images as separate variables and refines each solve against
  the conditional precision itself. Marginal values, definiteness and selected
  covariances are unchanged. Conditional draws use the same solve.
- The Laplace mode search's default Newton budget per continuation stage
  (`maxiter` of `brm_laplace_problem`, `brm_laplace_plan` and the NLME
  integrated families) rises from 50 to 200. Where a followed mode ceases to
  exist between stages, the walk to the next mode can take more than 50 steps
  with exact derivatives, so the default scored a point that has a mode `-Inf`. A point that does not converge now costs up to
  four times as many steps before it is `-Inf`. Pass `maxiter=50` for the
  former budget.
- Sparse Laplace supports model-scope helpers shared by ordinary or
  sum-factored observation cells. Sampled-coordinate helper values are
  reused across a cell sweep while their mixed derivatives remain part
  of the marginal gradient. Integrated-coordinate helper reads retain
  strict locality checks.
- Preparation retains local integrated supports without expanding shared
  sampled coordinates into every cell. Retained plans, sampled subsets,
  independent problem copies and matrix-free contractions use the same
  shared-derivative path.
- A cell with no sums takes compact operators when every value it reads is
  computed at its rows. Otherwise it takes its strict factor outer, and is refused
  by name if that refuses it too.
- A factor's Hessian block compiles at the same bounded Enzyme batch width as a
  compact cell's, and takes as many batches as it needs.
- A move of a cell group to reverse over forward on Enzyme's activity error
  (0.2.158) restarts its Newton pass and resumes at the cell that raised, so no
  cell counts twice.
- A `mo()` or `mo1()` term read by a subject's `@plate` cell now plans: the
  subjects' effects are declared partitioned, so its level table, which has no
  row form, is computed once per population point in the shared prefix.
- **Breaking:** under `locality = :error`, a matrix with no row form read as
  `M[p, 2]` is now refused by name rather than computed whole in every cell.
  Shared helpers need the RK repairs of ReactiveKernels 0.1.73 and
  ReactiveKernelsPPL 0.1.90, which the current floors (0.1.82 / 0.1.98)
  include: earlier releases refuse sum-factored cells over shared helpers with
  a locality error, read a producer plate's cell whole under `partitioned`, and
  have no row forms for matrix-row helpers, `vec` of a row value, whole arrays
  read by index or `b[p, 2]` of a computed matrix.

## 0.2.218

- Added: `stan_data`, `stan_model` and `stan_instantiate` accept a
  `GenerativePlan`, as `stan_code` already did. Each reads `plan.model`, so it
  returns what the same call returns on the plan's `SBBRMI`, and `stan_model`
  and `stan_instantiate` pass their keywords on. They raised `MethodError`
  before, although `brm-use` said BRM added these methods. Code that reads
  `plan.model` directly keeps working and gets the same results.
- Added: `stan_data` accepts a `StanModel`, so `stan_data(stan_model(x))` works
  on a plan and on an `SBBRMI`.

## 0.2.217

- Fixed: `gmrf(...; neighbors=m)` depended on the order of the rows wherever a
  step of its maximin position order had a tie, as on a regular lattice.
  Positions were numbered by first appearance in the rows and ties resolved by
  that number, so the same reads in another row order gave another state order,
  other conditioning sets and another implied covariance. The largest difference
  on a 40 × 40 lattice at spacing 1 and spatial lengths 1, 5 and 20 was 0.15 to
  0.30 at `m = 4` and 0.004 to 0.012 at `m = 30`, about the size of the
  approximation's own error at that `m`. Positions are now sorted first, as
  `multiresolution=m` already did, so the footprint is a function of the set of
  read pairs. Build time is unchanged.
- **Breaking:** on a support with ties, a model rebuilt from rows that do not
  first read their positions in sorted `(east, north)` order now has another
  state order and prior law than on an earlier version, under the same coordinate
  names, so no error marks the change. Draws or starts saved from such a fit do
  not transfer to a rebuilt model: refit, or replay the fit's saved
  `brm_fitted_state`, which keeps the footprint it was fitted with. Supports
  without ties, rows already in sorted position order and `multiresolution=m`
  are unchanged, bit for bit.

## 0.2.216

- Fixed: a one-unit NLME gradient copied the whole model to the heap twice per
  call, about 17 of the call's 20 KB on an 80-subject PK model, and most of its
  time. `BRMNLMEModel` now keeps its fields behind a pointer, so passing it costs
  nothing. Wall time of a 40-iteration SAEM fit on that model fell 1.3–2.2× under
  lockstep and 1.7–2.9× under `WarmupHMCNUTS(threads = true)`. Seeded fits keep
  the same bits. The type is a `mutable struct` whose fields are all `const`, so
  its fields still cannot be assigned; `===` between two models now compares
  identity.
- Fixed: the evaluator pool of concurrent one-unit calls prepares at most one
  evaluator per Julia thread, as brm-use states. A contended pool reached
  `Threads.maxthreadid()`, which counts GC threads too: 18 evaluators at 13
  threads, each about 0.35 s and 120 MiB allocated to prepare at that size.

## 0.2.215

- Fixed: `brm_svi_fit` and `brm_svi_resume` could not recover a weak direction
  of a dense unit factor above about 20 coordinates. The single-draw curvature
  estimate is indefinite, and where a direction's precision was far below its
  target the trust-limited step kept widening it, on an exact Gaussian target
  too: at 27 coordinates a direction whose true sd is 1, started at 36.7, ended
  between 14.6 and 2760 after 1100 visits. At 13 and 15 coordinates it recovered;
  at 19 and 21 most runs did; at 23 and above they did not. Draws
  then reach far enough out that the target overflows on both sides. The step
  now uses the positive part of the estimate, which needs no knowledge of the
  prior and equals the old estimate at a matched factor. No option, keyword,
  diagnostic or checkpoint format changes, but dense units' trajectories differ
  from the first visit, so a fit on a fixed seed does not reproduce its earlier
  result. The estimate is biased towards more precision where the factor and
  target differ; on a Gaussian target the stationary sd is about 1.04-1.06 times
  the truth, against 1.11-1.14 before.

## 0.2.214

- Fixed: on SBBRMI, an `@plate for p in groups(g)` whose grouping column has no
  rows. Generating its program failed with `Could not find kernel_<cell>_<x>_ragged`,
  and replaying onto such data with `Do not know how to handle stan_type(…, Any[])`.
  The plate now has no cells: it binds its inputs empty with their columns'
  element types, emits the same program as the same model with rows, and its
  density and gradient are exactly its priors'. `reprocess` moves the program
  between rows and no rows in both directions. A random effect under
  `total_groups=:auto` still picks its parameterization from the data, so its
  program can differ on no rows; a replay keeps the fitted one. Pass the empty
  columns typed (`x = Float64[]`, `day = Int[]`): Stan declares each as int or
  real, and an `Any[]` has no entries to tell which, so SBBRMI still refuses it.
- Fixed: a plate whose cells are named by an empty label column
  (`rows = groups(g => cells)` with `cells = String[]`) was refused on both
  backends as if it were long-format data. It now has no cells.

## 0.2.213

- Fixed: identical models were refused across processes when they call an
  anonymous function or closure. A model's identity hashed such a callable by
  what names it in the process: its generated name, the file and line of its
  methods and Serialization's process-wide object numbers. One more anonymous
  definition earlier in the driver, another line, or serializing another
  anonymous function first changed the digest, so `brm_svi_resume` refused a
  checkpoint on the same science and data, after preparing the whole model. In a
  package module the callable was hashed by generated name alone, so a changed
  body kept its digest. A generated function now enters by its methods' lowered
  code and its captured values, nested ones included, with no line information.
  This covers SVI optimizer checkpoints, the SVI and SMC streaming carries, SMC
  and Laplace SMC identities and filter exports. A model with no generated
  function keeps its exact identity, so its existing checkpoints stay valid.
- Fixed: a fitted state's replay and a streaming SVI window compared the model's
  declaration as text, where a callable outside a plate cell prints by its
  generated name (`Normal(#3(mu), 0.8)`), so the rebuilt model was refused as
  "exported from another model" or "model source changed". The comparison now
  ignores generated names, also in text exported earlier. Like a named function
  or a callable inside a plate cell, the body of such a callable is not compared
  on replay, which reads only this text and the emitted program.
- Changed: `brm_svi_resume` checks the program, callables, data and coordinates
  right after lowering, before it prepares the model and target, and the refusal
  names what differs: the emitted program, the callable's binding, the data
  column, or the packed coordinates. New checkpoints hold these digests in
  `state.identity.binding_parts`, of fixed size per callable and data column.
- Compatibility: an SVI optimizer checkpoint written before this version is still
  accepted when the old digest matches, which for a model with a generated
  callable needs the old driver layout; its refusal cannot name the part. Its
  continuation writes the new digests. An SVI or SMC streaming carry, an SMC
  checkpoint or a filter export of a model with a generated callable, written
  before this version, is not migrated and is refused as a changed model.

## 0.2.212

- Fixed: a population prior that reads data is integrated by exact totals and
  sum-to-zero like the same prior with the numbers spelled out.
  `effect(mu, Intercept) ~ Normal(m, s)` with `m` and `s` in the data was refused
  by an explicit `total_groups` or `s2z_groups` request ("is not Normal, Student-t
  or Flat", "unsupported population prior"). The arguments of a `Normal`,
  `LocationScale(m, s, TDist(nu))` or `TDist(nu)` prior may now be literals, scalar
  data fields, `constant(...)`s, elements `v[k]` of a data vector, data-only
  assignments or calls over these. The values enter the program as data, so models
  differing only in such a value compile one program, whose log density, gradient
  and generated quantities equal those of the literal twin.
- **Changed:** with `total_groups = :auto`, a model whose population priors read
  data used to stay conventional without saying so; it now integrates its blocks,
  as its literal twin always did. The posterior is unchanged, the coordinates are
  not, so draws from such a fit do not transfer to a new build. Pass
  `total_groups = ()` to keep the conventional representation. A frozen replay
  of a fitted model is unaffected.
- A prior that reads a sampled value is still not integrated, and the refusals now
  say why ("arguments that read only numbers and data"). A data-only call that
  fails names the call. The exact-total refusal no longer claims a block's `sd`
  prior needs literal arguments; it already accepted data.

## 0.2.211

- Fixed: on `RKBRMI`, a model-scope `=` assignment that no response reads is
  now a graph value of its authored name, as user decision `0kpugvc` already
  documented. `rk_draw_values(rk, U, (:q,))` and `want=(:q,)` answer for
  `mu ~ 1 + x; q = exp(mu - decay * elapsed); y ~ Normal(mu, 0.4)` instead of
  raising `KeyError: kernel has no port :q`; so do scalars over sampled
  parameters (`sigma ~ Exponential(1); variance = sigma^2`, a literal
  `two = 2.0`, an alias `scale = sigma`). Coordinates and log densities are
  unchanged; a gradient can move by one ulp where the extra statement changes
  the compiled evaluation order. The sampler never runs such a value. An
  assignment that needs a declaration no response reaches (`q = exp(z)` for
  an unread `z ~ Normal(0, 1)`, or an unread formula predictor) stays out as
  before. Still out: a data-only assignment no response reads, and one that
  reads data but no formula predictor in a model none of whose assignments
  reads a formula predictor (`spread = sigma * sum(elapsed)`): RK plans such a
  model on a route that writes the data a statement reads into the program,
  so keeping it would refuse a `reprocess` of other rows. A build of an
  affected model emits one more statement, so its program identity (SMC and
  SVI checkpoint tags) changes.

## 0.2.210

- Fixed: on `RKBRMI`, a formula response whose law reads data, such as
  `y ~ Normal(mu, s)` with `s` a scalar data field, `sd_obs = constant(expr)`
  or a plain alias `sd_obs = s` as the scale, or a per-row column
  `y ~ Normal(mu, sv)`, was refused ("scale cannot be a data column", "assignment
  `sd_obs` aliases data column `s`"). It now builds, and the program reads the
  value by name as a runtime input: two data sets that differ only in the value
  emit the same program, and the density follows the bound value. SBBRMI
  already kept such a value as Stan data. This covers the further arguments of
  every scalar response law, at top level or inside a law argument, for example
  a data shape in Gamma's `mu/alpha`. Binomial trials keep their formula
  spelling, and the cutpoints or category predictors of a leveled response stay
  refused. An invalid value is refused when the backend is built, naming it
  (`per-observation scale s must be finite positive numerics`). An out-of-range
  per-row `zi` or Student-t `nu` is refused that way only from ReactiveKernelsPPL
  0.1.105, which BRM's compat floors do not require yet. Before it, the value
  fails later, as a `-Inf` density or an internal error.
- Changed: scalar-data Student-t degrees of freedom
  (`LocationScale(mu, s, TDist(nu))` with `nu` from data) are read the same
  way instead of being emitted as a numeric literal, so one program serves
  every value. An invalid `nu` is refused when the backend is built
  (`nu data nu must be finite positive numerics`), not by the planner.

## 0.2.209

- Added: `BRMSVINonfiniteError`. When an SVI iteration (`brm_svi_fit`,
  `brm_svi_resume`) evaluates the target to a non-finite value or gradient at
  its Monte Carlo draws, it now throws this error before changing the
  variational factors or the optimizer. The error names the iteration, every
  non-finite term (the global prior term or a unit), what was not finite (value
  or gradient, and at which antithetic draw), the coordinates with non-finite
  gradient entries, and whether the evaluated point itself was finite.
  Previously the non-finite gradient reached a unit's natural-gradient step and
  surfaced as LAPACK's `ArgumentError: matrix contains Infs or NaNs` from
  `eigvals`, after the global step had already changed `q`. Continue from the
  last checkpoint `save` received: the run in memory is not a checkpoint after
  the error.

## 0.2.208

- Added: sizes and numeric settings are data. `gmrf(...; neighbors = nb)`,
  `gmrf(...; multiresolution = m)` and `hsgp(...; k = kk, c = cc)` (and
  `domain`, `period`, `anchor`) take a scalar or per-axis data field, or a
  `name = constant(expr)`, besides a literal, so one declaration serves a
  family of values (user principle `0ikeidi`).
- Added: a random-effect block's correlation prior
  `cor(:, ID) ~ LKJCholesky(K, eta)` reads `K` and `eta` from scalar data
  fields as well as literals, on SBBRMI and RKBRMI (and in `prune_responses`);
  `K` is still checked against the block width. Both backends emit `eta`'s
  number into the program.
- Changed: models that differ only in the `gmrf` and `hsgp` values build one
  Stan program and emit one RK program. RKBRMI reads an `hsgp` term's basis
  counts and settings from the bound fit-role inputs `<id>_modes_fit` and
  `<id>_settings_fit` (as the fitted values `<id>_modes`, `<id>_settings`), and
  a `multiresolution` rank from `<id>_rank_fit`, instead of spelling them in the
  program; the basis size is `prod(modes)`. The densities are unchanged.
  ReactiveKernelsPPL's lowering of the emitted program still specializes on a
  changed basis size and on the fitted length-scale floor, which `c` and
  `domain` move (ReactiveKernels snag `rkppl-sized-vect-69604d32`); a changed
  `multiresolution` rank lowers to the same program.
- Added: a frozen replay refuses data whose field holds another value of such
  a setting than the fit used; a new build takes the new value, and so does a
  fresh replay (`freeze_constants=false`) on RKBRMI and of an SBBRMI `gmrf`.
  An SBBRMI `hsgp` replay refuses in either mode; its new build compiles the
  same Stan program.

## 0.2.207

- Fixed: a data column whose element type is erased (`Any[...]`, as an empty
  comprehension over a DataFrame column or `push!` onto `[]` produces) now
  holds its entries' common type when the model is built, so it is read
  exactly as the same values written typed: `Any[[0.5, -0.2], [1.3]]` is a
  per-cell vector response like `[[0.5, -0.2], [1.3]]`, and `Any[0.3, -0.1]`
  a scalar response like `[0.3, -0.1]`. The entries are not converted and the
  caller's column is not replaced.
- Fixed: on RKBRMI, an in-cell observation `y[i] ~ law(...)` in
  `@plate for i in eachindex(y)` over an empty `y = Any[]` is bound as an
  empty column of the arrays its law observes per cell (a matrix per cell
  for a matrix-variate law, otherwise a vector; `Int` for a discrete law,
  otherwise `Float64`), as `Vector{Float64}[]` would be. It observes zero
  cells, contributes zero likelihood, keeps the priors and differentiates
  under native Reverse. It previously became one whole-vector event and
  failed when queries were prepared (`zero(::Type{Any})`). Other empty
  columns a cell reads have no law to type them: their queries evaluate,
  but native reverse AD needs them constructed with a concrete element type.

## 0.2.206

- Fixed: `brm_start` on RKBRMI writes an ungrouped anisotropic
  `hsgp(...; iso=false)` length scale, as `fitting.md` documents, through
  `term_inits` and `base=:prior_median`. A scalar broadcasts over the axes; a
  vector holds one value per axis, in formula order. Before, both raised
  `type NamedTuple has no field rho`.
- Fixed: an ungrouped one-axis `hsgp(x; iso=false)` on RKBRMI. Its `brm_start`
  raised the same error, and `brm_coordinate_transport` refused it because the
  emission samples `rho_iso` while the record named `rho_1`.

## 0.2.205

- Fixed: `brm_start` on an unconditioned `RKBRMI` (every response omitted,
  the prior spelling) died in a `MethodError` from an internal coordinate
  lookup. Such a program has zero sampled coordinates, so
  `brm_start(rk, (;))`, `base=:prior_median` and the start from the data
  `brm_start(rk)` (`chains = n` too) now return the empty point, and
  `brm_start(sb, model)` the empty Stan point. An initial value
  (`brm_start(rk, (; z=...))`, `term_inits`, `component_inits`) is refused by
  name on both backends, since every declaration is drawn in generated
  quantities; before, SBBRMI refused a population coefficient with an
  unrelated descriptor error. `brm_coordinate_transport` pairs the two empty
  layouts instead of refusing the unconditioned plan, and reads BridgeStan's
  `[""]`, its name list for a model without parameters, as no names.

## 0.2.204

- Added: epidemiological delays with a censored primary event, a censored
  secondary event and truncation, epidist's marginal model, as two response
  families spelled as in CensoredDistributions.jl:
  `y ~ double_interval_censored(LogNormal(mu, sigma); primary_event =
  Uniform(0, pwindow), lower, upper = obs_time, interval = swindow)` and
  `y ~ primary_censored(dist, Uniform(a, b))` (exact secondary times). The
  delay law is `LogNormal`, `Gamma` or `Weibull` (Julia parameterizations,
  linear predictors allowed); windows and bounds are numbers or data
  columns; `weighted(..., fweights(n))` takes aggregated rows. Closed-form
  primary censoring, with upper-tail window probabilities taken from
  survival differences. SBBRMI emits the Stan family `brm_censored_delay`;
  RKBRMI observes the same Julia law with native Enzyme Reverse gradients.
  Both check every observation window against its truncation bounds when the
  model is built. The Julia objects `PrimaryCensored` and
  `DoubleIntervalCensored` (exported) implement `cdf`, `ccdf`, `pdf`,
  `logpdf` and `rand`.

## 0.2.203

- Added: RKBRMI lowers formula-level `weighted(family, fweights(n))` and
  `weighted(family, weights(w))` on a response whose law reads an assigned
  value (`p = reader(...)`, `loc = 2 * mu`), the reader route. The base family
  is observed with each row's log density multiplied by its weight, as on the
  regression route and in Stan; the weight column binds under its own name,
  so `reprocess` and `rk_design_binder` rebind and check it from a new
  design. A mixture with per-row component weights is on that route and
  takes `fweights` too. Before, construction failed with "value-based
  response weights need an authored response". Analytic `aweights`, a
  weighted `mi()` response and a weighted response holding one array per
  subject are refused with an RK-attributed error.

## 0.2.202

- Added: a function-style component called inside a `@plate` cell may return
  named values. The cell reads each as a property of its call,
  `cell ~ bounds(x[i], scale)` then `cell.lo` and `cell.lo + cell.hi`, on SBBRMI
  and RKBRMI. Each cell owns its call's locals. Before, such a call was refused.
- Changed: inside a cell, a bare read of a named-return call or an unknown
  field is refused with the returned field names.
- Compatibility: the StanBlocks floor and test pin advance to 0.2.31, which
  collects a tuple-valued plate cell as an array of tuples.

## 0.2.201

- SMC worker parallelism from ReactiveKernelsPPL 0.1.100 (now the floor).
  Every `brm_smc_tune` method (initial, prepared Laplace, cumulative update,
  carried window) forwards `grid_start`: with `pilot=:adaptive`,
  `grid_start=:independent` runs the grid pilots concurrently on up to
  `options.nthreads` workers, each from its own copy of `init`, after the
  reference pilot. The schedule is the same for every worker count but
  generally differs from the default sequential one (`grid_start=nothing`).
  Every `brm_smc_resume` method (initial/update, Laplace, carried window) takes
  `nthreads=n` to replace a production checkpoint's saved worker cap; the
  resumed cloud does not depend on it.

## 0.2.200

- Fixed: a prior-only program (the response column omitted) with a
  `VonMises` prior builds on SBBRMI and draws the prior with the family's own
  RNG, a sampled mean included. Before, it failed at transpile: family
  `brm_von_mises` requires companion `brm_von_mises_lcdf`. The family's own
  support `[mu - pi, mu + pi]` is now declared through StanBlocks'
  `autokwargs` hook, as `InverseGaussian`'s is since 0.2.198, not spelled as
  bounds whose prior-only re-draw was the truncated draw (todo `0w0ukqc`). A
  fitted program is unchanged: the parameter keeps its moving-support
  declaration and the plain kernel; a bound that narrows the support still
  restricts the prior.
  - `[compat] StanBlocks = "0.2.30"`: StanBlocks reads the qualifier of an
    argument-dependent support from 0.2.30 on (snag
    `autokwargs-suppo-412811f6`).

## 0.2.199

- Direct plate reads of component results use the returned cells' axis on both
  backends. Shared arrays inside a component no longer count as rows of a
  formula predictor. Nested components and plates whose extent comes only
  from the returned value keep the same direct indexing syntax.

## 0.2.198

- Fixed: a prior-only program (the response column omitted) with an
  `InverseGaussian` prior builds on SBBRMI and draws the prior with the
  family's own RNG. Before, it failed at transpile: family
  `brm_inverse_gaussian` requires companion `brm_inverse_gaussian_lcdf`. The
  positive half-line is now the family's declared support (StanBlocks'
  `autokwargs` hook), not a bound whose prior-only re-draw was the truncated
  draw (todo `0w0ukqc`). A fitted program is unchanged: the parameter keeps its
  `real<lower=0>` declaration and the family's plain kernel. A bound that
  narrows the support, `restricted(InverseGaussian(m, l); lower=0.5)`, still
  restricts the prior.
- The prior-program warning at construction no longer says that every
  parameter forward-simulates when the program holds a `restricted` prior. It
  names those priors and says that one whose mass inside its bounds moves with
  a sampled argument or bound stays a sampled parameter, with what its bounds
  and arguments read, so that program needs a sampler (StanBlocks' rule since
  0.2.72).
- Not yet: a `VonMises` prior's prior-only program still asks for
  `brm_von_mises_lcdf`. Declaring its moving support `[mu - pi, mu + pi]` the
  same way needs StanBlocks snag `autokwargs-suppo-412811f6`.

## 0.2.197

- Added: SVI units own ordinary sampled coordinates read only within that
  unit, with their authored priors, Jacobians and global hyperparameter
  gradients counted once. Structural supports close over joint laws and
  transforms; `global_coordinates` explicitly promotes coordinates. Diagnostics
  expose the inference ownership separately from scientific NLME roles.
- Changed: SVI streaming and packed draws preserve ordinary coordinate
  identities through absent, returning and new units. A retained unit's
  Gaussian replaces its complete authored prior bucket.
- Compatibility: authored SVI queries use the batched preparation API from
  ReactiveKernels 0.1.84 / ReactiveKernelsPPL 0.1.96, sharing binding validation
  and packed exemplars while retaining one derivative workspace per bucket.
- Compatibility: a unit's dormant scalar/vector branch differentiates under
  ordinary Reverse from Enzyme dogfood `0fa85df3` (repairs `74abe90` and
  `7ac58eb`), which the test bootstrap's `b2bb4cb6` (libEnzyme `f392eba5`)
  contains.

## 0.2.196

- `brm_model_view` of a bound model lists each component call's own
  declarations in Roles and ranks under the exact call path, such as
  `left › b`, with the same roles and ranks as model-scope declarations. Before,
  only the call's result row appeared. A local observation of a data input marks
  the caller's column as response data. Locals of a call inside a plate cell are
  marked as declared once per iteration. RK and descriptor views resolve a local
  parameter's dimensions by its exact call path. `brm_components` records are
  unchanged.

## 0.2.195

- Changed: one-unit NLME calls from several tasks run in parallel. Each call
  takes its own evaluator from the model's pool: the model's first, or one
  prepared when calls first overlap (its own partition query, compact sampler
  and work points), at most one per Julia thread. Before, every call waited on
  one lock. NLMEEstimation's `WarmupHMCNUTS(threads = true)` therefore runs
  BRM subjects in parallel. A unit's value and gradient do not depend on which
  evaluator computes them. The NLMEEstimation floor is 0.2.5, the first
  release with `threads = true`.
- Changed: overlapping one-unit calls need Enzyme's concurrent-GC repair
  (dogfood from `72d5d25`). Without it, the first call that would prepare a
  second evaluator raises a `BRMNLMEViewError` instead of running beside
  other threads unprotected. `brm_two_stage_fit` with `threads > 1` now
  samples its units through that pool instead of its own worker copies of the
  model, and therefore needs the repair as well.

## 0.2.194

- A function-style component's formula priors read its model-valued inputs on
  `SBBRMI`, as its scalar priors already did: with `center` and `scale` bound
  by the caller to parent parameters, `effect(value, Intercept) ~
  Normal(center, 0.4)` and `sd(value, unit) ~ Exponential(scale)` build. They
  failed with "model-level prior references `center`, a extension", so one
  definition could not be called with different prior locations or scales.
  `RKBRMI` already read such inputs in random-effect SD priors. Its
  population-effect prior arguments remain numeric constants or data, in a
  component as at model scope.

## 0.2.193

- Model views support readable `text/plain` output through HTMXObjects 0.1.65.
  All eager tabs and disclosures retain their labels, source, documentation,
  roles and dimensions without internal node dumps. Component defaults and
  model helpers remain unevaluated. The dependency floor and test pins require
  the shared renderer fix.

## 0.2.192

- `brm_coordinate_transport` pairs random-effect blocks declared inside a
  function-style component call, plain or stratified `gr(g, by=b)`, including
  per-margin scale laws, Student-t mixing weights, repeated calls over
  different groupings and nested calls. Each call's scales, correlation factor
  and standardized draws pair by its own level labels and margins, and their
  addresses carry `scope = <call path>`. Such models previously refused with
  unpaired `<call>.<block>.z` and `<call>_<block>_z_flat` coordinates.

## 0.2.191

- `brm_start`'s `component_inits` takes the top-level `inits` grammar for a
  component call's own linear predictors and `|ID|` blocks on both backends:
  `:left => (; rise=(; Intercept=v), rates=(; sd, cor, effects))` sets the
  call's link-scale coefficients and its shared block's scales, correlation
  (or covariance `rates = Σ`) and per-level effects, keyed by the call's own
  levels. `base=:prior_median` also fills component-local population
  coefficients and `|ID|` scales from their priors. RK still needs no
  compiled Stan model.

## 0.2.190

- Model views render callable and authored Julia documentation through the shared
  HTMXObjects documentation projection. Unresolved Documenter references retain
  their formatted labels without broken links, and doctest examples use Julia
  highlighting in offline HTML. Original source and documentation records remain
  unchanged. Requires HTMXObjects 0.1.62; both test pins select that release.

## 0.2.189

- Function-style components returning one internal plate's collected values
  preserve one value per cell, including vector-valued cells, aliases and
  nested component calls. Parent reads such as `field[row[i]][channel[i]]`
  select the declared row and then its channel on both backends.
  ReactiveKernels keeps selected-row locality instead of reading a flattened
  whole; StanBlocks preserves the cell axis of its matrix storage. Formula
  offsets still require scalar cells.

## 0.2.188

- **Breaking:** BRM now supports only `SBBRMI` (StanBlocks/Stan) and `RKBRMI`
  (ReactiveKernelsPPL). Removed `TuringBRMI`, its Turing/WarmupHMC extensions,
  the `turing_*` helpers, and `VBRMI` with its materialization/parameter-part
  API (`MaterializedColumn`, `getbroadcast`, `Part`, `push_parts!!`, `nparams`,
  `lprior!`, `vbroadcasted`, `vmeta_sampling_rhs`). Build one of the supported
  backends from the same `BRMI`; use that backend's fitting, replay and
  prediction APIs. Custom terms must use the StanBlocks or RK extension hooks.
- Removed the retired backends' dependencies, tests and documentation. Shared
  preparation and mixture-response checks remain on the supported paths. The
  macro explorer now exposes its StanBlocks pipeline without the VBRMI stages.
- Incomplete constrained-coordinate carriers now report their emitted output
  and missing coverage instead of an undefined-variable error.
- Refresh the test and macro-app HTMXObjects pins for the model-view floor.
  The test environment requires DiffEqBase 7.21.6 and OptimizationBase 5.10.1
  so their extensions load with the current Enzyme rule hooks.

## 0.2.187

- Added `gmrf((east, north), time[, channel]; multiresolution=m)`: a bounded
  sparse Matérn-1 spatial basis of shared stationary OU paths. A position uses
  the same normalized weights at every time, preserving exact temporal
  exponential covariance, marginal SD and channel separability on irregular
  reads. Spatial covariance remains approximate. Each innovation retains only
  its readers' times; the representation does not complete a position × time
  grid. It shares the existing hyperparameter addresses and priors.
- The new model-scope form supports `RKBRMI` and `SBBRMI`, native analytic
  derivatives, Stan prior draws, frozen replay and physical coordinate
  transport. Its fitted support construction is part of the native graph.
  Exact reader locality requires ReactiveKernels 0.1.83, now the RK floor.
  Native Reverse needs Enzyme dogfood's literal-dictionary callback repair and,
  from dogfood `7a1f689c`, its repeated-reader repair, without which gradient
  cost grows with support metadata × reads. The test bootstrap's RK
  `b0ffcdc1` and Enzyme `d3189970` pins contain both.
- Clarified the `neighbors=` contract: local Matérn × OU kernel entries are
  exact, but the implied joint temporal covariance is approximate on irregular
  read support. Its numerical behavior is unchanged.

## 0.2.186

- Offset-only predictors on RK retain the declared rows of scalar plate or
  component outputs and fixed data expressions before an explicit gather onto
  observation rows. They no longer need a raw fixed offset or an estimated
  coefficient to establish those rows.

## 0.2.185

- Added: a function-style `@brm` component may return several named values,
  `return (; recovery, decay = exp(log_decay))`. The parent reads each one as a
  property of the call, `kin.recovery`, in formulas, offsets, likelihoods and
  model-scope bindings, on SBBRMI (a Stan tuple) and RKBRMI (the call's native
  local). Each field keeps its own row axis, and the call's priors and
  correlation blocks remain one scope. `brm_output(d, :decay; submodel=:kin)`
  addresses a returned field. A plate cell reads a field through a model-scope
  binding (`recovery = kin.recovery`, then `recovery[i]`).
- Changed: a bare read of a named-return call, an unknown field, a positional
  tuple return, a direct `kin.recovery[i]` plate read and a named-return
  component called inside a plate cell are refused with the supported spelling.
- Fixed: SBBRMI compiles a component whose formulas group by one of its inputs
  (`(1 | p | unit)` with `unit` an input); the raw label column is no longer
  passed to the Stan submodel, which reads its own index data. RKBRMI also
  aligns a field grouped by a label input with the parent's rows, so it can
  enter a formula offset.

## 0.2.184

- `brm_start` accepts top-level matrix parameters on their constrained scale
  on both RK and compiled Stan. Initialize `L ~ LKJCholesky(K, eta)` with
  `(; L=lower_factor)`, preserving its exact matrix shape. RK uses its native
  transform without compiling Stan. Unaddressed base values and caller-owned
  inputs are preserved, as for scalar, vector and component-local starts.

## 0.2.183

- Model views label every authored member of a joint response as response data,
  without exposing the synthetic joint operation as a model quantity.
- Component input tables distinguish positional and keyword arguments, required
  inputs and optional defaults. Defaults are shown as source, never evaluated.
- Unbound builders label potential data inputs without claiming that sampled
  names must be supplied as data; their role depends on binding.
- Callable documentation includes helpers nested in formula containers such as
  mixture-component lists, without executing those helpers.
- Helpers from modules with no documentation registry no longer crash a view.
- Requires HTMXObjects 0.1.60 for code-block PDF tagging without whitespace-only
  PAC Quality warnings, preserving complete source and syntax highlighting.
- Empty input inventories explain their absence. Component-instance and authored
  documentation headings use readable paths while retaining exact tuple paths in
  provenance. Unknown derived shapes explain the limits of inspection.

## 0.2.182

- Fresh-process recovery of adaptive `brm_smc_tune` pilots (`resume=partial`
  or `checkpoint_dir=dir, resume=true`) works for `RKBRMI` models whose laws
  are bound in the generated RK program module, such as `gmrf(...)` fields.
  Before, the checkpoint named that process-local module and a fresh process
  failed with `UndefVarError: ##RKEmittedModels#…`. **Breaking:** the RK backend
  now requires ReactiveKernelsPPL 0.1.98, which normalizes generated-module
  names in SMC checkpoint identities; raise an environment pinning an older
  ReactiveKernels commit to `b0ffcdc1` or a descendant. Checkpoints written
  with ReactiveKernelsPPL 0.1.97 or earlier are not migrated: resume them with
  their original versions or write a new initialization checkpoint.
- At this release, RK `main` from `8e67ee82` broke selective carried-window
  tuning (`coordinates=:auto`) with a `MethodError` in `_cell_joined_rows`, so
  BRM's test pin used `b0ffcdc1`. RK `df3eb8872` repaired the regression; the
  test pin now includes that repair through `db6bca825`.

## 0.2.181

- `brm_start` accepts `component_inits` on both backends, keyed by authored
  component call paths and local parameter names. Repeated and nested calls
  can set independent scalar, vector, simplex and correlation Cholesky starts
  on the constrained scale; RK uses its native layout without compiling Stan.
  `base=:prior_median` now visits component-local scalar priors recursively,
  resolves each call's bound inputs and preserves explicit-start precedence.
  Numeric bases retain every unaddressed value.


## 0.2.180

- `SBBRMI` and `RKBRMI` compose heterogeneous scalar `MixtureModel`
  components with known full-real continuous support, including custom
  function families with different argument counts. Each component retains
  its ordinary parameterization and backend mapping.
- RK preserves native component density graphs, including existing
  `_rk_observation_source!` providers, for dependency-aware scheduling,
  native Reverse gradients, pointwise likelihood and source replay.
  Stan preserves component predictive draws and membership outputs.
  Native RK mixture/custom-law predictive generation remains separate work.
- Requires StanBlocks 0.2.25, ReactiveKernels 0.1.81 and
  ReactiveKernelsPPL 0.1.94. Bounded or mixed-support heterogeneous components
  remain outside the supported mixture contract.

## 0.2.179

- `brm_model_view(model)` with HTMXObjects shows data/parameter roles and value
  ranks from the supplied declaration or prepared model. Unknown dimensions
  stay explicit; descriptor carriers retain their own constrained shapes and
  logical identities. Callable documentation and carrier details are accessible
  by click and keyboard. The view performs no fit or implicit backend preparation.
  The macro app and descriptor mount share this reusable view.
- Source, roles/ranks and callable documentation use eager tabs, retaining all
  content in Markdown/PDF and static HTML exports. Plate response labels reuse
  the compiler's cell observation metadata. Export acceptance exercises the
  standard HTMXObjects PDF and bundled-site exporters.
- Authored declaration docstrings use the shared `brm_documentation` records
  in the view, with formatted prose, exact paths and source provenance.
- Source tabs automatically include reachable BRM component definitions from
  `brm_components`, once per shared definition, with all call-instance paths.
  Complete PDF and static HTML exports include every nested definition.
- Component source and declaration details use the shared Julia source printer,
  preserving readable docstrings without exposing internal doc wrappers.
- The macro app's expression cards read `NamedColumn` parent values for their
  data/parameter styling, matching the current column representation.
- Prepared RK views use ReactiveKernelsPPL 0.1.89's read-only parameter metadata:
  constrained shapes, ragged element shapes and free-coordinate counts remain
  separate. Replays retain the build's binding provenance and show current
  parameter dimensions as unresolved when they share an earlier layout.
- Refresh the macro app's HTMXObjects dependency closure to 0.1.58 and its
  StanBlocks/WarmupHMC pins to versions compatible with the current BRM package.

## 0.2.178

- Added: explicit `unit_partition=:connected` for the NLME view and model,
  NLME fits, SVI, per-unit Laplace and joint starts. Structural likelihood
  supports join scientific subjects into complete inference units, retaining
  their original labels, coordinates and every covariance-family instance.
  The default `:subjects` keeps strict subject independence. Connected starts
  carry unit membership; named estimates restore scientific subject labels.
- Changed: SVI streaming retains the partition policy and refuses changed
  membership of a carried connected unit before updating. Complete unchanged
  units and wholly new units can continue.
- **Breaking:** SVI streaming checkpoints use format 2 with explicit
  `unit_partition`; serialize and reload with matching package versions.

- Changed: NLME unit likelihoods and gradients use one strict RK plate
  partition per unit. Preparation checks structural coordinate ownership,
  including dormant branches, and names nonlocal producers or foreign unit
  effects. Sparse curvature retains individual cell supports without numerical
  probing or gradient-based pruning; repeated observations share one support
  during pattern assembly instead of accumulating duplicate coordinate pairs.
  Conditional subsets evaluate only their requested units; full-cohort and
  population-gradient calls retain batching.
- Changed: a one-unit value or gradient writes θ, σ and the unit's η into a
  dense work point owned by its query or plan, instead of an overlay that RK
  copied into a full packed vector on every call, so one unit's cost and
  allocations no longer grow with the number of units.
  `brm_nlme_loglikelihood_and_gradient`, which returns only the η gradient,
  differentiates only the unit's own effects (RK `shared=false`).
- Changed: NLME cell, partition and gradient queries declare their local
  parameter ownership so RK/PPL can cache shared producers before strict
  lowering. Correlated grouped HSGP values remain shared; local coordinates
  retain their structural checks. Shared-coordinate changes refresh the cache.
- Changed: separated CAR fields expose their shared values through row-local
  graph computations, preserving their law, coordinates, inverse and Jacobian.
- Changed: `cdar(...; cor=C)` emits its fixed correlation factor as a sparse
  matrix, so a subject reads only the innovation groups its factor rows store.
- Compatibility: ReactiveKernels 0.1.77 / ReactiveKernelsPPL 0.1.85 preserve
  sparse factors, stratified group reads, grouped HSGP row forms and shared
  plate computations across several observations in one unit partition.
- Compatibility: the strict partitions need ReactiveKernels 0.1.51 and
  ReactiveKernelsPPL 0.1.54 or later, within the new 0.1.77 / 0.1.85
  floor. Scalar inference preserves ordinary indexed predictor expressions
  under strict partitioning, and nested data-only helpers inside sampled
  expressions, such as a lower-bounded shares completion's
  `lower=lo[x_shares_free]`, keep their shapes through strict cell and
  partition preparation. Strict queries also preserve local scan captures,
  grouped-field row reductions and censored ragged factors. Shared-prefix
  binding includes freshly emitted helpers and preserves local reads from
  custom packed vectors. Unit gradients use ordinary Enzyme Reverse, with the
  test bootstrap's Enzyme dogfood pin, which contains `68ed90fe`'s repair for
  matrix-window partition gradients on Julia 1.10.

## 0.2.177

- Require ReactiveKernels 0.1.82 to restore buffer reuse when batched readers
  evaluate vector-valued plate cells. Emitted and printed RK models retain
  live broadcast fusion after binding data, avoiding a temporary vector per
  cell and position.

## 0.2.176

- Applying an explicitly selected Laplace plan over a per-cell `gmrf` field
  and copying its target per chain preserve the direct target's coordinates,
  value and gradient. The dependency floor now includes ReactiveKernels
  0.1.70's supporting copy machinery; the ReactiveKernelsPPL floor is
  unchanged.
- The block importance diagnostic includes the `gmrf` precision prior in its
  weights. For an exactly Gaussian conditional, every proposed draw retains
  equal weight. This diagnostic does not change automatic eligibility:
  unrecognized plate-cell algebra still requires explicit integration.
- The count-field prior-median diagnostic fixture uses a declared log link,
  retaining its ESS assertions under structural automatic selection.

## 0.2.175

- Selecting several fixed-width vector cells preserves their collection
  semantics in ordinary helpers: `f(cells[indices])` can read each selected
  vector with `rows[t]`, including repeated and reordered indices. This works
  with observed responses and omitted-response prior generation. The
  StanBlocks floor and test pin advance to 0.2.26 for its ordinary view helpers.

## 0.2.174

- `LKJCholesky(K, eta)` accepts data-supplied scalar dimensions and
  concentrations in `SBBRMI` and `RKBRMI`, including reusable and nested
  `@brm function` components. RK source retains named inputs while coordinate
  bookkeeping uses their bound dimension. The RK backend requires
  ReactiveKernelsPPL 0.1.97 for data-supplied LKJ dimensions.

## 0.2.173

- Adaptive `brm_smc_tune` forwards nested Treebars progress, cooperative stop
  callbacks, `checkpoint_dir`, `resume` and `overwrite` for initial, prepared
  Laplace, cumulative-update and carried-window targets. Interrupted pilots
  return RKPPL's `SMCTuningPartial`; completed calls still return a production
  tuning schedule. Resume restores the active pilot and skips completed pilots
  after checking endpoint identities and configuration. Uses the RKPPL recoverable-pilot contract introduced in 0.1.91.
  Stops occur at safe boundaries rather than hard deadlines; active checkpoint
  draws can grow even though outer history and retained checkpoint files are bounded.

## 0.2.172

- `SBBRMI` preserves complete fixed-width vector cells in direct reads from
  another `@plate`. Collected and non-last indexed outputs retain their outer
  cell axis with observed responses and with responses omitted for prior
  draws. Scalar, varying-width vector and matrix cells retain their existing
  iteration behavior; model declarations and priors need no changes.

## 0.2.171

- `@brm function component(inputs...) … return value end` defines a reusable
  component for both StanBlocks and ReactiveKernels. Each `result ~ component(...)`
  call owns its local parameters and reads explicit shared inputs. Components
  support nested calls, array-valued results, prior/output inspection and
  changed-data replay. Existing short-form data-to-model builders retain their
  meaning. Returned row axes remain available to formula offsets and selective
  readers; internal plate cells must prove scalar values before flattening.
  `brm_components` exposes definition identity, source and each logical call path.

## 0.2.170

- **Authored declaration documentation:** ordinary Julia docstrings in BRM
  source survive binding, tuple expansion, model composition, source printing
  and replay. `brm_documentation` returns copied `BRMDocumentation` records
  with logical paths, raw Markdown, authored statements and file/line provenance,
  including declarations inside plates and scans. Documentation stays separate
  from executable operations and numerical model identity.
- `brm_documentation_markdown` and scientific model descriptions include the
  authored prose for HTML/PDF pipelines, without treating it as generated
  scientific coverage. Emitted RK artifacts retain the same records in their
  metadata.
- The RK source retains ordinary declaration and plate-local docstrings using
  the emitter's exact names; reusable definition wrappers remain intact during
  lowering and replay. This requires ReactiveKernelsPPL 0.1.93. Complete BRM
  records retain element-specific prior addresses when several coefficients
  share one emitted array declaration.

## 0.2.169

- `SBBRMI` now accepts an omitted `interval_censored(D; upper=hi)` response
  in the unchanged model. Retained bounds and family arguments determine the
  predictive shape; draws use the uncoarsened base law, with no interval
  likelihood or fabricated lower endpoints. Observed interval densities and
  predictor-side interval terms retain their semantics.
- A censored response may also omit its own endpoint: keep
  `y ~ censored(D; lower=y)` or `upper=y` unchanged and omit `y`. Only that
  endpoint disappears for prediction; independent retained bounds still clamp
  the draw. Observed CDF/CCDF evidence and missing-independent-bound validation
  are unchanged. Requires StanBlocks 0.2.24, now the package and
  test-environment minimum.

## 0.2.168

- `RKBRMI` accepts scalar `@plate` outputs in `offset(field)`, including
  non-last outputs and elementwise assignments over them. The offset reads
  the declared field with coefficient one, preserving selected-row queries
  and native reverse gradients. Vector-valued cells cannot establish row
  alignment merely by having the same flattened length.
- An explicit gather of an opaque helper's output, `field = whole[position]`,
  supplies the index vector's row axis to a model-value offset. The helper
  remains one graph value; its arguments and output length do not implicitly
  declare the consumer's rows.

## 0.2.167

- `RKBRMI` accepts mixture probabilities computed from linked or hierarchical
  predictors, including predictors used only in the weights. The ordinary
  value graph retains their coefficients, group effects and authored priors.
  Probability vectors may be shared or vary by observation; native density,
  Reverse gradients, pointwise likelihood and printed-source replay use the
  same normalized mixture. Requires ReactiveKernelsPPL 0.1.90.

## 0.2.166

- **Breaking: conservative automatic embedded Laplace.** `integrate=:auto`
  now requires recognized conditional log-concavity. Affine Normal rows retain
  exact integration with exact algebra; log-Poisson, logit-binomial/Bernoulli
  and log-NegativeBinomial2 rows with sampled shape retain the local ESS gate.
  Arbitrary plate cells and model-value observations stay sampled even if an
  ESS check at one point would pass. To retain a previously automatic cell
  partition, explicitly name its declarations/groupings in `integrate=(...)`
  after assessing the approximation. Supported explicit selections remain
  available, including effects on scale/shape. Automatic diagnostics now hold
  rejected dispersion terms sampled. All model factors remain in the target;
  no eligible terms gives the full sampled model. Structural concavity and
  passing local ESS do not certify Gaussian approximation accuracy.

## 0.2.165

- **Structure first, priors last:** `SBBRMI` accepts a cell-local prior after
  statements that read it, keeping the draw in its original plate. Prior
  dependencies are emitted before their readers; ordinary cell statements and
  scan steps retain their relative order. The authoring guide and executable
  examples cover scalar, vector, coefficient, scale and correlation priors,
  composed structural/prior builders, and complete printed-source replay.

## 0.2.164

- **Large `gmrf` fields under the sparse Laplace:** a warm value and gradient, at
  the prior medians, with one Normal field and one CPU, took 13 s at 202,500 states
  on 8 probes (was 93 s), and 134 s at 1,698,450 states on 4 probes. A component
  that is exactly one `gmrf` field now has a reference that sees the data, built at
  the prior medians, and the determinant takes one Lanczos recurrence per probe.
- **Lower fixed-probe noise:** `MatrixFreeLaplace(control_variate=true)`, the default,
  rebuilds a field's reference at each point and estimates only the difference from
  it. At 10,000 states and 8 probes the gradient's SD across probe seeds fell from
  about [9, 11, 14] to [2.2, 2.1, 1.6] at the same fixture, for a cost of about twice
  as much per probe. The value and gradient stay one fixed-probe function and its
  exact derivative. Correlated channels read at different places keep the plain
  estimator.
- **Fields read by the same rows** integrate through a reference that couples them
  (two at 20,000 states 10 s against 24 s exact; three at 30,000 states 17 s against
  83 s). Its control variate tracks only the fields' priors: a field's scale keeps
  the plain estimator's noise.
- **`brm_start(...; base=:prior_median)` and the Laplace default start** now read a
  prior with an inner call, such as `LogNormal(log(0.2), 0.5)`. Those coordinates
  used to keep the unit point, so such a model's starts change.
- **Breaking:** `MatrixFreeLaplace` no longer takes `logdet_step` or `logdet_extent`:
  remove them, there is no quadrature. `target.algebra.diagnostics` replaces
  `quadrature_nodes` with `gradient_rank` and adds `ritz`, `tracked_iterations` and
  `tracked_shift`. Matrix-free values change within their probe error, and a problem
  with a `gmrf` field prepares its reference at the prior medians rather than at zero
  coordinates, so an SMC checkpoint from an earlier version is refused.

## 0.2.163

- **Mesh `gmrf` densities at very short spatial lengths:** `RKBRMI` and `SBBRMI`
  no longer produce `NaN` from an overflowing intermediate inverse-squared
  length, such as `exp(-365)`. A rescaled sparse Matérn factor and normalized
  quadratic retain the same proper prior, including its normalizer and
  derivatives, without clipping lengths or changing their declared support.
  Representable tail densities remain finite; a log density below Float64's
  range evaluates to `-Inf`. The numerical precision operations and
  Stan prior RNG use the same scaling.

## 0.2.162

- `RKBRMI` of a model with an omitted response now samples what `SBBRMI` samples,
  so `brm_coordinate_transport` and `brm_nlme_joint_map` work for every partial
  fit of a shared `|ID|` block whose laws they cover.
  - A plate cell no longer keeps a predictor, margin, scale or cell latent that
    no kept likelihood reaches because a local or a reported indexed output
    still reads it (`loc = base[i] + …; z[i] = loc; y[i] ~ Normal(loc, s)`). A
    statement reading only what kept likelihoods reach and data stays, reported
    output included.
  - A shared block `SBBRMI` cannot split stays whole on RK too: Student-t,
    R2D2-derived or known scales, stratified `gr(g, by=b)` and blocks joining
    several grouping columns. This replaces the two refusals of an R2D2 block
    and of a joined block under an omitted response.
  - A long-format response omitted in a cell (`y[rows[i]] ~ …`) now plans, and an
    `effect(lp, …)` prior on a predictor only an omitted response reads no longer
    fails planning.
  - **Breaking:** on such a partial fit `RKBRMI` has fewer coordinates. Saved RK
    draws of the old layout do not fit it, and a cell output computed from what no
    kept likelihood reaches (`z[i]` above) is no longer in the RK program. Read
    it from `SBBRMI`'s generated quantities, or fit with the response bound.
    Fully observed programs and designs that omit a response the fit observed
    (`reprocess`) are unchanged.

## 0.2.161

- **A Laplace mode search no longer stops short of the mode on a stiff
  conditional:** the search stopped at a "rounding floor" whenever a plain
  Newton step's decrement was below 1e-8 and had stopped shrinking fourfold.
  Newton can converge that slowly far from the mode, on an exponential's slope
  or along a stiff curved valley, so the marginal came from a point that was not
  a mode, with no counter or warning. All three problems did this. A decrement
  now counts as at its floor only when the gradient no longer follows the Newton
  model; otherwise the search continues to `tol`, the floor, or `maxiter`, which
  scores `-Inf` and counts in `unconverged`. Log densities and gradients change
  at the points this affected: on one synthetic stiff fixture, values moved by
  0.58 and 0.16 nats and the integrated gradient fell from 7.3 and 1.4 to below
  1e-6. Values at five points of that fixture that had converged are identical.

## 0.2.160

- **`gmrf(...; neighbors=m)`, a space-time field bounded by its reads:** in place
  of `mesh=`, a nearest-neighbour (Vecchia) sparse precision with one state per
  channel at each distinct `(east, north, time)` the rows read. The covariance is
  the exact continuum Matérn × OU at those reads: no mesh boundary inflation, no
  resolution floor, no interpolation. The conditioning set is the approximation;
  channels stay exactly separable, and positions read at the same times keep the
  exact OU correlation across every gap. Same parameters, addresses and priors as
  the mesh form, on SBBRMI and RKBRMI. Frozen replay reads fitted pairs only. One
  model-scope field: not in `@plate` cells and not integrated by embedded Laplace.
  Adds a dependency on Bessels.jl.
- **A `gmrf` term with only default priors transpiles from any `mod`:** the mesh
  form named its submodel in the caller's module and failed with `Could not find
  _sb_gmrf`.
## 0.2.159

- **`RKBRMI`: a model-scope `gmrf` prior can read data.** `sd(field, gmrf(...))
  ~ Exponential(scale)` and a `length_scale` law failed at construction with
  `references unknown name scale`, naming the field's internal `sigma`, while
  `SBBRMI` accepted them. These laws now take what the 0.2.156 priors take: a
  numeric data scalar, an expression or element over numeric data fields, a
  literal assignment or a `name = constant(expr)`. The prior-median and Laplace
  default starts read the value, which stays in the fitted program: a design may
  omit the field or repeat its value, and one that changes it is refused unless
  `freeze_constants=false`.

## 0.2.158

- **Sparse Laplace cells that static Enzyme cannot take forward over reverse:**
  `brm_laplace_problem`, NLMEEstimation's `laplace_marginals_and_gradient` and so
  `check_protocol` no longer raise `EnzymeRuntimeActivityError` on such a `@plate`
  cell. The cell group moves to reverse over forward the first time a product
  raises that error, with a warning naming the group. Values are the same and the
  group allocates up to about twice as much. Any other error still propagates. A
  cell that reduces its data with `unique!(sort!(...))`, as a PK event reader's
  step lengths do, needs this before Enzyme dogfood `0ed41342`, which takes that
  cell forward over reverse itself.

## 0.2.157

- **NLME view of a single-level categorical:** `brm_nlme_view`, and with it
  `brm_nlme_model` and `brm_nlme_fit`, no longer raise ``internal: declaration
  `x` owns no packed coordinate`` on a model with a categorical term that
  observes one level, such as `log(s) ~ 1 + g` with `g` an integer column holding
  a single value. Any declaration the RK layout holds at zero length owns no
  coordinate, so the model has the partition, likelihoods and gradients of the
  same model without the term. The named estimates list the term with no levels
  (`g = []`), and that value starts the model again through `inits`.

## 0.2.156

- **`RKBRMI` random-effect and term priors can read data.** A formula-route
  prior such as `sd(:, p) ~ Exponential(prior_sd_scale)` failed at construction
  with `references unknown name prior_sd_scale`, naming an internal array, while
  `sigma ~ Exponential(prior_sd_scale)` and `SBBRMI` accepted it. Random-effect
  scale priors (including per-margin, truncated and stratified blocks), Student-t
  `ranef(:, id) ~ TDist(nu)` degrees of freedom, `hsgp` priors and an `r2d2`
  `reference_scale` now take a numeric data scalar, an expression or element over
  numeric data fields, a literal assignment (`rate = 1.7`) or a
  `name = constant(expr)`. `SBBRMI` still refuses a data `reference_scale`. Data
  of another type, such as a vector of labels, is refused naming the field.
- `gp`, `car`, `cdar` and `dar` priors, which otherwise take literals only, now
  take a numeric data scalar, an element of a data vector or a
  `name = constant(expr)` as its number. `dar`'s scale prior stays `Normal`.
- These values stay in the fitted program, as a scalar parameter's prior does. A
  design may omit the field or repeat its value; one that changes it fails
  `reprocess`'s program check unless `freeze_constants=false`, and no design binds
  it. Value-route models (`@plate` cells and assignments reading predictors) still
  bind these scalars as before.

## 0.2.155

- **In-cell `MvNormal` on `SBBRMI`:** a `@plate` cell may observe its slice
  jointly, `y[rows[i]] ~ MvNormal(location, covariance)`, with the covariance
  computed in the cell, inline or bound to a local. It lowers to the BRM-owned
  family `brm_mvnormal`, which is Stan's `multi_normal` with log density 0 for
  an empty slice, as in Julia. The pointwise log likelihood is one value per
  cell and the predictive draw is the slice. Only the two-argument constructor
  is accepted in a cell. `RKBRMI` already had this since 0.2.86, and both
  backends now give the same density and gradient.
- **`Diagonal(v)` and `diagm(v)` on `SBBRMI`:** both lower to `diag_matrix(v)`,
  in a cell and in a model-scope expression.

## 0.2.154

- **A replay refuses a changed scalar a prior reads by name:** `reprocess`,
  `RKBRMI(brmi, state)` and `rk_design_binder` accepted a design holding another
  value of a numeric scalar the program reads by name, such as `s` in
  `sd(:, p) ~ Exponential(s)` over a `@plate` model, and evaluated the new prior.
  They now raise "changes the fitted RK program", naming the field, as they
  already did for a scalar the program holds as a literal. This covers every
  sampled parameter's law, a `@plate` cell latent's included, and a scalar read
  through an assignment. A scalar only a cell's values or observations read
  stays a design input. `freeze_constants=false` still rebuilds with the new
  prior.
- **`rk_design_binder` refuses what `reprocess` refuses for held scalars:** after
  the first design of a kind, a design holding another value of a scalar the
  program holds as a literal was accepted and the value ignored. It now replays
  in full, which refuses it. An input read only by `constant(...)` still keeps
  its fitted value.
- **A data-free replay supplies an omitted scalar a `@plate` cell reads:**
  `RKBRMI(builder(design), state)` on a design without such a scalar raised a
  lowering error, because the builder had declared no data field for it. It now
  takes the fitted value, as every other replay of an omitted scalar does.

## 0.2.153

- **The sparse Laplace compiles each `@plate` cell's Hessian block at a bounded
  Enzyme batch width.** A cell's block used to compile one batch over all its
  integrated coordinates, and that compile grows faster than the batch: a cell
  integrating 121 coordinates had not compiled after 2 h 37 min. Cells now
  compile batches of 4 directions and take as many as they need, so preparation
  no longer depends on how many coordinates a cell integrates. Values and
  gradients are unchanged.
- **`brm_laplace_plan` and `brm_laplace_problem` take `progress`:** a Treebars
  node or a backend symbol such as `:state`. It reports the width screening, the
  importance diagnostic and each observation, with a node naming a Hessian
  block's size for the time Enzyme compiles it. `brm_laplace_problem` accepts it
  only with `integrate`, and raises otherwise.

## 0.2.152

- **Fix:** on RKBRMI, `addprop` over a plate output at model scope reads the
  plate's rows again, assigned first (`scales = addprop(reads, a, b)`) or written
  in the law. Since 0.2.125 it received one array per cell, so preparing the model
  worked and evaluating it raised `MethodError: no method matching
  ^(::Vector{Float64}, ::Int64)`. An authored whole-value helper still receives
  one value per cell.

## 0.2.151

- **Periodic `hsgp` under strict type stability:** `NLMEEstimation.check_protocol`
  on a model with `hsgp(x; cov=:periodic, period=...)` no longer raises
  `TypeInstabilityError` in a project that sets ReactiveKernels'
  `type_stability = :error`, at any `k`. The harmonics, and every value computed
  from them, are unchanged.

## 0.2.150

- **`rk_draw_values` reads a `@plate` output per cell:** a draw's value has one
  entry per cell in the cell's own shape (a number, a vector or a matrix), as
  the model reads it, so `value[t][h]` is cell `t`'s entry `h`.
- **`rk_draw_tree(rk, U, names)` labels a `@plate` output by cell:** `:draw`,
  `:cell`, then `:element` for a vector cell or `:row` × `:column` for a matrix
  cell.
- **Breaking:** for vector and matrix cells, `value[i]` was the `i`-th entry of
  the concatenation and is now cell `i`. `reduce(vcat, value)` gives the
  previous vector for vector cells. Number cells hold the same values, and
  their axis in `rk_draw_tree(rk, U, names)` is now `:cell` instead of
  `:element`. `rk_draw_tree(values)` on an `rk_draw_values` result now raises
  for vector and matrix cells, because it sees only shapes; use
  `rk_draw_tree(rk, U, names)`. A raw ReactiveKernels query of the output's name
  and `brm_cut_family((:conc,), …)` keep the concatenated value.

## 0.2.149

- **Prior-median starts of native fields:** `brm_start(rk, inits;
  base=:prior_median)` and `brm_start(sb, model, inits; base=:prior_median)` no
  longer raise on a model-scope `gmrf` term. Its SD and both lengths start at
  their prior medians, the default `LogNormal(0, 1)` included; a known
  hyperparameter stays known, `term_inits` wins, and the field keeps its neutral
  coordinates.
- **Laplace default start of native fields:** the default population point of
  `brm_laplace_plan`, `brm_laplace_mode` and the ladder now takes the same
  medians for those hyperparameters instead of holding them at one. A model with
  a `gmrf` term can therefore start somewhere else than under 0.2.148.

## 0.2.148

- `rk_design_binder` keeps its cached lowering for a design that omits a numeric
  scalar the program reads as data, such as the argument of a correlated block's
  `sd(:, p) ~ Exponential(scale)`. The design takes the fit's value, as on
  `reprocess`. It used to replay every design of that kind in full, on a training
  fit and on a data-free `RKBRMI(builder(design), state)` alike.
- **Fix:** when a design held another column equal by value to such an omitted
  scalar, the binder read the scalar from that column, so a later design that
  changed the column silently changed the scalar. A later design now binds the
  fit's value, the same as `reprocess`.

## 0.2.147

- `brm_laplace_problem`'s conditional modes are found by continuation from
  the prior, in all three problems (sparse, structured and whole-model). Every
  evaluation starts the integrated effects at their prior's mode and follows
  each unit's mode while the likelihood's weight rises from 0 to 1 in 10
  stages. The marginal is evaluated at the mode connected to the prior's mode:
  it still does not depend on earlier evaluations, and as the population
  parameters vary it changes only where that mode ceases to exist. Before, a
  search from zero effects with the full likelihood could reach a different
  mode of a multimodal conditional at points millionths apart, so the marginal
  jumped and an outer gradient sampler saw a discontinuous target.
  Log-concave units and sparse components (closed-form rows with no effect on
  a second parameter, no cells) take one stage; their values and gradients
  are unchanged. `maxiter` now applies per stage.
- `target.folds` counts evaluations in which a unit's followed mode needed a
  modified Newton step after the first stage (the mode ceased to exist on the
  way; the marginal can jump near such points). The sparse problem's
  `target.search` records the last evaluation's stages, Newton steps,
  shifted steps per stage, largest shift, refused full Newton steps
  (`backtracks`), final decrements and `stop` reason (`:tol`, or `:floor` for
  the rounding floor) per component.
- The sparse problem damps each component's Newton step by its own shift
  where its curvature is not positive definite, in exact and matrix-free
  algebra. Before, one shift served all components, and a component damped by
  another's curvature could stop early on its rounding-floor rule, about
  1e-4 nats from its mode, with a gradient error of the same order. The
  rounding-floor stop now applies only to plain Newton steps, in all three
  problems.

## 0.2.146

- **`brm_svi_fit` and `brm_svi_resume` evaluate a batch on several tasks:**
  `threads` (default `Threads.nthreads()`, capped at the batch size) divides an
  iteration's unit terms and the units' factor steps over that many tasks, each
  with its own compact cell samplers and buffers, as `brm_two_stage_fit` does.
  A run does not depend on it: its draws stay on the one `rng`, in batch order,
  and the units' results are summed in batch order, so the ELBO, the gradients,
  the factors, the checkpoints and the draws are the same to the last bit at any
  `threads`, and a resume may use another count. `fit.diagnostics.threads` records
  the tasks a call used. Above one task the fit needs Enzyme's concurrent-GC repair
  (dogfood from `72d5d25`): without it an explicit `threads` above one is refused,
  naming `threads = 1`, and the default stays at one.
  **Behavior:** with that repair, a process started with several threads now uses
  them by default, and prepares a copy of the cell samplers per task before the first
  iteration; pass `threads = 1` to keep one. `laplace=GaussianBlockLaplace()` refuses
  `threads`: its updates evaluate the whole window.
- **The minibatch fit holds BLAS at one thread** while it optimizes and draws, at any
  `threads`, and restores the count afterwards. A process running with more BLAS
  threads may see different last bits than before, and no longer depends on that
  count, including when a run resumes in a new process.

## 0.2.145

- **Per-cell fields in the sparse embedded Laplace:** a `gmrf` formula inside
  `@plate for p in groups(g)` is integrated per cell by
  `brm_laplace_problem(rk; integrate=(declaration,))`, exact for Normal rows, with each cell's strict observation footprint (its
  rows read only its own field). A cell's row reads are emitted as one dotted
  per-row read over the plate's shared mesh locator, which ReactiveKernels
  prepares at the cell's rows.
- **Breaking:** requires ReactiveKernels 0.1.67 and ReactiveKernelsPPL 0.1.76.

## 0.2.144

- **Native space-time fields:** `field ~ 0 + gmrf((east, north), time[, channel];
  mesh=(vertices=xy, cells=triangles)[, cor=Omega])` is a sparse-precision
  Gaussian Markov random field: a mass-lumped finite-element Matérn (ν = 1)
  field on a triangular mesh, stationary Ornstein–Uhlenbeck evolution over the
  fitted times (exact transitions over irregular gaps), and an optional
  channel correlation (`cor=` a known correlation matrix or an
  `LKJCholesky` declaration). Each row reads three mesh vertices at its own
  time and channel. Its normalized prior keeps the determinants that depend
  on the learned SD, spatial length, temporal length and channel factor. The
  term's addresses are `sd(field, gmrf(...))` and
  `length_scale(field, gmrf(...), space|time)`; `= value` holds one fixed.
  The spatial length ℓ_s has κ = √2/ℓ_s, so the practical range is 2ℓ_s.
  Supported on SBBRMI and RKBRMI with density, gradient, coordinate-transport
  and fitted-state parity, frozen replay of the fitted mesh, times and
  channels, and scientific descriptions.
- **Independent fields in plate cells:** a `gmrf` formula inside
  `@plate for p in groups(g)` gives each cell its own field on that cell's
  fitted times and channels, with the cell's own term hyperparameters and
  priors that may read cell-local or model-scope values. On SBBRMI cell
  declarations are `local` (StanBlocks 0.2.20), so caller data of the same
  name never turns a cell prior into an observation. On RKBRMI the cell
  formula is `0 + gmrf(...)` alone, a cell-local `LKJCholesky` correlation is
  not lowered, and replay keeps the fit's cells.
- **Sparse embedded Laplace over a model-scope field:**
  `brm_laplace_problem(rk; integrate=(declaration,))` and
  `brm_laplace_plan(rk; integrate=:auto)` integrate a model-scope `gmrf`
  field (exact for Normal rows), with its precision moving with the lengths
  and channel factor. `brm_laplace_problem(rk; integrate=plan)` applies a
  plan to such a target, and `deepcopy` gives each chain its own copy.
  Integrating per-cell fields waits on a ReactiveKernels fix (snag
  `prepare-strict-o-332ad6b9`). No large-field performance is claimed:
  measured cost grows superlinearly with the state dimension under both exact
  and matrix-free algebra.
- **Breaking:** requires StanBlocks 0.2.20, ReactiveKernels 0.1.65 and
  ReactiveKernelsPPL 0.1.74 (deep copies of prepared queries whose generated
  programs hold modules, as a `gmrf` field's do).

## 0.2.143

- A sparse embedded Laplace target (`brm_laplace_problem(...; integrate)`)
  whose log density is finite and whose conditional modes all converged, but
  whose gradient is not, now reports it: the new counter `nonfinite_gradient`
  counts such evaluations, and a warning (at most three) names the population
  point, how many population coordinates are nonfinite and the first nonfinite
  term, for example "the third derivative of cell 1 of `y`". The gradient
  itself is unchanged, so SMC still raises `SMCNonfiniteError` there and HMC
  still rejects the step. Such a gradient needs a derivative the mode search
  does not: typically a likelihood's third derivative that automatic
  differentiation cannot represent in Float64 although the value and curvature
  are finite. One known source is nested Enzyme Forward derivatives through
  `log` of a value below about 1.5e-154, for example `log(erfc(t))` for `t`
  above about 18.5 (snag `laplace-gradient-db992ae0`).
- Matrix-free components (`solver = :matrixfree`, or `:auto` above 1,024
  coordinates) give a nonfinite solution for a nonfinite right-hand side, as
  exact algebra does, instead of raising "conditional solve failed".

## 0.2.142

- SVI runs can stop after any completed iteration and continue on
  the same model and data exactly as if they had not stopped:
  `brm_svi_resume([save,] model, checkpoint; stop_after, checkpoint_every,
  ndraws, progress)` continues a `BRMSVIOptimizerState` (or a fit result) to
  the same iterates, random stream, ELBO trace, stopping decision, polishing
  average and draws. `brm_svi_optimizer_checkpoint(fit)` copies the state; it
  holds the raw factors, global Adam moments, random stream, iteration,
  stopping and polishing state, controls, a window fit's streaming carry and
  the target's identity, but no observations or compiled model. Resume refuses
  a changed program, callables, bound data, frozen preprocessing, coordinates,
  groupings, subject coordinates or fixed shared values before any step.
- `brm_svi_fit` and window fits `brm_svi_fit(previous, x_new)` take
  `stop_after` (iterations in this call) and an optional first argument
  `save`, called with a checkpoint every `checkpoint_every` iterations
  (default once per window), when the call stops, and before a Treebars
  interrupt propagates. Diagnostics add `finished` and `optimizer`.
- The returned draws (and a GaussianBlockLaplace carry) come from a copy of
  the run's stream: their values are unchanged, but they no longer advance the
  caller's `rng` or `draw_rng`, and a stopped run's intermediate draws do not
  change its continuation.
- `laplace=GaussianBlockLaplace()` runs stop and resume the same way: the
  state holds the global factor, Adam, the averaging window, the random and
  draw streams, and the call counts and numerical records, so a continued
  run's draws, carry and diagnostics equal the uninterrupted run's. A stopped
  run's result averages the iterates of its window so far
  (`stop_reason=:stopped`). `save` defaults to every 50 updates.
- `brm_svi_checkpoint` remains the streaming carry for a new, disjoint window.
- `BRM SMC` checkpoints identify their bindings through a shared helper; the
  identities are unchanged, so existing SMC checkpoints still resume.

## 0.2.141

- Strict local cell queries and sparse Laplace planning support a plate
  selecting rows from another plate's array-valued output, including outputs
  built from shared correlated random effects.
- **Breaking:** the RK backend requires ReactiveKernels 0.1.62 or later.
  Update older pinned RK environments; the test bootstrap selects the
  producer-plate locality repair.

## 0.2.140

- Carried RK SMC windows accept `coordinates=:auto`: particles contain only
  old coordinates required by the new likelihood or fresh priors, plus fresh
  coordinates. Data-driven declared-vector extents can grow while fitted
  preprocessing and existing coordinate meanings stay fixed. RKPPL counts
  fresh priors and their transform Jacobians once and replaces old priors
  with the carried Gaussian.
- `brm_smc_coordinates` describes compact and full-joint coordinate orders;
  `brm_smc_recover` samples omitted coordinates from their carried conditional
  distribution. A completed selective fit carries a flattened bounded-rank
  Gaussian into the next window. Unread coordinates may change marginally
  through correlation; this remains assumed-density inference. Selective
  tuning and checkpoint replay use the same compact coordinate order.
- `brm_transform_constants` reads saved transform anchors on data-free RK
  replay, matching the frozen values applied by the graph.
- Requires ReactiveKernels 0.1.61, ReactiveKernelsPPL 0.1.70 and WarmupHMC
  0.2.11. Existing full-frame windows remain the default.

## 0.2.139

- Adaptive centering and centered prediction replay use the compiler's
  physical random-effect scales when their declarations have a nonzero
  lower bound or a finite upper bound. Fully centered coordinates therefore
  retain the declared covariance, including scales with data-dependent bounds.

## 0.2.138

- `rk_design_binder` reuses its lowered program when HSGP axes, grouping
  keys or validation columns are data-only model assignments. Validation reads
  those definitions from the bound graph, including values folded during
  preparation. Masked HSGPs can read a data-only axis without defining it twice.

## 0.2.137

- `NLMEEstimation.provides_laplace_gradient(::BRMNLMEModel)` returns `false`
  when RK refuses row-local sparse Laplace factors, allowing ordinary protocol
  checks and SAEM to proceed. The structural refusal is cached; explicit
  integration still throws its original diagnostic, and unrelated errors
  continue to propagate.

## 0.2.136

- RK interval-censored Normal responses retain finite log likelihoods and
  native Enzyme Reverse gradients in both extreme tails, verified through
  400 standard deviations against independent high-precision values and
  location/log-scale derivatives.
- **Breaking:** the RK backend requires ReactiveKernelsPPL 0.1.60 or later
  (and its ReactiveKernelsDistributionKernels 0.1.1 floor). Update older
  pinned RK environments; the test bootstrap selects the delivered repair.

## 0.2.135

- Power-scaling sensitivity now uses PowerScaling.jl 0.1.0 and its PSIS.jl
  implementation. `brm_powerscale_inputs` retains BRM's model assembly;
  `brm_powerscale_sensitivity` delegates the summary and accepts `reff`.
  `BRMPowerscaleSensitivity` is an alias for PowerScaling's summary type,
  preserving its fields and numerical table contents; printing uses
  PowerScaling's diagnostic labels and formatting.
- **Breaking:** the generic `brm_psis_weights`, `brm_cjs_dist` and
  `brm_powerscale_weights` exports are removed. Use `PSIS.psis`,
  `PowerScaling.cjs_dist` and `PowerScaling.powerscale_weights` directly.
  PowerScaling is pinned by URL and revision until registered; the test
  bootstrap and Docs installation supply that revision on Julia 1.10.

## 0.2.134

- Data-free RK fitted states retain numeric scalar inputs used by priors and
  `constant(...)`, so prediction designs can omit them. Retained-fit replay
  also supplies omitted numeric scalars. Changed prior arguments still fail
  the fitted-program check; constants keep their fitted values. Re-export,
  serialization and design binders preserve this behavior without retaining
  training-row arrays (snag `rk-fitted-state-56bb407b`).
- **Breaking:** `BRMFittedState` now uses format 2. Re-export persisted states
  from their training fits after upgrading.

## 0.2.133

- `brm_output_tree` preserves observation coordinates through pointwise
  assignments that combine row outputs with scalar model constants or scalar
  data inputs, including aliases and chained transforms. Array constants still
  require their own axis semantics; equal length alone does not label them.

## 0.2.132

- Plans retain their conditional numerical policy when reused or automatically
  replanned. `brm_ladder_fit` accepts the same solver and matrix-free options;
  continuation keeps its existing target's policy.
- Outer SMC identities retain the operator policy, fixed probes and sparse
  reference values. Checkpoint replay rejects a different finite target;
  scratch buffers and evaluation diagnostics do not change its identity.

- `brm_laplace_problem(...; integrate, solver=:auto)` selects exact algebra
  for connected components through 1,024 coordinates and iterative conditional
  algebra for larger components. `solver=:exact` retains the previous sparse-factor
  path; `solver=:matrixfree` forces iterative algebra. `MatrixFreeLaplace`
  sets the component bound, retained probe seed, solve caps and quadrature.
- The large-component determinant is a reproducible fixed-probe rational
  approximation. Its gradient differentiates that same approximation,
  including the nonlinear conditional mode and sum-factored observations.
  A fixed bounded-fill LDL reference conditions the solves and determinant;
  its relative diagonal ridge affects only that numerical reference. No
  unbounded sparse factor or dense covariance is formed. Numerical convergence
  and probe variability remain distinct from Laplace approximation error.
- Component densities use compensated summation on the operator path, so
  accumulated rounding over large fields does not hide the final Newton gain
  from the line search. Acceptance and convergence tolerances are unchanged.
- **Breaking:** large Gaussian components now also have numerical determinant
  approximation error under the default `solver=:auto`. Use `solver=:exact`
  to reproduce the previous determinant algebra. Small components retain
  exact algebra. This does not alter the authored statistical model.

## 0.2.131

- Label ragged response draws in `brm_output_tree` and `brm_predictive_tree`
  with flat observation positions, retaining the existing backing arrays and
  separate chains. Aggregate log likelihoods have one position per group;
  predictive outputs have one per element, with group boundaries in `segments`.

## 0.2.130

- Outer SMC accepts prepared RK-backed generic, structured and sparse embedded
  Laplace problems, including plans with zero integrated terms. Fit, independent
  pilot tuning, comparison, cumulative prepared-target updates and checkpoint
  replay reuse RKPPL 0.1.57's supplied-gradient adapter with independent mutable
  workspaces. Identities include approximation and solver settings, coordinate
  order, frozen preprocessing and exact data.
- Sparse Laplace preparation accepts fixed random-effect scales without
  trying to find sampled coordinates for their known values.
- `brm_laplace_draws(fit::BRMSMCFit; conditional, rng)` completes a finished
  marginal cloud and returns its outer weights alongside full packed draws.
  Conditional importance resampling does not correct the outer approximation.
- **Breaking:** ladder rung 5b is named `population_sampling` (formerly
  `population_hmc`). It accepts a completed SMC fit, explicitly resamples its
  outer weights, and forwards `conditional` to effect completion. Its `method`
  is `:smc` or `:callback`. A Laplace-only callback requires `upto=5`; rung 6
  still needs a sampler for the full-model target.

## 0.2.129

- `brm_output_tree` labels random-effect standardized draws and centered
  effects with fitted levels and coefficient margins, including flattened
  and stratified carriers. Scales, correlation factors and Student-t mixing
  weights carry their corresponding margin, stratum or level coordinates.
  These outputs use fitted coordinate order regardless of the caller's name
  order and retain views into the supplied draws. Unequal per-chain inputs
  work with `TreeActualArray` for parameter-wise convergence diagnostics.
- Per-row block contributions and model-scope assignments using elementary
  pointwise operations on row outputs and scalars carry `:observation`,
  including chained assignments. Equal vector lengths alone do not establish
  observation coordinates.

## 0.2.128

- Sparse embedded Laplace accepts declared independent Gaussian vectors such
  as `field[1:n] .~ Normal.(mean, scale)`, automatically or by declaration name.
  Fixed and outer-dependent means/scales retain their prior normalization,
  diagonal precision and marginal gradients in the authored coordinates.
  Width screening samples whole vectors before derivative preparation;
  nonlinear observations retain the per-coordinate importance diagnostic.
  A vector supplying another Gaussian law's parameters stays sampled.
  Non-Gaussian, constrained and correlated vector priors are not admitted
  (snag `laplace-integrat-61a058f1`).

## 0.2.127

- Carried SMC posteriors now retain their identity across defensive copies
  and serialization round trips, including layouts with dictionary aliases.
  Window updates, pilot tuning, checkpoints and filter calibration still
  reject changed posterior values or frozen preprocessing. Identities hash
  record values rather than dictionary traversal, object sharing or padding.
  Persisted carries and window checkpoints require matching package versions;
  regenerate them from the completed fit when upgrading to this identity format.

## 0.2.126

- Added optional TreeArrays twins for output, random-effect, predictive and
  conditional draws, plus `rk_draw_tree`. They label existing arrays or views
  with descriptor coefficients, group levels and margins, observation positions,
  or actual prediction-grid values. Per-chain matrices retain an outer chain
  axis, including unequal chain lengths and ragged random-effect blocks.
- Stored output and random-effect carriers are viewed without copying their
  draw values; quantities that need computation use the existing extraction
  and simulation paths. Existing array APIs retain owned array results. Axes
  without known coordinates raise an error naming the output.

## 0.2.125

- RKBRMI passes a plate's original cell values to model-scope whole-value
  helpers, including matrix and higher-dimensional array cells. Positional
  and keyword arguments, helpers in likelihood expressions, and non-last
  indexed outputs preserve the inner axes of each cell. Per-row arithmetic
  and direct observation arguments retain their existing flattened layout
  (snag `rkbrmi-model-sco-bcc72190`).
- Function-valued arguments interpolated into `brm` source now emit named
  callable bindings, so higher-order reductions such as `sum($sum, columns)`
  retain ordinary Julia semantics and survive printed-source replay.

## 0.2.124

- Added `brm_smc_carry` and carried-posterior `brm_smc_update` for bounded
  windows of new observations. Frozen preprocessing, source identities and
  the owned Gaussian summary survive checkpoints without old training rows.
  `basis=:fit` delegates bounded correlation and moment fitting to RKPPL and
  WarmupHMC; independent pilots continue to tune fixed mutation kernels,
  with `reference_inflation` forwarded for learned window proposals.
- Added `brm_filter(fit; learn=true, ...)` and `brm_filter_tune` for static
  parameter ensembles with bounded-window replenishment and rejuvenation.
  Selected calibration drops historical latent coordinates. A state-only
  warmed ordinary filter can transfer its finite-state pool and clocks.
- Streaming carries are Gaussian assumed-density approximations. Filter
  boundaries additionally discard parameter correlations and parameter–state
  dependence. Checkpoints support exact continuation of that approximation,
  not exact full-history inference. Requires RKPPL 0.1.55 and WarmupHMC 0.2.10.

## 0.2.123

- Require RK 0.1.52 / RKPPL 0.1.55 for sum recognition through guarded
  gathered observations; tests pin landed RK `5e9d2d03818ba5c8ef7d6d068fef42101f902d0e`.

- Sparse Laplace plans screen structural cell footprints before preparing
  derivatives. `max_cell_width=128` bounds integrated coordinates per ordinary
  cell or local sum-factor block. Overwide cells sample whole unforced latent
  terms in stable order, retaining every likelihood and prior; forced choices
  that exceed the bound raise with the observation, cell and contributing terms.
  Plans report the triggering cells and final integrated/sampled dimensions.
- Sparse patterns deduplicate footprints before pair enumeration, union directly
  into CSC columns, and omit the per-cell quadratic nonzero-index map. Sum
  factors prepare Hessian directions only for integrated coordinates and outer
  sum outputs, while retaining all sampled-coordinate gradients.
- A plan admitting no latent terms now supplies the full model's density,
  gradient, draws and fitting workflow. The ladder reports and skips its dense
  population-curvature diagnostic above 128 coordinates, while retaining HMC.

## 0.2.122

- A `brm_laplace_plan` retains its prepared sparse problem. Building a target
  from that plan on the same backend and automatic-differentiation
  configuration copies the prepared workspaces instead of preparing every
  observation again. Plans that admit only some candidate terms restrict the
  prepared row, plate-cell and sum factors to those terms. Repeated targets
  keep independent mutable state and honor their own solver tolerances.

## 0.2.121

- `brm_smc_tune` forwards `reference_inflation`, added in RKPPL 0.1.47. Its learned
  reference (`pilot=:adaptive, reference=:pilot`) now fits the retained pilot
  draws' spread in the learned basis times that factor (default 2) instead of
  the pilot's local mutation scale, which under-dispersed the population
  coordinates of hierarchies (ReactiveKernels snag learned-smc-refe-cc5677a1).
  Stage summaries carry `reference_sd` and `coordinate_sd`. The test environment
  retains the current RK 0.1.51 / RKPPL 0.1.53 pins. The hierarchy regression
  verifies the reference repair while retaining the known population-intercept
  spread deficit; wider references alone do not establish posterior accuracy.

## 0.2.120

- Require ReactiveKernels 0.1.51 and ReactiveKernelsPPL 0.1.53 for selected-row
  lowering through scalar plate collectors and broadcast observation
  locations. The compiler preserves type information through scalar helpers
  and skips inactive guarded capture indices, so strict cell queries and
  NLME preparation can retain local reads through those collectors.

## 0.2.119

- Sparse embedded Laplace retains model-scope observations of derived values,
  including gathered nonlinear count predictors, using compact observation
  factors, including emitted missing-value completion density corrections.
  Automatic plans gate terms read by these observations with the same
  importance diagnostic as plate cells. Factor selections use structural
  coordinate footprints, including dependencies inactive at the initial point
  (snag sparse-automatic-1de1001a).
- Ragged-row helpers specialize on their axis arity, so factor preparation
  retains type stability for wide predictors with mixed column types.
- An observation's cells share one set of Hessian-vector direction buffers
  that the evaluation sets per cell, instead of `K × m` floats stored per
  cell: a Gemeinde-level observation's cells no longer cost tens of
  gigabytes to prepare.

## 0.2.118

- Plate cells read model-scope computed arrays directly, including transforms
  of formula predictors and assignments that gather or concatenate values.
  SBBRMI and RKBRMI preserve the computed array's own axis and dependencies;
  a derived array can also supply the plate range without a raw-data input.

## 0.2.117

- `brm_svi_fit(...; laplace=GaussianBlockLaplace())` jointly integrates
  Gaussian population coefficients, unit effects and shared coordinate
  multigroup HSGP weights inside a variational target. Structural eligibility
  currently requires affine Gaussian observations. RK/Enzyme derivatives and
  capped Krylov operations avoid dense curvature over the growing latent
  block. Each update evaluates the entire current window; optimization uses
  a fixed update budget and explicitly leaves convergence unassessed.
- `BRMSVILaplaceState` checkpoints retain frozen preprocessing and a fitted
  common Gaussian factor across globals, fields and unit blocks. Continuation
  supports new, absent and returning units with fixed coordinate identities.
  The projection adds Monte Carlo, shrinkage and residual-dependence error;
  checkpoint copying and serialization grow with retained units. Ordinary
  SVI checkpoints cannot be converted to this representation.

## 0.2.116

- A plate may select another plate's complete vector-valued output through
  an index on its own axis, such as `path[which[i]][positions[i]]`. RK and
  Stan preserve the source cell before selecting its entries, for data-only
  and parameter-dependent outputs, including non-last outputs. The plates
  may have different cell counts and several readers may share one cell.
  Captured outputs also retain their producer dependencies when model
  fragments are composed with the reader first.

## 0.2.115

- RK frozen replay accepts changing group labels for coordinate multigroup
  HSGPs (`hsgp(t; by=g, cor=multigroup((x,y), ...))`). Fitted-state export
  freezes the temporal basis, spatial grid and default spatial-scale prior;
  replay maps current level coordinates onto the same shared weights without
  retaining observation rows. Known labels must keep their fitted locations,
  and new locations must lie inside the fitted spatial region. Per-level
  hyperparameter effects and projections still refuse group resampling.

## 0.2.114

- Plate cells retain dependencies on captured model values, including whole
  vectors. Composed models emit those declarations before the cells that read
  them, even when the captured values depend on later parameter declarations.
  Cell-local bindings do not create dependencies on same-named model values.

## 0.2.113

- RK grouped HSGPs accept `iso=false`, retaining one shared length scale per
  axis, declared priors and bounds, and the grouping's sampled or known
  correlation. The same coordinates support Stan transport, term starts,
  shared value readers and frozen replay.

## 0.2.112

- Added RK-only `brm_smc_compare` and `brm_smc_runs`: agreement statistics
  between independent completed SMC fits of the same model and data, per
  unconstrained coordinate (run means and SDs, pooled mean and SD, the largest
  mean difference and the SD-ratio range in pooled-SD units, the worst
  coordinate) and pooled log-evidence estimates with their spread, plus each
  run's surviving lineages, stages, evaluations and divergences. Fits of
  different identities or incomplete fits are refused. `brm_smc_runs` fits
  one bridge per seed with shared settings and returns the fits with their
  comparison. Descriptive, not an acceptance gate.

## 0.2.111

- Plate cells read declared vector parameters using their prior's extent on
  both SBBRMI and RKBRMI. Literal and scalar-data lengths in
  `x[1:n] .~ Family.(...)` work alongside formula predictors and sampled
  hyperparameters; `MvNormal` and `Dirichlet` retain their vector axes too.
  A direct indexed read checks that the vector has one entry per cell.
- RK plate cells and their observations read a preceding plate's complete
  vector at `output[i]`, preserving its inner axis instead of indexing the
  concatenated formula value.

## 0.2.110

- `brm_svi_fit(previous, new_window; ...)` continues on disjoint observations
  with the previous Gaussian factors as both initialization and prior.
  `brm_svi_checkpoint(fit)` returns a data-only `BRMSVIState` for serialization
  and fresh-process resume with the same model and frozen preprocessing.
  Units match by label and coordinate identity: new units start from their
  model prior, absent units retain their factors, and returning units recover
  them. Changed preprocessing, global layouts, or existing unit coordinate
  sets are refused. The history is approximated by the carried Gaussians;
  sequential fits can depend on window order and need not equal a batch fit.
- SVI global precision, entropy and covariance-root operations use
  diagonal-plus-low-rank algebra without a dense global covariance matrix.
  `diagnostics.unit_gradient_calls` reports optimization work on the current
  window. The one-argument calibration entry is unchanged.
- Exporting constants from a data-free RK replay preserves the frozen values
  instead of fitting them again from the replay's new rows.


## 0.2.109

- Added RK-only `brm_smc_tune` for independent pilot tuning of initial and
  cumulative-data SMC bridges. RKPPL's precomputed schedule chooses fixed
  mutation kernels by temperature, preserves its normalized reference and
  exact endpoint identities, and survives checkpoint restoration without
  rerunning pilots. Adaptive pilots also support portable structured scales
  and an independently learned, frozen normalized Gaussian reference.
  Completed-stage history includes selected kernel settings, evaluation
  counts, mean acceptance and unconstrained movement. Requires RKPPL 0.1.42
  and WarmupHMC 0.2.9.

## 0.2.108

- `car(area; edges=(from, to), nodes=all_areas, type=...)`: the optional
  `nodes=` names one data vector holding every area of the graph, declared
  apart from the observed rows, so an area with no rows and no neighbours (an
  island whose every row a hold-out withholds) keeps its place and a frozen
  `reprocess` onto its rows finds it. A row or edge naming an area outside
  `nodes` is refused; the vector may repeat labels. Without `nodes=` the graph
  stays every label in `edges` and in `area`. SBBRMI and RKBRMI alike; a
  frozen replay needs neither the edge nor the node vectors, and
  `freeze_constants=false` rebuilds the graph from all of them.

## 0.2.107

- Added Stan lowering for ordinary `mean` and `var` expressions over a
  lower-truncated LogNormal, plus its separate stable `logcdf`/`logccdf`, in
  plates and model-scope expressions. Constructor parameters and the lower
  bound may depend on model parameters. Numerical evaluation uses the
  Distributions and StanBlocks implementations; normalized moments do not
  implicitly add the support-probability factor to the likelihood. StanBlocks
  0.2.14 supplies the Stan builtins; the test environment pins that release
  and the Distributions fork revision carrying the one-sided moments.
- RK source preserves ordinary `truncated` and `censored` constructors in
  model-value expressions by distinguishing their callable bindings from
  RKPPL's response combinators.

## 0.2.106

- `brm_start(sb, stan_model, inits)` with a block's `effects` holds one
  constrained-plus-transformed-parameter vector at a time while it solves
  for the block's coordinates, locates the block's carriers through one name
  index built once, and measures a level-correlated `gr(g; cor=...)` block
  through `levels + margins - 1` probes instead of `levels × margins`. Memory
  is linear in the model's size, whatever the block's margins and given
  levels; the points are unchanged. Before, the solve held `margins + 1`
  (`levels × margins + 1` for a level-correlated block) full vectors twice
  over, 50 GB on a 623k-parameter model (snag brm-start-explic-aaf34bf9).

## 0.2.105

- RK observation-source providers honor the original constructor's
  `brm_distribution_type`: multivariate and matrixvariate laws receive each
  complete event and its arguments, instead of being broadcast over entries.
  Scalar source providers keep their elementwise behavior.

## 0.2.104

- **Breaking:** SMC numerical failures now propagate RKPPL's
  `SMCNonfiniteError` instead of `DomainError` (or its task wrapper). Catch
  this exported RKPPL exception to inspect the exact unconstrained `position`,
  `value`, optional `gradient`, `quantity`, `endpoint` and `temperature`.
  Rendering is compact, NaN/+Inf still fail fast, and `-Inf` retains its
  outside-support meaning. Requires RKPPL 0.1.37.

## 0.2.103

- `brm_start` accepts `term_inits`, quoted authored term-prior addresses paired
  with natural-scale initial values, on StanBlocks and ReactiveKernels. This
  includes scales, persistence, length scales, spatial mixing, smoothing
  components, latent covariates and simplexes the backend already supports.
  Qualified repeated terms resolve to their own emitted parameters.
- Explicit starts accept `base=:prior_median`, a deterministic prior-informed
  base with explicit values taking precedence. Effective scalar bounds and
  HSGP floors are respected; structured latent blocks keep neutral coordinates.
  Existing zero/numeric bases and no-initial-values data-based starts keep
  their meanings. Initialization never changes the model or its priors.

## 0.2.102

- Both backends accept grouped reads of every indexed output of another
  `@plate`, including outputs before its final assignment. Reads such as
  `location[rows[k]]`, with `rows = groups(group => labels)`, retain their
  model dependencies and gradients and support replay on new groups.

## 0.2.101

- Formula assignments, predictor terms and offsets apply `hypot(x, y)`
  elementwise on the ReactiveKernels backend, including a scalar with a
  vector. This preserves the stable norm without overflowing intermediate
  squares. The formula editor accepts the same spelling. StanBlocks 0.2.12
  supplies the matching Stan builtin; the test environment pins that release.

## 0.2.100

- Fixed: `brm_laplace_plan(...; integrate=:auto)` reports stratified random
  effects as sampled terms instead of failing while reading their declaration.
  Ordinary Gaussian terms over the same grouping can still be integrated,
  preserving the sampled stratified effects and their priors. Partial
  integration over a grouping also skips the dense population-design probe
  when latent terms in that grouping remain sampled.

## 0.2.99

- `RKBRMI` supports exact exponentiated-quadratic `gp(x...)` terms on
  multiple axes, with one shared length scale (`iso=true`) or one length
  scale per axis (`iso=false`). Declared hyperpriors and known scales retain
  their meaning. The covariance is emitted as a ReactiveKernels graph and
  the non-centered latent draw supports native Enzyme density gradients.

## 0.2.98

- Added RK-only finite-state `brm_filter`, observation steps, bounded streaming
  and data-only checkpoints through RKPPL 0.1.36. Calibrated parameter points
  and ensembles retain separate conditional state clouds; explicit authored
  parameter drift is supported. State-only warm-up avoids counting the
  parameter-training likelihood twice. Filtering preserves frozen
  preprocessing and does not retain the training backend or stream history.
- Added `rkppl_model(rk::RKBRMI)` to expose the retained emitted declarations
  as a cached, unbound RKPPL source model, including its submodels and callable
  source providers. Observation roles and frozen preprocessing remain in
  `rk_bound_plan(rk)`; capturing source does not change the executable fit.

## 0.2.97

- Fixed: all three `brm_laplace_problem` engines start each conditional mode
  search at zero standardized effects. Previous evaluations no longer choose
  a basin or change whether a point converges, so the density and gradient at
  a population point are independent of call history. This keeps the existing
  single-mode Laplace approximation; it does not sum multiple modes. Searches
  may take more Newton steps than the former warm starts.

## 0.2.96

- Added: sparse embedded Laplace integration of sum-factored `@plate`
  likelihoods. Summand curvature stays local and outer curvature enters an
  augmented sparse system, including overlapping, repeated and empty sums.
  KLU supplies pivoted solves, SelectedInversion supplies the required inverse
  entries, and MUMPS certifies curvature and log determinants. Conditional
  draws use a bounded Krylov covariance square-root action. Automatic term
  diagnostics reuse baseline sums and evaluate only changed summands.
  Requires the fleet SelectedInversion revision `8b1ee1077cea94c1aff746e182681ae39ce91526`
  (the registered 0.2.2 release does not carry its pivoted-LU API), KLU 0.6,
  MUMPS 1.7 and KrylovKit 0.10; `test/setup_env.jl` records the exact source.
  Requires ReactiveKernels 0.1.39 / ReactiveKernelsPPL 0.1.33 so an indexed
  predictor read beside a sum keeps its local derivative footprint.

## 0.2.95

- Non-centered missing-value completions follow data-indexed gathers of
  their law's predictors when assigning NLME subjects. Shares coordinates,
  free entries and observed entries keep the source rows' subjects even
  when the response is a subset, repetition or permutation of those rows.
- Lower-bounded free completion entries can be NLME unit draws. Their
  support transform and exact density remainder preserve both restricted
  and truncated laws, with variance fixed at one and the same
  unconstrained coordinates as Stan.

## 0.2.94

- Added RK-only `brm_smc_fit` and `brm_smc_update`, using RKPPL's optional
  SequentialMonteCarlo/WarmupHMC integration. Batch fits bridge a normalized
  Gaussian reference to the full posterior; updates bridge to the posterior
  for cumulative data with frozen preprocessing and unchanged coordinates.
- Added bounded-stage continuation, progress reporting, and data-only
  `brm_smc_checkpoint` / `brm_smc_resume` with model/data identity checks.
  Updates replay full histories after parameter moves; they are not
  constant-cost streaming. Requires ReactiveKernelsPPL 0.1.34 and WarmupHMC 0.2.8.
- Raised the optional Treebars floor to 0.1.1 so progress reporting has the
  cooperative interruption API its BRM hooks use.

## 0.2.93

- Fixed: `@plate` can read an `mi()` completion through a grouping that
  lists only the cells it needs, including free missing entries alongside
  `mi(v)::shares(total, rows)` groups. RK no longer treats this read as a
  second observation requiring every completed row to belong to a cell.
- Both backends accept grouped model-scope assignments such as
  `v_part = v[pos_part]`, including gathered formula predictors. The
  grouping column labels the assignment's rows; completed values and
  their derivatives remain live. Coverage is still required for a response
  actually observed inside the cell.

## 0.2.92

- Added: `mi(x)::shares(total, rows)` accepts lower support declared by
  `truncated(Law(...); lower=lo)` or `restricted(Law(...); lower=lo)` on
  SBBRMI and RKBRMI. Scalar, row-specific and model-valued lower bounds
  shift each group's simplex above its missing rows' lower bounds while
  preserving the total. Truncation retains its normalizer; restriction
  retains the base density kernel. The exact-sum density is not divided by
  a marginal density for the total.
- The same laws work for ordinary imputation and `T::shares(total)` cell
  latents, including replay, output descriptors, starts and coordinate
  transport. A singleton keeps its exact residual and density without
  coordinates; a multi-entry group requires strictly positive remaining
  slack. Finite upper bounds remain unsupported by this geometry.
- RK noncentered grouped completions retain their law and Jacobian as
  group weights for NLME unit attribution. Bounded free entries stay
  centered shared latents, with their declared law. Group-local evaluation
  requires ReactiveKernels 0.1.38 / ReactiveKernelsPPL 0.1.32. The test
  environment pins Enzyme dogfood `0e251cfb` and its declared libEnzyme
  `782c9d95` for native HVPs through the lower-support geometry on Julia 1.10.

## 0.2.91

- Added: `brm_ladder_fit(rk; ad_backend, upto = 4, integrate = :auto, …)`, a
  staged fit over the sparse embedded Laplace. Each rung is a complete
  result that starts the next, and each rung's check goes into
  `fit.ladder`:
  1. effect modes at the population start;
  2. the mode of the embedded-Laplace marginal, with the plan measured again
     there under `:auto`;
  3. SAEM over the units the call names, integrating the plan's admitted
     families (NLMEEstimation), with its gap to rung 2;
  4. Laplace draws at the point;
  5. 5a, the marginal's curvature at the point as a labelled diagnostic, and
     5b, HMC over the Laplace marginal;
  6. the exact model from rung 5.

  Rungs 5b and 6 take the caller's `sampler`; a rung a call cannot run is
  skipped and named. `continue_from` keeps the integration choice and runs a
  skipped rung when its units or sampler are supplied. The curvature
  diagnostic keeps the returned effect draws from rung 4.
  Automatic plans are checked again after each SAEM phase; a tuple or vector
  of `saem_options` runs successive phases with fresh averaging and the last
  phase's point as the next start. Rung 5b reports its means and standard
  deviations beside the curvature diagnostic, one entry per coordinate.
- Faster: the sparse Laplace's gradient keeps each term's C rows in one flat
  buffer instead of two new vectors per term. One warm value and gradient,
  same load: a flat Poisson panel (1,126 × 10) 3.32 → 2.85 ms, a nested one
  (12 × 400) 17.2 → 12.6 ms. Both are now below 0.2.75's 3.05 and 12.9 ms.

## 0.2.90

- Fixed: SBBRMI accepts exact `-Inf` and `Inf` response-bound data through
  BridgeStan, including mixed censored and detected Normal and Student-t
  observations. Requires StanBlocks 0.2.10 for non-finite data serialization;
  the existing `censored(...; lower=..., upper=...)` spelling is unchanged.

## 0.2.89

- Added: SBBRMI translates `DirichletMultinomial(N, alpha)` to the native
  StanBlocks 0.2.8 family with its explicit total. Ragged plate observations
  retain one normalized pointwise likelihood per count vector, and predictive
  count vectors sum to their declared totals.
- The test environment explicitly pins Distributions
  `83cec5e3a8a35167d54f19da9dc5afb54f59273e`, whose Dirichlet-multinomial
  density rejects invalid counts and mismatched totals with `-Inf`.
  The RK regression now requires that behavior instead of marking it broken.
  Consumers must select this unreleased Distributions fix explicitly in their
  active environment; upgrading BRM or RKPPL alone does not install it.

## 0.2.88

- Fixed: nested NLME SAEM fits require ReactiveKernels 0.1.29, whose plate
  buffer inference works from older compiled worlds. This repairs the
  population-gradient compilation failure introduced by the test pin in
  0.2.81. The test environment pins the published fix (`5f18f4b84`).

## 0.2.87

- Added: `brm_laplace_plan(rk; ad_backend, integrate = :auto, sample = (),
  ess_floor, draws, at)` and `BRMLaplacePlan`: which latent terms the sparse
  Laplace integrates. Terms only Normal rows read are integrated; terms read
  by counts, binomial rows or `@plate` cells are gated by a per-block
  importance diagnostic, measured after the factorization and reported per
  term; Student-t, stratified and `car_units` terms and terms on a shape or
  dispersion are not integrated unless named. `brm_laplace_problem(rk;
  integrate = :auto)` builds the sparse problem from such a plan, and
  `integrate = plan` takes one as given (`target.plan`).

## 0.2.86

- Fixed: RKBRMI preserves a multivariate distribution's whole count or value
  vector inside a plate cell. `y[k] ~ DirichletMultinomial(n[k], alpha)` now
  uses one normalized likelihood event per vector, including ragged cells and
  model-derived concentration vectors. Constructor bindings survive emitted
  source replay, including families outside RKPPL's built-in vocabulary.
- Added: `DirichletMultinomial` re-exports the Distributions constructor.
  Its supported contract requires a positive integer total and strictly
  positive concentration entries. SBBRMI translation remains pending native
  StanBlocks support (snag `dirichlet-multin-91925143`).

## 0.2.85

- BRM's compat floor is ReactiveKernels 0.1.25. A cell of one observation of
  an `@plate for` loop that computes several observations' arguments (one
  plate returning a tuple) then computes only the values that observation
  reads, not those only its sibling observations read. On ArbeitsplatzAtlas a
  `selb_obs` or `beamt_obs` cell read 147,766 coordinates (1,236 now; warm
  value 18 ms, now 0.02 ms). The test environment already pinned it
  (`a959bef75`, from 0.2.81).

## 0.2.84

- Fixed: the index vector of an in-cell `indexin(idx[rows[i]], target[i])`
  may be a data-only assignment (`idx = f(columns...)` at model scope), as
  `brm-use` documents for every vector a plate cell reads. Before, plain
  `indexin` refused it at construction ("reads `idx` as indices; it must be a
  data vector"); the zero check now reads the assignment's value. The model
  equals the same model given that index as a data column, on SBBRMI and
  RKBRMI.

## 0.2.83

- Fixed: a data-only assignment that indexes a matrix-valued one with a bare
  `:` or a range (`m = mat(x)`, then `z = m[:, 2]` or `u = m[1:length(x), 1]`)
  is data, as `z = second(m)` with `second(m) = m[:, 2]` already was. RKBRMI
  reads it as a population term and both backends read it in a `@plate` cell.
  Before, it stayed a model value: RKBRMI refused the term (`term `z` is not a
  data column`) and both backends refused the cell read (`kernel(...)
  positional arg `z` is not a formula statement`).

## 0.2.82

- Added: NLMEEstimation's integrated families on `brm_nlme_model`'s models.
  `saem(model, …; integrated = [f, …])` integrates those covariance families
  by BRM's sparse Laplace and samples the rest; with every family integrated
  it runs Laplace-EM. The model implements `laplace_conditionals_and_gradients`,
  `laplace_conditional_moments` and
  `laplace_conditionals_and_population_gradient`.
- Added: `provides_laplace_gradient(model)` is true where the sparse Laplace
  integrates every family. `covariance_step` with
  `AdaptiveGaussHermite(nodes = 1)` (the ragged SAEM default) then takes
  `2p + 1` Laplace-gradient calls instead of `2p² + 1` Laplace marginals, and
  `check_protocol` checks that hook.
- Changed: the NLMEEstimation extension needs NLMEEstimation 0.2.4
  (`[compat]`; before, 0.1.3 or 0.2).
- Changed: the sparse Laplace's `@plate` cells take their Newton-step HVPs
  only along their integrated draws, and the gradient's implicit term from
  the third-order products' own HVPs: 23.8 → 20.0 ms per value and gradient on
  a nested panel of 200 subjects.
- Fixed: the sparse Laplace's gradient on a model whose observations are all
  `@plate` cells and which samples a random-effect block (0.2.81 raised a
  `MethodError`).

## 0.2.81

- Added: `brm_laplace_problem(rk; integrate = (:g, …))` takes models whose
  observations sit in `@plate` cells, beside regression rows. Each cell is one
  term over the coordinates it reads; its gradient, Hessian block and third
  derivatives come from Enzyme over that selection (ReactiveKernelsPPL 0.1.22's
  compact-cell AD). Before, such a model was refused. It needs the Enzyme
  dogfood line from `7a886d9`; registered Enzyme raises
  `EnzymeRuntimeActivityError` on the cells.
- Fixed: the Optim extension of 0.2.80 overwrote `brm_laplace_mode`'s
  fallback method, which precompilation refuses, so it was compiled again in
  every session that loaded it. It now adds its own method.

## 0.2.80

- Added: `brm_laplace_mode(target; init, iterations, g_abstol)`, the mode of
  the embedded-Laplace marginal of any `brm_laplace_problem` target, by L-BFGS
  on its own value and gradient. It returns one complete packed point, the
  population mode with every integrated effect at its conditional mode there,
  and diagnostics. It needs Optim, a new weak dependency that `using
  WarmupHMC` loads through Pathfinder.

## 0.2.79

- Added: `brm_start(rk; integrate = (:g, …))` and `brm_start(sb, model;
  integrate)` compute the start from the data over the sparse Laplace of the
  named groupings (`brm_laplace_problem`'s `integrate`), so a model without
  NLME units (crossed groupings, a field across the units) gets a start
  without initial values.

## 0.2.78

- Changed: inside one component of a `BRMSparseLaplaceProblem` (a field
  across the units, crossed groupings), the mode search no longer takes one
  step length for the whole component. It tries the full Newton step; where
  that fails, the component's step blocks (`target.sblocks`, the levels of the
  coarsest integrated grouping its rows read) each halve their own step until
  their own terms gain, and a block Gauss–Seidel sweep follows where the
  component's density still did not rise. `target.blockwise` and
  `target.sweeps` count both. Modes, values and gradients are unchanged where
  the search converged before.
- Faster: each block's probes take derivatives along its own scale
  coordinates only, and an affine population part comes from its Jacobian
  (about 23 % less time per value and gradient on a nested panel of 12 × 400
  units).

## 0.2.77

- A non-centered grouped completion (`mi(x)::shares(total, rows)` on
  `RKBRMI(brmi; completions = :noncentered)`) computes each grouped entry's
  value per entry and each group's term per group, each reading its group's
  coordinates through an index array. A cell reading a completed entry or a
  group's term then reads that group's coordinates only, as recorded on the
  point. Before, both were whole-vector functions (`_brm_grouped_shares_values`,
  `_BRMGroupedSharesWeights`), which every such cell computed whole: on
  ArbeitsplatzAtlas an `osm_pub` cell read 5,232 coordinates (749 now) and a
  `svb1_shares_weights` cell 33,909 (792 now). Values are unchanged. Computing
  the whole model, each entry now recomputes its group's normalizer, so the
  shares' cost grows with the group size.
- A `cdar` walk's products are statements of their own (`steps = eta *
  decay`, and `correlated = L * eta` with a factor), not a product inside a
  dotted term, which ReactiveKernels computed whole in every cell. With
  ReactiveKernels 0.1.22 a cell then reads its own group's innovations (4 of 24
  in `test/rk_cdar.jl`; an ArbeitsplatzAtlas `ba_n` cell no longer reads the
  1,600 of `cdar_log_nl_jahr_nl`); with a correlation factor, the groups it
  couples. Values are unchanged.
- BRM's compat floor is ReactiveKernels 0.1.22. Its 0.1.21 computes
  `view(A, :, k)` (RKPPL's lowering of a column read) at a cell's rows: the
  columns of a joint population effect (`pop[:, j]`, several responses sharing
  one design) and their design are then computed at the rows a cell reads
  (before, on ArbeitsplatzAtlas, a `selb_obs` cell read 148,963 coordinates,
  the whole design and everything upstream of it). Its 0.1.22 does the same
  for a value two statements of one `@plate for` read, and for a dotted value
  reading an untyped numeric array at literal positions (an `amtlich_pub` cell
  read the whole `b_k_gem_kreis`, 7,200 coordinates). The test environment
  pins ReactiveKernels `0d3f92345`.

## 0.2.76

- Added: `brm_laplace_problem(rk; ad_backend, integrate = …)` also integrates
  the `cdar(step; by=g)` walks over a named grouping (their standardized
  innovations) and the `car(area; edges)` fields over a named area column (the
  default lowering: the ICAR values under their graph precision and BYM2's iid
  parts), together with the random-effect blocks over it. A field's
  per-component soft sum-to-zero stays out of the sparse factor (Woodbury).
  Refused: a field lowered with `car_units`, a field component that no row
  reads, a walk correlated across groups (`cor=` with off-diagonal entries).

## 0.2.75

- Added: `brm_laplace_problem(rk; ad_backend, integrate = (:g, …))`
  integrates every level of the named groupings' random-effect blocks by one
  sparse Laplace, and returns a `BRMSparseLaplaceProblem` (exported) with the
  interface and draws of the other two Laplace problems. The groupings may be
  crossed, nested with any number of levels per parent, or cut across the NLME
  units; blocks over other groupings stay sampled coordinates of the target.
  The model needs the row-structured problem's shape (every observation a
  Poisson-log, binomial-logit, `NegativeBinomial2` or Normal regression
  response). The integrated effects' Hessian is one sparse matrix factored by
  CHOLMOD; each set of effects that share likelihood terms takes its own Newton
  steps; the gradient reads the factor's selected inverse.
  `brm_laplace_draws(target, P; conditional = K)` resamples per component.
- Changed: `[compat] SelectedInversion = "0.2.2"` (was `"0.2"`), for
  `selinv_extract`.

## 0.2.74

- **Breaking for saved points:** `RKBRMI(brmi; car_units)` lowers each `car`
  field so that every area reads its mean and `⌈log₂ n⌉` of its unit's draws.
  A unit's interior in one component (a piece of `n` areas, in breadth-first
  order over its edges) is its mean plus an orthonormal Haar basis of its
  zero-sum plane; the shared coordinates `w` are the separator values and piece
  means, each component's last one replaced by its total over `0.001 n_c`. The
  density is the ICAR density with its normalized sums, up to a constant: the
  shared law `_BRMCarShared` holds the components' totals and the edges between
  shared values, and every other edge, with `+½ z²` for each plane draw, is a
  term of its unit, observed as a log weight on a placeholder column and
  attributed to that unit by `brm_nlme_model`. Before, each piece was whitened
  through a sparse Cholesky factor of its precision, so every area depended on
  all of its unit's draws: on ArbeitsplatzAtlas a Gemeinde cell's compact
  gradient touched about 2,230–2,390 effects, a unit's η Hessian was dense in
  each field's draws, and one unit's value and gradient through its compact
  cells was estimated at 452–3,601 s, against 1.56 s measured for one
  whole-model value and gradient over all 12 units (BRM 0.2.63). Now a cell
  reads its own areas' splits (plus the field's shared values `w`, which an
  opaque map computes whole, linear in their count) and a unit's η Hessian is
  its edges' pattern in that basis; on a 16 × 16 grid in four units a cell
  reads at most 47 of the model's 265 coordinates, 35 of them `w`. Field, density and the coordinate
  transport to SBBRMI's field are unchanged up to that constant; points saved
  from an earlier separated lowering do not carry over. The Haar draws are not
  whitened but stay well conditioned under the diagonal metric SAEM's
  `WarmupHMCNUTS` adapts: a unit's diagonally scaled condition number on the
  atlas's graph is 13–133, against 9.4e4–2.7e7 for consecutive differences
  (design decisions `1g11z26` and `1y5br8u`, snags `saem-s-nuts-warm-28e5f1d9`
  and `car-units-local-67dc9162`).
- A completed covariate's observed rows read no drawn entry, and a missing row
  reads its own entry only: RKBRMI completes it as
  `stacked = vcat(observed_component, missing)`, `completed = stacked[order]`,
  `order` each row's position, which ReactiveKernels computes at the rows a
  cell reads (`brm_covariate_geometry` returns the observed component and
  `order`; before, a lookup and a mask, so every observed row looked drawn
  entry 1 up and masked it out, and a cell on it computed that entry and what
  it reads). Values are unchanged (RK snag `on-arbeitsplatza-6065a1ef`).
- BRM's compat floors are ReactiveKernels 0.1.18 and ReactiveKernelsPPL 0.1.18,
  which compute `vcat` operands, multi-index gathers and group totals at the
  rows a cell reads, and evaluate a cell whose number two of its values read
  (0.1.16–0.1.17 raised `MethodError` in `_cell_take_rows` there); the local
  fields and completions rely on them for cells that cost their own rows. The
  test environment pins ReactiveKernels `5e288b439`.

## 0.2.73

- Fixed: `deepcopy` of an `RKBRMI`, a `BRMNLMEModel`, a `BRMLaplaceProblem`
  and a `BRMStructuredLaplaceProblem` works again (it raised `deepcopy of
  Modules not supported`). A copy shares the backend's translated program
  (code, like a compiled function) and copies its data, model and workspaces,
  so WarmupHMC's samplers that copy their density per chain
  (`adaptive_warmup_mcmc(rngs, target)`, `completion_warmup_mcmc`) run on these
  targets.

## 0.2.72

- SBBRMI gives `restricted(D, lower, upper)`, and the deprecated keyword
  bounds that mean it, `D`'s plain kernel, also where a bound or argument is
  sampled. It emits StanBlocks 0.2.7's `restricted(family, args...; lower,
  upper)`: the bounds go on the parameter declaration and the model block keeps
  the family statement, `real<lower=location> x; x ~ normal(0.2, 0.7);`, as
  TuringBRMI already did; RKBRMI still refuses a sampled bound (decision
  `0q18o98`). Before, SBBRMI
  normalized such a prior (the `truncated` law). This covers every prior site:
  scalar, `.~` and vector priors (each margin of a several-family vector prior
  too), `sd(...)`, `effect(...)`, `me()`'s latent, GP term and R2 priors. With
  constant bounds and arguments the emitted Stan is unchanged. `truncated(...)`
  keeps the normalized law.
  - A prior-only program draws a restricted prior in generated quantities only
    when its mass inside the bounds is constant; otherwise the prior stays a
    sampled parameter (StanBlocks' rule).
  - `[compat] StanBlocks = "0.2.7"`.

## 0.2.71

- Fixed: an inline lambda or `do`-block argument of a top-level assignment
  lowers on SBBRMI again (`cannot lift to Stan expression: _BRMInlineBody`
  since `33d9f4aa`).
- Fixed: `brm_prediction_grid` builds for an `mi()` model again: an `mi()`
  column is left out of the grid, as documented, and is refused by name as a
  focal or `fixed=` column. Conditional draws still refuse `mi` models.
- Fixed: `brm_descriptor` and `ranef_blocks` no longer read a structured
  term's group block (`b_<field>_<group>`, for example a consumer term's
  `:correlated_normal` field) as an `|ID|` bucket.
- Fixed: on RKBRMI a Stan-only observation family whose constructor comes from
  a `_rk_callable_source!` provider keeps that constructor route instead of
  being refused for lacking an `_rk_observation_source!` provider.

## 0.2.70

- SBBRMI: `reprocess(sb, rows; resample_groups = [:g])` accepts a grouping
  column `g` of a shared `|ID|` block whose predictors join several columns by
  label (`(1 | k | kreis)` beside `(1 | k | kreis_b)`). Before, it was refused.
  - Naming some of the block's columns redraws the margins their predictors
    read, for every label those columns name in `rows`. A label that is a
    fitted joint level (another column observes it) keeps its fitted margins
    there and draws the redrawn ones from the block's law given them; a label
    the fit never saw draws all of them. The fitted block stays a parameter,
    which the other columns' predictors read as fitted, so the replay has the
    fit's coordinates. Student-t levels keep their fitted weight or draw one.
  - Naming every column redraws the whole block over the labels they name,
    like an ordinary block.
  - It composes with a `cdar(step; by = g, ...)` walk on the same column, whose
    levels `resample_groups` already redraws (0.2.36).
  - Refused: some columns of a joined block with `freeze_constants = false`
    (the redraw is given the fitted block, which a fresh replay rebuilds), and
    any joined column on RKBRMI.
  - Snag `reprocess-resamp-dab66282`.

## 0.2.69

- An NLME model's preparations are counted in its progress tree.
  `brm_nlme_model`'s `Subject cells` step counts its cell queries, one per
  group of cells (`Cell queries (k/n)`). The compact cell gradients a model
  prepares on its first per-subject use (a cell gradient, the η Hessian
  patterns, SVI's unit terms) report under the phase whose estimator needs them,
  as `Subject cell gradients`: its steps `Cell reads`, `Cell reads by gradient`
  and `Cell plan check` count each subject's groups of cells, and `Compact cell
  samplers` (and `Narrowed compact cell samplers`) the groups. That phase is
  `brm_nlme_fit`'s estimator or EBE pass, or `brm_svi_fit`'s target; a first use
  from a direct estimator call reports nothing, as before. On ArbeitsplatzAtlas's
  whole model this first use ran for hours inside SAEM's `NUTS warmup (0/12)`
  with nothing counted. Values are unchanged.
- BRM's compat floor is ReactiveKernelsPPL 0.1.16 (was 0.1.15). Before it,
  every cell query and compact cell sampler BRM prepares regenerated the whole
  program: on ArbeitsplatzAtlas's model (223,941 coordinates, 32 groups of
  cells) about 45 s apiece whatever its cells, 24 of the 39 minutes of
  `brm_nlme_model`'s `Subject cells` step and again for each sampler on first
  use (RK snag `brm-s-nlme-cell-d70abd20`). From 0.1.16 a compiled cell query
  prepares in 0.02 s and a second sampler in 0.1 s; a first preparation costs
  its compilation. The test environment pins ReactiveKernels `452071f1b`.

## 0.2.68

- `brm_descriptor`, `ranef_blocks` and `brm_ranef_draws` read a grouping named
  by a data-only assignment, such as a level-table gather
  `kreis_b = kreis[gem_b]`, as they read a data column. They used to refuse it
  ("grouping factor `kreis_b` (from `kreis_b_idx`) is not a raw data column of
  this model") although SBBRMI and RKBRMI lowered the model (snag
  `brm-descriptor-r-20f52245`). `column_data(brmi, name)` now returns a
  data-only assignment's value, evaluated as the backends evaluate it, and
  `nothing` only for a name that is neither a data column nor such an
  assignment.

## 0.2.67

- RKBRMI binds an `mi()` column (a completed covariate, an `mi(y)` response, a
  completion with group totals) as two concretely typed inputs: its values
  `<x>_raw`, with `one(T)` standing at each missing entry, and its presence
  mask `<x>_present`, a `Vector{Bool}`. It used to bind `<x>_raw` as the
  `Vector{Union{Missing,Float64}}` the data hold, which ReactiveKernels'
  type-stability check cannot type, so the data-only kernel that binds the data
  could not be audited. The observed values, the observed and missing rows and
  a group-totals layout are still computed in the graph, from the pair; values
  and densities are unchanged. `rk_bound_data(rk)` and `binder(design)` carry
  the new `<x>_present` input, so a JAX module's `prepare_data` takes it too.
  A masked `hsgp(x; rows = keep)` axis is still bound as the data hold it.

## 0.2.66

- `restricted(D, lower, upper)` and `restricted(D; lower, upper)`: a prior law,
  `D`'s density on the bounds, not renormalized: Stan's
  `real<lower=lo, upper=hi> x; x ~ D;`. `truncated(D, lower, upper)` stays the
  normalized law. With constant bounds and arguments the two give the same
  posterior; where the mass inside the bounds moves with sampled parameters,
  `restricted` restricts the joint prior and `truncated` draws the arguments,
  then `D` truncated (decision `0q18o98`). Both work on any prior position,
  including `sd(...)`, `effect(...)` and `me()`'s `latent(...)`.
  - TuringBRMI evaluates `restricted` as the plain kernel.
  - RKBRMI emits RKPPL's `restricted` (constant bounds; it refuses a sampled
    bound, as before).
  - SBBRMI currently normalizes when a bound or argument is sampled: its
    StanBlocks pin has no plain-kernel spelling yet (StanBlocks snag
    `in-slic-declare-996328e0`).
- **Deprecated:** `D(args...; lower, upper)` keywords on a prior. They warn once
  per session and keep meaning `restricted`. The warning fires only where the
  statement is surely a prior: an unbound statement over a data vector is an
  omitted response, and its keywords keep bounding its draw.

## 0.2.65

- Labels read from a level table through each part's positions, the data
  holding one table (each area's label, unit and Kreis) and each part only
  its rows' positions: name the gather, `kreis_b = kreis[gem_b]`, and use
  `kreis_b` as a grouping, in a shared `|ID|` block over parts, in
  `gr(g, by = b)`, `(… || g)`, `cdar(…; by = g)`, as a `car(...)` area and as
  a `car_units` / `nested_groups` key. `test/level_table_groupings.jl` checks
  each against the same model given one copy of the labels per part: SBBRMI
  emits the same program and data, RKBRMI has the same coordinates, density
  and gradient, and binds the level table and positions instead of the
  copies.
- A gather written inline in a grouping or term (`(1 | kreis[gem_b])`,
  `gr(g, by = unit[gem_b])`, `car(gem[gem_b]; …)`) is refused with the
  assignment to write (`kreis_gem_b = kreis[gem_b]`): an inline gather has no
  name for a prior, an NLME keyword or the descriptor to address.
- BRM's compat floor is ReactiveKernelsPPL 0.1.15 (was 0.1.14). Before it,
  RKBRMI's density of `gr(g, by = b)` raised `invalid index: "a" of type
  String` (or a `BoundsError` for integer labels other than `1:n`) when `g` or
  `b` was a data-only assignment: RKPPL looked a label up on a `levels(g)`
  axis only for a bound data column (snag `rkppl-submodel-l-00ff0f27`).
  **Breaking** for an environment that pins ReactiveKernels before
  `4f7ef46a`: move that pin with BRM.
- BRM's test environment pins ReactiveKernels `4f7ef46a` (0.1.13).

## 0.2.64

- RKBRMI finds each row's random-effect level (`brm_level_indices`) through one
  lookup table per grouping instead of a search of every level per row, so a
  grouping costs its rows plus its levels. On 174,912 rows over 10,932 levels
  (ArbeitsplatzAtlas's Gemeinde blocks) that takes 4–9 ms, where the search
  needed about 0.3–2.6 s depending on the label type; the indices are the same.

## 0.2.63

- Preparing a model's compact cell gradients on first use costs each cell's own
  reads. Which η a cell reads was measured from compact gradients over its
  subject's whole block, at two probe points and a check, so a unit cost its
  cells times its block. Now each cell's value query runs at the probe points
  through a point that records what it reads; of those reads the plan keeps the
  η its compact gradient touches, the same reads as before, and the check
  compares every cell's value through the plan with its value query. No
  whole-block sampler is prepared, so first use prepares one sampler per group
  of cells (two when a group's width shrinks). On the two-region panel the
  steady cost of the measurement went from 4.9 s to 2.0 s at 21,732 effects per
  unit and from 32.8 s to 7.7 s at 69,473 (one CPU); reads, plans and η Hessian
  patterns are unchanged.

## 0.2.62

- `brm_nlme_loglikelihood` on a nested unit costs time linear in its cells'
  reads. The point it evaluates the unit's cell queries at looked each packed
  coordinate up by a linear search over the subject's block, so a unit's value
  cost its cells times its block, quadratic in the unit's size. NLMEEstimation's
  per-subject `conditional_loglikelihood` and the two-stage unit problem's log
  density take that path. On the two-region panel one unit's value took 1.04 s
  at 21,732 effects and 14.1 s at 69,473; it now takes 0.053 s and 0.164 s
  (one CPU), with values unchanged.
- `test/fitted_constants.jl` expects rank-3 constants and supplied rank-3 data
  to transpile: the pinned StanBlocks has the rank-3 array type, so the two
  `@test_broken` checks had become unexpected passes.

## 0.2.61

- `RKBRMI(brmi; car_units)` takes one entry per `car(...)` field, keyed by its
  area column, for fields on different row sets:
  `car_units = (gem_id = :lgroup, gem_id_etr = :lgroup_etr)`. Each entry is a
  column name or a vector of unit labels, row-aligned with that field's rows.
  A field without an entry keeps the default lowering, and a key that names no
  `car(...)` area column is refused. One column or vector still labels every
  field. Before this, a model whose `car` fields sit on different row sets
  could not use the separator at all ("`car_units` has 43796 labels, but
  `car(gem_id_etr)` has 32847 rows"). A rebuild replay
  (`freeze_constants = false`) passes keyed column names again.

## 0.2.60

- A model whose observations have subject cells prepares its compact cell
  samplers on first use (a cell gradient, a nested model's η Hessian patterns,
  SVI's unit terms or a two-stage fit), two per group of cells, instead of one
  per group and distinct subject block length while `brm_nlme_model` runs.
  Measuring which η each cell reads takes one whole-block sampler per group,
  prepared at the longest block (a shorter block is padded with the longest
  block's η, held at the unit point) and dropped once the per-cell plan is
  checked. On the whole ArbeitsplatzAtlas model (32 cell groups, 12 block
  lengths) that is 64 samplers instead of 416. With ReactiveKernels 0.1.12 one
  sampler's preparation takes about 1 s and 270 MiB at 139k packed
  coordinates, whatever its selection width, after a first one per group that
  compiles. Values and gradients are unchanged.
- Preparing the per-cell plan no longer copies the packed point per subject or
  scans a subject's whole block per cell.
- BRM's compat floor is ReactiveKernels 0.1.12 (was 0.1.7). Before 0.1.12,
  preparing the reverse-over-forward Hessian-vector-product query that dense η
  Hessian blocks and the per-unit Laplace read holds 8n² bytes for the n packed
  coordinates (0.2.57); from 0.1.12 it is linear in n. ReactiveKernelsPPL 0.1.14,
  BRM's floor since 0.2.56, admits ReactiveKernels from 0.1.9, so an environment
  that develops the two packages from different ReactiveKernels checkouts could
  still resolve such a version. **Breaking** for that environment: develop
  ReactiveKernels from `2d415b7e` or later (`3deb61ae`, the ReactiveKernelsPPL
  0.1.14 tip, qualifies).

## 0.2.59

- A `car(...)` field lowered by its unit border separator
  (`RKBRMI(brmi; car_units)`) maps each unit's interior through a sparse
  Cholesky factor of the unit's interior precision, applied by sparse
  triangular solves, instead of dense `n_u × n_u` matrices: memory and every
  gradient are linear in the factors' entries. The shared values (separator
  areas and interior sums) are mapped the same way, through a sparse factor
  of their precision without the sum-to-zero, whose total is its own draw,
  instead of a dense `m × m` factor. On the 10,932 Gemeinden of Germany in 12
  Ländergruppen a field's factors hold 2.2 MiB instead of 121.5 MiB (the
  shared factor 36,970 entries instead of 453² = 205,209) and its separation
  is built in 0.17 s instead of 6.3 s. With three such fields on 43,728 rows
  a gradient takes 13.5 ms instead of 70–101 ms and the separation data
  7.1 MiB instead of 365 MiB (a Linux fleet host, one CPU). The
  field and its density are unchanged; the unit draws parametrize each
  unit's interior through another orthogonal rotation, so a point saved from
  an earlier separated lowering does not carry over.
- `brm_coordinate_transport` pairs such a field with SBBRMI's field: its
  shared and unit draws pair with Stan's areas as block positions
  (`:car_separated`), and `brm_rk_point_to_stan`, `brm_stan_point_to_rk`,
  `brm_stan_gradient_to_rk` and `brm_stan_logdensity_to_rk` move it through
  the separation's exact linear map (`t.fields`). So `brm_nlme_joint_map`,
  `brm_nlme_joint_start` and `brm_nlme_start(m, map, stan_u)` take a
  separated model, and SAEM points and stage-2 draws reach SBBRMI's readers.
  `brm_check_coordinate_transport` compares the field area by area and
  returns a `fields` count. A Stan-frame `brm_nlme_conditional_problem`
  (`backend = map.sb`) of a separated model is not built (Stan samples the
  areas, none of which is a unit draw) and says so; condition `map.rk`.
- A `car(...)` graph's BYM2 scaling factors are computed exactly from sparse
  factors: the selected inverse of the grounded Laplacian's sparse Cholesky
  factor (new dependency `SelectedInversion = "0.2"`) instead of a dense
  eigendecomposition of each connected component, which was cubic in its
  areas and paid by every `car` field, ICAR included. For the 10,879
  connected Gemeinden: 0.025 s instead of 147 s and 903 MiB per field on one
  CPU; the factors agree to 1.4e-14. Lowering three ICAR fields over them
  (`RKBRMI(brmi)`, compiled) takes 0.5 s instead of 370 s.
- RKBRMI looks each row's area up among the graph's node labels as a data
  column (`<term>_nodes`, one of the fitted graph inputs `rk_design_binder`
  binds once) instead of a literal of every label in the program, and a
  separated field's gathers read their positions without a literal of their
  range: a literal of 10,932 labels cost about 14 s of compilation.

## 0.2.57

- `brm_nlme_model` prepares its sampler Hessian-vector-product query the first
  time it is used (by dense η Hessian blocks and the per-unit Laplace), not
  during the preparation, so a fit whose estimators take the η curvature from
  gradients never compiles or holds it. With ReactiveKernels before 0.1.12 that
  preparation holds 8n² bytes for the n packed coordinates
  (DifferentiationInterface's reverse-over-forward preparation also prepares a
  forward-mode gradient, whose basis is n one-hot vectors of length n): 200 GB
  for a model of 157,808 unit effects, which no `brm_nlme_model` survived.
  ReactiveKernels 0.1.12 prepares it in memory linear in n.

## 0.2.56

- BRM's compat floor is ReactiveKernelsPPL 0.1.14 (was 0.1.12). On 0.1.12, a
  flat three-margin `(1 | pk | subject)` block's compact cell gradient raised
  Enzyme's `EnzymeRuntimeException` ("could not determine how to keep a pointer
  phi … rooted"); `test/nlme_view.jl` now checks its gradient against central
  differences.
  ReactiveKernelsPPL 0.1.14 also reads a compact cell's selected coordinates in
  constant time. **Breaking** for an environment that pins ReactiveKernels
  before `3deb61ae`: move that pin with BRM.
- BRM's test environment pins ReactiveKernels `3deb61ae` (0.1.12).

## 0.2.55

- A nested NLME unit's value and η gradient through its subject cells
  (`brm_nlme_loglikelihood_and_gradient`, `brm_svi_fit`'s unit terms, SAEM's
  per-subject population gradient, `brm_two_stage_fit`'s units) now cost each
  cell's own coordinates: every compact cell call selects the population
  coordinates and only the effects that cell reads, measured once from the
  cell's gradient and checked against the whole-unit selection. Before, every
  call worked over the unit's whole block of effects, so a unit cost the square
  of its size. Unit 1 of the regional panel (`test/nlme_panel_fixture.jl`):
  2,885 effects 21.5 → 18.3 ms; 21,732 effects 363 → 166 ms (7.7 → 6.55 and
  17.1 → 7.81 µs per cell call).
- `brm_nlme_model` no longer evaluates the cells when it prepares a model: the
  cell reads, selections and η Hessian patterns are built on first use. A model
  whose cell gradients are never taken (SAEM's batched path, a whole-model
  fit) is not held up by them. The pattern 0.2.54 stored as `m.eta_sparsity` is
  read through `NLMEEstimation.eta_hessian_sparsity(m, i)`; the field is gone.

## 0.2.54

- A nested NLME model (`brm_nlme_model` with `subject_group` /
  `nested_groups`) whose observations have subject cells declares each
  subject's η Hessian pattern to NLMEEstimation (`eta_hessian_sparsity`):
  which of the subject's effects enter one observation cell together. With it,
  `empirical_bayes` (and so `brm_nlme_fit`'s EBE pass after `saem`),
  `marginal_loglikelihood` and `covariance_step` compute sparse η Hessians
  from batched η gradients, linear in a subject's number of effects, instead
  of dense blocks from one η-HVP per coordinate (5.4 GB for one subject of
  25,871 effects). On the regional panel at 12 regions of 2,856–2,930 effects,
  the patterns take 1.6 s to build, hold 2.1% of each block, and
  `empirical_bayes` from the prior-median start converges for all 12 regions
  in 138 s. Flat models, and nested models without subject cells, declare
  none and keep dense blocks.
- `NLMEEstimation = "0.1.3"` is the compat floor (the version that adds
  `eta_hessian_sparsity`); SparseArrays is a dependency.

## 0.2.53

- BRM's compat floor for its RKBRMI extensions is ReactiveKernelsPPL 0.1.12
  (was 0.1.3). Since 0.2.47 RKBRMI observes a `@plate` totals response as the
  plate's one value per cell. When the cell reads a predictor composed from
  another predictor's values, e.g. `f_off = 0.4 * mu[main]` then
  `log_f ~ 0 + offset(f_off) + (1 | fg | m)`, ReactiveKernelsPPL before 0.1.12
  refuses that value ("applies `_ppl_plate_column` inside a composition"). The
  floor makes Pkg refuse such an environment when it resolves instead.

## 0.2.52

- `RKBRMI(brmi; car_units)` lowers every `car(...)` field by its unit border
  separator. `car_units` gives unit labels row-aligned with the model rows,
  either the name of a column the model reads (`car_units = :region`) or the
  labels themselves; each area takes the unit of its rows. The separator holds
  the areas of no unit or of several units and, on each border between two
  units, the border areas of the side with fewer of them. Given the separator
  values and each unit's interior sum (per connected component), the units'
  interiors are independent Gaussians. The field is then sampled from
  standard-normal draws: shared ones for those values (`<field>.w`) and, per
  unit `k`, ones for its interior (`<field>.z_k`). It is the default
  lowering's field and density, up to a constant Jacobian, the soft
  sum-to-zero included. A component inside one unit is all that unit's draws.
- `brm_nlme_view` reads such a field lowered over the subject labels as unit
  draws: each subject's interior draws, and a BYM2 field's per-area iid part,
  are size-1 families fixed at 1. θ then holds the separator values and the
  sums instead of one coordinate per area, which keeps the unit factorization
  of SAEM, two-stage fits, SVI and per-unit Laplace for a field over
  Gemeinden in Länder. Units that are not the subjects are refused by name.
- The per-unit factors are dense (`n_u²` per unit, `m²` for the shared
  values).
- `reprocess` keeps the fit's separation on a frozen replay, and lowers a
  rebuild (`freeze_constants=false`) with the same `car_units` column (labels
  passed as a vector are refused there, since they label the fit's rows).
  `brm_coordinate_transport` refuses a separated field by name: the linear map
  to Stan's field is not built yet.

## 0.2.51

- BRM's compat floor for its RKBRMI extensions is ReactiveKernels 0.1.7 and
  ReactiveKernelsPPL 0.1.3 (was 0.1). A model-scope `logistic` value that
  RKBRMI emits as `logistic.(...)` (0.2.45) can be a location summand scaled
  by another value, `e = logistic(b) * exp(a)` then
  `y ~ Normal(p + e * exp(a), sigma)`; ReactiveKernelsPPL before 0.1.3 fails
  to bind it ("term references missing column `_rkppl_leaf_1`"). The floor
  makes Pkg refuse such an environment when it resolves instead.
  **Breaking** for an environment that pins ReactiveKernels before
  `2a682926`: move that pin to `2a682926` or later together with BRM.
- BRM's test environment pins ReactiveKernels `2a682926` (0.1.7). The three
  inline count-location parity checks in `test/rk_inline_response_location.jl`
  are ordinary tests now (they needed ReactiveKernelsPPL 0.1.2).

## 0.2.50

- `brm_nlme_model` attributes an observation on rows other than the subject
  column's to the subjects it reads (before, it refused one whose density
  count was not one per subject-column row: "its densities cannot be
  attributed to subjects"). This covers a fragment's rows read through an
  index (`exp(log_f[f_obs])`), a plate over the fragment's own groups
  (`groups(f_hid => f_ky)`) and an observation that reads no random effect.
  Each density's subject is measured on the pointwise query, moving the η
  blocks of halves of the subjects (2⌈log₂ n⌉ evaluations for n subjects),
  so SAEM, SVI and the per-unit Laplace problem take such models. A density
  that reads several subjects' random effects is refused, naming them; one
  that reads none counts toward the first subject. Each measured
  observation's densities are cells of their own subjects, so
  `brm_nlme_loglikelihood` and the compact cell gradients evaluate one
  subject's. Snag `nlme-model-obser-dd665aca`.

## 0.2.49

- `brm_coordinate_transport` pairs the completions of
  `RKBRMI(brmi; completions = :noncentered)`: each standardized draw
  `<column>.z_mis.<i>` (the free entries of `mi(x)::shares(total, rows)`:
  `<column>.z_free.<i>`) pairs with SBBRMI's centred entry
  `<column>_y_mis.<i>` (`<column>_y_free.<i>`) as a `:completion` pair, and
  the part moves through `s = location .+ scale .* z` on Stan's unconstrained
  entries (the values under `Normal`, their logs under `LogNormal`), with the
  law's location and scale RK computes at the point; they may read any
  coordinate, another completion's values included. `brm_rk_point_to_stan`,
  `brm_stan_point_to_rk`, `brm_stan_gradient_to_rk` (the location and scale
  pulled back by reverse-mode Enzyme) and `brm_stan_logdensity_to_rk` (plus
  the log-Jacobian `sum(log, scale)`) move such points, gradients and
  densities, so an NLME fit of the non-centered lowering reaches the same
  BRMI's Stan program. Before, those draws stayed unpaired and the transport
  refused the model. The transport records each part in its new field
  `completions` (the struct gains `completions` and `completion_laws`; the
  5-, 7- and 8-argument constructors are kept); reading
  `logdensity_offset` from a transport with one is an error naming
  `brm_stan_logdensity_to_rk`, and the permutation helpers `brm_rk_to_stan` /
  `brm_stan_to_rk` refuse it. `brm_check_coordinate_transport` compares each
  part's Stan entries with the values RK computes from its draws and returns
  their count as `completions`. Snag `coordinate-trans-23993804`.
- `brm_nlme_joint_map` and `brm_nlme_joint_start` accept non-centered
  completions read as unit draws: their family of fixed unit variance has no
  scale or factor, and the start maps their draws to Stan again once it has
  written the covariance, since the law's location or scale may read it.
- RKBRMI's non-centered completion block also binds its law's location and
  scale to block locals (`<column>.y_mis_location`, `<column>.y_mis_scale`;
  `y_free_location` / `y_free_scale` for free entries), which the transport
  reads by name. No density reads them (the value still reads the law's
  expressions), so the density, its gradient and the coordinates are
  unchanged.

## 0.2.48

- A nested NLME model (`brm_nlme_model` with `subject_group` /
  `nested_groups`) whose observations have subject cells now evaluates one
  unit on its own cells: `brm_nlme_loglikelihood_and_gradient`,
  `brm_nlme_unit_problem` and SAEM's per-subject population gradient take one
  compact cell sampler set per distinct subject block length, as flat models
  do, instead of a whole-model gradient with the other units' effects at zero.
  `brm_two_stage_fit` therefore samples nested units on `threads` tasks (each
  with its own samplers); before, a nested model sampled on one thread. Only
  a nested model without subject cells keeps the whole-model route and one
  thread. A unit's cost is its own cells' only as far as RK computes each
  cell's reads at its rows (ReactiveKernels 0.1.6 with the scalar totals
  cells of 0.2.47); a totals cell's gradient reads its `hcat` design from
  views, which needs the Enzyme `dogfood` line, so on registered Enzyme such a
  model's unit gradient raises `IllegalTypeAnalysisException` where it was
  slow before.
  Each compact cell call costs about 7 µs, so a unit gradient is cheaper than
  the whole-model one only while the unit holds less than about a twelfth of
  the model: 18.4 ms against 26.7 ms for 12 units of 2,795 cells, but 0.23 ms
  against 0.035 ms for 3 small regions (ReactiveKernels snag
  `compact-cell-sam-7b0032c9` asks for one call per unit).

## 0.2.47

- On RKBRMI, an in-cell observation whose response holds one value per cell
  (a `@plate` totals cell's `total[k] ~ Normal(sum(exp.(log_w[rows[k]])), …)`)
  emits its arguments as one scalar per cell and observes them as they are,
  instead of `ones(length(total[k])) .* s` cells flattened by
  `flatten_cells`. RK can then attribute response row `k` to cell `k`, so a
  compact cell gradient (`brm_svi_fit`, the NLME cell queries) costs that
  cell's own rows. On the regional panel of `test/nlme_panel_fixture.jl`, one
  unit's totals cells cost 141,888 B per gradient at both 3 and 9 regions,
  where they grew from 632,016 B to 1,624,032 B before. The emitted program
  no longer reads such a response inside the cell, so its cell input port
  (`<kernel>_input_<y>`) is gone from the RK inputs; densities are unchanged.
  The totals' Reverse gradient differentiates an `hcat` design read from
  views, which needs Enzyme dogfood `d37cb0b4` or later and ReactiveKernels
  0.1.6; registered Enzyme raises `IllegalTypeAnalysisException` there.
- BRM's test environment runs the Enzyme `dogfood` line (`test/setup_env.jl`,
  user decision `0n0kgfh`) and ReactiveKernels 0.1.6, so it builds only on a
  KB fleet host with the dogfood libEnzyme build (a Linux fleet host). On it,
  `test/rk_enzyme_threads.jl` (concurrent-GC gradients),
  `test/plate_index_into.jl` and `test/rk_structured_consumer.jl` pass.

## 0.2.46

- `brm_coordinate_transport` pairs a stratified `gr(g, by = b)` random-effect
  block: each stratum's scales by margin and its correlation factor, by the
  `b` level, and the standardized draws by (level of `g`, margin). An RK point
  or draw therefore reaches the same BRMI's Stan coordinates
  (`brm_rk_point_to_stan`, `brm_stan_point_to_rk`), and `brm_nlme_joint_map`,
  `brm_nlme_joint_start` and `brm_nlme_conditional_problem` accept such a
  block: an NLME estimate's per-stratum covariance and each level's natural
  effect become that stratum's Stan scale and the level's standardized draw.
  Before, the block's coordinates stayed unpaired and both routes refused the
  model. A stratified pair's address carries `by` and `stratum`, and a
  stratum's factor in `transport.correlations` its `stratum`, `rk_index` and
  `stan_index`. Snag `stratified-block-7a992e61`.
- `brm_nlme_view` reads a stratified block with more than one margin,
  `(1 + x | p | gr(g, by = b))`, as one covariance family per stratum with its
  own correlation factor, as it reads a one-margin block. Before, it refused
  the block (`declaration … .L.2 owns no packed coordinate`): it claimed
  per-stratum declarations `L.<s>`, while RK packs every stratum's factor in
  one `K × K × levels(b)` value with coordinates `L.<m>.<s>`. `brm_nlme_model`,
  `brm_nlme_start` and the NLME fits then take such a block. BRM todo `1srx3ud`.
- `RKBRMI` reads a stratified block's scales at each row's stratum label when
  its margins' SD laws differ (`sd(mu, p, x) ~ …` on
  `(1 + x | p | gr(g, by = b))`). Before, it collected the per-margin scale
  vectors into a matrix with rows `1:S` and indexed that by the `b` label, so
  a String label failed with `ArgumentError: invalid index`. Blocks whose
  margins share one law, and `b` coded `1:S`, were unaffected.

## 0.2.45

- `RKBRMI` evaluates a model-scope `logistic` elementwise, as it does `exp`
  and `log`, and as SBBRMI's `inv_logit` does: `p = logistic(lp + g[rows])`
  over a vector, `e = logistic(b) * exp(r)` over a scalar and a `logistic`
  inside a likelihood argument (`y ~ Normal(p + b * logistic(a), sigma)`) emit
  `logistic.(...)`. Before, RKBRMI emitted an undotted `logistic(...)`, which
  ReactiveKernelsPPL refuses as a value ("calls `logistic`, which only lowers
  in `.~` responses"; from ReactiveKernelsPPL 0.1.2, "`logistic` over a vector
  needs dots").
- A data-only `q = logistic(x)` of a data column is a data field on both
  backends, like `q = exp(x)`; before, it stayed a model value.

## 0.2.44

- `RKBRMI(brmi; completions = :noncentered)` lowers `mi(x)::shares(total, rows)`
  (before, it refused it): the grouped entries' coordinates, the centred ones
  that `brm_coordinate_transport` pairs with Stan's `y_shares`, are
  standard-normal draws `x.z_shares`, and each group observes the rest of
  their density (the law at its entries and the shares' log-Jacobian, less
  the draws' standard-normal density), so the density is the centred one
  under any law. The entries of no group need a location-scale law, as for
  any non-centered completion. `:pointwise` holds the group terms as the
  observation of one placeholder per group (`x_shares_weights`).
- `brm_nlme_view` reads those coordinates as unit draws: each is an instance
  of a size-1 family fixed at 1 in the subject owning its group's rows, and
  the group's term belongs to that subject, so `brm_nlme_model`, SAEM, SVI
  and the per-unit Laplace problem run, and the two-stage fit's unit problems
  differ from the full RK density by their unit alone. A group whose missing
  entries lie on rows of several subjects is refused by name. A centred
  shares completion is refused, naming the non-centered lowering: its
  density is a prior term reading the law, whose arguments may read the
  units' random effects, and the NLME paths evaluate the population prior
  with every random effect at zero. Before, a completion without free
  entries failed with `internal: declaration x.y_free owns no packed
  coordinate`, and one with them was read as shared coordinates in that
  population prior. Snag `nlme-view-shares-f1cfaa71`.

## 0.2.43

- `brm_start(rk)` and `brm_start(sb, stan_model)`, with no initial values,
  compute a start from the data. Pathfinder runs over the population
  coordinates with every unit's random effects integrated out by a Laplace
  approximation (`brm_laplace_problem`), from a point drawn within one unit
  of their prior medians (unconstrained scale); a start is a draw from its
  Gaussian fit, with each unit's effects drawn from its own Laplace Gaussian
  (`brm_laplace_draws`). Each group starts near its own value and each
  block's SD near the groups' spread, with no values written by hand.
  `chains = n` returns `n` independent draws from that fit for a sampler's
  per-chain `init`; a failed Pathfinder run raises. The units are
  `brm_nlme_view`'s (`subject_group`, `nested_groups`, `shared_groups`).
  Its cost is the Laplace problem's: a few model gradients per evaluation for
  regression-shaped models (the row-structured Laplace), many more for the
  whole-model Laplace. Initial
  values go on top of a start through `base`:
  `brm_start(sb, model, inits; base = brm_start(sb, model))`;
  `brm_start(x, inits)` without `base` keeps its zero base. Needs Pathfinder
  loaded (a new weak dependency; WarmupHMC loads it) and, for the default
  `ad_backend`, Enzyme and DifferentiationInterface. A model `brm_nlme_view`
  does not partition into units, and an SBBRMI with exact total-coefficient
  blocks, are refused with the reason.
- `brm_laplace_problem(rk; structured = :auto)` no longer gives the
  row-structured Laplace to a model with observations that are not regression
  responses: a `@plate` cell's, or one whose distribution reads a model value
  (`y ~ Normal(m, sigma)` with `m = …`). The row structure has no terms for
  them, so it was built without them, a marginal that left those observations
  out. Such models take the whole-model Laplace; `structured = true` refuses
  them with the reason.

## 0.2.42

- An omitted response whose law is discrete (`Poisson`, `Binomial`,
  `BetaBinomial2`, `NegativeBinomial2`, `Bernoulli`, `BernoulliLogit`,
  `BinomialLogit`, also under `truncated`) is drawn from the law its fitted
  twin's predictive draw uses: with `c` omitted, `c ~ Poisson(exp(eta) * w)`
  draws `poisson_int_rng(…, exp(eta) .* w)`, as `c_gen` does when `c` is bound.
  Stan has no discrete parameters, so such a statement is always an observation.
  Before, it was lowered like a prior, and the prior program failed to build:
  `logistic(...)` reached StanBlocks untranslated ("`tracetype` not defined for
  logistic(::real)"), vector products stayed `*` and failed stanc, and
  `truncated` over a discrete family was refused ("a sampled truncated prior
  requires a continuous scalar value").
- `BetaBinomial2(trials, mean, precision)` lowers with its response omitted and
  in a `@plate` cell, bound or omitted, as
  `beta_binomial(trials, mean .* precision, (1 - mean) .* precision)`. Before,
  each was refused: "`BetaBinomial2` derives outcome structure from observed
  response values …". Its outcome structure is its trials argument. `Ordinal`,
  `OrderedLogistic`, `CategoricalLogit` and `Multinomial` keep that refusal.
- A prior's arguments, and so an omitted continuous response's, spell Julia
  callables as likelihood arguments do: `logistic` as `inv_logit`, `normcdf` as
  `Phi`, `vcat` as `append_row`, `fill` as `rep_vector`, and so on. Snag
  `prior-draws-refu-aeb3b1e0`.

## 0.2.41

- `brm_nlme_view` (and `brm_nlme_model`, `brm_nlme_fit`, `brm_svi_fit`,
  `brm_laplace_problem` and the other NLME entry points, which pass it on) take
  a nested grouping's parent labels as a vector as well as by column name:
  `nested_groups = (g = data.g_region,)`, row-aligned with `g`. A backend keeps
  only the columns its formulas read, so a parent column no formula reads was
  refused as absent; it is now passed as labels, which are checked as a column
  is. By name, such a column is refused as unread, and the refusal shows the
  labels spelling.

## 0.2.40

- A `@plate` cell may read one vector through several `groups` bindings:
  `eta[rows1[k]]` and `eta[rows2[k]]` read the same formula predictor or data
  column at two row sets, each an independent gather, for example one sum per
  class with a coefficient each. Before, `@brm` refused the second read
  (`` would both bind cell name `eta`; rename one source before the plate ``),
  and that rename was not reachable for a predictor. On SBBRMI each read now
  gathers into its own data name, so a frozen `reprocess` replays both.
  Snag `reading-one-form-4a7413e7`.

## 0.2.39

- `RKBRMI` lowers a response location or scale computed inline from model
  values as it lowers the same value assigned first:
  `y ~ NegativeBinomial2(exp(dev) * (exp(w) * x + z), phi)` and
  `mu = exp(dev) * (exp(w) * x + z); y ~ NegativeBinomial2(mu, phi)` are one
  model on both backends. Before, a model whose other statements kept it on the
  formula route refused it ("mean must be the linear predictor `dev` itself").
  A predictor read bare, or bare inside `logistic(eta)`, `TDist(nu)`, Gamma's
  `mu/alpha` or Beta's `mu*kappa` / `(1-mu)*kappa`, keeps its formula
  spelling. An inline count rate or mean (`Poisson`, `NegativeBinomial2`, …)
  also needs ReactiveKernelsPPL 0.1.2 (RK main `f9a5c9c41`) or later;
  earlier RKPPL refuses it with `broadcast the link`.

## 0.2.38

- `RKBRMI` lowers `cdar(step; by=group, cor=C)`, the per-group stationary
  AR(1) walk, with SBBRMI's law: the marginal SD `sigma` and persistence `rho`
  (their stated priors and known values included), standardized innovations
  on the group × step grid, and the walk read at each row's group and step.
  `brm_coordinate_transport` pairs its coordinates with SBBRMI's. A frozen
  `reprocess` of an RK model with a `cdar` term (forecasts) is still refused.
- `brm_nlme_view` reads a `cdar` walk whose groups are the units, or nest in
  them, as unit draws: each group's innovations are one block of its
  subject, in a family fixed at the identity, and `sigma` and `rho` are
  shared latents. `brm_nlme_model`, `brm_laplace_problem`, `brm_svi_fit` and
  `brm_nlme_fit` (SAEM, empirical Bayes) take such models, and
  `brm_nlme_estimates` reads the walk's values by its term name. A `cor=` that
  couples groups of different units keeps the walk shared as a whole.
- `nested_groups` may also name the `by` grouping of a `cdar(...)` or grouped
  `hsgp(...)` term that no random effect uses, and `shared_groups` may name a
  `cdar` walk's `by` grouping, which keeps the walk shared.

## 0.2.37

- `using BayesianRegressionModels` binds the link and special functions BRM
  lowers: `logit`, `logistic`, `log1pexp`, `logexpm1`, `log1mexp` and
  `logsumexp` (re-exported unchanged from LogExpFunctions.jl) and `normcdf` and
  `norminvcdf` (from StatsFuns.jl). A model module needs no
  `using LogExpFunctions: logit` for a `logit(mu) ~ 1 + x` link any more; before,
  calling the builder raised `UndefVarError: logit not defined`. They are the
  functions SBBRMI spells as Stan builtins and the links whose inverse is one of
  them, kept complete by `test/exported_link_functions.jl`. Importing
  LogExpFunctions.jl or StatsFuns.jl as well stays unambiguous. A module that
  defines its own function of one of these names keeps it, provided it defines
  it before reading the name.

## 0.2.36

- `reprocess(sb, rows; resample_groups=[:g])` on an SBBRMI accepts the `by`
  column of a `cdar(step; by=g, cor=C)` term. It redraws every level of `g` the
  rows name, also levels the fit did not see, so a model with `cdar` can forecast
  whole held-out groups. Each redrawn level's path over the whole step grid (and
  any appended forecast steps) is drawn in generated quantities from the fitted
  `sigma` and `rho`, starting from the stationary law. The draw is conditional
  on the fitted levels the rows do not name, which keep their fitted paths;
  with `C = I` the levels are independent. The fit's unconstrained coordinates
  stay the replay's. A level the fit did not see needs `C` over the sorted union
  of the fitted and the rows' levels, read from the `cor=` data field of the
  replay data; its fitted block must equal the fitted `C`. A plain `reprocess`
  still refuses an unseen level, and its error now names `resample_groups`.
  With `freeze_constants=false` the redraw is refused (the fresh template
  rebuilds the term on the replay's levels alone). Every `cdar` program gains
  one data integer, two data matrices and one empty parameter vector
  (`eta_lev`), so its source and descriptor id change; its density and
  unconstrained coordinates do not. Snag `cdar-replay-new-57df8982`.

## 0.2.35

- `adaptive_centering_problem` centres a random-effect cell on the total of
  every term its level sits in, so its `c = 1` coordinate is that total:
  - the intercept or slope coefficient (as since `303dafff`);
  - for an intercept cell, the level of each `factor(f)` population term the
    level sits in (its cell mean or treatment contrast);
  - the effect of each coarser grouping of the same predictor that holds the
    level, nested or crossed, when that grouping's cell for the term is a
    scalar one.

  For example, `log(w) ~ 0 + factor(cov) + (1 | sec) + (1 | pair)`, with each
  `pair` inside one `cov` level and one `sec` level, centres a pair on
  `beta[cov] + b_sec[sec]`. Before, such a cell was centred on 0 (no intercept,
  and nested), which left the factor level, the section and the pair on a
  ridge only the priors pin.
  - **Behaviour change:** a nested grouping's cells (`(1 | g)` inside
    `(1 | band)`) are no longer centred on 0. They are centred on the intercept
    plus the enclosing level's effect.
  - **Unchanged:** a level inside a correlated grouping's cell keeps location 0.
    So do blocks compiled centred.
  - **Pair order:** containing blocks now come before the blocks they contain.
    A model declaring a nested grouping before its container sees its cells,
    and a per-cell `centeredness=` vector, in that order.
  - `adaptive_centering_controls` names every coordinate a cell's location
    reads in `location`, joined by ` + `.
  - The sampled active margins of a shared `|ID|` block whose other response
    is omitted (`<bucket>_active`) now carry their margin labels. They are
    located like the ordinary block of a model without the omitted response,
    and `adaptive_centering_controls` labels them. Before, they were always
    centred on 0.

  Snag `brm-zone-8-adapt-1b407672`, decision `1wxltaq`; closes owner todo
  `137ptwv`.
## 0.2.34

- A statement may read a name declared below it, in every position a read can
  stand. `mu ~ 1 + c_key` above `c_key = log(1 + x + exp(log_w) * z)` is the
  model with the two lines swapped, so a covariate computed from parameters,
  an `mi()` completion or data alone is a formula term, a grouping or a
  `standardize(...)` input wherever it is declared, and `effect(mu, c_key)`
  addresses its coefficient. Before, such a term failed on SBBRMI
  (`` expected data-backed NamedColumn for `c_key`, got MissingColumn ``) and
  RKBRMI (`` term `c_key` is not a data column ``) unless the declaration came
  first. A read of a column that a later `mi(y) ~ …` completes reads the
  completion, as a read below it does; before, it read the raw column with its
  missing entries and failed. A read of any other data column stays data, as a
  statement above `x = log(x)` reads the raw `x`. Snag
  `formula-covariat-5673c470`.
- `merge(a::BRMI, b::BRMI)` resolves the same way: a fragment that reads a name
  another fragment declares refers to that declaration, in either order. A
  fragment's binding of a data column it only reads (`m ~ 1 + y`) no longer
  replaces another fragment's likelihood of that column: `merge(likelihood,
  reader)` used to drop `y`'s likelihood from the model without an error.

## 0.2.33

- Groupings crossed with the NLME units. `brm_nlme_view`, `brm_nlme_model`,
  `brm_nlme_fit` (and so `brm_two_stage_fit`), `brm_laplace_problem`,
  `brm_svi_fit` and `brm_nlme_joint_map` take `shared_groups = (:g, …)`: a
  random-effect block over a grouping whose levels occur in several subjects
  (`(1 + x || class)` with every class in every subject) is read as shared
  latents, every coordinate of it (standardized draws, scales, correlation
  factor, Student-t mixing; plain, stratified, level-correlated and
  known-value blocks alike) in θ beside the population coefficients, and the
  subjects stay independent given θ. Every grouping except the subject
  grouping is named once, in `nested_groups` or `shared_groups`; the refusal
  now names the groupings named nowhere and the `nested_groups` keys that are
  no grouping (a column of a joined `|ID|` block among them). A `car(...)`
  field is read as shared latents too (its edges couple its areas), where it
  was refused. `brm_nlme_estimates` names a crossed block with `crossed =
  true` and its levels' `effects`. Before, `brm_nlme_view` refused any such
  model (``nested_groups must name every grouping except `lgroup` ``). Snag
  `crossed-grouping-39d39fcc`.

## 0.2.32

- A predictor holding `cdar(step; by = g, cor = C)` may be read through a
  `@plate` grouping, as in `rows = groups(cell => cells)` with
  `tot[k] ~ Normal(sum(exp.(lp[rows[k]])), sigma)`. `C` has one row and column
  per level of `g`, not one entry per row of the predictor. Before, SBBRMI and
  RKBRMI counted its `P × P` entries as rows and refused the predictor with
  "`lp` read through `cell`: `lp` has 160000 entries (data vector `C`) …",
  whether `C` was a data field or computed by `constant(...)`. `cdar`'s `cor`
  is now skipped like `cor` on `gr` and `hsgp` (0.2.5). Snag
  `cdar-cor-matrix-c8278be6`.

## 0.2.31

- `mi(x)::shares(total, rows) ~ Law(…)` with `rows = groups(g => labels)`
  declares a completion whose missing entries have known group sums: the
  completed `x[rows[k]]` sums to `total[k]`, the group's whole total, observed
  entries included. Per group the missing entries are the residual times
  shares (the bijection of a `T::shares(total)` cell latent), with the law's
  density at the entries plus `sum(log.(x)) - log(residual)`: the exact
  conditional of the law given the sum. A group with one missing entry holds
  its residual; missing entries of no listed group stay free. Positive laws
  only. Every formula reads the completed column as before.
  - SBBRMI: coordinates `x_y_free` and `x_y_shares`. The residuals are
    observed (`x_shares_residuals`), so they inform the law even when nothing
    reads the completion, with a pointwise density per group and a predictive
    draw of each group's sum.
  - RKBRMI: the same coordinates (`x.y_free`, `x.y_shares`, the grouped
    entries one joint latent), paired by `brm_coordinate_transport` (relation
    `:grouped_shares`).
  - A frozen `reprocess` keeps the groups and reads new totals.
  - Refused: `resample_covariates` of such a column, RKBRMI
    `completions = :noncentered`, real-valued laws.
  - The scientific description states the constraint.
  - Snag `mi-completion-wi-54222432`, design decision `0guq37f`.

## 0.2.30

- A data column that only a `name = constant(expr)` reads may hold `missing`.
  `expr` takes the column whole (`c = constant(mean(skipmissing(y_data)))`)
  and the model reads only the constant. `SBBRMI` and `RKBRMI` built such a
  model, but `brm_descriptor`, and with it `brm_start` on `SBBRMI`,
  `brm_description`, `prune_responses` and `modeled_covariates`, collected the
  column as model data and refused it ("data column `y_data` contains
  `missing` values"). They now collect the columns the backend does. A column
  the model itself reads still refuses its missing cells. Likewise, a
  `rows=`-masked HSGP axis that a constant also reads keeps its mask on those
  paths, and an `mm(...)` grouping that a constant also reads stays
  Julia-side.

## 0.2.29

- `brm_svi_fit` fits units whose own rows pin them far more tightly than the
  N(0, I) start of their factors, such as a probe's year of daily rows (40
  probes x 366 days with five random-effect margins each). Its per-unit
  natural-gradient step used to multiply such a unit's precision by up to 1e8
  in one visit and then throw `PosDefException`. Each unit in the batch is now
  evaluated at an antithetic pair of draws, `m ± U⁻ᵀε`. Their half difference
  gives the curvature estimate, which cancels the gradient at the mean. The
  step is shortened per unit so that the unit's precision changes at most
  2.5-fold along any direction and its mean moves at most one sd of its factor
  per visit. The precision update is computed in square-root form, so it is
  positive definite in floating point too. An iteration evaluates each batch
  unit twice, so it costs about twice as much as before. Snag
  `brm-svi-fit-posd-0fcb769c`, todo `15id1zs`.

## 0.2.28

- A flat grouped response (`y ~ Normal(m, sigma)` over interleaved rows, no
  `@plate`) is now evaluated one subject at a time: each row is an RK cell of
  its row's subject. `brm_nlme_loglikelihood[_and_gradient]`,
  `brm_nlme_unit_problem`, `brm_two_stage_fit` and `brm_svi_fit` accept such
  models instead of refusing them. When RK computes the row's predictor at
  that row only (a population-PK model, a regression), one subject's work
  does not grow with the number of subjects. Online SAEM keeps the batched
  population gradient for them, since one call per row costs more than a
  lockstep sweep.
- `brm_svi_fit` fits flat-row grouped and nested models. It takes
  `subject_group` and `nested_groups`, as `brm_nlme_model` does; a nested
  model's units are evaluated through one compact cell gradient set per
  distinct block length, and each unit's variational factor has its block's
  own length:
  `diagnostics.q.M`, `.Λ` and `.U` are vectors with one entry per subject
  (they were a `d × N` matrix and `d × d × N` arrays). An iteration costs its
  batch's cells: a cell that computes whole-cohort values (the regional
  panel's totals and completed-covariate rows) costs about one full gradient.

## 0.2.27

- A forecast continues an `rw(time)` or `cdar(step; by = g, cor = C)` walk.
  `reprocess(fit, rows)` (the default `freeze_constants = true`) keeps the
  fitted grid and appends the steps after its last one; their innovations are
  drawn in generated quantities from their `N(0, 1)` prior, so every level
  continues from its fitted state (`delta[g, new] = rho * delta[g, last] +
  sigma * sqrt(1 - rho^2) * (L * eta_new)[g]`). The forecast program keeps the
  fit's unconstrained coordinates, so the fit's draws feed it and `:predict`
  runs. Before, the replay grew the walk's innovations as parameters, and
  `:predict` with the fit's draws failed with a `DimensionMismatch`. A replay
  on the fitted grid is the fit's own program. **Breaking:** a prediction
  replay with a step inside the fitted grid that the fit did not have, or
  before it, is refused (it would have shifted every later innovation onto the
  wrong step); `freeze_constants = false` still samples every step of the
  replay's grid. Every `rw`/`cdar` program gains the data
  `<term>_n_new_steps` (0 in a fit) and an empty `<term>_z_new` /
  `<term>_eta_new` (descriptor component `:auxiliary`), so its Stan source and
  descriptor id change; the density and coordinates do not.
- `adaptive_centering_problem` adapts `cdar` walk cells beside ordinary, R2D2,
  HSGP and car cells in one wrapper, and in the `ranef_order = :learned`
  wrapper, after the car cells. A model without walk cells keeps its pair
  order and checkpoints, and a walk-only model keeps its own plan. Before,
  such a model was refused ("cannot yet mix cdar walk cells"). Walk cells
  beside exact totals or S2Z contrasts are still refused.
- The `cdar` docstrings call `sigma` what the program makes it, the marginal
  (stationary) SD of each deviation; its innovation SD is
  `sigma * sqrt(1 - rho^2)`. Snag `per-group-statio-059ae6f6`.

## 0.2.26

- A `@plate` cell reads a linear predictor none of whose random-effect
  groupings lists one label per row, such as a class over the cells
  (`log(cv) ~ 1 + (1 | cell_class)` read as `cv[k]`), on SBBRMI and RKBRMI.
  Each grouping is an ordinary random effect of its row, as in brms, and the
  predictor rides on the cells the plate's other inputs define (a predictor
  whose grouping labels the rows, a `groups(g => labels)` binding's labels, or
  the pre-grouped data columns), or on its own rows when nothing else defines
  them. Its data vectors, grouping columns included, need one entry per cell.
  Before, beside a binding SBBRMI refused it ("... already labels them by
  `cell_class`"), and elsewhere both backends refused it as long-format data
  ("needs pre-grouped per-subject data"). A binding's cell label vector with
  repeated labels is still refused. Snag `cell-lp-with-a-c-3d6db673`.

## 0.2.25

- `brm_start` sets the scales and correlation of a stratified
  `(… | ID | gr(g, by = b))` block, each stratum (level of `b`) having its own.
  `ID = (; sd)`, `(; cor)` and `ID = Σ` set every stratum; `stratum => value`
  pairs set the listed strata, `sd = ["small" => 0.4, "large" => [0.6, 0.2]]`,
  `cor = ["small" => C]`, `ID = ["small" => Σ]`, and unlisted strata keep their
  values at `base`. Pairs on a block that is not stratified are refused.
  Before, SBBRMI refused `sd` (`` `|ID|` expects Stan value `b_…_log_scale`,
  which the compiled model does not declare ``) and looked up `cor` under the
  block-wide factor name, which a stratified block does not emit; `effects`
  alone already worked. RKBRMI now takes a stratified block's `sd`, `cor` and
  `effects` as SBBRMI does instead of refusing the block, so
  `brm_nlme_start(m, inits)` takes them too for a one-margin block
  (`brm_nlme_view` does not read a multi-margin stratified block yet, todo
  `1srx3ud`). Snag `stratified-block-73231199`.

## 0.2.24

- A gather `x[idx]` lies on the rows of its index. A predictor on its own rows
  that reads another part's values through a model-scope gather
  (`c_b = c[pos_b]`, `z_b = z[pos_b]`) is sized by the gather's index, so a
  `@plate` cell may read it through a grouping over those rows
  (`rows = groups(g_b => cells)`, `log_b[rows[k]]`). Before, when the gathered
  value read data columns of its own rows (`z = w * (v - log(y)) / 2` with
  `mi(y)`), both SBBRMI and RKBRMI took those columns for the predictor's rows
  and refused the grouping (`` `log_b` has 6 entries (data vector `w`) but
  `g_b` has 5 ``). RKBRMI also takes a gathered model value (`c[pos_b]` of an
  `mi()` completion) as a predictor term, as SBBRMI did, instead of refusing it
  as not a data column. Snag `rk-backend-predi-9a0c2121`.

## 0.2.23

- `brm_coordinate_transport` pairs grouped HSGP terms, `hsgp(x...; by = g)`,
  so an RKBRMI fit's draws (`brm_svi_fit`, `brm_two_stage_fit`, a cut fit, …)
  reach SBBRMI's constrained names and every reader that takes them:
  `brm_multigroup_coherence` and `brm_multigroup_field` for
  `cor = multigroup((x, y); k)`, `brm_ranef_draws`, `population_draws`. Paired:
  the length scale and amplitude, or a hyper-predicted one's intercept,
  level-effect scale and level effects (`log(sd(hsgp(x))) ~ 1 + (1 | g)`) by
  level label; the term's own spatial scale under `multigroup((x, y); k)`; and
  the standardized weights by level label and basis function, or, under
  `cor = multigroup((x, y), …)`, by inducing point and basis function. `cor =
  Omega`, `multigroup(Omega, tau)` and declared `lambda` or inducing positions
  pair as their own declarations. `brm_nlme_joint_map` and the Stan subject-draw
  targets still refuse such a model. Snag `read-brm-svi-fit-bb7a9be0`.
- `brm_coordinate_transport` pairs a declared vector, `x[1:n] .~ law` (for
  example the free inducing positions of `multigroup((x, y), lambda; method =
  :inducing, inducing = (px, py))`), element by element, each element under its
  scalar law as an authored scalar pairs. A vector family the transport does
  not pair is refused as `:unsupported_coverage` instead of failing with a
  `KeyError`.

## 0.2.22

- A model description covers the comparisons `==`, `!=`, `<`, `<=`, `>` and
  `>=`, so a model deriving numeric indicators the documented way
  (`bottle = 1.0 * (vessel == 2) + 1.0 * (vessel == 3)`) is complete instead of
  listing each comparison as a coverage gap. A comparison used as a value is
  written as the indicator `\mathbf 1\{\mathrm{vessel} = 2\}`, the notation
  `factor` dummies already use, instead of `\mathrm{==}\left(\mathrm{vessel}, 2\right)`.
  `|` and `&` joining comparisons (in a `@plate` cell) are one indicator of
  their logical or/and, `\mathbf 1\{v_{i} = 2 \lor v_{i} = 3\}`, a nested
  connective in parentheses. A formula's `(1 | g)` and `a & b` are unchanged.
  Snag `description-cove-e12e9953`.

## 0.2.21

- **Breaking:** on RKBRMI, a predictor written with a link is its
  response-scale value under the name you wrote, and its linear predictor
  carries the link: `log(mu) ~ 1 + x + (1 | g)` is `log_mu = …` and
  `mu = exp.(log_mu)`, `logit(p) ~ …` is `p = logistic.(logit_p)`. So
  `want=(:mu,)` and `rk_draw_values(rk, draws, (:mu,))` answer μ, and
  `log_mu` answers log μ. Before, a model of formulas and their responses
  (RK's structural route) named the linear predictor `mu`, which then held
  log μ; a model with computed values already followed this rule. To read the
  linear predictor, ask for `log_mu` (`logit_p`, …). The responses still read
  it through their link-scale families (`NegativeBinomial2Log.(log_mu, …)`),
  so densities and gradients are unchanged (snag `rk-node-of-a-lin-d8216a61`),
  with one exception on registered Enzyme. For a lone linked intercept with
  a literal `BetaBinomial2` precision
  (`logit(mu) ~ 1; c ~ BetaBinomial2(n, mu, 5.0)`), the plain Enzyme Reverse
  gradient now raises `EnzymeMutabilityException` ("cannot be proven
  readonly") on Enzyme 0.13.216. Enzyme's dogfood line from `9d920e1f`
  differentiates it exactly (Enzyme snag `readonly-proof-h-bcbe23d3`).

## 0.2.20

- Long-format data with a plate over each subject's rows,
  `@plate for p in groups(subject; order = t)`, have per-subject cells:
  `brm_nlme_loglikelihood`, `brm_nlme_loglikelihood_and_gradient` and
  `brm_svi_fit` evaluate one subject's cell. The cell's densities (its `Normal`
  entries, or an `AR1Normal` series) belong to the subject owning the cell's
  rows. Before, per-subject cells needed one row of the grouping column per
  subject, and an `AR1Normal` cell was refused as having densities that cannot
  be attributed to subjects. An `AR1Normal` observation is not an independent
  Normal one, so such a model declares no Gaussian observations.
- The refusal for coordinates without an NLME role names the declarations that
  own them instead of pointing at `mm(...)`. Snag `brm-svi-fit-refu-be4efadf`.

## 0.2.19

- On RKBRMI, the graph partitions each ragged join of an `@plate for` cell
  once per evaluation, however many columns the cell reads through it. With
  `ops = groups(op_subject => subject)`, a cell reading `op_time[ops[i]]`,
  `op_amount[ops[i]]` and `log_F[ops[i]]` computed the `op_subject` partition
  three times on every call of a reader whose design is a runtime input; the
  further columns now read the first one's partition through
  `brm_ragged_rows_shared`, which checks only their own length against the
  grouping column, with the same message. A join is its grouping, cell label
  and `order=` columns. Each partition also allocates only its cells, with no
  per-row position buffer beside them. Values, densities and refusals are
  unchanged. A program printed by this version names `brm_ragged_rows_shared`,
  so replaying it needs 0.2.19 or later. Snag `ragged-partition-4ef21f93`.

## 0.2.18

- `adaptive_centering_problem` adapts a grouped HSGP whose levels are
  correlated, `hsgp(x...; by=g, cor=Omega)` with `Omega ~ LKJCholesky(K, eta)`
  or a known correlation matrix, and one whose levels have their own scales
  through a hyper-predictor (`log(sd(hsgp(x))) ~ 1 + (1 | g)`, or the length
  scale's), with or without `cor=`. Before, the first was refused at
  construction and the second failed resolving the term's marginal SD. Basis
  function `b`'s level weights `diag(s_b) * L * z_b` adapt like one group of a
  correlated random-effect block: each level is centred on its conditional mean
  given the levels before it (the grouping's level order), so `c=1` is the
  level weight. The cells follow the HSGP cells in the pair order and
  `adaptive_centering_controls` reports them as `:hsgp` rows with `group`,
  `level` and `rank`. A multigroup `cor=` is still refused. Models without such
  a term keep their pair order and arithmetic. Snag `adaptive-centeri-11062238`.

## 0.2.17

- A printed model (`show(brmi)`, `string(structure_of(m))`,
  `string(priors_of(m))`, `show(builder)`) writes indexing, field access,
  prefix operators, ranges and aliased families as the model wrote them:
  `field[sk]` (was `getindex(field, sk)`), `state.a` (was
  `getproperty(state, :(:a))`), `-k * t` (was `-(k) * t`), `x[1:3]` (was
  `x[Colon(1, 3)]`), `m = a - b` (was `m = (a - b)`), and `LocationScale(...)`
  and `Categorical(...)`, which BRM exports (were Julia's names
  `AffineDistribution(...)` and `DiscreteNonParametric(...)`, which a model
  using only BRM cannot re-parse).
  `(-k)^2` and `(-1)^c` keep their parentheses on the built model and the
  builder; the builder printed `-k ^ 2`, which re-parses as `-(k ^ 2)`. A
  statement whose side is a random-effect bar keeps its parentheses on the
  builder too, `y ~ (1 | g)` (it printed `y ~ 1 | g`). Snag
  `brm-print-author-33b0b41d`.

## 0.2.16

- The model reads every indexed output of an `@plate for` cell by its name, not
  only the cell's last: `tot[s] = sum(x)` followed by `other[s] = x` in one
  cell, then `obs ~ Normal(tot[idx], sigma)` outside it, written after or
  before the cell. Another `@plate for` cell may read it as `tot[i]` too. Before,
  only `other` was a model value, and reading `tot` failed with `Could not find
  tot` (SBBRMI) or as an unknown factor coefficient (RKBRMI). Its per-cell
  reads (`tot[g]`, `sum(tot)`, `sum(tot[idx])`, 0.2.6) mean what they mean for
  the collected output. SBBRMI reads the value StanBlocks already stores for
  the cell, with no second copy; RKBRMI reads its graph value. Density and
  gradient equal the cell with `tot[s]` moved last. A name two cells write is
  refused when the model reads it. Snag `model-scope-read-3649ae8a`.

## 0.2.15

- A term's own parameter takes a known value with `=` on its address, as a
  random-effect SD does: `length_scale(<lp|:>, hsgp(x...)) = value` and
  `sd(<lp|:>, hsgp(x...)) = value` (likewise for `gp`), the smoothing SDs of
  `s(x)` and `t2(x, z)` (a `t2` may hold some of its three), `ar(...)` of
  `dar`/`cdar`, `sd(...)` of `dar`/`rw`/`cdar`/`car` and `mixing(...)` of
  `car`. An anisotropic length scale takes one value per axis (or one for all).
  The value is a numeric constant, a data field or arithmetic over them. SBBRMI
  binds it as the term's own data `<term>_known_<slot>`, a fitted constant
  `reprocess` keeps, and RKBRMI as a constant (`gp`, `hsgp`, `dar`, `car`). A
  known length scale replaces the HSGP's default declaration like an explicit
  prior, so its validity floor does not bind it. `brm_term_coordinates`
  errors for a known role, naming the value; transport, adaptive HSGP
  centering and the HSGP diagnostics read it as a constant, and
  `brm_description` lists it as `Dirac(value)`. Refused with their reasons:
  `latent(...) = value`, `simplex(...) = value`, and a known value beside a
  hyper-predictor of the same parameter. Snag `hsgp-length-scal-200dd332`.
- The parse error for `=` on an address that takes no known value now names
  the term-parameter addresses that do.

## 0.2.14

- On RKBRMI, a plate output whose cells hold vectors is one vector per cell at
  model scope, as on SBBRMI: after `cnt[s] = v` in `@plate for s in …`,
  `sum(cnt)` adds the cells elementwise, `sum(cnt[idx])` adds the cells `idx`,
  `cnt[g]` is cell `g`'s vector and `sel = cnt[idx]` is those cells, for
  vectors of fixed width and for vectors whose length follows the cell's data.
  From 0.2.6 to 0.2.13 these reads raised an error on RKBRMI. Needs
  ReactiveKernels 0.1.2 and ReactiveKernelsPPL 0.1.1 (`e32d442c`,
  ReactiveKernels snag `summing-a-plate-eba2648d`); the test environment pins
  it. With an older ReactiveKernels the reads raise the error as before.

## 0.2.13

- `reprocess(sb, rows; resample_groups = [:g])` on SBBRMI draws new levels of
  a grouped HSGP, `hsgp(x...; by = g)`, as it draws new levels of a
  `(… | g)` block: each new level's standardized basis weights are drawn
  fresh, `z ~ Normal(0, 1)`, in generated quantities and scaled by the
  spectral density at the draw's fitted length scale and amplitude. With a
  per-level hyper-predictor, `log(sd(hsgp(x))) ~ 1 + (1 | g)` or
  `log(length_scale(hsgp(x))) ~ 1 + (1 | g)`, the new level's hyper effect is
  drawn from the fitted SD with it. The same holds for `cv_groups = [:g]`.
  Before, both refused (`no cv-contagious size local`). Still refused, by
  name: a grouped HSGP with `cor = …` (the correlation covers the fitted
  levels only, todo `0lopk07`) and one with `orthogonal_to = …` (each level's
  projection is fitted on that level's training rows, which a new level does
  not have). Snag `resample-groups-6a6b2d58`.
- On RKBRMI, `reprocess(rk, rows; resample_groups = [:g])`,
  `rk_design_binder(rk; resample_groups = [:g])` and
  `RKBRMI(brmi, state; resample_groups = [:g])` refuse a `g` that groups a
  grouped HSGP, naming it: the term has no input for new levels' weights yet
  (todo `10h1myt`). Before, a design that reused the fitted labels replayed
  with the fitted levels' weights as the new levels', and any other design
  failed as a changed program.

## 0.2.12

- `population_draws(…; groups = :g)` and `population_model(sb; groups = :g)`
  treat a grouped HSGP, `hsgp(x...; by = g)`, as one of `g`'s effects: its
  standardized basis weights are zeroed, so the term is exactly zero on every
  row, and so are a per-level hyper-predictor's effects
  (`log(sd(hsgp(x))) ~ 1 + (1 | g)`), so every level sits at the population
  amplitude or length scale. The two routes agree. A grouping whose only
  effects are a grouped HSGP is accepted. The term is selected by its `by=`
  column's own name. Before, both routes kept every group's fitted curve: a
  `groups = :g` that also zeroed a `(1 | g)` block returned a prediction that
  still held each group's HSGP deviation, and a grouping with no other block
  was refused. `ranef_blocks` is unchanged and does not list these
  coordinates.
- `transport_draws` copies a grouped HSGP's weights and per-level hyper
  effects by level label. A level the source lacks (or every level of a
  `resample`d grouping) is refused, naming the
  `reprocess(…; resample_groups = [:g])` route. A target that draws them in
  generated quantities is skipped. Weights on a `cor = multigroup((x, y), …)`
  inducing grid copy row for row. Before, the weights were copied by
  coordinate name: on a target with a level dropped, later levels silently
  read earlier levels' weights.
- An unqualified hyper-predictor, `log(sd(hsgp(t))) ~ …`, on an `hsgp(t)` that
  two predictors carry is still refused as ambiguous. The message now spells
  the statement with its `log(…)` and names each predictor-qualified fix,
  `log(sd(<predictor>, hsgp(t))) ~ …`.
- Snag `brm-use-silent-o-0039d181`, decision `0wlazld`.

## 0.2.11

- `brm_nlme_view` reads a grouped HSGP, `hsgp(x; by = g)`, on RKBRMI. When
  the levels of `g` are the subjects (the subject grouping, a column whose
  labels are subjects such as `ecg_subject`, or a grouping named in
  `nested_groups`), each level's standardized basis weights are unit draws
  of its subject, in one family of size k whose covariance is fixed at the
  identity (`NLMEEstimation.fixed_omega`); the `(1 | g)` effects of a
  hyper-predicted amplitude or length scale are an estimated family of size
  1; the length scale, amplitude and hyper intercepts stay `:shared_latent`.
  Any other grouped HSGP, and one whose `cor=` correlates its levels, is
  `:shared_latent` as a whole, with the declared `Omega ~ LKJCholesky(...)`
  its `cor=` reads. Before, every grouped HSGP left its
  coordinates outside the semantic inventory, and `brm_nlme_view` refused the
  model. Labels that name some subjects and not others are refused. A subject
  without a level of `g` makes the layout ragged. Snag
  `nlme-unit-role-f-c29361b0`.

## 0.2.10

- `cnt[idx]` of a plate output whose cells hold vectors of varying length is
  the cells `idx` on SBBRMI too, as a value of its own (`sel = cnt[k]`, then
  `sel[1]`), and SBBRMI's `sum(cnt)` / `sum(cnt[idx])` of such an output use
  StanBlocks' own `sum` and `rv[idx]` of a ragged value instead of a BRM helper.
  Needs StanBlocks 0.2.2 (`ffbaff09`, snag `selecting-severa-027a8191`); the
  test environment pins it. Correction to 0.2.6: for these cells SBBRMI's
  earlier `sum(cnt)` did not compute the total of every entry; it failed to
  compile. Snag `sum-a-vector-pla-812e04d2`.

## 0.2.9

- A grouped HSGP, `hsgp(x...; by = g)` on SBBRMI, costs one rows x basis pass
  per gradient, within a factor of two of one ungrouped field over the same
  rows. Its spectral weights now scale the levels x basis weights, and each
  level's basis rows are multiplied by its level's weights, the rows sorted by
  level once in transformed data. Before, the program held a rows x basis
  value: the shared-scale form stored `<term>_PHI_scaled` and the per-level
  form (`log(sd(hsgp(…))) ~ 1 + (1 | g)`) built `<term>_S` in one full pass
  per level. The model is unchanged (equal log density and gradient). At 1,622
  zones x 3 levels with `k = 15` per axis, a gradient takes 0.4 ms instead of
  123 ms (per-level amplitude, `cor = Omega`) or 17 ms (shared scale), and a
  draw carries about 23,000 values instead of 1.1 million.
- Draws of such a term no longer carry the intermediates `<term>_PHI_scaled`
  and `<term>_S`; `<term>_beta_scaled` (levels x basis) holds the scaled
  weights, and row `i` of the field is the dot product of basis row `i` with
  row `g[i]` of it. The exported Stan helper `brm_hsgp_by_hyper_S` is replaced
  by `brm_hsgp_by_hyper_sqrt_spd` (the levels x basis spectral weights) and
  `brm_hsgp_by_level_rows`. Snag `grouped-correlat-68e4a63c`.

## 0.2.8

- `brm_start` places a random-effect block's groups at their own values:
  `ID = (; sd, cor, effects = ["a" => 1.2, "b" => -0.4, …])`, one number per
  level for a one-margin `|ID|` block, one vector in `ranefcoefnames` order
  otherwise. An effect is what the level adds to each margin's linear
  predictor on its link scale, the `effects` that `brm_ranef_draws` reads
  back. Before, every group started at the population value: natural effects
  at 0, and every exact total at `A β`. On SBBRMI this covers non-centred,
  centred (`centered_groups`), Student-t (at the base mixing weights),
  stratified (`gr(g, by = b)`) and level-correlated (`gr(g; cor = …)`)
  blocks, an `|ID|` an exact-total block absorbed (each total is then
  `A (W[g, :] .* β)` plus its group's effect) and an `|ID|` a sum-to-zero
  block claimed (its deviations from their mean and `theta = β + B μ`; every
  level must be given). On RKBRMI it covers the plain blocks it addresses.
  Unlisted levels keep their coordinates at `base` (standardized draws, or
  effects in a centred block).
## 0.2.7

- `structure_of(builder)` and `priors_of(builder)` split a data-free
  `BRMBuilder` (from `@brm begin … end` or `brm(source; mod)`) into the builder
  of its model statements and the builder of its prior-address statements, as
  they already split a `BRMI`. `string(structure_of(builder))` and
  `string(priors_of(builder))` are the model's structure and prior cards, with
  no data bound; `optional(...)` priors stay as written. Snag
  `show-a-model-s-s-596039d4`.
- A builder prints an elementwise prior or a declared vector parameter as
  written, `effect(mu, x) .~ Normal.(0, 1)`, where it printed
  `.~(effect(mu, x), Normal.(0, 1))`.

## 0.2.6

- A plate output read at model scope is one value per cell, as the Julia loop
  leaves it: after `cnt[s] = v` in `@plate for s in …`, `cnt[g]` is cell `g`'s
  value, `sum(cnt)` adds the cells (elementwise when each holds a vector) and
  `sum(cnt[idx])` adds the cells `idx`. SBBRMI computes these for every cell
  shape; RKBRMI for cells that hold a number (vector cells wait on
  ReactiveKernels snag `summing-a-plate-eba2648d`). Snag
  `sum-a-vector-pla-812e04d2`, decision `09e0gc5`.
  **Breaking:** on SBBRMI, `sum(cnt)` of an output whose cells hold vectors of
  fixed width was the total of every entry and is now the elementwise sum of
  the cells; write `sum(sum(cnt))` for the total. (For cells whose length
  follows their data it did not compile; corrected in 0.2.10.) On RKBRMI,
  `cnt[g]` and `sum(cnt)` of such an output read the cells laid end to end and
  now raise an error until that ReactiveKernels snag lands.

## 0.2.5

- A predictor read through a `@plate` grouping may hold a term whose keyword
  data is not on the predictor's rows: the levels' coordinates in
  `hsgp(t; by = g, cor = multigroup((x, y)))`, a known level correlation
  `cor = C` on `hsgp` or `gr`, and `car(area; edges = (from, to))`. For
  example `st ~ 0 + hsgp(day; by = probe, cor = multigroup((probe_x, probe_y)))`
  read as `st[p]` in `@plate for p in groups(probe; order = day)`. Before,
  RKBRMI and SBBRMI counted those fields as rows of the predictor and refused
  it with "`st` read through `probe`: `st` has 40 entries (data vector
  `probe_x`) …", also when the term sat in a predictor read that way beside
  its other terms. Snag `rkbrmi-on-a-mode-0bd31c04`.

## 0.2.4

- A positive `@plate` cell latent can be given its total:
  `T::shares(total) ~ Law(args…)`, such as
  `T::shares(land[s]) ~ LogNormal(location, scale)`. `T` sums to `total` in
  every draw, with `Law` as its law on that surface. It is the Stan program
  `simplex[K] w; T = total * w; T ~ law(…)`: the sampler moves the K − 1
  coordinates of Stan's simplex per cell, and BRM adds
  `sum(log.(T)) - log(total)`. For a total from data this is the exact
  conditional given the total, which needs no observation of it. The total
  may also be a model value. Positive families only (`LogNormal`, `Gamma`,
  …); SBBRMI and RKBRMI; `brm_start` takes `T`'s values, which must sum to
  each cell's total. A draw of such a latent (prior predictive) is not built.
  Snag `exact-sum-constr-7ba55c76`.

## 0.2.3

- **Breaking:** `SBBRMI`, `generative_plan` and `brm_descriptor` default to
  `total_groups = ()`, the standard (non-centred) parametrization for every
  random-effect block. Before, the default was `:auto`, which emitted exact
  total coefficients for every eligible block. To keep exact totals, pass
  `total_groups = :auto` (or the groups to integrate). For blocks the data
  identify strongly or unevenly, S2Z (`s2z_groups`, `s2z_rho`) with WarmupHMC
  adaptive centring (`adaptive_centering_problem`) is the recommended
  alternative. Exact totals stay available and are not deprecated.
- `s2z_rho` takes one weight vector per predictor,
  `s2z_rho = [:mu => [1, 1, 1, 0], :sigma => 1]`, for predictors with
  different numbers of coefficients on one S2Z grouping. The pairs must name
  every sampled S2Z predictor and no other.
- Under WarmupHMC adaptive centring, each exact total column is centred on its
  own location, the least-squares fit of the column's totals on the
  group-level predictors of the coefficients it absorbs (the mean of the totals
  for an intercept-only block), so there is no location to choose. Other cells
  in a model with totals choose their centring weights when a warm-up window
  restarts. Snag `exact-totals-fun-f116d6b2`.

## 0.2.2

- `brm_start(sb, stan_model, inits)` takes a value for every level of an
  intercept-free predictor's cell-means block (`0 + g`, `0 + factor(g)`),
  `lp = (; g = ["a" => 1.1, "b" => 0.4, ...])`, on the link scale of a linked
  predictor, as `brm_start(rk, inits)` already did. Before, the Stan method
  found no coefficient for any level of such a block. Snag
  `brm-start-sees-n-5b61087d`.
